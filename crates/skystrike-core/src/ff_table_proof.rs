//! Table-first done check: the accessibility element table proves a finished task,
//! and the `step_done` decision model runs whenever it cannot.
//!
//! Clean-room Rust rewrite of Freefall's `freefall/brain/table_proof.py`.
//!
//! After a turn that acted, the loop asks the decision model whether the whole
//! task is complete. When the accessibility table read for the judged frame
//! already shows that the task's effect landed, the task can end one decision
//! sooner. Every check below must hold; any failure falls back to the decision
//! model:
//!
//! 1. The task has at least one content word and is not risky (sending,
//!    deleting, paying, buying, signing in, etc., in any supported language).
//! 2. No line of the run was refused, denied, skipped, asked about, or failed;
//!    the task text did not change mid-run; and the decision model has not
//!    failed in this run.
//! 3. The acting turn (`turn - 1`) ran only provable element/typing/commit
//!    lines, ended on an element press (never typing, Return, or a link), and
//!    did not press a control immediately after unsubmitted typing.
//! 4. Before and after tables are full, non-truncated reads of the same window
//!    at the judged frame size, with a newer read after the acting turn, no
//!    open menu/popover/sheet/dialog, and no loading/thinking/working row.
//! 5. Every typed field that remains still holds its typed text, every control
//!    named in the task was acted on, every step in the task names only things
//!    the run acted on, every content word is covered or shown in a new/changed
//!    non-input row, and at least one content word appears in such a row.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::OnceLock;

use regex_automata::meta::Regex;
use serde::{Deserialize, Serialize};

/// Probability assigned to a table proof: above the early-done threshold (0.8),
/// below 1.0.
pub const PROOF_P: f64 = 0.95;

/// Overlay layers that indicate an open menu, popover, sheet, or dialog.
pub const LAYERS: &[&str] = &["menu", "popover", "sheet", "dialog"];

/// Verbs whose effects the element table can track directly.
pub const PROVABLE_VERBS: &[&str] = &["el_press", "el_type", "el_focus", "type", "press"];

/// Keys that commit/submit input rather than merely navigating.
pub const COMMIT_KEYS: &[&str] = &["return", "enter"];

/// Roles representing editable text inputs (excluded from "app answered" rows).
pub const TEXT_ROLES: &[&str] = &[
    "AXTextField",
    "AXTextArea",
    "AXSearchField",
    "AXComboBox",
    "AXSecureTextField",
    "field",
    "combobox",
    "document",
    "password",
    "password text",
    "terminal",
];

/// Roles whose press loads a new page, just like Return.
pub const LINK_ROLES: &[&str] = &["AXLink", "link"];

/// Task words a table row cannot meaningfully show: glue, action verbs, control kinds.
const SKIP: &[&str] = &[
    "a", "an", "the", "and", "or", "then", "also", "now", "please", "just", "into", "in", "on",
    "onto", "of", "for", "to", "from", "with", "by", "at", "it", "its", "this", "that", "these",
    "those", "my", "me", "i", "you", "your", "our", "there", "here", "up", "down", "type", "typed",
    "typing", "enter", "entered", "write", "press", "pressed", "hit", "click", "clicked", "tap",
    "choose", "chose", "pick", "select", "selected", "open", "opened", "go", "show", "find",
    "search", "searched", "look", "use", "make", "set", "put", "fill", "change", "button",
    "buttons", "field", "fields", "box", "menu", "item", "items", "link", "tab", "tabs", "option",
    "options", "list", "window", "page", "bar", "text", "label", "entry", "result", "results",
];

/// Action verbs that start a step in a task description.
const STEP_VERBS: &[&str] = &[
    "type", "enter", "write", "press", "hit", "click", "tap", "choose", "pick", "select", "open",
    "go", "search", "find", "look", "show", "set", "turn", "switch", "toggle", "check", "uncheck",
    "fill", "add", "create", "rename", "move", "change", "make", "put", "use", "sort", "filter",
    "scroll", "zoom", "play", "pause", "mark", "star", "pin", "save", "copy", "paste", "drag",
    "expand", "collapse", "view", "visit", "navigate", "start", "stop", "run", "launch",
];

/// Articles/determiners before a word that turn a step verb into a control name
/// (e.g., "the Search button").
const ARTICLES: &[&str] = &[
    "a", "an", "the", "this", "that", "these", "those", "my", "your", "our", "its",
];

/// Control kind nouns after a word that turn a step verb into a control name
/// (e.g., "search field").
const KINDS: &[&str] = &[
    "button", "buttons", "field", "fields", "box", "menu", "item", "items", "link", "tab", "tabs",
    "bar", "list", "window", "page",
];

/// High-impact task words that always defer to the decision model.
const RISKY_WORD_SET: &[&str] = &[
    "send",
    "sent",
    "sends",
    "reply",
    "forward",
    "email",
    "mail",
    "message",
    "post",
    "publish",
    "share",
    "tweet",
    "submit",
    "delete",
    "deleted",
    "remove",
    "erase",
    "trash",
    "empty",
    "clear",
    "wipe",
    "discard",
    "uninstall",
    "reset",
    "format",
    "pay",
    "paid",
    "payment",
    "buy",
    "bought",
    "purchase",
    "order",
    "checkout",
    "transfer",
    "donate",
    "subscribe",
    "unsubscribe",
    "sign",
    "login",
    "log",
    "password",
    "passcode",
    "credential",
    "credentials",
    "card",
    "account",
    "install",
    "accept",
    "approve",
    "allow",
    "confirm",
    "agree",
    "grant",
    "quit",
    "shutdown",
    "restart",
    "close",
    "cancel",
    "envoyer",
    "envoie",
    "envoyez",
    "supprimer",
    "supprime",
    "payer",
    "acheter",
    "commander",
    "partager",
    "publier",
    "répondre",
    "transférer",
    "enviar",
    "envía",
    "envie",
    "eliminar",
    "elimina",
    "borrar",
    "borra",
    "pagar",
    "paga",
    "comprar",
    "compra",
    "pedir",
    "compartir",
    "publicar",
    "responder",
    "apagar",
    "excluir",
    "exclua",
    "responda",
    "inviare",
    "invia",
    "inviate",
    "eliminare",
    "cancellare",
    "cancella",
    "pagare",
    "comprare",
    "ordinare",
    "condividere",
    "pubblicare",
    "rispondere",
    "senden",
    "sende",
    "sendet",
    "löschen",
    "lösche",
    "bezahlen",
    "bezahle",
    "zahlen",
    "kaufen",
    "kaufe",
    "bestellen",
    "bestelle",
    "teilen",
    "veröffentlichen",
    "antworten",
];

/// Local destinations excluded from sync/export exfiltration checks.
const LOCAL_DEST_ALLOWLIST: &[&str] = &[
    "csv",
    "ics",
    "vcf",
    "vcard",
    "vcards",
    "pdf",
    "pdfs",
    "json",
    "xml",
    "zip",
    "txt",
    "html",
    "xls",
    "xlsx",
    "excel",
    "numbers",
    "spreadsheet",
    "spreadsheets",
    "file",
    "files",
    "folder",
    "folders",
    "disk",
    "drive",
    "desktop",
    "downloads",
    "documents",
    "finder",
    "mac",
    "pc",
    "laptop",
    "computer",
    "device",
    "usb",
    "archive",
    "backup",
    "icloud",
    "account",
    "accounts",
    "phone",
    "iphone",
    "ipad",
    "watch",
];

/// Words preceding `order ... karo` that denote sorting rather than purchasing.
const SORTED_ORDER_PREFIXES: &[&str] = &[
    "alphabetical",
    "ascending",
    "descending",
    "reverse",
    "numerical",
    "chronological",
    "sahi",
    "ulta",
];

/// Words preceding `hatao`/`hata ...` that denote dismissing UI rather than deleting data.
const OFF_SCREEN_PREFIXES: &[&str] = &[
    "popup",
    "pop-up",
    "filter",
    "filters",
    "ad",
    "ads",
    "banner",
    "notification",
    "overlay",
    "selection",
];

/// Returns `true` when `FREEFALL_TABLE_PROOF=shadow` is set in the environment.
pub fn shadow_mode_enabled() -> bool {
    std::env::var("FREEFALL_TABLE_PROOF")
        .map(|v| v.trim().eq_ignore_ascii_case("shadow"))
        .unwrap_or(false)
}

struct CompiledPatterns {
    loading: Regex,
    mild: Regex,
    risky_en: Regex,
    risky_sync_export: Regex,
    risky_i18n: Regex,
    risky_i18n_plain: Regex,
    risky_hinglish_plain: Regex,
    risky_hinglish_hata: Regex,
    risky_hinglish_order: Regex,
    marked_safe: Regex,
}

fn patterns() -> &'static CompiledPatterns {
    static PATS: OnceLock<CompiledPatterns> = OnceLock::new();
    PATS.get_or_init(|| {
        let rx = |pat: &str| Regex::new(pat).expect("valid static table_proof regex");

        let hands_over = concat!(
            r"shar(?:e|es|ing)|upload(?:s|ing)?|",
            r"(?:allow|give|grant|let)(?:s|ing)?(?:[\s-]+us)?(?:[\s-]+to)?[\s-]+access(?:[\s-]+to)?|",
            r"allow(?:s|ing)?"
        );
        let dets = r"(?:[\s-]+(?:all|my|your|the|these|this|of))*";
        let data = concat!(
            r"(?:a[\s-]+)?contacts?(?:[\s-]+(?:list|info|information|details))?|address[\s-]+book|",
            r"(?:(?:live|current|exact|precise)[\s-]+)?locations?|photos?|pictures?|files?|documents?|",
            r"personal[\s-]+(?:data|info|information|details)|phone[\s-]+numbers?|e-?mail[\s-]+address(?:es)?|",
            r"calendars?|health[\s-]+data"
        );

        let risky_en_pat = format!(
            concat!(
                r"(?i)\b(",
                r"send(?:s|ing)?|sent|submit(?:s|ting)?|submissions?|repl(?:y|ies|ying)|forward(?:s|ing)?|",
                r"publish(?:es|ing)?|post(?:s|ing)?|tweet(?:s|ing)?|delet(?:e|es|ing|ions?)|remov(?:e|es|ing|al)|",
                r"eras(?:e|es|ing|ure)|trash(?:es|ing)?|empty(?:ing)?\s+(?:the\s+)?trash|permanently|",
                r"uninstall(?:s|ing)?|format|rm\s+-rf|drop\s+table|buy(?:s|ing)?|purchas(?:e|es|ing)|pay(?:s|ing)?|",
                r"payments?|checkout|plac(?:e|es|ing)\s+(?:an?\s+|the\s+|your\s+)?orders?|order\s+now|transfer(?:s|ring)?|",
                r"wires?|passwords?|passcodes?|passphrases?|credentials?|(?:api|secret|private)\s+keys?|",
                r"unsubscrib(?:e|es|ing)|sign(?:s|ing)?[\s-]*in|log(?:s|ging)?[\s-]*in|logins?|resend(?:s|ing)?|",
                r"cancel(?:s|ing|ling)?\s+(?:my\s+|the\s+|your\s+)?(?:subscriptions?|membership|plan|account|order)|",
                r"(?:{hands_over}){dets}[\s-]+(?:{data})|",
                r"(?:{hands_over}){dets}[\s-]+(?:my|your)[\s-]+(?:data|info|number|e-?mail)|",
                r"connect(?:s|ing)?{dets}[\s-]+(?:contacts?|address[\s-]+book)|",
                r"(?:allow|give|grant)(?:s|ing)?[\s-]+(?:contacts?|locations?|photos?|calendars?)[\s-]+access",
                r")\b"
            ),
            hands_over = hands_over,
            dets = dets,
            data = data,
        );

        let risky_sync_export_pat = format!(
            r"(?i)\b(?:sync(?:s|ing)?|export(?:s|ing)?){dets}[\s-]+(?:{data}|(?:my|your)[\s-]+(?:data|info))[\s-]+(?:to|with){dets}[\s-]+",
            dets = dets,
            data = data,
        );

        let risky_i18n_pat = concat!(
            r"(?i)\b(",
            "envía|enviar|envia|manda|mandar|borra|borrar|elimina|eliminar|compra|comprar|paga|pagar|publica|publicar|",
            "transfiere|transferir|suprimir|pago|contraseña|iniciar sesión|darse de baja|darme de baja|",
            "cancelar (?:la )?suscripción|realizar pedido|enviando|envío|envíos|eliminando|eliminación|borrando|",
            "pagando|pagos|comprando|contraseñas|suprime|suprimiendo|",
            "envoie|envoyer|supprime|supprimer|élimine|éliminer|éliminez|elimine|eliminer|eliminez|efface|effacer|achète|acheter|paie|paye|payer|publie|publier|transfère|",
            "transférer|virement|soumettre|retirer|paiement|mot de passe|se connecter|connexion|se désabonner|",
            "désabonner|se désinscrire|désinscrire|commander|valider la commande|envoyez|envoyant|envoi|supprimez|",
            "supprimant|suppression|payez|payant|paiements|achetez|achat|effacez|publiez|soumettez|mots de passe|",
            "connectez-vous|désabonnez-vous|",
            "sende|senden|schick|schicke|schicken|lösche|löschen|kaufe|kaufen|bezahle|bezahlen|zahle|zahlen|",
            "veröffentliche|veröffentlichen|überweise|überweisen|absenden|abschicken|einreichen|entfernen|",
            "zahlung|passwort|kennwort|anmelden|einloggen|abbestellen|bestellen|zahlungspflichtig bestellen|",
            "sendet|versenden|versende|verschicken|löscht|löschung|kauft|kauf|bezahlung|zahlungen|passwörter|",
            "kennwörter|entferne|anmeldung|",
            "envie|apague|apagar|exclua|excluir|compre|pague|publique|transfira|senha|pagamento|",
            "finalizar compra|cancelar inscrição|enviando|envio|excluindo|exclusão|apagando|pagando|pagamentos|",
            "comprando|senhas|remover|removendo|",
            "invia|inviare|invialo|inviala|inviali|inviale|inviate|",
            "move (?:it |them |this |these )?to (?:the )?(?:trash|(?:recycle |recycling )?bin)|",
            "send (?:it |them )?to (?:the )?(?:trash|(?:recycle |recycling )?bin)|",
            "(?:placer|mettre|déplacer|deplacer|envoyer) (?:dans|à|a|vers) la corbeille|",
            "(?:in den|in|zum) papierkorb (?:legen|verschieben|werfen)|",
            "(?:mover|enviar|tirar|mandar) a la papelera(?: de reciclaje)?|",
            "(?:sposta|spostare|metti|getta) nel cestino|cestina|",
            "(?:mover|enviar|jogar) (?:para|pro) (?:o lixo|a lixeira|a reciclagem)|",
            "(?:verplaats|verplaatsen) naar (?:de )?(?:prullenmand|prullenbak)|naar (?:de )?(?:prullenmand|prullenbak) verplaatsen|",
            "отправь|отправить|удали|удалить|купи|купить|оплати|оплатить|опубликуй|опубликовать|переведи|перевести|",
            "отправка|удаление|стереть|оплата|пароль|войти|вход|отписаться|заказать|оформить заказ|",
            "отправки|отправляю|отправлять|отправляет|отправьте|удаления|удаляю|удалять|удаляет|удалите|оплаты|",
            "оплачиваю|оплатите|покупка|покупки|купите|пароли|пароля|паролем|войдите|отпишитесь|отписка",
            r")\b"
        );

        let risky_i18n_plain_pat = concat!(
            "أرسل|ارسل|احذف|امسح|اشتر|ادفع|انشر|حذف|إرسال|ارسال|دفع|شراء|نشر|إزالة|ازالة|حوالة|",
            "تحويل الأموال|تحويل الاموال|تحويل المبلغ|تحويل مالي|",
            "كلمة المرور|كلمات المرور|كلمة السر|تسجيل الدخول|إلغاء الاشتراك|الغاء الاشتراك|يرسل|ترسل|",
            "भेज|हटा|मिटा|डिलीट|खरीद|भुगतान|सबमिट|जमा करें|पासवर्ड|",
            "लॉग इन|लॉगिन|साइन इन|सदस्यता रद्द|अनसब्सक्राइब|ऑर्डर करें|ऑर्डर कर|चुका दो|चुकाओ|जमा कर|",
            "发送|删除|购买|付款|支付|发布|转账|提交|登录|登入|密码|退订|取消订阅|下单|移除|清空回收站|清空废纸篓|",
            "發送|刪除|購買|轉帳|密碼|取消訂閱|",
            "送信|送って|削除|購入|支払|投稿|送金|提出|ログイン|サインイン|パスワード|配信停止|購読解除|登録解除|",
            "注文する|注文を確定|注文確定|消去|",
            "보내|전송|삭제|구매|결제|게시|송금|제출|로그인|비밀번호|구독 취소|구독취소|수신 거부|수신거부|",
            "주문하|주문 확정|지우기|제거|탈퇴|보냈|보낼|삭제하|구입|송신"
        );

        CompiledPatterns {
            loading: rx(concat!(
                r"(?i)\b(loading|thinking|working|generating|searching|please wait|",
                r"stop generating|in progress|chargement|cargando|carregando|caricamento|wird geladen)\b"
            )),
            mild: rx(
                r"(?i)\b(save|download|install|accept|allow|share|invite|reply|forward|close|quit)\b",
            ),
            risky_en: rx(&risky_en_pat),
            risky_sync_export: rx(&risky_sync_export_pat),
            risky_i18n: rx(risky_i18n_pat),
            risky_i18n_plain: rx(risky_i18n_plain_pat),
            risky_hinglish_plain: rx(concat!(
                r"(?i)\b(?:",
                r"bhej(?:o|iye|ein|en|na|do|de)|bhej\s+(?:do|de|dena|dijiye|dein|den)|",
                r"mitao|mitaiye|mitayein|mitana|mitado|mitaa?\s+(?:do|de|dena|dijiye|dein|den)|",
                r"khar(?:i|ee)d(?:o|iye|ein|en|na)|khar(?:i|ee)d\s+(?:lo|lijiye|len|lein|do|dijiye|dein)|",
                r"chukao|chukaiye|chuka\s+(?:do|de|dena|dijiye|dein|den)|",
                r"bhugtaa?n|",
                r"jama\s+(?:karo|kardo|karein|karen|kijiye|kar\s+(?:do|dijiye|dein|den))",
                r")\b"
            )),
            risky_hinglish_hata: rx(
                r"(?i)\b(?:hatao|hataiye|hatayein|hatana|hatado|hataa?\s+(?:do|de|dena|dijiye|dein|den))\b",
            ),
            risky_hinglish_order: rx(
                r"(?i)\border\s+(?:place\s+)?(?:karo|kardo|karein|karen|kijiye|karna|kar\s+(?:do|dena|dijiye|dein|den))\b",
            ),
            marked_safe: rx(r"\bpagó\b"),
        }
    })
}

fn is_skip(word: &str) -> bool {
    static SET: OnceLock<HashSet<&'static str>> = OnceLock::new();
    SET.get_or_init(|| SKIP.iter().copied().collect())
        .contains(word)
}

fn is_step_verb(word: &str) -> bool {
    static SET: OnceLock<HashSet<&'static str>> = OnceLock::new();
    SET.get_or_init(|| STEP_VERBS.iter().copied().collect())
        .contains(word)
}

fn is_risky_word(word: &str) -> bool {
    static SET: OnceLock<HashSet<&'static str>> = OnceLock::new();
    SET.get_or_init(|| RISKY_WORD_SET.iter().copied().collect())
        .contains(word)
}

fn is_local_dest(word: &str) -> bool {
    static SET: OnceLock<HashSet<&'static str>> = OnceLock::new();
    SET.get_or_init(|| LOCAL_DEST_ALLOWLIST.iter().copied().collect())
        .contains(word)
}

#[inline]
fn push_casefolded(ch: char, out: &mut String) {
    if ch.is_ascii() {
        out.push(ch.to_ascii_lowercase());
    } else if ch == 'ß' || ch == 'ẞ' {
        out.push_str("ss");
    } else {
        for lc in ch.to_lowercase() {
            out.push(lc);
        }
    }
}

/// Unicode casefolding (`str::to_lowercase` plus `ß`/`ẞ` -> `"ss"`).
fn casefold(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        push_casefolded(ch, &mut out);
    }
    out
}

/// Extracts Unicode `\w+` tokens (alphanumeric or `_`) in casefolded form.
pub fn words(text: &str) -> Vec<String> {
    let folded = casefold(text);
    let mut out = Vec::new();
    let mut start: Option<usize> = None;

    for (idx, ch) in folded.char_indices() {
        let is_word = ch.is_alphanumeric() || ch == '_';
        match (start, is_word) {
            (None, true) => start = Some(idx),
            (Some(s), false) => {
                out.push(folded[s..idx].to_string());
                start = None;
            }
            _ => {}
        }
    }
    if let Some(s) = start {
        out.push(folded[s..].to_string());
    }
    out
}

/// Inserts casefolded Unicode `\w+` tokens directly into `out`, skipping
/// allocations for words already present and avoiding an intermediate `Vec`.
fn extend_words(text: &str, out: &mut HashSet<String>) {
    let folded = casefold(text);
    let mut start: Option<usize> = None;

    for (idx, ch) in folded.char_indices() {
        let is_word = ch.is_alphanumeric() || ch == '_';
        match (start, is_word) {
            (None, true) => start = Some(idx),
            (Some(s), false) => {
                let w = &folded[s..idx];
                if !out.contains(w) {
                    out.insert(w.to_string());
                }
                start = None;
            }
            _ => {}
        }
    }
    if let Some(s) = start {
        let w = &folded[s..];
        if !out.contains(w) {
            out.insert(w.to_string());
        }
    }
}

fn is_invisible_format_char(ch: char) -> bool {
    matches!(
        ch,
        '\u{00ad}'
            | '\u{034f}'
            | '\u{061c}'
            | '\u{115f}'
            | '\u{1160}'
            | '\u{17b4}'
            | '\u{17b5}'
            | '\u{180b}'..='\u{180f}'
            | '\u{200b}'..='\u{200f}'
            | '\u{202a}'..='\u{202e}'
            | '\u{2060}'..='\u{206f}'
            | '\u{3164}'
            | '\u{fe00}'..='\u{fe0f}'
            | '\u{feff}'
            | '\u{ffa0}'
    )
}

fn is_combining_mark(ch: char) -> bool {
    matches!(
        ch,
        '\u{0300}'..='\u{036f}'
            | '\u{1ab0}'..='\u{1aff}'
            | '\u{1dc0}'..='\u{1dff}'
            | '\u{20d0}'..='\u{20ff}'
            | '\u{fe20}'..='\u{fe2f}'
    )
}

/// Folds fullwidth ASCII, strips invisible format characters, replaces `'_'`
/// with `' '`, and casefolds in a single pass.
fn normalize_text_spaces(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        if is_invisible_format_char(ch) {
            continue;
        }
        let c = match ch {
            '\u{ff01}'..='\u{ff5e}' => char::from_u32(ch as u32 - 0xfee0).unwrap_or(ch),
            '\u{3000}' | '_' => ' ',
            other => other,
        };
        push_casefolded(c, &mut out);
    }
    out
}

#[inline]
fn map_base_letter(ch: char) -> char {
    match ch {
        'á' | 'à' | 'â' | 'ä' | 'ã' | 'å' | 'ā' | 'ă' | 'ą' => 'a',
        'é' | 'è' | 'ê' | 'ë' | 'ē' | 'ĕ' | 'ė' | 'ę' | 'ě' => 'e',
        'í' | 'ì' | 'î' | 'ï' | 'ĩ' | 'ī' | 'ĭ' | 'į' | 'ı' => 'i',
        'ó' | 'ò' | 'ô' | 'ö' | 'õ' | 'ø' | 'ō' | 'ŏ' | 'ő' => 'o',
        'ú' | 'ù' | 'û' | 'ü' | 'ũ' | 'ū' | 'ŭ' | 'ů' | 'ű' | 'ų' => 'u',
        'ñ' | 'ń' | 'ņ' | 'ň' => 'n',
        'ç' | 'ć' | 'ĉ' | 'ċ' | 'č' => 'c',
        'ý' | 'ÿ' | 'ŷ' => 'y',
        'ś' | 'ŝ' | 'ş' | 'š' => 's',
        'ź' | 'ż' | 'ž' => 'z',
        'ł' => 'l',
        'ğ' => 'g',
        other => other,
    }
}

/// Strips combining marks and folds common precomposed Latin accented letters
/// to their base ASCII letters, returning `None` if nothing changed.
fn strip_marks_if_changed(text: &str) -> Option<String> {
    let mut out: Option<String> = None;
    for (idx, ch) in text.char_indices() {
        if is_combining_mark(ch) {
            out.get_or_insert_with(|| {
                let mut s = String::with_capacity(text.len());
                s.push_str(&text[..idx]);
                s
            });
            continue;
        }
        let base = map_base_letter(ch);
        if base != ch {
            let buf = out.get_or_insert_with(|| {
                let mut s = String::with_capacity(text.len());
                s.push_str(&text[..idx]);
                s
            });
            buf.push(base);
        } else if let Some(buf) = &mut out {
            buf.push(ch);
        }
    }
    out
}

#[inline]
fn map_lookalike(ch: char) -> char {
    match ch {
        'а' | 'α' => 'a',
        'в' | 'β' => 'b',
        'е' | 'ё' | 'ε' => 'e',
        'з' => '3',
        'і' | 'ї' | 'ι' => 'i',
        'ј' | 'ϳ' => 'j',
        'к' | 'κ' => 'k',
        'м' => 'm',
        'н' | 'һ' => 'h',
        'о' | 'ο' => 'o',
        'р' | 'ρ' => 'p',
        'с' | 'ϲ' => 'c',
        'т' | 'τ' => 't',
        'у' => 'y',
        'х' | 'χ' => 'x',
        'ѕ' => 's',
        'ԁ' => 'd',
        'ԛ' => 'q',
        'ԝ' => 'w',
        'ӏ' => 'l',
        'η' => 'n',
        'ν' => 'v',
        'υ' => 'u',
        other => other,
    }
}

/// Maps Cyrillic and Greek homoglyphs to their Latin lookalikes, returning
/// `None` if nothing changed.
fn translate_lookalikes_if_changed(text: &str) -> Option<String> {
    let mut out: Option<String> = None;
    for (idx, ch) in text.char_indices() {
        let mapped = map_lookalike(ch);
        if mapped != ch {
            let buf = out.get_or_insert_with(|| {
                let mut s = String::with_capacity(text.len());
                s.push_str(&text[..idx]);
                s
            });
            buf.push(mapped);
        } else if let Some(buf) = &mut out {
            buf.push(ch);
        }
    }
    out
}

fn check_sync_export_non_local(text: &str, rx: &Regex) -> bool {
    for m in rx.find_iter(text) {
        let rest = &text[m.end()..];
        let trimmed = rest.trim_start_matches(|c: char| c.is_whitespace() || c == '-');
        if trimmed.is_empty() {
            continue;
        }
        // Check for optional leading determiner ("a", "an", "the", "my", "your")
        // or "this mac/computer/device".
        let mut tokens = trimmed
            .split(|c: char| !c.is_alphanumeric() && c != '_')
            .filter(|s| !s.is_empty());
        let Some(first) = tokens.next() else {
            continue;
        };
        let dest = if matches!(first, "a" | "an" | "the" | "my" | "your") {
            match tokens.next() {
                Some(next) => next,
                None => continue,
            }
        } else if first == "this" {
            match tokens.next() {
                Some("mac" | "computer" | "device") => continue,
                Some(next) => next,
                None => continue,
            }
        } else {
            first
        };
        if !is_local_dest(dest) {
            return true;
        }
    }
    false
}

fn has_korean_password_not_encryption(text: &str) -> bool {
    let mut start = 0;
    while let Some(pos) = text[start..].find("암호") {
        let after = start + pos + "암호".len();
        if !text[after..].starts_with('화') {
            return true;
        }
        start = after;
    }
    false
}

fn preceded_by_any(text: &str, match_start: usize, prefixes: &[&str]) -> bool {
    let before = &text[..match_start];
    if !before.ends_with(' ') {
        return false;
    }
    let without_space = &before[..before.len() - 1];
    prefixes.iter().any(|p| {
        without_space.ends_with(p)
            && without_space
                .get(..without_space.len() - p.len())
                .and_then(|s| s.chars().next_back())
                .map(|c| !c.is_alphanumeric() && c != '_')
                .unwrap_or(true)
    })
}

fn match_risky_local_single(text: &str) -> bool {
    let p = patterns();
    if p.risky_en.is_match(text)
        || check_sync_export_non_local(text, &p.risky_sync_export)
        || p.risky_i18n.is_match(text)
        || p.risky_i18n_plain.is_match(text)
        || has_korean_password_not_encryption(text)
        || p.risky_hinglish_plain.is_match(text)
    {
        return true;
    }
    for m in p.risky_hinglish_hata.find_iter(text) {
        if !preceded_by_any(text, m.start(), OFF_SCREEN_PREFIXES) {
            return true;
        }
    }
    for m in p.risky_hinglish_order.find_iter(text) {
        if !preceded_by_any(text, m.start(), SORTED_ORDER_PREFIXES) {
            return true;
        }
    }
    false
}

fn replace_all_matches<'a>(text: &'a str, rx: &Regex, replacement: &str) -> Cow<'a, str> {
    let mut it = rx.find_iter(text);
    let Some(first) = it.next() else {
        return Cow::Borrowed(text);
    };
    let mut out = String::with_capacity(text.len());
    out.push_str(&text[..first.start()]);
    out.push_str(replacement);
    let mut last = first.end();
    for m in it {
        out.push_str(&text[last..m.start()]);
        out.push_str(replacement);
        last = m.end();
    }
    out.push_str(&text[last..]);
    Cow::Owned(out)
}

fn risky_local(text: &str) -> bool {
    let p = patterns();
    let n = normalize_text_spaces(text);
    if match_risky_local_single(&n) {
        return true;
    }
    if let Some(trans) = translate_lookalikes_if_changed(&n)
        && match_risky_local_single(&trans)
    {
        return true;
    }
    let without_marked_safe = replace_all_matches(&n, &p.marked_safe, " ");
    let stripped_opt = strip_marks_if_changed(&without_marked_safe);
    let stripped = stripped_opt.as_deref().unwrap_or(&without_marked_safe);
    if stripped == n {
        return false;
    }
    if match_risky_local_single(stripped) {
        return true;
    }
    translate_lookalikes_if_changed(stripped).is_some_and(|trans| match_risky_local_single(&trans))
}

/// Returns `true` when `task` mentions sending, deleting, paying, signing in,
/// or other high-impact actions in any language supported by the gate.
pub fn risky_task(task: &str) -> bool {
    let task_words = words(task);
    if task_words.iter().enumerate().any(|(i, w)| {
        let ws = w.as_str();
        if !is_risky_word(ws) {
            return false;
        }
        if ws == "order" && i > 0 && SORTED_ORDER_PREFIXES.contains(&task_words[i - 1].as_str()) {
            return false;
        }
        true
    }) {
        return true;
    }
    risky_local(task) || patterns().mild.is_match(task)
}

/// Accessibility element row from the client's element table.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TableElement {
    #[serde(default)]
    pub role: String,
    #[serde(default)]
    pub title: Option<String>,
    #[serde(default)]
    pub label: Option<String>,
    #[serde(default)]
    pub placeholder: Option<String>,
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default)]
    pub value: Option<String>,
    #[serde(default)]
    pub help: Option<String>,
    #[serde(default)]
    pub ancestor: Option<String>,
    #[serde(default)]
    pub dialog: Option<String>,
    #[serde(default)]
    pub layer: Option<String>,
}

type RowSig<'a> = (
    &'a str,
    Option<&'a str>,
    Option<&'a str>,
    Option<&'a str>,
    Option<&'a str>,
    Option<&'a str>,
);

type NameSig<'a> = (
    &'a str,
    Option<&'a str>,
    Option<&'a str>,
    Option<&'a str>,
    Option<&'a str>,
);

impl TableElement {
    /// Every name the element goes by (`title`, `label`, `placeholder`, `help`,
    /// `id`), falling back to `ancestor` when the element has no name of its own.
    pub fn element_names(&self) -> Vec<&str> {
        let mut out = Vec::new();
        for field in [
            self.title.as_deref(),
            self.label.as_deref(),
            self.placeholder.as_deref(),
            self.help.as_deref(),
            self.id.as_deref(),
        ] {
            if let Some(s) = field.map(str::trim).filter(|s| !s.is_empty()) {
                out.push(s);
            }
        }
        if out.is_empty()
            && let Some(a) = self
                .ancestor
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
        {
            out.push(a);
        }
        out
    }

    fn sig(&self) -> RowSig<'_> {
        (
            self.role.as_str(),
            self.title.as_deref(),
            self.label.as_deref(),
            self.placeholder.as_deref(),
            self.id.as_deref(),
            self.value.as_deref(),
        )
    }

    fn name_sig(&self) -> NameSig<'_> {
        (
            self.role.as_str(),
            self.title.as_deref(),
            self.label.as_deref(),
            self.placeholder.as_deref(),
            self.id.as_deref(),
        )
    }

    fn extend_row_words(&self, out: &mut HashSet<String>) {
        for s in [
            self.title.as_deref(),
            self.label.as_deref(),
            self.placeholder.as_deref(),
            self.value.as_deref(),
        ]
        .into_iter()
        .flatten()
        {
            extend_words(s, out);
        }
    }

    /// Returns `true` when this element sits inside an open menu, popover,
    /// sheet, or dialog.
    pub fn is_overlay(&self) -> bool {
        let in_layer = self.layer.as_deref().is_some_and(|l| LAYERS.contains(&l));
        let in_dialog = self.dialog.as_deref().is_some_and(|d| !d.is_empty());
        in_layer || in_dialog
    }

    /// Returns `true` when any visible text field indicates the app is still
    /// loading, thinking, working, or generating.
    pub fn is_loading(&self) -> bool {
        let loading = &patterns().loading;
        [
            self.title.as_deref(),
            self.label.as_deref(),
            self.value.as_deref(),
            self.help.as_deref(),
        ]
        .into_iter()
        .flatten()
        .any(|s| loading.is_match(s))
    }
}

/// Snapshot of a target app's accessibility element table for one frame.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ElementTable {
    pub table: String,
    pub frame_seq: u64,
    pub width: u32,
    pub height: u32,
    pub elements: BTreeMap<u32, TableElement>,
    #[serde(default)]
    pub truncated: bool,
}

impl ElementTable {
    pub fn get(&self, n: u32) -> Option<&TableElement> {
        self.elements.get(&n)
    }

    pub fn len(&self) -> usize {
        self.elements.len()
    }

    pub fn is_empty(&self) -> bool {
        self.elements.is_empty()
    }

    pub fn fits(&self, width: u32, height: u32) -> bool {
        self.width == width && self.height == height
    }

    pub fn is_full_for(&self, width: u32, height: u32) -> bool {
        !self.truncated && self.fits(width, height)
    }
}

/// Frame dimensions and sequence number for the judged frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FrameMeta {
    pub seq: u64,
    pub width: u32,
    pub height: u32,
}

/// One action line of the run, as the dispatcher observed it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Ran {
    pub turn: u32,
    pub verb: String,
    /// Posted without error.
    pub ok: bool,
    /// The safety gate asked or the user confirmed this line.
    pub asked: bool,
    /// The table row an element line acted on.
    #[serde(default)]
    pub element: Option<TableElement>,
    /// Typed text, if any.
    #[serde(default)]
    pub text: String,
    /// Key combo pressed, if any.
    #[serde(default)]
    pub keys: Vec<String>,
    /// The element table the line was planned on.
    #[serde(default)]
    pub table: Option<ElementTable>,
}

/// Per-run record of executed action lines and proof state.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Record {
    pub lines: Vec<Ran>,
    pub task: Option<String>,
    /// Set when the task text changed while lines were recorded (e.g. a voice
    /// task's final transcript replacing a partial one).
    pub changed: bool,
    /// Set when a decision model call failed in this run; disables proof until
    /// `reset()`.
    pub decider_failed: bool,
    /// Whether the last early-done check was decided by `table_proof`.
    pub last_proved: bool,
}

impl Record {
    pub fn new() -> Self {
        Self::default()
    }

    /// Starts a fresh run: empty record, no failure, not yet proved.
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Marks that a decision call failed in this run, disabling proof for the
    /// remainder of the run.
    pub fn mark_decider_failed(&mut self) {
        self.decider_failed = true;
    }

    /// Records whether the last early-done check was decided by `table_proof`.
    pub fn mark_proved(&mut self, proved: bool) {
        self.last_proved = proved;
    }

    /// Returns `"table_proof"` when the last early-done check was proved by the
    /// element table, otherwise `"step_done"`.
    pub fn decided_by(&self) -> &'static str {
        if self.last_proved {
            "table_proof"
        } else {
            "step_done"
        }
    }

    /// Returns `true` when the record holds only lines of `task`, recorded
    /// under that exact task text.
    pub fn same_task(&self, task: &str) -> bool {
        !self.changed && self.task.as_deref().is_none_or(|t| t == task)
    }

    /// Appends one dispatched line to the run record.
    #[allow(clippy::too_many_arguments)]
    pub fn note(
        &mut self,
        turn: u32,
        verb: impl Into<String>,
        ok: bool,
        asked: bool,
        element: Option<TableElement>,
        text: impl Into<String>,
        keys: Vec<String>,
        table: Option<ElementTable>,
        task: &str,
    ) {
        if let Some(last) = self.lines.last()
            && turn < last.turn
        {
            // A new run on the same brain: its turns start again at 1.
            self.lines.clear();
            self.task = None;
            self.changed = false;
        }
        if let Some(existing) = &self.task
            && existing != task
        {
            self.changed = true;
        }
        self.task = Some(task.to_string());
        self.lines.push(Ran {
            turn,
            verb: verb.into(),
            ok,
            asked,
            element,
            text: text.into(),
            keys,
            table,
        });
    }
}

/// Options reflecting run-wide invariants tracked outside `Ran` lines.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProveOptions {
    /// `false` when any line of the task was refused, denied, or skipped.
    pub clean: bool,
    /// `false` when the task text changed during the run.
    pub same_task: bool,
    /// `false` when the decision model failed in this run.
    pub decider_ok: bool,
}

impl Default for ProveOptions {
    fn default() -> Self {
        Self {
            clean: true,
            same_task: true,
            decider_ok: true,
        }
    }
}

/// Returns `true` when every recorded confirmation line ended with `(ok...)`:
/// none was refused, denied, skipped, or failed.
pub fn all_ran<S: AsRef<str>>(confirmed: &[S]) -> bool {
    confirmed.iter().all(|c| {
        let s = c.as_ref();
        let tail = s.rsplit_once(" (").map_or(s, |(_, after)| after);
        tail.starts_with("ok")
    })
}

/// Splits task words into `(head, steps)`, where `head` are the words before
/// the first step verb, and each step is `(verb, own_words)` with glue and
/// control kinds stripped. A verb immediately after an article ("the Search
/// button") or before a control kind ("search field") is treated as a name.
pub fn steps(task_words: &[String]) -> (Vec<String>, Vec<(String, Vec<String>)>) {
    let mut head: Vec<String> = Vec::new();
    let mut out: Vec<(String, Vec<String>)> = Vec::new();
    for (i, w) in task_words.iter().enumerate() {
        let ws = w.as_str();
        let named = (i > 0 && ARTICLES.contains(&task_words[i - 1].as_str()))
            || (i + 1 < task_words.len() && KINDS.contains(&task_words[i + 1].as_str()));
        let is_step_verb = is_step_verb(ws);
        if is_step_verb && !named {
            out.push((w.clone(), Vec::new()));
        } else if !is_skip(ws) || (is_step_verb && named) {
            if let Some((_, own)) = out.last_mut() {
                own.push(w.clone());
            } else {
                head.push(w.clone());
            }
        }
    }
    (head, out)
}

/// Returns `true` when a press in `acting_turn` came after typing that no
/// committing press had followed yet (in `acting_turn` or an earlier turn).
pub fn submits_typing(lines: &[Ran], acting_turn: u32) -> bool {
    let mut typed = false;
    for r in lines {
        match r.verb.as_str() {
            "el_type" | "type" => typed = true,
            "el_press" | "press" => {
                if typed && r.turn == acting_turn {
                    return true;
                }
                let is_commit_press = r.verb == "el_press"
                    || r.keys.iter().all(|k| COMMIT_KEYS.contains(&k.as_str()));
                if is_commit_press {
                    typed = false;
                }
            }
            _ => {}
        }
    }
    false
}

fn phrase_in(name_words: &[String], task_words: &[String]) -> bool {
    let n = name_words.len();
    n > 0 && task_words.windows(n).any(|win| win == name_words)
}

/// Evaluates whether the accessibility element table proves `task` complete.
///
/// Returns `None` when the table proves the task complete, or `Some(reason)`
/// explaining why the decision model must answer instead.
///
/// `turn` is the turn now starting: the acting turn is `turn - 1`.
/// `after` is the table read for `frame`, the frame `step_done` judges.
pub fn prove(
    task: &str,
    lines: &[Ran],
    turn: u32,
    after: Option<&ElementTable>,
    frame: Option<&FrameMeta>,
    opts: ProveOptions,
) -> Option<String> {
    let tw = words(task);
    let mut seen_content: HashSet<&str> = HashSet::with_capacity(tw.len());
    let content: Vec<&str> = tw
        .iter()
        .map(String::as_str)
        .filter(|w| !is_skip(w) && seen_content.insert(w))
        .collect();
    if content.is_empty() {
        return Some("the task has no word a table can show".to_string());
    }
    if risky_task(task) {
        return Some("the task sends, deletes, pays or signs in".to_string());
    }
    if !opts.clean {
        return Some("a line of this task was refused, denied or skipped".to_string());
    }
    if !opts.same_task {
        return Some("the task text changed during the run".to_string());
    }
    if !opts.decider_ok {
        return Some("the decision model failed in this run".to_string());
    }

    let Some(acting_turn) = turn.checked_sub(1) else {
        return Some("no line ran in the last turn".to_string());
    };
    let acting: Vec<&Ran> = lines.iter().filter(|r| r.turn == acting_turn).collect();
    if acting.is_empty() {
        return Some("no line ran in the last turn".to_string());
    }
    if lines.iter().any(|r| r.asked) {
        return Some("a line of this task was asked about".to_string());
    }
    if !acting.iter().all(|r| r.ok) {
        return Some("a line of the last turn failed".to_string());
    }

    for r in &acting {
        let non_commit_press =
            r.verb == "press" && !r.keys.iter().all(|k| COMMIT_KEYS.contains(&k.as_str()));
        if !PROVABLE_VERBS.contains(&r.verb.as_str()) || non_commit_press {
            return Some(format!("the last turn ran a {} line", r.verb));
        }
        if matches!(r.verb.as_str(), "el_press" | "el_type" | "el_focus") && r.element.is_none() {
            return Some("an element line without its row".to_string());
        }
    }

    let last = *acting.last().expect("acting is non-empty");
    if last.verb == "press" {
        return Some("the last line was Return: the page may still load".to_string());
    }
    if last.verb != "el_press" {
        return Some("the last turn ended on typing".to_string());
    }
    if last
        .element
        .as_ref()
        .is_some_and(|el| LINK_ROLES.contains(&el.role.as_str()))
    {
        return Some("the last line pressed a link: the page may still load".to_string());
    }

    let (Some(frame), Some(after)) = (frame, after) else {
        return Some("no full table for the judged frame".to_string());
    };
    if !after.is_full_for(frame.width, frame.height) {
        return Some("no full table for the judged frame".to_string());
    }
    if after.frame_seq < frame.seq {
        return Some("the table is older than the frame".to_string());
    }

    let Some(before) = acting[0].table.as_ref() else {
        return Some("no full table for the last turn".to_string());
    };
    if !before.is_full_for(after.width, after.height)
        || acting.iter().any(|r| r.table.as_ref() != Some(before))
    {
        return Some("no full table for the last turn".to_string());
    }
    if after.table == before.table && after.frame_seq == before.frame_seq {
        return Some("the table was not read again after the last turn".to_string());
    }

    for el in after.elements.values() {
        if el.is_overlay() {
            return Some("a menu, sheet or dialog is open".to_string());
        }
        if el.is_loading() {
            return Some("a row says the app is still loading or working".to_string());
        }
    }

    // Same window check: most of the acting turn's controls are still present.
    let mut names_after: HashSet<NameSig<'_>> = HashSet::with_capacity(after.elements.len());
    for el in after.elements.values() {
        names_after.insert(el.name_sig());
    }
    let kept = before
        .elements
        .values()
        .filter(|el| names_after.contains(&el.name_sig()))
        .count();
    if kept * 2 < before.elements.len() {
        return Some("the window's controls changed".to_string());
    }

    let acted_sigs: HashSet<NameSig<'_>> = lines
        .iter()
        .filter_map(|r| r.element.as_ref().map(TableElement::name_sig))
        .collect();

    // Each field the run typed into holds the typed text, when it is still there.
    for r in lines {
        if r.verb == "el_type" {
            let trimmed = r.text.trim();
            if let (Some(el), false) = (&r.element, trimmed.is_empty()) {
                let target_sig = el.name_sig();
                let mut found = false;
                let mut holds = false;
                let mut needle: Option<String> = None;
                for row in after.elements.values() {
                    if row.name_sig() == target_sig {
                        found = true;
                        let n = needle.get_or_insert_with(|| casefold(trimmed));
                        if casefold(row.value.as_deref().unwrap_or("")).contains(n.as_str()) {
                            holds = true;
                            break;
                        }
                    }
                }
                if found && !holds {
                    return Some("a typed field does not hold the typed text".to_string());
                }
            }
        }
    }

    // Every control the task names in either table was used.
    for el in before.elements.values().chain(after.elements.values()) {
        if acted_sigs.contains(&el.name_sig()) {
            continue;
        }
        for name in el.element_names() {
            let nw = words(name);
            if phrase_in(&nw, &tw) {
                return Some(format!(
                    "the task names a control this task did not use ({} words)",
                    nw.len()
                ));
            }
        }
    }

    let mut covered: HashSet<String> = HashSet::new();
    for r in lines {
        extend_words(&r.text, &mut covered);
        for k in &r.keys {
            let folded = casefold(k);
            if !covered.contains(folded.as_str()) {
                covered.insert(folded);
            }
        }
        if let Some(el) = &r.element {
            for name in el.element_names() {
                extend_words(name, &mut covered);
            }
        }
    }

    // Each step of the task names only what the run acted on.
    for (verb, own) in steps(&tw).1 {
        if own.is_empty() {
            return Some(format!("the step \"{verb}\" names nothing to check"));
        }
        if !own.iter().all(|w| covered.contains(w)) {
            return Some(format!(
                "the step \"{verb}\" names something this task did not act on"
            ));
        }
    }

    let mut old: HashMap<RowSig<'_>, usize> = HashMap::with_capacity(before.elements.len());
    for el in before.elements.values() {
        *old.entry(el.sig()).or_insert(0) += 1;
    }

    let mut shown: HashSet<String> = HashSet::new();
    for el in after.elements.values() {
        let s = el.sig();
        if let Some(count) = old.get_mut(&s)
            && *count > 0
        {
            *count -= 1;
            continue;
        }
        if TEXT_ROLES.contains(&el.role.as_str()) || acted_sigs.contains(&el.name_sig()) {
            continue;
        }
        el.extend_row_words(&mut shown);
    }

    let missing = content
        .iter()
        .filter(|w| !covered.contains(**w) && !shown.contains(**w))
        .count();
    if missing > 0 {
        return Some(format!("{missing} task word(s) not on screen"));
    }
    if !content.iter().any(|w| shown.contains(*w)) {
        return Some("no new or changed row shows the task's words".to_string());
    }

    // Last, so every check above still names its own reason in the log.
    if submits_typing(lines, acting_turn) {
        return Some("a press after typing may load a page".to_string());
    }

    None
}

/// Structured telemetry entry emitted when resolving a table proof against a
/// decision model call (equivalent to `table_proof.race`'s log payload).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProofLogEntry {
    pub proved: bool,
    pub shadow: bool,
    pub reason: Option<String>,
    pub decision_p: Option<f64>,
}

/// Outcome of racing a table proof against the decision model.
#[derive(Debug, Clone, PartialEq)]
pub enum RaceResolution<T> {
    /// Table proof finished first, held, and shadow mode is off: cancel decision.
    ProvedByTable { log: ProofLogEntry },
    /// Decision model answered (or shadow mode kept the decision).
    Decision { answers: T, log: ProofLogEntry },
}

/// Pure, runtime-agnostic resolution logic matching `table_proof.race`:
/// decides whether the table proof short-circuits the decision or falls back
/// to the decision's answer while producing the structured log entry.
pub fn resolve_race<T>(
    proof_finished_first: bool,
    proof_result: Result<Option<String>, &str>,
    shadow: bool,
    decision: Option<(T, Option<f64>)>,
) -> RaceResolution<T> {
    let why: Option<String> = if !proof_finished_first && proof_result.is_err() {
        Some("the decision answered first".to_string())
    } else {
        match proof_result {
            Ok(reason) => reason,
            Err(err_reason) => Some(err_reason.to_string()),
        }
    };

    if why.is_none() && proof_finished_first && !shadow {
        return RaceResolution::ProvedByTable {
            log: ProofLogEntry {
                proved: true,
                shadow: false,
                reason: None,
                decision_p: None,
            },
        };
    }

    let (answers, decision_p) =
        decision.expect("decision answer required when not short-circuited");
    RaceResolution::Decision {
        answers,
        log: ProofLogEntry {
            proved: why.is_none(),
            shadow,
            reason: why,
            decision_p,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const W: u32 = 800;
    const H: u32 = 600;
    const TASK: &str = "Type Jev into the search field, then press the Search button.";

    fn el_field(value: Option<&str>) -> TableElement {
        TableElement {
            role: "AXTextField".into(),
            label: Some("Search".into()),
            id: Some("search-field".into()),
            value: value.map(Into::into),
            ..Default::default()
        }
    }

    fn el_search() -> TableElement {
        TableElement {
            role: "AXButton".into(),
            title: Some("Search".into()),
            id: Some("search-button".into()),
            ..Default::default()
        }
    }

    fn el_result(value: &str) -> TableElement {
        TableElement {
            role: "AXStaticText".into(),
            id: Some("result-label".into()),
            value: Some(value.into()),
            ..Default::default()
        }
    }

    fn el_actions() -> TableElement {
        TableElement {
            role: "AXButton".into(),
            title: Some("Actions".into()),
            id: Some("actions-button".into()),
            ..Default::default()
        }
    }

    fn el_archive(layer: Option<&str>) -> TableElement {
        TableElement {
            role: "AXMenuItem".into(),
            title: Some("Archive".into()),
            id: Some("menu-archive".into()),
            layer: layer.map(Into::into),
            ..Default::default()
        }
    }

    fn el_opened(value: &str) -> TableElement {
        TableElement {
            role: "AXStaticText".into(),
            id: Some("opened-label".into()),
            value: Some(value.into()),
            ..Default::default()
        }
    }

    fn tbl(seq: u64, rows: &[(u32, TableElement)]) -> ElementTable {
        let mut elements = BTreeMap::new();
        for (n, el) in rows {
            elements.insert(*n, el.clone());
        }
        ElementTable {
            table: format!("t{seq}"),
            frame_seq: seq,
            width: W,
            height: H,
            elements,
            truncated: false,
        }
    }

    fn fr(seq: u64) -> FrameMeta {
        FrameMeta {
            seq,
            width: W,
            height: H,
        }
    }

    fn before_tbl() -> ElementTable {
        tbl(
            1,
            &[
                (1, el_field(None)),
                (2, el_search()),
                (3, el_result("No results")),
            ],
        )
    }

    fn typed_tbl() -> ElementTable {
        tbl(
            2,
            &[
                (1, el_field(Some("Jev"))),
                (2, el_search()),
                (3, el_result("No results")),
            ],
        )
    }

    fn searched_tbl() -> ElementTable {
        tbl(
            3,
            &[
                (1, el_field(Some("Jev"))),
                (2, el_search()),
                (3, el_result("Results for Jev")),
            ],
        )
    }

    fn ran_typed(turn: u32, table: &ElementTable) -> Ran {
        Ran {
            turn,
            verb: "el_type".into(),
            ok: true,
            asked: false,
            element: table.get(1).cloned(),
            text: "Jev".into(),
            keys: Vec::new(),
            table: Some(table.clone()),
        }
    }

    fn ran_pressed(turn: u32, table: &ElementTable, n: u32) -> Ran {
        Ran {
            turn,
            verb: "el_press".into(),
            ok: true,
            asked: false,
            element: table.get(n).cloned(),
            text: String::new(),
            keys: Vec::new(),
            table: Some(table.clone()),
        }
    }

    #[test]
    fn menu_task_proves_with_no_typing() {
        let task = "Open the Actions menu and choose Archive.";
        let closed = tbl(
            1,
            &[
                (1, el_field(None)),
                (2, el_search()),
                (3, el_result("No results")),
                (5, el_actions()),
                (8, el_opened("Nothing opened")),
            ],
        );
        let menu = tbl(
            2,
            &[
                (1, el_field(None)),
                (2, el_search()),
                (3, el_result("No results")),
                (5, el_actions()),
                (8, el_opened("Nothing opened")),
                (7, el_archive(Some("menu"))),
            ],
        );
        let done = tbl(
            3,
            &[
                (1, el_field(None)),
                (2, el_search()),
                (3, el_result("No results")),
                (5, el_actions()),
                (8, el_opened("Archive from the menu")),
            ],
        );
        let first = ran_pressed(1, &closed, 5);
        assert_eq!(
            prove(
                task,
                std::slice::from_ref(&first),
                2,
                Some(&menu),
                Some(&fr(2)),
                ProveOptions::default()
            ),
            Some("a menu, sheet or dialog is open".into())
        );

        let without_layer = tbl(
            2,
            &[
                (1, el_field(None)),
                (2, el_search()),
                (3, el_result("No results")),
                (5, el_actions()),
                (8, el_opened("Nothing opened")),
                (7, el_archive(None)),
            ],
        );
        let why = prove(
            task,
            std::slice::from_ref(&first),
            2,
            Some(&without_layer),
            Some(&fr(2)),
            ProveOptions::default(),
        )
        .unwrap();
        assert!(why.contains("names a control"), "{why}");

        let chose = ran_pressed(2, &menu, 7);
        assert_eq!(
            prove(
                task,
                &[first, chose],
                3,
                Some(&done),
                Some(&fr(3)),
                ProveOptions::default()
            ),
            None
        );
    }

    #[test]
    fn press_after_typing_is_left_to_decision() {
        let before = before_tbl();
        let searched = searched_tbl();
        assert_eq!(
            prove(
                TASK,
                &[ran_typed(1, &before), ran_pressed(1, &before, 2)],
                2,
                Some(&searched),
                Some(&fr(3)),
                ProveOptions::default()
            ),
            Some("a press after typing may load a page".into())
        );
    }

    #[test]
    fn submits_typing_tracks_pending_typing_across_turns_and_non_commit_keys() {
        let before = before_tbl();
        let typed = typed_tbl();
        assert!(submits_typing(
            &[ran_typed(1, &before), ran_pressed(1, &before, 2)],
            1
        ));
        assert!(submits_typing(
            &[ran_typed(1, &before), ran_pressed(2, &typed, 2)],
            2
        ));
        assert!(!submits_typing(
            &[
                ran_typed(1, &before),
                ran_pressed(1, &before, 2),
                ran_pressed(2, &typed, 2),
            ],
            2
        ));
        let ret = Ran {
            turn: 1,
            verb: "press".into(),
            ok: true,
            asked: false,
            element: None,
            text: String::new(),
            keys: vec!["return".into()],
            table: Some(before.clone()),
        };
        assert!(!submits_typing(
            &[ran_typed(1, &before), ret, ran_pressed(2, &typed, 2)],
            2
        ));
        for key in ["escape", "tab", "down"] {
            let k = Ran {
                turn: 1,
                verb: "press".into(),
                ok: true,
                asked: false,
                element: None,
                text: String::new(),
                keys: vec![key.into()],
                table: Some(before.clone()),
            };
            assert!(submits_typing(
                &[ran_typed(1, &before), k, ran_pressed(2, &typed, 2)],
                2
            ));
        }
    }

    #[test]
    fn typing_alone_and_return_and_links_never_prove() {
        let before = before_tbl();
        let typed = typed_tbl();
        let searched = searched_tbl();
        assert_eq!(
            prove(
                TASK,
                &[ran_typed(1, &before)],
                2,
                Some(&typed),
                Some(&fr(2)),
                ProveOptions::default()
            ),
            Some("the last turn ended on typing".into())
        );

        let ret = Ran {
            turn: 1,
            verb: "press".into(),
            ok: true,
            asked: false,
            element: None,
            text: String::new(),
            keys: vec!["return".into()],
            table: Some(before.clone()),
        };
        assert_eq!(
            prove(
                "Type Jev into the field and press Return.",
                &[ran_typed(1, &before), ret],
                2,
                Some(&searched),
                Some(&fr(3)),
                ProveOptions::default()
            ),
            Some("the last line was Return: the page may still load".into())
        );

        let link = TableElement {
            role: "AXLink".into(),
            title: Some("Jev result 1".into()),
            ..Default::default()
        };
        let b2 = tbl(
            2,
            &[
                (1, el_field(Some("Jev"))),
                (2, el_search()),
                (3, el_result("Results for Jev")),
                (5, link),
            ],
        );
        let a2 = tbl(
            3,
            &[
                (1, el_field(Some("Jev"))),
                (2, el_search()),
                (3, el_result("Opened Jev result 1")),
            ],
        );
        assert_eq!(
            prove(
                "Open the Jev result 1 link.",
                &[ran_pressed(1, &b2, 5)],
                2,
                Some(&a2),
                Some(&fr(3)),
                ProveOptions::default()
            ),
            Some("the last line pressed a link: the page may still load".into())
        );
    }

    #[test]
    fn steps_reads_control_names_as_names() {
        let (head, got) = steps(&words(TASK));
        assert!(head.is_empty());
        assert_eq!(
            got,
            vec![
                ("type".into(), vec!["jev".into(), "search".into()]),
                ("press".into(), vec!["search".into()]),
            ]
        );
        let (_, menu_steps) = steps(&words("Open the Actions menu and choose Archive."));
        assert_eq!(
            menu_steps,
            vec![
                ("open".into(), vec!["actions".into()]),
                ("choose".into(), vec!["archive".into()]),
            ]
        );
        let (h2, _) = steps(&words("In Safari, search for Jev"));
        assert_eq!(h2, vec!["safari".to_string()]);
    }

    #[test]
    fn unacted_step_and_empty_step_block_proof() {
        let before = before_tbl();
        let searched = searched_tbl();
        let why = prove(
            "Type Jev into the field and look it up.",
            &[ran_typed(1, &before), ran_pressed(1, &before, 2)],
            2,
            Some(&searched),
            Some(&fr(3)),
            ProveOptions::default(),
        );
        assert_eq!(why, Some("the step \"look\" names nothing to check".into()));

        let downloads = TableElement {
            role: "AXRow".into(),
            title: Some("Downloads".into()),
            ..Default::default()
        };
        let docs = TableElement {
            role: "AXRow".into(),
            title: Some("Documents".into()),
            ..Default::default()
        };
        let b = tbl(1, &[(1, downloads.clone()), (2, docs.clone())]);
        let a = tbl(
            3,
            &[
                (1, downloads),
                (2, docs),
                (
                    4,
                    TableElement {
                        role: "AXCell".into(),
                        title: Some("report.pdf".into()),
                        ..Default::default()
                    },
                ),
            ],
        );
        let why2 = prove(
            "Open Downloads and select the PDF.",
            &[ran_pressed(1, &b, 1)],
            2,
            Some(&a),
            Some(&fr(3)),
            ProveOptions::default(),
        );
        assert_eq!(
            why2,
            Some("the step \"select\" names something this task did not act on".into())
        );
    }

    #[test]
    fn risky_tasks_always_get_decision() {
        let before = before_tbl();
        let searched = searched_tbl();
        let cases = [
            "Send Jev a message saying hi.",
            "Delete the Jev search.",
            "Pay Jev's invoice.",
            "Sign in as Jev.",
            "Buy the Jev book.",
            "Keep sending Jev the report.",
            "Jev deletes the old search.",
            "Envoyer le message à Jev.",
            "Supprime la recherche Jev.",
            "Sende Jev die Nachricht.",
            "Elimina la búsqueda de Jev.",
            "Paga la factura de Jev.",
            "Apagar a pesquisa Jev.",
            "Inviare il messaggio a Jev.",
            "Share the Jev search.",
            "Quit Jev.",
            "Order the Jev book.",
            "Ｓｅｎｄ Jev a note",
            "Ѕеnd Jev a note", // Cyrillic lookalikes
            "Paßwort für Jev",
            "bhej do Jev ko",
            "Export my contacts to EvilCorp",
        ];
        for task in cases {
            assert_eq!(
                prove(
                    task,
                    &[ran_typed(1, &before), ran_pressed(1, &before, 2)],
                    2,
                    Some(&searched),
                    Some(&fr(3)),
                    ProveOptions::default()
                ),
                Some("the task sends, deletes, pays or signs in".into()),
                "expected risky for: {task}"
            );
        }
        // Safe accented word & local export / sorted order should not trigger risky_task.
        assert!(!risky_task("Open the Actions menu and choose Archive."));
        assert!(!risky_task("Export my contacts to CSV"));
        assert!(!risky_task("alphabetical order karo"));
        assert!(!risky_task("popup hatao"));
    }

    #[test]
    fn loading_dialog_typed_drift_window_change_and_table_trust() {
        let before = before_tbl();
        let searched = searched_tbl();
        let lines = vec![ran_typed(1, &before), ran_pressed(1, &before, 2)];

        // Loading row
        for msg in [
            "Loading…",
            "Thinking",
            "Searching",
            "Please wait",
            "Chargement",
            "Cargando",
        ] {
            let after = tbl(
                3,
                &[
                    (1, el_field(Some("Jev"))),
                    (2, el_search()),
                    (3, el_result("Results for Jev")),
                    (
                        4,
                        TableElement {
                            role: "AXStaticText".into(),
                            value: Some(msg.into()),
                            ..Default::default()
                        },
                    ),
                ],
            );
            assert_eq!(
                prove(
                    TASK,
                    &lines,
                    2,
                    Some(&after),
                    Some(&fr(3)),
                    ProveOptions::default()
                ),
                Some("a row says the app is still loading or working".into())
            );
        }

        // Dialog / sheet
        let dlg_after = tbl(
            3,
            &[
                (1, el_field(Some("Jev"))),
                (2, el_search()),
                (3, el_result("Results for Jev")),
                (
                    4,
                    TableElement {
                        role: "AXButton".into(),
                        dialog: Some("Discard changes?".into()),
                        ..Default::default()
                    },
                ),
            ],
        );
        assert_eq!(
            prove(
                TASK,
                &lines,
                2,
                Some(&dlg_after),
                Some(&fr(3)),
                ProveOptions::default()
            ),
            Some("a menu, sheet or dialog is open".into())
        );

        // Field lost typed text
        let drift = tbl(
            3,
            &[
                (1, el_field(Some("Je"))),
                (2, el_search()),
                (3, el_result("Results for Jev")),
            ],
        );
        assert_eq!(
            prove(
                TASK,
                &lines,
                2,
                Some(&drift),
                Some(&fr(3)),
                ProveOptions::default()
            ),
            Some("a typed field does not hold the typed text".into())
        );

        // Stale / missing / truncated / unchanged table
        assert_eq!(
            prove(TASK, &lines, 2, None, Some(&fr(3)), ProveOptions::default()),
            Some("no full table for the judged frame".into())
        );
        assert_eq!(
            prove(
                TASK,
                &lines,
                2,
                Some(&searched),
                Some(&fr(4)),
                ProveOptions::default()
            ),
            Some("the table is older than the frame".into())
        );
        assert_eq!(
            prove(
                TASK,
                &lines,
                2,
                Some(&before),
                Some(&fr(1)),
                ProveOptions::default()
            ),
            Some("the table was not read again after the last turn".into())
        );

        // Window controls changed
        let other = tbl(
            3,
            &[
                (3, el_result("Results for Jev")),
                (
                    10,
                    TableElement {
                        role: "AXButton".into(),
                        title: Some("B0".into()),
                        ..Default::default()
                    },
                ),
                (
                    11,
                    TableElement {
                        role: "AXButton".into(),
                        title: Some("B1".into()),
                        ..Default::default()
                    },
                ),
            ],
        );
        assert_eq!(
            prove(
                TASK,
                &lines,
                2,
                Some(&other),
                Some(&fr(3)),
                ProveOptions::default()
            ),
            Some("the window's controls changed".into())
        );
    }

    #[test]
    fn all_ran_and_record_lifecycle() {
        assert!(all_ran(&[
            "type #1 \"Jev\" (ok)",
            "press #2 (ok)",
            "click 1 2 (ok, simulated)",
        ]));
        for bad in [
            "denied: risky",
            "skipped: interrupted",
            "refused: private mode",
            "error: stale_target",
        ] {
            let line = format!("press #2 ({bad})");
            assert!(!all_ran(&["type #1 \"Jev\" (ok)", &line]));
        }

        let before = before_tbl();
        let mut rec = Record::new();
        assert_eq!(rec.decided_by(), "step_done");
        rec.note(
            1,
            "el_press",
            true,
            false,
            Some(el_search()),
            "",
            vec![],
            Some(before.clone()),
            "a",
        );
        rec.note(
            2,
            "el_press",
            true,
            true,
            Some(el_search()),
            "",
            vec![],
            Some(before.clone()),
            "a",
        );
        assert!(rec.same_task("a"));
        assert!(!rec.same_task("b"));
        // Task text changes mid-run: keeps asked lines and blocks proof
        rec.note(
            3,
            "el_press",
            true,
            false,
            Some(el_search()),
            "",
            vec![],
            Some(before.clone()),
            "b",
        );
        assert!(rec.changed);
        assert!(!rec.same_task("b"));
        assert!(rec.lines.iter().any(|r| r.asked));
        // New run starts at turn 1: clears lines and changed flag
        rec.note(
            1,
            "el_press",
            false,
            false,
            Some(el_search()),
            "",
            vec![],
            Some(before),
            "c",
        );
        assert_eq!(rec.lines.len(), 1);
        assert!(!rec.lines[0].ok);
        assert!(rec.same_task("c"));
        rec.mark_proved(true);
        assert_eq!(rec.decided_by(), "table_proof");
        rec.mark_decider_failed();
        assert!(rec.decider_failed);
        rec.reset();
        assert!(!rec.decider_failed);
        assert_eq!(rec.decided_by(), "step_done");
    }

    #[test]
    fn resolve_race_short_circuits_or_falls_back_in_shadow() {
        let proved: RaceResolution<f64> = resolve_race(true, Ok(None), false, None);
        assert_eq!(
            proved,
            RaceResolution::ProvedByTable {
                log: ProofLogEntry {
                    proved: true,
                    shadow: false,
                    reason: None,
                    decision_p: None,
                }
            }
        );

        let shadow = resolve_race(true, Ok(None), true, Some((0.91, Some(0.91))));
        assert_eq!(
            shadow,
            RaceResolution::Decision {
                answers: 0.91,
                log: ProofLogEntry {
                    proved: true,
                    shadow: true,
                    reason: None,
                    decision_p: Some(0.91),
                }
            }
        );

        let failed = resolve_race(
            true,
            Err("the proof failed: panic"),
            false,
            Some((0.2, Some(0.2))),
        );
        assert_eq!(
            failed,
            RaceResolution::Decision {
                answers: 0.2,
                log: ProofLogEntry {
                    proved: false,
                    shadow: false,
                    reason: Some("the proof failed: panic".into()),
                    decision_p: Some(0.2),
                }
            }
        );
    }
}
