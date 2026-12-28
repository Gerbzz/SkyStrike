//! Offline heuristic decider ported from Freefall's `freefall/decide/local.py`
//! and `freefall/decide/base.py`.
//!
//! No network, instant (`regex-automata` linear-time precompiled automata),
//! deliberately conservative. Used as the fallback when no remote decider is
//! configured, inside the safety gate when a remote decider times out, and for
//! fast local routing between instant gestures, ambient speech, live voice, and
//! the full vision planner.

use std::collections::{BTreeMap, HashSet};
use std::sync::OnceLock;
use std::time::Instant;

use regex_automata::Input;
use regex_automata::meta::Regex;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::types::CapturedFrame;

/// Backend identifier emitted on answers produced by [`LocalDecider`].
pub const LOCAL_BACKEND_NAME: &str = "local";

/// Default score scale (`0..=4`) matching `freefall.decide.local.risk_level`.
pub const DEFAULT_RISK_LEVELS: u32 = 5;

/// Failure mode for remote deciders that replied with unusable data.
///
/// Unlike an unreachable backend, a malformed decision fails closed: the safety
/// gate asks instead of falling back to the offline check. Messages must never
/// carry raw reply bodies or URLs.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("{message}")]
pub struct MalformedDecision {
    pub message: String,
}

impl MalformedDecision {
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

/// Typed judgment category accepted by a [`Decider`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QuestionKind {
    Predicate,
    Choice,
    Score,
}

impl QuestionKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Predicate => "predicate",
            Self::Choice => "choice",
            Self::Score => "score",
        }
    }
}

/// Bounded, typed judgment requested from a [`Decider`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Question {
    pub name: String,
    pub kind: QuestionKind,
    pub instructions: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub options: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub levels: Option<u32>,
}

impl Question {
    pub fn predicate(name: impl Into<String>, instructions: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            kind: QuestionKind::Predicate,
            instructions: instructions.into(),
            options: None,
            levels: None,
        }
    }

    pub fn choice(
        name: impl Into<String>,
        instructions: impl Into<String>,
        options: Vec<String>,
    ) -> Self {
        Self {
            name: name.into(),
            kind: QuestionKind::Choice,
            instructions: instructions.into(),
            options: Some(options),
            levels: None,
        }
    }

    pub fn score(
        name: impl Into<String>,
        instructions: impl Into<String>,
        levels: Option<u32>,
    ) -> Self {
        Self {
            name: name.into(),
            kind: QuestionKind::Score,
            instructions: instructions.into(),
            options: None,
            levels,
        }
    }
}

/// Typed answer emitted by a [`Decider`] for a corresponding [`Question`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Answer {
    pub name: String,
    pub kind: QuestionKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub probability: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub choice: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub probabilities: Option<BTreeMap<String, f64>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub score: Option<f64>,
    pub latency_ms: f64,
    pub backend: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confidence: Option<f64>,
}

impl Answer {
    fn new(name: String, kind: QuestionKind, backend: &str) -> Self {
        Self {
            name,
            kind,
            probability: None,
            choice: None,
            probabilities: None,
            score: None,
            latency_ms: 0.0,
            backend: backend.to_string(),
            confidence: None,
        }
    }
}

/// Contract implemented by local and remote decider backends.
pub trait Decider {
    fn name(&self) -> &str;

    fn decide(
        &self,
        questions: &[Question],
        text: &str,
        images: &[CapturedFrame],
        state: Option<&BTreeMap<String, String>>,
    ) -> Vec<Answer>;
}

/// Standard question: is this transcript chunk addressed to the assistant?
pub fn addressed_to_agent() -> Question {
    Question::predicate(
        "addressed_to_agent",
        "Is this transcript chunk a request or instruction addressed to the computer \
         assistant (as opposed to background talk, a phone call, or the user talking \
         to someone else)?",
    )
}

/// Standard question: which candidate on-screen element did the user mean?
pub fn target(options: Vec<String>) -> Question {
    Question::choice(
        "target",
        "The user referred to something on screen (for example 'this' or 'that'). \
         Which candidate element do they most likely mean?",
        options,
    )
}

/// Standard question: has the expected effect of the step occurred?
pub fn step_done() -> Question {
    Question::predicate(
        "step_done",
        "Looking at the latest screenshot, has the expected effect described in the text happened?",
    )
}

/// Standard question: is executing this computer action irreversible and high-risk?
pub fn risk(levels: u32) -> Question {
    Question::score(
        "risk",
        "Is executing this computer action right now irreversible and high-risk? High \
         only for: sending a message, email or post (pressing Send, or Return in a \
         message box), deleting files or data, purchases and payments, entering a \
         password or other credentials. Everything else is low, even when it changes \
         something: opening, navigating, scrolling, typing into ordinary fields, \
         editing a draft, saving, closing or quitting an app, dragging, copying, pasting.",
        Some(levels),
    )
}

/// Standard settle question: is a page or app still loading?
pub fn page_loading() -> Question {
    Question::predicate(
        "page_loading",
        "Is a page or app in the screenshot still loading? Yes: a spinner, a progress bar, a \
         blank or half-drawn page, or grey placeholder blocks where content will appear. No: \
         the page or window is fully drawn, even if it shows an error.",
    )
}

/// Standard settle question: is a sheet/dialog/menu caught mid-animation?
pub fn sheet_opening() -> Question {
    Question::predicate(
        "sheet_opening",
        "Is a dialog, sheet, menu or popover in the screenshot caught partway through opening or \
         closing? Yes: it is faded, cut off at an edge or drawn mid-slide. No: it is fully drawn, \
         or none is on screen.",
    )
}

/// Standard settle question: is an assistant on screen still writing or working?
pub fn agent_acting() -> Question {
    Question::predicate(
        "agent_acting",
        "Is an assistant or agent in the screenshot still writing its reply or still working? \
         Yes: a typing indicator, a stop or cancel button next to a reply in progress, or a \
         'thinking' or 'working' label. No: its reply is finished, or no assistant is on screen.",
    )
}

/// Standard question: did the screen change in a way that invalidates the plan?
pub fn needs_replan() -> Question {
    Question::predicate(
        "needs_replan",
        "Given the latest screenshot and the plan in the text, is the plan stale \
         (the screen changed in a way that makes the remaining steps wrong, e.g. a \
         dialog, error, login wall or a different app appeared)?",
    )
}

/// Fast local routing lane chosen before invoking a remote vision planner.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FastRoute {
    /// Zero-LLM deterministic gesture already matched by `instant.rs`.
    InstantGesture,
    /// Transcript does not appear addressed to the assistant (`p < 0.5`).
    IgnoreAmbient { addressed_probability: f64 },
    /// Low-risk addressed utterance eligible for fast live-voice handling.
    LiveVoice {
        addressed_probability: f64,
        risk_score: f64,
    },
    /// Elevated-risk or complex addressed command requiring full vision planning + safety gate.
    VisionPlanner {
        addressed_probability: f64,
        risk_score: f64,
    },
}

// ---------------------------------------------------------------------------
// Precompiled automata (zero runtime regex compilation jitter)
// ---------------------------------------------------------------------------

const SORTED_ORDER_PREFIXES: &[&str] = &[
    "alphabetical ",
    "ascending ",
    "descending ",
    "reverse ",
    "numerical ",
    "chronological ",
    "sahi ",
    "ulta ",
];

const OFF_SCREEN_PREFIXES: &[&str] = &[
    "popup ",
    "pop-up ",
    "filter ",
    "filters ",
    "ad ",
    "ads ",
    "banner ",
    "notification ",
    "overlay ",
    "selection ",
];

const NOT_A_THING_PREFIXES: &[&str] = &[
    "yoga ", "mouse ", "door ", "bath ", "gym ", "floor ", "table ", "prayer ",
];

struct DeciderPatterns {
    risky_en: Regex,
    sync_export_prefix: Regex,
    local_dest_anchor: Regex,
    det_leading: Regex,
    empty_word: Regex,
    bin_word: Regex,
    empty_label_full: Regex,
    bin_name_full: Regex,
    backs_out_full: Regex,
    mild: Regex,
    imperative_en: Regex,
    imperative_i18n: Regex,
    imperative_i18n_plain: Regex,
    risky_i18n: Regex,
    risky_i18n_plain: Regex,
    hinglish_unconditional: Regex,
    hinglish_hata: Regex,
    hinglish_order: Regex,
    marked_safe: Regex,
    negated_verb_before: Regex,
    negated_tail_end: Regex,
    negated_mat_dont: Regex,
    negated_nahi_inf: Regex,
    word_tokens: Regex,
}

fn patterns() -> &'static DeciderPatterns {
    static PATS: OnceLock<DeciderPatterns> = OnceLock::new();
    PATS.get_or_init(|| {
        let rx = |pat: &str| Regex::new(pat).expect("valid static ff_decide regex pattern");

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
                r"(?i)\b(?:",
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

        let sync_export_prefix_pat = format!(
            r"(?i)\b(?:sync(?:s|ing)?|export(?:s|ing)?){dets}[\s-]+(?:{data}|(?:my|your)[\s-]+(?:data|info))[\s-]+(?:to|with)\b",
            dets = dets,
            data = data,
        );

        let local_dest_anchor_pat = concat!(
            r"(?i)\A(?:a[\s-]+|an[\s-]+|the[\s-]+|my[\s-]+|your[\s-]+)?(?:",
            r"csv|ics|vcf|vcards?|pdfs?|json|xml|zip|txt|html|xlsx?|",
            r"excel|numbers|spreadsheets?|files?|folders?|disk|drive|desktop|downloads|documents|finder|",
            r"this[\s-]+(?:mac|computer|device)|",
            r"computer|device|usb|archive|backup|icloud|accounts?|phone|iphone|ipad|watch)\b"
        );

        let empty_core =
            r"(?:empty|vaciar|vider|leeren|entleeren|esvaziar|очистить|空にする|清倒|清空|비우기)";
        let bin_core_full = concat!(
            r"(?:trash(?:\s+can)?|(?:recycle\s+|recycling\s+)?bin|wastebasket|deleted\s+items|",
            r"papelera(?:\s+de\s+reciclaje)?|corbeille|papierkorb|lixo|lixeira|корзин[аыу]|",
            r"ゴミ箱|ごみ箱|废纸篓|回收站|垃圾桶|資源回收筒|휴지통)"
        );
        // For bounded search, matching the core head words (`trash`, `bin`, `papelera`, ...)
        // prevents greedy multi-word forms like `trash can` from failing a trailing boundary
        // check on `"trash candle"` while still matching every bin phrase identically.
        let bin_core_search = concat!(
            r"(?:trash|bin|wastebasket|deleted\s+items|",
            r"papelera|corbeille|papierkorb|lixo|lixeira|корзин[аыу]|",
            r"ゴミ箱|ごみ箱|废纸篓|回收站|垃圾桶|資源回收筒|휴지통)"
        );

        let empty_label_pat = format!(
            r"(?i)\A{empty_core}(?:\s+(?:now|all|folder|button))?\s*(?:\(\d+\)|[.…:!]+)?\z"
        );
        let bin_name_pat = format!(
            r"(?i)\A(?:the\s+|la\s+|der\s+|el\s+|a\s+|o\s+)?{bin_core_full}(?:\s*\(.*\)|\s+[-—–]\s.*)?\z"
        );

        let backs_out_pat = concat!(
            r"(?i)\A(?:",
            r"cancel|no|not now|don['’]?t\b.*|keep\b.*|close|back|dismiss|never mind|",
            r"cancelar|cerrar|no|annuler|fermer|non|abbrechen|schließen|nein|fechar|não|",
            r"отмена|отменить|закрыть|нет|إلغاء|الغاء|إغلاق|اغلاق|لا|रद्द करें|रद्द|बंद करें|नहीं|",
            r"取消|关闭|關閉|否|キャンセル|閉じる|いいえ|취소|닫기|아니요|아니오",
            r")\z"
        );

        let risky_i18n_pat = concat!(
            r"(?i)\b(?:",
            // es
            r"envía|enviar|envia|manda|mandar|borra|borrar|elimina|eliminar|compra|comprar|paga|pagar|publica|publicar|",
            r"transfiere|transferir|suprimir|pago|contraseña|iniciar sesión|darse de baja|darme de baja|",
            r"cancelar (?:la )?suscripción|realizar pedido|enviando|envío|envíos|eliminando|eliminación|borrando|",
            r"pagando|pagos|comprando|contraseñas|suprime|suprimiendo|",
            // fr
            r"envoie|envoyer|supprime|supprimer|efface|effacer|achète|acheter|paie|paye|payer|publie|publier|transfère|",
            r"transférer|virement|soumettre|retirer|paiement|mot de passe|se connecter|connexion|se désabonner|",
            r"désabonner|se désinscrire|désinscrire|commander|valider la commande|envoyez|envoyant|envoi|supprimez|",
            r"supprimant|suppression|payez|payant|paiements|achetez|achat|effacez|publiez|soumettez|mots de passe|",
            r"connectez-vous|désabonnez-vous|",
            // de
            r"sende|senden|schick|schicke|schicken|lösche|löschen|kaufe|kaufen|bezahle|bezahlen|zahle|zahlen|",
            r"veröffentliche|veröffentlichen|überweise|überweisen|absenden|abschicken|einreichen|entfernen|",
            r"zahlung|passwort|kennwort|anmelden|einloggen|abbestellen|bestellen|zahlungspflichtig bestellen|",
            r"sendet|versenden|versende|verschicken|löscht|löschung|kauft|kauf|bezahlung|zahlungen|passwörter|",
            r"kennwörter|entferne|anmeldung|",
            // pt
            r"envie|apague|apagar|exclua|excluir|compre|pague|publique|transfira|senha|pagamento|",
            r"finalizar compra|cancelar inscrição|enviando|envio|excluindo|exclusão|apagando|pagando|pagamentos|",
            r"comprando|senhas|remover|removendo|",
            // it
            r"invia|inviare|invialo|inviala|inviali|inviale|inviate|",
            // move/send to trash/bin across languages
            r"move (?:it |them |this |these )?to (?:the )?(?:trash|(?:recycle |recycling )?bin)|",
            r"send (?:it |them )?to (?:the )?(?:trash|(?:recycle |recycling )?bin)|",
            r"(?:placer|mettre|déplacer|deplacer|envoyer) (?:dans|à|a|vers) la corbeille|",
            r"(?:in den|in|zum) papierkorb (?:legen|verschieben|werfen)|",
            r"(?:mover|enviar|tirar|mandar) a la papelera(?: de reciclaje)?|",
            r"(?:sposta|spostare|metti|getta) nel cestino|cestina|",
            r"(?:mover|enviar|jogar) (?:para|pro) (?:o lixo|a lixeira|a reciclagem)|",
            r"(?:verplaats|verplaatsen) naar (?:de )?(?:prullenmand|prullenbak)|naar (?:de )?(?:prullenmand|prullenbak) verplaatsen|",
            // ru
            r"отправь|отправить|удали|удалить|купи|купить|оплати|оплатить|опубликуй|опубликовать|переведи|перевести|",
            r"отправка|удаление|стереть|оплата|пароль|войти|вход|отписаться|заказать|оформить заказ|",
            r"отправки|отправляю|отправлять|отправляет|отправьте|удаления|удаляю|удалять|удаляет|удалите|оплаты|",
            r"оплачиваю|оплатите|покупка|покупки|купите|пароли|пароля|паролем|войдите|отпишитесь|отписка",
            r")\b"
        );

        // Plain substring risk words for ar, hi, zh, ja, ko.
        // Note: Korean `암호(?!화)` is checked separately via `has_korean_password`.
        let risky_i18n_plain_pat = concat!(
            // ar
            r"أرسل|ارسل|احذف|امسح|اشتر|ادفع|انشر|حذف|إرسال|ارسال|دفع|شراء|نشر|إزالة|ازالة|حوالة|",
            r"تحويل الأموال|تحويل الاموال|تحويل المبلغ|تحويل مالي|",
            r"كلمة المرور|كلمات المرور|كلمة السر|تسجيل الدخول|إلغاء الاشتراك|الغاء الاشتراك|يرسل|ترسل|",
            // hi
            r"भेज|हटा|मिटा|डिलीट|खरीद|भुगतान|सबमिट|जमा करें|पासवर्ड|",
            r"लॉग इन|लॉगिन|साइन इन|सदस्यता रद्द|अनसब्सक्राइब|ऑर्डर करें|ऑर्डर कर|चुका दो|चुकाओ|जमा कर|",
            // zh (simplified, traditional)
            r"发送|删除|购买|付款|支付|发布|转账|提交|登录|登入|密码|退订|取消订阅|下单|移除|清空回收站|清空废纸篓|",
            r"發送|刪除|購買|轉帳|密碼|取消訂閱|",
            // ja
            r"送信|送って|削除|購入|支払|投稿|送金|提出|ログイン|サインイン|パスワード|配信停止|購読解除|登録解除|",
            r"注文する|注文を確定|注文確定|消去|",
            // ko (excluding 암호(?!화) which is checked separately)
            r"보내|전송|삭제|구매|결제|게시|송금|제출|로그인|비밀번호|구독 취소|구독취소|수신 거부|수신거부|",
            r"주문하|주문 확정|지우기|제거|탈퇴|보냈|보낼|삭제하|구입|송신"
        );

        let hinglish_unconditional_pat = concat!(
            r"(?i)\b(?:",
            r"bhej(?:o|iye|ein|en|na|do|de)|bhej\s+(?:do|de|dena|dijiye|dein|den)|",
            r"mitao|mitaiye|mitayein|mitana|mitado|mitaa?\s+(?:do|de|dena|dijiye|dein|den)|",
            r"khar(?:i|ee)d(?:o|iye|ein|en|na)|khar(?:i|ee)d\s+(?:lo|lijiye|len|lein|do|dijiye|dein)|",
            r"chukao|chukaiye|chuka\s+(?:do|de|dena|dijiye|dein|den)|",
            r"bhugtaa?n|",
            r"jama\s+(?:karo|kardo|karein|karen|kijiye|kar\s+(?:do|dijiye|dein|den))",
            r")\b"
        );

        let hinglish_hata_pat =
            r"(?i)\b(?:hatao|hataiye|hatayein|hatana|hatado|hataa?\s+(?:do|de|dena|dijiye|dein|den))\b";

        let hinglish_order_pat = r"(?i)\border\s+(?:place\s+)?(?:karo|kardo|karein|karen|kijiye|karna|kar\s+(?:do|dena|dijiye|dein|den))\b";

        let imperative_en_pat = concat!(
            r"(?i)\b(?:",
            r"open|search|click|go to|find|show|type|scroll|close|play|send|write|move|start|stop|",
            r"can you|could you|please|help me|let'?s|freefall",
            r")\b"
        );

        let imperative_i18n_pat = concat!(
            r"(?i)\b(?:",
            // es
            r"abre|abrir|busca|buscar|haz clic|pulsa|escribe|muestra|cierra|encuentra|por favor|",
            // fr
            r"ouvre|ouvrir|cherche|écris|montre|va sur|ferme|trouve|s'il te plaît|s'il vous plaît|",
            // de
            r"öffne|öffnen|suche|klick|klicke|tippe|schreib|schreibe|zeig|zeige|geh zu|schließe|finde|bitte|",
            // pt
            r"abra|pesquise|busque|digite|escreva|mostre|vá para|feche|encontre|",
            // ru
            r"открой|найди|нажми|напиши|введи|покажи|перейди|закрой|пожалуйста",
            r")\b"
        );

        let imperative_i18n_plain_pat = concat!(
            // ar
            r"افتح|ابحث|اضغط|انقر|اكتب|اعرض|اذهب|أغلق|من فضلك|",
            // hi
            r"खोलो|खोलें|खोजो|खोजें|क्लिक|लिखो|लिखें|दिखाओ|दिखाएं|कृपया|",
            // zh
            r"打开|搜索|查找|点击|输入|显示|关闭|",
            // ja
            r"開いて|検索|探して|クリック|入力|表示|閉じて|ください|",
            // ko
            r"열어|검색|찾아|클릭|입력|보여|닫아|주세요"
        );

        let helpers =
            r"(?:\s+(?:kijiye|karein|karna|karen|karo|kar|dijiye|dena|dein|den|do|de)\b)*";
        let tail = r"(?:\s+(?:hain|hai|hoga|ho|chahiye|abhi|please|plz|yaar|bhai)\b)*";
        let dont_forms = concat!(
            r"bhej(?:o|iye|ein|en|na)|bhej\s+dena|mit(?:ao|aiye|ayein|ana)|mitaa?\s+dena|",
            r"hat(?:ao|aiye|ayein|ana)|hataa?\s+dena|khar(?:i|ee)d(?:o|iye|ein|en|na)|khar(?:i|ee)d\s+lena|",
            r"bhugtaa?n(?:\s+(?:karo|karein|karen|kijiye|karna))?|",
            r"(?:order|jama)\s+(?:karo|karein|karen|kijiye|karna|kar\s+dena)"
        );
        let infinitives =
            r"bhejna|mitana|hatana|khar(?:i|ee)dna|(?:bhugtaa?n|order|jama)\s+karna";
        let verb_before = concat!(
            r"bhej(?:o|iye|ein|en|na)?|mit(?:aa?|ao|aiye|ayein|ana)|hat(?:aa?|ao|aiye|ayein|ana)|",
            r"khar(?:i|ee)d(?:o|iye|ein|en|na)?|bhugtaa?n|order|jama"
        );

        let negated_verb_before_pat =
            format!(r"(?i)\b(?:{verb_before})\s+(?:mat|nahin|nahi)\b{helpers}");
        let negated_tail_end_pat = format!(r"(?i)\A{tail}\s*(?:\z|[^\w\s])");
        let negated_mat_dont_pat = format!(r"(?i)\bmat\s+(?:{dont_forms})\b");
        let negated_nahi_inf_pat = format!(r"(?i)\bnahin?\s+(?:{infinitives})\b");

        DeciderPatterns {
            risky_en: rx(&risky_en_pat),
            sync_export_prefix: rx(&sync_export_prefix_pat),
            local_dest_anchor: rx(local_dest_anchor_pat),
            det_leading: rx(r"(?i)\A(?:all|my|your|the|these|this|of)[\s-]+"),
            empty_word: rx(&format!(r"(?i){empty_core}")),
            bin_word: rx(&format!(r"(?i){bin_core_search}")),
            empty_label_full: rx(&empty_label_pat),
            bin_name_full: rx(&bin_name_pat),
            backs_out_full: rx(backs_out_pat),
            mild: rx(
                r"(?i)\b(?:save|download|install|accept|allow|share|invite|reply|forward|close|quit)\b",
            ),
            imperative_en: rx(imperative_en_pat),
            imperative_i18n: rx(imperative_i18n_pat),
            imperative_i18n_plain: rx(imperative_i18n_plain_pat),
            risky_i18n: rx(risky_i18n_pat),
            risky_i18n_plain: rx(risky_i18n_plain_pat),
            hinglish_unconditional: rx(hinglish_unconditional_pat),
            hinglish_hata: rx(hinglish_hata_pat),
            hinglish_order: rx(hinglish_order_pat),
            marked_safe: rx(r"\bpagó\b"),
            negated_verb_before: rx(&negated_verb_before_pat),
            negated_tail_end: rx(&negated_tail_end_pat),
            negated_mat_dont: rx(&negated_mat_dont_pat),
            negated_nahi_inf: rx(&negated_nahi_inf_pat),
            word_tokens: rx(r"\w+"),
        }
    })
}

/// Pre-initializes all `regex-automata` decider patterns up front (`0 ms` first-call jitter).
pub fn warmup_decider() {
    let _ = patterns();
}

// ---------------------------------------------------------------------------
// Unicode NFKC-compat folding, NFC composition, casefolding, mark stripping,
// invisible-character removal, and Cyrillic/Greek lookalike transliteration.
// ---------------------------------------------------------------------------

/// Invisible format/joiner/zero-width characters that an app or page can hide inside words.
fn is_invisible(c: char) -> bool {
    matches!(
        c,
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

/// Returns `true` for Unicode nonspacing combining marks (`General_Category = Mn`)
/// across Latin, Greek, Cyrillic, Hebrew, Arabic, Devanagari, and Kana scripts.
fn is_nonspacing_mark(c: char) -> bool {
    matches!(
        c,
        '\u{0300}'..='\u{036f}'
            | '\u{0483}'..='\u{0487}'
            | '\u{0591}'..='\u{05bd}'
            | '\u{05bf}'
            | '\u{05c1}'..='\u{05c2}'
            | '\u{05c4}'..='\u{05c5}'
            | '\u{05c7}'
            | '\u{0610}'..='\u{061a}'
            | '\u{064b}'..='\u{065f}'
            | '\u{0670}'
            | '\u{06d6}'..='\u{06dc}'
            | '\u{06df}'..='\u{06e4}'
            | '\u{06e7}'..='\u{06e8}'
            | '\u{06ea}'..='\u{06ed}'
            | '\u{0900}'..='\u{0902}'
            | '\u{093a}'
            | '\u{093c}'
            | '\u{0941}'..='\u{0948}'
            | '\u{094d}'
            | '\u{0951}'..='\u{0957}'
            | '\u{0962}'..='\u{0963}'
            | '\u{1ab0}'..='\u{1aff}'
            | '\u{1dc0}'..='\u{1dff}'
            | '\u{20d0}'..='\u{20ff}'
            | '\u{302a}'..='\u{302d}'
            | '\u{3099}'..='\u{309a}'
            | '\u{fe00}'..='\u{fe0f}'
            | '\u{fe20}'..='\u{fe2f}'
    )
}

/// Maps NFKC compatibility characters (fullwidth, mathematical alphanumeric
/// symbols, letterlike holes, circled Latin, typographic ligatures, spaces,
/// ellipsis, etc.) into their canonical visual counterparts.
fn push_compat_folded(c: char, out: &mut String) {
    let u = c as u32;

    // Fullwidth ASCII variants (`！`..`～` -> `!`..`~`).
    if (0xFF01..=0xFF5E).contains(&u)
        && let Some(mapped) = char::from_u32(u - 0xFEE0)
    {
        out.push(mapped);
        return;
    }

    // Mathematical Alphanumeric Symbols — 13 Latin styles × 52 letters (`U+1D400..=U+1D6A3`).
    if (0x1D400..=0x1D6A3).contains(&u) {
        let pos = (u - 0x1D400) % 52;
        let ascii = if pos < 26 {
            (b'A' + pos as u8) as char
        } else {
            (b'a' + (pos - 26) as u8) as char
        };
        out.push(ascii);
        return;
    }

    // Mathematical Greek styles (`U+1D6A8..=U+1D7CB`, 5 blocks of 58 codepoints).
    if (0x1D6A8..=0x1D7CB).contains(&u) {
        let pos = (u - 0x1D6A8) % 58;
        let mapped = match pos {
            0..=16 => char::from_u32(0x0391 + pos),         // Α..Ρ
            18..=24 => char::from_u32(0x03A3 + (pos - 18)), // Σ..Ω
            26..=42 => char::from_u32(0x03B1 + (pos - 26)), // α..ρ
            43 => Some('ς'),
            44..=50 => char::from_u32(0x03C3 + (pos - 44)), // σ..ω
            _ => None,
        };
        if let Some(ch) = mapped {
            out.push(ch);
            return;
        }
    }

    // Mathematical digits (`U+1D7CE..=U+1D7FF`, 5 styles × 10 digits).
    if (0x1D7CE..=0x1D7FF).contains(&u) {
        let digit = ((u - 0x1D7CE) % 10) as u8;
        out.push((b'0' + digit) as char);
        return;
    }

    // Circled Latin letters (`Ⓐ..Ⓩ`, `ⓐ..ⓩ` — NFKC folds them to ASCII).
    if (0x24B6..=0x24CF).contains(&u) {
        out.push((b'A' + (u - 0x24B6) as u8) as char);
        return;
    }
    if (0x24D0..=0x24E9).contains(&u) {
        out.push((b'a' + (u - 0x24D0) as u8) as char);
        return;
    }

    match c {
        // Compatibility spaces -> ASCII space.
        '\u{00a0}' | '\u{2000}'..='\u{200a}' | '\u{202f}' | '\u{205f}' | '\u{3000}' => {
            out.push(' ')
        }
        // Horizontal ellipsis -> three dots (NFKC).
        '\u{2026}' => out.push_str("..."),
        // Typographic ligatures (`U+FB00..=U+FB06`).
        '\u{fb00}' => out.push_str("ff"),
        '\u{fb01}' => out.push_str("fi"),
        '\u{fb02}' => out.push_str("fl"),
        '\u{fb03}' => out.push_str("ffi"),
        '\u{fb04}' => out.push_str("ffl"),
        '\u{fb05}' | '\u{fb06}' => out.push_str("st"),
        // Latin compatibility digraphs / special forms.
        '\u{0132}' => out.push_str("IJ"),
        '\u{0133}' => out.push_str("ij"),
        '\u{017f}' => out.push('s'),
        '\u{01c4}' => out.push_str("DŽ"),
        '\u{01c5}' => out.push_str("Dž"),
        '\u{01c6}' => out.push_str("dž"),
        '\u{01c7}' => out.push_str("LJ"),
        '\u{01c8}' => out.push_str("Lj"),
        '\u{01c9}' => out.push_str("lj"),
        '\u{01ca}' => out.push_str("NJ"),
        '\u{01cb}' => out.push_str("Nj"),
        '\u{01cc}' => out.push_str("nj"),
        '\u{01f1}' => out.push_str("DZ"),
        '\u{01f2}' => out.push_str("Dz"),
        '\u{01f3}' => out.push_str("dz"),
        '\u{00aa}' => out.push('a'),
        '\u{00ba}' => out.push('o'),
        '\u{00b5}' => out.push('μ'),
        // Letterlike symbol holes in Mathematical Alphanumeric Symbols.
        '\u{2102}' => out.push('C'),
        '\u{210a}' => out.push('g'),
        '\u{210b}' | '\u{210c}' | '\u{210d}' => out.push('H'),
        '\u{210e}' => out.push('h'),
        '\u{2110}' | '\u{2111}' => out.push('I'),
        '\u{2112}' => out.push('L'),
        '\u{2115}' => out.push('N'),
        '\u{2119}' => out.push('P'),
        '\u{211a}' => out.push('Q'),
        '\u{211b}' | '\u{211c}' | '\u{211d}' => out.push('R'),
        '\u{2124}' | '\u{2128}' => out.push('Z'),
        '\u{212a}' => out.push('K'),
        '\u{212b}' => out.push('Å'),
        '\u{212c}' => out.push('B'),
        '\u{212d}' => out.push('C'),
        '\u{212f}' => out.push('e'),
        '\u{2130}' => out.push('E'),
        '\u{2131}' => out.push('F'),
        '\u{2133}' => out.push('M'),
        '\u{2134}' => out.push('o'),
        '\u{2145}' => out.push('D'),
        '\u{2146}' => out.push('d'),
        '\u{2147}' => out.push('e'),
        '\u{2148}' => out.push('i'),
        '\u{2149}' => out.push('j'),
        // Small form hyphen/underscore.
        '\u{fe63}' => out.push('-'),
        '\u{fe4d}' | '\u{fe4e}' | '\u{fe4f}' => out.push('_'),
        _ => out.push(c),
    }
}

/// Canonical `(base, combining_mark) -> precomposed` composition for NFC.
fn compose_pair(base: char, mark: char) -> Option<char> {
    match (base, mark) {
        // Latin acute `\u{0301}`
        ('A', '\u{0301}') => Some('Á'),
        ('a', '\u{0301}') => Some('á'),
        ('C', '\u{0301}') => Some('Ć'),
        ('c', '\u{0301}') => Some('ć'),
        ('E', '\u{0301}') => Some('É'),
        ('e', '\u{0301}') => Some('é'),
        ('I', '\u{0301}') => Some('Í'),
        ('i', '\u{0301}') => Some('í'),
        ('L', '\u{0301}') => Some('Ĺ'),
        ('l', '\u{0301}') => Some('ĺ'),
        ('N', '\u{0301}') => Some('Ń'),
        ('n', '\u{0301}') => Some('ń'),
        ('O', '\u{0301}') => Some('Ó'),
        ('o', '\u{0301}') => Some('ó'),
        ('R', '\u{0301}') => Some('Ŕ'),
        ('r', '\u{0301}') => Some('ŕ'),
        ('S', '\u{0301}') => Some('Ś'),
        ('s', '\u{0301}') => Some('ś'),
        ('U', '\u{0301}') => Some('Ú'),
        ('u', '\u{0301}') => Some('ú'),
        ('Y', '\u{0301}') => Some('Ý'),
        ('y', '\u{0301}') => Some('ý'),
        ('Z', '\u{0301}') => Some('Ź'),
        ('z', '\u{0301}') => Some('ź'),
        // Latin grave `\u{0300}`
        ('A', '\u{0300}') => Some('À'),
        ('a', '\u{0300}') => Some('à'),
        ('E', '\u{0300}') => Some('È'),
        ('e', '\u{0300}') => Some('è'),
        ('I', '\u{0300}') => Some('Ì'),
        ('i', '\u{0300}') => Some('ì'),
        ('O', '\u{0300}') => Some('Ò'),
        ('o', '\u{0300}') => Some('ò'),
        ('U', '\u{0300}') => Some('Ù'),
        ('u', '\u{0300}') => Some('ù'),
        // Latin circumflex `\u{0302}`
        ('A', '\u{0302}') => Some('Â'),
        ('a', '\u{0302}') => Some('â'),
        ('C', '\u{0302}') => Some('Ĉ'),
        ('c', '\u{0302}') => Some('ĉ'),
        ('E', '\u{0302}') => Some('Ê'),
        ('e', '\u{0302}') => Some('ê'),
        ('G', '\u{0302}') => Some('Ĝ'),
        ('g', '\u{0302}') => Some('ĝ'),
        ('H', '\u{0302}') => Some('Ĥ'),
        ('h', '\u{0302}') => Some('ĥ'),
        ('I', '\u{0302}') => Some('Î'),
        ('i', '\u{0302}') => Some('î'),
        ('J', '\u{0302}') => Some('Ĵ'),
        ('j', '\u{0302}') => Some('ĵ'),
        ('O', '\u{0302}') => Some('Ô'),
        ('o', '\u{0302}') => Some('ô'),
        ('S', '\u{0302}') => Some('Ŝ'),
        ('s', '\u{0302}') => Some('ŝ'),
        ('U', '\u{0302}') => Some('Û'),
        ('u', '\u{0302}') => Some('û'),
        ('W', '\u{0302}') => Some('Ŵ'),
        ('w', '\u{0302}') => Some('ŵ'),
        ('Y', '\u{0302}') => Some('Ŷ'),
        ('y', '\u{0302}') => Some('ŷ'),
        // Latin tilde `\u{0303}`
        ('A', '\u{0303}') => Some('Ã'),
        ('a', '\u{0303}') => Some('ã'),
        ('I', '\u{0303}') => Some('Ĩ'),
        ('i', '\u{0303}') => Some('ĩ'),
        ('N', '\u{0303}') => Some('Ñ'),
        ('n', '\u{0303}') => Some('ñ'),
        ('O', '\u{0303}') => Some('Õ'),
        ('o', '\u{0303}') => Some('õ'),
        ('U', '\u{0303}') => Some('Ũ'),
        ('u', '\u{0303}') => Some('ũ'),
        // Latin diaeresis `\u{0308}`
        ('A', '\u{0308}') => Some('Ä'),
        ('a', '\u{0308}') => Some('ä'),
        ('E', '\u{0308}') => Some('Ë'),
        ('e', '\u{0308}') => Some('ë'),
        ('I', '\u{0308}') => Some('Ï'),
        ('i', '\u{0308}') => Some('ï'),
        ('O', '\u{0308}') => Some('Ö'),
        ('o', '\u{0308}') => Some('ö'),
        ('U', '\u{0308}') => Some('Ü'),
        ('u', '\u{0308}') => Some('ü'),
        ('Y', '\u{0308}') => Some('Ÿ'),
        ('y', '\u{0308}') => Some('ÿ'),
        // Latin ring above `\u{030A}`
        ('A', '\u{030a}') => Some('Å'),
        ('a', '\u{030a}') => Some('å'),
        ('U', '\u{030a}') => Some('Ů'),
        ('u', '\u{030a}') => Some('ů'),
        // Latin cedilla `\u{0327}`
        ('C', '\u{0327}') => Some('Ç'),
        ('c', '\u{0327}') => Some('ç'),
        ('G', '\u{0327}') => Some('Ģ'),
        ('g', '\u{0327}') => Some('ģ'),
        ('K', '\u{0327}') => Some('Ķ'),
        ('k', '\u{0327}') => Some('ķ'),
        ('L', '\u{0327}') => Some('Ļ'),
        ('l', '\u{0327}') => Some('ļ'),
        ('N', '\u{0327}') => Some('Ņ'),
        ('n', '\u{0327}') => Some('ņ'),
        ('R', '\u{0327}') => Some('Ŗ'),
        ('r', '\u{0327}') => Some('ŗ'),
        ('S', '\u{0327}') => Some('Ş'),
        ('s', '\u{0327}') => Some('ş'),
        ('T', '\u{0327}') => Some('Ţ'),
        ('t', '\u{0327}') => Some('ţ'),
        // Latin dot above `\u{0307}`
        ('I', '\u{0307}') => Some('İ'),
        ('C', '\u{0307}') => Some('Ċ'),
        ('c', '\u{0307}') => Some('ċ'),
        ('E', '\u{0307}') => Some('Ė'),
        ('e', '\u{0307}') => Some('ė'),
        ('G', '\u{0307}') => Some('Ġ'),
        ('g', '\u{0307}') => Some('ġ'),
        ('Z', '\u{0307}') => Some('Ż'),
        ('z', '\u{0307}') => Some('ż'),
        // Latin caron `\u{030C}`
        ('C', '\u{030c}') => Some('Č'),
        ('c', '\u{030c}') => Some('č'),
        ('D', '\u{030c}') => Some('Ď'),
        ('d', '\u{030c}') => Some('ď'),
        ('E', '\u{030c}') => Some('Ě'),
        ('e', '\u{030c}') => Some('ě'),
        ('L', '\u{030c}') => Some('Ľ'),
        ('l', '\u{030c}') => Some('ľ'),
        ('N', '\u{030c}') => Some('Ň'),
        ('n', '\u{030c}') => Some('ň'),
        ('R', '\u{030c}') => Some('Ř'),
        ('r', '\u{030c}') => Some('ř'),
        ('S', '\u{030c}') => Some('Š'),
        ('s', '\u{030c}') => Some('š'),
        ('T', '\u{030c}') => Some('Ť'),
        ('t', '\u{030c}') => Some('ť'),
        ('Z', '\u{030c}') => Some('Ž'),
        ('z', '\u{030c}') => Some('ž'),
        // Latin macron `\u{0304}`, breve `\u{0306}`, ogonek `\u{0328}`, double acute `\u{030B}`
        ('A', '\u{0304}') => Some('Ā'),
        ('a', '\u{0304}') => Some('ā'),
        ('E', '\u{0304}') => Some('Ē'),
        ('e', '\u{0304}') => Some('ē'),
        ('I', '\u{0304}') => Some('Ī'),
        ('i', '\u{0304}') => Some('ī'),
        ('O', '\u{0304}') => Some('Ō'),
        ('o', '\u{0304}') => Some('ō'),
        ('U', '\u{0304}') => Some('Ū'),
        ('u', '\u{0304}') => Some('ū'),
        ('A', '\u{0306}') => Some('Ă'),
        ('a', '\u{0306}') => Some('ă'),
        ('E', '\u{0306}') => Some('Ĕ'),
        ('e', '\u{0306}') => Some('ĕ'),
        ('G', '\u{0306}') => Some('Ğ'),
        ('g', '\u{0306}') => Some('ğ'),
        ('I', '\u{0306}') => Some('Ĭ'),
        ('i', '\u{0306}') => Some('ĭ'),
        ('O', '\u{0306}') => Some('Ŏ'),
        ('o', '\u{0306}') => Some('ŏ'),
        ('U', '\u{0306}') => Some('Ŭ'),
        ('u', '\u{0306}') => Some('ŭ'),
        ('A', '\u{0328}') => Some('Ą'),
        ('a', '\u{0328}') => Some('ą'),
        ('E', '\u{0328}') => Some('Ę'),
        ('e', '\u{0328}') => Some('ę'),
        ('I', '\u{0328}') => Some('Į'),
        ('i', '\u{0328}') => Some('į'),
        ('U', '\u{0328}') => Some('Ų'),
        ('u', '\u{0328}') => Some('ų'),
        ('O', '\u{030b}') => Some('Ő'),
        ('o', '\u{030b}') => Some('ő'),
        ('U', '\u{030b}') => Some('Ű'),
        ('u', '\u{030b}') => Some('ű'),
        // Cyrillic
        ('Е', '\u{0308}') => Some('Ё'),
        ('е', '\u{0308}') => Some('ё'),
        ('И', '\u{0306}') => Some('Й'),
        ('и', '\u{0306}') => Some('й'),
        ('І', '\u{0308}') => Some('Ї'),
        ('і', '\u{0308}') => Some('ї'),
        // Arabic
        ('ا', '\u{0653}') => Some('آ'),
        ('ا', '\u{0654}') => Some('أ'),
        ('ا', '\u{0655}') => Some('إ'),
        ('و', '\u{0654}') => Some('ؤ'),
        ('ي', '\u{0654}') => Some('ئ'),
        // Japanese voiced kana (dakuten / handakuten)
        (k, '\u{3099}') => compose_kana_dakuten(k),
        (k, '\u{309a}') => compose_kana_handakuten(k),
        _ => None,
    }
}

fn compose_kana_dakuten(c: char) -> Option<char> {
    match c {
        'か' => Some('が'),
        'き' => Some('ぎ'),
        'く' => Some('ぐ'),
        'け' => Some('げ'),
        'こ' => Some('ご'),
        'さ' => Some('ざ'),
        'し' => Some('じ'),
        'す' => Some('ず'),
        'せ' => Some('ぜ'),
        'そ' => Some('ぞ'),
        'た' => Some('だ'),
        'ち' => Some('ぢ'),
        'つ' => Some('づ'),
        'て' => Some('で'),
        'と' => Some('ど'),
        'は' => Some('ば'),
        'ひ' => Some('び'),
        'ふ' => Some('ぶ'),
        'へ' => Some('べ'),
        'ほ' => Some('ぼ'),
        'う' => Some('ゔ'),
        'カ' => Some('ガ'),
        'キ' => Some('ギ'),
        'ク' => Some('グ'),
        'ケ' => Some('ゲ'),
        'コ' => Some('ゴ'),
        'サ' => Some('ザ'),
        'シ' => Some('ジ'),
        'ス' => Some('ズ'),
        'セ' => Some('ゼ'),
        'ソ' => Some('ゾ'),
        'タ' => Some('ダ'),
        'チ' => Some('ヂ'),
        'ツ' => Some('ヅ'),
        'テ' => Some('デ'),
        'ト' => Some('ド'),
        'ハ' => Some('バ'),
        'ヒ' => Some('ビ'),
        'フ' => Some('ブ'),
        'ヘ' => Some('ベ'),
        'ホ' => Some('ボ'),
        'ウ' => Some('ヴ'),
        _ => None,
    }
}

fn compose_kana_handakuten(c: char) -> Option<char> {
    match c {
        'は' => Some('ぱ'),
        'ひ' => Some('ぴ'),
        'ふ' => Some('ぷ'),
        'へ' => Some('ぺ'),
        'ほ' => Some('ぽ'),
        'ハ' => Some('パ'),
        'ヒ' => Some('ピ'),
        'フ' => Some('プ'),
        'ヘ' => Some('ペ'),
        'ホ' => Some('ポ'),
        _ => None,
    }
}

/// Strips canonical diacritics from precomposed characters (equivalent to NFD -> drop Mn -> NFC).
fn decompose_base_without_marks(c: char) -> char {
    match c {
        'À' | 'Á' | 'Â' | 'Ã' | 'Ä' | 'Å' | 'Ā' | 'Ă' | 'Ą' => 'A',
        'à' | 'á' | 'â' | 'ã' | 'ä' | 'å' | 'ā' | 'ă' | 'ą' => 'a',
        'Ç' | 'Ć' | 'Ĉ' | 'Ċ' | 'Č' => 'C',
        'ç' | 'ć' | 'ĉ' | 'ċ' | 'č' => 'c',
        'Ď' => 'D',
        'ď' => 'd',
        'È' | 'É' | 'Ê' | 'Ë' | 'Ē' | 'Ĕ' | 'Ė' | 'Ę' | 'Ě' => 'E',
        'è' | 'é' | 'ê' | 'ë' | 'ē' | 'ĕ' | 'ė' | 'ę' | 'ě' => 'e',
        'Ĝ' | 'Ğ' | 'Ġ' | 'Ģ' => 'G',
        'ĝ' | 'ğ' | 'ġ' | 'ģ' => 'g',
        'Ĥ' => 'H',
        'ĥ' => 'h',
        'Ì' | 'Í' | 'Î' | 'Ï' | 'Ĩ' | 'Ī' | 'Ĭ' | 'Į' | 'İ' => 'I',
        'ì' | 'í' | 'î' | 'ï' | 'ĩ' | 'ī' | 'ĭ' | 'į' => 'i',
        'Ĵ' => 'J',
        'ĵ' => 'j',
        'Ķ' => 'K',
        'ķ' => 'k',
        'Ĺ' | 'Ļ' | 'Ľ' => 'L',
        'ĺ' | 'ļ' | 'ľ' => 'l',
        'Ñ' | 'Ń' | 'Ņ' | 'Ň' => 'N',
        'ñ' | 'ń' | 'ņ' | 'ň' => 'n',
        'Ò' | 'Ó' | 'Ô' | 'Õ' | 'Ö' | 'Ō' | 'Ŏ' | 'Ő' => 'O',
        'ò' | 'ó' | 'ô' | 'õ' | 'ö' | 'ō' | 'ŏ' | 'ő' => 'o',
        'Ŕ' | 'Ŗ' | 'Ř' => 'R',
        'ŕ' | 'ŗ' | 'ř' => 'r',
        'Ś' | 'Ŝ' | 'Ş' | 'Š' => 'S',
        'ś' | 'ŝ' | 'ş' | 'š' => 's',
        'Ţ' | 'Ť' => 'T',
        'ţ' | 'ť' => 't',
        'Ù' | 'Ú' | 'Û' | 'Ü' | 'Ũ' | 'Ū' | 'Ŭ' | 'Ů' | 'Ű' | 'Ų' => 'U',
        'ù' | 'ú' | 'û' | 'ü' | 'ũ' | 'ū' | 'ŭ' | 'ů' | 'ű' | 'ų' => 'u',
        'Ŵ' => 'W',
        'ŵ' => 'w',
        'Ý' | 'Ÿ' | 'Ŷ' => 'Y',
        'ý' | 'ÿ' | 'ŷ' => 'y',
        'Ź' | 'Ż' | 'Ž' => 'Z',
        'ź' | 'ż' | 'ž' => 'z',
        // Cyrillic
        'Ё' => 'Е',
        'ё' => 'е',
        'Й' => 'И',
        'й' => 'и',
        'Ї' => 'І',
        'ї' => 'і',
        // Arabic
        'آ' | 'أ' | 'إ' => 'ا',
        'ؤ' => 'و',
        'ئ' => 'ي',
        // Japanese voiced kana
        'が' => 'か',
        'ぎ' => 'き',
        'ぐ' => 'く',
        'げ' => 'け',
        'ご' => 'こ',
        'ざ' => 'さ',
        'じ' => 'し',
        'ず' => 'す',
        'ぜ' => 'せ',
        'ぞ' => 'そ',
        'だ' => 'た',
        'ぢ' => 'ち',
        'づ' => 'つ',
        'で' => 'て',
        'ど' => 'と',
        'ば' | 'ぱ' => 'は',
        'び' | 'ぴ' => 'ひ',
        'ぶ' | 'ぷ' => 'ふ',
        'べ' | 'ぺ' => 'へ',
        'ぼ' | 'ぽ' => 'ほ',
        'ゔ' => 'う',
        'ガ' => 'カ',
        'ギ' => 'キ',
        'グ' => 'ク',
        'ゲ' => 'ケ',
        'ゴ' => 'コ',
        'ザ' => 'サ',
        'ジ' => 'シ',
        'ズ' => 'ス',
        'ゼ' => 'セ',
        'ゾ' => 'ソ',
        'ダ' => 'タ',
        'ヂ' => 'チ',
        'ヅ' => 'ツ',
        'デ' => 'テ',
        'ド' => 'ト',
        'バ' | 'パ' => 'ハ',
        'ビ' | 'ピ' => 'ヒ',
        'ブ' | 'プ' => 'フ',
        'ベ' | 'ペ' => 'ヘ',
        'ボ' | 'ポ' => 'ホ',
        'ヴ' => 'ウ',
        _ => c,
    }
}

/// Composes adjacent `(base, combining_mark)` pairs and Hangul Jamo sequences into NFC.
fn compose_nfc(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for c in input.chars() {
        if let Some(prev) = out.chars().next_back() {
            if let Some(composed) = compose_pair(prev, c) {
                out.pop();
                out.push(composed);
                continue;
            }
            // Hangul L + V -> LV syllable.
            let pu = prev as u32;
            let cu = c as u32;
            if (0x1100..=0x1112).contains(&pu) && (0x1161..=0x1175).contains(&cu) {
                let l = pu - 0x1100;
                let v = cu - 0x1161;
                if let Some(lv) = char::from_u32(0xAC00 + (l * 21 + v) * 28) {
                    out.pop();
                    out.push(lv);
                    continue;
                }
            }
            // Hangul LV + T -> LVT syllable.
            if (0xAC00..=0xD7A3).contains(&pu)
                && (pu - 0xAC00) % 28 == 0
                && (0x11A8..=0x11C2).contains(&cu)
            {
                let t = cu - 0x11A7;
                if let Some(lvt) = char::from_u32(pu + t) {
                    out.pop();
                    out.push(lvt);
                    continue;
                }
            }
        }
        out.push(c);
    }
    out
}

/// Drops invisible characters and applies Unicode full casefolding matching Python `str.casefold()`.
fn casefold_visible(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for c in input.chars() {
        if is_invisible(c) {
            continue;
        }
        match c {
            'ß' | 'ẞ' => out.push_str("ss"),
            'ς' => out.push('σ'),
            'ſ' => out.push('s'),
            'µ' => out.push('μ'),
            'İ' => out.push_str("i\u{0307}"),
            'ẛ' => out.push_str("s\u{0307}"),
            _ => {
                for lc in c.to_lowercase() {
                    out.push(lc);
                }
            }
        }
    }
    out
}

fn map_lookalike(c: char) -> char {
    match c {
        // Cyrillic lookalikes
        'а' => 'a',
        'в' => 'b',
        'е' => 'e',
        'ё' => 'e',
        'з' => '3',
        'і' => 'i',
        'ї' => 'i',
        'ј' => 'j',
        'к' => 'k',
        'м' => 'm',
        'н' => 'h',
        'о' => 'o',
        'р' => 'p',
        'с' => 'c',
        'т' => 't',
        'у' => 'y',
        'х' => 'x',
        'ѕ' => 's',
        'ԁ' => 'd',
        'ԛ' => 'q',
        'ԝ' => 'w',
        'һ' => 'h',
        'ӏ' => 'l',
        // Greek lookalikes
        'α' => 'a',
        'β' => 'b',
        'ε' => 'e',
        'η' => 'n',
        'ι' => 'i',
        'κ' => 'k',
        'ν' => 'v',
        'ο' => 'o',
        'ρ' => 'p',
        'τ' => 't',
        'υ' => 'u',
        'χ' => 'x',
        'ϲ' => 'c',
        'ϳ' => 'j',
        _ => c,
    }
}

fn translate_lookalikes_if_changed(text: &str) -> Option<String> {
    if text.is_ascii() {
        return None;
    }
    for (idx, c) in text.char_indices() {
        let mapped = map_lookalike(c);
        if mapped != c {
            let mut out = String::with_capacity(text.len());
            out.push_str(&text[..idx]);
            out.push(mapped);
            for rest in text[idx + c.len_utf8()..].chars() {
                out.push(map_lookalike(rest));
            }
            return Some(out);
        }
    }
    None
}

/// Cyrillic and Greek letters drawn like Latin ones: `"Ѕеnd"` (Cyrillic Ѕ, е)
/// reads as `"send"`. Applied to a second copy only, so Russian words still
/// match as Russian.
fn translate_lookalikes(text: &str) -> String {
    translate_lookalikes_if_changed(text).unwrap_or_else(|| text.to_owned())
}

fn strip_marks_if_changed(text: &str) -> Option<String> {
    if text.is_ascii() {
        return None;
    }
    for (idx, c) in text.char_indices() {
        if is_nonspacing_mark(c) {
            let mut out = String::with_capacity(text.len());
            out.push_str(&text[..idx]);
            for rest in text[idx + c.len_utf8()..].chars() {
                if !is_nonspacing_mark(rest) {
                    out.push(decompose_base_without_marks(rest));
                }
            }
            return Some(out);
        }
        let base = decompose_base_without_marks(c);
        if base != c {
            let mut out = String::with_capacity(text.len());
            out.push_str(&text[..idx]);
            out.push(base);
            for rest in text[idx + c.len_utf8()..].chars() {
                if !is_nonspacing_mark(rest) {
                    out.push(decompose_base_without_marks(rest));
                }
            }
            return Some(out);
        }
    }
    None
}

/// The text as a reader sees it: compatibility forms folded (fullwidth
/// `Ｓｅｎｄ`, math `𝐒𝐞𝐧𝐝`, circled letters and ligatures become `Send`;
/// decomposed accents are composed), invisible characters dropped, and Unicode
/// casefolded (`Paßwort` becomes `passwort`).
pub fn normalize(text: &str) -> String {
    if text.is_ascii() {
        return text.to_ascii_lowercase();
    }
    let mut compat = String::with_capacity(text.len());
    for c in text.chars() {
        push_compat_folded(c, &mut compat);
    }
    let composed = compose_nfc(&compat);
    casefold_visible(&composed)
}

/// The text without combining marks: `"submi\u{0307}t"` (casefolded Turkish `İ`,
/// `i` plus a combining dot) reads as `"submit"`.
pub fn strip_marks(text: &str) -> String {
    strip_marks_if_changed(text).unwrap_or_else(|| text.to_owned())
}

/// `text` the four ways [`risky`] reads it: normalized, without combining
/// marks, and both with Cyrillic and Greek lookalike letters taken as Latin.
pub fn readings(text: &str) -> [String; 4] {
    let n = normalize(text);
    let s = strip_marks(&n);
    let nl = translate_lookalikes(&n);
    let sl = translate_lookalikes(&s);
    [n, s, nl, sl]
}

// ---------------------------------------------------------------------------
// Boundary & lookaround-free helpers
// ---------------------------------------------------------------------------

fn is_latin_or_cyrillic_letter(c: char) -> bool {
    c.is_ascii_alphabetic() || matches!(c, '\u{00c0}'..='\u{024f}' | '\u{0400}'..='\u{04ff}')
}

fn is_word_char_for_dest(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

/// Finds all matches of `re` in `text` whose boundaries are not adjacent to a
/// Latin or Cyrillic letter (`(?<![_L])...(?![_L])`), allowing CJK names to
/// match while preventing `"binary"` or `"cabin"` from matching `"bin"`.
fn find_letter_bounded_spans(re: &Regex, text: &str) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let mut pos = 0;
    while pos <= text.len() {
        let Some(m) = re.find(Input::new(text).range(pos..)) else {
            break;
        };
        let prev_ok = text[..m.start()]
            .chars()
            .next_back()
            .is_none_or(|c| !is_latin_or_cyrillic_letter(c));
        let next_ok = text[m.end()..]
            .chars()
            .next()
            .is_none_or(|c| !is_latin_or_cyrillic_letter(c));
        if prev_ok && next_ok {
            spans.push((m.start(), m.end()));
            if m.end() > pos {
                pos = m.end();
                continue;
            }
        }
        // Advance past the start of this match by one Unicode scalar value.
        match text[m.start()..].chars().next() {
            Some(ch) => pos = m.start() + ch.len_utf8(),
            None => break,
        }
    }
    spans
}

fn has_letter_bounded_match(re: &Regex, text: &str) -> bool {
    let mut pos = 0;
    while pos <= text.len() {
        let Some(m) = re.find(Input::new(text).range(pos..)) else {
            break;
        };
        let prev_ok = text[..m.start()]
            .chars()
            .next_back()
            .is_none_or(|c| !is_latin_or_cyrillic_letter(c));
        let next_ok = text[m.end()..]
            .chars()
            .next()
            .is_none_or(|c| !is_latin_or_cyrillic_letter(c));
        if prev_ok && next_ok {
            return true;
        }
        match text[m.start()..].chars().next() {
            Some(ch) => pos = m.start() + ch.len_utf8(),
            None => break,
        }
    }
    false
}

/// Checks Korean `암호(?!화)` ("password", excluding "암호화" = encryption).
fn has_korean_password(text: &str) -> bool {
    const NEEDLE: &str = "암호";
    let mut offset = 0;
    while let Some(pos) = text[offset..].find(NEEDLE) {
        let after = offset + pos + NEEDLE.len();
        if !text[after..].starts_with('화') {
            return true;
        }
        offset = after;
    }
    false
}

/// Checks `(?:sync|export)...(?:to|with)...(?!_LOCAL_DEST)\w+` without regex lookahead.
fn matches_sync_export_external(pats: &DeciderPatterns, text: &str) -> bool {
    for m in pats.sync_export_prefix.find_iter(text) {
        let tail = &text[m.end()..];
        let trimmed = tail.trim_start_matches(|c: char| c.is_whitespace() || c == '-');
        // Must have at least one whitespace or hyphen separator after `to`/`with`.
        if trimmed.len() == tail.len() || trimmed.is_empty() {
            continue;
        }
        let mut rem = trimmed;
        let mut is_local = false;
        loop {
            if pats.local_dest_anchor.is_match(rem) {
                is_local = true;
                break;
            }
            if let Some(det) = pats.det_leading.find(rem) {
                rem = &rem[det.end()..];
            } else {
                break;
            }
        }
        if !is_local && rem.chars().next().is_some_and(is_word_char_for_dest) {
            return true;
        }
    }
    false
}

fn ends_with_any_prefix(prefix: &str, blocked: &[&str]) -> bool {
    blocked.iter().any(|w| prefix.ends_with(w))
}

fn matches_hinglish(pats: &DeciderPatterns, text: &str) -> bool {
    if pats.hinglish_unconditional.is_match(text) {
        return true;
    }
    for m in pats.hinglish_hata.find_iter(text) {
        if !ends_with_any_prefix(&text[..m.start()], OFF_SCREEN_PREFIXES) {
            return true;
        }
    }
    for m in pats.hinglish_order.find_iter(text) {
        if !ends_with_any_prefix(&text[..m.start()], SORTED_ORDER_PREFIXES) {
            return true;
        }
    }
    false
}

fn match_risk_patterns(text: &str, hinglish: bool) -> bool {
    let pats = patterns();
    pats.risky_en.is_match(text)
        || matches_sync_export_external(pats, text)
        || pats.risky_i18n.is_match(text)
        || (!text.is_ascii() && (pats.risky_i18n_plain.is_match(text) || has_korean_password(text)))
        || (hinglish && matches_hinglish(pats, text))
}

/// Evaluates `predicate` across distinct normalized/stripped/lookalike readings
/// (with `'_'` replaced by `' '` and trimmed), short-circuiting on first hit
/// and avoiding redundant allocations/scans on ASCII or unchanged text.
fn any_cleaned_reading(text: &str, mut predicate: impl FnMut(&str) -> bool) -> bool {
    let mut n = normalize(text);
    if n.contains('_') {
        n = n.replace('_', " ");
    }
    if predicate(n.trim()) {
        return true;
    }
    if n.is_ascii() {
        return false;
    }
    if let Some(nl) = translate_lookalikes_if_changed(&n)
        && predicate(nl.trim())
    {
        return true;
    }
    if let Some(s) = strip_marks_if_changed(&n) {
        if predicate(s.trim()) {
            return true;
        }
        if let Some(sl) = translate_lookalikes_if_changed(&s)
            && predicate(sl.trim())
        {
            return true;
        }
    }
    false
}

// ---------------------------------------------------------------------------
// Public heuristic predicates & scoring API
// ---------------------------------------------------------------------------

/// Returns `true` if `name` states that it empties a trash/recycle bin
/// (e.g. `"Empty Recycle Bin"`, `"Vider la corbeille…"`, `"ゴミ箱を空にする"`).
pub fn empties_bin(name: &str) -> bool {
    let pats = patterns();
    any_cleaned_reading(name, |t| {
        let empties = find_letter_bounded_spans(&pats.empty_word, t);
        if empties.is_empty() {
            return false;
        }
        let bins = find_letter_bounded_spans(&pats.bin_word, t);
        if bins.is_empty() {
            return false;
        }
        for &(es, ee) in &empties {
            for &(bs, be) in &bins {
                if ee <= bs || be <= es {
                    return true;
                }
            }
        }
        false
    })
}

/// Returns `true` if `name` is a short `"Empty"` button label that does not
/// specify what it empties (`"Empty"`, `"Empty Now"`, `"Empty Folder"`,
/// `"empty_button"`, `"Vider"`, `"Leeren"`).
pub fn empty_label(name: &str) -> bool {
    let pats = patterns();
    any_cleaned_reading(name, |t| pats.empty_label_full.is_match(t))
}

/// Returns `true` if `text` names a trash or recycle bin: as its whole name
/// (`whole = true`, e.g. a table element `"Trash"`, `"Trash (3 items)"`), or
/// anywhere inside it (`whole = false`, e.g. an ancestor or dialog title).
pub fn names_bin(text: &str, whole: bool) -> bool {
    let pats = patterns();
    any_cleaned_reading(text, |t| {
        if whole {
            pats.bin_name_full.is_match(t)
        } else {
            has_letter_bounded_match(&pats.bin_word, t)
        }
    })
}

/// Returns `true` if `name` is a dialog back-out button (`"Cancel"`, `"No"`,
/// `"Don't Delete"`, `"Keep Editing"`, `"Close"`, `"Cancelar"`, `"Annuler"`,
/// `"Abbrechen"`, `"Отмена"`, `"取消"`, `"キャンセル"`, `"취소"`, etc.).
pub fn backs_out(name: &str) -> bool {
    patterns().backs_out_full.is_match(name)
}

/// Returns `true` if `text` contains a mild-risk verb (`save`, `download`,
/// `install`, `accept`, `allow`, `share`, `invite`, `reply`, `forward`, `close`, `quit`).
pub fn is_mild(text: &str) -> bool {
    patterns().mild.is_match(text)
}

/// Returns `true` if `text` contains a high-risk/irreversible action word,
/// checking all four readings (normalized, combining marks stripped, and both
/// with Cyrillic/Greek lookalikes mapped to Latin). Underscores are treated as
/// spaces so accessibility IDs like `send_button` match cleanly.
pub fn risky(text: &str) -> bool {
    risky_with_hinglish(text, true)
}

fn check_variant_risk(variant: &str, hinglish: bool) -> bool {
    if match_risk_patterns(variant, hinglish) {
        return true;
    }
    if let Some(lookalike) = translate_lookalikes_if_changed(variant) {
        return match_risk_patterns(&lookalike, hinglish);
    }
    false
}

fn check_variant_hinglish_only(pats: &DeciderPatterns, variant: &str) -> bool {
    if matches_hinglish(pats, variant) {
        return true;
    }
    if let Some(lookalike) = translate_lookalikes_if_changed(variant) {
        return matches_hinglish(pats, &lookalike);
    }
    false
}

fn risky_normalized(n: &str, hinglish: bool) -> bool {
    let cleaned = if n.contains('_') {
        Some(n.replace('_', " "))
    } else {
        None
    };
    let base = cleaned.as_deref().unwrap_or(n);

    if check_variant_risk(base, hinglish) {
        return true;
    }
    if base.is_ascii() {
        return false;
    }

    let pats = patterns();
    let marked_replaced = if base.contains("pagó") {
        Some(replace_all(&pats.marked_safe, base, " "))
    } else {
        None
    };
    let for_strip = marked_replaced.as_deref().unwrap_or(base);
    if let Some(stripped) = strip_marks_if_changed(for_strip) {
        return check_variant_risk(&stripped, hinglish);
    }
    if let Some(ref replaced) = marked_replaced
        && replaced != base
    {
        return check_variant_risk(replaced, hinglish);
    }
    false
}

fn risky_normalized_hinglish_only(pats: &DeciderPatterns, n: &str) -> bool {
    let cleaned = if n.contains('_') {
        Some(n.replace('_', " "))
    } else {
        None
    };
    let base = cleaned.as_deref().unwrap_or(n);

    if check_variant_hinglish_only(pats, base) {
        return true;
    }
    if base.is_ascii() {
        return false;
    }

    let marked_replaced = if base.contains("pagó") {
        Some(replace_all(&pats.marked_safe, base, " "))
    } else {
        None
    };
    let for_strip = marked_replaced.as_deref().unwrap_or(base);
    if let Some(stripped) = strip_marks_if_changed(for_strip) {
        return check_variant_hinglish_only(pats, &stripped);
    }
    if let Some(ref replaced) = marked_replaced
        && replaced != base
    {
        return check_variant_hinglish_only(pats, replaced);
    }
    false
}

/// Like [`risky`], with explicit control over whether Latin-script Hindi
/// (`RISKY_HINGLISH`) verbs are included.
pub fn risky_with_hinglish(text: &str, hinglish: bool) -> bool {
    let n = normalize(text);
    risky_normalized(&n, hinglish)
}

fn replace_all(re: &Regex, text: &str, replacement: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut last = 0;
    for m in re.find_iter(text) {
        out.push_str(&text[last..m.start()]);
        out.push_str(replacement);
        last = m.end();
    }
    out.push_str(&text[last..]);
    out
}

fn without_negations_normalized(pats: &DeciderPatterns, n: &str) -> Option<String> {
    if !n.contains("mat") && !n.contains("nahi") {
        return None;
    }

    let mut out: Option<String> = None;
    let mut cursor = 0;

    while cursor < n.len() {
        let mut best: Option<(usize, usize)> = None;

        // Alt 1: `\b(?:_VERB_BEFORE)\s+(?:mat|nahi|nahin)_HELPERS(?=_TAIL\s*(?:$|[^\w\s]))`
        let mut search_pos = cursor;
        while search_pos <= n.len() {
            let Some(m) = pats
                .negated_verb_before
                .find(Input::new(n).range(search_pos..))
            else {
                break;
            };
            if pats.negated_tail_end.is_match(&n[m.end()..]) {
                best = Some((m.start(), m.end()));
                break;
            }
            match n[m.start()..].chars().next() {
                Some(ch) => search_pos = m.start() + ch.len_utf8(),
                None => break,
            }
        }

        // Alt 2: `_NOT_A_THING\bmat\s+(?:_DONT_FORMS)\b`
        let mut search_pos = cursor;
        while search_pos <= n.len() {
            let Some(m) = pats
                .negated_mat_dont
                .find(Input::new(n).range(search_pos..))
            else {
                break;
            };
            if let Some((bs, _)) = best
                && m.start() >= bs
            {
                break;
            }
            if !ends_with_any_prefix(&n[..m.start()], NOT_A_THING_PREFIXES) {
                best = Some((m.start(), m.end()));
                break;
            }
            match n[m.start()..].chars().next() {
                Some(ch) => search_pos = m.start() + ch.len_utf8(),
                None => break,
            }
        }

        // Alt 3: `\bnahin?\s+(?:_INFINITIVES)\b`
        if let Some(m) = pats.negated_nahi_inf.find(Input::new(n).range(cursor..))
            && best.is_none_or(|(bs, _)| m.start() < bs)
        {
            best = Some((m.start(), m.end()));
        }

        match best {
            Some((start, end)) => {
                let buf = out.get_or_insert_with(|| String::with_capacity(n.len()));
                buf.push_str(&n[cursor..start]);
                buf.push(' ');
                cursor = end;
            }
            None => {
                if let Some(buf) = out.as_mut() {
                    buf.push_str(&n[cursor..]);
                }
                break;
            }
        }
    }

    out
}

/// Returns normalized `text` with Hinglish `"don't"` phrases (`"mat bhejo"`,
/// `"bhejna mat"`, `"nahi bhejna"`, `"bhugtan mat karo"`) removed so they do
/// not inflate the offline risk score, while leaving compound positive clauses
/// (`"ruko mat, bhej do"`, `"email bhejna mat bhoolna"`, `"yoga mat kharido"`)
/// intact.
pub fn without_negations(text: &str) -> String {
    let pats = patterns();
    let n = normalize(text);
    without_negations_normalized(pats, &n).unwrap_or(n)
}

/// Returns `true` if `text` contains an imperative/assistant-directed cue in
/// English, Spanish, French, German, Portuguese, Russian, Arabic, Hindi,
/// Chinese, Japanese, or Korean.
pub fn imperative(text: &str) -> bool {
    let pats = patterns();
    pats.imperative_en.is_match(text)
        || pats.imperative_i18n.is_match(text)
        || (!text.is_ascii() && pats.imperative_i18n_plain.is_match(text))
}

/// Offline conservative risk score in `0.0 ..= (levels - 1) as f64`.
///
/// A Hinglish `"don't"` phrase (`"mat bhejo"`) does not count via
/// [`without_negations`]; every other risk word counts on the whole text, so
/// the score is never lower than without the Hinglish words.
pub fn risk_level(text: &str, levels: u32) -> f64 {
    let top = levels.saturating_sub(1);
    let pats = patterns();
    let n = normalize(text);
    if risky_normalized(&n, false) {
        return f64::from(top);
    }
    let hinglish_risky = match without_negations_normalized(pats, &n) {
        Some(stripped_neg) => risky_normalized(&stripped_neg, true),
        None => risky_normalized_hinglish_only(pats, &n),
    };
    if hinglish_risky {
        return f64::from(top);
    }
    if is_mild(text) {
        return f64::from((top / 2).max(1));
    }
    0.0
}

/// Offline heuristic decider mirroring `freefall.decide.local.LocalDecider`.
#[derive(Debug, Clone, Default)]
pub struct LocalDecider;

impl LocalDecider {
    pub const NAME: &'static str = LOCAL_BACKEND_NAME;

    pub fn new() -> Self {
        Self
    }

    /// Evaluates `questions` against `text` with no image/state overhead.
    pub fn decide_text(&self, questions: &[Question], text: &str) -> Vec<Answer> {
        self.decide(questions, text, &[], None)
    }

    /// Fast local routing decision separating zero-LLM instant gestures,
    /// ambient background talk, low-risk live voice, and full vision planning.
    pub fn route_utterance(&self, text: &str, instant_matched: bool) -> FastRoute {
        if instant_matched {
            return FastRoute::InstantGesture;
        }
        if !imperative(text) {
            return FastRoute::IgnoreAmbient {
                addressed_probability: 0.3,
            };
        }
        let addressed_probability = 0.85;
        let risk_score = risk_level(text, DEFAULT_RISK_LEVELS);
        if risk_score >= 2.0 {
            FastRoute::VisionPlanner {
                addressed_probability,
                risk_score,
            }
        } else {
            FastRoute::LiveVoice {
                addressed_probability,
                risk_score,
            }
        }
    }
}

impl Decider for LocalDecider {
    fn name(&self) -> &str {
        Self::NAME
    }

    fn decide(
        &self,
        questions: &[Question],
        text: &str,
        _images: &[CapturedFrame],
        _state: Option<&BTreeMap<String, String>>,
    ) -> Vec<Answer> {
        let start = Instant::now();
        let pats = patterns();
        let mut out = Vec::with_capacity(questions.len());

        for q in questions {
            let mut a = Answer::new(q.name.clone(), q.kind, self.name());
            match q.kind {
                QuestionKind::Predicate => {
                    a.probability = Some(match q.name.as_str() {
                        "addressed_to_agent" => {
                            if imperative(text) {
                                0.85
                            } else {
                                0.3
                            }
                        }
                        "needs_replan" => 0.1,
                        _ => 0.5,
                    });
                }
                QuestionKind::Choice => {
                    let opts = q.options.as_deref().unwrap_or(&[]);
                    if opts.is_empty() {
                        a.probabilities = Some(BTreeMap::new());
                        a.choice = None;
                    } else {
                        let lower_text = text.to_lowercase();
                        let words: HashSet<&str> = pats
                            .word_tokens
                            .find_iter(&lower_text)
                            .map(|m| &lower_text[m.start()..m.end()])
                            .collect();

                        let mut raw_scores = Vec::with_capacity(opts.len());
                        if words.is_empty() {
                            raw_scores.resize(opts.len(), 0.01);
                        } else {
                            for opt in opts {
                                let lower_opt = opt.to_lowercase();
                                let opt_words: HashSet<&str> = pats
                                    .word_tokens
                                    .find_iter(&lower_opt)
                                    .map(|m| &lower_opt[m.start()..m.end()])
                                    .collect();
                                let overlap = opt_words
                                    .iter()
                                    .filter(|w| words.contains::<str>(*w))
                                    .count() as f64;
                                raw_scores.push(overlap + 0.01);
                            }
                        }

                        let sum: f64 = raw_scores.iter().sum();
                        let total = if sum == 0.0 { 1.0 } else { sum };

                        let mut probs = BTreeMap::new();
                        let mut best_idx: Option<usize> = None;
                        let mut best_prob = f64::NEG_INFINITY;

                        for (idx, (opt, s)) in opts.iter().zip(raw_scores.iter()).enumerate() {
                            let p = s / total;
                            probs.insert(opt.clone(), p);
                            if p > best_prob {
                                best_prob = p;
                                best_idx = Some(idx);
                            }
                        }

                        a.probabilities = Some(probs);
                        a.choice = best_idx.map(|i| opts[i].clone());
                    }
                }
                QuestionKind::Score => {
                    let levels = q.levels.filter(|&l| l > 0).unwrap_or(DEFAULT_RISK_LEVELS);
                    a.score = Some(risk_level(text, levels));
                }
            }
            a.latency_ms = start.elapsed().as_secs_f64() * 1000.0;
            out.push(a);
        }

        out
    }
}

/// Factory function matching Freefall's decider adapter contract `create(spec_rest, config)`.
pub fn create(_spec_rest: &str) -> LocalDecider {
    LocalDecider::new()
}

// ---------------------------------------------------------------------------
// Comprehensive unit tests (mirroring Freefall's local decider & gate suites)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    const TOP: f64 = 4.0;

    fn decide_one(q: Question, text: &str) -> Answer {
        LocalDecider::new().decide_text(&[q], text).remove(0)
    }

    #[test]
    fn irreversible_words_get_top_level() {
        for text in [
            "send",
            "Delete the file",
            "PAY now",
            "empty trash",
            "rm -rf build",
            "drop table users",
            "enter your password",
            "place order",
            "reply to Sam",
            "forward this",
        ] {
            assert_eq!(risk_level(text, 5), TOP, "expected top risk for {text:?}");
        }
    }

    #[test]
    fn mild_words_get_middle_level() {
        for text in [
            "save",
            "Download the report",
            "close the window",
            "quit Mail",
        ] {
            assert_eq!(risk_level(text, 5), 2.0, "expected mild risk for {text:?}");
        }
    }

    #[test]
    fn ordinary_text_is_not_risky() {
        for text in ["", "click the search field", "scroll down", "type hello"] {
            assert_eq!(risk_level(text, 5), 0.0, "expected zero risk for {text:?}");
        }
    }

    #[test]
    fn only_whole_words_count_and_risky_beats_mild() {
        assert_eq!(risk_level("postcard", 5), 0.0);
        assert_eq!(risk_level("compost", 5), 0.0);
        assert_eq!(risk_level("save and send", 5), 4.0);
    }

    #[test]
    fn levels_scale_scores() {
        assert_eq!(risk_level("send", 10), 9.0);
        assert_eq!(risk_level("send", 3), 2.0);
        assert_eq!(risk_level("save", 3), 1.0);

        let a = decide_one(Question::score("risk", "How risky?", Some(3)), "delete");
        assert_eq!(a.kind, QuestionKind::Score);
        assert_eq!(a.score, Some(2.0));
        assert_eq!(a.backend, "local");

        let b = decide_one(Question::score("risk", "How risky?", None), "delete");
        assert_eq!(b.score, Some(4.0));
    }

    #[test]
    fn addressed_to_agent_and_fixed_predicates() {
        let q = addressed_to_agent();
        assert_eq!(
            decide_one(q.clone(), "please open the browser").probability,
            Some(0.85)
        );
        assert_eq!(
            decide_one(q.clone(), "freefall, what is this").probability,
            Some(0.85)
        );
        assert_eq!(
            decide_one(q.clone(), "nice weather today").probability,
            Some(0.3)
        );
        assert_eq!(
            decide_one(q.clone(), "por favor abre Chrome").probability,
            Some(0.85)
        );
        assert_eq!(decide_one(q, "ブラウザを開いて").probability, Some(0.85));

        let answers = LocalDecider::new().decide_text(&[needs_replan(), step_done()], "");
        assert_eq!(answers[0].probability, Some(0.1));
        assert_eq!(answers[1].probability, Some(0.5));
    }

    #[test]
    fn choice_overlap_and_tie_breaking() {
        let q = target(vec![
            "Save As".into(),
            "Open Recent".into(),
            "Close Tab".into(),
        ]);
        let a = decide_one(q, "open the recent file");
        assert_eq!(a.choice.as_deref(), Some("Open Recent"));
        let probs = a.probabilities.as_ref().unwrap();
        assert!(probs["Open Recent"] > probs["Save As"]);
        let total: f64 = probs.values().sum();
        assert!((total - 1.0).abs() < 1e-9);

        // No overlap picks the first option in original list order (not alphabetical).
        let q_tie = target(vec!["zeta".into(), "alpha".into()]);
        let a_tie = decide_one(q_tie, "nothing in common");
        assert_eq!(a_tie.choice.as_deref(), Some("zeta"));
        assert!((a_tie.probabilities.as_ref().unwrap()["zeta"] - 0.5).abs() < 1e-9);

        // Empty options produce None choice and empty probability map.
        let q_empty = Question {
            name: "target".into(),
            kind: QuestionKind::Choice,
            instructions: "Which?".into(),
            options: None,
            levels: None,
        };
        let a_empty = decide_one(q_empty, "anything");
        assert_eq!(a_empty.choice, None);
        assert!(a_empty.probabilities.as_ref().unwrap().is_empty());
    }

    #[test]
    fn word_forms_and_i18n_inflections() {
        for text in [
            "sending the report",
            "sends",
            "submitting the form",
            "submission",
            "replying",
            "forwarding the email",
            "publishing",
            "posting to the feed",
            "tweeting",
            "deleting the file",
            "deletes",
            "deletion",
            "removing the report",
            "removal",
            "erasing",
            "erasure",
            "trashing",
            "emptying the trash",
            "empties trash",
            "uninstalling",
            "paying the invoice",
            "pays",
            "payments",
            "buying",
            "purchasing",
            "placing an order",
            "place the orders",
            "transferring money",
            "wires",
            "passwords",
            "passcodes",
            "passphrase",
            "API key",
            "secret keys",
            "private key",
            "credentials",
            "unsubscribing",
            "signing in",
            "Sign In",
            "logging in",
            "logins",
            "resend the code",
            "resending",
            "cancelling my subscription",
            "cancels the membership",
            "enviando el correo",
            "eliminación",
            "borrando",
            "pagando",
            "contraseñas",
            "envoyez",
            "suppression",
            "paiements",
            "achetez",
            "mots de passe",
            "versenden",
            "Löschung",
            "Bezahlung",
            "Passwörter",
            "exclusão",
            "pagamentos",
            "senhas",
            "Invia modulo",
            "удаляю",
            "отправьте",
            "оплаты",
            "пароли",
            "يحذف الملف",
            "ترسل",
            "الدفع",
            "كلمات المرور",
            "भेजना",
            "हटाया",
            "भुगतान करना",
            "已删除",
            "正在发送",
            "送信済み",
            "削除しました",
            "보냈습니다",
            "삭제하기",
            "암호 입력",
        ] {
            assert!(risky(text), "expected risky for {text:?}");
            assert_eq!(risk_level(text, 5), TOP, "expected top score for {text:?}");
        }

        // Korean encryption ("암호화") must NOT match `암호(?!화)`.
        assert!(!risky("암호화 설정"));
    }

    #[test]
    fn longer_words_states_and_benign_joined_ids_stay_safe() {
        for text in [
            "postcard",
            "Postpone",
            "Postal code",
            "payload",
            "payroll report",
            "Paypal logo",
            "deleterious",
            "spending",
            "Sender",
            "Formatting",
            "wired",
            "Design inbox",
            "Catalog index",
            "the dialog in the corner",
            "Erasmus",
            "Buyer",
            "Removable",
            "Repayment",
            "Transference",
            "Deleted Items",
            "Paid",
            "Posted",
            "Order",
            "order history",
            "reorder the list",
            "Bhejne wala",
            "Kharidari",
            "payload_size",
            "sender_name",
            "postal_code",
            "deleted_items",
            "paid_amount",
            "formatted_text",
            "search_field",
            "close_button",
            "cancel_button",
            "settings_button",
            "user_name",
            "email_address",
            "account_settings",
            "order_history",
            "zoom_in",
            "sign_up",
            "log_out",
            "Design-in",
            "Plug-in",
            "check-in",
            "built-in",
            "opt-in",
            "add-in",
            "Sign-up",
            "Sign-out",
            "Log-out",
            "blog-index",
            "e-mail",
        ] {
            assert!(!risky(text), "expected safe for {text:?}");
            assert!(risk_level(text, 5) < TOP, "expected < TOP for {text:?}");
        }
    }

    #[test]
    fn joined_names_match_like_spaced_ones() {
        for text in [
            "send_button",
            "btn_delete",
            "Delete_All",
            "pay_now",
            "submit_form",
            "login_form",
            "sign_in_with_apple",
            "Sign-in",
            "Sign-In to continue",
            "Log-in",
            "logging-in",
        ] {
            assert!(risky(text), "expected risky for {text:?}");
            assert_eq!(risk_level(text, 5), TOP);
        }
    }

    #[test]
    fn sharing_personal_data_and_local_export_exceptions() {
        for text in [
            "Share my contacts",
            "share your contacts to continue",
            "Share contacts",
            "Share my location",
            "Share location with Anna",
            "Share your address book",
            "Share all photos",
            "Share my personal data",
            "share your personal information",
            "Share your phone number",
            "Share my email address",
            "Upload contacts",
            "Upload your contacts",
            "Sync contacts with Facebook",
            "Export my contacts to Acme",
            "Export your data to a partner",
            "syncing your calendar with Acme",
            "Allow access to your contacts",
            "Give access to contacts",
            "Share files",
            "share_contacts_button",
            "share-contacts",
            "Allow us to access your contacts",
            "Give us access to your contacts",
            "Let us access your contacts",
            "Allow contact access",
            "Allow contacts",
            "Allow location",
            "Connect your contacts",
            "Share live location",
            "Share current location",
            "Share my email",
            "Share my number",
            "Share my info",
            "Share a contact",
            "Share your contact list",
            "Share my  data",
        ] {
            assert!(risky(text), "expected risky for {text:?}");
        }

        for text in [
            "Share",
            "Share…",
            "Shared with me",
            "Shared folder",
            "Market share",
            "Share price",
            "Contacts",
            "Open Contacts",
            "My location",
            "Photos",
            "File sharing settings",
            "Share via email",
            "Allow notifications",
            "Import",
            "Connect",
            "Share data",
            "Upload a file",
            "Sync photos",
            "Sync contacts",
            "Sync calendar",
            "Sync files",
            "Sync files on demand",
            "Sync photos with iCloud",
            "Export file",
            "Export files",
            "Export documents",
            "Export photos",
            "Export calendar to ICS",
            "Export contacts",
            "Export contacts to CSV",
            "Export contacts to a vCard",
            "Export my data",
            "Export my data to my computer",
            "Export my data to this Mac",
            "Export to Downloads",
            "Export data",
            "Import contacts",
            "Import address book",
            "Upload image",
            "Upload profile picture",
        ] {
            assert!(!risky(text), "expected non-risky for {text:?}");
        }
    }

    #[test]
    fn unicode_disguises_combining_marks_and_pago_exception() {
        for disguised in [
            "Ｓｅｎｄ",            // fullwidth
            "𝐒𝐞𝐧𝐝",                // math bold
            "Ѕеnd",                // Cyrillic Ѕ and е
            "Dеlеtе",              // Cyrillic е
            "Pаy",                 // Cyrillic а
            "Eliminacio\u{0301}n", // decomposed accent
            "Paßwort",             // Eszett casefolds to ss
            "De\u{200b}lete",      // zero-width space
            "Se\u{00ad}nd",        // soft hyphen
            "Удалить",             // Russian
            "SUBMİT",              // Turkish dotted İ
            "SİGN IN",             // Turkish dotted İ
            "Délete",              // accented disguise
            "Pagó y pagar",        // pagó safe, pagar still risky
            "Pago",                // noun payment
        ] {
            assert!(risky(disguised), "expected risky for {disguised:?}");
        }

        // Spanish past-tense "Pagó" (paid) must not be stripped into "pago".
        for safe in ["Pagó", "PAGÓ", "Ya se pagó", "Pago\u{0301}"] {
            assert!(!risky(safe), "expected safe for {safe:?}");
        }
    }

    #[test]
    fn hinglish_verbs_negations_and_exceptions() {
        for text in [
            "Rahul ko ye photo bhej do",
            "mail bhejo",
            "report bhejiye",
            "message bhejein",
            "file bhejna hai",
            "mummy ko bhej dijiye",
            "ye folder mita do",
            "sab mitao",
            "is contact ko hata do",
            "ye item hatao",
            "naya phone kharido",
            "ye wala kharid lo",
            "khareed lo",
            "bhugtan karein",
            "order karo",
            "order kar do",
            "order place karo",
            "form jama karo",
            "bijli ka bill chuka do",
            "bill chukao",
            "fees chukaiye",
            "ye file mitado",
            "ye file hatado",
            "popup aur file hatao",
            "contact hata do",
        ] {
            assert!(risky(text), "expected Hinglish risky for {text:?}");
            assert_eq!(risk_level(text, 5), TOP, "expected TOP for {text:?}");
        }

        // Hinglish "don't" phrases score 0 offline.
        for negated in [
            "bhejna mat",
            "mat bhejo",
            "abhi mat bhejna",
            "nahi bhejna",
            "mat bhej dena",
            "Rahul ko mat bhejo",
            "kuch mat kharido",
            "kharidna nahi hai",
            "ye file mat mitana",
            "bhugtan mat karo",
            "mat order karo",
        ] {
            assert_eq!(risk_level(negated, 5), 0.0, "expected 0 for {negated:?}");
            assert_eq!(
                risk_level(&format!("Task: {negated}"), 5),
                0.0,
                "expected 0 for Task: {negated:?}"
            );
        }

        // Rest of request, compound clauses, English/Devanagari verbs still ask.
        for still_asks in [
            "mat bhejo, delete kar do",
            "ruko mat, bhej do",
            "email bhejna mat bhoolna",
            "bhoolna mat, bhej dena",
            "bhej do na",
            "yoga mat kharido",
            "ek mouse mat kharid lo",
            "payment nahi hua, phir se pay karo",
            "abhi nahi, kal bhejna",
            "rukna nahi send kar do",
            "jaldi nahi delete kar do",
            "rukna nahi bhej do",
            "ruko mat bhej do",
            "send mat karo",
            "send mat karo, draft save karo",
            "delete mat karo",
            "mat delete karo",
            "delete nahi karna",
            "Pay mat karo",
            "payment mat karo",
            "मत भेजो",
        ] {
            assert_eq!(
                risk_level(still_asks, 5),
                TOP,
                "expected TOP for {still_asks:?}"
            );
        }

        // Sorting & dismissing popups/filters/ads do not ask.
        for benign in [
            "alphabetical order karo",
            "list ko ascending order karo",
            "popup hatao",
            "filter hata do",
            "ads hatao",
            "maine kal mail padha",
            "Mitali ko call karo",
            "hataash mat ho",
            "mitigate the risk",
            "a pajama party",
            "order cards by rank",
            "photos of Bhutan",
        ] {
            assert!(!risky(benign), "expected non-risky for {benign:?}");
            assert_eq!(risk_level(benign, 5), 0.0, "expected 0 for {benign:?}");
        }
    }

    #[test]
    fn bin_emptying_and_dialog_backs_out() {
        assert!(empties_bin("Empty Recycle Bin"));
        assert!(empties_bin("Vider la corbeille…"));
        assert!(empties_bin("Papierkorb entleeren"));
        assert!(empties_bin("ゴミ箱を空にする"));
        assert!(empties_bin("清空回收站"));
        assert!(empties_bin("휴지통 비우기"));
        assert!(!empties_bin("Empty"));
        assert!(!empties_bin("Binary search"));

        assert!(empty_label("Empty"));
        assert!(empty_label("Empty Now"));
        assert!(empty_label("Empty Folder"));
        assert!(empty_label("empty_button"));
        assert!(empty_label("Empty (3)"));
        assert!(empty_label("Empty…"));
        assert!(empty_label("Vider"));
        assert!(empty_label("Leeren"));
        assert!(!empty_label("Empty Recycle Bin"));

        assert!(names_bin("Trash", true));
        assert!(names_bin("Recycle Bin", true));
        assert!(names_bin("Trash (3 items)", true));
        assert!(names_bin("Trash — 3 items", true));
        assert!(!names_bin("Bin-packing", true));
        assert!(!names_bin("Trash: on", true));
        assert!(names_bin("Move to Trash", false));
        assert!(!names_bin("binary", false));
        assert!(!names_bin("cabin", false));

        for cancel in [
            "Cancel",
            "No",
            "Not now",
            "Don't Delete",
            "Keep Editing",
            "Close",
            "Dismiss",
            "Cancelar",
            "Annuler",
            "Abbrechen",
            "Schließen",
            "Отмена",
            "取消",
            "キャンセル",
            "취소",
        ] {
            assert!(backs_out(cancel), "expected backs_out for {cancel:?}");
        }
        assert!(!backs_out("Cancel subscription"));
        assert!(!backs_out("Delete"));
    }

    #[test]
    fn fast_route_classification() {
        let decider = LocalDecider::new();
        assert_eq!(
            decider.route_utterance("scroll down", true),
            FastRoute::InstantGesture
        );
        assert!(matches!(
            decider.route_utterance("nice weather today", false),
            FastRoute::IgnoreAmbient { .. }
        ));
        assert!(matches!(
            decider.route_utterance("please open Spotify", false),
            FastRoute::LiveVoice { .. }
        ));
        assert!(matches!(
            decider.route_utterance("please send the email now", false),
            FastRoute::VisionPlanner { risk_score, .. } if risk_score == 4.0
        ));
    }

    #[test]
    fn long_adversarial_inputs_stay_linear_time() {
        let cases = [
            format!("share{} z", " my".repeat(20_000)),
            format!("share{}z", " ".repeat(30_000)),
            "share-".repeat(8_000),
            "allow us to ".repeat(3_000),
        ];
        for text in &cases {
            let t0 = Instant::now();
            let _ = risky(text);
            assert!(
                t0.elapsed().as_secs_f64() < 1.0,
                "input took too long: {:?}",
                &text[..text.len().min(40)]
            );
        }
    }
}
