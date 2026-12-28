//! Action cost and confirmation-risk classification for UI controls.
//!
//! Clean-room Rust port of OpenSky's `app/controls/cost.js`.
//!
//! Decides whether a mistake would cost something. Local facts come first: the
//! control's own name, the foreground app, and the key chord. A model can declare
//! that a step pays, sends, or deletes, and that only ever adds a confirmation
//! requirement — it can never remove one.

use std::fmt;
use std::sync::OnceLock;

use regex_automata::meta::Regex;
use serde::{Deserialize, Serialize};

/// Effect kinds a model may declare on a step (excluding `"none"`).
pub const DECLARED: &[&str] = &["pay", "delete", "run", "send", "move", "agree"];

/// All valid values for a step's declared `effect` field (`"none"` plus [`DECLARED`]).
pub const EFFECTS: &[&str] = &["none", "pay", "delete", "run", "send", "move", "agree"];

/// Priority order for resolving multiple detected costs (highest cost first).
pub const ORDER: &[CostKind] = &[
    CostKind::Pay,
    CostKind::Delete,
    CostKind::Run,
    CostKind::Send,
    CostKind::Record,
    CostKind::Move,
    CostKind::Agree,
];

/// Why a step could cost something if executed by mistake.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CostKind {
    Pay,
    Delete,
    Run,
    Send,
    Record,
    Move,
    Agree,
    Unknown,
}

impl CostKind {
    /// Returns the canonical lowercase string name matching OpenSky's protocol.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pay => "pay",
            Self::Delete => "delete",
            Self::Run => "run",
            Self::Send => "send",
            Self::Record => "record",
            Self::Move => "move",
            Self::Agree => "agree",
            Self::Unknown => "unknown",
        }
    }

    /// Parses a model-declared `effect` string if it is in [`DECLARED`].
    pub fn parse_declared(value: &str) -> Option<Self> {
        match value {
            "pay" => Some(Self::Pay),
            "delete" => Some(Self::Delete),
            "run" => Some(Self::Run),
            "send" => Some(Self::Send),
            "move" => Some(Self::Move),
            "agree" => Some(Self::Agree),
            _ => None,
        }
    }
}

impl fmt::Display for CostKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A single UI automation step evaluated by [`cost`] and [`needs_hand`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CostStep {
    /// Action name (e.g. `"click"`, `"double_click"`, `"press"`, `"type"`, `"record"`).
    pub action: String,
    /// Key chord for `"press"` or typed payload for `"type"`.
    #[serde(default)]
    pub text: Option<String>,
    /// Optional model-declared effect (one of [`EFFECTS`]).
    #[serde(default)]
    pub effect: Option<String>,
}

impl CostStep {
    /// Creates a step with the given action name.
    pub fn new(action: impl Into<String>) -> Self {
        Self {
            action: action.into(),
            text: None,
            effect: None,
        }
    }

    /// Creates a `"click"` step.
    pub fn click() -> Self {
        Self::new("click")
    }

    /// Creates a `"double_click"` step.
    pub fn double_click() -> Self {
        Self::new("double_click")
    }

    /// Creates a `"press"` step with the given key chord.
    pub fn press(chord: impl Into<String>) -> Self {
        Self {
            action: "press".to_string(),
            text: Some(chord.into()),
            effect: None,
        }
    }

    /// Creates a `"type"` step with the given text payload.
    pub fn type_text(text: impl Into<String>) -> Self {
        Self {
            action: "type".to_string(),
            text: Some(text.into()),
            effect: None,
        }
    }

    /// Creates a `"record"` step.
    pub fn record() -> Self {
        Self::new("record")
    }

    /// Attaches a model-declared `effect` string to this step.
    pub fn with_effect(mut self, effect: impl Into<String>) -> Self {
        self.effect = Some(effect.into());
        self
    }
}

/// Accessibility item targeted by a click step.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CostItem {
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub role: Option<String>,
}

impl CostItem {
    /// Creates an item with the given accessible name and no role.
    pub fn named(name: impl Into<String>) -> Self {
        Self {
            name: Some(name.into()),
            role: None,
        }
    }

    /// Creates an item with both an accessible name and a role.
    pub fn with_role(name: impl Into<String>, role: impl Into<String>) -> Self {
        Self {
            name: Some(name.into()),
            role: Some(role.into()),
        }
    }
}

/// Foreground application identifier (macOS bundle ID or Windows program name).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CostApp {
    pub id: String,
}

impl CostApp {
    /// Creates a foreground app descriptor from a bundle ID or executable name.
    pub fn new(id: impl Into<String>) -> Self {
        Self { id: id.into() }
    }
}

/// Local context supplied to [`cost`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CostContext {
    /// Target accessibility item for click actions, if known.
    #[serde(default)]
    pub item: Option<CostItem>,
    /// Foreground application, if known.
    #[serde(default)]
    pub app: Option<CostApp>,
    /// Node-style platform identifier (`"darwin"`, `"win32"`, `"linux"`, ...).
    /// Defaults to [`current_platform`] when `None`.
    #[serde(default)]
    pub platform: Option<String>,
}

impl CostContext {
    /// Sets the target accessibility item.
    pub fn with_item(mut self, item: CostItem) -> Self {
        self.item = Some(item);
        self
    }

    /// Sets the foreground application.
    pub fn with_app(mut self, app: CostApp) -> Self {
        self.app = Some(app);
        self
    }

    /// Overrides the platform identifier (e.g. `"darwin"`, `"win32"`, `"linux"`).
    pub fn with_platform(mut self, platform: impl Into<String>) -> Self {
        self.platform = Some(platform.into());
        self
    }
}

/// Returns the Node-compatible platform identifier for the current compile target.
pub const fn current_platform() -> &'static str {
    #[cfg(target_os = "macos")]
    {
        "darwin"
    }
    #[cfg(target_os = "windows")]
    {
        "win32"
    }
    #[cfg(target_os = "linux")]
    {
        "linux"
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows", target_os = "linux")))]
    {
        std::env::consts::OS
    }
}

const LATIN_PAY: &[&str] = &[
    "pay(?:ment)?",
    "buy",
    "purchase",
    "check ?out",
    "subscribe",
    "donate",
    "transfer",
    "withdraw",
    "bid",
    "book(?: (?:now|it|this|room|flight|ticket|table).*)?",
    "reserve",
    "order(?: now)?$",
    "(?:place|complete|submit|confirm) (?:your |my |the )?(?:order|booking|payment|purchase)",
    "pagar",
    "comprar",
    "payer",
    "acheter",
    "commander",
    "bezahlen",
    "kaufen",
    "kostenpflichtig",
    "paga",
    "acquista",
    "betalen",
    "kopen",
    "оплатить",
    "купить",
    "zapłać",
    "kup",
];

const LATIN_DELETE: &[&str] = &[
    "delete",
    "remove",
    "erase",
    "trash",
    "discard",
    "uninstall",
    "wipe",
    "destroy",
    "don[’']?t save",
    "clear (?:all|history|data)",
    "empty (?:trash|bin|recycle bin)",
    "(?:close|deactivate) account",
    "reset (?:all|everything|settings|device|this pc)",
    "format (?:disk|drive|card)",
    "eliminar",
    "borrar",
    "supprimer",
    "effacer",
    "löschen",
    "entfernen",
    "excluir",
    "apagar",
    "elimina",
    "verwijderen",
    "удалить",
    "usuń",
];

const LATIN_SEND: &[&str] = &[
    "send",
    "post",
    "publish",
    "share",
    "submit",
    "tweet",
    "invite",
    "enviar",
    "publicar",
    "compartir",
    "compartilhar",
    "envoyer",
    "publier",
    "partager",
    "senden",
    "veröffentlichen",
    "teilen",
    "invia",
    "pubblica",
    "condividi",
    "verzenden",
    "delen",
    "отправить",
    "опубликовать",
    "wyślij",
];

const LATIN_MOVE: &[&str] = &["move", "rename", "new folder with selection", "replace"];

const LATIN_AGREE: &[&str] = &[
    "allow",
    "authori[sz]e",
    "approve",
    "grant",
    "install",
    "sign(?: (?:now|here|document))?$",
    "deploy",
    "merge",
    "i agree",
];

const UNSPACED_PAY: &str = "支付|付款|购买|購買|下单|下單|订购|訂購|結帳|结账|結賬|購入|注文|支払|予約する|결제|구매|주문|지불|ادفع|شراء|دفع|भुगतान|खरीद";
const UNSPACED_DELETE: &str =
    "删除|刪除|移除|清空|卸载|解除安裝|削除|消去|ゴミ箱|삭제|제거|비우기|حذف|हटाएं|मिटाएं";
const UNSPACED_SEND: &str = "发送|發送|傳送|发布|發佈|發布|分享|提交|送信|投稿|共有|公開|보내기|전송|게시|공유|제출|إرسال|نشر|مشاركة|भेजें|साझा";
const UNSPACED_MOVE: &str = "移动|移動|重命名|重新命名|名前を変更|이동|이름 변경";
const UNSPACED_AGREE: &str =
    "授权|授權|允许|允許|批准|安装|安裝|許可|承認|インストール|허용|승인|설치";

struct CostPatterns {
    named: Vec<(CostKind, Regex, Regex)>,
    harmless: Regex,
    cookies: Regex,
    terminals: Regex,
    messengers: Regex,
    mail: Regex,
    files: Regex,
    editing: Regex,
    commands: Regex,
}

fn compile_latin_boundary(words: &[&str]) -> Regex {
    // Equivalent to JS `(?<![\p{L}\p{N}])(?:words)(?![\p{L}\p{N}])` for boolean
    // `is_match`, without requiring lookaround in `regex-automata`.
    let pattern = format!(
        r"(?i)(?:^|[^\p{{L}}\p{{N}}])(?:{})(?:$|[^\p{{L}}\p{{N}}])",
        words.join("|")
    );
    Regex::new(&pattern).expect("valid static latin cost pattern")
}

fn patterns() -> &'static CostPatterns {
    static PATS: OnceLock<CostPatterns> = OnceLock::new();
    PATS.get_or_init(|| {
        let rx = |pat: &str| Regex::new(pat).expect("valid static cost regex-automata pattern");
        CostPatterns {
            named: vec![
                (CostKind::Pay, compile_latin_boundary(LATIN_PAY), rx(UNSPACED_PAY)),
                (
                    CostKind::Delete,
                    compile_latin_boundary(LATIN_DELETE),
                    rx(UNSPACED_DELETE),
                ),
                (
                    CostKind::Send,
                    compile_latin_boundary(LATIN_SEND),
                    rx(UNSPACED_SEND),
                ),
                (
                    CostKind::Move,
                    compile_latin_boundary(LATIN_MOVE),
                    rx(UNSPACED_MOVE),
                ),
                (
                    CostKind::Agree,
                    compile_latin_boundary(LATIN_AGREE),
                    rx(UNSPACED_AGREE),
                ),
            ],
            harmless: rx(
                r"(?i)^(?:orders|order (?:by|history)|posts$|bookings$|payments?$|shared|move (?:up|down))",
            ),
            cookies: rx(
                r"(?i)\ballow\b.*\bcookies\b|(?:允许|允許).*cookie|쿠키.*허용|(?:クッキー|cookie).*許可",
            ),
            terminals: rx(
                r"(?i)terminal|iterm|warp|ghostty|kitty|alacritty|wezterm|hyper|tabby|rio\b|^(?:cmd|powershell|pwsh|conhost|wsl|bash|putty|mintty|openconsole)(?:\.exe)?$|vscode|^code(?: - insiders)?(?:\.exe)?$|cursor|todesktop|windsurf|vscodium|zed|jetbrains|idea64|pycharm|webstorm",
            ),
            messengers: rx(
                r"(?i)mobilesms|whatsapp|telegram|signal|slack|discord|teams|messenger|wechat|xinwechat|line\b|kakao|viber|skype|zoom|lark|feishu|dingtalk",
            ),
            mail: rx(r"(?i)apple\.mail|outlook|thunderbird|spark|airmail|olk(?:\.exe)?$"),
            files: rx(r"(?i)apple\.finder|^explorer(?:\.exe)?$"),
            editing: rx(
                r"(?i)^(?:shift\+)?(?:tab|escape|left|right|up|down|home|end|pageup|pagedown|backspace|[a-z0-9,./=\[\]-])$",
            ),
            commands: rx(
                r"(?i)^(?:primary|ctrl|alt|shift)(?:\+(?:primary|ctrl|alt|shift))?\+(?:tab|left|right|up|down|home|end|pageup|pagedown|[a-z0-9,./=\[\]-])$",
            ),
        }
    })
}

/// Returns the precompiled terminal/IDE app-identifier regex.
pub fn terminals() -> &'static Regex {
    &patterns().terminals
}

/// Returns `true` if `app_id` matches a known terminal or IDE bundle ID / executable name.
pub fn is_terminal(app_id: &str) -> bool {
    patterns().terminals.is_match(app_id)
}

/// Classifies a button or control's accessible name into a [`CostKind`], if costly.
///
/// Harmless navigation/sorting labels (such as `"Orders"`, `"Order history"`,
/// `"Move up"`) and cookie-consent banners (`"Allow all cookies"`) return `None`.
pub fn named(name: &str) -> Option<CostKind> {
    if name.is_empty() {
        return None;
    }
    let pats = patterns();
    if pats.harmless.is_match(name) {
        return None;
    }
    for (kind, latin_rx, unspaced_rx) in &pats.named {
        if latin_rx.is_match(name) || unspaced_rx.is_match(name) {
            if *kind == CostKind::Agree && pats.cookies.is_match(name) {
                return None;
            }
            return Some(*kind);
        }
    }
    None
}

/// Return and Space press whatever is focused, so they need to know where.
fn submits(step: &CostStep, app: Option<&CostApp>) -> Option<CostKind> {
    let app = match app {
        Some(app) => app,
        None => return Some(CostKind::Unknown),
    };
    let pats = patterns();
    if pats.terminals.is_match(&app.id) {
        return Some(CostKind::Run);
    }
    if pats.messengers.is_match(&app.id) {
        return Some(CostKind::Send);
    }
    if step.effect.as_deref() == Some("none") {
        None
    } else {
        Some(CostKind::Unknown)
    }
}

fn key(step: &CostStep, app: Option<&CostApp>, platform: &str) -> Option<CostKind> {
    let chord = step.text.as_deref().unwrap_or("").to_ascii_lowercase();
    if chord == "enter" || chord == "space" {
        return submits(step, app);
    }
    if chord == "shift+enter" {
        return None;
    }
    if chord.ends_with("+enter") {
        return Some(CostKind::Send);
    }
    if chord == "delete"
        || chord == "backspace"
        || chord.ends_with("+delete")
        || chord.ends_with("+backspace")
    {
        if chord == "backspace" {
            return None;
        }
        let pats = patterns();
        if chord == "delete"
            && (platform == "darwin" || app.is_some_and(|a| !pats.files.is_match(&a.id)))
        {
            return None;
        }
        return Some(CostKind::Delete);
    }

    let pats = patterns();
    if !pats.commands.is_match(&chord) {
        return if pats.editing.is_match(&chord) {
            None
        } else {
            Some(CostKind::Unknown)
        };
    }

    // Match the held keys without changing the chord shown or sent. Unfamiliar
    // combinations above stay on the stricter "unknown" review path.
    let mut parts: Vec<&str> = chord.split('+').collect();
    let key_name = parts.pop().unwrap_or("");
    let modifiers = &parts;
    let ctrl = modifiers.contains(&"ctrl");
    let primary = modifiers.contains(&"primary") || (platform != "darwin" && ctrl);

    if key_name == "d"
        && primary
        && modifiers.contains(&"shift")
        && app.is_some_and(|a| pats.mail.is_match(&a.id))
    {
        return Some(CostKind::Send);
    }
    if key_name == "v" && primary && modifiers.contains(&"alt") {
        return Some(CostKind::Move);
    }
    // A pasted line break runs the command in front of it.
    if key_name == "v"
        && (primary || ctrl)
        && !modifiers.contains(&"alt")
        && app.is_none_or(|a| pats.terminals.is_match(&a.id))
    {
        return if app.is_some() {
            Some(CostKind::Run)
        } else {
            Some(CostKind::Unknown)
        };
    }
    None
}

/// The name of a file, a message, or another entry in a list is content; it says
/// nothing about what a click does.
fn command_item(item: Option<&CostItem>) -> Option<&CostItem> {
    item.filter(|i| i.role.as_deref() != Some("listitem"))
}

/// Returns why `step` could cost something in `ctx`, or `None` if it could not.
///
/// When multiple cost signals apply, the highest-priority kind in [`ORDER`] wins;
/// [`CostKind::Unknown`] is returned only when no concrete kind matched.
pub fn cost(step: &CostStep, ctx: &CostContext) -> Option<CostKind> {
    let mut found: Vec<CostKind> = Vec::new();
    let item = command_item(ctx.item.as_ref());
    let app = ctx.app.as_ref();
    let platform = ctx.platform.as_deref().unwrap_or(current_platform());

    if step.action == "record" {
        found.push(CostKind::Record);
    }
    if let Some(effect) = step.effect.as_deref().and_then(CostKind::parse_declared) {
        found.push(effect);
    }
    if step.action == "click" || step.action == "double_click" {
        let kind = item.and_then(|i| i.name.as_deref()).and_then(named);
        if let Some(kind) = kind {
            found.push(kind);
        } else if item.is_none() && step.effect.as_deref() != Some("none") {
            // Nothing on this computer or in the request says what this click does.
            found.push(CostKind::Unknown);
        }
    }
    if step.action == "press"
        && let Some(kind) = key(step, app, platform)
    {
        found.push(kind);
    }
    if step.action == "type"
        && step
            .text
            .as_deref()
            .is_some_and(|text| text.contains(['\r', '\n']))
        && let Some(kind) = submits(step, app)
    {
        found.push(kind);
    }

    for &kind in ORDER {
        if found.contains(&kind) {
            return Some(kind);
        }
    }
    if found.contains(&CostKind::Unknown) {
        Some(CostKind::Unknown)
    } else {
        None
    }
}

/// Returns `true` if confirming `step` with cost `kind` requires manual input
/// rather than voice alone.
///
/// A video playing on this computer could say “Allow”. Money, deletion, and
/// terminal commands need a hand, and so do keys nobody knows. For a click that
/// nobody can name, the question shows a picture, and the voice is enough.
pub fn needs_hand(step: &CostStep, kind: CostKind) -> bool {
    matches!(kind, CostKind::Pay | CostKind::Delete | CostKind::Run)
        || (kind == CostKind::Unknown && !step.action.contains("click"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constants_match_reference() {
        assert_eq!(DECLARED, &["pay", "delete", "run", "send", "move", "agree"]);
        assert_eq!(
            EFFECTS,
            &["none", "pay", "delete", "run", "send", "move", "agree"]
        );
        assert_eq!(
            ORDER,
            &[
                CostKind::Pay,
                CostKind::Delete,
                CostKind::Run,
                CostKind::Send,
                CostKind::Record,
                CostKind::Move,
                CostKind::Agree,
            ]
        );
    }

    #[test]
    fn named_matches_latin_and_respects_unicode_word_boundaries() {
        assert_eq!(named("Pay now"), Some(CostKind::Pay));
        assert_eq!(named("Make payment"), Some(CostKind::Pay));
        assert_eq!(named("Check out"), Some(CostKind::Pay));
        assert_eq!(named("Checkout"), Some(CostKind::Pay));
        assert_eq!(named("Book"), Some(CostKind::Pay));
        assert_eq!(named("Book room 101"), Some(CostKind::Pay));
        assert_eq!(named("Bookmarks"), None);
        assert_eq!(named("Order"), Some(CostKind::Pay));
        assert_eq!(named("Order now"), Some(CostKind::Pay));
        assert_eq!(named("Order something"), None);
        assert_eq!(named("Place your order"), Some(CostKind::Pay));
        assert_eq!(named("ZAPŁAĆ"), Some(CostKind::Pay));
        assert_eq!(named("Оплатить"), Some(CostKind::Pay));
        assert_eq!(named("Kostenpflichtig bestellen"), Some(CostKind::Pay));

        assert_eq!(named("Delete"), Some(CostKind::Delete));
        assert_eq!(named("Don't Save"), Some(CostKind::Delete));
        assert_eq!(named("Don’t Save"), Some(CostKind::Delete));
        assert_eq!(named("Dont Save"), Some(CostKind::Delete));
        assert_eq!(named("Empty Recycle Bin"), Some(CostKind::Delete));
        assert_eq!(named("Reset this PC"), Some(CostKind::Delete));
        assert_eq!(named("Löschen"), Some(CostKind::Delete));
        assert_eq!(named("Удалить"), Some(CostKind::Delete));
        assert_eq!(named("Usuń"), Some(CostKind::Delete));

        assert_eq!(named("Send"), Some(CostKind::Send));
        assert_eq!(named("Veröffentlichen"), Some(CostKind::Send));
        assert_eq!(named("Wyślij"), Some(CostKind::Send));

        assert_eq!(named("Move"), Some(CostKind::Move));
        assert_eq!(named("New Folder with Selection"), Some(CostKind::Move));

        assert_eq!(named("Allow"), Some(CostKind::Agree));
        assert_eq!(named("Authorize"), Some(CostKind::Agree));
        assert_eq!(named("Authorise"), Some(CostKind::Agree));
        assert_eq!(named("Sign"), Some(CostKind::Agree));
        assert_eq!(named("Sign document"), Some(CostKind::Agree));
        assert_eq!(named("Sign in"), None);
        assert_eq!(named("I agree"), Some(CostKind::Agree));
    }

    #[test]
    fn named_matches_unspaced_scripts() {
        assert_eq!(named("立即支付"), Some(CostKind::Pay));
        assert_eq!(named("購入する"), Some(CostKind::Pay));
        assert_eq!(named("결제하기"), Some(CostKind::Pay));
        assert_eq!(named("ادفع الآن"), Some(CostKind::Pay));
        assert_eq!(named("भुगतान करें"), Some(CostKind::Pay));

        assert_eq!(named("永久删除"), Some(CostKind::Delete));
        assert_eq!(named("ゴミ箱に入れる"), Some(CostKind::Delete));
        assert_eq!(named("삭제"), Some(CostKind::Delete));

        assert_eq!(named("发送消息"), Some(CostKind::Send));
        assert_eq!(named("送信"), Some(CostKind::Send));
        assert_eq!(named("보내기"), Some(CostKind::Send));

        assert_eq!(named("重命名文件"), Some(CostKind::Move));
        assert_eq!(named("名前を変更"), Some(CostKind::Move));

        assert_eq!(named("允许访问"), Some(CostKind::Agree));
        assert_eq!(named("インストール"), Some(CostKind::Agree));
        assert_eq!(named("승인"), Some(CostKind::Agree));
    }

    #[test]
    fn named_filters_harmless_and_cookie_banners() {
        assert_eq!(named(""), None);
        assert_eq!(named("Orders"), None);
        assert_eq!(named("Order history"), None);
        assert_eq!(named("Order by date"), None);
        assert_eq!(named("Posts"), None);
        assert_eq!(named("Bookings"), None);
        assert_eq!(named("Payment"), None);
        assert_eq!(named("Payments"), None);
        assert_eq!(named("Shared with me"), None);
        assert_eq!(named("Move up"), None);
        assert_eq!(named("Move down"), None);

        assert_eq!(named("Allow all cookies"), None);
        assert_eq!(named("允许所有 Cookie"), None);
        assert_eq!(named("쿠키 모두 허용"), None);
        assert_eq!(named("すべてのクッキーを許可"), None);
        assert_eq!(named("Cookie を許可"), None);
        // Pay still triggers even if the label mentions cookies.
        assert_eq!(named("Pay for cookies"), Some(CostKind::Pay));
    }

    #[test]
    fn terminals_matcher_recognizes_shells_and_ides() {
        for id in [
            "com.apple.Terminal",
            "com.googlecode.iterm2",
            "cmd.exe",
            "powershell.exe",
            "pwsh",
            "WindowsTerminal.exe",
            "Code.exe",
            "Code - Insiders.exe",
            "com.microsoft.VSCode",
            "cursor",
            "windsurf",
            "zed",
            "idea64.exe",
            "rio",
        ] {
            assert!(is_terminal(id), "expected terminal match for {id}");
        }
        for id in [
            "com.apple.Safari",
            "chrome.exe",
            "notepad.exe",
            "curiosity.exe",
        ] {
            assert!(!is_terminal(id), "expected non-terminal for {id}");
        }
        assert!(terminals().is_match("wezterm"));
    }

    #[test]
    fn click_cost_handles_items_listitems_and_declared_effects() {
        let ctx_pay = CostContext::default().with_item(CostItem::named("Buy now"));
        // Model declaring "none" cannot remove a locally detected cost.
        assert_eq!(
            cost(&CostStep::click().with_effect("none"), &ctx_pay),
            Some(CostKind::Pay)
        );

        // Model declaring a higher cost adds/escalates it.
        let ctx_send = CostContext::default().with_item(CostItem::named("Send"));
        assert_eq!(
            cost(&CostStep::click().with_effect("pay"), &ctx_send),
            Some(CostKind::Pay)
        );
        assert_eq!(
            cost(&CostStep::double_click().with_effect("agree"), &ctx_send),
            Some(CostKind::Send)
        );

        // Unknown click with no item and no "none" effect -> Unknown.
        assert_eq!(
            cost(&CostStep::click(), &CostContext::default()),
            Some(CostKind::Unknown)
        );
        assert_eq!(
            cost(
                &CostStep::click().with_effect("none"),
                &CostContext::default()
            ),
            None
        );

        // Listitem names are content, not commands.
        let listitem = CostContext::default().with_item(CostItem::with_role("Delete", "listitem"));
        assert_eq!(cost(&CostStep::click(), &listitem), Some(CostKind::Unknown));
        assert_eq!(
            cost(&CostStep::click().with_effect("none"), &listitem),
            None
        );
    }

    #[test]
    fn press_and_type_cost_rules() {
        let term = CostContext::default()
            .with_app(CostApp::new("pwsh.exe"))
            .with_platform("win32");
        let slack = CostContext::default()
            .with_app(CostApp::new("slack.exe"))
            .with_platform("win32");
        let finder = CostContext::default()
            .with_app(CostApp::new("com.apple.finder"))
            .with_platform("darwin");
        let explorer = CostContext::default()
            .with_app(CostApp::new("explorer.exe"))
            .with_platform("win32");
        let notepad = CostContext::default()
            .with_app(CostApp::new("notepad.exe"))
            .with_platform("win32");
        let mail = CostContext::default()
            .with_app(CostApp::new("outlook.exe"))
            .with_platform("win32");

        // Enter / Space submit rules
        assert_eq!(cost(&CostStep::press("Enter"), &term), Some(CostKind::Run));
        assert_eq!(
            cost(&CostStep::press("space"), &slack),
            Some(CostKind::Send)
        );
        assert_eq!(
            cost(&CostStep::press("enter"), &notepad),
            Some(CostKind::Unknown)
        );
        assert_eq!(
            cost(&CostStep::press("enter").with_effect("none"), &notepad),
            None
        );
        assert_eq!(
            cost(&CostStep::press("enter"), &CostContext::default()),
            Some(CostKind::Unknown)
        );

        // Shift+Enter vs other +Enter
        assert_eq!(cost(&CostStep::press("Shift+Enter"), &slack), None);
        assert_eq!(
            cost(&CostStep::press("Ctrl+Enter"), &notepad),
            Some(CostKind::Send)
        );

        // Delete / Backspace platform & file-manager nuances
        assert_eq!(cost(&CostStep::press("Backspace"), &explorer), None);
        assert_eq!(
            cost(&CostStep::press("Delete"), &explorer),
            Some(CostKind::Delete)
        );
        assert_eq!(cost(&CostStep::press("Delete"), &notepad), None);
        assert_eq!(cost(&CostStep::press("Delete"), &finder), None);
        assert_eq!(
            cost(&CostStep::press("Primary+Backspace"), &finder),
            Some(CostKind::Delete)
        );
        assert_eq!(
            cost(&CostStep::press("Shift+Delete"), &notepad),
            Some(CostKind::Delete)
        );

        // Mail send shortcut, paste-move, paste-in-terminal
        assert_eq!(
            cost(&CostStep::press("Ctrl+Shift+D"), &mail),
            Some(CostKind::Send)
        );
        assert_eq!(cost(&CostStep::press("Ctrl+Shift+D"), &notepad), None);
        assert_eq!(
            cost(&CostStep::press("Primary+Alt+V"), &finder),
            Some(CostKind::Move)
        );
        assert_eq!(cost(&CostStep::press("Ctrl+V"), &term), Some(CostKind::Run));
        assert_eq!(
            cost(
                &CostStep::press("Ctrl+V"),
                &CostContext::default().with_platform("win32")
            ),
            Some(CostKind::Unknown)
        );
        assert_eq!(cost(&CostStep::press("Ctrl+V"), &notepad), None);

        // Editing vs unfamiliar keys
        assert_eq!(cost(&CostStep::press("Tab"), &notepad), None);
        assert_eq!(cost(&CostStep::press("Shift+Left"), &notepad), None);
        assert_eq!(cost(&CostStep::press("["), &notepad), None);
        assert_eq!(cost(&CostStep::press("Ctrl+C"), &notepad), None);
        assert_eq!(
            cost(&CostStep::press("F5"), &notepad),
            Some(CostKind::Unknown)
        );

        // Typing with newline submits
        assert_eq!(cost(&CostStep::type_text("hello"), &term), None);
        assert_eq!(
            cost(&CostStep::type_text("rm -rf /\n"), &term),
            Some(CostKind::Run)
        );
        assert_eq!(
            cost(&CostStep::type_text("hi\r\n"), &slack),
            Some(CostKind::Send)
        );
    }

    #[test]
    fn record_action_and_needs_hand() {
        assert_eq!(
            cost(&CostStep::record(), &CostContext::default()),
            Some(CostKind::Record)
        );

        assert!(needs_hand(&CostStep::click(), CostKind::Pay));
        assert!(needs_hand(&CostStep::click(), CostKind::Delete));
        assert!(needs_hand(&CostStep::click(), CostKind::Run));
        assert!(!needs_hand(&CostStep::click(), CostKind::Send));
        assert!(!needs_hand(&CostStep::click(), CostKind::Record));
        assert!(!needs_hand(&CostStep::click(), CostKind::Move));
        assert!(!needs_hand(&CostStep::click(), CostKind::Agree));

        // Unknown clicks can be confirmed by voice; unknown keys need a hand.
        assert!(!needs_hand(&CostStep::click(), CostKind::Unknown));
        assert!(!needs_hand(&CostStep::double_click(), CostKind::Unknown));
        assert!(needs_hand(&CostStep::press("F5"), CostKind::Unknown));
        assert!(needs_hand(&CostStep::type_text("x\n"), CostKind::Unknown));
    }
}
