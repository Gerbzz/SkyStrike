//! Pure-Rust clean-room port of OpenSky's local command parser, shortcut
//! normalizer, tool schema builder, and model plan validator
//! (`opensky/app/commands.js`, with its supporting tables from
//! `app/shortcuts.js`, `app/windows-apps.js`, `app/controls/cost.js`,
//! `app/languages.js`, and `app/phrases.json`).
//!
//! Security and safety invariants:
//! - Only [`PlanError`] variants where [`PlanError::may_request_new_plan`] is
//!   `true` may trigger a replan before dispatch; misplaced or unauthorized
//!   control references return [`PlanError::UnsupportedAction`], which must
//!   never request another plan.
//! - Control references (`click_control` / `ref`) may only be accepted alone,
//!   matching `^c[0-9a-f]{12}-[1-9][0-9]?$`, with a valid effect and no extra
//!   fields, and only when the client supports references and supplies a binding.
//! - Raw references never pass [`validate`].
//! - Empty chord components (e.g. `"+delete"`, `"ctrl++a"`, `"ctrl+enter+"`)
//!   are preserved by [`normalize_shortcut`] so [`is_valid_chord`] rejects them.
//! - [`LocalCommands`] resolves short scroll follow-ups (`"a little more"`) only
//!   within 15 seconds of a completed local scroll, and refuses `"press next"` /
//!   `"press prior"` as local Page Down/Up shortcuts so button requests are not
//!   misrouted.

use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;
use std::time::Instant;

use regex_automata::meta::Regex;
use regex_automata::util::captures::Captures;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Maximum actions allowed per desktop tool call.
pub const MAX_STEPS: usize = 8;

/// Maximum AI rounds allowed per request before pausing for user review.
pub const MAX_ROUNDS: usize = 20;

/// Maximum UTF-16 code units allowed in `open`, `type`, `press`, or `label` text.
pub const MAX_TEXT_UTF16: usize = 5_000;

/// Maximum absolute scroll delta allowed per `scroll` step.
pub const MAX_SCROLL_DELTA: i32 = 3_000;

/// Minimum recording duration in whole seconds.
pub const MIN_RECORD_SECONDS: u32 = 1;

/// Maximum recording duration in whole seconds.
pub const MAX_RECORD_SECONDS: u32 = 15;

/// Upper bound of the normalized screen coordinate space (`0..=1000`).
pub const MAX_COORD: f64 = 1_000.0;

/// Time window (ms) during which a local scroll follow-up may reuse direction.
pub const FOLLOW_UP_WINDOW_MS: f64 = 15_000.0;

/// User/model guidance shown when an unsupported app is passed to `open`.
pub const OPEN_HINT: &str = "Use open only for listed app and folder names. It cannot search. For an unlisted app, use a clearly identified icon on the current screen or explain the limitation. Never substitute a different app. For a website, open browser, press primary+l, type its address and press enter.";

/// User/model guidance shown when an unsupported shortcut is passed to `press`.
pub const SHORTCUT_HINT: &str = "Use press for one key or chord such as down, enter, primary+l or primary+c. Modifiers (primary for Cmd or Ctrl, ctrl, alt, shift, meta) cannot be pressed alone.";

/// Response given when a model emits multiple desktop calls in one turn.
pub const ONE_AT_A_TIME: &str =
    "Not sent. Send one call at a time and inspect the new screen before the next one.";

/// Message shown when a request pauses after [`MAX_ROUNDS`].
pub const LONG_PAUSE: &str = "Paused \u{00b7} This is taking a while. Check the screen, then carry on if it\u{2019}s going well.";

const INVALID_POSITION_HINT: &str = "Give x and y from 0 to 1000 on the latest image. For copy_region give x, y, w and h of the requested image. To copy text, use the app's Copy command. If the target is unclear, ask the user.";

const INVALID_EFFECT_HINT: &str = "Give every step an effect from the list, also a label or a box. Use none if it causes nothing.";

const INVALID_REGION_HINT: &str = "Give x, y, w and h from 0 to 1000, with w and h above 0 and the whole region inside the image.";

/// Supported folder names for `open`.
pub const FOLDERS: &[&str] = &["desktop", "downloads", "documents", "pictures", "videos"];

/// Additional Windows-only application identifiers from `windows-apps.js`.
pub const WINDOWS_APPS: &[&str] = &[
    "chrome", "edge", "word", "excel", "vscode", "whatsapp", "teams",
];

/// Cross-platform program catalog from `commands.js`.
pub const PROGRAMS: &[ProgramSpec] = &[
    ProgramSpec {
        id: "calendar",
        mac_name: "Calendar",
        win_target: Some("outlookcal:"),
    },
    ProgramSpec {
        id: "mail",
        mac_name: "Mail",
        win_target: Some("mailto:"),
    },
    ProgramSpec {
        id: "calculator",
        mac_name: "Calculator",
        win_target: Some("calc.exe"),
    },
    ProgramSpec {
        id: "notes",
        mac_name: "Notes",
        win_target: Some("notepad.exe"),
    },
    ProgramSpec {
        id: "files",
        mac_name: "Finder",
        win_target: Some("explorer.exe"),
    },
    ProgramSpec {
        id: "browser",
        mac_name: "Safari",
        win_target: Some("https://www.google.com"),
    },
    ProgramSpec {
        id: "settings",
        mac_name: "System Settings",
        win_target: Some("ms-settings:"),
    },
    ProgramSpec {
        id: "music",
        mac_name: "Music",
        win_target: Some("spotify:"),
    },
    ProgramSpec {
        id: "camera",
        mac_name: "Photo Booth",
        win_target: Some("microsoft.windows.camera:"),
    },
    ProgramSpec {
        id: "spotify",
        mac_name: "Spotify",
        win_target: Some("spotify:"),
    },
    ProgramSpec {
        id: "chrome",
        mac_name: "Google Chrome",
        win_target: None,
    },
    ProgramSpec {
        id: "slack",
        mac_name: "Slack",
        win_target: Some("slack:"),
    },
    ProgramSpec {
        id: "discord",
        mac_name: "Discord",
        win_target: Some("discord:"),
    },
    ProgramSpec {
        id: "textedit",
        mac_name: "TextEdit",
        win_target: Some("notepad.exe"),
    },
    ProgramSpec {
        id: "notepad",
        mac_name: "TextEdit",
        win_target: Some("notepad.exe"),
    },
];

/// Base desktop actions accepted by [`validate`].
pub const ACTIONS: &[&str] = &[
    "open",
    "move",
    "click",
    "double_click",
    "right_click",
    "scroll",
    "press",
    "type",
    "label",
    "box",
    "line",
    "copy_region",
    "record",
    "wait",
];

/// Declared step effect enum values from `controls/cost.js`.
pub const EFFECTS: &[&str] = &["none", "pay", "delete", "run", "send", "move", "agree"];

/// Model-facing aliases that resolve to canonical program or Windows app IDs.
const APP_ALIASES: &[(&str, &str)] = &[
    ("safari", "browser"),
    ("web browser", "browser"),
    ("default browser", "browser"),
    ("google chrome", "chrome"),
    ("microsoft edge", "edge"),
    ("microsoft word", "word"),
    ("microsoft excel", "excel"),
    ("microsoft teams", "teams"),
    ("visual studio code", "vscode"),
    ("vs code", "vscode"),
    ("finder", "files"),
    ("file explorer", "files"),
    ("system settings", "settings"),
    ("system preferences", "settings"),
    ("photo booth", "camera"),
    ("apple music", "music"),
];

/// Canonical key alias table for [`normalize_shortcut`].
const KEY_ALIASES: &[(&str, &str)] = &[
    ("control", "ctrl"),
    ("ctl", "ctrl"),
    ("cmd", "primary"),
    ("command", "primary"),
    ("win", "meta"),
    ("windows", "meta"),
    ("super", "meta"),
    ("os", "meta"),
    ("gui", "meta"),
    ("option", "alt"),
    ("opt", "alt"),
    ("return", "enter"),
    ("cr", "enter"),
    ("esc", "escape"),
    ("del", "delete"),
    ("bs", "backspace"),
    ("spacebar", "space"),
    ("space bar", "space"),
    ("arrowup", "up"),
    ("arrow_up", "up"),
    ("arrow up", "up"),
    ("arrowdown", "down"),
    ("arrow_down", "down"),
    ("arrow down", "down"),
    ("arrowleft", "left"),
    ("arrow_left", "left"),
    ("arrow left", "left"),
    ("arrowright", "right"),
    ("arrow_right", "right"),
    ("arrow right", "right"),
    ("pgup", "pageup"),
    ("page_up", "pageup"),
    ("page up", "pageup"),
    ("prior", "pageup"),
    ("pgdn", "pagedown"),
    ("page_down", "pagedown"),
    ("page down", "pagedown"),
    ("next", "pagedown"),
    ("equal", "="),
    ("equals", "="),
    ("minus", "-"),
    ("dash", "-"),
    ("hyphen", "-"),
    ("comma", ","),
    ("period", "."),
    ("dot", "."),
    ("slash", "/"),
    ("forwardslash", "/"),
    ("bracketleft", "["),
    ("leftbracket", "["),
    ("bracketright", "]"),
    ("rightbracket", "]"),
];

/// Cross-platform spoken shortcut phrases from `shortcuts.js`.
const SHORTCUT_KEYS: &[(&str, &str)] = &[
    ("new tab", "primary+t"),
    ("open a new tab", "primary+t"),
    ("open new tab", "primary+t"),
    ("next tab", "ctrl+tab"),
    ("previous tab", "ctrl+shift+tab"),
    ("last tab", "primary+9"),
    ("reopen closed tab", "primary+shift+t"),
    ("reopen the last tab", "primary+shift+t"),
    ("address bar", "primary+l"),
    ("select the address bar", "primary+l"),
    ("focus the address bar", "primary+l"),
    ("find on page", "primary+f"),
    ("find on this page", "primary+f"),
    ("zoom in", "primary+="),
    ("zoom out", "primary+-"),
    ("reset zoom", "primary+0"),
    ("actual size", "primary+0"),
    ("page down", "pagedown"),
    ("page up", "pageup"),
    ("select all", "primary+a"),
    ("copy selection", "primary+c"),
    ("copy the selection", "primary+c"),
    ("copy selected text", "primary+c"),
    ("bold the selection", "primary+b"),
    ("bold selected text", "primary+b"),
    ("italicize the selection", "primary+i"),
    ("italicize selected text", "primary+i"),
    ("underline the selection", "primary+u"),
    ("underline selected text", "primary+u"),
];

/// Platform-dependent navigation shortcuts `(phrase, darwin_chord, other_chord)`.
const SHORTCUT_NAV: &[(&str, &str, &str)] = &[
    ("go back", "primary+[", "alt+left"),
    ("go forward", "primary+]", "alt+right"),
    ("switch apps", "primary+tab", "alt+tab"),
    ("scroll to the top", "primary+up", "ctrl+home"),
    ("scroll to the bottom", "primary+down", "ctrl+end"),
    ("start of line", "primary+left", "home"),
    ("end of line", "primary+right", "end"),
    (
        "select to the start of the line",
        "primary+shift+left",
        "shift+home",
    ),
    (
        "select to the end of the line",
        "primary+shift+right",
        "shift+end",
    ),
    ("select previous word", "alt+shift+left", "ctrl+shift+left"),
    ("select next word", "alt+shift+right", "ctrl+shift+right"),
];

/// Supported language codes matching `languages.js` (`whisperCodes ∪ otherCodes \ {tl, jw, no}`).
const SUPPORTED_LANGUAGES: &[&str] = &[
    "af", "am", "ar", "as", "az", "ba", "be", "bg", "bn", "bo", "br", "bs", "ca", "cs", "cy", "da",
    "de", "el", "en", "es", "et", "eu", "fa", "fi", "fr", "gl", "gu", "ha", "haw", "he", "hi",
    "hr", "ht", "hu", "hy", "id", "is", "it", "ja", "ka", "kk", "km", "kn", "ko", "la", "lb", "ln",
    "lo", "lt", "lv", "mg", "mi", "mk", "ml", "mn", "mr", "ms", "mt", "my", "ne", "nl", "nn", "oc",
    "pa", "pl", "ps", "pt", "ro", "ru", "sa", "sd", "si", "sk", "sl", "sn", "sq", "sr", "su", "sv",
    "sw", "ta", "te", "tg", "th", "tk", "tr", "tt", "uk", "ur", "uz", "vi", "yi", "yo", "zh", "fo",
    "ab", "ace", "ak", "ast", "awa", "az-Arab", "bal", "ban", "bem", "bho", "bm", "brx", "ckb",
    "co", "cv", "doi", "dyo", "dv", "dz", "ee", "eo", "ff", "fil", "fon", "fy", "ga", "gd", "gom",
    "gsw", "hil", "hmn", "ig", "ilo", "jv", "kab", "kam", "kg", "ki", "kok", "kr", "ks", "ku",
    "ky", "lg", "lu", "lua", "luo", "mai", "mni", "mos", "nd", "nds", "new", "nso", "ny", "om",
    "or", "os", "pcm", "raj", "rn", "rw", "sat", "sc", "scn", "se", "sg", "ss", "st", "syr", "ti",
    "tn", "ts", "ug", "ve", "wal", "wo", "xh", "yue", "za", "zgh", "zu", "zh-Hans", "zh-Hant",
    "pt-BR", "pt-PT", "sr-Latn", "pa-Arab", "nb",
];

type QuickPhraseRow = (
    &'static str,
    &'static [&'static str],
    &'static [&'static str],
    &'static [&'static str],
    &'static [&'static str],
);

/// Multilingual quick-command phrasebook `(code, down, up, calculator, browser)`
/// extracted verbatim from `opensky/app/phrases.json`.
const QUICK_PHRASES: &[QuickPhraseRow] = &[
    (
        "af",
        &["Rollees af", "Blaai af"],
        &["Rollees op", "Blaai op"],
        &["Maak die sakrekenaar oop"],
        &["Maak die blaaier oop"],
    ),
    (
        "am",
        &["ወደ ታች ሸብልል"],
        &["ወደ ላይ ሸብልል"],
        &["ካልኩሌተር ክፈት"],
        &["አሳሹን ክፈት"],
    ),
    (
        "ar",
        &["مرر للأسفل", "مرر لأسفل", "مرر إلى الأسفل", "انزل للأسفل"],
        &["مرر للأعلى", "مرر لأعلى", "مرر إلى الأعلى", "اصعد للأعلى"],
        &[
            "افتح الآلة الحاسبة",
            "افتح الحاسبة",
            "افتح الالة الحاسبة",
            "إفتح الآلة الحاسبة",
            "إفتح الحاسبة",
        ],
        &["افتح المتصفح"],
    ),
    (
        "az",
        &["Aşağı sürüşdür"],
        &["Yuxarı sürüşdür"],
        &["Kalkulyatoru aç"],
        &["Brauzeri aç"],
    ),
    (
        "bg",
        &["Превърти надолу"],
        &["Превърти нагоре"],
        &["Отвори калкулатора"],
        &["Отвори браузъра"],
    ),
    (
        "bn",
        &["নিচে স্ক্রল করো", "নিচে স্ক্রল করুন"],
        &["উপরে স্ক্রল করো", "উপরে স্ক্রল করুন"],
        &["ক্যালকুলেটর খোলো", "ক্যালকুলেটর খুলুন"],
        &["ব্রাউজার খোলো", "ব্রাউজার খুলুন"],
    ),
    (
        "ca",
        &["Desplaça’t cap avall"],
        &["Desplaça’t cap amunt"],
        &["Obre la calculadora"],
        &["Obre el navegador"],
    ),
    (
        "cs",
        &["Přejdi dolů", "Posuň stránku dolů"],
        &["Přejdi nahoru", "Posuň stránku nahoru"],
        &["Otevři kalkulačku"],
        &["Otevři prohlížeč"],
    ),
    (
        "da",
        &["Rul ned"],
        &["Rul op"],
        &["Åbn lommeregneren"],
        &["Åbn browseren"],
    ),
    (
        "de",
        &[
            "Scrolle nach unten",
            "Scroll nach unten",
            "Nach unten scrollen",
        ],
        &[
            "Scrolle nach oben",
            "Scroll nach oben",
            "Nach oben scrollen",
        ],
        &["Öffne den Taschenrechner", "Rechner öffnen"],
        &["Öffne den Browser", "Browser öffnen"],
    ),
    (
        "el",
        &["Κάνε κύλιση προς τα κάτω", "Κύλιση προς τα κάτω"],
        &["Κάνε κύλιση προς τα πάνω", "Κύλιση προς τα πάνω"],
        &["Άνοιξε την αριθμομηχανή"],
        &["Άνοιξε το πρόγραμμα περιήγησης"],
    ),
    (
        "en",
        &["Scroll down"],
        &["Scroll up"],
        &["Open calculator"],
        &["Open browser"],
    ),
    (
        "es",
        &[
            "Desplázate hacia abajo",
            "Desplazate hacia abajo",
            "Desplásate hacia abajo",
            "Desplázate abajo",
            "Desplaza hacia abajo",
            "Baja la página",
        ],
        &[
            "Desplázate hacia arriba",
            "Desplazate hacia arriba",
            "Desplásate hacia arriba",
            "Desplázate arriba",
            "Desplaza hacia arriba",
            "Sube la página",
        ],
        &["Abre la calculadora"],
        &["Abre el navegador"],
    ),
    (
        "et",
        &["Keri alla"],
        &["Keri üles"],
        &["Ava kalkulaator"],
        &["Ava brauser"],
    ),
    (
        "fa",
        &["به پایین برو", "به پایین پیمایش کن", "به پایین اسکرول کن"],
        &["به بالا برو", "به بالا پیمایش کن", "به بالا اسکرول کن"],
        &["ماشین حساب را باز کن", "ماشین\u{200c}حساب را باز کن"],
        &["مرورگر را باز کن"],
    ),
    (
        "fi",
        &["Vieritä alas"],
        &["Vieritä ylös"],
        &["Avaa laskin"],
        &["Avaa selain"],
    ),
    (
        "fil",
        &["Mag-scroll pababa"],
        &["Mag-scroll pataas"],
        &["Buksan ang calculator"],
        &["Buksan ang browser"],
    ),
    (
        "fr",
        &[
            "Défile vers le bas",
            "Fais défiler vers le bas",
            "Faites défiler vers le bas",
        ],
        &[
            "Défile vers le haut",
            "Fais défiler vers le haut",
            "Faites défiler vers le haut",
        ],
        &["Ouvre la calculatrice"],
        &["Ouvre le navigateur"],
    ),
    (
        "gu",
        &["નીચે સ્ક્રોલ કરો"],
        &["ઉપર સ્ક્રોલ કરો"],
        &["કેલ્ક્યુલેટર ખોલો"],
        &["બ્રાઉઝર ખોલો"],
    ),
    (
        "ha",
        &["Gungura ƙasa", "Gungura kasa"],
        &["Gungura sama"],
        &["Buɗe kalkuleta", "Bude kalkuleta"],
        &["Buɗe burauza"],
    ),
    (
        "he",
        &["גלול למטה"],
        &["גלול למעלה"],
        &["פתח את המחשבון"],
        &["פתח את הדפדפן"],
    ),
    (
        "hi",
        &["नीचे स्क्रॉल करो", "नीचे स्क्रॉल करें", "नीचे स्क्रोल करो"],
        &["ऊपर स्क्रॉल करो", "ऊपर स्क्रॉल करें", "ऊपर स्क्रोल करो"],
        &["कैलकुलेटर खोलो", "कैलकुलेटर खोलें", "कैलकुलेटर खोल दो"],
        &["ब्राउज़र खोलो", "ब्राउजर खोलो", "ब्राउज़र खोलें"],
    ),
    (
        "hr",
        &["Pomakni se dolje"],
        &["Pomakni se gore"],
        &["Otvori kalkulator"],
        &["Otvori preglednik"],
    ),
    (
        "hu",
        &["Görgess lefelé", "Görgess le"],
        &["Görgess felfelé", "Görgess fel"],
        &["Nyisd meg a számológépet"],
        &["Nyisd meg a böngészőt"],
    ),
    (
        "id",
        &["Gulir ke bawah", "Gulir turun"],
        &["Gulir ke atas", "Gulir naik"],
        &["Buka kalkulator"],
        &["Buka peramban", "Buka browser"],
    ),
    (
        "ig",
        &["Pịgharịa gaa na ala"],
        &["Pịgharịa gaa n’elu"],
        &["Mepee kalkuleto"],
        &["Mepee ihe nchọgharị"],
    ),
    (
        "it",
        &["Scorri in basso", "Scorri verso il basso", "Scorri giù"],
        &["Scorri in alto", "Scorri verso l’alto", "Scorri su"],
        &["Apri la calcolatrice"],
        &["Apri il browser"],
    ),
    (
        "ja",
        &["下にスクロール", "下にスクロールして", "下へスクロールして"],
        &["上にスクロール", "上にスクロールして", "上へスクロールして"],
        &["電卓を開いて", "電卓を開く", "電卓を開いてください"],
        &["ブラウザを開いて", "ブラウザーを開いて"],
    ),
    (
        "kk",
        &["Төмен айналдыр"],
        &["Жоғары айналдыр"],
        &["Калькуляторды аш"],
        &["Браузерді аш"],
    ),
    (
        "kn",
        &["ಕೆಳಗೆ ಸ್ಕ್ರಾಲ್ ಮಾಡಿ"],
        &["ಮೇಲೆ ಸ್ಕ್ರಾಲ್ ಮಾಡಿ"],
        &["ಕ್ಯಾಲ್ಕುಲೇಟರ್ ತೆರೆಯಿರಿ"],
        &["ಬ್ರೌಸರ್ ತೆರೆಯಿರಿ"],
    ),
    (
        "ko",
        &["아래로 스크롤", "아래로 스크롤해 줘", "아래로 스크롤해줘"],
        &["위로 스크롤", "위로 스크롤해 줘", "위로 스크롤해줘"],
        &["계산기 열어 줘", "계산기 열어줘", "계산기를 열어줘"],
        &["브라우저 열어 줘", "브라우저 열어줘"],
    ),
    (
        "lt",
        &["Slink žemyn"],
        &["Slink aukštyn"],
        &["Atidaryk skaičiuotuvą"],
        &["Atidaryk naršyklę"],
    ),
    (
        "lv",
        &["Ritini uz leju"],
        &["Ritini uz augšu"],
        &["Atver kalkulatoru"],
        &["Atver pārlūku"],
    ),
    (
        "mg",
        &["Ahodino midina"],
        &["Ahodino miakatra"],
        &["Sokafy ny milina fanaovana kajy"],
        &["Sokafy ny navigateur"],
    ),
    (
        "ml",
        &["താഴേക്ക് സ്ക്രോൾ ചെയ്യൂ"],
        &["മുകളിലേക്ക് സ്ക്രോൾ ചെയ്യൂ"],
        &["കാൽക്കുലേറ്റർ തുറക്കൂ"],
        &["ബ്രൗസർ തുറക്കൂ"],
    ),
    (
        "mr",
        &["खाली स्क्रोल करा"],
        &["वर स्क्रोल करा"],
        &["कॅल्क्युलेटर उघडा"],
        &["ब्राउझर उघडा"],
    ),
    (
        "ms",
        &["Tatal ke bawah"],
        &["Tatal ke atas"],
        &["Buka kalkulator"],
        &["Buka pelayar"],
    ),
    (
        "nb",
        &["Rull ned", "Bla ned"],
        &["Rull opp", "Bla opp"],
        &["Åpne kalkulatoren"],
        &["Åpne nettleseren"],
    ),
    (
        "ne",
        &["तल स्क्रोल गर्नुहोस्"],
        &["माथि स्क्रोल गर्नुहोस्"],
        &["क्याल्कुलेटर खोल्नुहोस्"],
        &["ब्राउजर खोल्नुहोस्"],
    ),
    (
        "nl",
        &["Scroll omlaag", "Scroll naar beneden"],
        &["Scroll omhoog", "Scroll naar boven"],
        &["Open de rekenmachine"],
        &["Open de browser"],
    ),
    (
        "pa",
        &["ਹੇਠਾਂ ਸਕ੍ਰੋਲ ਕਰੋ"],
        &["ਉੱਪਰ ਸਕ੍ਰੋਲ ਕਰੋ"],
        &["ਕੈਲਕੁਲੇਟਰ ਖੋਲ੍ਹੋ"],
        &["ਬ੍ਰਾਊਜ਼ਰ ਖੋਲ੍ਹੋ"],
    ),
    (
        "pl",
        &["Przewiń w dół", "Przewiń stronę w dół"],
        &["Przewiń w górę", "Przewiń stronę w górę"],
        &["Otwórz kalkulator"],
        &["Otwórz przeglądarkę"],
    ),
    (
        "pt",
        &["Role para baixo", "Rola para baixo", "Desloca para baixo"],
        &["Role para cima", "Rola para cima", "Desloca para cima"],
        &["Abra a calculadora", "Abre a calculadora"],
        &["Abra o navegador", "Abre o navegador"],
    ),
    (
        "pt-BR",
        &["Role para baixo", "Rola para baixo"],
        &["Role para cima", "Rola para cima"],
        &["Abra a calculadora", "Abre a calculadora"],
        &["Abra o navegador", "Abre o navegador"],
    ),
    (
        "ro",
        &["Derulează în jos"],
        &["Derulează în sus"],
        &["Deschide calculatorul"],
        &["Deschide browserul"],
    ),
    (
        "ru",
        &["Прокрути вниз", "Прокрути страницу вниз", "Листай вниз"],
        &["Прокрути вверх", "Прокрути страницу вверх", "Листай вверх"],
        &["Открой калькулятор"],
        &["Открой браузер"],
    ),
    (
        "sk",
        &["Posuň stránku nadol"],
        &["Posuň stránku nahor"],
        &["Otvor kalkulačku"],
        &["Otvor prehliadač"],
    ),
    (
        "sl",
        &["Pomakni se navzdol"],
        &["Pomakni se navzgor"],
        &["Odpri kalkulator"],
        &["Odpri brskalnik"],
    ),
    (
        "so",
        &["Hoos u rog"],
        &["Kor u rog"],
        &["Fur xisaabiyaha"],
        &["Fur biraawsarka"],
    ),
    (
        "sr",
        &["Помери се надоле"],
        &["Помери се нагоре"],
        &["Отвори калкулатор"],
        &["Отвори прегледач"],
    ),
    (
        "sr-Latn",
        &["Pomeri se nadole"],
        &["Pomeri se nagore"],
        &["Otvori kalkulator"],
        &["Otvori pregledač"],
    ),
    (
        "sv",
        &["Rulla nedåt", "Skrolla ner"],
        &["Rulla uppåt", "Skrolla upp"],
        &["Öppna miniräknaren"],
        &["Öppna webbläsaren"],
    ),
    (
        "sw",
        &["Sogeza chini", "Sogeza ukurasa chini"],
        &["Sogeza juu", "Sogeza ukurasa juu"],
        &["Fungua kikokotoo"],
        &["Fungua kivinjari"],
    ),
    (
        "ta",
        &["கீழே உருட்டு", "கீழே ஸ்க்ரோல் செய்"],
        &["மேலே உருட்டு", "மேலே ஸ்க்ரோல் செய்"],
        &["கணிப்பானைத் திற"],
        &["உலாவியைத் திற"],
    ),
    (
        "te",
        &["కిందికి స్క్రోల్ చేయి"],
        &["పైకి స్క్రోల్ చేయి"],
        &["కాలిక్యులేటర్ తెరువు"],
        &["బ్రౌజర్ తెరువు"],
    ),
    (
        "th",
        &["เลื่อนลง", "เลื่อนหน้าลง"],
        &["เลื่อนขึ้น", "เลื่อนหน้าขึ้น"],
        &["เปิดเครื่องคิดเลข"],
        &["เปิดเบราว์เซอร์"],
    ),
    (
        "tr",
        &["Aşağı kaydır", "Aşağıya kaydır"],
        &["Yukarı kaydır", "Yukarıya kaydır"],
        &["Hesap makinesini aç"],
        &["Tarayıcıyı aç"],
    ),
    (
        "uk",
        &["Прокрути вниз", "Прокрути сторінку вниз"],
        &["Прокрути вгору", "Прокрути сторінку вгору"],
        &["Відкрий калькулятор"],
        &["Відкрий браузер"],
    ),
    (
        "ur",
        &["نیچے اسکرول کرو", "نیچے سکرول کریں"],
        &["اوپر اسکرول کرو", "اوپر سکرول کریں"],
        &["کیلکولیٹر کھولو"],
        &["براؤزر کھولو"],
    ),
    (
        "uz",
        &["Pastga aylantir"],
        &["Yuqoriga aylantir"],
        &["Kalkulyatorni och"],
        &["Brauzerni och"],
    ),
    (
        "vi",
        &["Cuộn xuống", "Cuộn trang xuống"],
        &["Cuộn lên", "Cuộn trang lên"],
        &["Mở máy tính"],
        &["Mở trình duyệt"],
    ),
    (
        "xh",
        &["Skrolela ezantsi"],
        &["Skrolela phezulu"],
        &["Vula isixhobo sokubala"],
        &["Vula ibhrawuza"],
    ),
    (
        "yo",
        &["Yi lọ sí ìsàlẹ̀", "Yi lọ si isalẹ"],
        &["Yi lọ sí òkè", "Yi lọ si oke"],
        &["Ṣí ẹ̀rọ ìṣirò"],
        &["Ṣí aṣàwákiri"],
    ),
    (
        "yue",
        &["向下碌", "碌落去"],
        &["向上碌", "碌上去"],
        &["打開計數機", "開計數機"],
        &["打開瀏覽器"],
    ),
    (
        "zh",
        &[
            "向下滚动",
            "往下滚动",
            "往下滚",
            "下滑",
            "往下滑",
            "向下滾動",
            "往下滾動",
        ],
        &[
            "向上滚动",
            "往上滚动",
            "往上滚",
            "上滑",
            "往上滑",
            "向上滾動",
            "往上滾動",
        ],
        &["打开计算器", "打開計算器", "打開計算機"],
        &["打开浏览器", "打開瀏覽器"],
    ),
    (
        "zh-Hant",
        &["向下捲動", "向下滾動", "往下捲動"],
        &["向上捲動", "向上滾動", "往上捲動"],
        &["打開計算機", "打開計算器", "開啟計算機", "打开计算器"],
        &["打開瀏覽器", "開啟瀏覽器"],
    ),
    (
        "zu",
        &["Skrolela phansi"],
        &["Skrolela phezulu"],
        &["Vula isibali"],
        &["Vula isiphequluli"],
    ),
];

/// Host platform selector for platform-specific apps and shortcuts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Platform {
    Darwin,
    Win32,
    Linux,
}

impl Platform {
    /// Detect the current target platform at compile time.
    pub const fn current() -> Self {
        if cfg!(target_os = "macos") {
            Self::Darwin
        } else if cfg!(target_os = "windows") {
            Self::Win32
        } else {
            Self::Linux
        }
    }

    /// Parse a Node-style platform identifier (`"darwin"`, `"win32"`, `"linux"`).
    pub fn from_id(id: &str) -> Self {
        match id {
            "darwin" | "macos" => Self::Darwin,
            "win32" | "windows" => Self::Win32,
            _ => Self::Linux,
        }
    }

    /// Node-style platform string.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Darwin => "darwin",
            Self::Win32 => "win32",
            Self::Linux => "linux",
        }
    }
}

/// Canonical program entry from `commands.js`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProgramSpec {
    pub id: &'static str,
    pub mac_name: &'static str,
    pub win_target: Option<&'static str>,
}

/// Canonical action names supported by the desktop tool schema.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActionKind {
    Open,
    Move,
    Click,
    DoubleClick,
    RightClick,
    Scroll,
    Press,
    Type,
    Label,
    Box,
    Line,
    CopyRegion,
    Record,
    Wait,
    Zoom,
    ClickControl,
}

impl ActionKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Open => "open",
            Self::Move => "move",
            Self::Click => "click",
            Self::DoubleClick => "double_click",
            Self::RightClick => "right_click",
            Self::Scroll => "scroll",
            Self::Press => "press",
            Self::Type => "type",
            Self::Label => "label",
            Self::Box => "box",
            Self::Line => "line",
            Self::CopyRegion => "copy_region",
            Self::Record => "record",
            Self::Wait => "wait",
            Self::Zoom => "zoom",
            Self::ClickControl => "click_control",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "open" => Some(Self::Open),
            "move" => Some(Self::Move),
            "click" => Some(Self::Click),
            "double_click" => Some(Self::DoubleClick),
            "right_click" => Some(Self::RightClick),
            "scroll" => Some(Self::Scroll),
            "press" => Some(Self::Press),
            "type" => Some(Self::Type),
            "label" => Some(Self::Label),
            "box" => Some(Self::Box),
            "line" => Some(Self::Line),
            "copy_region" => Some(Self::CopyRegion),
            "record" => Some(Self::Record),
            "wait" => Some(Self::Wait),
            "zoom" => Some(Self::Zoom),
            "click_control" => Some(Self::ClickControl),
            _ => None,
        }
    }

    pub const fn is_base_action(self) -> bool {
        !matches!(self, Self::Zoom | Self::ClickControl)
    }
}

/// Declared consequence class for a model-proposed desktop step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Effect {
    None,
    Pay,
    Delete,
    Run,
    Send,
    Move,
    Agree,
}

impl Effect {
    pub const ALL: &'static [Self] = &[
        Self::None,
        Self::Pay,
        Self::Delete,
        Self::Run,
        Self::Send,
        Self::Move,
        Self::Agree,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Pay => "pay",
            Self::Delete => "delete",
            Self::Run => "run",
            Self::Send => "send",
            Self::Move => "move",
            Self::Agree => "agree",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "none" => Some(Self::None),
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

/// One desktop command step produced locally or proposed by a model.
///
/// String-typed `action` and `effect` fields allow [`validate`],
/// [`validate_model`], and [`reference_step`] to inspect and reject malformed
/// or unknown model payloads accurately.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CommandStep {
    pub action: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub x: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub y: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub w: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub h: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dy: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seconds: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub effect: Option<String>,
    #[serde(rename = "ref", skip_serializing_if = "Option::is_none")]
    pub ref_id: Option<String>,
}

impl CommandStep {
    pub fn open(app: impl Into<String>) -> Self {
        Self {
            action: "open".to_string(),
            text: Some(app.into()),
            ..Self::default()
        }
    }

    pub fn press(chord: impl Into<String>) -> Self {
        Self {
            action: "press".to_string(),
            text: Some(chord.into()),
            ..Self::default()
        }
    }

    pub fn type_text(text: impl Into<String>) -> Self {
        Self {
            action: "type".to_string(),
            text: Some(text.into()),
            ..Self::default()
        }
    }

    pub fn label(text: impl Into<String>, x: f64, y: f64) -> Self {
        Self {
            action: "label".to_string(),
            text: Some(text.into()),
            x: Some(x),
            y: Some(y),
            ..Self::default()
        }
    }

    pub fn scroll(dy: f64) -> Self {
        Self {
            action: "scroll".to_string(),
            dy: Some(dy),
            ..Self::default()
        }
    }

    pub fn click() -> Self {
        Self {
            action: "click".to_string(),
            ..Self::default()
        }
    }

    pub fn double_click() -> Self {
        Self {
            action: "double_click".to_string(),
            ..Self::default()
        }
    }

    pub fn right_click() -> Self {
        Self {
            action: "right_click".to_string(),
            ..Self::default()
        }
    }

    pub fn move_to(x: f64, y: f64) -> Self {
        Self {
            action: "move".to_string(),
            x: Some(x),
            y: Some(y),
            ..Self::default()
        }
    }

    pub fn record(seconds: f64) -> Self {
        Self {
            action: "record".to_string(),
            seconds: Some(seconds),
            ..Self::default()
        }
    }

    pub fn copy_region(x: f64, y: f64, w: f64, h: f64) -> Self {
        Self {
            action: "copy_region".to_string(),
            x: Some(x),
            y: Some(y),
            w: Some(w),
            h: Some(h),
            ..Self::default()
        }
    }

    pub fn click_control(ref_id: impl Into<String>, effect: Effect) -> Self {
        Self {
            action: "click_control".to_string(),
            ref_id: Some(ref_id.into()),
            effect: Some(effect.as_str().to_string()),
            ..Self::default()
        }
    }

    pub fn with_effect(mut self, effect: Effect) -> Self {
        self.effect = Some(effect.as_str().to_string());
        self
    }

    pub fn with_xy(mut self, x: f64, y: f64) -> Self {
        self.x = Some(x);
        self.y = Some(y);
        self
    }

    /// True if no fields outside `action`, `ref`, and `effect` are populated.
    fn has_only_reference_fields(&self) -> bool {
        self.x.is_none()
            && self.y.is_none()
            && self.w.is_none()
            && self.h.is_none()
            && self.text.is_none()
            && self.dy.is_none()
            && self.seconds.is_none()
    }
}

/// Capabilities describing whether a client supports one-use control references.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ReferenceCapabilities {
    pub control_refs: bool,
    pub has_observe: bool,
    pub has_bind: bool,
}

/// Errors produced when validating a plan or control reference.
///
/// Only the six `InvalidPlan` variants may request a new plan before dispatch.
/// [`PlanError::UnsupportedAction`] corresponds to OpenSky's plain
/// `Error("Unsupported action")` and must never trigger replanning.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum PlanError {
    #[error("{message}")]
    InvalidPlan {
        message: String,
        hint: Option<String>,
    },
    #[error("{message}")]
    InvalidPosition { message: String, hint: String },
    #[error("{message}")]
    InvalidStepCount { message: String },
    #[error("{message}")]
    InvalidEffect { message: String, hint: String },
    #[error("{message}")]
    UnsupportedCommand { message: String, hint: String },
    #[error("Invalid region")]
    InvalidCloseup { hint: String },
    #[error("Unsupported action")]
    UnsupportedAction,
}

impl PlanError {
    pub fn invalid_plan(message: impl Into<String>, hint: Option<impl Into<String>>) -> Self {
        Self::InvalidPlan {
            message: message.into(),
            hint: hint.map(Into::into),
        }
    }

    pub fn invalid_position(message: impl Into<String>) -> Self {
        Self::InvalidPosition {
            message: message.into(),
            hint: INVALID_POSITION_HINT.to_string(),
        }
    }

    pub fn invalid_step_count(message: impl Into<String>) -> Self {
        Self::InvalidStepCount {
            message: message.into(),
        }
    }

    pub fn invalid_effect(message: impl Into<String>) -> Self {
        Self::InvalidEffect {
            message: message.into(),
            hint: INVALID_EFFECT_HINT.to_string(),
        }
    }

    pub fn unsupported_command(message: impl Into<String>, hint: impl Into<String>) -> Self {
        Self::UnsupportedCommand {
            message: message.into(),
            hint: hint.into(),
        }
    }

    pub fn invalid_closeup(hint: impl Into<String>) -> Self {
        Self::InvalidCloseup { hint: hint.into() }
    }

    /// Primary error message matching OpenSky's `err.message`.
    pub fn message(&self) -> &str {
        match self {
            Self::InvalidPlan { message, .. }
            | Self::InvalidPosition { message, .. }
            | Self::InvalidStepCount { message }
            | Self::InvalidEffect { message, .. }
            | Self::UnsupportedCommand { message, .. } => message,
            Self::InvalidCloseup { .. } => "Invalid region",
            Self::UnsupportedAction => "Unsupported action",
        }
    }

    /// Optional corrective hint matching OpenSky's `err.hint`.
    pub fn hint(&self) -> Option<&str> {
        match self {
            Self::InvalidPlan { hint, .. } => hint.as_deref(),
            Self::InvalidPosition { hint, .. }
            | Self::InvalidEffect { hint, .. }
            | Self::UnsupportedCommand { hint, .. }
            | Self::InvalidCloseup { hint } => Some(hint.as_str()),
            Self::InvalidStepCount { .. } | Self::UnsupportedAction => None,
        }
    }

    /// Whether this error is an `InvalidPlan` subclass allowed to request a replan.
    pub const fn may_request_new_plan(&self) -> bool {
        !matches!(self, Self::UnsupportedAction)
    }

    /// Format the live-conversation correction message for this error.
    pub fn to_plan_again(&self) -> String {
        plan_again(self.message(), self.hint())
    }
}

/// Format the correction prompt sent back to a model after an invalid call.
pub fn plan_again(message: &str, hint: Option<&str>) -> String {
    let trimmed = message.strip_suffix('.').unwrap_or(message);
    const TAIL: &str = "Do not repeat earlier actions. Send a corrected plan in a new desktop call, or answer if no action is needed.";
    let hint_str = hint.filter(|h| !h.is_empty());
    let cap = "Nothing ran. ".len()
        + trimmed.len()
        + 2
        + hint_str.map_or(0, |h| h.len() + 1)
        + TAIL.len();
    let mut out = String::with_capacity(cap);
    out.push_str("Nothing ran. ");
    out.push_str(trimmed);
    out.push_str(". ");
    if let Some(h) = hint_str {
        out.push_str(h);
        out.push(' ');
    }
    out.push_str(TAIL);
    out
}

/// Serializable JSON Schema representation of the `desktop` function tool.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolDefinition {
    #[serde(rename = "type")]
    pub tool_type: String,
    pub name: String,
    pub description: String,
    pub parameters: ToolParameters,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolParameters {
    #[serde(rename = "type")]
    pub schema_type: String,
    pub required: Vec<String>,
    pub properties: ToolParametersProperties,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolParametersProperties {
    pub steps: StepsArraySchema,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StepsArraySchema {
    #[serde(rename = "type")]
    pub schema_type: String,
    pub min_items: usize,
    pub max_items: usize,
    pub items: StepObjectSchema,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StepObjectSchema {
    #[serde(rename = "type")]
    pub schema_type: String,
    pub required: Vec<String>,
    pub properties: StepPropertiesSchema,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StepPropertiesSchema {
    pub action: EnumPropertySchema,
    pub x: NumberPropertySchema,
    pub y: NumberPropertySchema,
    pub w: NumberPropertySchema,
    pub h: NumberPropertySchema,
    pub text: StringPropertySchema,
    pub dy: IntegerPropertySchema,
    pub seconds: SimpleNumberPropertySchema,
    pub effect: EnumDescriptionPropertySchema,
    #[serde(rename = "ref", skip_serializing_if = "Option::is_none")]
    pub ref_id: Option<StringPropertySchema>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EnumPropertySchema {
    #[serde(rename = "type")]
    pub schema_type: String,
    #[serde(rename = "enum")]
    pub values: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EnumDescriptionPropertySchema {
    #[serde(rename = "type")]
    pub schema_type: String,
    #[serde(rename = "enum")]
    pub values: Vec<String>,
    pub description: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NumberPropertySchema {
    #[serde(rename = "type")]
    pub schema_type: String,
    pub minimum: f64,
    pub maximum: f64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SimpleNumberPropertySchema {
    #[serde(rename = "type")]
    pub schema_type: String,
    pub description: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IntegerPropertySchema {
    #[serde(rename = "type")]
    pub schema_type: String,
    pub minimum: i32,
    pub maximum: i32,
    pub description: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StringPropertySchema {
    #[serde(rename = "type")]
    pub schema_type: String,
    pub description: String,
}

/// Build the base `desktop` tool definition for `platform`.
pub fn base_tool(platform: Platform) -> ToolDefinition {
    let coord = NumberPropertySchema {
        schema_type: "number".to_string(),
        minimum: 0.0,
        maximum: MAX_COORD,
    };
    ToolDefinition {
        tool_type: "function".to_string(),
        name: "desktop".to_string(),
        description: format!(
            "Perform 1\u{2013}{MAX_STEPS} ordered actions per call, including waits. All positions and dimensions use 0 to 1000 on each axis. For copy_region give x, y, w and h of the requested image. To copy text, use the app's Copy command. Inspect the new screen before the next batch."
        ),
        parameters: ToolParameters {
            schema_type: "object".to_string(),
            required: vec!["steps".to_string()],
            properties: ToolParametersProperties {
                steps: StepsArraySchema {
                    schema_type: "array".to_string(),
                    min_items: 1,
                    max_items: MAX_STEPS,
                    items: StepObjectSchema {
                        schema_type: "object".to_string(),
                        required: vec!["action".to_string(), "effect".to_string()],
                        properties: StepPropertiesSchema {
                            action: EnumPropertySchema {
                                schema_type: "string".to_string(),
                                values: ACTIONS.iter().map(|s| (*s).to_string()).collect(),
                            },
                            x: coord.clone(),
                            y: coord.clone(),
                            w: coord.clone(),
                            h: coord,
                            text: StringPropertySchema {
                                schema_type: "string".to_string(),
                                description: format!(
                                    "Literal typing, label, shortcut or app name: {}",
                                    app_names(platform).join(", ")
                                ),
                            },
                            dy: IntegerPropertySchema {
                                schema_type: "integer".to_string(),
                                minimum: -MAX_SCROLL_DELTA,
                                maximum: MAX_SCROLL_DELTA,
                                description: "Scroll by an integer from -3000 to 3000. Positive scrolls down. In a small list, use less than its height so nothing is skipped.".to_string(),
                            },
                            seconds: SimpleNumberPropertySchema {
                                schema_type: "number".to_string(),
                                description: "Recording length, 1\u{2013}15 seconds".to_string(),
                            },
                            effect: EnumDescriptionPropertySchema {
                                schema_type: "string".to_string(),
                                values: EFFECTS.iter().map(|s| (*s).to_string()).collect(),
                                description: "What this step itself causes. Go by what the user asked for and what the screen says, not only by the name of the button. none: nothing from this list, such as opening, playing, choosing or typing. pay: spends money, such as buying, booking, ordering or subscribing. delete: removes anything. send: sends, posts, publishes or shares. move: moves or renames files. run: runs a command or a script. agree: accepts terms, installs something or gives access. Accepting cookies is none, not agree. Opensky asks the person first, except for none.".to_string(),
                            },
                            ref_id: None,
                        },
                    },
                },
            },
        },
    }
}

/// Build the model-facing `desktop` tool schema with optional zoom and control references.
pub fn model_tool(
    client: Option<&ReferenceCapabilities>,
    zoom_instructions: &str,
    platform: Platform,
) -> ToolDefinition {
    let mut def = base_tool(platform);
    let refs = supports_references(client);
    if !refs && zoom_instructions.is_empty() {
        return def;
    }
    def.description.push_str(zoom_instructions);
    let props = &mut def.parameters.properties.steps.items.properties;
    if !zoom_instructions.is_empty() {
        props.action.values.push("zoom".to_string());
    }
    if refs {
        props.action.values.push("click_control".to_string());
        props.ref_id = Some(StringPropertySchema {
            schema_type: "string".to_string(),
            description: "Only for click_control. Copy the exact ref from the latest full view. Use that step alone with effect and no coordinates.".to_string(),
        });
    }
    def
}

/// Return the ordered list of allowed `open` app and folder names for `platform`.
pub fn app_names(platform: Platform) -> Vec<&'static str> {
    let extra = if platform == Platform::Win32 {
        WINDOWS_APPS.len()
    } else {
        0
    };
    let mut names: Vec<&'static str> = Vec::with_capacity(PROGRAMS.len() + FOLDERS.len() + extra);
    names.extend(PROGRAMS.iter().map(|p| p.id));
    names.extend_from_slice(FOLDERS);
    if platform == Platform::Win32 {
        for &name in WINDOWS_APPS {
            if !names.contains(&name) {
                names.push(name);
            }
        }
    }
    names
}

/// Normalize an app name or common model alias (e.g. `"Google Chrome.app"` -> `"chrome"`).
pub fn app_name(text: &str) -> String {
    let collapsed = collapse_whitespace_lower(text.trim());
    let name = collapsed.strip_suffix(".app").unwrap_or(&collapsed);
    for &(alias, target) in APP_ALIASES {
        if alias == name {
            return target.to_string();
        }
    }
    name.to_string()
}

fn is_program(name: &str) -> bool {
    PROGRAMS.iter().any(|p| p.id == name)
}

fn is_supported_app_name(name: &str, platform: Platform) -> bool {
    is_program(name)
        || FOLDERS.contains(&name)
        || (platform == Platform::Win32 && WINDOWS_APPS.contains(&name))
}

/// Normalize a shortcut string onto canonical driver keys while keeping empty
/// components intact so malformed chords like `"+delete"` or `"ctrl++a"` fail validation.
pub fn normalize_shortcut(value: &str) -> String {
    let collapsed = collapse_whitespace_lower(value);
    let trimmed = collapsed.trim();
    let compact = compact_plus(trimmed);
    let mut out = String::with_capacity(compact.len());
    for (i, part) in compact.split('+').enumerate() {
        if i > 0 {
            out.push('+');
        }
        out.push_str(map_key_alias(part));
    }
    out
}

fn map_key_alias(part: &str) -> &str {
    for &(alias, canonical) in KEY_ALIASES {
        if alias == part {
            return canonical;
        }
    }
    part
}

/// Remove optional whitespace around every `'+'` character.
fn compact_plus(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        if ch == '+' {
            while out.ends_with(|c: char| c.is_whitespace()) {
                out.pop();
            }
            out.push('+');
        } else if ch.is_whitespace() && out.ends_with('+') {
            continue;
        } else {
            out.push(ch);
        }
    }
    out
}

/// Collapse runs of Unicode whitespace into a single ASCII space `' '`.
fn collapse_whitespace(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut in_ws = false;
    for ch in input.chars() {
        if ch.is_whitespace() {
            if !in_ws {
                out.push(' ');
                in_ws = true;
            }
        } else {
            out.push(ch);
            in_ws = false;
        }
    }
    out
}

/// Return `true` if `chord` matches the canonical chord grammar accepted by desktop drivers.
pub fn is_valid_chord(chord: &str) -> bool {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| {
        Regex::new(
            r"(?i)^(?:(?:primary|ctrl|alt|shift|meta)\s*\+\s*){0,4}(?:[a-z0-9,./=\[\]-]|space|enter|tab|escape|backspace|delete|home|end|left|right|up|down|pageup|pagedown)$",
        )
        .expect("valid chord regex")
    });
    re.is_match(chord)
}

/// Strip wake-word and politeness prefixes while preserving case in the remainder.
pub fn without_command_prefix(input: &str) -> &str {
    static OPENSKY_RE: OnceLock<Regex> = OnceLock::new();
    static COULD_YOU_RE: OnceLock<Regex> = OnceLock::new();
    static PLEASE_RE: OnceLock<Regex> = OnceLock::new();

    let opensky = OPENSKY_RE.get_or_init(|| {
        Regex::new(r"(?i)^(?:hey,?\s+)?open\s*sky[,.!]?\s+").expect("valid opensky prefix regex")
    });
    let could_you = COULD_YOU_RE.get_or_init(|| {
        Regex::new(r"(?i)^(?:please,?\s+)?(?:can|could)\s+you\s+")
            .expect("valid polite request prefix regex")
    });
    let please =
        PLEASE_RE.get_or_init(|| Regex::new(r"(?i)^please,?\s+").expect("valid please regex"));

    let s = strip_leading_match(opensky, input);
    let s = strip_leading_match(could_you, s);
    strip_leading_match(please, s)
}

fn strip_leading_match<'a>(re: &Regex, s: &'a str) -> &'a str {
    match re.find(s) {
        Some(m) if m.start() == 0 => &s[m.end()..],
        _ => s,
    }
}

/// Strip trailing sentence-ending punctuation across scripts (from `languages.js`).
pub fn without_trailing_punctuation(text: &str) -> &str {
    text.trim_end_matches(|c: char| {
        matches!(
            c,
            '。' | '.' | '!' | '！' | '?' | '？' | '؟' | '۔' | '।' | '።'
        )
    })
}

/// Collapse runs of Unicode whitespace into a single ASCII space `' '`, lowercasing in one pass.
fn collapse_whitespace_lower(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut in_ws = false;
    for ch in input.chars() {
        if ch.is_whitespace() {
            if !in_ws {
                out.push(' ');
                in_ws = true;
            }
        } else {
            for lc in ch.to_lowercase() {
                out.push(lc);
            }
            in_ws = false;
        }
    }
    out
}

/// Normalize a spoken command for exact phrase matching.
pub fn spoken(input: &str) -> String {
    let stripped = without_trailing_punctuation(input.trim()).trim();
    let collapsed = collapse_whitespace_lower(stripped);
    let no_prefix = without_command_prefix(&collapsed);
    if let Some(rest) = no_prefix.strip_suffix(", please") {
        rest.to_string()
    } else if let Some(rest) = no_prefix.strip_suffix(" please") {
        rest.to_string()
    } else {
        no_prefix.to_string()
    }
}

/// Clean a transcript line while preserving literal period shortcuts and
/// trailing `" with"` markers on `"run workflow ..."` commands.
pub fn clean_transcript(input: &str, language: &str) -> String {
    clean_transcript_on(input, language, Platform::current())
}

/// Platform-explicit variant of [`clean_transcript`].
pub fn clean_transcript_on(input: &str, language: &str, platform: Platform) -> String {
    let line = input.trim();
    if ends_with_literal_period_key(line)
        && let Some(step) = local(line, language, platform)
        && step.action == "press"
        && step.text.as_deref().is_some_and(|t| t.ends_with('.'))
    {
        return line.to_string();
    }
    let cleaned = line.trim_end_matches(['.', '!', '?', '。']).trim_end();
    if ends_with_ws_with(cleaned) && starts_with_run_workflow(without_command_prefix(cleaned)) {
        return line.to_string();
    }
    cleaned.to_string()
}

fn ends_with_literal_period_key(line: &str) -> bool {
    let Some(before) = line.strip_suffix('.') else {
        return false;
    };
    before
        .chars()
        .next_back()
        .is_some_and(|c| c == '+' || c.is_whitespace())
}

fn ends_with_ws_with(s: &str) -> bool {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| Regex::new(r"(?i)\swith$").expect("valid trailing with regex"));
    re.is_match(s)
}

fn starts_with_run_workflow(s: &str) -> bool {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re =
        RE.get_or_init(|| Regex::new(r"(?i)^run\s+workflow\s+").expect("valid workflow regex"));
    re.is_match(s)
}

/// Whether Chinese direct commands are enabled for `language`.
pub fn chinese_commands(language: &str) -> bool {
    matches!(language, "auto" | "zh" | "zh-Hans" | "zh-Hant")
}

/// Validate a language setting against the closed catalog from `languages.js`.
pub fn language_code(value: &str) -> &str {
    static SET: OnceLock<HashSet<&'static str>> = OnceLock::new();
    let set = SET.get_or_init(|| SUPPORTED_LANGUAGES.iter().copied().collect());
    if set.contains(value) { value } else { "auto" }
}

fn phrase_id(id: &str) -> Option<&str> {
    if QUICK_PHRASES.iter().any(|&(code, ..)| code == id) {
        return Some(id);
    }
    if id == "zh-Hans" {
        return Some("zh");
    }
    if id == "pt-PT" {
        return Some("pt");
    }
    None
}

fn shortcut_language(id: &str) -> Option<&str> {
    if id == "zh-Hant" {
        Some("zh")
    } else {
        phrase_id(id)
    }
}

fn normalize_phrase(text: &str) -> String {
    let mut cleaned = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '\u{2019}' => cleaned.push('\''),
            '\u{064B}'..='\u{0652}' | '\u{0640}' => {}
            _ => cleaned.push(ch),
        }
    }
    let collapsed = collapse_whitespace_lower(&cleaned);
    let trimmed_end = collapsed.trim_end();
    without_trailing_punctuation(trimmed_end).trim().to_string()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum QuickKind {
    Down,
    Up,
    Calculator,
    Browser,
}

struct QuickEntry {
    command: QuickKind,
    languages: HashSet<&'static str>,
}

fn quick_table() -> &'static HashMap<String, QuickEntry> {
    static TABLE: OnceLock<HashMap<String, QuickEntry>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut map: HashMap<String, QuickEntry> = HashMap::new();
        for &(code, down, up, calculator, browser) in QUICK_PHRASES {
            let lang = shortcut_language(code).unwrap_or(code);
            let groups = [
                (QuickKind::Down, down),
                (QuickKind::Up, up),
                (QuickKind::Calculator, calculator),
                (QuickKind::Browser, browser),
            ];
            for (kind, phrases) in groups {
                for &phrase in phrases {
                    let key = normalize_phrase(phrase);
                    let entry = map.entry(key).or_insert_with(|| QuickEntry {
                        command: kind,
                        languages: HashSet::new(),
                    });
                    debug_assert_eq!(entry.command, kind, "conflicting quick phrase: {phrase}");
                    entry.languages.insert(lang);
                }
            }
        }
        map
    })
}

/// Match an exact multilingual quick command (`up`, `down`, `calculator`, `browser`).
pub fn quick_command(text: &str, language: &str) -> Option<CommandStep> {
    let key = normalize_phrase(text);
    let hit = quick_table().get(&key)?;
    let id = language_code(language);
    if id != "auto" {
        let sc_lang = shortcut_language(id);
        let allowed =
            sc_lang.is_some_and(|l| hit.languages.contains(l)) || hit.languages.contains("en");
        if !allowed {
            return None;
        }
    }
    Some(match hit.command {
        QuickKind::Up => CommandStep::scroll(-600.0),
        QuickKind::Down => CommandStep::scroll(600.0),
        QuickKind::Calculator => CommandStep::open("calculator"),
        QuickKind::Browser => CommandStep::open("browser"),
    })
}

/// Match exact spoken shortcut phrases from `opensky/app/shortcuts.js`.
pub fn shortcut(text: &str, platform: Platform) -> Option<CommandStep> {
    for &(phrase, darwin, other) in SHORTCUT_NAV {
        if phrase == text {
            return Some(CommandStep::press(if platform == Platform::Darwin {
                darwin
            } else {
                other
            }));
        }
    }
    for &(phrase, chord) in SHORTCUT_KEYS {
        if phrase == text {
            return Some(CommandStep::press(chord));
        }
    }

    static REL_TAB_RE: OnceLock<Regex> = OnceLock::new();
    let rel_re = REL_TAB_RE.get_or_init(|| {
        Regex::new(r"^(?:go|switch) to (?:the )?((?:next|previous|last) tab)$")
            .expect("valid relative tab regex")
    });
    if let Some(cap) = capture_group(rel_re, text, 1) {
        for &(phrase, chord) in SHORTCUT_KEYS {
            if phrase == cap {
                return Some(CommandStep::press(chord));
            }
        }
    }

    static TAB_RE: OnceLock<Regex> = OnceLock::new();
    let tab_re = TAB_RE.get_or_init(|| {
        Regex::new(r"^(?:go to |switch to )?tab ([1-9])$").expect("valid tab regex")
    });
    if let Some(digit) = capture_group(tab_re, text, 1) {
        return Some(CommandStep::press(format!("primary+{digit}")));
    }

    static ARROW_RE: OnceLock<Regex> = OnceLock::new();
    let arrow_re = ARROW_RE.get_or_init(|| {
        Regex::new(r"^press (?:the )?(left|right|up|down) arrow(?: key)?$")
            .expect("valid arrow regex")
    });
    if let Some(dir) = capture_group(arrow_re, text, 1) {
        return Some(CommandStep::press(dir));
    }

    static SCROLL_RE: OnceLock<Regex> = OnceLock::new();
    let scroll_re = SCROLL_RE.get_or_init(|| {
        Regex::new(r"^scroll (up|down)(?: (a (?:little(?: bit)?|bit)(?: more)?|more|again|\d+))?$")
            .expect("valid scroll regex")
    });
    let mut caps = scroll_re.create_captures();
    scroll_re.captures(text, &mut caps);
    if caps.is_match() {
        let dir = caps.get_group(1).map(|m| &text[m.range()])?;
        let amount = caps.get_group(2).map(|m| &text[m.range()]);
        let dy = match amount {
            Some(a) if a.starts_with("a ") => 200.0,
            None | Some("more") | Some("again") => 600.0,
            Some(num) => num.parse::<f64>().unwrap_or(f64::NAN),
        };
        return Some(CommandStep::scroll(if dir == "up" { -dy } else { dy }));
    }

    static CLICK_RE: OnceLock<Regex> = OnceLock::new();
    let click_re =
        CLICK_RE.get_or_init(|| Regex::new(r"^(?:right|double)[ -]click$").expect("click regex"));
    if click_re.is_match(text) {
        return Some(if text.starts_with("right") {
            CommandStep::right_click()
        } else {
            CommandStep::double_click()
        });
    }

    static SHOT_RE: OnceLock<Regex> = OnceLock::new();
    let shot_re = SHOT_RE.get_or_init(|| {
        Regex::new(r"^(?:take a |copy a )?screenshot$").expect("valid screenshot regex")
    });
    if shot_re.is_match(text) {
        return Some(CommandStep::copy_region(0.0, 0.0, MAX_COORD, MAX_COORD));
    }

    None
}

fn capture_group<'a>(re: &Regex, text: &'a str, group: usize) -> Option<&'a str> {
    let mut caps: Captures = re.create_captures();
    re.captures(text, &mut caps);
    if !caps.is_match() {
        return None;
    }
    caps.get_group(group).map(|m| &text[m.range()])
}

fn strip_ascii_ci_prefix<'a>(s: &'a str, prefix: &str) -> Option<&'a str> {
    let head = s.get(..prefix.len())?;
    head.eq_ignore_ascii_case(prefix)
        .then_some(&s[prefix.len()..])
}

/// Replace `([a-z])-(?=[a-z0-9])` (ASCII case-insensitive) with `"$1 "`.
fn hyphen_between_words_to_space(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut i = 0;
    while i < bytes.len() {
        let ch = input[i..].chars().next().expect("valid utf-8 boundary");
        let len = ch.len_utf8();
        if ch == '-'
            && i > 0
            && bytes[i - 1].is_ascii_alphabetic()
            && bytes.get(i + 1).is_some_and(u8::is_ascii_alphanumeric)
        {
            out.push(' ');
        } else {
            out.push(ch);
        }
        i += len;
    }
    out
}

fn is_modifier(key: &str) -> bool {
    matches!(key, "primary" | "ctrl" | "alt" | "shift" | "meta")
}

/// Parse an exact local command without consulting a model.
pub fn local(input: &str, language: &str, platform: Platform) -> Option<CommandStep> {
    // Preserve trailing whitespace in literal typed text.
    if let Some(rest) = strip_ascii_ci_prefix(input.trim_start(), "type ")
        && !rest.trim().is_empty()
    {
        return Some(CommandStep::type_text(rest));
    }

    let trimmed = input.trim();
    if let Some(rest) = strip_ascii_ci_prefix(trimmed, "label ")
        && !rest.is_empty()
    {
        return Some(CommandStep::label(rest, 500.0, 400.0));
    }

    if chinese_commands(language) {
        static ZH_CHROME_RE: OnceLock<Regex> = OnceLock::new();
        static ZH_ARROW_RE: OnceLock<Regex> = OnceLock::new();

        let zh_chrome = ZH_CHROME_RE.get_or_init(|| {
            Regex::new(r"(?i)^(?:打开|打開|开启|開啟) *(?:Google +)?Chrome[。！.!]?$")
                .expect("valid zh chrome regex")
        });
        if zh_chrome.is_match(trimmed) {
            return Some(CommandStep::open("chrome"));
        }

        let zh_arrow = ZH_ARROW_RE.get_or_init(|| {
            Regex::new(r"^按下?向([左右上下])[键鍵][。！.!]?$").expect("valid zh arrow regex")
        });
        if let Some(dir) = capture_group(zh_arrow, trimmed, 1) {
            let key = match dir {
                "左" => "left",
                "右" => "right",
                "上" => "up",
                "下" => "down",
                _ => unreachable!("regex matches only 左/右/上/下"),
            };
            return Some(CommandStep::press(key));
        }
    }

    let text = spoken(input);

    static OPEN_RE: OnceLock<Regex> = OnceLock::new();
    let open_re = OPEN_RE.get_or_init(|| {
        Regex::new(r"^open (?:up )?(?:(?:my|the) )?([a-z ]+?)(?: (app|folder))?$")
            .expect("valid open regex")
    });
    let mut open_caps = open_re.create_captures();
    open_re.captures(&text, &mut open_caps);
    if open_caps.is_match() {
        let raw_name = open_caps
            .get_group(1)
            .map(|m| &text[m.range()])
            .unwrap_or("");
        let kind = open_caps.get_group(2).map(|m| &text[m.range()]);
        let name = app_name(raw_name);
        let folder_ok = kind != Some("app") && FOLDERS.contains(&name.as_str());
        let program_ok = kind != Some("folder")
            && (is_program(&name)
                || (platform == Platform::Win32 && WINDOWS_APPS.contains(&name.as_str())));
        if folder_ok || program_ok {
            return Some(CommandStep::open(name));
        }
    }

    if let Some(step) = shortcut(&text, platform) {
        return Some(step);
    }

    // Keep punctuation keys intact and accept key aliases across three candidates.
    let spaced = collapse_whitespace(trimmed);
    let no_prefix = without_command_prefix(&spaced);
    for candidate in [trimmed, no_prefix, text.as_str()] {
        let Some(raw_chord) = strip_ascii_ci_prefix(candidate, "press ") else {
            continue;
        };
        if raw_chord.is_empty() {
            continue;
        }
        let mut press = normalize_shortcut(&hyphen_between_words_to_space(raw_chord));
        if !press.contains('+') && press.contains(' ') {
            let words: Vec<&str> = press.split(' ').collect();
            let mut modifiers: Vec<String> = Vec::with_capacity(5);
            let mut idx = 0;
            while modifiers.len() < 4 && words.len() - idx > 1 {
                let key = normalize_shortcut(words[idx]);
                if !is_modifier(&key) {
                    break;
                }
                modifiers.push(key);
                idx += 1;
            }
            let tail = normalize_shortcut(&words[idx..].join(" "));
            modifiers.push(tail);
            press = modifiers.join("+");
        }
        if is_valid_chord(&press) {
            return Some(CommandStep::press(press));
        }
    }

    if text == "click" {
        return Some(CommandStep::click());
    }

    static RECORD_RE: OnceLock<Regex> = OnceLock::new();
    let record_re = RECORD_RE
        .get_or_init(|| Regex::new(r"^record (\d+)(?: seconds?)?$").expect("valid record regex"));
    if let Some(secs) = capture_group(record_re, &text, 1)
        && let Ok(n) = secs.parse::<f64>()
    {
        return Some(CommandStep::record(n));
    }

    quick_command(input, language)
}

/// Whether `step` is an exact navigation command eligible for fast local execution.
pub fn navigation(step: &CommandStep) -> bool {
    static NAV_PRESS_RE: OnceLock<Regex> = OnceLock::new();
    let nav_press = NAV_PRESS_RE.get_or_init(|| {
        Regex::new(
            r"^(?:primary\+[0-9tfl=-]|ctrl\+(?:shift\+)?tab|pageup|pagedown|left|right|up|down)$",
        )
        .expect("valid nav press regex")
    });
    match step.action.as_str() {
        "scroll" | "open" => true,
        "press" => step.text.as_deref().is_some_and(|t| nav_press.is_match(t)),
        _ => false,
    }
}

#[derive(Debug, Clone, Copy)]
struct PreviousScroll {
    at_ms: f64,
    direction: f64,
}

/// Stateful local command matcher that resolves `"a little more"` follow-ups
/// only within 15 seconds of a completed local scroll.
pub struct LocalCommands {
    start: Instant,
    clock: Option<Box<dyn Fn() -> f64 + Send>>,
    previous: Option<PreviousScroll>,
}

impl std::fmt::Debug for LocalCommands {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LocalCommands")
            .field("has_custom_clock", &self.clock.is_some())
            .field("previous", &self.previous)
            .finish()
    }
}

impl Default for LocalCommands {
    fn default() -> Self {
        Self::new()
    }
}

impl LocalCommands {
    /// Create a matcher backed by a monotonic [`Instant`] clock.
    pub fn new() -> Self {
        Self {
            start: Instant::now(),
            clock: None,
            previous: None,
        }
    }

    /// Create a matcher backed by a caller-supplied millisecond clock.
    pub fn with_clock(clock: impl Fn() -> f64 + Send + 'static) -> Self {
        Self {
            start: Instant::now(),
            clock: Some(Box::new(clock)),
            previous: None,
        }
    }

    fn now_ms(&self) -> f64 {
        match &self.clock {
            Some(f) => f(),
            None => self.start.elapsed().as_secs_f64() * 1_000.0,
        }
    }

    /// Clear any remembered scroll follow-up state.
    pub fn reset(&mut self) {
        self.previous = None;
    }

    /// Resolve `input` and consume any pending follow-up state.
    pub fn match_command(&mut self, input: &str, language: &str) -> Option<CommandStep> {
        self.match_command_on(input, language, Platform::current())
    }

    /// Platform-explicit variant of [`LocalCommands::match_command`].
    pub fn match_command_on(
        &mut self,
        input: &str,
        language: &str,
        platform: Platform,
    ) -> Option<CommandStep> {
        let now = self.now_ms();
        self.match_at(input, language, platform, now)
    }

    /// Timestamp-explicit variant of [`LocalCommands::match_command_on`].
    pub fn match_at(
        &mut self,
        input: &str,
        language: &str,
        platform: Platform,
        now_ms: f64,
    ) -> Option<CommandStep> {
        let step = self.peek_at(input, language, platform, now_ms);
        self.reset();
        step
    }

    /// Resolve `input` without consuming any pending follow-up state.
    pub fn peek(&self, input: &str, language: &str) -> Option<CommandStep> {
        self.peek_on(input, language, Platform::current())
    }

    /// Platform-explicit variant of [`LocalCommands::peek`].
    pub fn peek_on(&self, input: &str, language: &str, platform: Platform) -> Option<CommandStep> {
        self.peek_at(input, language, platform, self.now_ms())
    }

    /// Timestamp-explicit variant of [`LocalCommands::peek_on`].
    pub fn peek_at(
        &self,
        input: &str,
        language: &str,
        platform: Platform,
        now_ms: f64,
    ) -> Option<CommandStep> {
        static FOLLOW_UP_RE: OnceLock<Regex> = OnceLock::new();
        static ZH_FOLLOW_UP_RE: OnceLock<Regex> = OnceLock::new();
        static NEXT_PRIOR_RE: OnceLock<Regex> = OnceLock::new();

        let sp = spoken(input);
        if let Some(prev) = self.previous
            && now_ms - prev.at_ms < FOLLOW_UP_WINDOW_MS
        {
            let follow_up = FOLLOW_UP_RE.get_or_init(|| {
                Regex::new(r"^(?:a little more|a bit more|scroll a little more)$")
                    .expect("valid follow-up regex")
            });
            let zh_follow_up = ZH_FOLLOW_UP_RE.get_or_init(|| {
                Regex::new(r"^(?:再滚动一点|再滾動一點|再捲動一點)[。！？.!?]?$")
                    .expect("valid zh follow-up regex")
            });
            if follow_up.is_match(&sp)
                || (chinese_commands(language) && zh_follow_up.is_match(input.trim()))
            {
                return Some(CommandStep::scroll(prev.direction * 200.0));
            }
        }

        // "Press Next" / "Press Prior" refer to UI buttons, not Page Down/Up keys.
        let next_prior = NEXT_PRIOR_RE
            .get_or_init(|| Regex::new(r"^press (?:next|prior)$").expect("valid next/prior regex"));
        if next_prior.is_match(&sp) {
            return None;
        }

        local(input, language, platform)
    }

    /// Record a completed local step so a scroll can enable a 15-second follow-up.
    pub fn completed(&mut self, step: &CommandStep) {
        self.completed_at(step, self.now_ms());
    }

    /// Timestamp-explicit variant of [`LocalCommands::completed`].
    pub fn completed_at(&mut self, step: &CommandStep, now_ms: f64) {
        if step.action == "scroll"
            && let Some(dy) = step.dy
            && dy.is_finite()
            && dy != 0.0
        {
            self.previous = Some(PreviousScroll {
                at_ms: now_ms,
                direction: if dy > 0.0 { 1.0 } else { -1.0 },
            });
        }
    }
}

/// True if two plans contain the same actions, refs, text, scroll deltas, and
/// coordinates within 25 normalized units on each axis.
pub fn repeats(before: &[CommandStep], now: &[CommandStep]) -> bool {
    before.len() == now.len()
        && before.iter().zip(now.iter()).all(|(old, step)| {
            step.action == old.action
                && step.ref_id == old.ref_id
                && step.text == old.text
                && step.dy == old.dy
                && (step.x.unwrap_or(0.0) - old.x.unwrap_or(0.0)).abs() <= 25.0
                && (step.y.unwrap_or(0.0) - old.y.unwrap_or(0.0)).abs() <= 25.0
        })
}

/// True if the client explicitly permits one-use control references.
pub fn supports_references(client: Option<&ReferenceCapabilities>) -> bool {
    client.is_some_and(|c| c.control_refs && c.has_observe && c.has_bind)
}

/// True if `step` invokes `click_control` or carries a `ref` field.
pub fn uses_reference(step: &CommandStep) -> bool {
    step.action == "click_control" || step.ref_id.is_some()
}

fn is_valid_ref_id(ref_id: &str) -> bool {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| {
        Regex::new(r"^c[0-9a-f]{12}-[1-9][0-9]?$").expect("valid control ref regex")
    });
    re.is_match(ref_id)
}

/// Validate a model plan that may contain a single `click_control` reference step.
///
/// Any malformed, mixed, or extra-field reference returns
/// [`PlanError::UnsupportedAction`], never an `InvalidPlan` variant.
pub fn reference_step(steps: &[CommandStep]) -> Result<Option<&CommandStep>, PlanError> {
    if !steps.iter().any(uses_reference) {
        return Ok(None);
    }
    let [step] = steps else {
        return Err(PlanError::UnsupportedAction);
    };
    let valid_ref = step.ref_id.as_deref().is_some_and(is_valid_ref_id);
    let valid_effect = step.effect.as_deref().is_some_and(|e| EFFECTS.contains(&e));
    if step.action != "click_control"
        || !valid_ref
        || !valid_effect
        || !step.has_only_reference_fields()
    {
        return Err(PlanError::UnsupportedAction);
    }
    Ok(Some(step))
}

/// Validate a model-returned step batch, allowing a single `click_control` only
/// when `client` supports references and a binding callback is present.
pub fn model_steps(
    steps: &mut [CommandStep],
    client: Option<&ReferenceCapabilities>,
    has_binding: bool,
    platform: Platform,
) -> Result<(), PlanError> {
    if reference_step(steps)?.is_none() {
        return validate_model(steps, platform);
    }
    if !supports_references(client) || !has_binding {
        return Err(PlanError::UnsupportedAction);
    }
    Ok(())
}

fn is_js_integer(n: f64) -> bool {
    n.is_finite() && n.fract() == 0.0
}

fn is_valid_coord(n: Option<f64>) -> bool {
    n.is_some_and(|v| v.is_finite() && (0.0..=MAX_COORD).contains(&v))
}

/// Validate and normalize a local or model step batch in place.
pub fn validate(steps: &mut [CommandStep], platform: Platform) -> Result<(), PlanError> {
    if steps.is_empty() || steps.len() > MAX_STEPS {
        return Err(PlanError::invalid_step_count(format!(
            "Expected 1\u{2013}{MAX_STEPS} actions"
        )));
    }
    for step in steps.iter_mut() {
        if uses_reference(step) {
            return Err(PlanError::UnsupportedAction);
        }
        if !ACTIONS.contains(&step.action.as_str()) {
            return Err(PlanError::invalid_plan(
                "Unsupported action",
                Some("Use only the actions that the tool lists."),
            ));
        }
        let action = step.action.as_str();
        if matches!(action, "open" | "type" | "press" | "label") {
            let valid_text = step
                .text
                .as_deref()
                .is_some_and(|t| !t.is_empty() && t.encode_utf16().count() <= MAX_TEXT_UTF16);
            if !valid_text {
                return Err(PlanError::invalid_plan(
                    "Invalid text",
                    Some("open, type, press and label need text, up to 5000 characters."),
                ));
            }
        }
        if action == "open" {
            let name = app_name(step.text.as_deref().unwrap_or(""));
            if !is_supported_app_name(&name, platform) {
                return Err(PlanError::unsupported_command("Unsupported app", OPEN_HINT));
            }
            step.text = Some(name);
        }
        if action == "press" {
            let norm = normalize_shortcut(step.text.as_deref().unwrap_or(""));
            if !is_valid_chord(&norm) {
                return Err(PlanError::unsupported_command(
                    "Unsupported shortcut",
                    SHORTCUT_HINT,
                ));
            }
            step.text = Some(norm);
        }
        if action == "scroll"
            && !step
                .dy
                .is_some_and(|n| is_js_integer(n) && n.abs() <= f64::from(MAX_SCROLL_DELTA))
        {
            return Err(PlanError::invalid_plan(
                "Invalid scroll amount",
                Some("Give dy as a whole number from -3000 to 3000."),
            ));
        }
        if action == "record"
            && !step.seconds.is_some_and(|n| {
                is_js_integer(n)
                    && n >= f64::from(MIN_RECORD_SECONDS)
                    && n <= f64::from(MAX_RECORD_SECONDS)
            })
        {
            return Err(PlanError::invalid_plan(
                "Record 1\u{2013}15 seconds",
                Some("Give seconds as a whole number."),
            ));
        }
        if (matches!(action, "move" | "label" | "line" | "box" | "copy_region")
            || step.x.is_some()
            || step.y.is_some())
            && (!is_valid_coord(step.x) || !is_valid_coord(step.y))
        {
            return Err(PlanError::invalid_position("Invalid position"));
        }
        if matches!(action, "box" | "line" | "copy_region") {
            let x = step.x.unwrap_or(f64::NAN);
            let y = step.y.unwrap_or(f64::NAN);
            let dims_ok = match (step.w, step.h) {
                (Some(w), Some(h)) => {
                    w.is_finite()
                        && h.is_finite()
                        && w > 0.0
                        && h > 0.0
                        && x + w <= MAX_COORD
                        && y + h <= MAX_COORD
                }
                _ => false,
            };
            if !dims_ok {
                if action == "copy_region" && (step.w.is_none() || step.h.is_none()) {
                    return Err(PlanError::invalid_position("Invalid region"));
                }
                return Err(PlanError::invalid_plan(
                    "Invalid region",
                    Some(INVALID_REGION_HINT),
                ));
            }
        }
    }
    Ok(())
}

/// Whether `step` can mutate the visible screen state.
pub fn mutates(step: &CommandStep) -> bool {
    step.action.contains("click")
        || matches!(step.action.as_str(), "type" | "press" | "scroll" | "open")
}

/// Index at which the model must inspect a fresh screenshot before running later clicks.
pub fn next_look(steps: &[CommandStep]) -> usize {
    let mut changes = false;
    for (i, step) in steps.iter().enumerate() {
        if changes && step.action.contains("click") {
            return i;
        }
        changes = changes || mutates(step);
    }
    steps.len()
}

/// Validate a model-proposed step batch: enforces [`validate`], declared effects,
/// and rejects unpositioned named clicks before any `move` within the first look.
pub fn validate_model(steps: &mut [CommandStep], platform: Platform) -> Result<(), PlanError> {
    validate(steps, platform)?;
    if steps
        .iter()
        .any(|s| !s.effect.as_deref().is_some_and(|e| EFFECTS.contains(&e)))
    {
        return Err(PlanError::invalid_effect(
            "The model sent an invalid response.",
        ));
    }
    let look_end = next_look(steps);
    let mut moved = false;
    for step in &steps[..look_end] {
        let named = step.text.as_deref().is_some_and(|t| !t.trim().is_empty());
        if step.action.contains("click") && step.x.is_none() && named && !moved {
            return Err(PlanError::invalid_position("Invalid position"));
        }
        moved = moved || step.action == "move";
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn app_names_and_aliases_match_platform() {
        assert_eq!(app_name("Google Chrome.app"), "chrome");
        assert_eq!(app_name("  VS   Code "), "vscode");
        assert_eq!(app_name("System Preferences"), "settings");
        assert_eq!(app_name("Finder"), "files");
        assert_eq!(app_name("Safari"), "browser");
        assert_eq!(app_name("custom app"), "custom app");

        let darwin = app_names(Platform::Darwin);
        assert!(!darwin.contains(&"safari"));
        assert!(darwin.contains(&"chrome"));
        assert!(darwin.contains(&"desktop"));
        assert!(!darwin.contains(&"edge"));

        let win = app_names(Platform::Win32);
        assert!(win.contains(&"edge"));
        assert!(win.contains(&"vscode"));
        assert_eq!(win.iter().filter(|&&n| n == "chrome").count(), 1);
    }

    #[test]
    fn shortcut_normalization_preserves_empty_components() {
        assert_eq!(normalize_shortcut("Command + Return"), "primary+enter");
        assert_eq!(
            normalize_shortcut("Control + Option + Esc"),
            "ctrl+alt+escape"
        );
        assert_eq!(normalize_shortcut("win + arrow up"), "meta+up");
        assert_eq!(normalize_shortcut("pgdn"), "pagedown");
        assert_eq!(normalize_shortcut("leftbracket"), "[");
        assert_eq!(normalize_shortcut("forwardslash"), "/");
        assert_eq!(normalize_shortcut("+delete"), "+delete");
        assert_eq!(normalize_shortcut("ctrl++a"), "ctrl++a");
        assert_eq!(normalize_shortcut("ctrl+enter+"), "ctrl+enter+");
        assert!(!is_valid_chord(&normalize_shortcut("+delete")));
        assert!(!is_valid_chord(&normalize_shortcut("ctrl++a")));
        assert!(!is_valid_chord(&normalize_shortcut("ctrl+enter+")));
        assert!(!is_valid_chord("primary"));
        assert!(is_valid_chord("primary+shift+t"));
        assert!(is_valid_chord("primary+."));
        assert!(is_valid_chord("primary+-"));
    }

    #[test]
    fn prefix_stripping_and_transcript_cleaning() {
        assert_eq!(
            without_command_prefix("Hey Opensky. Could you please scroll down"),
            "scroll down"
        );
        assert_eq!(without_command_prefix("Open Sky, Type Hello"), "Type Hello");
        assert_eq!(
            spoken("Hey, OpenSky! Open browser, please."),
            "open browser"
        );
        assert_eq!(spoken("Scroll down please!"), "scroll down");
        assert_eq!(
            clean_transcript("press primary+.", "auto"),
            "press primary+."
        );
        assert_eq!(clean_transcript("press .", "auto"), "press .");
        assert_eq!(
            clean_transcript("run workflow note with.", "auto"),
            "run workflow note with."
        );
        assert_eq!(
            clean_transcript("Hey Opensky, run workflow note with.", "auto"),
            "Hey Opensky, run workflow note with."
        );
        assert_eq!(clean_transcript("Scroll down。", "auto"), "Scroll down");
    }

    #[test]
    fn local_command_parsing_covers_core_cases() {
        assert_eq!(
            local("type hello world  ", "auto", Platform::Darwin),
            Some(CommandStep::type_text("hello world  "))
        );
        assert_eq!(local("type   ", "auto", Platform::Darwin), None);
        assert_eq!(
            local("label Save", "auto", Platform::Darwin),
            Some(CommandStep::label("Save", 500.0, 400.0))
        );
        assert_eq!(
            local("打开 Chrome。", "zh", Platform::Win32),
            Some(CommandStep::open("chrome"))
        );
        assert_eq!(local("打开 Chrome。", "en", Platform::Win32), None);
        assert_eq!(
            local("按向左键", "auto", Platform::Darwin),
            Some(CommandStep::press("left"))
        );
        assert_eq!(
            local("open up the calculator app", "auto", Platform::Darwin),
            Some(CommandStep::open("calculator"))
        );
        assert_eq!(
            local("open my pictures folder", "auto", Platform::Darwin),
            Some(CommandStep::open("pictures"))
        );
        assert_eq!(local("open pictures app", "auto", Platform::Darwin), None);
        assert_eq!(
            local("open calculator folder", "auto", Platform::Darwin),
            None
        );
        assert_eq!(
            local("open microsoft edge", "auto", Platform::Win32),
            Some(CommandStep::open("edge"))
        );
        assert_eq!(local("open microsoft edge", "auto", Platform::Darwin), None);
        assert_eq!(
            local("go back", "auto", Platform::Darwin),
            Some(CommandStep::press("primary+["))
        );
        assert_eq!(
            local("go back", "auto", Platform::Win32),
            Some(CommandStep::press("alt+left"))
        );
        assert_eq!(
            local("switch to tab 3", "auto", Platform::Win32),
            Some(CommandStep::press("primary+3"))
        );
        assert_eq!(
            local("scroll up a little bit", "auto", Platform::Win32),
            Some(CommandStep::scroll(-200.0))
        );
        assert_eq!(
            local("scroll down 450", "auto", Platform::Win32),
            Some(CommandStep::scroll(450.0))
        );
        assert_eq!(
            local("double-click", "auto", Platform::Win32),
            Some(CommandStep::double_click())
        );
        assert_eq!(
            local("take a screenshot", "auto", Platform::Win32),
            Some(CommandStep::copy_region(0.0, 0.0, 1000.0, 1000.0))
        );
        assert_eq!(
            local("press Ctrl-C", "auto", Platform::Win32),
            Some(CommandStep::press("ctrl+c"))
        );
        assert_eq!(
            local("press primary shift t", "auto", Platform::Win32),
            Some(CommandStep::press("primary+shift+t"))
        );
        assert_eq!(
            local("press page-down", "auto", Platform::Win32),
            Some(CommandStep::press("pagedown"))
        );
        assert_eq!(
            local("press primary+.", "auto", Platform::Win32),
            Some(CommandStep::press("primary+."))
        );
        assert_eq!(
            local("click", "auto", Platform::Win32),
            Some(CommandStep::click())
        );
        assert_eq!(
            local("record 5 seconds", "auto", Platform::Win32),
            Some(CommandStep::record(5.0))
        );
    }

    #[test]
    fn quick_commands_respect_language_and_normalization() {
        assert_eq!(language_code("en"), "en");
        assert_eq!(language_code("tl"), "auto");
        assert_eq!(language_code("fil"), "fil");
        assert_eq!(language_code("zh-Hant"), "zh-Hant");
        assert_eq!(language_code("invalid-xx"), "auto");

        assert_eq!(
            quick_command("Scroll down.", "auto"),
            Some(CommandStep::scroll(600.0))
        );
        assert_eq!(
            quick_command("Nach unten scrollen!", "de"),
            Some(CommandStep::scroll(600.0))
        );
        assert_eq!(quick_command("Nach unten scrollen!", "fr"), None);
        assert_eq!(
            quick_command("Scroll down", "fr"),
            Some(CommandStep::scroll(600.0))
        );
        assert_eq!(
            quick_command("向下捲動。", "zh-Hant"),
            Some(CommandStep::scroll(600.0))
        );
        assert_eq!(
            quick_command("افتح الآلة الحاسبة", "ar"),
            Some(CommandStep::open("calculator"))
        );
        assert_eq!(
            quick_command("Desplaça't cap avall", "ca"),
            Some(CommandStep::scroll(600.0))
        );
        assert_eq!(
            quick_command("Ouvre le navigateur", "auto"),
            Some(CommandStep::open("browser"))
        );
    }

    #[test]
    fn navigation_classification() {
        assert!(navigation(&CommandStep::scroll(200.0)));
        assert!(navigation(&CommandStep::open("browser")));
        assert!(navigation(&CommandStep::press("primary+l")));
        assert!(navigation(&CommandStep::press("ctrl+shift+tab")));
        assert!(navigation(&CommandStep::press("pagedown")));
        assert!(!navigation(&CommandStep::press("primary+c")));
        assert!(!navigation(&CommandStep::click()));
    }

    #[test]
    fn local_commands_follow_up_and_next_prior_guard() {
        let mut cmds = LocalCommands::new();
        assert_eq!(
            cmds.peek_at("press next", "auto", Platform::Win32, 0.0),
            None
        );
        assert_eq!(
            cmds.peek_at("press prior", "auto", Platform::Win32, 0.0),
            None
        );

        cmds.completed_at(&CommandStep::scroll(-600.0), 1_000.0);
        assert_eq!(
            cmds.peek_at("a little more", "auto", Platform::Win32, 5_000.0),
            Some(CommandStep::scroll(-200.0))
        );
        assert_eq!(
            cmds.peek_at("再滚动一点！", "zh", Platform::Win32, 5_000.0),
            Some(CommandStep::scroll(-200.0))
        );
        // Expired after 15 seconds.
        assert_eq!(
            cmds.peek_at("a little more", "auto", Platform::Win32, 16_000.0),
            None
        );
        // match consumes the follow-up.
        assert_eq!(
            cmds.match_at("a bit more", "auto", Platform::Win32, 2_000.0),
            Some(CommandStep::scroll(-200.0))
        );
        assert_eq!(
            cmds.peek_at("a little more", "auto", Platform::Win32, 2_500.0),
            None
        );
    }

    #[test]
    fn validate_and_validate_model_enforce_invariants() {
        let mut empty: Vec<CommandStep> = vec![];
        assert!(matches!(
            validate(&mut empty, Platform::Win32),
            Err(PlanError::InvalidStepCount { .. })
        ));

        let mut open_steps = vec![CommandStep::open("Google Chrome.app")];
        assert!(validate(&mut open_steps, Platform::Win32).is_ok());
        assert_eq!(open_steps[0].text.as_deref(), Some("chrome"));

        let mut bad_open = vec![CommandStep::open("edge")];
        assert!(matches!(
            validate(&mut bad_open, Platform::Darwin),
            Err(PlanError::UnsupportedCommand { .. })
        ));

        let mut bad_chord = vec![CommandStep::press("ctrl++a")];
        assert!(matches!(
            validate(&mut bad_chord, Platform::Win32),
            Err(PlanError::UnsupportedCommand { .. })
        ));

        let mut bad_scroll = vec![CommandStep::scroll(12.5)];
        assert!(validate(&mut bad_scroll, Platform::Win32).is_err());

        let mut bad_record = vec![CommandStep::record(16.0)];
        assert!(validate(&mut bad_record, Platform::Win32).is_err());

        let mut copy_missing = vec![CommandStep {
            action: "copy_region".to_string(),
            x: Some(0.0),
            y: Some(0.0),
            ..CommandStep::default()
        }];
        assert!(matches!(
            validate(&mut copy_missing, Platform::Win32),
            Err(PlanError::InvalidPosition { .. })
        ));

        let mut copy_overflow = vec![CommandStep::copy_region(500.0, 500.0, 600.0, 10.0)];
        assert!(matches!(
            validate(&mut copy_overflow, Platform::Win32),
            Err(PlanError::InvalidPlan { .. })
        ));

        let mut no_effect = vec![CommandStep::click()];
        assert!(matches!(
            validate_model(&mut no_effect, Platform::Win32),
            Err(PlanError::InvalidEffect { .. })
        ));

        let mut named_click = vec![CommandStep {
            action: "click".to_string(),
            text: Some("Submit".to_string()),
            effect: Some("none".to_string()),
            ..CommandStep::default()
        }];
        assert!(matches!(
            validate_model(&mut named_click, Platform::Win32),
            Err(PlanError::InvalidPosition { .. })
        ));

        let mut move_then_click = vec![
            CommandStep::move_to(100.0, 200.0).with_effect(Effect::None),
            CommandStep {
                action: "click".to_string(),
                text: Some("Submit".to_string()),
                effect: Some("none".to_string()),
                ..CommandStep::default()
            },
        ];
        assert!(validate_model(&mut move_then_click, Platform::Win32).is_ok());

        let mut click_then_click = vec![
            CommandStep::click()
                .with_xy(100.0, 200.0)
                .with_effect(Effect::None),
            CommandStep {
                action: "click".to_string(),
                text: Some("Confirm".to_string()),
                effect: Some("none".to_string()),
                ..CommandStep::default()
            },
        ];
        assert_eq!(next_look(&click_then_click), 1);
        assert!(validate_model(&mut click_then_click, Platform::Win32).is_ok());
    }

    #[test]
    fn reference_steps_and_model_tool_guards() {
        let caps = ReferenceCapabilities {
            control_refs: true,
            has_observe: true,
            has_bind: true,
        };
        assert!(supports_references(Some(&caps)));
        assert!(!supports_references(None));

        let mut valid_ref = vec![CommandStep::click_control("c0123456789ab-1", Effect::None)];
        assert!(reference_step(&valid_ref).unwrap().is_some());
        assert_eq!(
            validate(&mut valid_ref, Platform::Win32),
            Err(PlanError::UnsupportedAction)
        );
        assert!(!PlanError::UnsupportedAction.may_request_new_plan());
        assert!(model_steps(&mut valid_ref, Some(&caps), true, Platform::Win32).is_ok());
        assert_eq!(
            model_steps(&mut valid_ref, Some(&caps), false, Platform::Win32),
            Err(PlanError::UnsupportedAction)
        );
        assert_eq!(
            model_steps(&mut valid_ref, None, true, Platform::Win32),
            Err(PlanError::UnsupportedAction)
        );

        let mut bad_ref = vec![CommandStep::click_control("c0123456789ab-0", Effect::None)];
        assert_eq!(reference_step(&bad_ref), Err(PlanError::UnsupportedAction));
        bad_ref[0].ref_id = Some("c0123456789ab-1".to_string());
        bad_ref[0].x = Some(10.0);
        assert_eq!(reference_step(&bad_ref), Err(PlanError::UnsupportedAction));

        let schema = model_tool(Some(&caps), " Zoom first.", Platform::Win32);
        let actions = &schema
            .parameters
            .properties
            .steps
            .items
            .properties
            .action
            .values;
        assert!(actions.contains(&"zoom".to_string()));
        assert!(actions.contains(&"click_control".to_string()));
        assert!(
            schema
                .parameters
                .properties
                .steps
                .items
                .properties
                .ref_id
                .is_some()
        );
        assert!(schema.description.ends_with(" Zoom first."));

        let base = model_tool(None, "", Platform::Darwin);
        assert!(
            base.parameters
                .properties
                .steps
                .items
                .properties
                .ref_id
                .is_none()
        );
    }

    #[test]
    fn repeats_and_plan_again_formatting() {
        let a = vec![CommandStep::click().with_xy(100.0, 200.0)];
        let b = vec![CommandStep::click().with_xy(125.0, 175.0)];
        let c = vec![CommandStep::click().with_xy(126.0, 200.0)];
        assert!(repeats(&a, &b));
        assert!(!repeats(&a, &c));

        let msg = PlanError::unsupported_command("Unsupported app.", OPEN_HINT).to_plan_again();
        assert!(msg.starts_with("Nothing ran. Unsupported app. Use open only"));
        assert!(msg.ends_with("or answer if no action is needed."));
    }
}
