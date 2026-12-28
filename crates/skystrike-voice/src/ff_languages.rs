//! Multilingual language normalization, Whisper token mapping, prompt instructions,
//! exact spoken stop recognition, and exact quick-command shortcut matching.
//!
//! Pure-Rust rewrite of:
//! - `freefall/src/freefall/audio/languages.py`
//! - `opensky/app/languages.js` (with embedded `opensky/app/phrases.json`)

use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Primary ISO 639-1 languages offered by Freefall docs and app (`languages.py`).
pub const FREEFALL_LANGUAGES: &[(&str, &str)] = &[
    ("en", "English"),
    ("es", "Spanish"),
    ("fr", "French"),
    ("de", "German"),
    ("pt", "Portuguese"),
    ("ar", "Arabic"),
    ("hi", "Hindi"),
    ("zh", "Chinese"),
    ("ja", "Japanese"),
    ("ko", "Korean"),
    ("ru", "Russian"),
    ("it", "Italian"),
    ("nl", "Dutch"),
    ("pl", "Polish"),
    ("tr", "Turkish"),
    ("uk", "Ukrainian"),
];

/// Closed list of Whisper language tokens (`opensky/app/languages.js`).
pub const WHISPER_CODES: &[&str] = &[
    "af", "am", "ar", "as", "az", "ba", "be", "bg", "bn", "bo", "br", "bs", "ca", "cs", "cy", "da",
    "de", "el", "en", "es", "et", "eu", "fa", "fi", "fr", "gl", "gu", "ha", "haw", "he", "hi",
    "hr", "ht", "hu", "hy", "id", "is", "it", "ja", "jw", "ka", "kk", "km", "kn", "ko", "la", "lb",
    "ln", "lo", "lt", "lv", "mg", "mi", "mk", "ml", "mn", "mr", "ms", "mt", "my", "ne", "nl", "nn",
    "no", "oc", "pa", "pl", "ps", "pt", "ro", "ru", "sa", "sd", "si", "sk", "sl", "sn", "so", "sq",
    "sr", "su", "sv", "sw", "ta", "te", "tg", "th", "tk", "tl", "tr", "tt", "uk", "ur", "uz", "vi",
    "yi", "yo", "zh", "fo",
];

/// Languages usable with capable text and native audio models even without a
/// corresponding bundled Whisper vocabulary token.
pub const OTHER_CODES: &[&str] = &[
    "ab", "ace", "ak", "ast", "awa", "az-Arab", "bal", "ban", "bem", "bho", "bm", "brx", "ckb",
    "co", "cv", "doi", "dyo", "dv", "dz", "ee", "eo", "ff", "fil", "fon", "fy", "ga", "gd", "gom",
    "gsw", "hil", "hmn", "ig", "ilo", "jv", "kab", "kam", "kg", "ki", "kok", "kr", "ks", "ku",
    "ky", "lg", "lu", "lua", "luo", "mai", "mni", "mos", "nd", "nds", "new", "nso", "ny", "om",
    "or", "os", "pcm", "raj", "rn", "rw", "sat", "sc", "scn", "se", "sg", "ss", "st", "syr", "ti",
    "tn", "ts", "ug", "ve", "wal", "wo", "xh", "yue", "za", "zgh", "zu", "zh-Hans", "zh-Hant",
    "pt-BR", "pt-PT", "sr-Latn", "pa-Arab", "nb",
];

/// Explicit script / writing-system display-name overrides.
pub const WRITING_SYSTEMS: &[(&str, &str)] = &[
    ("zh-Hans", "Simplified Chinese"),
    ("zh-Hant", "Traditional Chinese"),
    ("sr-Latn", "Serbian (Latin)"),
    ("pa-Arab", "Punjabi (Shahmukhi)"),
    ("az-Arab", "Azerbaijani (Arabic script)"),
];

/// ISO 639 code aliases mapped to Whisper's vocabulary tokens.
pub const ALIASES: &[(&str, &str)] = &[("fil", "tl"), ("jv", "jw"), ("nb", "no")];

/// Deprecated/aliased base codes excluded from the public picker catalog.
const EXCLUDED_SUPPORTED_CODES: &[&str] = &["tl", "jw", "no"];

/// Scroll delta used by quick `up` / `down` voice shortcuts.
pub const QUICK_SCROLL_DY: i32 = 600;

/// Errors returned by Freefall ISO 639-1 language normalization.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum LanguageError {
    #[error("unknown language {0:?}: use an ISO 639-1 code such as es, fr or pt-BR, or auto")]
    UnknownLanguage(String),
}

/// Shortcut command category from the multilingual phrasebook.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QuickCommandKind {
    Up,
    Down,
    Calculator,
    Browser,
}

/// Resolved action for an exact spoken quick command (`opensky/app/languages.js`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum QuickCommand {
    Scroll { dy: i32 },
    Open { text: &'static str },
}

/// Localized status strings for a phrasebook language.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct LanguageStatus {
    pub listening: &'static str,
    pub working: &'static str,
    pub done: &'static str,
}

/// Static phrasebook row embedded from `opensky/app/phrases.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PhraseRow {
    pub code: &'static str,
    pub down: &'static [&'static str],
    pub up: &'static [&'static str],
    pub calculator: &'static [&'static str],
    pub browser: &'static [&'static str],
    pub stop: &'static [&'static str],
    pub status: LanguageStatus,
}

/// Public catalog entry matching `languageCatalog()` in `opensky/app/languages.js`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct LanguageCatalogEntry {
    pub id: &'static str,
    pub label: &'static str,
    pub native: &'static str,
    pub whisper: bool,
    pub examples: Option<[&'static str; 4]>,
    pub status: Option<LanguageStatus>,
}

#[derive(Debug, Clone, Copy)]
struct CatalogMeta {
    id: &'static str,
    label: &'static str,
    native: &'static str,
    whisper: bool,
}

#[derive(Debug, Clone)]
struct ShortcutEntry {
    command: QuickCommandKind,
    languages: HashSet<&'static str>,
}

/// Sorted catalog metadata for all 185 supported languages (matching English
/// `Intl.DisplayNames` labels and native names from `opensky/app/languages.js`).
const CATALOG_META: &[CatalogMeta] = &[
    CatalogMeta {
        id: "ab",
        label: "Abkhazian",
        native: "Abkhazian",
        whisper: false,
    },
    CatalogMeta {
        id: "ace",
        label: "Acehnese",
        native: "Acehnese",
        whisper: false,
    },
    CatalogMeta {
        id: "af",
        label: "Afrikaans",
        native: "Afrikaans",
        whisper: true,
    },
    CatalogMeta {
        id: "ak",
        label: "Akan",
        native: "Akan",
        whisper: false,
    },
    CatalogMeta {
        id: "sq",
        label: "Albanian",
        native: "shqip",
        whisper: true,
    },
    CatalogMeta {
        id: "am",
        label: "Amharic",
        native: "አማርኛ",
        whisper: true,
    },
    CatalogMeta {
        id: "ar",
        label: "Arabic",
        native: "العربية",
        whisper: true,
    },
    CatalogMeta {
        id: "hy",
        label: "Armenian",
        native: "հայերեն",
        whisper: true,
    },
    CatalogMeta {
        id: "as",
        label: "Assamese",
        native: "অসমীয়া",
        whisper: true,
    },
    CatalogMeta {
        id: "ast",
        label: "Asturian",
        native: "asturianu",
        whisper: false,
    },
    CatalogMeta {
        id: "awa",
        label: "Awadhi",
        native: "Awadhi",
        whisper: false,
    },
    CatalogMeta {
        id: "az",
        label: "Azerbaijani",
        native: "azərbaycan",
        whisper: true,
    },
    CatalogMeta {
        id: "az-Arab",
        label: "Azerbaijani (Arabic script)",
        native: "cənubi azərbaycan",
        whisper: true,
    },
    CatalogMeta {
        id: "ban",
        label: "Balinese",
        native: "Balinese",
        whisper: false,
    },
    CatalogMeta {
        id: "bal",
        label: "Baluchi",
        native: "Baluchi",
        whisper: false,
    },
    CatalogMeta {
        id: "bm",
        label: "Bambara",
        native: "bamanakan",
        whisper: false,
    },
    CatalogMeta {
        id: "bn",
        label: "Bangla",
        native: "বাংলা",
        whisper: true,
    },
    CatalogMeta {
        id: "ba",
        label: "Bashkir",
        native: "башҡорт",
        whisper: true,
    },
    CatalogMeta {
        id: "eu",
        label: "Basque",
        native: "euskara",
        whisper: true,
    },
    CatalogMeta {
        id: "be",
        label: "Belarusian",
        native: "беларуская",
        whisper: true,
    },
    CatalogMeta {
        id: "bem",
        label: "Bemba",
        native: "Ichibemba",
        whisper: false,
    },
    CatalogMeta {
        id: "bho",
        label: "Bhojpuri",
        native: "भोजपुरी",
        whisper: false,
    },
    CatalogMeta {
        id: "brx",
        label: "Bodo",
        native: "बर’",
        whisper: false,
    },
    CatalogMeta {
        id: "bs",
        label: "Bosnian",
        native: "bosanski",
        whisper: true,
    },
    CatalogMeta {
        id: "pt-BR",
        label: "Brazilian Portuguese",
        native: "português (Brasil)",
        whisper: true,
    },
    CatalogMeta {
        id: "br",
        label: "Breton",
        native: "brezhoneg",
        whisper: true,
    },
    CatalogMeta {
        id: "bg",
        label: "Bulgarian",
        native: "български",
        whisper: true,
    },
    CatalogMeta {
        id: "my",
        label: "Burmese",
        native: "မြန်မာ",
        whisper: true,
    },
    CatalogMeta {
        id: "yue",
        label: "Cantonese",
        native: "粵語",
        whisper: false,
    },
    CatalogMeta {
        id: "ca",
        label: "Catalan",
        native: "català",
        whisper: true,
    },
    CatalogMeta {
        id: "ckb",
        label: "Central Kurdish",
        native: "کوردیی ناوەندی",
        whisper: false,
    },
    CatalogMeta {
        id: "zh",
        label: "Chinese",
        native: "中文",
        whisper: true,
    },
    CatalogMeta {
        id: "cv",
        label: "Chuvash",
        native: "чӑваш чӗлхи",
        whisper: false,
    },
    CatalogMeta {
        id: "co",
        label: "Corsican",
        native: "Corsican",
        whisper: false,
    },
    CatalogMeta {
        id: "hr",
        label: "Croatian",
        native: "hrvatski",
        whisper: true,
    },
    CatalogMeta {
        id: "cs",
        label: "Czech",
        native: "čeština",
        whisper: true,
    },
    CatalogMeta {
        id: "da",
        label: "Danish",
        native: "dansk",
        whisper: true,
    },
    CatalogMeta {
        id: "dv",
        label: "Divehi",
        native: "Divehi",
        whisper: false,
    },
    CatalogMeta {
        id: "doi",
        label: "Dogri",
        native: "डोगरी",
        whisper: false,
    },
    CatalogMeta {
        id: "nl",
        label: "Dutch",
        native: "Nederlands",
        whisper: true,
    },
    CatalogMeta {
        id: "dz",
        label: "Dzongkha",
        native: "རྫོང་ཁ",
        whisper: false,
    },
    CatalogMeta {
        id: "en",
        label: "English",
        native: "English",
        whisper: true,
    },
    CatalogMeta {
        id: "eo",
        label: "Esperanto",
        native: "Esperanto",
        whisper: false,
    },
    CatalogMeta {
        id: "et",
        label: "Estonian",
        native: "eesti",
        whisper: true,
    },
    CatalogMeta {
        id: "pt-PT",
        label: "European Portuguese",
        native: "português europeu",
        whisper: true,
    },
    CatalogMeta {
        id: "ee",
        label: "Ewe",
        native: "eʋegbe",
        whisper: false,
    },
    CatalogMeta {
        id: "fo",
        label: "Faroese",
        native: "føroyskt",
        whisper: true,
    },
    CatalogMeta {
        id: "fil",
        label: "Filipino",
        native: "Filipino",
        whisper: true,
    },
    CatalogMeta {
        id: "fi",
        label: "Finnish",
        native: "suomi",
        whisper: true,
    },
    CatalogMeta {
        id: "fon",
        label: "Fon",
        native: "Fon",
        whisper: false,
    },
    CatalogMeta {
        id: "fr",
        label: "French",
        native: "français",
        whisper: true,
    },
    CatalogMeta {
        id: "ff",
        label: "Fula",
        native: "Pulaar",
        whisper: false,
    },
    CatalogMeta {
        id: "gl",
        label: "Galician",
        native: "galego",
        whisper: true,
    },
    CatalogMeta {
        id: "lg",
        label: "Ganda",
        native: "Luganda",
        whisper: false,
    },
    CatalogMeta {
        id: "ka",
        label: "Georgian",
        native: "ქართული",
        whisper: true,
    },
    CatalogMeta {
        id: "de",
        label: "German",
        native: "Deutsch",
        whisper: true,
    },
    CatalogMeta {
        id: "el",
        label: "Greek",
        native: "Ελληνικά",
        whisper: true,
    },
    CatalogMeta {
        id: "gu",
        label: "Gujarati",
        native: "ગુજરાતી",
        whisper: true,
    },
    CatalogMeta {
        id: "ht",
        label: "Haitian Creole",
        native: "Haitian Creole",
        whisper: true,
    },
    CatalogMeta {
        id: "ha",
        label: "Hausa",
        native: "Hausa",
        whisper: true,
    },
    CatalogMeta {
        id: "haw",
        label: "Hawaiian",
        native: "ʻŌlelo Hawaiʻi",
        whisper: true,
    },
    CatalogMeta {
        id: "he",
        label: "Hebrew",
        native: "עברית",
        whisper: true,
    },
    CatalogMeta {
        id: "hil",
        label: "Hiligaynon",
        native: "Hiligaynon",
        whisper: false,
    },
    CatalogMeta {
        id: "hi",
        label: "Hindi",
        native: "हिन्दी",
        whisper: true,
    },
    CatalogMeta {
        id: "hmn",
        label: "Hmong",
        native: "Hmong",
        whisper: false,
    },
    CatalogMeta {
        id: "hu",
        label: "Hungarian",
        native: "magyar",
        whisper: true,
    },
    CatalogMeta {
        id: "is",
        label: "Icelandic",
        native: "íslenska",
        whisper: true,
    },
    CatalogMeta {
        id: "ig",
        label: "Igbo",
        native: "Igbo",
        whisper: false,
    },
    CatalogMeta {
        id: "ilo",
        label: "Iloko",
        native: "Iloko",
        whisper: false,
    },
    CatalogMeta {
        id: "id",
        label: "Indonesian",
        native: "Indonesia",
        whisper: true,
    },
    CatalogMeta {
        id: "ga",
        label: "Irish",
        native: "Gaeilge",
        whisper: false,
    },
    CatalogMeta {
        id: "it",
        label: "Italian",
        native: "italiano",
        whisper: true,
    },
    CatalogMeta {
        id: "ja",
        label: "Japanese",
        native: "日本語",
        whisper: true,
    },
    CatalogMeta {
        id: "jv",
        label: "Javanese",
        native: "Jawa",
        whisper: true,
    },
    CatalogMeta {
        id: "dyo",
        label: "Jola-Fonyi",
        native: "joola",
        whisper: false,
    },
    CatalogMeta {
        id: "kab",
        label: "Kabyle",
        native: "Taqbaylit",
        whisper: false,
    },
    CatalogMeta {
        id: "kam",
        label: "Kamba",
        native: "Kikamba",
        whisper: false,
    },
    CatalogMeta {
        id: "kn",
        label: "Kannada",
        native: "ಕನ್ನಡ",
        whisper: true,
    },
    CatalogMeta {
        id: "kr",
        label: "Kanuri",
        native: "Kanuri",
        whisper: false,
    },
    CatalogMeta {
        id: "ks",
        label: "Kashmiri",
        native: "کٲشُر",
        whisper: false,
    },
    CatalogMeta {
        id: "kk",
        label: "Kazakh",
        native: "қазақ тілі",
        whisper: true,
    },
    CatalogMeta {
        id: "km",
        label: "Khmer",
        native: "ខ្មែរ",
        whisper: true,
    },
    CatalogMeta {
        id: "ki",
        label: "Kikuyu",
        native: "Gikuyu",
        whisper: false,
    },
    CatalogMeta {
        id: "rw",
        label: "Kinyarwanda",
        native: "Ikinyarwanda",
        whisper: false,
    },
    CatalogMeta {
        id: "kg",
        label: "Kongo",
        native: "Kongo",
        whisper: false,
    },
    CatalogMeta {
        id: "gom",
        label: "Konkani",
        native: "कोंकणी",
        whisper: false,
    },
    CatalogMeta {
        id: "kok",
        label: "Konkani",
        native: "कोंकणी",
        whisper: false,
    },
    CatalogMeta {
        id: "ko",
        label: "Korean",
        native: "한국어",
        whisper: true,
    },
    CatalogMeta {
        id: "ku",
        label: "Kurdish",
        native: "kurdî (kurmancî)",
        whisper: false,
    },
    CatalogMeta {
        id: "ky",
        label: "Kyrgyz",
        native: "кыргызча",
        whisper: false,
    },
    CatalogMeta {
        id: "lo",
        label: "Lao",
        native: "ລາວ",
        whisper: true,
    },
    CatalogMeta {
        id: "la",
        label: "Latin",
        native: "Latin",
        whisper: true,
    },
    CatalogMeta {
        id: "lv",
        label: "Latvian",
        native: "latviešu",
        whisper: true,
    },
    CatalogMeta {
        id: "ln",
        label: "Lingala",
        native: "lingála",
        whisper: true,
    },
    CatalogMeta {
        id: "lt",
        label: "Lithuanian",
        native: "lietuvių",
        whisper: true,
    },
    CatalogMeta {
        id: "nds",
        label: "Low German",
        native: "Neddersass’sch",
        whisper: false,
    },
    CatalogMeta {
        id: "lu",
        label: "Luba-Katanga",
        native: "Tshiluba",
        whisper: false,
    },
    CatalogMeta {
        id: "lua",
        label: "Luba-Lulua",
        native: "Luba-Lulua",
        whisper: false,
    },
    CatalogMeta {
        id: "luo",
        label: "Luo",
        native: "Dholuo",
        whisper: false,
    },
    CatalogMeta {
        id: "lb",
        label: "Luxembourgish",
        native: "Lëtzebuergesch",
        whisper: true,
    },
    CatalogMeta {
        id: "mk",
        label: "Macedonian",
        native: "македонски",
        whisper: true,
    },
    CatalogMeta {
        id: "mai",
        label: "Maithili",
        native: "मैथिली",
        whisper: false,
    },
    CatalogMeta {
        id: "mg",
        label: "Malagasy",
        native: "Malagasy",
        whisper: true,
    },
    CatalogMeta {
        id: "ms",
        label: "Malay",
        native: "Melayu",
        whisper: true,
    },
    CatalogMeta {
        id: "ml",
        label: "Malayalam",
        native: "മലയാളം",
        whisper: true,
    },
    CatalogMeta {
        id: "mt",
        label: "Maltese",
        native: "Malti",
        whisper: true,
    },
    CatalogMeta {
        id: "mni",
        label: "Manipuri",
        native: "মৈতৈলোন্",
        whisper: false,
    },
    CatalogMeta {
        id: "mi",
        label: "Māori",
        native: "Māori",
        whisper: true,
    },
    CatalogMeta {
        id: "mr",
        label: "Marathi",
        native: "मराठी",
        whisper: true,
    },
    CatalogMeta {
        id: "mn",
        label: "Mongolian",
        native: "монгол",
        whisper: true,
    },
    CatalogMeta {
        id: "mos",
        label: "Mossi",
        native: "Mossi",
        whisper: false,
    },
    CatalogMeta {
        id: "ne",
        label: "Nepali",
        native: "नेपाली",
        whisper: true,
    },
    CatalogMeta {
        id: "new",
        label: "Newari",
        native: "Newari",
        whisper: false,
    },
    CatalogMeta {
        id: "pcm",
        label: "Nigerian Pidgin",
        native: "Naijíriá Píjin",
        whisper: false,
    },
    CatalogMeta {
        id: "nd",
        label: "North Ndebele",
        native: "isiNdebele",
        whisper: false,
    },
    CatalogMeta {
        id: "se",
        label: "Northern Sami",
        native: "davvisámegiella",
        whisper: false,
    },
    CatalogMeta {
        id: "nso",
        label: "Northern Sotho",
        native: "Sesotho sa Leboa",
        whisper: false,
    },
    CatalogMeta {
        id: "nb",
        label: "Norwegian Bokmål",
        native: "norsk bokmål",
        whisper: true,
    },
    CatalogMeta {
        id: "nn",
        label: "Norwegian Nynorsk",
        native: "norsk nynorsk",
        whisper: true,
    },
    CatalogMeta {
        id: "ny",
        label: "Nyanja",
        native: "Nyanja",
        whisper: false,
    },
    CatalogMeta {
        id: "oc",
        label: "Occitan",
        native: "occitan",
        whisper: true,
    },
    CatalogMeta {
        id: "or",
        label: "Odia",
        native: "ଓଡ଼ିଆ",
        whisper: false,
    },
    CatalogMeta {
        id: "om",
        label: "Oromo",
        native: "Oromoo",
        whisper: false,
    },
    CatalogMeta {
        id: "os",
        label: "Ossetic",
        native: "ирон",
        whisper: false,
    },
    CatalogMeta {
        id: "ps",
        label: "Pashto",
        native: "پښتو",
        whisper: true,
    },
    CatalogMeta {
        id: "fa",
        label: "Persian",
        native: "فارسی",
        whisper: true,
    },
    CatalogMeta {
        id: "pl",
        label: "Polish",
        native: "polski",
        whisper: true,
    },
    CatalogMeta {
        id: "pt",
        label: "Portuguese",
        native: "português",
        whisper: true,
    },
    CatalogMeta {
        id: "pa",
        label: "Punjabi",
        native: "ਪੰਜਾਬੀ",
        whisper: true,
    },
    CatalogMeta {
        id: "pa-Arab",
        label: "Punjabi (Shahmukhi)",
        native: "پنجابی (عربی)",
        whisper: true,
    },
    CatalogMeta {
        id: "raj",
        label: "Rajasthani",
        native: "राजस्थानी",
        whisper: false,
    },
    CatalogMeta {
        id: "ro",
        label: "Romanian",
        native: "română",
        whisper: true,
    },
    CatalogMeta {
        id: "rn",
        label: "Rundi",
        native: "Ikirundi",
        whisper: false,
    },
    CatalogMeta {
        id: "ru",
        label: "Russian",
        native: "русский",
        whisper: true,
    },
    CatalogMeta {
        id: "sg",
        label: "Sango",
        native: "Sängö",
        whisper: false,
    },
    CatalogMeta {
        id: "sa",
        label: "Sanskrit",
        native: "संस्कृत भाषा",
        whisper: true,
    },
    CatalogMeta {
        id: "sat",
        label: "Santali",
        native: "ᱥᱟᱱᱛᱟᱲᱤ",
        whisper: false,
    },
    CatalogMeta {
        id: "sc",
        label: "Sardinian",
        native: "sardu",
        whisper: false,
    },
    CatalogMeta {
        id: "gd",
        label: "Scottish Gaelic",
        native: "Gàidhlig",
        whisper: false,
    },
    CatalogMeta {
        id: "sr",
        label: "Serbian",
        native: "српски",
        whisper: true,
    },
    CatalogMeta {
        id: "sr-Latn",
        label: "Serbian (Latin)",
        native: "srpski (latinica)",
        whisper: true,
    },
    CatalogMeta {
        id: "sn",
        label: "Shona",
        native: "chiShona",
        whisper: true,
    },
    CatalogMeta {
        id: "scn",
        label: "Sicilian",
        native: "sicilianu",
        whisper: false,
    },
    CatalogMeta {
        id: "zh-Hans",
        label: "Simplified Chinese",
        native: "简体中文",
        whisper: true,
    },
    CatalogMeta {
        id: "sd",
        label: "Sindhi",
        native: "سنڌي",
        whisper: true,
    },
    CatalogMeta {
        id: "si",
        label: "Sinhala",
        native: "සිංහල",
        whisper: true,
    },
    CatalogMeta {
        id: "sk",
        label: "Slovak",
        native: "slovenčina",
        whisper: true,
    },
    CatalogMeta {
        id: "sl",
        label: "Slovenian",
        native: "slovenščina",
        whisper: true,
    },
    CatalogMeta {
        id: "so",
        label: "Somali",
        native: "Soomaali",
        whisper: true,
    },
    CatalogMeta {
        id: "st",
        label: "Southern Sotho",
        native: "Sesotho",
        whisper: false,
    },
    CatalogMeta {
        id: "es",
        label: "Spanish",
        native: "español",
        whisper: true,
    },
    CatalogMeta {
        id: "zgh",
        label: "Standard Moroccan Tamazight",
        native: "ⵜⴰⵎⴰⵣⵉⵖⵜ",
        whisper: false,
    },
    CatalogMeta {
        id: "su",
        label: "Sundanese",
        native: "Basa Sunda",
        whisper: true,
    },
    CatalogMeta {
        id: "sw",
        label: "Swahili",
        native: "Kiswahili",
        whisper: true,
    },
    CatalogMeta {
        id: "ss",
        label: "Swati",
        native: "Swati",
        whisper: false,
    },
    CatalogMeta {
        id: "sv",
        label: "Swedish",
        native: "svenska",
        whisper: true,
    },
    CatalogMeta {
        id: "gsw",
        label: "Swiss German",
        native: "Schwiizertüütsch",
        whisper: false,
    },
    CatalogMeta {
        id: "syr",
        label: "Syriac",
        native: "ܣܘܪܝܝܐ",
        whisper: false,
    },
    CatalogMeta {
        id: "tg",
        label: "Tajik",
        native: "тоҷикӣ",
        whisper: true,
    },
    CatalogMeta {
        id: "ta",
        label: "Tamil",
        native: "தமிழ்",
        whisper: true,
    },
    CatalogMeta {
        id: "tt",
        label: "Tatar",
        native: "татар",
        whisper: true,
    },
    CatalogMeta {
        id: "te",
        label: "Telugu",
        native: "తెలుగు",
        whisper: true,
    },
    CatalogMeta {
        id: "th",
        label: "Thai",
        native: "ไทย",
        whisper: true,
    },
    CatalogMeta {
        id: "bo",
        label: "Tibetan",
        native: "བོད་སྐད་",
        whisper: true,
    },
    CatalogMeta {
        id: "ti",
        label: "Tigrinya",
        native: "ትግርኛ",
        whisper: false,
    },
    CatalogMeta {
        id: "zh-Hant",
        label: "Traditional Chinese",
        native: "繁體中文",
        whisper: true,
    },
    CatalogMeta {
        id: "ts",
        label: "Tsonga",
        native: "Tsonga",
        whisper: false,
    },
    CatalogMeta {
        id: "tn",
        label: "Tswana",
        native: "Setswana",
        whisper: false,
    },
    CatalogMeta {
        id: "tr",
        label: "Turkish",
        native: "Türkçe",
        whisper: true,
    },
    CatalogMeta {
        id: "tk",
        label: "Turkmen",
        native: "türkmen dili",
        whisper: true,
    },
    CatalogMeta {
        id: "uk",
        label: "Ukrainian",
        native: "українська",
        whisper: true,
    },
    CatalogMeta {
        id: "ur",
        label: "Urdu",
        native: "اردو",
        whisper: true,
    },
    CatalogMeta {
        id: "ug",
        label: "Uyghur",
        native: "ئۇيغۇرچە",
        whisper: false,
    },
    CatalogMeta {
        id: "uz",
        label: "Uzbek",
        native: "o‘zbek",
        whisper: true,
    },
    CatalogMeta {
        id: "ve",
        label: "Venda",
        native: "Venda",
        whisper: false,
    },
    CatalogMeta {
        id: "vi",
        label: "Vietnamese",
        native: "Tiếng Việt",
        whisper: true,
    },
    CatalogMeta {
        id: "cy",
        label: "Welsh",
        native: "Cymraeg",
        whisper: true,
    },
    CatalogMeta {
        id: "fy",
        label: "Western Frisian",
        native: "Frysk",
        whisper: false,
    },
    CatalogMeta {
        id: "wal",
        label: "Wolaytta",
        native: "Wolaytta",
        whisper: false,
    },
    CatalogMeta {
        id: "wo",
        label: "Wolof",
        native: "Wolof",
        whisper: false,
    },
    CatalogMeta {
        id: "xh",
        label: "Xhosa",
        native: "IsiXhosa",
        whisper: false,
    },
    CatalogMeta {
        id: "yi",
        label: "Yiddish",
        native: "ייִדיש",
        whisper: true,
    },
    CatalogMeta {
        id: "yo",
        label: "Yoruba",
        native: "Èdè Yorùbá",
        whisper: true,
    },
    CatalogMeta {
        id: "za",
        label: "Zhuang",
        native: "Vahcuengh",
        whisper: false,
    },
    CatalogMeta {
        id: "zu",
        label: "Zulu",
        native: "isiZulu",
        whisper: false,
    },
];

/// Multilingual command & stop phrasebook embedded from `opensky/app/phrases.json`.
pub const PHRASES: &[PhraseRow] = &[
    PhraseRow {
        code: "af",
        down: &["Rollees af", "Blaai af"],
        up: &["Rollees op", "Blaai op"],
        calculator: &["Maak die sakrekenaar oop"],
        browser: &["Maak die blaaier oop"],
        stop: &["Stop", "Hou op"],
        status: LanguageStatus {
            listening: "Luister",
            working: "Besig",
            done: "Klaar",
        },
    },
    PhraseRow {
        code: "am",
        down: &["ወደ ታች ሸብልል"],
        up: &["ወደ ላይ ሸብልል"],
        calculator: &["ካልኩሌተር ክፈት"],
        browser: &["አሳሹን ክፈት"],
        stop: &["ቁም", "ቁሚ"],
        status: LanguageStatus {
            listening: "እየሰማሁ ነው",
            working: "በሂደት ላይ",
            done: "ተጠናቋል",
        },
    },
    PhraseRow {
        code: "ar",
        down: &["مرر للأسفل", "مرر لأسفل", "مرر إلى الأسفل", "انزل للأسفل"],
        up: &["مرر للأعلى", "مرر لأعلى", "مرر إلى الأعلى", "اصعد للأعلى"],
        calculator: &[
            "افتح الآلة الحاسبة",
            "افتح الحاسبة",
            "افتح الالة الحاسبة",
            "إفتح الآلة الحاسبة",
            "إفتح الحاسبة",
        ],
        browser: &["افتح المتصفح"],
        stop: &["توقف"],
        status: LanguageStatus {
            listening: "أستمع",
            working: "جارٍ التنفيذ",
            done: "تم",
        },
    },
    PhraseRow {
        code: "az",
        down: &["Aşağı sürüşdür"],
        up: &["Yuxarı sürüşdür"],
        calculator: &["Kalkulyatoru aç"],
        browser: &["Brauzeri aç"],
        stop: &["Dayan", "Dur"],
        status: LanguageStatus {
            listening: "Dinləyirəm",
            working: "İcra olunur",
            done: "Hazırdır",
        },
    },
    PhraseRow {
        code: "bg",
        down: &["Превърти надолу"],
        up: &["Превърти нагоре"],
        calculator: &["Отвори калкулатора"],
        browser: &["Отвори браузъра"],
        stop: &["Спри", "Стоп"],
        status: LanguageStatus {
            listening: "Слушам",
            working: "Работя",
            done: "Готово",
        },
    },
    PhraseRow {
        code: "bn",
        down: &["নিচে স্ক্রল করো", "নিচে স্ক্রল করুন"],
        up: &["উপরে স্ক্রল করো", "উপরে স্ক্রল করুন"],
        calculator: &["ক্যালকুলেটর খোলো", "ক্যালকুলেটর খুলুন"],
        browser: &["ব্রাউজার খোলো", "ব্রাউজার খুলুন"],
        stop: &["থামো", "থামুন", "স্টপ", "শোনা বন্ধ করো", "শোনা বন্ধ করুন"],
        status: LanguageStatus {
            listening: "শুনছি",
            working: "কাজ চলছে",
            done: "হয়েছে",
        },
    },
    PhraseRow {
        code: "ca",
        down: &["Desplaça’t cap avall"],
        up: &["Desplaça’t cap amunt"],
        calculator: &["Obre la calculadora"],
        browser: &["Obre el navegador"],
        stop: &["Para", "Atura’t", "Atura't"],
        status: LanguageStatus {
            listening: "Escoltant",
            working: "En curs",
            done: "Fet",
        },
    },
    PhraseRow {
        code: "cs",
        down: &["Přejdi dolů", "Posuň stránku dolů"],
        up: &["Přejdi nahoru", "Posuň stránku nahoru"],
        calculator: &["Otevři kalkulačku"],
        browser: &["Otevři prohlížeč"],
        stop: &["Zastav", "Přestaň"],
        status: LanguageStatus {
            listening: "Poslouchám",
            working: "Pracuji",
            done: "Hotovo",
        },
    },
    PhraseRow {
        code: "da",
        down: &["Rul ned"],
        up: &["Rul op"],
        calculator: &["Åbn lommeregneren"],
        browser: &["Åbn browseren"],
        stop: &["Stop"],
        status: LanguageStatus {
            listening: "Lytter",
            working: "Arbejder",
            done: "Færdig",
        },
    },
    PhraseRow {
        code: "de",
        down: &[
            "Scrolle nach unten",
            "Scroll nach unten",
            "Nach unten scrollen",
        ],
        up: &[
            "Scrolle nach oben",
            "Scroll nach oben",
            "Nach oben scrollen",
        ],
        calculator: &["Öffne den Taschenrechner", "Rechner öffnen"],
        browser: &["Öffne den Browser", "Browser öffnen"],
        stop: &["Stopp", "Halt"],
        status: LanguageStatus {
            listening: "Hört zu",
            working: "In Arbeit",
            done: "Erledigt",
        },
    },
    PhraseRow {
        code: "el",
        down: &["Κάνε κύλιση προς τα κάτω", "Κύλιση προς τα κάτω"],
        up: &["Κάνε κύλιση προς τα πάνω", "Κύλιση προς τα πάνω"],
        calculator: &["Άνοιξε την αριθμομηχανή"],
        browser: &["Άνοιξε το πρόγραμμα περιήγησης"],
        stop: &["Σταμάτα", "Σταματήστε", "Στοπ"],
        status: LanguageStatus {
            listening: "Ακούω",
            working: "Επεξεργασία",
            done: "Έτοιμο",
        },
    },
    PhraseRow {
        code: "en",
        down: &["Scroll down"],
        up: &["Scroll up"],
        calculator: &["Open calculator"],
        browser: &["Open browser"],
        stop: &["Stop", "Stop listening"],
        status: LanguageStatus {
            listening: "Listening",
            working: "Working",
            done: "Done",
        },
    },
    PhraseRow {
        code: "es",
        down: &[
            "Desplázate hacia abajo",
            "Desplazate hacia abajo",
            "Desplásate hacia abajo",
            "Desplázate abajo",
            "Desplaza hacia abajo",
            "Baja la página",
        ],
        up: &[
            "Desplázate hacia arriba",
            "Desplazate hacia arriba",
            "Desplásate hacia arriba",
            "Desplázate arriba",
            "Desplaza hacia arriba",
            "Sube la página",
        ],
        calculator: &["Abre la calculadora"],
        browser: &["Abre el navegador"],
        stop: &["Para", "Detente"],
        status: LanguageStatus {
            listening: "Escuchando",
            working: "En curso",
            done: "Listo",
        },
    },
    PhraseRow {
        code: "et",
        down: &["Keri alla"],
        up: &["Keri üles"],
        calculator: &["Ava kalkulaator"],
        browser: &["Ava brauser"],
        stop: &["Peatu", "Lõpeta"],
        status: LanguageStatus {
            listening: "Kuulan",
            working: "Töötan",
            done: "Valmis",
        },
    },
    PhraseRow {
        code: "fa",
        down: &["به پایین برو", "به پایین پیمایش کن", "به پایین اسکرول کن"],
        up: &["به بالا برو", "به بالا پیمایش کن", "به بالا اسکرول کن"],
        calculator: &["ماشین حساب را باز کن", "ماشین‌حساب را باز کن"],
        browser: &["مرورگر را باز کن"],
        stop: &["ایست", "بس کن"],
        status: LanguageStatus {
            listening: "در حال شنیدن",
            working: "در حال اجرا",
            done: "انجام شد",
        },
    },
    PhraseRow {
        code: "fi",
        down: &["Vieritä alas"],
        up: &["Vieritä ylös"],
        calculator: &["Avaa laskin"],
        browser: &["Avaa selain"],
        stop: &["Lopeta"],
        status: LanguageStatus {
            listening: "Kuunnellaan",
            working: "Käsitellään",
            done: "Valmis",
        },
    },
    PhraseRow {
        code: "fil",
        down: &["Mag-scroll pababa"],
        up: &["Mag-scroll pataas"],
        calculator: &["Buksan ang calculator"],
        browser: &["Buksan ang browser"],
        stop: &["Hinto", "Tigil"],
        status: LanguageStatus {
            listening: "Nakikinig",
            working: "Ginagawa",
            done: "Tapos na",
        },
    },
    PhraseRow {
        code: "fr",
        down: &[
            "Défile vers le bas",
            "Fais défiler vers le bas",
            "Faites défiler vers le bas",
        ],
        up: &[
            "Défile vers le haut",
            "Fais défiler vers le haut",
            "Faites défiler vers le haut",
        ],
        calculator: &["Ouvre la calculatrice"],
        browser: &["Ouvre le navigateur"],
        stop: &["Arrête", "Arrêtez"],
        status: LanguageStatus {
            listening: "À l’écoute",
            working: "En cours",
            done: "Terminé",
        },
    },
    PhraseRow {
        code: "gu",
        down: &["નીચે સ્ક્રોલ કરો"],
        up: &["ઉપર સ્ક્રોલ કરો"],
        calculator: &["કેલ્ક્યુલેટર ખોલો"],
        browser: &["બ્રાઉઝર ખોલો"],
        stop: &["થોભો", "અટકો"],
        status: LanguageStatus {
            listening: "સાંભળું છું",
            working: "કામ ચાલુ છે",
            done: "થઈ ગયું",
        },
    },
    PhraseRow {
        code: "ha",
        down: &["Gungura ƙasa", "Gungura kasa"],
        up: &["Gungura sama"],
        calculator: &["Buɗe kalkuleta", "Bude kalkuleta"],
        browser: &["Buɗe burauza"],
        stop: &["Tsaya", "Dakata", "Daina"],
        status: LanguageStatus {
            listening: "Ina sauraro",
            working: "Ana aiki",
            done: "An gama",
        },
    },
    PhraseRow {
        code: "he",
        down: &["גלול למטה"],
        up: &["גלול למעלה"],
        calculator: &["פתח את המחשבון"],
        browser: &["פתח את הדפדפן"],
        stop: &["עצור", "תעצור", "תפסיק"],
        status: LanguageStatus {
            listening: "מקשיב",
            working: "בביצוע",
            done: "בוצע",
        },
    },
    PhraseRow {
        code: "hi",
        down: &["नीचे स्क्रॉल करो", "नीचे स्क्रॉल करें", "नीचे स्क्रोल करो"],
        up: &["ऊपर स्क्रॉल करो", "ऊपर स्क्रॉल करें", "ऊपर स्क्रोल करो"],
        calculator: &["कैलकुलेटर खोलो", "कैलकुलेटर खोलें", "कैलकुलेटर खोल दो"],
        browser: &["ब्राउज़र खोलो", "ब्राउजर खोलो", "ब्राउज़र खोलें"],
        stop: &["रुको", "रुकिए", "रुक जाओ", "स्टॉप"],
        status: LanguageStatus {
            listening: "सुन रहा हूँ",
            working: "काम जारी है",
            done: "हो गया",
        },
    },
    PhraseRow {
        code: "hr",
        down: &["Pomakni se dolje"],
        up: &["Pomakni se gore"],
        calculator: &["Otvori kalkulator"],
        browser: &["Otvori preglednik"],
        stop: &["Stani", "Prestani"],
        status: LanguageStatus {
            listening: "Slušam",
            working: "Radim",
            done: "Gotovo",
        },
    },
    PhraseRow {
        code: "hu",
        down: &["Görgess lefelé", "Görgess le"],
        up: &["Görgess felfelé", "Görgess fel"],
        calculator: &["Nyisd meg a számológépet"],
        browser: &["Nyisd meg a böngészőt"],
        stop: &["Állj", "Állj meg", "Hagyd abba"],
        status: LanguageStatus {
            listening: "Figyelek",
            working: "Dolgozom",
            done: "Kész",
        },
    },
    PhraseRow {
        code: "id",
        down: &["Gulir ke bawah", "Gulir turun"],
        up: &["Gulir ke atas", "Gulir naik"],
        calculator: &["Buka kalkulator"],
        browser: &["Buka peramban", "Buka browser"],
        stop: &["Berhenti"],
        status: LanguageStatus {
            listening: "Mendengarkan",
            working: "Memproses",
            done: "Selesai",
        },
    },
    PhraseRow {
        code: "ig",
        down: &["Pịgharịa gaa na ala"],
        up: &["Pịgharịa gaa n’elu"],
        calculator: &["Mepee kalkuleto"],
        browser: &["Mepee ihe nchọgharị"],
        stop: &["Kwụsị"],
        status: LanguageStatus {
            listening: "Ana m ege ntị",
            working: "Ana arụ ọrụ",
            done: "Emechara",
        },
    },
    PhraseRow {
        code: "it",
        down: &["Scorri in basso", "Scorri verso il basso", "Scorri giù"],
        up: &["Scorri in alto", "Scorri verso l’alto", "Scorri su"],
        calculator: &["Apri la calcolatrice"],
        browser: &["Apri il browser"],
        stop: &["Fermati", "Ferma"],
        status: LanguageStatus {
            listening: "In ascolto",
            working: "In corso",
            done: "Fatto",
        },
    },
    PhraseRow {
        code: "ja",
        down: &["下にスクロール", "下にスクロールして", "下へスクロールして"],
        up: &["上にスクロール", "上にスクロールして", "上へスクロールして"],
        calculator: &["電卓を開いて", "電卓を開く", "電卓を開いてください"],
        browser: &["ブラウザを開いて", "ブラウザーを開いて"],
        stop: &["ストップ", "止まって", "止めて"],
        status: LanguageStatus {
            listening: "聞き取り中",
            working: "処理中",
            done: "完了",
        },
    },
    PhraseRow {
        code: "kk",
        down: &["Төмен айналдыр"],
        up: &["Жоғары айналдыр"],
        calculator: &["Калькуляторды аш"],
        browser: &["Браузерді аш"],
        stop: &["Тоқта"],
        status: LanguageStatus {
            listening: "Тыңдап тұрмын",
            working: "Орындалуда",
            done: "Дайын",
        },
    },
    PhraseRow {
        code: "kn",
        down: &["ಕೆಳಗೆ ಸ್ಕ್ರಾಲ್ ಮಾಡಿ"],
        up: &["ಮೇಲೆ ಸ್ಕ್ರಾಲ್ ಮಾಡಿ"],
        calculator: &["ಕ್ಯಾಲ್ಕುಲೇಟರ್ ತೆರೆಯಿರಿ"],
        browser: &["ಬ್ರೌಸರ್ ತೆರೆಯಿರಿ"],
        stop: &["ನಿಲ್ಲಿಸಿ", "ನಿಲ್ಲಿಸು"],
        status: LanguageStatus {
            listening: "ಕೇಳುತ್ತಿದ್ದೇನೆ",
            working: "ಕೆಲಸ ನಡೆಯುತ್ತಿದೆ",
            done: "ಮುಗಿದಿದೆ",
        },
    },
    PhraseRow {
        code: "ko",
        down: &["아래로 스크롤", "아래로 스크롤해 줘", "아래로 스크롤해줘"],
        up: &["위로 스크롤", "위로 스크롤해 줘", "위로 스크롤해줘"],
        calculator: &["계산기 열어 줘", "계산기 열어줘", "계산기를 열어줘"],
        browser: &["브라우저 열어 줘", "브라우저 열어줘"],
        stop: &["중지", "듣기 중지"],
        status: LanguageStatus {
            listening: "듣는 중",
            working: "작업 중",
            done: "완료",
        },
    },
    PhraseRow {
        code: "lt",
        down: &["Slink žemyn"],
        up: &["Slink aukštyn"],
        calculator: &["Atidaryk skaičiuotuvą"],
        browser: &["Atidaryk naršyklę"],
        stop: &["Sustok", "Stok", "Nustok"],
        status: LanguageStatus {
            listening: "Klausau",
            working: "Vykdoma",
            done: "Atlikta",
        },
    },
    PhraseRow {
        code: "lv",
        down: &["Ritini uz leju"],
        up: &["Ritini uz augšu"],
        calculator: &["Atver kalkulatoru"],
        browser: &["Atver pārlūku"],
        stop: &["Apstājies", "Beidz"],
        status: LanguageStatus {
            listening: "Klausos",
            working: "Strādāju",
            done: "Gatavs",
        },
    },
    PhraseRow {
        code: "mg",
        down: &["Ahodino midina"],
        up: &["Ahodino miakatra"],
        calculator: &["Sokafy ny milina fanaovana kajy"],
        browser: &["Sokafy ny navigateur"],
        stop: &["Mijanona"],
        status: LanguageStatus {
            listening: "Mihaino",
            working: "Miasa",
            done: "Vita",
        },
    },
    PhraseRow {
        code: "ml",
        down: &["താഴേക്ക് സ്ക്രോൾ ചെയ്യൂ"],
        up: &["മുകളിലേക്ക് സ്ക്രോൾ ചെയ്യൂ"],
        calculator: &["കാൽക്കുലേറ്റർ തുറക്കൂ"],
        browser: &["ബ്രൗസർ തുറക്കൂ"],
        stop: &["നിർത്തുക", "നിർത്തൂ"],
        status: LanguageStatus {
            listening: "കേൾക്കുന്നു",
            working: "പ്രവർത്തിക്കുന്നു",
            done: "പൂർത്തിയായി",
        },
    },
    PhraseRow {
        code: "mr",
        down: &["खाली स्क्रोल करा"],
        up: &["वर स्क्रोल करा"],
        calculator: &["कॅल्क्युलेटर उघडा"],
        browser: &["ब्राउझर उघडा"],
        stop: &["थांबा", "थांब"],
        status: LanguageStatus {
            listening: "ऐकत आहे",
            working: "काम चालू आहे",
            done: "पूर्ण झाले",
        },
    },
    PhraseRow {
        code: "ms",
        down: &["Tatal ke bawah"],
        up: &["Tatal ke atas"],
        calculator: &["Buka kalkulator"],
        browser: &["Buka pelayar"],
        stop: &["Berhenti"],
        status: LanguageStatus {
            listening: "Mendengar",
            working: "Memproses",
            done: "Selesai",
        },
    },
    PhraseRow {
        code: "nb",
        down: &["Rull ned", "Bla ned"],
        up: &["Rull opp", "Bla opp"],
        calculator: &["Åpne kalkulatoren"],
        browser: &["Åpne nettleseren"],
        stop: &["Stopp"],
        status: LanguageStatus {
            listening: "Lytter",
            working: "Jobber",
            done: "Ferdig",
        },
    },
    PhraseRow {
        code: "ne",
        down: &["तल स्क्रोल गर्नुहोस्"],
        up: &["माथि स्क्रोल गर्नुहोस्"],
        calculator: &["क्याल्कुलेटर खोल्नुहोस्"],
        browser: &["ब्राउजर खोल्नुहोस्"],
        stop: &["रोक्नुहोस्", "रोकिनुहोस्"],
        status: LanguageStatus {
            listening: "सुन्दै छु",
            working: "काम हुँदै छ",
            done: "पूरा भयो",
        },
    },
    PhraseRow {
        code: "nl",
        down: &["Scroll omlaag", "Scroll naar beneden"],
        up: &["Scroll omhoog", "Scroll naar boven"],
        calculator: &["Open de rekenmachine"],
        browser: &["Open de browser"],
        stop: &["Stop", "Hou op"],
        status: LanguageStatus {
            listening: "Luistert",
            working: "Bezig",
            done: "Klaar",
        },
    },
    PhraseRow {
        code: "pa",
        down: &["ਹੇਠਾਂ ਸਕ੍ਰੋਲ ਕਰੋ"],
        up: &["ਉੱਪਰ ਸਕ੍ਰੋਲ ਕਰੋ"],
        calculator: &["ਕੈਲਕੁਲੇਟਰ ਖੋਲ੍ਹੋ"],
        browser: &["ਬ੍ਰਾਊਜ਼ਰ ਖੋਲ੍ਹੋ"],
        stop: &["ਰੁਕੋ", "ਰੁਕ ਜਾਓ"],
        status: LanguageStatus {
            listening: "ਸੁਣ ਰਿਹਾ ਹਾਂ",
            working: "ਕੰਮ ਜਾਰੀ ਹੈ",
            done: "ਹੋ ਗਿਆ",
        },
    },
    PhraseRow {
        code: "pl",
        down: &["Przewiń w dół", "Przewiń stronę w dół"],
        up: &["Przewiń w górę", "Przewiń stronę w górę"],
        calculator: &["Otwórz kalkulator"],
        browser: &["Otwórz przeglądarkę"],
        stop: &["Zatrzymaj się", "Przestań"],
        status: LanguageStatus {
            listening: "Słucham",
            working: "Pracuję",
            done: "Gotowe",
        },
    },
    PhraseRow {
        code: "pt",
        down: &["Role para baixo", "Rola para baixo", "Desloca para baixo"],
        up: &["Role para cima", "Rola para cima", "Desloca para cima"],
        calculator: &["Abra a calculadora", "Abre a calculadora"],
        browser: &["Abra o navegador", "Abre o navegador"],
        stop: &["Para", "Pare"],
        status: LanguageStatus {
            listening: "A ouvir",
            working: "A processar",
            done: "Concluído",
        },
    },
    PhraseRow {
        code: "pt-BR",
        down: &["Role para baixo", "Rola para baixo"],
        up: &["Role para cima", "Rola para cima"],
        calculator: &["Abra a calculadora", "Abre a calculadora"],
        browser: &["Abra o navegador", "Abre o navegador"],
        stop: &["Para", "Pare"],
        status: LanguageStatus {
            listening: "Ouvindo",
            working: "Processando",
            done: "Pronto",
        },
    },
    PhraseRow {
        code: "ro",
        down: &["Derulează în jos"],
        up: &["Derulează în sus"],
        calculator: &["Deschide calculatorul"],
        browser: &["Deschide browserul"],
        stop: &["Oprește-te", "Stop"],
        status: LanguageStatus {
            listening: "Ascult",
            working: "Lucrez",
            done: "Gata",
        },
    },
    PhraseRow {
        code: "ru",
        down: &["Прокрути вниз", "Прокрути страницу вниз", "Листай вниз"],
        up: &["Прокрути вверх", "Прокрути страницу вверх", "Листай вверх"],
        calculator: &["Открой калькулятор"],
        browser: &["Открой браузер"],
        stop: &["Стоп", "Остановись"],
        status: LanguageStatus {
            listening: "Слушаю",
            working: "Выполняю",
            done: "Готово",
        },
    },
    PhraseRow {
        code: "sk",
        down: &["Posuň stránku nadol"],
        up: &["Posuň stránku nahor"],
        calculator: &["Otvor kalkulačku"],
        browser: &["Otvor prehliadač"],
        stop: &["Zastav", "Prestaň"],
        status: LanguageStatus {
            listening: "Počúvam",
            working: "Pracujem",
            done: "Hotovo",
        },
    },
    PhraseRow {
        code: "sl",
        down: &["Pomakni se navzdol"],
        up: &["Pomakni se navzgor"],
        calculator: &["Odpri kalkulator"],
        browser: &["Odpri brskalnik"],
        stop: &["Ustavi se", "Nehaj"],
        status: LanguageStatus {
            listening: "Poslušam",
            working: "Delam",
            done: "Končano",
        },
    },
    PhraseRow {
        code: "so",
        down: &["Hoos u rog"],
        up: &["Kor u rog"],
        calculator: &["Fur xisaabiyaha"],
        browser: &["Fur biraawsarka"],
        stop: &["Jooji", "Joogso"],
        status: LanguageStatus {
            listening: "Waan dhegeysanayaa",
            working: "Waa socotaa",
            done: "Waa la dhammeeyay",
        },
    },
    PhraseRow {
        code: "sr",
        down: &["Помери се надоле"],
        up: &["Помери се нагоре"],
        calculator: &["Отвори калкулатор"],
        browser: &["Отвори прегледач"],
        stop: &["Стани", "Престани"],
        status: LanguageStatus {
            listening: "Слушам",
            working: "Радим",
            done: "Готово",
        },
    },
    PhraseRow {
        code: "sr-Latn",
        down: &["Pomeri se nadole"],
        up: &["Pomeri se nagore"],
        calculator: &["Otvori kalkulator"],
        browser: &["Otvori pregledač"],
        stop: &["Stani", "Prestani"],
        status: LanguageStatus {
            listening: "Slušam",
            working: "Radim",
            done: "Gotovo",
        },
    },
    PhraseRow {
        code: "sv",
        down: &["Rulla nedåt", "Skrolla ner"],
        up: &["Rulla uppåt", "Skrolla upp"],
        calculator: &["Öppna miniräknaren"],
        browser: &["Öppna webbläsaren"],
        stop: &["Stopp"],
        status: LanguageStatus {
            listening: "Lyssnar",
            working: "Arbetar",
            done: "Klart",
        },
    },
    PhraseRow {
        code: "sw",
        down: &["Sogeza chini", "Sogeza ukurasa chini"],
        up: &["Sogeza juu", "Sogeza ukurasa juu"],
        calculator: &["Fungua kikokotoo"],
        browser: &["Fungua kivinjari"],
        stop: &["Simama"],
        status: LanguageStatus {
            listening: "Ninasikiliza",
            working: "Ninafanya kazi",
            done: "Imekamilika",
        },
    },
    PhraseRow {
        code: "ta",
        down: &["கீழே உருட்டு", "கீழே ஸ்க்ரோல் செய்"],
        up: &["மேலே உருட்டு", "மேலே ஸ்க்ரோல் செய்"],
        calculator: &["கணிப்பானைத் திற"],
        browser: &["உலாவியைத் திற"],
        stop: &["நிறுத்து", "நிறுத்துங்கள்", "நில்"],
        status: LanguageStatus {
            listening: "கேட்கிறேன்",
            working: "செயல்படுகிறது",
            done: "முடிந்தது",
        },
    },
    PhraseRow {
        code: "te",
        down: &["కిందికి స్క్రోల్ చేయి"],
        up: &["పైకి స్క్రోల్ చేయి"],
        calculator: &["కాలిక్యులేటర్ తెరువు"],
        browser: &["బ్రౌజర్ తెరువు"],
        stop: &["ఆపు", "ఆపండి", "ఆగు", "ఆగండి"],
        status: LanguageStatus {
            listening: "వింటున్నాను",
            working: "పని జరుగుతోంది",
            done: "పూర్తయింది",
        },
    },
    PhraseRow {
        code: "th",
        down: &["เลื่อนลง", "เลื่อนหน้าลง"],
        up: &["เลื่อนขึ้น", "เลื่อนหน้าขึ้น"],
        calculator: &["เปิดเครื่องคิดเลข"],
        browser: &["เปิดเบราว์เซอร์"],
        stop: &["หยุด"],
        status: LanguageStatus {
            listening: "กำลังฟัง",
            working: "กำลังทำงาน",
            done: "เสร็จแล้ว",
        },
    },
    PhraseRow {
        code: "tr",
        down: &["Aşağı kaydır", "Aşağıya kaydır"],
        up: &["Yukarı kaydır", "Yukarıya kaydır"],
        calculator: &["Hesap makinesini aç"],
        browser: &["Tarayıcıyı aç"],
        stop: &["Dur"],
        status: LanguageStatus {
            listening: "Dinliyor",
            working: "Çalışıyor",
            done: "Tamamlandı",
        },
    },
    PhraseRow {
        code: "uk",
        down: &["Прокрути вниз", "Прокрути сторінку вниз"],
        up: &["Прокрути вгору", "Прокрути сторінку вгору"],
        calculator: &["Відкрий калькулятор"],
        browser: &["Відкрий браузер"],
        stop: &["Стоп", "Зупинись"],
        status: LanguageStatus {
            listening: "Слухаю",
            working: "Виконую",
            done: "Готово",
        },
    },
    PhraseRow {
        code: "ur",
        down: &["نیچے اسکرول کرو", "نیچے سکرول کریں"],
        up: &["اوپر اسکرول کرو", "اوپر سکرول کریں"],
        calculator: &["کیلکولیٹر کھولو"],
        browser: &["براؤزر کھولو"],
        stop: &["رکو", "رک جاؤ"],
        status: LanguageStatus {
            listening: "سن رہا ہوں",
            working: "کام جاری ہے",
            done: "مکمل",
        },
    },
    PhraseRow {
        code: "uz",
        down: &["Pastga aylantir"],
        up: &["Yuqoriga aylantir"],
        calculator: &["Kalkulyatorni och"],
        browser: &["Brauzerni och"],
        stop: &["Toʻxta", "To‘xta", "To'xta"],
        status: LanguageStatus {
            listening: "Tinglayapman",
            working: "Bajarilmoqda",
            done: "Tayyor",
        },
    },
    PhraseRow {
        code: "vi",
        down: &["Cuộn xuống", "Cuộn trang xuống"],
        up: &["Cuộn lên", "Cuộn trang lên"],
        calculator: &["Mở máy tính"],
        browser: &["Mở trình duyệt"],
        stop: &["Dừng lại"],
        status: LanguageStatus {
            listening: "Đang nghe",
            working: "Đang xử lý",
            done: "Xong",
        },
    },
    PhraseRow {
        code: "xh",
        down: &["Skrolela ezantsi"],
        up: &["Skrolela phezulu"],
        calculator: &["Vula isixhobo sokubala"],
        browser: &["Vula ibhrawuza"],
        stop: &["Yima", "Misa"],
        status: LanguageStatus {
            listening: "Ndimamele",
            working: "Kuyasetyenzwa",
            done: "Kugqityiwe",
        },
    },
    PhraseRow {
        code: "yo",
        down: &["Yi lọ sí ìsàlẹ̀", "Yi lọ si isalẹ"],
        up: &["Yi lọ sí òkè", "Yi lọ si oke"],
        calculator: &["Ṣí ẹ̀rọ ìṣirò"],
        browser: &["Ṣí aṣàwákiri"],
        stop: &["Dúró", "Duro nbẹ"],
        status: LanguageStatus {
            listening: "Mo ń gbọ́",
            working: "Mo ń ṣiṣẹ́",
            done: "Ó ti parí",
        },
    },
    PhraseRow {
        code: "yue",
        down: &["向下碌", "碌落去"],
        up: &["向上碌", "碌上去"],
        calculator: &["打開計數機", "開計數機"],
        browser: &["打開瀏覽器"],
        stop: &["停", "停低"],
        status: LanguageStatus {
            listening: "聆聽中",
            working: "處理中",
            done: "完成",
        },
    },
    PhraseRow {
        code: "zh",
        down: &[
            "向下滚动",
            "往下滚动",
            "往下滚",
            "下滑",
            "往下滑",
            "向下滾動",
            "往下滾動",
        ],
        up: &[
            "向上滚动",
            "往上滚动",
            "往上滚",
            "上滑",
            "往上滑",
            "向上滾動",
            "往上滾動",
        ],
        calculator: &["打开计算器", "打開計算器", "打開計算機"],
        browser: &["打开浏览器", "打開瀏覽器"],
        stop: &["停止", "停止聆听"],
        status: LanguageStatus {
            listening: "正在聆听",
            working: "正在处理",
            done: "完成",
        },
    },
    PhraseRow {
        code: "zh-Hant",
        down: &["向下捲動", "向下滾動", "往下捲動"],
        up: &["向上捲動", "向上滾動", "往上捲動"],
        calculator: &["打開計算機", "打開計算器", "開啟計算機", "打开计算器"],
        browser: &["打開瀏覽器", "開啟瀏覽器"],
        stop: &["停止", "停止聆聽"],
        status: LanguageStatus {
            listening: "正在聆聽",
            working: "正在處理",
            done: "完成",
        },
    },
    PhraseRow {
        code: "zu",
        down: &["Skrolela phansi"],
        up: &["Skrolela phezulu"],
        calculator: &["Vula isibali"],
        browser: &["Vula isiphequluli"],
        stop: &["Yima"],
        status: LanguageStatus {
            listening: "Ngilalele",
            working: "Kuyasetshenzwa",
            done: "Kuqediwe",
        },
    },
];

fn whisper_code_set() -> &'static HashSet<&'static str> {
    static SET: OnceLock<HashSet<&'static str>> = OnceLock::new();
    SET.get_or_init(|| WHISPER_CODES.iter().copied().collect())
}

fn supported_code_set() -> &'static HashSet<&'static str> {
    static SET: OnceLock<HashSet<&'static str>> = OnceLock::new();
    SET.get_or_init(|| {
        let mut set: HashSet<&'static str> = WHISPER_CODES
            .iter()
            .chain(OTHER_CODES.iter())
            .copied()
            .collect();
        for code in EXCLUDED_SUPPORTED_CODES {
            set.remove(code);
        }
        set
    })
}

fn phrase_map() -> &'static HashMap<&'static str, &'static PhraseRow> {
    static MAP: OnceLock<HashMap<&'static str, &'static PhraseRow>> = OnceLock::new();
    MAP.get_or_init(|| PHRASES.iter().map(|row| (row.code, row)).collect())
}

fn stop_set() -> &'static HashSet<String> {
    static SET: OnceLock<HashSet<String>> = OnceLock::new();
    SET.get_or_init(|| {
        let mut set = HashSet::with_capacity(160);
        for row in PHRASES {
            for phrase in row.stop {
                set.insert(normalize_stop_text(phrase));
            }
        }
        set
    })
}

fn shortcut_map() -> &'static HashMap<String, ShortcutEntry> {
    static MAP: OnceLock<HashMap<String, ShortcutEntry>> = OnceLock::new();
    MAP.get_or_init(|| {
        let mut map: HashMap<String, ShortcutEntry> = HashMap::with_capacity(512);
        for row in PHRASES {
            let lang = shortcut_language(row.code);
            let groups = [
                (QuickCommandKind::Up, row.up),
                (QuickCommandKind::Down, row.down),
                (QuickCommandKind::Calculator, row.calculator),
                (QuickCommandKind::Browser, row.browser),
            ];
            for (command, texts) in groups {
                for text in texts {
                    let key = normalize_command_text(text);
                    let entry = map.entry(key).or_insert_with(|| ShortcutEntry {
                        command,
                        languages: HashSet::new(),
                    });
                    debug_assert_eq!(
                        entry.command, command,
                        "conflicting shortcut phrase: {text}"
                    );
                    if let Some(code) = lang {
                        entry.languages.insert(code);
                    }
                }
            }
        }
        map
    })
}

/// Normalizes a Freefall language code to a bare lowercase ISO 639-1/639-2 code.
///
/// Examples: `"es"`, `"ES"`, `"pt-BR"`, `"pt_BR"` -> `"es"`, `"es"`, `"pt"`, `"pt"`.
/// `None`, `""`, `"auto"`, and `"detect"` -> `""`.
pub fn normalize_language(code: Option<&str>) -> Result<String, LanguageError> {
    let trimmed = code.unwrap_or("").trim();
    if trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("auto")
        || trimmed.eq_ignore_ascii_case("detect")
    {
        return Ok(String::new());
    }
    let base = trimmed.split(['-', '_']).next().unwrap_or("");
    let valid_len = (2..=3).contains(&base.len());
    let valid_chars = base.bytes().all(|b| b.is_ascii_alphabetic());
    if !valid_len || !valid_chars {
        return Err(LanguageError::UnknownLanguage(
            code.unwrap_or("").to_string(),
        ));
    }
    Ok(base.to_ascii_lowercase())
}

/// Returns the English name for a Freefall ISO 639-1 code, falling back to the
/// normalized code itself (matching `language_name` in `languages.py`).
pub fn freefall_language_name(code: Option<&str>) -> Result<String, LanguageError> {
    let base = normalize_language(code)?;
    for (id, name) in FREEFALL_LANGUAGES {
        if *id == base {
            return Ok((*name).to_string());
        }
    }
    Ok(base)
}

/// Returns `true` if `value` is in the closed list of supported language codes.
pub fn is_supported_language(value: &str) -> bool {
    supported_code_set().contains(value)
}

/// Returns `value` if it is a supported language code, otherwise `"auto"`.
pub fn language_code(value: &str) -> &str {
    if is_supported_language(value) {
        value
    } else {
        "auto"
    }
}

/// Resolves the Whisper vocabulary token for `value`.
///
/// Returns:
/// - `Some("auto")` when `value` is `"auto"` or unsupported
/// - `Some(token)` when `value` maps to a Whisper-supported token (via `ALIASES`)
/// - `None` when `value` is supported for text/native audio models only
pub fn whisper_language(value: &str) -> Option<&'static str> {
    let id = language_code(value);
    if id == "auto" {
        return Some("auto");
    }
    let base = id.split('-').next().unwrap_or(id);
    let token = ALIASES
        .iter()
        .find_map(|(alias, target)| (*alias == base).then_some(*target))
        .unwrap_or(base);
    whisper_code_set().get(token).copied()
}

fn display_name_map() -> &'static HashMap<&'static str, &'static str> {
    static MAP: OnceLock<HashMap<&'static str, &'static str>> = OnceLock::new();
    MAP.get_or_init(|| {
        let mut map = HashMap::with_capacity(CATALOG_META.len() + WRITING_SYSTEMS.len());
        for entry in CATALOG_META {
            map.insert(entry.id, entry.label);
        }
        for &(id, name) in WRITING_SYSTEMS {
            map.insert(id, name);
        }
        map
    })
}

/// Returns the English display name for a language code, checking script overrides
/// and the embedded catalog metadata before falling back to `code`.
pub fn language_display_name(code: &str) -> &str {
    display_name_map().get(code).copied().unwrap_or(code)
}

/// Builds the planner / assistant language instruction string matching
/// `languageInstructions(value)` in `opensky/app/languages.js`.
pub fn language_instructions(value: &str) -> String {
    const SUFFIX: &str = " Honor explicit language requests. Preserve literal text, names and UI labels. Keep tool names, parameters, app IDs and shortcut keys unchanged.";
    let id = language_code(value);
    if id == "auto" {
        concat!(
            "Reply in the language of the latest spoken or typed request, regardless of the screen language.",
            " Honor explicit language requests. Preserve literal text, names and UI labels. Keep tool names, parameters, app IDs and shortcut keys unchanged."
        )
        .to_string()
    } else {
        let name = language_display_name(id);
        format!("Expect spoken and typed requests in {name} and reply in {name}.{SUFFIX}")
    }
}

/// Resolves the UI phrasebook ID for a supported language code.
pub fn phrase_id(id: &str) -> Option<&'static str> {
    if let Some(row) = phrase_map().get(id) {
        return Some(row.code);
    }
    match id {
        "zh-Hans" => Some("zh"),
        "pt-PT" => Some("pt"),
        _ => None,
    }
}

/// Resolves the shortcut phrasebook language ID. Whisper uses `zh` for both
/// Chinese scripts, so exact shortcuts are shared while UI wording stays distinct.
pub fn shortcut_language(id: &str) -> Option<&'static str> {
    if id == "zh-Hant" {
        Some("zh")
    } else {
        phrase_id(id)
    }
}

/// Returns the embedded phrasebook row for `id`, if available.
pub fn phrase_row(id: &str) -> Option<&'static PhraseRow> {
    let pid = phrase_id(id)?;
    phrase_map().get(pid).copied()
}

/// Strips trailing multilingual sentence punctuation (`。.!！?？؟۔।።`).
pub fn without_trailing_punctuation(text: &str) -> &str {
    text.trim_end_matches(is_trailing_punctuation)
}

fn is_trailing_punctuation(ch: char) -> bool {
    matches!(
        ch,
        '。' | '.' | '!' | '！' | '?' | '？' | '؟' | '۔' | '।' | '።'
    )
}

/// Collapses runs of Unicode whitespace to a single ASCII space, strips trailing
/// sentence punctuation, and trims leading/trailing whitespace.
pub fn sentence(text: &str) -> String {
    let text = text.trim();
    let mut collapsed = String::with_capacity(text.len());
    let mut in_ws = false;
    for ch in text.chars() {
        if ch.is_whitespace() {
            if !in_ws {
                collapsed.push(' ');
                in_ws = true;
            }
        } else {
            collapsed.push(ch);
            in_ws = false;
        }
    }
    let end = without_trailing_punctuation(&collapsed).trim_end().len();
    collapsed.truncate(end);
    collapsed
}

/// Lightweight NFC composition for common NFD Latin/combining pairs so pure-Rust
/// matching handles decomposed accents without an external Unicode table crate.
fn compose_common_nfc(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(ch) = chars.next() {
        if let Some(&comb) = chars.peek()
            && let Some(composed) = compose_pair(ch, comb)
        {
            out.push(composed);
            chars.next();
            continue;
        }
        out.push(ch);
    }
    out
}

fn compose_pair(base: char, comb: char) -> Option<char> {
    let out = match (base, comb) {
        ('a', '\u{0300}') => 'à',
        ('A', '\u{0300}') => 'À',
        ('a', '\u{0301}') => 'á',
        ('A', '\u{0301}') => 'Á',
        ('a', '\u{0302}') => 'â',
        ('A', '\u{0302}') => 'Â',
        ('a', '\u{0303}') => 'ã',
        ('A', '\u{0303}') => 'Ã',
        ('a', '\u{0308}') => 'ä',
        ('A', '\u{0308}') => 'Ä',
        ('a', '\u{030A}') => 'å',
        ('A', '\u{030A}') => 'Å',
        ('c', '\u{0301}') => 'ć',
        ('C', '\u{0301}') => 'Ć',
        ('c', '\u{030C}') => 'č',
        ('C', '\u{030C}') => 'Č',
        ('c', '\u{0327}') => 'ç',
        ('C', '\u{0327}') => 'Ç',
        ('e', '\u{0300}') => 'è',
        ('E', '\u{0300}') => 'È',
        ('e', '\u{0301}') => 'é',
        ('E', '\u{0301}') => 'É',
        ('e', '\u{0302}') => 'ê',
        ('E', '\u{0302}') => 'Ê',
        ('e', '\u{0308}') => 'ë',
        ('E', '\u{0308}') => 'Ë',
        ('e', '\u{030C}') => 'ě',
        ('E', '\u{030C}') => 'Ě',
        ('g', '\u{0306}') => 'ğ',
        ('G', '\u{0306}') => 'Ğ',
        ('i', '\u{0300}') => 'ì',
        ('I', '\u{0300}') => 'Ì',
        ('i', '\u{0301}') => 'í',
        ('I', '\u{0301}') => 'Í',
        ('i', '\u{0302}') => 'î',
        ('I', '\u{0302}') => 'Î',
        ('i', '\u{0308}') => 'ï',
        ('I', '\u{0308}') => 'Ï',
        ('n', '\u{0301}') => 'ń',
        ('N', '\u{0301}') => 'Ń',
        ('n', '\u{0303}') => 'ñ',
        ('N', '\u{0303}') => 'Ñ',
        ('o', '\u{0300}') => 'ò',
        ('O', '\u{0300}') => 'Ò',
        ('o', '\u{0301}') => 'ó',
        ('O', '\u{0301}') => 'Ó',
        ('o', '\u{0302}') => 'ô',
        ('O', '\u{0302}') => 'Ô',
        ('o', '\u{0303}') => 'õ',
        ('O', '\u{0303}') => 'Õ',
        ('o', '\u{0308}') => 'ö',
        ('O', '\u{0308}') => 'Ö',
        ('o', '\u{030B}') => 'ő',
        ('O', '\u{030B}') => 'Ő',
        ('r', '\u{030C}') => 'ř',
        ('R', '\u{030C}') => 'Ř',
        ('s', '\u{0301}') => 'ś',
        ('S', '\u{0301}') => 'Ś',
        ('s', '\u{030C}') => 'š',
        ('S', '\u{030C}') => 'Š',
        ('s', '\u{0326}') => 'ș',
        ('S', '\u{0326}') => 'Ș',
        ('s', '\u{0327}') => 'ş',
        ('S', '\u{0327}') => 'Ş',
        ('t', '\u{0326}') => 'ț',
        ('T', '\u{0326}') => 'Ț',
        ('u', '\u{0300}') => 'ù',
        ('U', '\u{0300}') => 'Ù',
        ('u', '\u{0301}') => 'ú',
        ('U', '\u{0301}') => 'Ú',
        ('u', '\u{0302}') => 'û',
        ('U', '\u{0302}') => 'Û',
        ('u', '\u{0308}') => 'ü',
        ('U', '\u{0308}') => 'Ü',
        ('u', '\u{030B}') => 'ű',
        ('U', '\u{030B}') => 'Ű',
        ('u', '\u{030C}') => 'ů',
        ('U', '\u{030C}') => 'Ů',
        ('y', '\u{0301}') => 'ý',
        ('Y', '\u{0301}') => 'Ý',
        ('z', '\u{0301}') => 'ź',
        ('Z', '\u{0301}') => 'Ź',
        ('z', '\u{0307}') => 'ż',
        ('Z', '\u{0307}') => 'Ż',
        ('z', '\u{030C}') => 'ž',
        ('Z', '\u{030C}') => 'Ž',
        _ => return None,
    };
    Some(out)
}

fn is_arabic_diacritic_or_tatweel(ch: char) -> bool {
    matches!(ch, '\u{064B}'..='\u{0652}' | '\u{0640}')
}

fn normalize_text_fused(text: &str, strip_arabic: bool) -> String {
    let text = text.trim();
    if text.is_empty() {
        return String::new();
    }
    if text.contains('Σ') {
        let composed = compose_common_nfc(text);
        let lowered = composed.to_lowercase();
        let mut out = String::with_capacity(lowered.len());
        let mut in_ws = false;
        for ch in lowered.chars() {
            if strip_arabic && is_arabic_diacritic_or_tatweel(ch) {
                continue;
            }
            let ch = if ch == '’' { '\'' } else { ch };
            if ch.is_whitespace() {
                if !out.is_empty() && !in_ws {
                    out.push(' ');
                    in_ws = true;
                }
            } else {
                out.push(ch);
                in_ws = false;
            }
        }
        let end = without_trailing_punctuation(out.trim_end())
            .trim_end()
            .len();
        out.truncate(end);
        return out;
    }

    let mut out = String::with_capacity(text.len());
    let mut in_ws = false;
    let mut chars = text.chars().peekable();
    while let Some(mut ch) = chars.next() {
        if let Some(&comb) = chars.peek()
            && let Some(composed) = compose_pair(ch, comb)
        {
            ch = composed;
            chars.next();
        }
        if strip_arabic && is_arabic_diacritic_or_tatweel(ch) {
            continue;
        }
        if ch.is_ascii() {
            let lower = ch.to_ascii_lowercase();
            if lower.is_whitespace() {
                if !out.is_empty() && !in_ws {
                    out.push(' ');
                    in_ws = true;
                }
            } else {
                out.push(lower);
                in_ws = false;
            }
        } else {
            let mapped = if ch == '’' { '\'' } else { ch };
            for lc in mapped.to_lowercase() {
                if lc.is_whitespace() {
                    if !out.is_empty() && !in_ws {
                        out.push(' ');
                        in_ws = true;
                    }
                } else {
                    out.push(lc);
                    in_ws = false;
                }
            }
        }
    }
    let end = without_trailing_punctuation(out.trim_end())
        .trim_end()
        .len();
    out.truncate(end);
    out
}

/// Normalizes a quick-command transcript: lightweight NFC composition,
/// lowercasing, curly-apostrophe folding, Arabic harakat/tatweel removal,
/// whitespace collapsing, and trailing punctuation stripping.
pub fn normalize_command_text(text: &str) -> String {
    normalize_text_fused(text, true)
}

/// Normalizes a stop-command transcript: lightweight NFC composition,
/// lowercasing, curly-apostrophe folding, optional leading inverted exclamation
/// mark removal, whitespace collapsing, and trailing punctuation stripping.
///
/// Preserves every character inside the words (including Arabic diacritics),
/// matching `stopText` in `opensky/app/languages.js`.
pub fn normalize_stop_text(text: &str) -> String {
    let trimmed = text.trim_start();
    let without_bang = trimmed.strip_prefix('¡').unwrap_or(trimmed);
    normalize_text_fused(without_bang, false)
}

/// Returns `true` if `text` matches an exact spoken stop command in any
/// supported phrasebook language, regardless of which language is selected.
pub fn spoken_stop(text: &str) -> bool {
    stop_set().contains(&normalize_stop_text(text))
}

/// Matches `text` against exact quick-command shortcuts (`up`, `down`,
/// `calculator`, `browser`) scoped to `language` (plus English and all
/// phrasebook languages when `language` is `"auto"`).
///
/// Never fuzzy-matches a transcript or treats a fragment of a request as an action.
pub fn quick_command(text: &str, language: &str) -> Option<QuickCommand> {
    let key = normalize_command_text(text);
    let hit = shortcut_map().get(&key)?;
    let id = language_code(language);
    if id != "auto" {
        let lang = shortcut_language(id);
        let matches_selected = lang.is_some_and(|code| hit.languages.contains(code));
        let matches_english = hit.languages.contains("en");
        if !matches_selected && !matches_english {
            return None;
        }
    }
    let command = match hit.command {
        QuickCommandKind::Up => QuickCommand::Scroll {
            dy: -QUICK_SCROLL_DY,
        },
        QuickCommandKind::Down => QuickCommand::Scroll {
            dy: QUICK_SCROLL_DY,
        },
        QuickCommandKind::Calculator => QuickCommand::Open { text: "calculator" },
        QuickCommandKind::Browser => QuickCommand::Open { text: "browser" },
    };
    Some(command)
}

/// Returns the sorted catalog of all 185 supported languages with English labels,
/// native names, Whisper support flags, example shortcuts, and status strings.
pub fn language_catalog() -> &'static [LanguageCatalogEntry] {
    static CATALOG: OnceLock<Vec<LanguageCatalogEntry>> = OnceLock::new();
    CATALOG.get_or_init(|| {
        CATALOG_META
            .iter()
            .map(|meta| {
                let row = phrase_row(meta.id);
                let examples = row.and_then(|r| {
                    Some([
                        *r.down.first()?,
                        *r.up.first()?,
                        *r.calculator.first()?,
                        *r.browser.first()?,
                    ])
                });
                let status = row.map(|r| r.status);
                LanguageCatalogEntry {
                    id: meta.id,
                    label: meta.label,
                    native: meta.native,
                    whisper: meta.whisper,
                    examples,
                    status,
                }
            })
            .collect()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn freefall_normalize_and_names() {
        assert_eq!(normalize_language(None).unwrap(), "");
        assert_eq!(normalize_language(Some("")).unwrap(), "");
        assert_eq!(normalize_language(Some("  AUTO ")).unwrap(), "");
        assert_eq!(normalize_language(Some("detect")).unwrap(), "");
        assert_eq!(normalize_language(Some("es")).unwrap(), "es");
        assert_eq!(normalize_language(Some("ES")).unwrap(), "es");
        assert_eq!(normalize_language(Some("pt-BR")).unwrap(), "pt");
        assert_eq!(normalize_language(Some("pt_BR")).unwrap(), "pt");
        assert_eq!(normalize_language(Some("fil")).unwrap(), "fil");

        assert!(matches!(
            normalize_language(Some("e")),
            Err(LanguageError::UnknownLanguage(_))
        ));
        assert!(matches!(
            normalize_language(Some("english")),
            Err(LanguageError::UnknownLanguage(_))
        ));
        assert!(matches!(
            normalize_language(Some("12")),
            Err(LanguageError::UnknownLanguage(_))
        ));

        assert_eq!(freefall_language_name(Some("pt-BR")).unwrap(), "Portuguese");
        assert_eq!(freefall_language_name(Some("uk")).unwrap(), "Ukrainian");
        assert_eq!(freefall_language_name(Some("sv")).unwrap(), "sv");
        assert_eq!(freefall_language_name(Some("auto")).unwrap(), "");
    }

    #[test]
    fn closed_lists_and_aliases_match_opensky() {
        assert_eq!(WHISPER_CODES.len(), 99);
        assert_eq!(OTHER_CODES.len(), 89);
        assert_eq!(supported_code_set().len(), 185);
        assert_eq!(PHRASES.len(), 67);

        for excluded in ["tl", "jw", "no"] {
            assert!(!is_supported_language(excluded));
            assert_eq!(language_code(excluded), "auto");
        }
        assert_eq!(whisper_language("fil"), Some("tl"));
        assert_eq!(whisper_language("jv"), Some("jw"));
        assert_eq!(whisper_language("nb"), Some("no"));
        assert_eq!(whisper_language("zh-Hans"), Some("zh"));
        assert_eq!(whisper_language("zh-Hant"), Some("zh"));
        assert_eq!(whisper_language("pt-BR"), Some("pt"));
        assert_eq!(whisper_language("pt-PT"), Some("pt"));
        assert_eq!(whisper_language("auto"), Some("auto"));
        assert_eq!(whisper_language("not-a-lang"), Some("auto"));
        assert_eq!(whisper_language("yue"), None);
        assert_eq!(whisper_language("xh"), None);
        assert_eq!(whisper_language("zu"), None);
    }

    #[test]
    fn language_instructions_match_exact_wording() {
        let auto = language_instructions("auto");
        assert!(auto.starts_with(
            "Reply in the language of the latest spoken or typed request, regardless of the screen language."
        ));
        assert!(auto.contains("Keep tool names, parameters, app IDs and shortcut keys unchanged."));

        let zh_hant = language_instructions("zh-Hant");
        assert!(zh_hant.starts_with(
            "Expect spoken and typed requests in Traditional Chinese and reply in Traditional Chinese."
        ));
        let invalid = language_instructions("xx-INVALID");
        assert_eq!(invalid, auto);
    }

    #[test]
    fn phrase_and_shortcut_language_resolution() {
        assert_eq!(phrase_id("zh-Hans"), Some("zh"));
        assert_eq!(phrase_id("zh-Hant"), Some("zh-Hant"));
        assert_eq!(phrase_id("pt-PT"), Some("pt"));
        assert_eq!(phrase_id("pt-BR"), Some("pt-BR"));
        assert_eq!(phrase_id("yue"), Some("yue"));
        assert_eq!(phrase_id("ab"), None);

        assert_eq!(shortcut_language("zh-Hant"), Some("zh"));
        assert_eq!(shortcut_language("zh-Hans"), Some("zh"));
        assert_eq!(shortcut_language("pt-PT"), Some("pt"));
        assert_eq!(shortcut_language("ab"), None);
    }

    #[test]
    fn trailing_punctuation_and_sentence_normalization() {
        assert_eq!(without_trailing_punctuation("Stop!!!"), "Stop");
        assert_eq!(without_trailing_punctuation("停止。！？"), "停止");
        assert_eq!(without_trailing_punctuation("توقف؟"), "توقف");
        assert_eq!(without_trailing_punctuation("ቁም።"), "ቁም");
        assert_eq!(without_trailing_punctuation("hello।"), "hello");
        assert_eq!(sentence("  Scroll   down!!  "), "Scroll down");
        assert_eq!(sentence("  ¡Para!  "), "¡Para");
    }

    #[test]
    fn spoken_stop_multilingual_exact_only() {
        assert!(spoken_stop("stop"));
        assert!(spoken_stop("  STOP listening!! "));
        assert!(spoken_stop("¡Para!"));
        assert!(spoken_stop("  ¡Detente."));
        assert!(spoken_stop("Atura’t"));
        assert!(spoken_stop("Atura't"));
        assert!(spoken_stop("停止。"));
        assert!(spoken_stop("停止聆聽！"));
        assert!(spoken_stop("توقف؟"));
        assert!(spoken_stop("Стоп!"));
        assert!(spoken_stop("रुको।"));
        assert!(spoken_stop("ストップ"));
        assert!(spoken_stop("Arrêtez"));
        assert!(spoken_stop("To'xta"));
        assert!(spoken_stop("ቁም።"));
        assert!(!spoken_stop("নিচে স্ক্রল করো"));

        // Fragments / extra words must NOT match
        assert!(!spoken_stop("please stop"));
        assert!(!spoken_stop("stop right now"));
        assert!(!spoken_stop("don't stop"));
        assert!(!spoken_stop(""));

        // Arabic diacritics preserved in stop_text (not stripped)
        assert!(!spoken_stop("تَوَقَّف"));
    }

    #[test]
    fn quick_commands_exact_and_language_scoped() {
        assert_eq!(
            quick_command("Scroll down.", "en"),
            Some(QuickCommand::Scroll { dy: 600 })
        );
        assert_eq!(
            quick_command("  SCROLL   UP!! ", "en"),
            Some(QuickCommand::Scroll { dy: -600 })
        );
        assert_eq!(
            quick_command("open calculator", "en"),
            Some(QuickCommand::Open { text: "calculator" })
        );
        assert_eq!(
            quick_command("open browser", "fr"),
            Some(QuickCommand::Open { text: "browser" })
        );

        // Non-English shortcuts match in their language and in auto
        assert_eq!(
            quick_command("Défile vers le bas", "fr"),
            Some(QuickCommand::Scroll { dy: 600 })
        );
        assert_eq!(
            quick_command("Défile vers le bas", "auto"),
            Some(QuickCommand::Scroll { dy: 600 })
        );
        // Should NOT match when a different non-English language is selected
        assert_eq!(quick_command("Défile vers le bas", "es"), None);

        // zh-Hant shares shortcuts with zh
        assert_eq!(
            quick_command("向下滚动", "zh-Hant"),
            Some(QuickCommand::Scroll { dy: 600 })
        );
        assert_eq!(
            quick_command("打開瀏覽器", "zh-Hans"),
            Some(QuickCommand::Open { text: "browser" })
        );

        // Arabic harakat stripped in command normalization
        assert_eq!(
            quick_command("اِفْتَحِ الْمُتَصَفِّحَ", "ar"),
            Some(QuickCommand::Open { text: "browser" })
        );

        // NFD composed accented Latin command
        assert_eq!(
            quick_command("De\u{0301}file vers le bas", "fr"),
            Some(QuickCommand::Scroll { dy: 600 })
        );

        // Curly apostrophe folding
        assert_eq!(
            quick_command("Desplaça't cap avall", "ca"),
            Some(QuickCommand::Scroll { dy: 600 })
        );
        assert_eq!(
            quick_command("Desplaça’t cap avall", "ca"),
            Some(QuickCommand::Scroll { dy: 600 })
        );

        // No fuzzy matching or substring triggers
        assert_eq!(quick_command("please scroll down", "en"), None);
        assert_eq!(quick_command("scroll down a bit", "en"), None);
        assert_eq!(quick_command("open calculator please", "en"), None);
    }

    #[test]
    fn shortcut_table_builds_without_conflicts() {
        let map = shortcut_map();
        assert!(map.len() > 350);
        let stops = stop_set();
        assert!(stops.len() > 100);
    }

    #[test]
    fn language_catalog_contains_all_supported_entries() {
        let catalog = language_catalog();
        assert_eq!(catalog.len(), 185);
        assert_eq!(catalog[0].id, "ab");
        assert_eq!(catalog[0].label, "Abkhazian");
        assert!(!catalog[0].whisper);
        assert!(catalog[0].examples.is_none());

        let en = catalog.iter().find(|e| e.id == "en").unwrap();
        assert_eq!(en.label, "English");
        assert_eq!(en.native, "English");
        assert!(en.whisper);
        assert_eq!(
            en.examples,
            Some([
                "Scroll down",
                "Scroll up",
                "Open calculator",
                "Open browser"
            ])
        );
        assert_eq!(
            en.status,
            Some(LanguageStatus {
                listening: "Listening",
                working: "Working",
                done: "Done",
            })
        );

        // Every phrasebook language appears in the catalog with examples and status
        for row in PHRASES {
            let entry = catalog.iter().find(|e| e.id == row.code).unwrap();
            assert!(entry.examples.is_some());
            assert!(entry.status.is_some());
        }
    }
}
