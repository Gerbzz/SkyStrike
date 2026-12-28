//! Single-setting validation and immutable config updates, ported from
//! OpenSky's `app/options.js` into pure Rust.
//!
//! Settings apply one at a time, as soon as someone changes them. Each allowed
//! key has its own strict type and domain check so a UI window cannot store
//! arbitrary keys or malformed values.

use std::collections::BTreeMap;
use std::str::FromStr;

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Exact user-facing error message from OpenSky's `app/options.js`.
pub const OPTION_CHANGE_ERROR: &str = "That setting couldn’t be changed.";

/// Maximum allowed length (in UTF-16 code units, matching JavaScript's
/// `String.prototype.length`) for the `preferences` option.
pub const MAX_PREFERENCES_LEN: usize = 3000;

/// Minimum length (in ASCII lowercase letters) for `setupStep`.
pub const MIN_SETUP_STEP_LEN: usize = 1;

/// Maximum length (in ASCII lowercase letters) for `setupStep`.
pub const MAX_SETUP_STEP_LEN: usize = 20;

/// All 14 setting names accepted by [`set_option`].
pub const ALLOWED_OPTION_NAMES: &[&str] = &[
    "voice",
    "autoListen",
    "localVoice",
    "slow",
    "shareControls",
    "oneWindow",
    "automaticUpdates",
    "reviewMode",
    "speed",
    "pointerMode",
    "language",
    "preferences",
    "show",
    "setupStep",
];

/// Closed list of Whisper-compatible language codes from OpenSky's `languages.js`
/// (before removing aliased codes `tl`, `jw`, and `no`).
const WHISPER_CODES: &[&str] = &[
    "af", "am", "ar", "as", "az", "ba", "be", "bg", "bn", "bo", "br", "bs", "ca", "cs", "cy", "da",
    "de", "el", "en", "es", "et", "eu", "fa", "fi", "fr", "gl", "gu", "ha", "haw", "he", "hi",
    "hr", "ht", "hu", "hy", "id", "is", "it", "ja", "jw", "ka", "kk", "km", "kn", "ko", "la", "lb",
    "ln", "lo", "lt", "lv", "mg", "mi", "mk", "ml", "mn", "mr", "ms", "mt", "my", "ne", "nl", "nn",
    "no", "oc", "pa", "pl", "ps", "pt", "ro", "ru", "sa", "sd", "si", "sk", "sl", "sn", "so", "sq",
    "sr", "su", "sv", "sw", "ta", "te", "tg", "th", "tk", "tl", "tr", "tt", "uk", "ur", "uz", "vi",
    "yi", "yo", "zh", "fo",
];

/// Additional language codes supported by text/native-audio models from OpenSky's `languages.js`.
const OTHER_CODES: &[&str] = &[
    "ab", "ace", "ak", "ast", "awa", "az-Arab", "bal", "ban", "bem", "bho", "bm", "brx", "ckb",
    "co", "cv", "doi", "dyo", "dv", "dz", "ee", "eo", "ff", "fil", "fon", "fy", "ga", "gd", "gom",
    "gsw", "hil", "hmn", "ig", "ilo", "jv", "kab", "kam", "kg", "ki", "kok", "kr", "ks", "ku",
    "ky", "lg", "lu", "lua", "luo", "mai", "mni", "mos", "nd", "nds", "new", "nso", "ny", "om",
    "or", "os", "pcm", "raj", "rn", "rw", "sat", "sc", "scn", "se", "sg", "ss", "st", "syr", "ti",
    "tn", "ts", "ug", "ve", "wal", "wo", "xh", "yue", "za", "zgh", "zu", "zh-Hans", "zh-Hant",
    "pt-BR", "pt-PT", "sr-Latn", "pa-Arab", "nb",
];

/// Legacy Whisper codes excluded from `supported` in favor of `fil`, `jv`, and `nb`.
const EXCLUDED_LANGUAGE_CODES: &[&str] = &["tl", "jw", "no"];

/// Error returned when a setting name is unknown or its value fails validation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum OptionsError {
    /// The setting key is not on the allowlist or the value failed validation.
    #[error("{}", OPTION_CHANGE_ERROR)]
    InvalidSetting,
}

/// Dynamic setting value matching the primitive types accepted by `options.js`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(untagged)]
pub enum OptionValue {
    /// Boolean flag value.
    Bool(bool),
    /// String setting value.
    String(String),
}

impl OptionValue {
    /// Returns the inner boolean if this value is [`OptionValue::Bool`].
    #[must_use]
    pub const fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(flag) => Some(*flag),
            Self::String(_) => None,
        }
    }

    /// Returns the inner string slice if this value is [`OptionValue::String`].
    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Bool(_) => None,
            Self::String(text) => Some(text.as_str()),
        }
    }
}

impl From<bool> for OptionValue {
    fn from(value: bool) -> Self {
        Self::Bool(value)
    }
}

impl From<String> for OptionValue {
    fn from(value: String) -> Self {
        Self::String(value)
    }
}

impl From<&str> for OptionValue {
    fn from(value: &str) -> Self {
        Self::String(value.to_owned())
    }
}

/// Config map preserving arbitrary existing keys alongside updated options.
pub type OptionMap = BTreeMap<String, OptionValue>;

/// Enumerated setting keys permitted by `options.js`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum OptionKey {
    Voice,
    AutoListen,
    LocalVoice,
    Slow,
    ShareControls,
    OneWindow,
    AutomaticUpdates,
    ReviewMode,
    Speed,
    PointerMode,
    Language,
    Preferences,
    Show,
    SetupStep,
}

impl OptionKey {
    /// Parses an exact JavaScript option key name.
    #[must_use]
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "voice" => Some(Self::Voice),
            "autoListen" => Some(Self::AutoListen),
            "localVoice" => Some(Self::LocalVoice),
            "slow" => Some(Self::Slow),
            "shareControls" => Some(Self::ShareControls),
            "oneWindow" => Some(Self::OneWindow),
            "automaticUpdates" => Some(Self::AutomaticUpdates),
            "reviewMode" => Some(Self::ReviewMode),
            "speed" => Some(Self::Speed),
            "pointerMode" => Some(Self::PointerMode),
            "language" => Some(Self::Language),
            "preferences" => Some(Self::Preferences),
            "show" => Some(Self::Show),
            "setupStep" => Some(Self::SetupStep),
            _ => None,
        }
    }

    /// Returns the exact JavaScript config property name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Voice => "voice",
            Self::AutoListen => "autoListen",
            Self::LocalVoice => "localVoice",
            Self::Slow => "slow",
            Self::ShareControls => "shareControls",
            Self::OneWindow => "oneWindow",
            Self::AutomaticUpdates => "automaticUpdates",
            Self::ReviewMode => "reviewMode",
            Self::Speed => "speed",
            Self::PointerMode => "pointerMode",
            Self::Language => "language",
            Self::Preferences => "preferences",
            Self::Show => "show",
            Self::SetupStep => "setupStep",
        }
    }

    /// Returns `true` for boolean flag options.
    #[must_use]
    pub const fn is_flag(self) -> bool {
        matches!(
            self,
            Self::Voice
                | Self::AutoListen
                | Self::LocalVoice
                | Self::Slow
                | Self::ShareControls
                | Self::OneWindow
                | Self::AutomaticUpdates
        )
    }
}

impl FromStr for OptionKey {
    type Err = OptionsError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s).ok_or(OptionsError::InvalidSetting)
    }
}

/// Action approval policy (`reviewMode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReviewMode {
    Matters,
    All,
    Never,
}

impl ReviewMode {
    /// Parses an exact `reviewMode` value.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "matters" => Some(Self::Matters),
            "all" => Some(Self::All),
            "never" => Some(Self::Never),
            _ => None,
        }
    }

    /// Returns the canonical string representation.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Matters => "matters",
            Self::All => "all",
            Self::Never => "never",
        }
    }
}

impl FromStr for ReviewMode {
    type Err = OptionsError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s).ok_or(OptionsError::InvalidSetting)
    }
}

/// Model speed tier (`speed`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SpeedMode {
    #[serde(rename = "")]
    Normal,
    #[serde(rename = "priority")]
    Priority,
    #[serde(rename = "ultrafast")]
    Ultrafast,
}

impl SpeedMode {
    /// Parses an exact `speed` value (`""`, `"priority"`, or `"ultrafast"`).
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "" => Some(Self::Normal),
            "priority" => Some(Self::Priority),
            "ultrafast" => Some(Self::Ultrafast),
            _ => None,
        }
    }

    /// Returns the canonical string representation.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Normal => "",
            Self::Priority => "priority",
            Self::Ultrafast => "ultrafast",
        }
    }
}

impl FromStr for SpeedMode {
    type Err = OptionsError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s).ok_or(OptionsError::InvalidSetting)
    }
}

/// Pointer takeover tolerance preset (`pointerMode`, mirroring `input-guard.js`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PointerMode {
    Sensitive,
    Standard,
    Controller,
}

impl PointerMode {
    /// Parses an exact `pointerMode` value.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "sensitive" => Some(Self::Sensitive),
            "standard" => Some(Self::Standard),
            "controller" => Some(Self::Controller),
            _ => None,
        }
    }

    /// Returns the canonical string representation.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Sensitive => "sensitive",
            Self::Standard => "standard",
            Self::Controller => "controller",
        }
    }

    /// Returns the platform default matching `input-guard.js`.
    #[must_use]
    pub const fn default_for_platform(is_windows: bool) -> Self {
        if is_windows {
            Self::Standard
        } else {
            Self::Sensitive
        }
    }
}

impl FromStr for PointerMode {
    type Err = OptionsError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s).ok_or(OptionsError::InvalidSetting)
    }
}

/// App placement preference (`show`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ShowLocation {
    Bar,
    Dock,
    Both,
}

impl ShowLocation {
    /// Parses an exact `show` value.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "bar" => Some(Self::Bar),
            "dock" => Some(Self::Dock),
            "both" => Some(Self::Both),
            _ => None,
        }
    }

    /// Returns the canonical string representation.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bar => "bar",
            Self::Dock => "dock",
            Self::Both => "both",
        }
    }
}

impl FromStr for ShowLocation {
    type Err = OptionsError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s).ok_or(OptionsError::InvalidSetting)
    }
}

/// Resolves a pointer mode string, defaulting to `"standard"` on Windows and
/// `"sensitive"` elsewhere (mirroring `input-guard.js`).
#[must_use]
pub fn pointer_mode(value: &str, platform: &str) -> &'static str {
    PointerMode::parse(value)
        .unwrap_or_else(|| PointerMode::default_for_platform(platform == "win32"))
        .as_str()
}

/// Returns `true` if `code` is in OpenSky's closed supported language set
/// (`whisperCodes ∪ otherCodes \ {tl, jw, no}`).
#[must_use]
pub fn is_supported_language_code(code: &str) -> bool {
    if EXCLUDED_LANGUAGE_CODES.contains(&code) {
        return false;
    }
    WHISPER_CODES.contains(&code) || OTHER_CODES.contains(&code)
}

/// Normalizes an arbitrary language value to a supported code or `"auto"`
/// (mirroring `languages.js`'s `languageCode`).
#[must_use]
pub fn language_code(value: &str) -> &str {
    if is_supported_language_code(value) {
        value
    } else {
        "auto"
    }
}

/// Returns `true` if `value` is a valid `reviewMode` string.
#[must_use]
pub fn is_valid_review_mode(value: &str) -> bool {
    ReviewMode::parse(value).is_some()
}

/// Returns `true` if `value` is a valid `speed` string.
#[must_use]
pub fn is_valid_speed(value: &str) -> bool {
    SpeedMode::parse(value).is_some()
}

/// Returns `true` if `value` is a valid `pointerMode` string
/// (equivalent to `value === pointerMode(value)` in `options.js`).
#[must_use]
pub fn is_valid_pointer_mode(value: &str) -> bool {
    PointerMode::parse(value).is_some()
}

/// Returns `true` if `value` is accepted by `options.language`
/// (`languageCode(value) === value`, which admits `"auto"` and every supported code).
#[must_use]
pub fn is_valid_language(value: &str) -> bool {
    language_code(value) == value
}

/// Returns `true` if `value` fits within [`MAX_PREFERENCES_LEN`] UTF-16 code units.
#[must_use]
pub fn is_valid_preferences(value: &str) -> bool {
    value.encode_utf16().count() <= MAX_PREFERENCES_LEN
}

/// Returns `true` if `value` is a valid `show` string.
#[must_use]
pub fn is_valid_show(value: &str) -> bool {
    ShowLocation::parse(value).is_some()
}

/// Returns `true` if `value` matches `/^[a-z]{1,20}$/`.
#[must_use]
pub fn is_valid_setup_step(value: &str) -> bool {
    (MIN_SETUP_STEP_LEN..=MAX_SETUP_STEP_LEN).contains(&value.len())
        && value.bytes().all(|byte| byte.is_ascii_lowercase())
}

/// Validates a `(name, value)` pair against OpenSky's `options` allowlist.
pub fn validate_option(name: &str, value: &OptionValue) -> Result<(), OptionsError> {
    let key = OptionKey::parse(name).ok_or(OptionsError::InvalidSetting)?;
    let valid = match key {
        OptionKey::Voice
        | OptionKey::AutoListen
        | OptionKey::LocalVoice
        | OptionKey::Slow
        | OptionKey::ShareControls
        | OptionKey::OneWindow
        | OptionKey::AutomaticUpdates => value.as_bool().is_some(),
        OptionKey::ReviewMode => value.as_str().is_some_and(is_valid_review_mode),
        OptionKey::Speed => value.as_str().is_some_and(is_valid_speed),
        OptionKey::PointerMode => value.as_str().is_some_and(is_valid_pointer_mode),
        OptionKey::Language => value.as_str().is_some_and(is_valid_language),
        OptionKey::Preferences => value.as_str().is_some_and(is_valid_preferences),
        OptionKey::Show => value.as_str().is_some_and(is_valid_show),
        OptionKey::SetupStep => value.as_str().is_some_and(is_valid_setup_step),
    };
    if valid {
        Ok(())
    } else {
        Err(OptionsError::InvalidSetting)
    }
}

/// Returns a new [`OptionMap`] with a single validated setting applied.
///
/// Mirrors OpenSky's `setOption(config, name, value)`:
/// - Leaves `config` unmodified.
/// - Preserves any unrelated existing keys in `config`.
/// - Refuses unknown keys (including `"__proto__"` and `"asksLess"`) and invalid types/values.
/// - Sets `"asksLess"` to `true` whenever `name == "reviewMode"` so later updates
///   leave the user's explicit approval choice alone.
pub fn set_option(
    config: &OptionMap,
    name: &str,
    value: OptionValue,
) -> Result<OptionMap, OptionsError> {
    validate_option(name, &value)?;
    let mut next = config.clone();
    next.insert(name.to_owned(), value);
    if name == OptionKey::ReviewMode.as_str() {
        next.insert("asksLess".to_owned(), OptionValue::Bool(true));
    }
    Ok(next)
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    fn map_of(pairs: &[(&str, OptionValue)]) -> OptionMap {
        pairs
            .iter()
            .map(|(k, v)| ((*k).to_owned(), v.clone()))
            .collect()
    }

    #[test]
    fn review_mode_update_sets_asks_less_and_preserves_other_keys() {
        let config = map_of(&[("reviewMode", "all".into()), ("secret", "kept".into())]);
        let next = set_option(&config, "reviewMode", "matters".into()).unwrap();

        assert_eq!(
            next,
            map_of(&[
                ("reviewMode", "matters".into()),
                ("asksLess", true.into()),
                ("secret", "kept".into()),
            ])
        );
        // Original config is not mutated.
        assert_eq!(config.get("reviewMode"), Some(&"all".into()));
        assert!(!config.contains_key("asksLess"));
    }

    #[test]
    fn non_review_mode_option_does_not_touch_asks_less() {
        let config = map_of(&[("a", "1".into())]);
        let next = set_option(&config, "show", "dock".into()).unwrap();
        assert_eq!(next.get("a"), Some(&"1".into()));
        assert_eq!(next.get("show"), Some(&"dock".into()));
        assert!(!next.contains_key("asksLess"));
    }

    #[test]
    fn all_boolean_flags_accept_only_bools() {
        for flag in [
            "voice",
            "autoListen",
            "localVoice",
            "slow",
            "shareControls",
            "oneWindow",
            "automaticUpdates",
        ] {
            let on = set_option(&OptionMap::new(), flag, true.into()).unwrap();
            assert_eq!(on.get(flag), Some(&OptionValue::Bool(true)));
            let off = set_option(&on, flag, false.into()).unwrap();
            assert_eq!(off.get(flag), Some(&OptionValue::Bool(false)));
            assert_eq!(
                set_option(&OptionMap::new(), flag, "true".into()),
                Err(OptionsError::InvalidSetting)
            );
            assert_eq!(
                set_option(&OptionMap::new(), flag, "yes".into()),
                Err(OptionsError::InvalidSetting)
            );
        }
    }

    #[test]
    fn closed_enum_options_match_opensky() {
        for mode in ["matters", "all", "never"] {
            let next = set_option(&OptionMap::new(), "reviewMode", mode.into()).unwrap();
            assert_eq!(next.get("reviewMode"), Some(&mode.into()));
            assert_eq!(next.get("asksLess"), Some(&true.into()));
        }
        for speed in ["", "priority", "ultrafast"] {
            let next = set_option(&OptionMap::new(), "speed", speed.into()).unwrap();
            assert_eq!(next.get("speed"), Some(&speed.into()));
        }
        for mode in ["sensitive", "standard", "controller"] {
            let next = set_option(&OptionMap::new(), "pointerMode", mode.into()).unwrap();
            assert_eq!(next.get("pointerMode"), Some(&mode.into()));
        }
        for place in ["bar", "dock", "both"] {
            let next = set_option(&OptionMap::new(), "show", place.into()).unwrap();
            assert_eq!(next.get("show"), Some(&place.into()));
        }
        assert_eq!(pointer_mode("unknown", "win32"), "standard");
        assert_eq!(pointer_mode("unknown", "darwin"), "sensitive");
        assert_eq!(pointer_mode("controller", "win32"), "controller");
    }

    #[test]
    fn unknown_keys_and_invalid_values_are_refused() {
        let err_msg = OptionsError::InvalidSetting.to_string();
        assert_eq!(err_msg, "That setting couldn’t be changed.");

        let cases: &[(&str, OptionValue)] = &[
            ("reviewMode", "clicks".into()),
            ("reviewMode", "anything".into()),
            ("reviewMode", true.into()),
            ("speed", "fast".into()),
            ("pointerMode", "loose".into()),
            ("show", "nowhere".into()),
            ("secret", "x".into()),
            ("provider", "api".into()),
            ("onboarded", true.into()),
            ("asksLess", true.into()),
            ("__proto__", "{}".into()),
            ("constructor", "x".into()),
            ("voice", "yes".into()),
            ("oneWindow", "true".into()),
            ("language", "nope".into()),
            ("language", "tl".into()),
            ("language", "jw".into()),
            ("language", "no".into()),
            ("preferences", "x".repeat(3001).into()),
            ("preferences", true.into()),
            ("setupStep", "../x".into()),
            ("setupStep", "".into()),
            ("setupStep", "Welcome".into()),
            ("setupStep", "step1".into()),
            ("setupStep", "a".repeat(21).into()),
            ("setupStep", "welcome\n".into()),
        ];

        let config = OptionMap::new();
        for (name, value) in cases {
            assert_eq!(
                set_option(&config, name, value.clone()),
                Err(OptionsError::InvalidSetting),
                "expected refusal for {name} = {value:?}"
            );
        }
    }

    #[test]
    fn language_codes_and_aliases_match_languages_js() {
        assert_eq!(WHISPER_CODES.len(), 99);
        assert_eq!(OTHER_CODES.len(), 89);

        let mut unique = HashSet::new();
        for code in WHISPER_CODES.iter().chain(OTHER_CODES.iter()) {
            assert!(unique.insert(*code), "duplicate language code: {code}");
        }
        assert_eq!(unique.len(), 188);

        for excluded in EXCLUDED_LANGUAGE_CODES {
            assert!(!is_supported_language_code(excluded));
            assert_eq!(language_code(excluded), "auto");
            assert!(!is_valid_language(excluded));
        }

        for accepted in [
            "auto", "en", "zh-Hans", "zh-Hant", "pt-BR", "pt-PT", "sr-Latn", "pa-Arab", "az-Arab",
            "fil", "jv", "nb", "fo",
        ] {
            assert!(is_valid_language(accepted), "expected valid: {accepted}");
            let next = set_option(&OptionMap::new(), "language", accepted.into()).unwrap();
            assert_eq!(next.get("language"), Some(&accepted.into()));
        }
    }

    #[test]
    fn preferences_limit_counts_utf16_code_units() {
        let exact_ascii = "x".repeat(3000);
        assert!(set_option(&OptionMap::new(), "preferences", exact_ascii.into()).is_ok());

        let exact_emoji = "😀".repeat(1500);
        assert_eq!(exact_emoji.encode_utf16().count(), 3000);
        assert!(set_option(&OptionMap::new(), "preferences", exact_emoji.into()).is_ok());

        let over_emoji = "😀".repeat(1501);
        assert_eq!(over_emoji.encode_utf16().count(), 3002);
        assert_eq!(
            set_option(&OptionMap::new(), "preferences", over_emoji.into()),
            Err(OptionsError::InvalidSetting)
        );
    }

    #[test]
    fn setup_step_accepts_one_to_twenty_ascii_lowercase_letters() {
        let max_step = "a".repeat(20);
        for step in ["a", "welcome", max_step.as_str()] {
            let next = set_option(&OptionMap::new(), "setupStep", step.into()).unwrap();
            assert_eq!(next.get("setupStep"), Some(&step.into()));
        }
    }

    #[test]
    fn option_keys_round_trip_with_allowlist() {
        assert_eq!(ALLOWED_OPTION_NAMES.len(), 14);
        for name in ALLOWED_OPTION_NAMES {
            let key = OptionKey::from_str(name).unwrap();
            assert_eq!(key.as_str(), *name);
        }
        assert_eq!(
            OptionKey::from_str("unknown"),
            Err(OptionsError::InvalidSetting)
        );
        assert_eq!(ReviewMode::from_str("matters").unwrap().as_str(), "matters");
        assert_eq!(SpeedMode::from_str("").unwrap().as_str(), "");
        assert_eq!(
            PointerMode::from_str("controller").unwrap().as_str(),
            "controller"
        );
        assert_eq!(ShowLocation::from_str("both").unwrap().as_str(), "both");
    }
}
