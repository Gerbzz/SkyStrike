//! Compile-time international UI message catalog (9 locales), 8-phase [`ActionPhase`]
//! telemetry copy, and BiDi/grapheme-safe [`VoiceLine`] (96-grapheme rolling tail with
//! fail-closed password-focus suppression).
//!
//! Design invariants:
//! - **Zero missing translations:** Every `(Locale, UiMsgKey)` pair is matched exhaustively
//!   at compile time with unit-tested slot-multiset parity and compact-width display budgets.
//! - **Zero-dependency Unicode grapheme & BiDi safety:** Pure-Rust extended grapheme cluster
//!   segmentation (CRLF, combining marks, variation selectors, Hangul Jamo, regional-indicator
//!   flag pairs, skin-tone modifiers, and emoji ZWJ sequences) ensures the 96-grapheme rolling
//!   tail never splits a cluster, while stripping C0/C1 controls and BiDi override characters.
//! - **Fail-closed password suppression:** Focusing a password field immediately wipes any
//!   in-flight dictation buffer in [`VoiceLine`] and drops all incoming partials until focus
//!   leaves the protected input.

use std::fmt::Write as _;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::types::ActionCommand;

/// Maximum number of Unicode extended grapheme clusters retained in [`VoiceLine`].
pub const VOICE_LINE_MAX_GRAPHEMES: usize = 96;

/// Supported SkyStrike Studio HUD 2.0 UI locales (9 locales spanning LTR, CJK, and RTL).
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(rename_all = "kebab-case")]
pub enum Locale {
    #[default]
    En,
    Es,
    Fr,
    De,
    Pt,
    Ja,
    Ko,
    ZhHans,
    Ar,
}

impl Locale {
    /// Exhaustive list of all 9 compile-time supported locales.
    pub const ALL: [Self; 9] = [
        Self::En,
        Self::Es,
        Self::Fr,
        Self::De,
        Self::Pt,
        Self::Ja,
        Self::Ko,
        Self::ZhHans,
        Self::Ar,
    ];

    /// Canonical BCP-47 language tag.
    pub const fn bcp47(self) -> &'static str {
        match self {
            Self::En => "en",
            Self::Es => "es",
            Self::Fr => "fr",
            Self::De => "de",
            Self::Pt => "pt",
            Self::Ja => "ja",
            Self::Ko => "ko",
            Self::ZhHans => "zh-Hans",
            Self::Ar => "ar",
        }
    }

    /// Endonym shown in language selectors.
    pub const fn native_name(self) -> &'static str {
        match self {
            Self::En => "English",
            Self::Es => "Español",
            Self::Fr => "Français",
            Self::De => "Deutsch",
            Self::Pt => "Português",
            Self::Ja => "日本語",
            Self::Ko => "한국어",
            Self::ZhHans => "简体中文",
            Self::Ar => "العربية",
        }
    }

    /// Returns `true` for right-to-left locales (`Arabic`).
    pub const fn is_rtl(self) -> bool {
        matches!(self, Self::Ar)
    }

    /// Returns `true` for East Asian CJK locales.
    pub const fn is_cjk(self) -> bool {
        matches!(self, Self::Ja | Self::Ko | Self::ZhHans)
    }

    /// Default reading direction for this locale.
    pub const fn direction(self) -> TextDirection {
        if self.is_rtl() {
            TextDirection::Rtl
        } else {
            TextDirection::Ltr
        }
    }

    /// Parses a BCP-47 or POSIX locale tag (e.g. `"en-US"`, `"zh_CN.UTF-8"`, `"ar-SA"`).
    pub fn from_tag(raw: &str) -> Option<Self> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return None;
        }
        // Strip POSIX encoding/modifier suffixes (e.g. `.UTF-8`, `@euro`).
        let base = trimmed
            .split(['.', '@'])
            .next()
            .unwrap_or(trimmed)
            .to_ascii_lowercase();
        let primary = base.split(['-', '_']).next().unwrap_or("");
        match primary {
            "en" => Some(Self::En),
            "es" => Some(Self::Es),
            "fr" => Some(Self::Fr),
            "de" => Some(Self::De),
            "pt" => Some(Self::Pt),
            "ja" => Some(Self::Ja),
            "ko" => Some(Self::Ko),
            "zh" => Some(Self::ZhHans),
            "ar" => Some(Self::Ar),
            _ => None,
        }
    }

    /// Resolves a locale tag, falling back to [`Locale::En`] when unknown.
    pub fn resolve_tag(raw: &str) -> Self {
        Self::from_tag(raw).unwrap_or(Self::En)
    }

    /// Detects the preferred locale from standard environment variables
    /// (`SKYSTRIKE_LOCALE`, `LC_ALL`, `LC_MESSAGES`, `LANG`), defaulting to [`Locale::En`].
    pub fn detect_from_env() -> Self {
        for var in ["SKYSTRIKE_LOCALE", "LC_ALL", "LC_MESSAGES", "LANG"] {
            if let Ok(val) = std::env::var(var)
                && let Some(locale) = Self::from_tag(&val)
            {
                return locale;
            }
        }
        Self::En
    }
}

/// Errors returned while parsing or formatting parameterized UI messages.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum I18nError {
    #[error("missing required template slot '{{{slot}}}' for key {key:?}")]
    MissingSlot { key: UiMsgKey, slot: String },
    #[error("malformed template braces in key {key:?}")]
    MalformedTemplate { key: UiMsgKey },
}

/// Error returned by [`extract_template_slots`] when a message template has invalid `{slot}` syntax.
#[derive(Debug, Error, Clone, Copy, PartialEq, Eq)]
#[error("malformed template slot syntax")]
pub struct TemplateSlotError;

/// Compile-time catalog keys covering Studio HUD 2.0, overlay chrome, command palette,
/// confirmations, voice captions, and 8-phase action telemetry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UiMsgKey {
    PillStop,
    PillPause,
    PillResume,
    PillListening,
    PillReady,
    PillPaused,
    PillProtectedPaused,
    PillError,
    PillDone,
    PillConfirmF8,

    PhaseThinking,
    PhaseLocating,
    PhaseMoving,
    PhaseClicking,
    PhaseDragging,
    PhaseScrolling,
    PhaseTyping,
    PhaseChecking,

    ActionProgress,
    TargetContext,
    ConfirmActionPrompt,
    QueueSummary,
    LatencySummary,
    SessionSpend,

    PalettePlaceholder,
    PaletteEmpty,
    PaletteShortcutHint,
    VoicePasswordSuppressed,
    VoiceMicMuted,
    VoicePressToTalk,
    OverlayCaptureHidden,
    FleetTileCount,
    ConfirmCancel,
    ConfirmProceed,
}

impl UiMsgKey {
    /// Exhaustive slice of every catalog key (verified by compile-time tests).
    pub const ALL: &'static [Self] = &[
        Self::PillStop,
        Self::PillPause,
        Self::PillResume,
        Self::PillListening,
        Self::PillReady,
        Self::PillPaused,
        Self::PillProtectedPaused,
        Self::PillError,
        Self::PillDone,
        Self::PillConfirmF8,
        Self::PhaseThinking,
        Self::PhaseLocating,
        Self::PhaseMoving,
        Self::PhaseClicking,
        Self::PhaseDragging,
        Self::PhaseScrolling,
        Self::PhaseTyping,
        Self::PhaseChecking,
        Self::ActionProgress,
        Self::TargetContext,
        Self::ConfirmActionPrompt,
        Self::QueueSummary,
        Self::LatencySummary,
        Self::SessionSpend,
        Self::PalettePlaceholder,
        Self::PaletteEmpty,
        Self::PaletteShortcutHint,
        Self::VoicePasswordSuppressed,
        Self::VoiceMicMuted,
        Self::VoicePressToTalk,
        Self::OverlayCaptureHidden,
        Self::FleetTileCount,
        Self::ConfirmCancel,
        Self::ConfirmProceed,
    ];

    /// Expected sorted multiset of `{slot}` names for this message key.
    pub const fn expected_slots(self) -> &'static [&'static str] {
        match self {
            Self::ActionProgress => &["phase", "step", "total"],
            Self::TargetContext => &["app", "phase", "target"],
            Self::ConfirmActionPrompt => &["app", "shortcut", "target"],
            Self::QueueSummary | Self::FleetTileCount => &["count"],
            Self::LatencySummary => &["ms"],
            Self::SessionSpend => &["cost"],
            _ => &[],
        }
    }

    /// Maximum terminal/overlay compact column width for space-constrained pill and badge keys.
    ///
    /// Keys returning `Some(cols)` are enforced across all 9 locales so localized labels never
    /// overflow fixed overlay buttons or shift the Stop anchor.
    pub const fn max_compact_cols(self) -> Option<usize> {
        match self {
            Self::PillStop => Some(12),
            Self::PillPause | Self::PillResume => Some(14),
            Self::PillListening
            | Self::PillReady
            | Self::PillPaused
            | Self::PillProtectedPaused
            | Self::PillError
            | Self::PillDone => Some(18),
            Self::PillConfirmF8 => Some(18),
            Self::PhaseThinking
            | Self::PhaseLocating
            | Self::PhaseMoving
            | Self::PhaseClicking
            | Self::PhaseDragging
            | Self::PhaseScrolling
            | Self::PhaseTyping
            | Self::PhaseChecking => Some(20),
            Self::PaletteShortcutHint => Some(10),
            Self::ConfirmCancel | Self::ConfirmProceed => Some(14),
            _ => None,
        }
    }
}

/// Returns the compile-time localized message template for `(locale, key)`.
pub const fn translate(locale: Locale, key: UiMsgKey) -> &'static str {
    use Locale::{Ar, De, En, Es, Fr, Ja, Ko, Pt, ZhHans};
    use UiMsgKey as K;

    match (locale, key) {
        // ---- Pill & Stop controls ----
        (En, K::PillStop) => "Stop",
        (Es, K::PillStop) => "Detener",
        (Fr, K::PillStop) => "Arrêter",
        (De, K::PillStop) => "Stopp",
        (Pt, K::PillStop) => "Parar",
        (Ja, K::PillStop) => "停止",
        (Ko, K::PillStop) => "중지",
        (ZhHans, K::PillStop) => "停止",
        (Ar, K::PillStop) => "إيقاف",

        (En, K::PillPause) => "Pause",
        (Es, K::PillPause) => "Pausar",
        (Fr, K::PillPause) => "Pause",
        (De, K::PillPause) => "Pause",
        (Pt, K::PillPause) => "Pausar",
        (Ja, K::PillPause) => "一時停止",
        (Ko, K::PillPause) => "일시정지",
        (ZhHans, K::PillPause) => "暂停",
        (Ar, K::PillPause) => "إيقاف مؤقت",

        (En, K::PillResume) => "Resume",
        (Es, K::PillResume) => "Reanudar",
        (Fr, K::PillResume) => "Reprendre",
        (De, K::PillResume) => "Fortsetzen",
        (Pt, K::PillResume) => "Retomar",
        (Ja, K::PillResume) => "再開",
        (Ko, K::PillResume) => "재개",
        (ZhHans, K::PillResume) => "继续",
        (Ar, K::PillResume) => "استئناف",

        (En, K::PillListening) => "Listening",
        (Es, K::PillListening) => "Escuchando",
        (Fr, K::PillListening) => "Écoute",
        (De, K::PillListening) => "Hört zu",
        (Pt, K::PillListening) => "Ouvindo",
        (Ja, K::PillListening) => "聞き取り中",
        (Ko, K::PillListening) => "듣는 중",
        (ZhHans, K::PillListening) => "聆听中",
        (Ar, K::PillListening) => "يستمع",

        (En, K::PillReady) => "Ready",
        (Es, K::PillReady) => "Listo",
        (Fr, K::PillReady) => "Prêt",
        (De, K::PillReady) => "Bereit",
        (Pt, K::PillReady) => "Pronto",
        (Ja, K::PillReady) => "待機中",
        (Ko, K::PillReady) => "준비됨",
        (ZhHans, K::PillReady) => "就绪",
        (Ar, K::PillReady) => "جاهز",

        (En, K::PillPaused) => "Paused",
        (Es, K::PillPaused) => "En pausa",
        (Fr, K::PillPaused) => "En pause",
        (De, K::PillPaused) => "Pausiert",
        (Pt, K::PillPaused) => "Pausado",
        (Ja, K::PillPaused) => "一時停止中",
        (Ko, K::PillPaused) => "일시정지됨",
        (ZhHans, K::PillPaused) => "已暂停",
        (Ar, K::PillPaused) => "متوقف مؤقتًا",

        (En, K::PillProtectedPaused) => "Protected",
        (Es, K::PillProtectedPaused) => "Protegido",
        (Fr, K::PillProtectedPaused) => "Protégé",
        (De, K::PillProtectedPaused) => "Geschützt",
        (Pt, K::PillProtectedPaused) => "Protegido",
        (Ja, K::PillProtectedPaused) => "保護中",
        (Ko, K::PillProtectedPaused) => "보호됨",
        (ZhHans, K::PillProtectedPaused) => "受保护",
        (Ar, K::PillProtectedPaused) => "محمي",

        (En, K::PillError) => "Error",
        (Es, K::PillError) => "Error",
        (Fr, K::PillError) => "Erreur",
        (De, K::PillError) => "Fehler",
        (Pt, K::PillError) => "Erro",
        (Ja, K::PillError) => "エラー",
        (Ko, K::PillError) => "오류",
        (ZhHans, K::PillError) => "错误",
        (Ar, K::PillError) => "خطأ",

        (En, K::PillDone) => "Done",
        (Es, K::PillDone) => "Hecho",
        (Fr, K::PillDone) => "Terminé",
        (De, K::PillDone) => "Fertig",
        (Pt, K::PillDone) => "Concluído",
        (Ja, K::PillDone) => "完了",
        (Ko, K::PillDone) => "완료",
        (ZhHans, K::PillDone) => "完成",
        (Ar, K::PillDone) => "تم",

        (En, K::PillConfirmF8) => "Press F8",
        (Es, K::PillConfirmF8) => "Pulsa F8",
        (Fr, K::PillConfirmF8) => "Appuyer F8",
        (De, K::PillConfirmF8) => "F8 drücken",
        (Pt, K::PillConfirmF8) => "Pressione F8",
        (Ja, K::PillConfirmF8) => "F8で許可",
        (Ko, K::PillConfirmF8) => "F8 키 누름",
        (ZhHans, K::PillConfirmF8) => "按 F8 确认",
        (Ar, K::PillConfirmF8) => "اضغط F8",

        // ---- 8-Phase Action Telemetry ----
        (En, K::PhaseThinking) => "Thinking",
        (Es, K::PhaseThinking) => "Pensando",
        (Fr, K::PhaseThinking) => "Réflexion",
        (De, K::PhaseThinking) => "Denkt nach",
        (Pt, K::PhaseThinking) => "Pensando",
        (Ja, K::PhaseThinking) => "思考中",
        (Ko, K::PhaseThinking) => "생각 중",
        (ZhHans, K::PhaseThinking) => "思考中",
        (Ar, K::PhaseThinking) => "يفكر",

        (En, K::PhaseLocating) => "Locating",
        (Es, K::PhaseLocating) => "Localizando",
        (Fr, K::PhaseLocating) => "Localisation",
        (De, K::PhaseLocating) => "Sucht Ziel",
        (Pt, K::PhaseLocating) => "Localizando",
        (Ja, K::PhaseLocating) => "対象を探索中",
        (Ko, K::PhaseLocating) => "위치 찾는 중",
        (ZhHans, K::PhaseLocating) => "定位中",
        (Ar, K::PhaseLocating) => "يحدد الموقع",

        (En, K::PhaseMoving) => "Moving",
        (Es, K::PhaseMoving) => "Moviendo",
        (Fr, K::PhaseMoving) => "Déplacement",
        (De, K::PhaseMoving) => "Bewegt Maus",
        (Pt, K::PhaseMoving) => "Movendo",
        (Ja, K::PhaseMoving) => "移動中",
        (Ko, K::PhaseMoving) => "이동 중",
        (ZhHans, K::PhaseMoving) => "移动中",
        (Ar, K::PhaseMoving) => "يحرك المؤشر",

        (En, K::PhaseClicking) => "Clicking",
        (Es, K::PhaseClicking) => "Haciendo clic",
        (Fr, K::PhaseClicking) => "Clic en cours",
        (De, K::PhaseClicking) => "Klickt",
        (Pt, K::PhaseClicking) => "Clicando",
        (Ja, K::PhaseClicking) => "クリック中",
        (Ko, K::PhaseClicking) => "클릭 중",
        (ZhHans, K::PhaseClicking) => "点击中",
        (Ar, K::PhaseClicking) => "ينقر",

        (En, K::PhaseDragging) => "Dragging",
        (Es, K::PhaseDragging) => "Arrastrando",
        (Fr, K::PhaseDragging) => "Glissement",
        (De, K::PhaseDragging) => "Zieht",
        (Pt, K::PhaseDragging) => "Arrastando",
        (Ja, K::PhaseDragging) => "ドラッグ中",
        (Ko, K::PhaseDragging) => "드래그 중",
        (ZhHans, K::PhaseDragging) => "拖拽中",
        (Ar, K::PhaseDragging) => "يسحب",

        (En, K::PhaseScrolling) => "Scrolling",
        (Es, K::PhaseScrolling) => "Desplazando",
        (Fr, K::PhaseScrolling) => "Défilement",
        (De, K::PhaseScrolling) => "Scrollt",
        (Pt, K::PhaseScrolling) => "Rolando",
        (Ja, K::PhaseScrolling) => "スクロール中",
        (Ko, K::PhaseScrolling) => "스크롤 중",
        (ZhHans, K::PhaseScrolling) => "滚动中",
        (Ar, K::PhaseScrolling) => "يمرر",

        (En, K::PhaseTyping) => "Typing",
        (Es, K::PhaseTyping) => "Escribiendo",
        (Fr, K::PhaseTyping) => "Saisie",
        (De, K::PhaseTyping) => "Tippt",
        (Pt, K::PhaseTyping) => "Digitando",
        (Ja, K::PhaseTyping) => "入力中",
        (Ko, K::PhaseTyping) => "입력 중",
        (ZhHans, K::PhaseTyping) => "输入中",
        (Ar, K::PhaseTyping) => "يكتب",

        (En, K::PhaseChecking) => "Checking",
        (Es, K::PhaseChecking) => "Verificando",
        (Fr, K::PhaseChecking) => "Vérification",
        (De, K::PhaseChecking) => "Prüft",
        (Pt, K::PhaseChecking) => "Verificando",
        (Ja, K::PhaseChecking) => "確認中",
        (Ko, K::PhaseChecking) => "확인 중",
        (ZhHans, K::PhaseChecking) => "检查中",
        (Ar, K::PhaseChecking) => "يتحقق",

        // ---- Parameterized telemetry & confirmation templates ----
        (En, K::ActionProgress) => "Step {step}/{total}: {phase}",
        (Es, K::ActionProgress) => "Paso {step}/{total}: {phase}",
        (Fr, K::ActionProgress) => "Étape {step}/{total} : {phase}",
        (De, K::ActionProgress) => "Schritt {step}/{total}: {phase}",
        (Pt, K::ActionProgress) => "Etapa {step}/{total}: {phase}",
        (Ja, K::ActionProgress) => "手順 {step}/{total}: {phase}",
        (Ko, K::ActionProgress) => "단계 {step}/{total}: {phase}",
        (ZhHans, K::ActionProgress) => "步骤 {step}/{total}：{phase}",
        (Ar, K::ActionProgress) => "الخطوة {step}/{total}: {phase}",

        (En, K::TargetContext) => "{phase} in {app}: {target}",
        (Es, K::TargetContext) => "{phase} en {app}: {target}",
        (Fr, K::TargetContext) => "{phase} dans {app} : {target}",
        (De, K::TargetContext) => "{phase} in {app}: {target}",
        (Pt, K::TargetContext) => "{phase} em {app}: {target}",
        (Ja, K::TargetContext) => "{app} で {phase}: {target}",
        (Ko, K::TargetContext) => "{app}에서 {phase}: {target}",
        (ZhHans, K::TargetContext) => "在 {app} 中{phase}：{target}",
        (Ar, K::TargetContext) => "{phase} في {app}: {target}",

        (En, K::ConfirmActionPrompt) => "Press {shortcut} to allow {target} in {app}",
        (Es, K::ConfirmActionPrompt) => "Pulsa {shortcut} para permitir {target} en {app}",
        (Fr, K::ConfirmActionPrompt) => "Appuyez sur {shortcut} pour autoriser {target} dans {app}",
        (De, K::ConfirmActionPrompt) => "Drücke {shortcut}, um {target} in {app} zu erlauben",
        (Pt, K::ConfirmActionPrompt) => "Pressione {shortcut} para permitir {target} em {app}",
        (Ja, K::ConfirmActionPrompt) => "{shortcut} で {app} の {target} を許可",
        (Ko, K::ConfirmActionPrompt) => "{shortcut} 키로 {app}의 {target} 허용",
        (ZhHans, K::ConfirmActionPrompt) => "按 {shortcut} 允许在 {app} 中执行 {target}",
        (Ar, K::ConfirmActionPrompt) => "اضغط {shortcut} للسماح بـ {target} في {app}",

        (En, K::QueueSummary) => "{count} queued",
        (Es, K::QueueSummary) => "{count} en cola",
        (Fr, K::QueueSummary) => "{count} en attente",
        (De, K::QueueSummary) => "{count} wartend",
        (Pt, K::QueueSummary) => "{count} na fila",
        (Ja, K::QueueSummary) => "待機 {count} 件",
        (Ko, K::QueueSummary) => "대기 {count}건",
        (ZhHans, K::QueueSummary) => "{count} 项排队",
        (Ar, K::QueueSummary) => "{count} في الانتظار",

        (En, K::LatencySummary) => "{ms} ms",
        (Es, K::LatencySummary) => "{ms} ms",
        (Fr, K::LatencySummary) => "{ms} ms",
        (De, K::LatencySummary) => "{ms} ms",
        (Pt, K::LatencySummary) => "{ms} ms",
        (Ja, K::LatencySummary) => "{ms} ms",
        (Ko, K::LatencySummary) => "{ms} ms",
        (ZhHans, K::LatencySummary) => "{ms} 毫秒",
        (Ar, K::LatencySummary) => "{ms} مللي ثانية",

        (En, K::SessionSpend) => "Session cost: {cost}",
        (Es, K::SessionSpend) => "Costo de sesión: {cost}",
        (Fr, K::SessionSpend) => "Coût de session : {cost}",
        (De, K::SessionSpend) => "Sitzungskosten: {cost}",
        (Pt, K::SessionSpend) => "Custo da sessão: {cost}",
        (Ja, K::SessionSpend) => "セッション費用: {cost}",
        (Ko, K::SessionSpend) => "세션 비용: {cost}",
        (ZhHans, K::SessionSpend) => "会话费用：{cost}",
        (Ar, K::SessionSpend) => "تكلفة الجلسة: {cost}",

        // ---- Palette, voice, privacy, and fleet ----
        (En, K::PalettePlaceholder) => "Type a command or search…",
        (Es, K::PalettePlaceholder) => "Escribe un comando o busca…",
        (Fr, K::PalettePlaceholder) => "Saisissez une commande ou recherchez…",
        (De, K::PalettePlaceholder) => "Befehl eingeben oder suchen…",
        (Pt, K::PalettePlaceholder) => "Digite um comando ou pesquise…",
        (Ja, K::PalettePlaceholder) => "コマンドを入力または検索…",
        (Ko, K::PalettePlaceholder) => "명령 입력 또는 검색…",
        (ZhHans, K::PalettePlaceholder) => "输入命令或搜索…",
        (Ar, K::PalettePlaceholder) => "اكتب أمرًا أو ابحث…",

        (En, K::PaletteEmpty) => "No matching commands",
        (Es, K::PaletteEmpty) => "Sin comandos coincidentes",
        (Fr, K::PaletteEmpty) => "Aucune commande correspondante",
        (De, K::PaletteEmpty) => "Keine passenden Befehle",
        (Pt, K::PaletteEmpty) => "Nenhum comando correspondente",
        (Ja, K::PaletteEmpty) => "一致するコマンドはありません",
        (Ko, K::PaletteEmpty) => "일치하는 명령이 없습니다",
        (ZhHans, K::PaletteEmpty) => "没有匹配的命令",
        (Ar, K::PaletteEmpty) => "لا توجد أوامر مطابقة",

        (En | Es | Fr | De | Pt | Ja | Ko | ZhHans | Ar, K::PaletteShortcutHint) => "Ctrl+K",

        (En, K::VoicePasswordSuppressed) => "Caption hidden for password field",
        (Es, K::VoicePasswordSuppressed) => "Subtítulo oculto en campo de contraseña",
        (Fr, K::VoicePasswordSuppressed) => "Sous-titre masqué pour le mot de passe",
        (De, K::VoicePasswordSuppressed) => "Untertitel im Passwortfeld ausgeblendet",
        (Pt, K::VoicePasswordSuppressed) => "Legenda oculta no campo de senha",
        (Ja, K::VoicePasswordSuppressed) => "パスワード欄のため字幕を非表示",
        (Ko, K::VoicePasswordSuppressed) => "비밀번호 입력란에서 자막 숨김",
        (ZhHans, K::VoicePasswordSuppressed) => "密码输入框已隐藏字幕",
        (Ar, K::VoicePasswordSuppressed) => "تم إخفاء النص لحقل كلمة المرور",

        (En, K::VoiceMicMuted) => "Microphone muted",
        (Es, K::VoiceMicMuted) => "Micrófono silenciado",
        (Fr, K::VoiceMicMuted) => "Micro coupé",
        (De, K::VoiceMicMuted) => "Mikrofon stumm",
        (Pt, K::VoiceMicMuted) => "Microfone mudo",
        (Ja, K::VoiceMicMuted) => "マイク消音中",
        (Ko, K::VoiceMicMuted) => "마이크 음소거됨",
        (ZhHans, K::VoiceMicMuted) => "麦克风已静音",
        (Ar, K::VoiceMicMuted) => "الميكروفون مكتوم",

        (En, K::VoicePressToTalk) => "Hold to talk",
        (Es, K::VoicePressToTalk) => "Mantén para hablar",
        (Fr, K::VoicePressToTalk) => "Maintenir pour parler",
        (De, K::VoicePressToTalk) => "Halten zum Sprechen",
        (Pt, K::VoicePressToTalk) => "Segure para falar",
        (Ja, K::VoicePressToTalk) => "長押しで話す",
        (Ko, K::VoicePressToTalk) => "길게 눌러 말하기",
        (ZhHans, K::VoicePressToTalk) => "按住说话",
        (Ar, K::VoicePressToTalk) => "اضغط مطولًا للتحدث",

        (En, K::OverlayCaptureHidden) => "Overlay hidden from capture",
        (Es, K::OverlayCaptureHidden) => "Superposición oculta de la captura",
        (Fr, K::OverlayCaptureHidden) => "Superposition masquée lors de la capture",
        (De, K::OverlayCaptureHidden) => "Overlay vor Aufnahme verborgen",
        (Pt, K::OverlayCaptureHidden) => "Sobreposição oculta da captura",
        (Ja, K::OverlayCaptureHidden) => "オーバーレイをキャプチャから除外中",
        (Ko, K::OverlayCaptureHidden) => "캡처에서 오버레이 숨김",
        (ZhHans, K::OverlayCaptureHidden) => "已对截屏隐藏悬浮层",
        (Ar, K::OverlayCaptureHidden) => "الطبقة مخفية عن الالتقاط",

        (En, K::FleetTileCount) => "{count} targets",
        (Es, K::FleetTileCount) => "{count} objetivos",
        (Fr, K::FleetTileCount) => "{count} cibles",
        (De, K::FleetTileCount) => "{count} Ziele",
        (Pt, K::FleetTileCount) => "{count} alvos",
        (Ja, K::FleetTileCount) => "対象 {count} 件",
        (Ko, K::FleetTileCount) => "대상 {count}개",
        (ZhHans, K::FleetTileCount) => "{count} 个目标",
        (Ar, K::FleetTileCount) => "{count} أهداف",

        (En, K::ConfirmCancel) => "Cancel",
        (Es, K::ConfirmCancel) => "Cancelar",
        (Fr, K::ConfirmCancel) => "Annuler",
        (De, K::ConfirmCancel) => "Abbrechen",
        (Pt, K::ConfirmCancel) => "Cancelar",
        (Ja, K::ConfirmCancel) => "キャンセル",
        (Ko, K::ConfirmCancel) => "취소",
        (ZhHans, K::ConfirmCancel) => "取消",
        (Ar, K::ConfirmCancel) => "إلغاء",

        (En, K::ConfirmProceed) => "Confirm",
        (Es, K::ConfirmProceed) => "Confirmar",
        (Fr, K::ConfirmProceed) => "Confirmer",
        (De, K::ConfirmProceed) => "Bestätigen",
        (Pt, K::ConfirmProceed) => "Confirmar",
        (Ja, K::ConfirmProceed) => "確定",
        (Ko, K::ConfirmProceed) => "확인",
        (ZhHans, K::ConfirmProceed) => "确认",
        (Ar, K::ConfirmProceed) => "تأكيد",
    }
}

/// Extracts all `{slot}` names from a template string, rejecting malformed braces.
pub fn extract_template_slots(template: &str) -> Result<Vec<&str>, TemplateSlotError> {
    let mut slots = Vec::new();
    let bytes = template.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'{' => {
                let start = i + 1;
                let mut end = start;
                while end < bytes.len() && bytes[end] != b'}' {
                    if bytes[end] == b'{' {
                        return Err(TemplateSlotError);
                    }
                    end += 1;
                }
                if end >= bytes.len() || end == start {
                    return Err(TemplateSlotError);
                }
                let name = &template[start..end];
                if !name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
                    return Err(TemplateSlotError);
                }
                slots.push(name);
                i = end + 1;
            }
            b'}' => return Err(TemplateSlotError),
            _ => i += 1,
        }
    }
    Ok(slots)
}

/// Formats a localized message template in a single pass without recursive re-expansion of
/// substituted argument values.
pub fn format_msg(
    locale: Locale,
    key: UiMsgKey,
    args: &[(&str, &str)],
) -> Result<String, I18nError> {
    let template = translate(locale, key);
    let mut out = String::with_capacity(template.len() + 24);
    let bytes = template.as_bytes();
    let mut i = 0;
    let mut chunk_start = 0;

    while i < bytes.len() {
        match bytes[i] {
            b'{' => {
                out.push_str(&template[chunk_start..i]);
                let start = i + 1;
                let mut end = start;
                while end < bytes.len() && bytes[end] != b'}' {
                    if bytes[end] == b'{' {
                        return Err(I18nError::MalformedTemplate { key });
                    }
                    end += 1;
                }
                if end >= bytes.len() || end == start {
                    return Err(I18nError::MalformedTemplate { key });
                }
                let slot = &template[start..end];
                let val = args
                    .iter()
                    .find(|(k, _)| *k == slot)
                    .map(|(_, v)| *v)
                    .ok_or_else(|| I18nError::MissingSlot {
                        key,
                        slot: slot.to_owned(),
                    })?;
                out.push_str(val);
                i = end + 1;
                chunk_start = i;
            }
            b'}' => return Err(I18nError::MalformedTemplate { key }),
            _ => i += 1,
        }
    }
    out.push_str(&template[chunk_start..]);
    Ok(out)
}

/// Infallible convenience formatter that falls back to the raw template if a slot is omitted.
pub fn format_msg_lossy(locale: Locale, key: UiMsgKey, args: &[(&str, &str)]) -> String {
    format_msg(locale, key, args).unwrap_or_else(|_| translate(locale, key).to_owned())
}

/// 8-phase live action telemetry copy surfaced across the Studio HUD pill, phase banner,
/// and fleet tiles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActionPhase {
    Thinking,
    Locating,
    Moving,
    Clicking,
    Dragging,
    Scrolling,
    Typing,
    Checking,
}

impl ActionPhase {
    /// All 8 telemetry phases in canonical workflow order.
    pub const ALL: [Self; 8] = [
        Self::Thinking,
        Self::Locating,
        Self::Moving,
        Self::Clicking,
        Self::Dragging,
        Self::Scrolling,
        Self::Typing,
        Self::Checking,
    ];

    /// Corresponding compile-time [`UiMsgKey`].
    pub const fn msg_key(self) -> UiMsgKey {
        match self {
            Self::Thinking => UiMsgKey::PhaseThinking,
            Self::Locating => UiMsgKey::PhaseLocating,
            Self::Moving => UiMsgKey::PhaseMoving,
            Self::Clicking => UiMsgKey::PhaseClicking,
            Self::Dragging => UiMsgKey::PhaseDragging,
            Self::Scrolling => UiMsgKey::PhaseScrolling,
            Self::Typing => UiMsgKey::PhaseTyping,
            Self::Checking => UiMsgKey::PhaseChecking,
        }
    }

    /// Stable machine-readable snake_case slug.
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Thinking => "thinking",
            Self::Locating => "locating",
            Self::Moving => "moving",
            Self::Clicking => "clicking",
            Self::Dragging => "dragging",
            Self::Scrolling => "scrolling",
            Self::Typing => "typing",
            Self::Checking => "checking",
        }
    }

    /// Localized phase label.
    pub const fn label(self, locale: Locale) -> &'static str {
        translate(locale, self.msg_key())
    }

    /// Returns `true` when this phase injects desktop pointer or keyboard input.
    pub const fn is_mutating_input(self) -> bool {
        matches!(
            self,
            Self::Moving | Self::Clicking | Self::Dragging | Self::Scrolling | Self::Typing
        )
    }

    /// Formats localized `"Step {step}/{total}: {phase}"` progress copy.
    pub fn telemetry_line(self, locale: Locale, step: u32, total: u32) -> String {
        let mut step_buf = String::new();
        let mut total_buf = String::new();
        let _ = write!(step_buf, "{step}");
        let _ = write!(total_buf, "{total}");
        format_msg_lossy(
            locale,
            UiMsgKey::ActionProgress,
            &[
                ("step", &step_buf),
                ("total", &total_buf),
                ("phase", self.label(locale)),
            ],
        )
    }

    /// Formats localized `"{phase} in {app}: {target}"` telemetry copy with sanitized inputs.
    pub fn target_line(self, locale: Locale, app: &str, target: &str) -> String {
        let clean_app = sanitize_bidi_and_controls(app);
        let clean_target = sanitize_bidi_and_controls(target);
        format_msg_lossy(
            locale,
            UiMsgKey::TargetContext,
            &[
                ("phase", self.label(locale)),
                ("app", &clean_app),
                ("target", &clean_target),
            ],
        )
    }

    /// Maps a SkyStrike [`ActionCommand`] into its primary live telemetry [`ActionPhase`].
    pub fn from_action_command(cmd: &ActionCommand) -> Self {
        match cmd {
            ActionCommand::Move { .. }
            | ActionCommand::PointAt { .. }
            | ActionCommand::GameLook { .. } => Self::Moving,
            ActionCommand::Click { .. }
            | ActionCommand::DoubleClick { .. }
            | ActionCommand::RightClick { .. }
            | ActionCommand::ClickElement { .. }
            | ActionCommand::InvokeElement { .. } => Self::Clicking,
            ActionCommand::GroundClick { .. }
            | ActionCommand::Zoom { .. }
            | ActionCommand::Look { .. } => Self::Locating,
            ActionCommand::Drag { .. } | ActionCommand::Stroke { .. } => Self::Dragging,
            ActionCommand::Scroll { .. } | ActionCommand::AutoScroll { .. } => Self::Scrolling,
            ActionCommand::Type { .. }
            | ActionCommand::TypeElement { .. }
            | ActionCommand::Press { .. }
            | ActionCommand::GameHold { .. }
            | ActionCommand::ClipboardWrite { .. } => Self::Typing,
            ActionCommand::ClipboardRead
            | ActionCommand::ExpectWindow { .. }
            | ActionCommand::ExpectText { .. }
            | ActionCommand::ExpectGone { .. }
            | ActionCommand::ExpectChange { .. } => Self::Checking,
            ActionCommand::FocusWindow { .. }
            | ActionCommand::CloseWindow { .. }
            | ActionCommand::OpenUrl { .. }
            | ActionCommand::LaunchApp { .. }
            | ActionCommand::SetVolume { .. }
            | ActionCommand::ToggleMute
            | ActionCommand::MediaKey { .. }
            | ActionCommand::WindowSnap { .. }
            | ActionCommand::RunPowershellSafe { .. }
            | ActionCommand::TerminalExec { .. }
            | ActionCommand::BrowserAct { .. }
            | ActionCommand::Wait { .. }
            | ActionCommand::SetPlan { .. }
            | ActionCommand::CompletePlanStep { .. }
            | ActionCommand::SwitchMonitor { .. }
            | ActionCommand::Say { .. }
            | ActionCommand::DrawArrow { .. }
            | ActionCommand::DrawCircle { .. }
            | ActionCommand::DrawBox { .. }
            | ActionCommand::AskUser { .. }
            | ActionCommand::Done { .. } => Self::Thinking,
        }
    }
}

/// Visual reading direction detected from strong Unicode directional characters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TextDirection {
    #[default]
    Ltr,
    Rtl,
}

/// Returns `true` for Unicode BiDi formatting characters that can spoof visual order.
pub const fn is_bidi_control(c: char) -> bool {
    matches!(
        c,
        '\u{061C}'
            | '\u{200E}'
            | '\u{200F}'
            | '\u{202A}'..='\u{202E}'
            | '\u{2066}'..='\u{2069}'
    )
}

/// Strips BiDi spoofing overrides/isolates and C0/C1 control characters, normalizing ASCII
/// whitespace (`\r`, `\n`, `\t`) into single spaces for safe single-line captions.
pub fn sanitize_bidi_and_controls(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut prev_space = true;
    for ch in raw.chars() {
        if is_bidi_control(ch) {
            continue;
        }
        if matches!(ch, '\r' | '\n' | '\t' | ' ') {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
            continue;
        }
        if ch.is_control() {
            continue;
        }
        out.push(ch);
        prev_space = false;
    }
    while out.ends_with(' ') {
        out.pop();
    }
    out
}

/// Detects the paragraph base direction using the Unicode UAX #9 P2/P3 first-strong rule.
pub fn detect_text_direction(text: &str, fallback: TextDirection) -> TextDirection {
    for ch in text.chars() {
        if is_strong_rtl(ch) {
            return TextDirection::Rtl;
        }
        if is_strong_ltr(ch) {
            return TextDirection::Ltr;
        }
    }
    fallback
}

const fn is_strong_rtl(c: char) -> bool {
    let u = c as u32;
    matches!(
        u,
        0x0590..=0x05FF // Hebrew
            | 0x0600..=0x06FF // Arabic
            | 0x0700..=0x074F // Syriac
            | 0x0750..=0x077F // Arabic Supplement
            | 0x0780..=0x07BF // Thaana
            | 0x08A0..=0x08FF // Arabic Extended-A
            | 0xFB1D..=0xFDFF // Hebrew/Arabic Presentation Forms-A
            | 0xFE70..=0xFEFF // Arabic Presentation Forms-B
    )
}

const fn is_strong_ltr(c: char) -> bool {
    let u = c as u32;
    matches!(
        u,
        0x0041..=0x005A // A-Z
            | 0x0061..=0x007A // a-z
            | 0x00C0..=0x024F // Latin Extended
            | 0x0370..=0x052F // Greek & Cyrillic
            | 0x3040..=0x30FF // Hiragana & Katakana
            | 0x3400..=0x9FFF // CJK Unified Ideographs
            | 0xAC00..=0xD7AF // Hangul Syllables
    )
}

/// Approximates monospace/compact terminal display column width (East Asian Wide/Fullwidth = 2,
/// combining marks & zero-width joiners = 0, ordinary glyphs = 1).
pub fn display_width(text: &str) -> usize {
    let mut cols = 0usize;
    for ch in text.chars() {
        if is_combining_or_extend(ch) || is_bidi_control(ch) || ch == '\u{200D}' || ch.is_control()
        {
            continue;
        }
        cols += if is_wide_char(ch) { 2 } else { 1 };
    }
    cols
}

const fn is_wide_char(c: char) -> bool {
    let u = c as u32;
    matches!(
        u,
        0x1100..=0x115F
            | 0x2E80..=0x303E
            | 0x3040..=0xA4CF
            | 0xAC00..=0xD7A3
            | 0xF900..=0xFAFF
            | 0xFE10..=0xFE6F
            | 0xFF01..=0xFF60
            | 0xFFE0..=0xFFE6
            | 0x1F300..=0x1FAFF
    )
}

const fn is_regional_indicator(c: char) -> bool {
    matches!(c as u32, 0x1F1E6..=0x1F1FF)
}

const fn is_skin_tone_modifier(c: char) -> bool {
    matches!(c as u32, 0x1F3FB..=0x1F3FF)
}

const fn is_combining_or_extend(c: char) -> bool {
    let u = c as u32;
    matches!(
        u,
        0x0300..=0x036F // Combining Diacritical Marks
            | 0x0483..=0x0489 // Cyrillic combining
            | 0x0591..=0x05BD // Hebrew points
            | 0x0610..=0x061A // Arabic honorifics
            | 0x064B..=0x065F // Arabic harakat (Fatha, Tanwin, Shadda, etc.)
            | 0x0670 // Arabic superscript alef
            | 0x06D6..=0x06ED // Arabic Quranic marks
            | 0x0900..=0x0903
            | 0x093A..=0x094F
            | 0x0951..=0x0957
            | 0x0E31
            | 0x0E34..=0x0E3A
            | 0x0E47..=0x0E4E
            | 0x1AB0..=0x1AFF
            | 0x1DC0..=0x1DFF
            | 0x20D0..=0x20FF // Combining marks for symbols
            | 0xFE00..=0xFE0F // Variation Selectors
            | 0xFE20..=0xFE2F // Combining Half Marks
            | 0xE0020..=0xE007F // Tag characters (subdivision flags)
            | 0xE0100..=0xE01EF // Variation Selectors Supplement
    ) || is_skin_tone_modifier(c)
}

const fn is_hangul_l(c: char) -> bool {
    matches!(c as u32, 0x1100..=0x115F | 0xA960..=0xA97C)
}

const fn is_hangul_v(c: char) -> bool {
    matches!(c as u32, 0x1160..=0x11A7 | 0xD7B0..=0xD7C6)
}

const fn is_hangul_t(c: char) -> bool {
    matches!(c as u32, 0x11A8..=0x11FF | 0xD7CB..=0xD7FB)
}

const fn is_hangul_lv(c: char) -> bool {
    let u = c as u32;
    u >= 0xAC00 && u <= 0xD7A3 && (u - 0xAC00).is_multiple_of(28)
}

const fn is_hangul_lvt(c: char) -> bool {
    let u = c as u32;
    u >= 0xAC00 && u <= 0xD7A3 && !(u - 0xAC00).is_multiple_of(28)
}

/// Splits `text` into Unicode extended grapheme cluster slices without external crates.
///
/// Preserves CRLF pairs, combining diacritics and Arabic harakat, variation selectors,
/// emoji skin-tone modifiers, ZWJ emoji sequences, regional-indicator flag pairs, and
/// Hangul Jamo syllables.
pub fn split_graphemes(text: &str) -> Vec<&str> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    if chars.is_empty() {
        return Vec::new();
    }

    let mut result = Vec::with_capacity(chars.len());
    let mut start_idx = 0usize;
    let mut i = 1usize;
    let mut ri_run = usize::from(is_regional_indicator(chars[0].1));

    while i < chars.len() {
        let prev = chars[i - 1].1;
        let curr = chars[i].1;

        let join = if prev == '\r' && curr == '\n' {
            true
        } else if prev == '\r' || prev == '\n' || curr == '\r' || curr == '\n' {
            false
        } else {
            curr == '\u{200D}'
                || prev == '\u{200D}'
                || is_combining_or_extend(curr)
                || (is_regional_indicator(prev) && is_regional_indicator(curr) && ri_run % 2 == 1)
                || (is_hangul_l(prev)
                    && (is_hangul_l(curr)
                        || is_hangul_v(curr)
                        || is_hangul_lv(curr)
                        || is_hangul_lvt(curr)))
                || ((is_hangul_lv(prev) || is_hangul_v(prev))
                    && (is_hangul_v(curr) || is_hangul_t(curr)))
                || ((is_hangul_lvt(prev) || is_hangul_t(prev)) && is_hangul_t(curr))
        };

        if join {
            if is_regional_indicator(curr) {
                ri_run += 1;
            } else {
                ri_run = 0;
            }
        } else {
            result.push(&text[chars[start_idx].0..chars[i].0]);
            start_idx = i;
            ri_run = usize::from(is_regional_indicator(curr));
        }
        i += 1;
    }

    result.push(&text[chars[start_idx].0..]);
    result
}

/// Returns the trailing slice of at most `max_graphemes` extended grapheme clusters and
/// whether older leading graphemes were clipped.
pub fn grapheme_tail(text: &str, max_graphemes: usize) -> (&str, bool) {
    if max_graphemes == 0 || text.is_empty() {
        return ("", !text.is_empty());
    }
    let clusters = split_graphemes(text);
    if clusters.len() <= max_graphemes {
        return (text, false);
    }
    let keep_from = clusters.len() - max_graphemes;
    let first_kept = clusters[keep_from];
    // Compute byte offset of `first_kept` inside `text` via pointer offset (both borrow `text`).
    let offset = first_kept.as_ptr() as usize - text.as_ptr() as usize;
    (&text[offset..], true)
}

/// Snapshot view emitted by [`VoiceLine::view`] for HUD and overlay rendering.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VoiceLineView {
    pub text: String,
    pub grapheme_count: usize,
    pub truncated: bool,
    pub direction: TextDirection,
    pub suppressed: bool,
}

impl VoiceLineView {
    /// Returns the caption text wrapped in Unicode First-Strong Isolate (`FSI`..`PDI`)
    /// markers so RTL/mixed captions render cleanly inside LTR or RTL HUD containers.
    pub fn isolated_display(&self) -> String {
        if self.text.is_empty() {
            return String::new();
        }
        let prefix = if self.truncated { "…" } else { "" };
        format!("\u{2068}{prefix}{}\u{2069}", self.text)
    }
}

/// BiDi-safe, extended-grapheme-bounded rolling voice caption buffer (`96` graphemes by default)
/// with fail-closed auto-suppression whenever a password field holds keyboard focus.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VoiceLine {
    buffer: String,
    truncated: bool,
    password_focused: bool,
    locale: Locale,
    max_graphemes: usize,
}

impl Default for VoiceLine {
    fn default() -> Self {
        Self::new(Locale::En)
    }
}

impl VoiceLine {
    /// Creates a new [`VoiceLine`] bounded to [`VOICE_LINE_MAX_GRAPHEMES`] (`96`).
    pub fn new(locale: Locale) -> Self {
        Self::with_max_graphemes(locale, VOICE_LINE_MAX_GRAPHEMES)
    }

    /// Creates a [`VoiceLine`] with a custom grapheme cap (clamped to `>= 1`).
    pub fn with_max_graphemes(locale: Locale, max_graphemes: usize) -> Self {
        Self {
            buffer: String::new(),
            truncated: false,
            password_focused: false,
            locale,
            max_graphemes: max_graphemes.max(1),
        }
    }

    /// Updates active UI locale used for default direction fallback and suppression notices.
    pub fn set_locale(&mut self, locale: Locale) {
        self.locale = locale;
    }

    /// Returns the active locale.
    pub const fn locale(&self) -> Locale {
        self.locale
    }

    /// Returns `true` when password focus is active and captions are suppressed.
    pub const fn is_password_suppressed(&self) -> bool {
        self.password_focused
    }

    /// Updates password-focus state.
    ///
    /// Entering password focus immediately wipes any buffered dictation text so secrets
    /// cannot remain visible or resurface after focus leaves the password field.
    pub fn set_password_focus(&mut self, focused: bool) {
        self.password_focused = focused;
        if focused {
            self.clear();
        }
    }

    /// Clears the current caption buffer and truncation flag.
    pub fn clear(&mut self) {
        self.buffer.clear();
        self.truncated = false;
    }

    /// Replaces the live transcript with `text`, sanitizing BiDi/control characters and
    /// keeping only the trailing `max_graphemes` extended grapheme clusters.
    ///
    /// Silently dropped while `password_focused == true`.
    pub fn set_transcript(&mut self, text: &str) {
        if self.password_focused {
            self.clear();
            return;
        }
        let sanitized = sanitize_bidi_and_controls(text);
        let (tail, was_truncated) = grapheme_tail(&sanitized, self.max_graphemes);
        self.buffer.clear();
        self.buffer.push_str(tail);
        self.truncated = was_truncated;
    }

    /// Appends an incremental dictation fragment to the rolling caption line.
    ///
    /// Silently dropped while `password_focused == true`.
    pub fn push_partial(&mut self, fragment: &str) {
        if self.password_focused {
            self.clear();
            return;
        }
        let clean = sanitize_bidi_and_controls(fragment);
        if clean.is_empty() {
            return;
        }
        let combined = if self.buffer.is_empty() {
            clean
        } else {
            format!("{} {clean}", self.buffer)
        };
        let (tail, was_truncated) = grapheme_tail(&combined, self.max_graphemes);
        let previously_truncated = self.truncated;
        self.buffer = tail.to_owned();
        self.truncated = previously_truncated || was_truncated;
    }

    /// Returns the localized notice explaining why captions are hidden during password focus.
    pub const fn suppressed_notice(&self) -> &'static str {
        translate(self.locale, UiMsgKey::VoicePasswordSuppressed)
    }

    /// Returns the current renderable view, guaranteed empty and `suppressed = true` whenever
    /// password focus is active.
    pub fn view(&self) -> VoiceLineView {
        if self.password_focused {
            return VoiceLineView {
                text: String::new(),
                grapheme_count: 0,
                truncated: false,
                direction: self.locale.direction(),
                suppressed: true,
            };
        }
        let grapheme_count = split_graphemes(&self.buffer).len();
        let direction = detect_text_direction(&self.buffer, self.locale.direction());
        VoiceLineView {
            text: self.buffer.clone(),
            grapheme_count,
            truncated: self.truncated,
            direction,
            suppressed: false,
        }
    }

    /// Returns the live tail text when visible and non-empty, or `None` when empty or suppressed.
    pub fn visible_tail(&self) -> Option<&str> {
        if self.password_focused || self.buffer.is_empty() {
            None
        } else {
            Some(&self.buffer)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalog_covers_all_9_locales_and_keys_non_empty() {
        assert_eq!(Locale::ALL.len(), 9);
        for locale in Locale::ALL {
            for &key in UiMsgKey::ALL {
                let text = translate(locale, key);
                assert!(
                    !text.trim().is_empty(),
                    "empty translation for {locale:?} / {key:?}"
                );
                assert!(
                    !text.chars().any(|c| c.is_control() || is_bidi_control(c)),
                    "control or bidi override found in {locale:?} / {key:?}: {text:?}"
                );
            }
        }
    }

    #[test]
    fn catalog_slot_multisets_match_english_and_expected_spec() {
        for &key in UiMsgKey::ALL {
            let mut expected: Vec<&str> = key.expected_slots().to_vec();
            expected.sort_unstable();

            let mut en_slots =
                extract_template_slots(translate(Locale::En, key)).expect("valid EN template");
            en_slots.sort_unstable();
            assert_eq!(en_slots, expected, "EN slots mismatch for {key:?}");

            for locale in Locale::ALL {
                let raw = translate(locale, key);
                let mut slots = extract_template_slots(raw).unwrap_or_else(|e| {
                    panic!("malformed braces in {locale:?}/{key:?} ({e}): {raw}")
                });
                slots.sort_unstable();
                assert_eq!(
                    slots, expected,
                    "slot multiset drift in {locale:?}/{key:?}: got {slots:?}, expected {expected:?}"
                );
            }
        }
    }

    #[test]
    fn catalog_compact_width_budgets_hold_across_all_9_locales() {
        for &key in UiMsgKey::ALL {
            let Some(max_cols) = key.max_compact_cols() else {
                continue;
            };
            for locale in Locale::ALL {
                let text = translate(locale, key);
                let cols = display_width(text);
                assert!(
                    cols <= max_cols,
                    "{locale:?}/{key:?} ({text:?}) width {cols} exceeds compact budget {max_cols}"
                );
            }
        }
    }

    #[test]
    fn format_msg_is_single_pass_and_rejects_missing_slots() {
        let rendered = format_msg(
            Locale::En,
            UiMsgKey::TargetContext,
            &[
                ("phase", "Clicking"),
                ("app", "{target}"),
                ("target", "Save"),
            ],
        )
        .expect("all slots supplied");
        // Argument value `{target}` inside `app` must NOT be re-expanded.
        assert_eq!(rendered, "Clicking in {target}: Save");

        let err = format_msg(Locale::Ja, UiMsgKey::ActionProgress, &[("step", "1")])
            .expect_err("missing total/phase");
        assert!(matches!(err, I18nError::MissingSlot { .. }));
    }

    #[test]
    fn locale_tag_parsing_and_properties() {
        assert_eq!(Locale::from_tag("en-US"), Some(Locale::En));
        assert_eq!(Locale::from_tag("zh_CN.UTF-8"), Some(Locale::ZhHans));
        assert_eq!(Locale::from_tag("ar-SA"), Some(Locale::Ar));
        assert_eq!(Locale::from_tag("ja_JP"), Some(Locale::Ja));
        assert_eq!(Locale::from_tag("ko-KR"), Some(Locale::Ko));
        assert_eq!(Locale::from_tag("pt-BR"), Some(Locale::Pt));
        assert_eq!(Locale::from_tag("de-AT@euro"), Some(Locale::De));
        assert_eq!(Locale::from_tag("fr-CA"), Some(Locale::Fr));
        assert_eq!(Locale::from_tag("es-MX"), Some(Locale::Es));
        assert_eq!(Locale::from_tag("xx-ZZ"), None);
        assert_eq!(Locale::resolve_tag("xx-ZZ"), Locale::En);

        assert!(Locale::Ar.is_rtl());
        assert!(!Locale::En.is_rtl());
        assert!(Locale::Ja.is_cjk());
        assert!(Locale::Ko.is_cjk());
        assert!(Locale::ZhHans.is_cjk());
    }

    #[test]
    fn action_phase_covers_all_8_phases_and_commands() {
        assert_eq!(ActionPhase::ALL.len(), 8);
        for phase in ActionPhase::ALL {
            let line = phase.telemetry_line(Locale::En, 2, 5);
            assert!(line.contains("2/5"));
            assert!(line.contains(phase.label(Locale::En)));
            assert!(!phase.slug().is_empty());
        }
        assert_eq!(
            ActionPhase::from_action_command(&ActionCommand::Click {
                x: 10,
                y: 20,
                button: crate::types::MouseButton::Left,
                count: 1,
            }),
            ActionPhase::Clicking
        );
        assert_eq!(
            ActionPhase::from_action_command(&ActionCommand::GroundClick {
                query: "Save".into(),
                button: crate::types::MouseButton::Left,
                count: 1,
            }),
            ActionPhase::Locating
        );
        assert_eq!(
            ActionPhase::from_action_command(&ActionCommand::Drag {
                x1: 0,
                y1: 0,
                x2: 10,
                y2: 10,
            }),
            ActionPhase::Dragging
        );
        assert_eq!(
            ActionPhase::from_action_command(&ActionCommand::Scroll {
                x: None,
                y: None,
                dx: 0,
                dy: -120,
            }),
            ActionPhase::Scrolling
        );
        assert_eq!(
            ActionPhase::from_action_command(&ActionCommand::Type {
                text: "hello".into(),
            }),
            ActionPhase::Typing
        );
        assert_eq!(
            ActionPhase::from_action_command(&ActionCommand::ClipboardRead),
            ActionPhase::Checking
        );
        assert!(ActionPhase::Typing.is_mutating_input());
        assert!(!ActionPhase::Thinking.is_mutating_input());
        assert!(!ActionPhase::Checking.is_mutating_input());
    }

    #[test]
    fn voice_line_enforces_96_grapheme_tail_without_splitting_clusters() {
        let mut line = VoiceLine::new(Locale::En);
        // Build 110 complex graphemes: combining accents, ZWJ family emoji, flags, CJK, and ASCII.
        let mut units = Vec::new();
        for i in 0..110 {
            match i % 5 {
                0 => units.push("e\u{0301}"), // e + acute accent
                1 => units.push("\u{1F468}\u{200D}\u{1F469}\u{200D}\u{1F467}"), // ZWJ family
                2 => units.push("\u{1F1FA}\u{1F1F8}"), // US flag pair
                3 => units.push("漢"),        // CJK ideograph
                _ => units.push("A"),         // ASCII
            }
        }
        let full: String = units.concat();
        line.set_transcript(&full);

        let view = line.view();
        assert_eq!(view.grapheme_count, VOICE_LINE_MAX_GRAPHEMES);
        assert!(view.truncated);
        assert!(!view.suppressed);

        let expected_tail: String = units[110 - VOICE_LINE_MAX_GRAPHEMES..].concat();
        assert_eq!(view.text, expected_tail);
        assert!(view.isolated_display().starts_with("\u{2068}…"));
        assert!(view.isolated_display().ends_with('\u{2069}'));
    }

    #[test]
    fn voice_line_strips_bidi_spoofing_and_detects_rtl() {
        let mut line = VoiceLine::new(Locale::En);
        line.set_transcript("open \u{202E}gpj.exe\u{202C}\nnow\t\u{0007}please");
        let view = line.view();
        assert_eq!(view.text, "open gpj.exe now please");
        assert_eq!(view.direction, TextDirection::Ltr);
        assert!(!view.text.chars().any(is_bidi_control));

        line.set_transcript("مرحبا بالعالم");
        let rtl_view = line.view();
        assert_eq!(rtl_view.direction, TextDirection::Rtl);
        assert_eq!(rtl_view.text, "مرحبا بالعالم");
    }

    #[test]
    fn voice_line_password_focus_wipes_and_suppresses_fail_closed() {
        let mut line = VoiceLine::new(Locale::En);
        line.set_transcript("open settings");
        assert_eq!(line.visible_tail(), Some("open settings"));

        // Focusing a password field wipes prior text immediately.
        line.set_password_focus(true);
        assert!(line.is_password_suppressed());
        assert_eq!(line.visible_tail(), None);
        assert!(line.view().suppressed);
        assert!(line.view().text.is_empty());

        // Incoming dictation during password focus is discarded completely.
        line.set_transcript("my-super-secret-passphrase");
        line.push_partial("12345");
        assert_eq!(line.visible_tail(), None);
        assert!(line.view().text.is_empty());

        // Leaving password focus must NOT resurrect suppressed text.
        line.set_password_focus(false);
        assert!(!line.is_password_suppressed());
        assert_eq!(line.visible_tail(), None);
        assert!(line.view().text.is_empty());

        // New non-secret speech resumes normally.
        line.push_partial("scroll down");
        assert_eq!(line.visible_tail(), Some("scroll down"));
    }

    #[test]
    fn grapheme_segmentation_preserves_hangul_jamo_skin_tones_and_crlf() {
        let sample = "a\r\n\u{1F44B}\u{1F3FD}\u{1100}\u{1161}\u{11A8}b";
        let clusters = split_graphemes(sample);
        assert_eq!(
            clusters,
            vec![
                "a",
                "\r\n",
                "\u{1F44B}\u{1F3FD}",
                "\u{1100}\u{1161}\u{11A8}",
                "b"
            ]
        );
        let (tail, truncated) = grapheme_tail(sample, 3);
        assert!(truncated);
        assert_eq!(tail, "\u{1F44B}\u{1F3FD}\u{1100}\u{1161}\u{11A8}b");
    }

    #[test]
    fn voice_line_incremental_push_partial_rolls_cleanly_at_96_graphemes() {
        let mut line = VoiceLine::new(Locale::En);
        for i in 0..30 {
            line.push_partial(&format!("word{i:02}"));
        }
        let view = line.view();
        assert_eq!(view.grapheme_count, VOICE_LINE_MAX_GRAPHEMES);
        assert!(view.truncated);
        assert!(view.text.ends_with("word29"));
    }
}
