//! System OS permission/UAC prompt detection and safe-pause guard.
//!
//! Pure-Rust clean-room rewrite of Freefall's `safety/permission_prompts.py`
//! (along with the text-normalization readings from `decide/local.py` and the
//! `permission_target` / `permission_check` safe-pause logic from
//! `safety/gate.py` plus `host_names` from `safety/system_items.py`).
//!
//! System privacy prompts (macOS TCC dialogs, Windows UAC `consent.exe`, Linux
//! desktop portals and polkit agents) and System Settings Privacy & Security
//! toggles belong strictly to the user, never the agent:
//! - Any action while a system prompt host is in front (or is the session's
//!   target app) pauses immediately.
//! - Pressing a switch/checkbox/toggle/radio or an Allow/Deny/OK/Add/Remove
//!   button inside System Settings while a privacy pane is visible pauses.
//! - Prompt text alone never triggers a pause (a website's or app's own cookie
//!   or location dialog belongs to that app).
//! - When paused, the guard emits [`PermissionPromptVerdict::PauseConfirm`]
//!   if the user's own request explicitly names that permission kind (or a
//!   permission word when the kind is unknown), and
//!   [`PermissionPromptVerdict::PauseRefuse`] otherwise.
//!
//! Matching runs over normalized Unicode readings (invisible format marks
//! dropped, compatibility forms folded, case folded, optional diacritic
//! stripping, and Cyrillic/Greek lookalike folding), matching Freefall's risk
//! checker across all 16 shipped languages.

use std::sync::OnceLock;

use regex_automata::meta::Regex;
use serde::{Deserialize, Serialize};

/// Maximum number of Unicode scalar values inspected per string when matching
/// prompt text, pane names, control names, or user requests.
pub const MAX_INSPECT_CHARS: usize = 600;

/// System permission/UAC prompt host names (lower-case, no path, no `.exe`).
pub const PROMPT_APPS: &[&str] = &[
    // macOS TCC & notification prompt hosts
    "com.apple.usernotificationcenter",
    "usernotificationcenter",
    "com.apple.coreservices.uiagent",
    "com.apple.coreservicesuiagent",
    "coreservicesuiagent",
    "com.apple.tccd",
    "com.apple.universalaccessauthwarn",
    "universalaccessauthwarn",
    // Windows: User Account Control (UAC) consent prompt
    "consent",
    // Linux: desktop portals' permission dialogs and polkit agents
    "xdg-desktop-portal-gnome",
    "xdg-desktop-portal-gtk",
    "xdg-desktop-portal-kde",
    "xdg-desktop-portal-wlr",
    "polkit-gnome-authentication-agent-1",
    "polkit-kde-authentication-agent-1",
    "polkit-mate-authentication-agent-1",
    "lxpolkit",
    "gcr-prompter",
];

/// System Settings / System Preferences host names (lower-case, no path, no `.exe`).
pub const SETTINGS_APPS: &[&str] = &[
    "com.apple.systempreferences",
    "com.apple.settings",
    "system settings",
    "system preferences",
    "systempreferences",
];

/// Accessibility roles that grant or withhold access in a privacy pane.
pub const GRANT_ROLES: &[&str] = &[
    "checkbox",
    "switch",
    "toggle",
    "togglebutton",
    "toggle button",
    "radiobutton",
    "radio button",
];

/// Canonical permission access kinds in exact Freefall precedence order.
pub const PERMISSION_KINDS: &[&str] = &[
    "local network",
    "automation",
    "accessibility",
    "screen recording",
    "input monitoring",
    "camera",
    "microphone",
    "contacts",
    "calendars",
    "reminders",
    "photos",
    "location",
    "files and folders",
    "bluetooth",
    "notifications",
    "speech recognition",
];

const PROMPT_TEXT_PATTERNS: &[&str] = &[
    // en
    r"\bwould like to (?:access|find|connect|control|record|receive|use|discover|send you|administer)\b",
    r"\bwants? (?:to )?(?:access|control|find|use|record)\b",
    r"\baccess to control\b",
    r"\bis requesting access\b",
    r"\brequests? access\b",
    r"\bwould like permission\b",
    r"\bfind (?:and connect to )?devices on (?:your )?local networks?\b",
    r"\bwould like to (?:find|discover) devices\b",
    r"\bkeystrokes from any application\b",
    r"\brecord this computer'?s screen\b",
    // de
    r"mochte auf .+ zugreifen",
    r"mochte .+ steuern",
    r"mochte .+ (?:aufnehmen|finden|verwenden|empfangen)",
    r"gerate (?:in|im) (?:deinem |ihrem )?lokalen netzwerk",
    r"bittet um zugriff",
    // fr
    r"souhaite (?:acceder|controler|enregistrer|trouver|utiliser)",
    r"voudrait (?:acceder|controler|enregistrer|trouver|utiliser)",
    r"demande l'acces",
    r"appareils (?:sur|de) (?:vos |votre )?reseaux? locaux?",
    // es
    r"(?:quiere|desea|solicita) (?:acceder|controlar|grabar|encontrar|usar|acceso)",
    r"dispositivos (?:en|de) (?:las |la |tus )?redes? locales?",
    // pt
    r"(?:deseja|gostaria de|quer|solicita) (?:acessar|controlar|gravar|encontrar|usar|acesso)",
    r"dispositivos (?:em|nas|na) (?:suas |sua )?redes? locais?",
    // it
    r"(?:vorrebbe|desidera|vuole|richiede di) (?:accedere|controllare|registrare|trovare|usare)",
    r"dispositivi (?:sulle|nelle|sulla) (?:tue )?reti? local[ei]",
    // nl
    r"wil (?:toegang|.+ bedienen|.+ opnemen|.+ vinden)",
    r"apparaten (?:op|in) (?:je |uw )?lokale netwerken",
    // pl
    r"chce (?:uzyskac dostep|sterowac|nagrywac|znajdowac|uzywac)",
    r"urzadzenia w sieciach lokalnych",
    // tr
    r"(?:erismek|denetlemek|kaydetmek|bulmak|kullanmak) istiyor",
    r"yerel ag(?:lardaki|daki) ayg[iı]tlar",
    // ru
    r"(?:запрашивает|просит|хочет получить) доступ",
    r"хочет (?:управлять|записывать|находить|использовать)",
    r"устройства в локальных сетях",
    // uk
    r"(?:запитує|просить|хоче отримати) доступ",
    r"хоче (?:керувати|записувати|знаходити|використовувати)",
    r"пристрої в локальних мережах",
    // ar
    r"(?:يريد|يرغب في|يطلب) (?:.+ )?(?:الوصول|التحكم|تسجيل|العثور|استخدام)",
    r"الأجهزة (?:على|في) الشبكات المحلية",
    // hi
    r"(?:एक्सेस|नियंत्रित|रिकॉर्ड) करना चाहता",
    r"एक्सेस का अनुरोध",
    r"लोकल नेटवर्क",
    // zh
    r"想要(?:访问|訪問|取用|控制|录制|錄製|查找|尋找|使用)",
    r"请求访问",
    r"要求取用",
    r"本地网络上的设备",
    r"區域網路上的裝置",
    // ja
    r"アクセスしようとしています",
    r"へのアクセスを求めています",
    r"制御しようとしています",
    r"ローカルネットワーク上のデバイス",
    // ko
    r"접근하려고 합니다",
    r"접근을 요청",
    r"제어하려고 합니다",
    r"로컬 네트워크(?:에서|의) 기기",
];

const PRIVACY_PANE_PATTERNS: &[&str] = &[
    r"\bprivacy (?:&|and) security\b",
    r"\bprivacy\b",
    r"datenschutz",
    r"confidentialite",
    r"privacidad",
    r"privacidade",
    r"\bprivacy e sicurezza\b",
    r"riservatezza",
    r"\bprivacy en beveiliging\b",
    r"prywatnosc",
    r"gizlilik",
    r"конфиденциальность",
    r"конфіденційність",
    r"الخصوصية",
    r"गोपनीयता",
    r"隐私",
    r"隱私",
    r"プライバシー",
    r"개인정보",
];

const KIND_SPECS: &[(&str, &[&str])] = &[
    (
        "local network",
        &[
            r"local networks?",
            r"network devices",
            r"lokalen? netzwerk",
            r"reseaux? locaux?",
            r"reseau local",
            r"redes? locales?",
            r"redes? locais?",
            r"reti? local[ei]",
            r"lokale netwerk",
            r"siec\w* lokaln",
            r"yerel ag",
            r"локальн\w* сет",
            r"локальн\w* мереж",
            r"الشبكات? المحلية",
            r"लोकल नेटवर्क",
            r"本地网络",
            r"區域網路",
            r"ローカルネットワーク",
            r"로컬 네트워크",
        ],
    ),
    (
        "automation",
        &[
            r"\baccess to control\b",
            r"\bcontrol\b",
            r"\bautomation\b",
            r"apple ?events?",
            r"steuern",
            r"automatisierung",
            r"controler",
            r"controlar",
            r"controllare",
            r"automazione",
            r"automatizacion",
            r"automacao",
            r"bedienen",
            r"automatisering",
            r"sterowac",
            r"automatyzacj",
            r"denetle",
            r"otomasyon",
            r"управля",
            r"автоматизац",
            r"керува",
            r"التحكم",
            r"नियंत्रित",
            r"ऑटोमेशन",
            r"控制",
            r"自动化",
            r"自動化",
            r"制御",
            r"オートメーション",
            r"제어",
            r"자동화",
        ],
    ),
    (
        "accessibility",
        &[
            r"accessibility",
            r"bedienungshilfen",
            r"accessibilite",
            r"accesibilidad",
            r"acessibilidade",
            r"accessibilita",
            r"toegankelijkheid",
            r"dostepnosc",
            r"erisilebilirlik",
            r"универсальный доступ",
            r"універсальний доступ",
            r"تسهيلات الاستخدام",
            r"सुलभता",
            r"辅助功能",
            r"輔助使用",
            r"アクセシビリティ",
            r"손쉬운 사용",
        ],
    ),
    (
        "screen recording",
        &[
            r"screen (?:and system audio )?recording",
            r"record (?:this computer'?s |the |my )?screen",
            r"bildschirmaufnahme",
            r"enregistrement de l'ecran",
            r"grabacion de (?:la )?pantalla",
            r"gravacao (?:da|de) tela",
            r"registrazione (?:dello )?schermo",
            r"schermopname",
            r"nagrywanie ekranu",
            r"ekran kaydi",
            r"запись (?:содержимого )?экрана",
            r"запис (?:вмісту )?екрана",
            r"تسجيل الشاشة",
            r"स्क्रीन रिकॉर्डिंग",
            r"录屏",
            r"屏幕录制",
            r"螢幕錄製",
            r"画面収録",
            r"화면 기록",
        ],
    ),
    (
        "input monitoring",
        &[
            r"input monitoring",
            r"keystrokes",
            r"eingabeuberwachung",
            r"surveillance de l'entree",
            r"supervision de entrada",
            r"monitoramento de entrada",
            r"monitoraggio input",
            r"invoermonitoring",
            r"monitorowanie wejscia",
            r"girdi izleme",
            r"мониторинг ввода",
            r"моніторинг вводу",
            r"مراقبة الإدخال",
            r"इनपुट मॉनिटरिंग",
            r"输入监控",
            r"輸入監控",
            r"入力監視",
            r"입력 모니터링",
        ],
    ),
    (
        "camera",
        &[
            r"\bcamera\b",
            r"kamera",
            r"camara",
            r"fotocamera",
            r"камер",
            r"الكاميرا",
            r"कैमरा",
            r"摄像头",
            r"相機",
            r"カメラ",
            r"카메라",
        ],
    ),
    (
        "microphone",
        &[
            r"microphone",
            r"\bmic\b",
            r"mikrofon",
            r"microfono",
            r"microfone",
            r"microfoon",
            r"микрофон",
            r"мікрофон",
            r"الميكروفون",
            r"माइक्रोफ़ोन",
            r"麦克风",
            r"麥克風",
            r"マイク",
            r"마이크",
        ],
    ),
    (
        "contacts",
        &[
            r"contacts?",
            r"kontakte",
            r"contactos",
            r"contatos",
            r"contatti",
            r"kontakty",
            r"kisiler",
            r"контакт",
            r"جهات الاتصال",
            r"संपर्क",
            r"通讯录",
            r"聯絡人",
            r"連絡先",
            r"연락처",
        ],
    ),
    (
        "calendars",
        &[
            r"calendars?",
            r"kalender",
            r"calendriers?",
            r"calendarios?",
            r"calendari",
            r"kalendarz",
            r"takvim",
            r"календар",
            r"التقويم",
            r"कैलेंडर",
            r"日历",
            r"行事曆",
            r"カレンダー",
            r"캘린더",
        ],
    ),
    (
        "reminders",
        &[
            r"reminders?",
            r"erinnerungen",
            r"rappels",
            r"recordatorios",
            r"lembretes",
            r"promemoria",
            r"herinneringen",
            r"przypomnienia",
            r"anımsatıcılar",
            r"напоминани",
            r"нагадуван",
            r"التذكيرات",
            r"रिमाइंडर",
            r"提醒事项",
            r"提醒事項",
            r"リマインダー",
            r"미리 알림",
        ],
    ),
    (
        "photos",
        &[
            r"\bphotos?\b",
            r"fotos",
            r"\bfoto\b",
            r"photothek",
            r"zdjecia",
            r"fotograflar",
            r"фото",
            r"الصور",
            r"फ़ोटो",
            r"照片",
            r"写真",
            r"사진",
        ],
    ),
    (
        "location",
        &[
            r"location",
            r"standort",
            r"localisation",
            r"ubicacion",
            r"localizacao",
            r"localizzazione",
            r"locatie",
            r"lokalizacj",
            r"konum",
            r"геолокац",
            r"местоположен",
            r"місцезнаходжен",
            r"الموقع",
            r"स्थान",
            r"定位",
            r"位置",
            r"위치",
        ],
    ),
    (
        "files and folders",
        &[
            r"files? (?:and|&) folders?",
            r"\bfolders?\b",
            r"\bfiles?\b",
            r"\bdesktop\b",
            r"\bdocuments\b",
            r"\bdownloads\b",
            r"full disk access",
            r"removable volumes?",
            r"network volumes?",
            r"\bdisk\b",
            r"dateien",
            r"ordner",
            r"schreibtisch",
            r"dokumente",
            r"festplattenvollzugriff",
            r"fichiers",
            r"dossiers?",
            r"bureau",
            r"archivos",
            r"carpetas?",
            r"escritorio",
            r"arquivos",
            r"pastas?",
            r"mesa",
            r"cartelle",
            r"scrivania",
            r"bestanden",
            r"mappen",
            r"bureaublad",
            r"pliki",
            r"foldery",
            r"biurko",
            r"dosyalar",
            r"klasorler",
            r"masaustu",
            r"файл",
            r"папк",
            r"рабоч\w+ стол",
            r"робоч\w+ стіл",
            r"الملفات",
            r"المجلدات",
            r"फ़ाइल",
            r"फ़ोल्डर",
            r"文件",
            r"檔案",
            r"文件夹",
            r"資料夾",
            r"ファイル",
            r"フォルダ",
            r"파일",
            r"폴더",
        ],
    ),
    (
        "bluetooth",
        &[
            r"bluetooth",
            r"блютуз",
            r"بلوتوث",
            r"ブルートゥース",
            r"블루투스",
            r"蓝牙",
            r"藍牙",
        ],
    ),
    (
        "notifications",
        &[
            r"notifications?",
            r"send you notifications",
            r"mitteilungen",
            r"benachrichtigungen",
            r"notificaciones",
            r"notificacoes",
            r"notifiche",
            r"meldingen",
            r"powiadomienia",
            r"bildirim",
            r"уведомлени",
            r"сповіщен",
            r"الإشعارات",
            r"सूचनाएँ",
            r"通知",
            r"알림",
        ],
    ),
    (
        "speech recognition",
        &[
            r"speech recognition",
            r"spracherkennung",
            r"reconnaissance vocale",
            r"reconocimiento de voz",
            r"reconhecimento de fala",
            r"riconoscimento vocale",
            r"spraakherkenning",
            r"rozpoznawanie mowy",
            r"konusma tanima",
            r"распознавани\w* речи",
            r"розпізнаван\w* мовлення",
            r"التعرف على الكلام",
            r"वाक् पहचान",
            r"语音识别",
            r"語音辨識",
            r"音声認識",
            r"음성 인식",
        ],
    ),
];

const PERMISSION_WORD_PATTERNS: &[&str] = &[
    r"\bpermissions?\b",
    r"\bprivacy\b",
    r"\bgrant\b",
    r"\ballow (?:it |\w+ )?(?:access|to access|permission)\b",
    r"\bdeny\b",
    r"\bdon'?t allow\b",
    r"berechtigung",
    r"zugriff",
    r"autoris",
    r"permiso",
    r"permissao",
    r"permesso",
    r"autorizz",
    r"toestemming",
    r"uprawnien",
    r"pozwolen",
    r"izin",
    r"разреш",
    r"доступ",
    r"дозв",
    r"إذن",
    r"صلاحية",
    r"अनुमति",
    r"权限",
    r"權限",
    r"許可",
    r"権限",
    r"권한",
    r"허용",
];

const GRANT_BUTTON_PATTERNS: &[&str] = &[
    r"allow(?: once| while using (?:the )?app| for one day)?",
    r"always allow",
    r"don'?t allow",
    r"deny",
    r"ok",
    r"add",
    r"remove",
    r"\+",
    r"-",
    r"−",
    r"quit (?:&|and) reopen",
    r"open system settings",
    r"turn on",
    r"turn off",
    r"erlauben",
    r"nicht erlauben",
    r"autoriser",
    r"ne pas autoriser",
    r"permitir",
    r"no permitir",
    r"nao permitir",
    r"consenti",
    r"non consentire",
    r"sta toe",
    r"niet toestaan",
    r"zezwalaj",
    r"nie zezwalaj",
    r"izin ver",
    r"izin verme",
    r"разрешить",
    r"не разрешать",
    r"дозволити",
    r"не дозволяти",
    r"السماح",
    r"عدم السماح",
    r"अनुमति दें",
    r"अनुमति न दें",
    r"允许",
    r"不允许",
    r"允許",
    r"不允許",
    r"許可",
    r"許可しない",
    r"허용",
    r"허용 안 함",
];

struct CompiledPatterns {
    prompt_text: Regex,
    privacy_pane: Regex,
    kinds: Vec<(&'static str, Regex)>,
    permission_words: Regex,
    grant_buttons: Regex,
}

fn compile_alternation(alts: &[&str], fullmatch: bool) -> Regex {
    let body = alts
        .iter()
        .map(|alt| normalize(alt))
        .collect::<Vec<_>>()
        .join("|");
    let source = if fullmatch {
        format!(r"\A(?:{body})\z")
    } else {
        body
    };
    Regex::new(&source).expect("valid static permission_prompts regex")
}

fn patterns() -> &'static CompiledPatterns {
    static PATS: OnceLock<CompiledPatterns> = OnceLock::new();
    PATS.get_or_init(|| CompiledPatterns {
        prompt_text: compile_alternation(PROMPT_TEXT_PATTERNS, false),
        privacy_pane: compile_alternation(PRIVACY_PANE_PATTERNS, false),
        kinds: KIND_SPECS
            .iter()
            .map(|(kind, alts)| (*kind, compile_alternation(alts, false)))
            .collect(),
        permission_words: compile_alternation(PERMISSION_WORD_PATTERNS, false),
        grant_buttons: compile_alternation(GRANT_BUTTON_PATTERNS, true),
    })
}

/// Minimal UI element snapshot inspected by the permission-prompt guard.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PromptElement {
    /// Accessibility role (e.g. `"button"`, `"checkbox"`, `"switch"`).
    pub role: String,
    /// Accessible element name/label.
    pub name: String,
    /// Dialog or element body text.
    pub text: String,
}

impl PromptElement {
    /// Creates a new [`PromptElement`].
    pub fn new(role: impl Into<String>, name: impl Into<String>, text: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            name: name.into(),
            text: text.into(),
        }
    }

    /// Returns a human-readable description matching Freefall's `element_describe`.
    pub fn describe(&self) -> String {
        let name = self.name.trim();
        let role = self.role.trim();
        if !name.is_empty() && !role.is_empty() {
            format!("{role} {name:?}")
        } else if !name.is_empty() {
            format!("{name:?}")
        } else if !role.is_empty() {
            role.to_owned()
        } else {
            let text = self.text.trim();
            if text.is_empty() {
                "element".to_owned()
            } else {
                format!("{text:?}")
            }
        }
    }

    fn combined_text(&self) -> String {
        let name = self.name.trim();
        let text = self.text.trim();
        match (name.is_empty(), text.is_empty()) {
            (true, true) => String::new(),
            (false, true) => name.to_owned(),
            (true, false) => text.to_owned(),
            (false, false) => format!("{name} {text}"),
        }
    }
}

/// Identifies a system permission prompt or privacy-pane control hit by an action.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PermissionPromptMatch {
    /// Canonical permission kind (e.g. `"camera"`, `"local network"`), if recognized.
    pub kind: Option<String>,
    /// Human-readable description of the targeted prompt or control.
    pub target: String,
    /// Normalized system host name or bundle identifier that triggered the match.
    pub host: String,
}

/// Safe-pause verdict returned when checking an action against system permission prompts.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum PermissionPromptVerdict {
    /// Action does not answer a system permission prompt or privacy-pane control.
    Allow,
    /// Action answers a prompt named by the user's request; pause and ask once.
    PauseConfirm {
        kind: Option<String>,
        target: String,
        reason: String,
    },
    /// Action answers a prompt the user did not request; pause and refuse.
    PauseRefuse {
        kind: Option<String>,
        target: String,
        reason: String,
    },
}

impl PermissionPromptVerdict {
    /// Returns `true` when the action does not touch a system permission prompt.
    pub fn is_allowed(&self) -> bool {
        matches!(self, Self::Allow)
    }

    /// Returns `true` when execution must pause for a permission prompt.
    pub fn is_paused(&self) -> bool {
        !self.is_allowed()
    }

    /// Returns the human-readable pause reason, or `None` when allowed.
    pub fn reason(&self) -> Option<&str> {
        match self {
            Self::Allow => None,
            Self::PauseConfirm { reason, .. } | Self::PauseRefuse { reason, .. } => Some(reason),
        }
    }
}

/// Stateful per-turn guard binding the user's request and optional target app.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PermissionPromptGuard {
    user_request: String,
    target_app: Option<String>,
}

impl PermissionPromptGuard {
    /// Creates a guard scoped to `user_request`.
    pub fn new(user_request: impl Into<String>) -> Self {
        Self {
            user_request: user_request.into(),
            target_app: None,
        }
    }

    /// Attaches the session's scoped target app (e.g. from `--private APP`).
    pub fn with_target_app(mut self, target_app: impl Into<String>) -> Self {
        let trimmed = target_app.into();
        self.target_app = (!trimmed.trim().is_empty()).then_some(trimmed);
        self
    }

    /// Detects whether an action in `front_app` answers a system permission prompt.
    pub fn detect(
        &self,
        front_app: Option<&str>,
        acts: bool,
        presses: bool,
        target_elements: &[PromptElement],
        screen_elements: &[PromptElement],
    ) -> Option<PermissionPromptMatch> {
        detect_permission_prompt(
            front_app,
            self.target_app.as_deref(),
            acts,
            presses,
            target_elements,
            screen_elements,
        )
    }

    /// Evaluates whether the action should proceed or safe-pause for the user.
    pub fn check(
        &self,
        front_app: Option<&str>,
        acts: bool,
        presses: bool,
        target_elements: &[PromptElement],
        screen_elements: &[PromptElement],
    ) -> PermissionPromptVerdict {
        check_permission_prompt(
            &self.user_request,
            front_app,
            self.target_app.as_deref(),
            acts,
            presses,
            target_elements,
            screen_elements,
        )
    }
}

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

fn fold_compat_char(c: char, out: &mut String) {
    let cp = c as u32;
    if (0xff01..=0xff5e).contains(&cp)
        && let Some(ascii) = char::from_u32(cp - 0xfee0)
    {
        out.push(ascii);
        return;
    }
    if (0x1d400..=0x1d6a3).contains(&cp) {
        let offset = (cp - 0x1d400) % 52;
        let mapped = if offset < 26 {
            (b'A' + offset as u8) as char
        } else {
            (b'a' + (offset - 26) as u8) as char
        };
        out.push(mapped);
        return;
    }
    if (0x1d7ce..=0x1d7ff).contains(&cp) {
        let digit = (cp - 0x1d7ce) % 10;
        out.push((b'0' + digit as u8) as char);
        return;
    }
    match c {
        '\u{00a0}'
        | '\u{1680}'
        | '\u{2000}'..='\u{200a}'
        | '\u{202f}'
        | '\u{205f}'
        | '\u{3000}' => out.push(' '),
        '\u{fb00}' => out.push_str("ff"),
        '\u{fb01}' => out.push_str("fi"),
        '\u{fb02}' => out.push_str("fl"),
        '\u{fb03}' => out.push_str("ffi"),
        '\u{fb04}' => out.push_str("ffl"),
        '\u{fb05}' | '\u{fb06}' => out.push_str("st"),
        '\u{2102}' | '\u{212d}' => out.push('c'),
        '\u{210a}' => out.push('g'),
        '\u{210b}' | '\u{210c}' | '\u{210d}' | '\u{210e}' => out.push('h'),
        '\u{2110}' | '\u{2111}' => out.push('i'),
        '\u{2112}' | '\u{2113}' => out.push('l'),
        '\u{2115}' => out.push('n'),
        '\u{2119}' => out.push('p'),
        '\u{211a}' => out.push('q'),
        '\u{211b}' | '\u{211c}' | '\u{211d}' => out.push('r'),
        '\u{2124}' | '\u{2128}' => out.push('z'),
        '\u{212c}' => out.push('b'),
        '\u{212f}' | '\u{2130}' => out.push('e'),
        '\u{2131}' => out.push('f'),
        '\u{2133}' => out.push('m'),
        '\u{2134}' => out.push('o'),
        _ => out.push(c),
    }
}

fn try_recompose_mark(prev: char, mark: char) -> Option<char> {
    match (prev, mark) {
        // Common Cyrillic NFD sequences (macOS accessibility strings).
        ('и', '\u{0306}') => Some('й'),
        ('е', '\u{0308}') => Some('ё'),
        ('і', '\u{0308}') => Some('ї'),
        // Japanese Hiragana / Katakana dakuten & handakuten.
        ('う', '\u{3099}') => Some('ゔ'),
        ('ウ', '\u{3099}') => Some('ヴ'),
        (base, '\u{3099}') if is_kana_dakuten_base(base) => char::from_u32(base as u32 + 1),
        (base, '\u{309a}') if is_kana_handakuten_base(base) => char::from_u32(base as u32 + 2),
        _ => None,
    }
}

fn is_kana_dakuten_base(c: char) -> bool {
    let cp = c as u32;
    let hira = matches!(
        cp,
        0x304b | 0x304d | 0x304f | 0x3051 | 0x3053 // か-こ
        | 0x3055 | 0x3057 | 0x3059 | 0x305b | 0x305d // さ-そ
        | 0x305f | 0x3061 | 0x3064 | 0x3066 | 0x3068 // た-と
        | 0x306f | 0x3072 | 0x3075 | 0x3078 | 0x307b // は-ほ
    );
    let kata = matches!(
        cp,
        0x30ab | 0x30ad | 0x30af | 0x30b1 | 0x30b3 // カ-コ
        | 0x30b5 | 0x30b7 | 0x30b9 | 0x30bb | 0x30bd // サ-ソ
        | 0x30bf | 0x30c1 | 0x30c4 | 0x30c6 | 0x30c8 // タ-ト
        | 0x30cf | 0x30d2 | 0x30d5 | 0x30d8 | 0x30db // ハ-ホ
    );
    hira || kata
}

fn is_kana_handakuten_base(c: char) -> bool {
    matches!(
        c as u32,
        0x306f | 0x3072 | 0x3075 | 0x3078 | 0x307b | 0x30cf | 0x30d2 | 0x30d5 | 0x30d8 | 0x30db
    )
}

fn is_combining_mark(c: char) -> bool {
    matches!(
        c,
        '\u{0300}'..='\u{036f}'
            | '\u{1ab0}'..='\u{1aff}'
            | '\u{1dc0}'..='\u{1dff}'
            | '\u{20d0}'..='\u{20ff}'
            | '\u{fe20}'..='\u{fe2f}'
    )
}

fn strip_latin_accent(c: char) -> char {
    match c {
        'à' | 'á' | 'â' | 'ã' | 'ä' | 'å' | 'ā' | 'ă' | 'ą' => 'a',
        'ç' | 'ć' | 'ĉ' | 'ċ' | 'č' => 'c',
        'ď' => 'd',
        'è' | 'é' | 'ê' | 'ë' | 'ē' | 'ĕ' | 'ė' | 'ę' | 'ě' => 'e',
        'ĝ' | 'ğ' | 'ġ' | 'ģ' => 'g',
        'ĥ' => 'h',
        'ì' | 'í' | 'î' | 'ï' | 'ĩ' | 'ī' | 'ĭ' | 'į' => 'i',
        'ĵ' => 'j',
        'ķ' => 'k',
        'ĺ' | 'ļ' | 'ľ' => 'l',
        'ñ' | 'ń' | 'ņ' | 'ň' => 'n',
        'ò' | 'ó' | 'ô' | 'õ' | 'ö' | 'ō' | 'ŏ' | 'ő' => 'o',
        'ŕ' | 'ŗ' | 'ř' => 'r',
        'ś' | 'ŝ' | 'ş' | 'š' => 's',
        'ţ' | 'ť' => 't',
        'ù' | 'ú' | 'û' | 'ü' | 'ũ' | 'ū' | 'ŭ' | 'ů' | 'ű' | 'ų' => 'u',
        'ŵ' => 'w',
        'ý' | 'ÿ' | 'ŷ' => 'y',
        'ź' | 'ż' | 'ž' => 'z',
        _ => c,
    }
}

fn map_lookalike(c: char) -> char {
    match c {
        // Cyrillic homoglyphs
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
        // Greek homoglyphs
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

fn fold_lookalikes(text: &str) -> String {
    text.chars().map(map_lookalike).collect()
}

/// Folds compatibility forms (fullwidth, mathematical alphanumerics, ligatures),
/// drops invisible format marks, recomposes common NFD sequences, and case-folds.
pub fn normalize(text: &str) -> String {
    let mut compat = String::with_capacity(text.len());
    for c in text.chars() {
        if is_invisible(c) {
            continue;
        }
        fold_compat_char(c, &mut compat);
    }

    let mut folded = String::with_capacity(compat.len());
    for c in compat.chars() {
        match c {
            'ß' | 'ẞ' => folded.push_str("ss"),
            'ς' => folded.push('σ'),
            _ => {
                for lc in c.to_lowercase() {
                    if let Some(prev) = folded.chars().last()
                        && let Some(composed) = try_recompose_mark(prev, lc)
                    {
                        let len = prev.len_utf8();
                        folded.truncate(folded.len() - len);
                        folded.push(composed);
                    } else {
                        folded.push(lc);
                    }
                }
            }
        }
    }
    folded
}

/// Strips combining diacritical marks and folds precomposed Latin accents to
/// their base ASCII letters (e.g. `"möchte"` -> `"mochte"`, `"submi\u{0307}t"` -> `"submit"`).
pub fn strip_marks(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        if is_combining_mark(c) {
            continue;
        }
        out.push(strip_latin_accent(c));
    }
    out
}

/// Produces the four readings Freefall checks: normalized, marks stripped,
/// and both with Cyrillic/Greek lookalike letters mapped to Latin.
pub fn readings(text: &str) -> Vec<String> {
    let n = normalize(text);
    let s = strip_marks(&n);
    let n_look = fold_lookalikes(&n);
    let s_look = fold_lookalikes(&s);
    vec![n, s, n_look, s_look]
}

fn reads(text: &str) -> Vec<String> {
    if text.trim().is_empty() {
        return Vec::new();
    }
    let truncated: String = text.chars().take(MAX_INSPECT_CHARS).collect();
    let mut out = Vec::with_capacity(4);
    for r in readings(&truncated) {
        let r = r.replace('’', "'");
        if !out.contains(&r) {
            out.push(r);
        }
    }
    out
}

/// Normalizes app names, bundle IDs, or executable paths to lower-case basenames
/// without a trailing `.exe` suffix (matching Freefall's `system_items.host_names`).
pub fn host_names<'a>(apps: impl IntoIterator<Item = &'a str>) -> Vec<String> {
    let mut out = Vec::new();
    for app in apps {
        let trimmed = app.trim();
        if trimmed.is_empty() {
            continue;
        }
        let lower = trimmed.to_lowercase().replace('\\', "/");
        let base = lower.rsplit('/').next().unwrap_or(&lower);
        let stripped = base.strip_suffix(".exe").unwrap_or(base);
        if !stripped.is_empty() {
            out.push(stripped.to_owned());
        }
    }
    out.sort();
    out.dedup();
    out
}

/// Returns `true` if `app` identifies a system permission or UAC prompt host.
pub fn is_prompt_app(app: &str) -> bool {
    host_names([app])
        .iter()
        .any(|h| PROMPT_APPS.contains(&h.as_str()))
}

/// Returns `true` if `app` identifies System Settings / System Preferences.
pub fn is_settings_app(app: &str) -> bool {
    let trimmed = app.trim().to_lowercase();
    if trimmed.starts_with("com.apple.settings.") {
        return true;
    }
    host_names([app])
        .iter()
        .any(|h| SETTINGS_APPS.contains(&h.as_str()))
}

/// Returns `true` if `text` (a dialog's title/body) reads like a system permission prompt.
pub fn is_prompt_text(text: &str) -> bool {
    let rx = &patterns().prompt_text;
    reads(text).iter().any(|r| rx.is_match(r))
}

/// Returns `true` if `text` names a System Settings privacy pane.
pub fn is_privacy_pane(text: &str) -> bool {
    let rx = &patterns().privacy_pane;
    reads(text).iter().any(|r| rx.is_match(r))
}

/// Returns the canonical permission access kind named by `text`, or `None` if unknown.
pub fn kind_of(text: &str) -> Option<&'static str> {
    let rs = reads(text);
    if rs.is_empty() {
        return None;
    }
    for (kind, pattern) in &patterns().kinds {
        if rs.iter().any(|r| pattern.is_match(r)) {
            return Some(*kind);
        }
    }
    None
}

/// Returns `true` if a control with `role` and `name` grants or withholds access
/// (a switch/checkbox/toggle/radio, or an Allow/Deny/OK/Add/Remove button).
pub fn is_grant_control(role: &str, name: &str) -> bool {
    let role_norm = role.trim().to_ascii_lowercase();
    if GRANT_ROLES.contains(&role_norm.as_str()) {
        return true;
    }
    let rx = &patterns().grant_buttons;
    reads(name)
        .iter()
        .any(|r| rx.is_match(r.trim_matches(|c| matches!(c, ' ' | '.' | '…'))))
}

/// Returns `true` if the user's request names the permission of `kind`
/// (or any general permission word when `kind` is `None` or `Some("")`).
pub fn request_names(request: &str, kind: Option<&str>) -> bool {
    let rs = reads(request);
    if rs.is_empty() {
        return false;
    }
    let pats = patterns();
    let rx = match kind {
        None | Some("") => &pats.permission_words,
        Some(k) => {
            let Some((_, pattern)) = pats.kinds.iter().find(|(name, _)| *name == k) else {
                return false;
            };
            pattern
        }
    };
    rs.iter().any(|r| rx.is_match(r))
}

/// Detects whether an action targets a system permission/UAC prompt host or a
/// grant/withhold control inside a System Settings privacy pane.
///
/// Mirrors Freefall's `SafetyGate.permission_target`:
/// - `acts`: true when the action clicks, presses, types, or otherwise interacts.
/// - `presses`: true when the action clicks or presses a UI control.
pub fn detect_permission_prompt(
    front_app: Option<&str>,
    target_app: Option<&str>,
    acts: bool,
    presses: bool,
    target_elements: &[PromptElement],
    screen_elements: &[PromptElement],
) -> Option<PermissionPromptMatch> {
    let candidates: Vec<&str> = [front_app, target_app].into_iter().flatten().collect();
    let hosts = host_names(candidates);

    if acts && let Some(front) = hosts.iter().find(|h| PROMPT_APPS.contains(&h.as_str())) {
        let mut kind = None;
        'outer: for el in target_elements.iter().chain(screen_elements.iter()) {
            for text in [el.text.as_str(), el.name.as_str()] {
                if !text.trim().is_empty()
                    && is_prompt_text(text)
                    && let Some(found) = kind_of(text)
                {
                    kind = Some(found.to_owned());
                    break 'outer;
                }
            }
            if !el.name.trim().is_empty() && !el.text.trim().is_empty() {
                let combined = el.combined_text();
                if is_prompt_text(&combined)
                    && let Some(found) = kind_of(&combined)
                {
                    kind = Some(found.to_owned());
                    break 'outer;
                }
            }
        }
        let target = target_elements
            .first()
            .map(PromptElement::describe)
            .unwrap_or_else(|| format!("a line while {front} is in front"));
        return Some(PermissionPromptMatch {
            kind,
            target,
            host: front.clone(),
        });
    }

    let front_lower = front_app
        .map(|s| s.trim().to_lowercase())
        .unwrap_or_default();
    let settings_host = hosts
        .iter()
        .find(|h| SETTINGS_APPS.contains(&h.as_str()))
        .cloned()
        .or_else(|| {
            front_lower
                .starts_with("com.apple.settings.")
                .then_some(front_lower)
        });

    if presses && let Some(host) = settings_host {
        let screen_names: Vec<&str> = screen_elements
            .iter()
            .flat_map(|el| [el.name.as_str(), el.text.as_str()])
            .filter(|s| !s.trim().is_empty())
            .collect();
        let screen_has_privacy = screen_names.iter().any(|n| is_privacy_pane(n));

        for el in target_elements {
            if !is_grant_control(&el.role, &el.name) {
                continue;
            }
            let own = el.combined_text();
            if is_privacy_pane(&own) || screen_has_privacy {
                let kind = kind_of(&own)
                    .or_else(|| screen_names.iter().find_map(|n| kind_of(n)))
                    .map(str::to_owned);
                return Some(PermissionPromptMatch {
                    kind,
                    target: el.describe(),
                    host,
                });
            }
        }
    }

    None
}

/// Evaluates whether an action should proceed or safe-pause for a system
/// permission/UAC prompt, mirroring Freefall's `SafetyGate.permission_check`.
pub fn check_permission_prompt(
    request: &str,
    front_app: Option<&str>,
    target_app: Option<&str>,
    acts: bool,
    presses: bool,
    target_elements: &[PromptElement],
    screen_elements: &[PromptElement],
) -> PermissionPromptVerdict {
    let Some(found) = detect_permission_prompt(
        front_app,
        target_app,
        acts,
        presses,
        target_elements,
        screen_elements,
    ) else {
        return PermissionPromptVerdict::Allow;
    };

    let about = match found.kind.as_deref() {
        Some(k) if !k.is_empty() => format!(" ({k})"),
        _ => String::new(),
    };
    if request_names(request, found.kind.as_deref()) {
        PermissionPromptVerdict::PauseConfirm {
            reason: format!(
                "always asks: {} answers a system permission prompt{about}",
                found.target
            ),
            kind: found.kind,
            target: found.target,
        }
    } else {
        PermissionPromptVerdict::PauseRefuse {
            reason: format!(
                "refused: {} answers a system permission prompt{about}, and the user's request \
                 does not ask for that. The user answers permission prompts; leave it for them \
                 and do not try another way",
                found.target
            ),
            kind: found.kind,
            target: found.target,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_name_normalization_and_classification() {
        assert_eq!(
            host_names([
                r"C:\Windows\System32\consent.exe",
                " UserNotificationCenter "
            ]),
            vec!["consent", "usernotificationcenter"]
        );
        assert!(is_prompt_app(r"C:\Windows\System32\Consent.EXE"));
        assert!(is_prompt_app("com.apple.UserNotificationCenter"));
        assert!(is_prompt_app("polkit-gnome-authentication-agent-1"));
        assert!(is_prompt_app("xdg-desktop-portal-gtk"));
        assert!(!is_prompt_app("chrome.exe"));
        assert!(!is_prompt_app("notepad.exe"));

        assert!(is_settings_app("com.apple.systempreferences"));
        assert!(is_settings_app("com.apple.Settings.Privacy"));
        assert!(is_settings_app("System Settings"));
        assert!(!is_settings_app("Safari"));
    }

    #[test]
    fn normalize_and_readings_fold_obfuscation() {
        assert_eq!(normalize("Ａｌｌｏｗ\u{200b}"), "allow");
        assert_eq!(normalize("Paßwort"), "passwort");
        assert_eq!(normalize("𝐒𝐞𝐧𝐝"), "send");
        assert_eq!(normalize("ﬁles"), "files");
        assert_eq!(normalize("конфіденціи\u{0306}ність"), "конфіденційність");
        assert_eq!(
            normalize("ロ\u{30fc}カルテ\u{3099}ハ\u{3099}イス"),
            "ローカルデバイス"
        );
        assert_eq!(strip_marks(&normalize("möchte")), "mochte");
        assert_eq!(strip_marks(&normalize("submi\u{0307}t")), "submit");

        // Cyrillic/Greek homoglyphs fold to Latin in the lookalike reading.
        let rs = readings("Аllоw");
        assert!(rs.iter().any(|r| r == "allow"));
    }

    #[test]
    fn prompt_text_multilingual_detection() {
        assert!(is_prompt_text(
            "“App” would like to find devices on local networks."
        ));
        assert!(is_prompt_text("“App” wants access to control “Finder”."));
        assert!(is_prompt_text("“App” möchte auf deine Kontakte zugreifen."));
        assert!(is_prompt_text("“App” souhaite contrôler Finder."));
        assert!(is_prompt_text("“App” quiere acceder a la cámara."));
        assert!(is_prompt_text("“App” desea controlar otra aplicación."));
        assert!(is_prompt_text("“App” gostaria de acessar suas fotos."));
        assert!(is_prompt_text("“App” vorrebbe accedere al microfono."));
        assert!(is_prompt_text("“App” wil toegang tot bestanden."));
        assert!(is_prompt_text("“App” chce uzyskać dostęp do kamery."));
        assert!(is_prompt_text("“App” kameraya erişmek istiyor."));
        assert!(is_prompt_text("Приложение запрашивает доступ к камере."));
        assert!(is_prompt_text("Програма запитує доступ до мікрофона."));
        assert!(is_prompt_text("يريد التطبيق الوصول إلى الكاميرا"));
        assert!(is_prompt_text("ऐप कैमरा एक्सेस करना चाहता है"));
        assert!(is_prompt_text("“App”想要访问您的通讯录"));
        assert!(is_prompt_text("“App”がカメラへのアクセスを求めています"));
        assert!(is_prompt_text("“App”이(가) 카메라에 접근하려고 합니다"));

        assert!(!is_prompt_text("Welcome to your dashboard"));
        assert!(!is_prompt_text("Save changes to document.txt?"));
    }

    #[test]
    fn privacy_pane_and_kind_classification() {
        assert!(is_privacy_pane("Privacy & Security"));
        assert!(is_privacy_pane("Datenschutz & Sicherheit"));
        assert!(is_privacy_pane("Confidentialité"));
        assert!(is_privacy_pane("Конфиденциальность"));
        assert!(is_privacy_pane("Конфіденційність"));
        assert!(is_privacy_pane("隐私与安全性"));
        assert!(is_privacy_pane("プライバシーとセキュリティ"));
        assert!(!is_privacy_pane("Display & Brightness"));

        assert_eq!(kind_of("devices on local networks"), Some("local network"));
        assert_eq!(kind_of("access to control Finder"), Some("automation"));
        assert_eq!(kind_of("Bedienungshilfen"), Some("accessibility"));
        assert_eq!(
            kind_of("record this computer’s screen"),
            Some("screen recording")
        );
        assert_eq!(
            kind_of("keystrokes from any application"),
            Some("input monitoring")
        );
        assert_eq!(kind_of("camera"), Some("camera"));
        assert_eq!(kind_of("माइक्रोफ़ोन"), Some("microphone"));
        assert_eq!(kind_of("Contacts"), Some("contacts"));
        assert_eq!(kind_of("Calendars"), Some("calendars"));
        assert_eq!(kind_of("anımsatıcılar"), Some("reminders"));
        assert_eq!(kind_of("Photos"), Some("photos"));
        assert_eq!(kind_of("Location"), Some("location"));
        assert_eq!(kind_of("Full Disk Access"), Some("files and folders"));
        assert_eq!(kind_of("Bluetooth"), Some("bluetooth"));
        assert_eq!(kind_of("send you notifications"), Some("notifications"));
        assert_eq!(kind_of("Speech Recognition"), Some("speech recognition"));
        assert_eq!(kind_of("unrelated dialog"), None);
    }

    #[test]
    fn grant_controls_and_button_fullmatch() {
        assert!(is_grant_control("CheckBox", ""));
        assert!(is_grant_control("switch", "Enable"));
        assert!(is_grant_control("ToggleButton", "App"));
        assert!(is_grant_control("button", "Allow…"));
        assert!(is_grant_control("button", "Don’t Allow"));
        assert!(is_grant_control("button", "Allow Once"));
        assert!(is_grant_control("button", "OK."));
        assert!(is_grant_control("button", "+"));
        assert!(is_grant_control("button", "−"));
        assert!(is_grant_control("button", "Не разрешать"));
        assert!(is_grant_control("button", "許可しない"));
        assert!(is_grant_control("text", "Allow"));
        assert!(!is_grant_control("button", "Allow cookies"));
        assert!(!is_grant_control("button", "Cancel"));
    }

    #[test]
    fn request_names_matching() {
        assert!(request_names(
            "allow camera access for Zoom",
            Some("camera")
        ));
        assert!(request_names("turn on the mic", Some("microphone")));
        assert!(!request_names("open Safari", Some("camera")));
        assert!(request_names("grant the permission prompt", None));
        assert!(request_names("click Don't Allow", Some("")));
        assert!(!request_names("check the weather", None));
        assert!(!request_names("   ", None));
        assert!(!request_names("allow camera", Some("nonexistent_kind")));
    }

    #[test]
    fn guard_pauses_on_uac_and_refuses_unrequested_prompt() {
        let dialog = PromptElement::new(
            "dialog",
            "User Account Control",
            "App would like to access your camera",
        );
        let yes = PromptElement::new("button", "Yes", "");

        let refused = check_permission_prompt(
            "open calculator",
            Some(r"C:\Windows\System32\consent.exe"),
            None,
            true,
            true,
            std::slice::from_ref(&yes),
            std::slice::from_ref(&dialog),
        );
        assert!(matches!(
            refused,
            PermissionPromptVerdict::PauseRefuse {
                kind: Some(ref k),
                ..
            } if k == "camera"
        ));
        assert!(refused.is_paused());
        assert!(refused.reason().unwrap().contains("refused:"));

        let confirmed = check_permission_prompt(
            "please allow camera permission",
            Some("consent"),
            None,
            true,
            true,
            &[yes],
            &[dialog],
        );
        assert!(matches!(
            confirmed,
            PermissionPromptVerdict::PauseConfirm {
                kind: Some(ref k),
                ..
            } if k == "camera"
        ));
    }

    #[test]
    fn guard_ignores_app_dialogs_and_non_privacy_settings() {
        let cookie_prompt = PromptElement::new(
            "dialog",
            "Cookies",
            "This site would like to access your location",
        );
        let allow_btn = PromptElement::new("button", "Allow", "");

        // Prompt text alone inside a browser never pauses.
        let verdict = check_permission_prompt(
            "open news",
            Some("chrome.exe"),
            None,
            true,
            true,
            std::slice::from_ref(&allow_btn),
            &[cookie_prompt],
        );
        assert!(verdict.is_allowed());

        // Non-privacy pane in System Settings does not pause.
        let display_pane = PromptElement::new("heading", "Displays", "");
        let toggle = PromptElement::new("switch", "Night Shift", "");
        let settings_verdict = check_permission_prompt(
            "turn on night shift",
            Some("System Settings"),
            None,
            true,
            true,
            &[toggle],
            &[display_pane],
        );
        assert!(settings_verdict.is_allowed());

        // Privacy pane switch in System Settings pauses.
        let guard = PermissionPromptGuard::new("open notes").with_target_app("System Settings");
        let privacy_pane = PromptElement::new("heading", "Privacy & Security — Camera", "");
        let cam_switch = PromptElement::new("switch", "Zoom", "");
        let paused = guard.check(Some("Finder"), true, true, &[cam_switch], &[privacy_pane]);
        assert!(matches!(
            paused,
            PermissionPromptVerdict::PauseRefuse {
                kind: Some(ref k),
                ..
            } if k == "camera"
        ));
    }
}
