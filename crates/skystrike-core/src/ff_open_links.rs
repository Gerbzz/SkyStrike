//! URL, bare-domain, and well-known site rules for `open`.
//!
//! Pure-Rust clean-room port of Freefall's `open_links.py`, `open_sites.py`, and
//! `tlds.py`. Performs no DNS resolution, network calls, filesystem checks, or
//! application lookups.

use std::net::Ipv6Addr;

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Maximum length (in Unicode scalar values) accepted for a promoted link.
pub const MAX_LINK_CHARS: usize = 200;

/// Error string when an `open` target uses a scheme other than `http`, `https`, or `mailto`.
pub const REFUSED: &str = "open_scheme_refused: use an HTTP or HTTPS link or a mailto draft";

/// Error string when an `open` target is a network share, device path, or `~` program.
pub const PATH_REFUSED: &str =
    "open_path_refused: open a folder on this computer, not a program, a network share or a device";

/// Error string when an `http`, `https`, or `mailto` URL is malformed or unsafe.
pub const INVALID: &str = "open_invalid_url: check the address and encode spaces as %20";

/// Typed error matching [`link_error`] rejections.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Error)]
pub enum LinkError {
    /// Non-`http`/`https`/`mailto` scheme (including Windows drive paths such as `C:\...`).
    #[error("{REFUSED}")]
    SchemeRefused,
    /// UNC network share (`\\server\share`, `//server/share`), device path (`\\?\`, `\\.\`),
    /// or program/script/installer/shortcut inside a `~` path.
    #[error("{PATH_REFUSED}")]
    PathRefused,
    /// Malformed HTTP(S) URL, disallowed `mailto` field, invalid percent-encoding,
    /// disallowed/non-printable character, embedded credentials, or invalid port/host.
    #[error("{INVALID}")]
    InvalidUrl,
}

impl LinkError {
    /// Returns the exact Freefall error message for this rejection.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SchemeRefused => REFUSED,
            Self::PathRefused => PATH_REFUSED,
            Self::InvalidUrl => INVALID,
        }
    }
}

/// App names that look like hostnames (`zoom.us.app` is the Zoom app).
pub const APP_NAMES_LIKE_HOSTS: &[&str] = &["zoom.us", "draw.io", "battle.net"];

/// Real top-level domains that are mostly file extensions.
///
/// In [`planner_link`], a one-dot name ending in one of these stays a file name
/// rather than becoming an `https://` site (`invoice.zip`, `main.py`, `main.tf`).
/// Hosts with more labels (`news.example.py`) are still treated as sites.
pub const FILE_LIKE_TLDS: &[&str] = &[
    "am", "bz", "cc", "java", "mk", "ml", "mm", "mov", "pl", "pm", "ps", "py", "rs", "sc", "sh",
    "so", "tf", "zip",
];

/// Frontmost apps that cause a one-dot name (`logo.ai`) to stay a file in [`planner_link`].
pub const FILE_APPS: &[&str] = &[
    "finder",
    "xcode",
    "visual studio code",
    "code",
    "cursor",
    "windsurf",
    "zed",
    "nova",
    "bbedit",
    "sublime text",
    "textedit",
    "file explorer",
    "explorer",
    "files",
    "nautilus",
    "dolphin",
];

/// Curated well-known sites an instant `open <name>` may mean when no app has that name.
///
/// Each entry maps a spoken site name to the `https` root of its site. Hosts are never
/// synthesized from arbitrary input.
pub const SITES: &[(&str, &str)] = &[
    ("youtube", "https://youtube.com"),
    ("github", "https://github.com"),
    ("gmail", "https://mail.google.com"),
    ("google drive", "https://drive.google.com"),
    ("google docs", "https://docs.google.com"),
    ("google maps", "https://maps.google.com"),
    ("wikipedia", "https://wikipedia.org"),
    ("reddit", "https://reddit.com"),
    ("linkedin", "https://linkedin.com"),
];

/// Executable, script, installer, and shortcut extensions refused inside a `~` path.
const PROGRAM_EXTENSIONS: &[&str] = &[
    "exe",
    "bat",
    "cmd",
    "ps1",
    "lnk",
    "msi",
    "msp",
    "com",
    "scr",
    "pif",
    "vbs",
    "vbe",
    "js",
    "jse",
    "wsf",
    "wsh",
    "hta",
    "cpl",
    "msc",
    "reg",
    "url",
    "appref-ms",
];

/// Sorted ASCII top-level domains from the IANA root zone.
///
/// Source: `https://data.iana.org/TLD/tlds-alpha-by-domain.txt`
/// (Version `2026121600`, Last Updated Wed Dec 16 07:07:02 2026 UTC).
/// Internationalized (`xn--`) names are excluded and never match the bare-domain rule.
#[rustfmt::skip]
pub const TLDS: &[&str] = &[
    "aaa", "aarp", "abb", "abbott", "abbvie", "abc", "able", "abogado", "abudhabi", "ac",
    "academy", "accenture", "accountant", "accountants", "aco", "actor", "ad", "ads", "adult",
    "ae", "aeg", "aero", "aetna", "af", "afl", "africa", "ag", "agakhan", "agency", "ai", "aig",
    "airbus", "airforce", "airtel", "akdn", "al", "alibaba", "alipay", "allfinanz", "allstate",
    "ally", "alsace", "alstom", "am", "amazon", "americanexpress", "americanfamily", "amex",
    "amfam", "amica", "amsterdam", "analytics", "android", "anquan", "anz", "ao", "aol",
    "apartments", "app", "apple", "aq", "aquarelle", "ar", "arab", "aramco", "archi", "army",
    "arpa", "art", "arte", "as", "asda", "asia", "associates", "at", "athleta", "attorney", "au",
    "auction", "audi", "audible", "audio", "auspost", "author", "auto", "autos", "aw", "aws",
    "ax", "axa", "az", "azure", "ba", "baby", "baidu", "banamex", "band", "bank", "bar",
    "barcelona", "barclaycard", "barclays", "barefoot", "bargains", "baseball", "basketball",
    "bauhaus", "bayern", "bb", "bbc", "bbt", "bbva", "bcg", "bcn", "bd", "be", "beats", "beauty",
    "beer", "berlin", "best", "bestbuy", "bet", "bf", "bg", "bh", "bharti", "bi", "bible", "bid",
    "bike", "bing", "bingo", "bio", "biz", "bj", "black", "blackfriday", "blockbuster", "blog",
    "bloomberg", "blue", "bm", "bms", "bmw", "bn", "bnpparibas", "bo", "boats", "boehringer",
    "bofa", "bom", "bond", "boo", "book", "booking", "bosch", "bostik", "boston", "bot",
    "boutique", "box", "br", "bradesco", "bridgestone", "broadway", "broker", "brother",
    "brussels", "bs", "bt", "build", "builders", "business", "buy", "buzz", "bv", "bw", "by",
    "bz", "bzh", "ca", "cab", "cafe", "cal", "call", "calvinklein", "cam", "camera", "camp",
    "canon", "capetown", "capital", "capitalone", "car", "caravan", "cards", "care", "career",
    "careers", "cars", "casa", "case", "cash", "casino", "cat", "catering", "catholic", "cba",
    "cbn", "cbre", "cc", "cd", "center", "ceo", "cern", "cf", "cfa", "cfd", "cg", "ch", "chanel",
    "channel", "charity", "chase", "chat", "cheap", "chintai", "christmas", "chrome", "church",
    "ci", "cipriani", "circle", "cisco", "citadel", "citi", "citic", "city", "ck", "cl", "claims",
    "cleaning", "click", "clinic", "clinique", "clothing", "cloud", "club", "clubmed", "cm", "cn",
    "co", "coach", "codes", "coffee", "college", "cologne", "com", "commbank", "community",
    "company", "compare", "computer", "comsec", "condos", "construction", "consulting", "contact",
    "contractors", "cooking", "cool", "coop", "corsica", "country", "coupon", "coupons",
    "courses", "cpa", "cr", "credit", "creditcard", "creditunion", "cricket", "crown", "crs",
    "cruise", "cruises", "cu", "cuisinella", "cv", "cw", "cx", "cy", "cymru", "cyou", "cz", "dad",
    "dance", "data", "date", "dating", "datsun", "day", "dclk", "dds", "de", "deal", "dealer",
    "deals", "degree", "delivery", "dell", "deloitte", "delta", "democrat", "dental", "dentist",
    "desi", "design", "dev", "dhl", "diamonds", "diet", "digital", "direct", "directory",
    "discount", "discover", "dish", "diy", "dj", "dk", "dm", "dnp", "do", "docs", "doctor", "dog",
    "domains", "dot", "download", "drive", "dtv", "dubai", "dupont", "durban", "dvag", "dvr",
    "dz", "earth", "eat", "ec", "eco", "edeka", "edu", "education", "ee", "eg", "email", "emerck",
    "energy", "engineer", "engineering", "enterprises", "epson", "equipment", "er", "ericsson",
    "erni", "es", "esq", "estate", "et", "eu", "eurovision", "eus", "events", "exchange",
    "expert", "exposed", "express", "extraspace", "fage", "fail", "fairwinds", "faith", "family",
    "fan", "fans", "farm", "farmers", "fashion", "fast", "fedex", "feedback", "ferrari",
    "ferrero", "fi", "fidelity", "fido", "film", "final", "finance", "financial", "fire",
    "firestone", "firmdale", "fish", "fishing", "fit", "fitness", "fj", "fk", "flickr", "flights",
    "flir", "florist", "flowers", "fly", "fm", "fo", "foo", "food", "football", "ford", "forex",
    "forsale", "forum", "foundation", "fox", "fr", "free", "fresenius", "frl", "frogans",
    "frontier", "ftr", "fujitsu", "fun", "fund", "furniture", "futbol", "fyi", "ga", "gal",
    "gallery", "gallo", "gallup", "game", "games", "gap", "garden", "gay", "gb", "gbiz", "gd",
    "gdn", "ge", "gea", "gent", "genting", "george", "gf", "gg", "ggee", "gh", "gi", "gift",
    "gifts", "gives", "giving", "gl", "glass", "gle", "global", "globo", "gm", "gmail", "gmbh",
    "gmo", "gmx", "gn", "godaddy", "gold", "goldpoint", "golf", "goodyear", "goog", "google",
    "gop", "got", "gov", "gp", "gq", "gr", "grainger", "graphics", "gratis", "green", "gripe",
    "grocery", "group", "gs", "gt", "gu", "gucci", "guge", "guide", "guitars", "guru", "gw", "gy",
    "hair", "hamburg", "hangout", "haus", "hbo", "hdfc", "hdfcbank", "health", "healthcare",
    "help", "here", "hermes", "hiphop", "hisamitsu", "hitachi", "hiv", "hk", "hkt", "hm", "hn",
    "hockey", "holdings", "holiday", "homedepot", "homegoods", "homes", "homesense", "honda",
    "horse", "hospital", "host", "hosting", "hot", "hotels", "hotmail", "house", "how", "hr",
    "hsbc", "ht", "hu", "hughes", "hyatt", "hyundai", "ibm", "icbc", "ice", "icu", "id", "ie",
    "ieee", "ifm", "ikano", "il", "im", "imamat", "imdb", "immo", "immobilien", "in", "inc",
    "industries", "infiniti", "info", "ing", "ink", "institute", "insurance", "insure", "int",
    "international", "intuit", "investments", "io", "ipiranga", "iq", "ir", "irish", "is",
    "ismaili", "ist", "istanbul", "it", "itau", "itv", "jaguar", "java", "jcb", "je", "jeep",
    "jetzt", "jewelry", "jio", "jll", "jm", "jmp", "jnj", "jo", "jobs", "joburg", "jot", "joy",
    "jp", "jpmorgan", "jprs", "juegos", "kaufen", "kddi", "ke", "kerryhotels", "kerryproperties",
    "kfh", "kg", "kh", "ki", "kia", "kids", "kim", "kindle", "kitchen", "kiwi", "km", "kn",
    "koeln", "komatsu", "kosher", "kp", "kpmg", "kpn", "kr", "krd", "kred", "kuokgroup", "kw",
    "ky", "kyoto", "kz", "la", "lacaixa", "lamborghini", "lamer", "land", "landrover", "lanxess",
    "lasalle", "lat", "latino", "latrobe", "law", "lawyer", "lb", "lc", "lds", "lease", "leclerc",
    "lefrak", "legal", "lego", "lexus", "lgbt", "li", "lidl", "life", "lifeinsurance",
    "lifestyle", "lighting", "like", "lilly", "limited", "limo", "lincoln", "link", "live",
    "living", "lk", "llc", "llp", "loan", "loans", "locker", "locus", "lol", "london", "lotte",
    "lotto", "love", "lpl", "lplfinancial", "lr", "ls", "lt", "ltd", "ltda", "lu", "lundbeck",
    "luxe", "luxury", "lv", "ly", "ma", "madrid", "maif", "maison", "makeup", "man", "management",
    "mango", "map", "market", "marketing", "markets", "marriott", "marshalls", "mattel", "mba",
    "mc", "mckinsey", "md", "me", "med", "media", "meet", "melbourne", "meme", "memorial", "men",
    "menu", "merck", "merckmsd", "mg", "mh", "miami", "microsoft", "mil", "mini", "mint", "mit",
    "mitsubishi", "mk", "ml", "mlb", "mls", "mm", "mma", "mn", "mo", "mobi", "mobile", "moda",
    "moe", "moi", "mom", "monash", "money", "monster", "mormon", "mortgage", "moscow", "moto",
    "motorcycles", "mov", "movie", "mp", "mq", "mr", "ms", "msd", "mt", "mtn", "mtr", "mu",
    "museum", "music", "mv", "mw", "mx", "my", "mz", "na", "nab", "nagoya", "name", "navy", "nba",
    "nc", "ne", "nec", "net", "netbank", "netflix", "network", "neustar", "new", "news", "next",
    "nextdirect", "nexus", "nf", "nfl", "ng", "ngo", "nhk", "ni", "nico", "nike", "nikon",
    "ninja", "nissan", "nissay", "nl", "no", "nokia", "norton", "now", "nowruz", "nowtv", "np",
    "nr", "nra", "nrw", "ntt", "nu", "nyc", "nz", "obi", "observer", "office", "okinawa",
    "olayan", "olayangroup", "ollo", "om", "omega", "one", "ong", "onl", "online", "ooo", "open",
    "oracle", "orange", "org", "organic", "origins", "osaka", "otsuka", "ott", "ovh", "pa",
    "page", "panasonic", "paris", "pars", "partners", "parts", "party", "pay", "pccw", "pe",
    "pet", "pf", "pfizer", "pg", "ph", "pharmacy", "phd", "philips", "phone", "photo",
    "photography", "photos", "physio", "pics", "pictet", "pictures", "pid", "pin", "ping", "pink",
    "pioneer", "pizza", "pk", "pl", "place", "play", "playstation", "plumbing", "plus", "pm",
    "pn", "pnc", "pohl", "poker", "politie", "porn", "post", "pr", "praxi", "press", "prime",
    "pro", "prod", "productions", "prof", "progressive", "promo", "properties", "property",
    "protection", "pru", "prudential", "ps", "pt", "pub", "pw", "pwc", "py", "qa", "qpon",
    "quebec", "quest", "racing", "radio", "re", "read", "realestate", "realtor", "realty",
    "recipes", "red", "redumbrella", "rehab", "reise", "reisen", "reit", "reliance", "ren",
    "rent", "rentals", "repair", "report", "republican", "rest", "restaurant", "review",
    "reviews", "rexroth", "rich", "richardli", "ricoh", "ril", "rio", "rip", "ro", "rocks",
    "rodeo", "rogers", "room", "rs", "rsvp", "ru", "rugby", "ruhr", "run", "rw", "rwe", "ryukyu",
    "sa", "saarland", "safe", "safety", "sakura", "sale", "salon", "samsclub", "samsung",
    "sandvik", "sandvikcoromant", "sanofi", "sap", "sarl", "sas", "save", "saxo", "sb", "sbi",
    "sbs", "sc", "scb", "schaeffler", "schmidt", "scholarships", "school", "schule", "schwarz",
    "science", "scot", "sd", "se", "search", "seat", "secure", "security", "seek", "select",
    "sener", "services", "seven", "sew", "sex", "sexy", "sfr", "sg", "sh", "shangrila", "sharp",
    "shell", "shia", "shiksha", "shoes", "shop", "shopping", "shouji", "show", "si", "silk",
    "sina", "singles", "site", "sj", "sk", "ski", "skin", "sky", "skype", "sl", "sling", "sm",
    "smart", "smile", "sn", "sncf", "so", "soccer", "social", "softbank", "software", "sohu",
    "solar", "solutions", "song", "sony", "soy", "spa", "space", "sport", "spot", "sr", "srl",
    "ss", "st", "stada", "staples", "star", "statebank", "statefarm", "stc", "stcgroup",
    "stockholm", "storage", "store", "stream", "studio", "study", "style", "su", "sucks",
    "supplies", "supply", "support", "surf", "surgery", "suzuki", "sv", "swatch", "swiss", "sx",
    "sy", "sydney", "systems", "sz", "tab", "taipei", "talk", "taobao", "target", "tatamotors",
    "tatar", "tattoo", "tax", "taxi", "tc", "tci", "td", "tdk", "team", "tech", "technology",
    "tel", "temasek", "tennis", "teva", "tf", "tg", "th", "thd", "theater", "theatre", "tiaa",
    "tickets", "tienda", "tips", "tires", "tirol", "tj", "tjmaxx", "tjx", "tk", "tkmaxx", "tl",
    "tm", "tmall", "tn", "to", "today", "tokyo", "tools", "top", "toray", "toshiba", "total",
    "tours", "town", "toyota", "toys", "tr", "trade", "trading", "training", "travel",
    "travelers", "travelersinsurance", "trust", "trv", "tt", "tube", "tui", "tunes", "tushu",
    "tv", "tvs", "tw", "tz", "ua", "ubank", "ubs", "ug", "uk", "unicom", "university", "uno",
    "uol", "ups", "us", "uy", "uz", "va", "vacations", "vana", "vanguard", "vc", "ve", "vegas",
    "ventures", "verisign", "versicherung", "vet", "vg", "vi", "viajes", "video", "vig", "viking",
    "villas", "vin", "vip", "virgin", "visa", "vision", "viva", "vivo", "vlaanderen", "vn",
    "vodka", "volvo", "vote", "voting", "voto", "voyage", "vu", "wales", "walmart", "walter",
    "wang", "wanggou", "watch", "watches", "weather", "weatherchannel", "web", "webcam", "weber",
    "website", "wed", "wedding", "weibo", "weir", "wf", "whoswho", "wien", "wiki", "williamhill",
    "win", "windows", "wine", "winners", "wme", "woodside", "work", "works", "world", "wow", "ws",
    "wtc", "wtf", "xbox", "xerox", "xin", "xxx", "xyz", "yachts", "yahoo", "yamaxun", "yandex",
    "ye", "yodobashi", "yoga", "yokohama", "you", "youtube", "yt", "yun", "za", "zappos", "zara",
    "zero", "zip", "zm", "zone", "zuerich", "zw",
];

/// Returns `true` if `label` (ASCII case-insensitive) is in the IANA root-zone [`TLDS`] table.
#[must_use]
pub fn is_tld(label: &str) -> bool {
    if !label.is_ascii() || label.len() < 2 || label.len() > 63 {
        return false;
    }
    let lower = label.to_ascii_lowercase();
    TLDS.binary_search(&lower.as_str()).is_ok()
}

/// Returns the `https` root for `name` when listed in [`SITES`] (e.g. `"YouTube"` or
/// `"the GitHub website"`), otherwise `None`.
#[must_use]
pub fn site_for(name: &str) -> Option<&'static str> {
    let trimmed = py_trim(name)
        .trim_matches(['"', '\'', '\u{201c}', '\u{201d}', '\u{2018}', '\u{2019}'])
        .to_lowercase();
    let collapsed = trimmed
        .split(is_py_whitespace)
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join(" ");
    let without_lead = collapsed.strip_prefix("the ").unwrap_or(&collapsed);
    let key = without_lead
        .strip_suffix(" website")
        .or_else(|| without_lead.strip_suffix(" web site"))
        .or_else(|| without_lead.strip_suffix(" site"))
        .unwrap_or(without_lead);
    SITES
        .iter()
        .find_map(|&(site_name, url)| (site_name == key).then_some(url))
}

/// Recognizes explicit schemes even when invalid, and promotes bare hostnames with real
/// IANA TLDs to `https://...` links.
///
/// Bundle identifiers (`com.apple.Safari`), common local file names (`Notes.app`), and
/// [`APP_NAMES_LIKE_HOSTS`] (`zoom.us`) remain `None` so the client can resolve them locally.
#[must_use]
pub fn instant_link(name: &str) -> Option<String> {
    let host = split_host(name);
    let (domain, port) = match host.split_once(':') {
        Some((d, p)) => (d, Some(p)),
        None => (host, None),
    };
    let domain_lower = domain.to_ascii_lowercase();
    let is_bundle = (domain_lower.starts_with("com.")
        || domain_lower.starts_with("org.")
        || domain_lower.starts_with("net.")
        || domain_lower.starts_with("io."))
        && domain.bytes().filter(|&b| b == b'.').count() >= 2;
    let is_local_ext = domain_lower.ends_with(".app")
        || domain_lower.ends_with(".exe")
        || domain_lower.ends_with(".txt")
        || domain_lower.ends_with(".md")
        || domain_lower.ends_with(".pdf")
        || domain_lower.ends_with(".docx")
        || domain_lower.ends_with(".xlsx");
    let is_app_host = APP_NAMES_LIKE_HOSTS.contains(&domain_lower.as_str());
    let local = is_bundle || is_local_ext || is_app_host;

    let real = domain.rsplit_once('.').is_some_and(|(_, tld)| is_tld(tld));
    let port_ok = port.is_none_or(|p| p.is_empty() || p.bytes().all(|b| b.is_ascii_digit()));

    if !local && real && is_bare_domain(domain) && port_ok {
        return Some(format!("https://{name}"));
    }
    if has_scheme(name) {
        return Some(name.to_string());
    }
    None
}

/// Returns the `https://` link implied by a planner's bare `open "name"`, or `None`.
///
/// Explicit URLs, paths, and `~` names return `None`. A one-dot name stays a file when its
/// TLD is in [`FILE_LIKE_TLDS`] (`main.tf`, `invoice.zip`) or when `front` is in [`FILE_APPS`]
/// (`logo.ai` with Finder in front). Links longer than [`MAX_LINK_CHARS`] or rejected by
/// [`link_error`] return `None`.
#[must_use]
pub fn planner_link(name: &str, front: Option<&str>) -> Option<String> {
    let name = py_trim(name);
    let link = instant_link(name)?;
    if !link.starts_with("https://") || link == name {
        return None;
    }
    let host = split_host(name);
    let domain = host.split_once(':').map_or(host, |(d, _)| d);
    if domain.bytes().filter(|&b| b == b'.').count() == 1 {
        let tld = domain
            .rsplit_once('.')
            .map_or("", |(_, t)| t)
            .to_ascii_lowercase();
        if FILE_LIKE_TLDS.contains(&tld.as_str()) {
            return None;
        }
        if let Some(app) = front {
            let app_lower = py_trim(app).to_lowercase();
            if FILE_APPS.contains(&app_lower.as_str()) {
                return None;
            }
        }
    }
    if link.chars().count() > MAX_LINK_CHARS || link_error(&link).is_some() {
        return None;
    }
    Some(link)
}

/// Returns the Freefall rejection reason for `name`, or `None` if allowed.
///
/// Plain application and folder names return `None` for local client resolution.
#[must_use]
pub fn link_error(name: &str) -> Option<&'static str> {
    validate_link(name).err().map(LinkError::as_str)
}

/// Typed version of [`link_error`].
pub fn validate_link(name: &str) -> Result<(), LinkError> {
    let name = py_trim(name);
    if is_network_or_device(name) {
        return Err(LinkError::PathRefused);
    }
    if name == "~" || name.starts_with("~/") || name.starts_with("~\\") {
        return if is_program_path(name) {
            Err(LinkError::PathRefused)
        } else {
            Ok(())
        };
    }
    let Some(colon) = scheme_colon_index(name) else {
        return Ok(());
    };
    let scheme = name[..colon].to_ascii_lowercase();
    if !matches!(scheme.as_str(), "http" | "https" | "mailto") {
        return Err(LinkError::SchemeRefused);
    }
    if has_invalid_url_char(name) || !is_py_printable(&percent_unquote(name)) {
        return Err(LinkError::InvalidUrl);
    }
    if scheme == "mailto" {
        if !is_valid_mailto(&name[colon + 1..]) {
            return Err(LinkError::InvalidUrl);
        }
    } else if !is_valid_http_url(&name[colon + 1..]) {
        return Err(LinkError::InvalidUrl);
    }
    Ok(())
}

/// Returns `true` if `name` begins with an RFC 3986 scheme prefix (`^[a-zA-Z][a-zA-Z0-9+.-]*:`).
#[must_use]
pub fn has_scheme(name: &str) -> bool {
    scheme_colon_index(name).is_some()
}

/// Returns `true` if `name` ends with a Windows executable, script, installer, or shortcut
/// extension (ignoring trailing dots and ASCII spaces, which Windows strips).
#[must_use]
pub fn is_program_path(name: &str) -> bool {
    let trimmed = name.trim_end_matches(['.', ' ']).to_ascii_lowercase();
    PROGRAM_EXTENSIONS.iter().any(|ext| {
        trimmed
            .strip_suffix(ext)
            .is_some_and(|stem| stem.ends_with('.'))
    })
}

fn is_network_or_device(name: &str) -> bool {
    let bytes = name.as_bytes();
    bytes.len() >= 2 && matches!(bytes[0], b'\\' | b'/') && matches!(bytes[1], b'\\' | b'/')
}

fn scheme_colon_index(name: &str) -> Option<usize> {
    let bytes = name.as_bytes();
    if !bytes.first()?.is_ascii_alphabetic() {
        return None;
    }
    let len = 1 + bytes[1..]
        .iter()
        .take_while(|&&b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'.' | b'-'))
        .count();
    (bytes.get(len) == Some(&b':')).then_some(len)
}

fn split_host(name: &str) -> &str {
    name.split_once(['/', '#', '?'])
        .map_or(name, |(host, _)| host)
}

fn is_bare_domain(s: &str) -> bool {
    let mut parts = s.split('.');
    let Some(mut prev) = parts.next() else {
        return false;
    };
    let mut dot_count = 0usize;
    for next in parts {
        if !is_domain_label(prev) {
            return false;
        }
        dot_count += 1;
        prev = next;
    }
    dot_count >= 1
        && (2..=63).contains(&prev.len())
        && prev.bytes().all(|b| b.is_ascii_alphabetic())
}

fn is_domain_label(label: &str) -> bool {
    let bytes = label.as_bytes();
    let len = bytes.len();
    if !(1..=63).contains(&len) {
        return false;
    }
    if !bytes[0].is_ascii_alphanumeric() || !bytes[len - 1].is_ascii_alphanumeric() {
        return false;
    }
    bytes
        .iter()
        .all(|&b| b.is_ascii_alphanumeric() || b == b'-')
}

fn is_py_whitespace(c: char) -> bool {
    c.is_whitespace() || matches!(c, '\u{001c}'..='\u{001f}')
}

fn py_trim(s: &str) -> &str {
    s.trim_matches(is_py_whitespace)
}

fn has_invalid_url_char(name: &str) -> bool {
    let bytes = name.as_bytes();
    if name
        .chars()
        .any(|c| is_py_whitespace(c) || matches!(c, '\\' | '"' | '<' | '>'))
    {
        return true;
    }
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'%'
            && !(bytes.get(i + 1).is_some_and(u8::is_ascii_hexdigit)
                && bytes.get(i + 2).is_some_and(u8::is_ascii_hexdigit))
        {
            return true;
        }
    }
    false
}

/// Decodes `%XX` sequences per `urllib.parse.unquote(s, encoding="utf-8", errors="replace")`:
/// contiguous ASCII segments are percent-decoded and converted via lossy UTF-8, while
/// non-ASCII segments are preserved verbatim.
fn percent_unquote(s: &str) -> String {
    if !s.contains('%') {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while !rest.is_empty() {
        let ascii_len = rest.bytes().take_while(u8::is_ascii).count();
        if ascii_len == 0 {
            let non_ascii_len = rest.find(|c: char| c.is_ascii()).unwrap_or(rest.len());
            out.push_str(&rest[..non_ascii_len]);
            rest = &rest[non_ascii_len..];
            continue;
        }
        let chunk = &rest.as_bytes()[..ascii_len];
        let mut buf = Vec::with_capacity(chunk.len());
        let mut i = 0;
        while i < chunk.len() {
            if chunk[i] == b'%'
                && i + 2 < chunk.len()
                && let (Some(hi), Some(lo)) = (hex_val(chunk[i + 1]), hex_val(chunk[i + 2]))
            {
                buf.push((hi << 4) | lo);
                i += 3;
                continue;
            }
            buf.push(chunk[i]);
            i += 1;
        }
        out.push_str(&String::from_utf8_lossy(&buf));
        rest = &rest[ascii_len..];
    }
    out
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn is_py_printable(s: &str) -> bool {
    s.chars().all(|c| {
        !c.is_control()
            && !(c.is_whitespace() && c != ' ')
            && !matches!(
                c,
                '\u{00ad}'
                    | '\u{061c}'
                    | '\u{180e}'
                    | '\u{200b}'..='\u{200f}'
                    | '\u{202a}'..='\u{202e}'
                    | '\u{2060}'..='\u{206f}'
                    | '\u{feff}'
                    | '\u{fff9}'..='\u{fffb}'
            )
    })
}

fn is_valid_mailto(after_colon: &str) -> bool {
    if after_colon.starts_with("//") || after_colon.contains('#') {
        return false;
    }
    let (path, query) = match after_colon.split_once('?') {
        Some((p, q)) => (p, Some(q)),
        None => (after_colon, None),
    };
    let Some((local, domain)) = path.split_once('@') else {
        return false;
    };
    if local.is_empty()
        || local
            .chars()
            .any(|c| matches!(c, '@' | '/' | ':' | ',' | ';' | '?' | '&' | '%'))
    {
        return false;
    }
    if domain.is_empty()
        || !domain
            .chars()
            .all(|c| c.is_alphanumeric() || matches!(c, '_' | '.' | '-'))
    {
        return false;
    }
    if let Some(q) = query
        && !q.is_empty()
    {
        for field in q.split('&') {
            let Some((key, _)) = field.split_once('=') else {
                return false;
            };
            let key_lower = key.to_ascii_lowercase();
            if !matches!(key_lower.as_str(), "subject" | "body") {
                return false;
            }
        }
    }
    true
}

fn is_valid_http_url(after_colon: &str) -> bool {
    let Some(rest) = after_colon.strip_prefix("//") else {
        return false;
    };
    let netloc = split_host(rest);
    if netloc.is_empty()
        || netloc.contains('@')
        || netloc.contains('%')
        || netloc.ends_with(':')
        || has_nfkc_url_delimiter(netloc)
    {
        return false;
    }
    if let Some(after_open) = netloc.strip_prefix('[') {
        let Some((ipv6, tail)) = after_open.split_once(']') else {
            return false;
        };
        if ipv6.parse::<Ipv6Addr>().is_err() {
            return false;
        }
        if tail.is_empty() {
            return true;
        }
        let Some(port_str) = tail.strip_prefix(':') else {
            return false;
        };
        return is_valid_port(port_str);
    }
    if netloc.contains('[') || netloc.contains(']') {
        return false;
    }
    let (host, port) = match netloc.split_once(':') {
        Some((h, p)) => (h, Some(p)),
        None => (netloc, None),
    };
    if host.is_empty() {
        return false;
    }
    if let Some(port_str) = port {
        return is_valid_port(port_str);
    }
    true
}

fn is_valid_port(port_str: &str) -> bool {
    !port_str.is_empty()
        && port_str.bytes().all(|b| b.is_ascii_digit())
        && port_str.parse::<u16>().is_ok_and(|port| port != 0)
}

fn has_nfkc_url_delimiter(netloc: &str) -> bool {
    netloc.chars().any(|c| {
        matches!(
            c,
            '\u{2044}'
                | '\u{2047}'..='\u{2049}'
                | '\u{2215}'
                | '\u{2a74}'
                | '\u{fe55}'
                | '\u{fe56}'
                | '\u{fe5f}'
                | '\u{fe6b}'
                | '\u{ff03}'
                | '\u{ff0f}'
                | '\u{ff1a}'
                | '\u{ff1f}'
                | '\u{ff20}'
                | '\u{ff3b}'..='\u{ff3d}'
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tlds_table_is_strictly_sorted_ascii_lowercase() {
        assert_eq!(TLDS.len(), 1284);
        assert_eq!(TLDS.first(), Some(&"aaa"));
        assert_eq!(TLDS.last(), Some(&"zw"));
        for pair in TLDS.windows(2) {
            assert!(
                pair[0] < pair[1],
                "TLDS out of order: {} >= {}",
                pair[0],
                pair[1]
            );
        }
        assert!(
            TLDS.iter()
                .all(|t| !t.is_empty() && t.bytes().all(|b| b.is_ascii_lowercase()))
        );
        assert!(is_tld("COM"));
        assert!(is_tld("ai"));
        assert!(is_tld("zip"));
        assert!(!is_tld("csv"));
        assert!(!is_tld("xn--p1ai"));
    }

    #[test]
    fn site_for_normalizes_quotes_case_spaces_and_affixes() {
        assert_eq!(site_for("YouTube"), Some("https://youtube.com"));
        assert_eq!(site_for("the GitHub website"), Some("https://github.com"));
        assert_eq!(
            site_for("  “The   Google   Drive   web  site”  "),
            Some("https://drive.google.com")
        );
        assert_eq!(site_for("reddit site"), Some("https://reddit.com"));
        assert_eq!(site_for("gmail"), Some("https://mail.google.com"));
        assert_eq!(site_for("google docs"), Some("https://docs.google.com"));
        assert_eq!(site_for("google maps"), Some("https://maps.google.com"));
        assert_eq!(site_for("wikipedia"), Some("https://wikipedia.org"));
        assert_eq!(site_for("linkedin"), Some("https://linkedin.com"));
        assert_eq!(site_for("the website"), None);
        assert_eq!(site_for("example.com"), None);
        assert_eq!(site_for("notes"), None);
    }

    #[test]
    fn instant_link_handles_bare_hosts_local_names_and_schemes() {
        assert_eq!(
            instant_link("youtube.com"),
            Some("https://youtube.com".into())
        );
        assert_eq!(
            instant_link("EXAMPLE.COM/path?a=1#h"),
            Some("https://EXAMPLE.COM/path?a=1#h".into())
        );
        assert_eq!(
            instant_link("localhost.dev:8080/api"),
            Some("https://localhost.dev:8080/api".into())
        );
        assert_eq!(instant_link("budget.csv"), None);
        assert_eq!(instant_link("Notes"), None);
        assert_eq!(instant_link("Notes.app"), None);
        assert_eq!(instant_link("com.apple.Safari"), None);
        assert_eq!(instant_link("org.mozilla.firefox"), None);
        assert_eq!(instant_link("zoom.us"), None);
        assert_eq!(instant_link("draw.io"), None);
        assert_eq!(instant_link("battle.net"), None);
        assert_eq!(
            instant_link("javascript:alert(1)"),
            Some("javascript:alert(1)".into())
        );
        assert_eq!(
            instant_link("example.com:80:90"),
            Some("example.com:80:90".into())
        );
        assert_eq!(
            instant_link("example.com:"),
            Some("https://example.com:".into())
        );
    }

    #[test]
    fn planner_link_guards_file_tlds_file_apps_and_limits() {
        assert_eq!(
            planner_link("  youtube.com/watch?v=1  ", None),
            Some("https://youtube.com/watch?v=1".into())
        );
        assert_eq!(planner_link("https://youtube.com", None), None);
        assert_eq!(planner_link("http://youtube.com", None), None);
        assert_eq!(planner_link("main.tf", None), None);
        assert_eq!(planner_link("invoice.zip", None), None);
        assert_eq!(planner_link("main.py", None), None);
        assert_eq!(
            planner_link("news.example.py", None),
            Some("https://news.example.py".into())
        );
        assert_eq!(
            planner_link("claude.ai", None),
            Some("https://claude.ai".into())
        );
        assert_eq!(planner_link("logo.ai", Some("Finder")), None);
        assert_eq!(planner_link("logo.ai", Some("  Visual Studio Code ")), None);
        assert_eq!(
            planner_link("docs.logo.ai", Some("Finder")),
            Some("https://docs.logo.ai".into())
        );
        assert_eq!(planner_link("zoom.us", None), None);
        assert_eq!(planner_link("example.com/bad space", None), None);
        let too_long = format!("example.com/{}", "a".repeat(MAX_LINK_CHARS));
        assert_eq!(planner_link(&too_long, None), None);
        assert_eq!(planner_link("~/Desktop", None), None);
    }

    #[test]
    fn link_error_refuses_network_device_and_program_paths() {
        assert_eq!(link_error(r"\\server\share"), Some(PATH_REFUSED));
        assert_eq!(link_error("//server/share"), Some(PATH_REFUSED));
        assert_eq!(link_error(r"\\?\C:\Windows"), Some(PATH_REFUSED));
        assert_eq!(link_error(r"\\.\PIPE\foo"), Some(PATH_REFUSED));
        assert_eq!(link_error("~"), None);
        assert_eq!(link_error("~/Downloads"), None);
        assert_eq!(link_error("~/Downloads/setup.exe"), Some(PATH_REFUSED));
        assert_eq!(link_error("~/Downloads/setup.EXE. . "), Some(PATH_REFUSED));
        assert_eq!(link_error(r"~\scripts\run.ps1"), Some(PATH_REFUSED));
        assert_eq!(link_error("~/app.appref-ms."), Some(PATH_REFUSED));
        assert_eq!(link_error("~/notes.txt"), None);
        assert_eq!(link_error("Notes"), None);
    }

    #[test]
    fn link_error_validates_schemes_http_and_mailto() {
        assert_eq!(link_error("file:///etc/passwd"), Some(REFUSED));
        assert_eq!(link_error("javascript:alert(1)"), Some(REFUSED));
        assert_eq!(link_error(r"C:\Windows\System32"), Some(REFUSED));
        assert_eq!(link_error("https://example.com/ok?a=1#frag"), None);
        assert_eq!(link_error("http://example.com:8080/a%20b"), None);
        assert_eq!(link_error("http://[::1]:8080/"), None);
        assert_eq!(link_error("http://[2001:db8::1]/"), None);
        assert_eq!(link_error("http://example.com/a b"), Some(INVALID));
        assert_eq!(link_error("http://example.com/%ZZ"), Some(INVALID));
        assert_eq!(link_error("http://example.com/%0a"), Some(INVALID));
        assert_eq!(link_error("http://example.com/%e2%80%ae"), Some(INVALID));
        assert_eq!(link_error("http://user:pass@example.com"), Some(INVALID));
        assert_eq!(link_error("http://example.com%2f@evil.com"), Some(INVALID));
        assert_eq!(link_error("http://example.com:0/"), Some(INVALID));
        assert_eq!(link_error("http://example.com:65536/"), Some(INVALID));
        assert_eq!(link_error("http://example.com:"), Some(INVALID));
        assert_eq!(link_error("http:example.com"), Some(INVALID));
        assert_eq!(link_error("http:///path"), Some(INVALID));
        assert_eq!(link_error("http://[::1]:0/"), Some(INVALID));
        assert_eq!(link_error("http://[invalid]/"), Some(INVALID));
        assert_eq!(link_error("http://example\u{ff0f}evil.com"), Some(INVALID));
        assert_eq!(link_error("http://münchen.de"), None);

        assert_eq!(
            link_error("mailto:user@example.com?subject=hi&body=hello%20world"),
            None
        );
        assert_eq!(link_error("mailto:user@example.com?"), None);
        assert_eq!(
            link_error("mailto:user@example.com?cc=other@example.com"),
            Some(INVALID)
        );
        assert_eq!(link_error("mailto:user@example.com?subject"), Some(INVALID));
        assert_eq!(link_error("mailto://user@example.com"), Some(INVALID));
        assert_eq!(link_error("mailto:user@example.com#frag"), Some(INVALID));
        assert_eq!(link_error("mailto:a@b.com,c@d.com"), Some(INVALID));
        assert_eq!(link_error("mailto:a%40b.com"), Some(INVALID));
        assert_eq!(
            validate_link("file:///tmp/x"),
            Err(LinkError::SchemeRefused)
        );
        assert_eq!(validate_link("~/run.bat"), Err(LinkError::PathRefused));
        assert_eq!(
            validate_link("https://example.com:0"),
            Err(LinkError::InvalidUrl)
        );
    }

    #[test]
    fn domain_label_boundaries_match_regex() {
        assert!(is_bare_domain("a.co"));
        assert!(is_bare_domain(&format!("{}.co", "a".repeat(63))));
        assert!(!is_bare_domain(&format!("{}.co", "a".repeat(64))));
        assert!(!is_bare_domain("-a.co"));
        assert!(!is_bare_domain("a-.co"));
        assert!(!is_bare_domain("a.co."));
        assert!(!is_bare_domain(".a.co"));
        assert!(!is_bare_domain("ex.c"));
        assert!(!is_bare_domain("ex.c1"));
        assert!(!is_bare_domain("localhost"));
    }

    #[test]
    fn percent_unquote_preserves_utf8_and_non_ascii() {
        assert_eq!(percent_unquote("hello%20world"), "hello world");
        assert_eq!(percent_unquote("%C3%A9"), "é");
        assert_eq!(percent_unquote("%C3é%A9"), "\u{fffd}é\u{fffd}");
        assert_eq!(percent_unquote("plain"), "plain");
    }
}
