//! Pure-Rust rewrite of Freefall's `open_sites.py`, `open_links.py`, and `tlds.py`.
//!
//! Provides zero-network, zero-DNS, zero-app-lookup validation and resolution for
//! instant and planner `open <target>` commands:
//! - Curated well-known site table ([`WELL_KNOWN_SITES`] / [`site_for`]), used only
//!   as a fallback after no local app or folder matched an instant `open <name>`.
//! - IANA root-zone ASCII TLD table ([`IANA_TLDS`] / [`is_iana_tld`]) for bare-domain
//!   recognition without false-positiving local filenames like `budget.csv` or `Notes`.
//! - Strict URL / path / scheme safety validation ([`link_error`] / [`validate_link`])
//!   allowing only `http`, `https`, and restricted `mailto` drafts (`subject` / `body`),
//!   while refusing network shares (`\\server\share`, `//server/share`), device paths
//!   (`\\?\`, `\\.\`), Windows drive schemes (`C:\...`), and executable/script/installer
//!   targets under `~`.
//! - Planner bare-domain promotion ([`planner_link`]) with file-extension TLD and
//!   frontmost file-app guards plus the 200-char link ceiling.

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Maximum link length accepted by the client (`OpenTarget.linkURL`).
pub const MAX_LINK_CHARS: usize = 200;

/// Exact Freefall error string when a non-HTTP(S)/mailto scheme is refused.
pub const REFUSED: &str = "open_scheme_refused: use an HTTP or HTTPS link or a mailto draft";

/// Exact Freefall error string when a network share, device path, or `~` program is refused.
pub const PATH_REFUSED: &str =
    "open_path_refused: open a folder on this computer, not a program, a network share or a device";

/// Exact Freefall error string when an HTTP(S) or mailto URL is malformed or unsafe.
pub const INVALID: &str = "open_invalid_url: check the address and encode spaces as %20";

/// Typed error returned by [`validate_link`] and [`resolve_instant_target`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Error)]
pub enum OpenLinkError {
    /// Non-`http`/`https`/`mailto` scheme (including Windows drive paths like `C:\...`).
    #[error("{REFUSED}")]
    SchemeRefused,
    /// Network share (`\\server\share`, `//server/share`), device path (`\\?\`, `\\.\`),
    /// or executable/script/installer/shortcut under `~`.
    #[error("{PATH_REFUSED}")]
    PathRefused,
    /// Malformed HTTP(S) URL, disallowed `mailto` field, invalid percent-encoding,
    /// control/format character (including BiDi overrides), or embedded credentials.
    #[error("{INVALID}")]
    InvalidUrl,
}

impl OpenLinkError {
    /// Returns the exact Freefall wire error message for this rejection.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SchemeRefused => REFUSED,
            Self::PathRefused => PATH_REFUSED,
            Self::InvalidUrl => INVALID,
        }
    }
}

/// Classification produced by [`resolve_instant_target`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ResolvedOpenTarget {
    /// Validated `http://`, `https://`, or `mailto:` target ready for the client.
    Url(String),
    /// Home-relative folder path (`~`, `~/...`, `~\...`) cleared of program extensions.
    HomeFolder(String),
    /// Plain application or folder name to be resolved locally by the client.
    /// Callers may fall back to [`site_for`] only if no local app or folder matches.
    AppOrFolder(String),
}

/// Curated well-known sites an instant `open <name>` may mean when no app has that name.
///
/// The host is never derived from the name, unlisted names get no site, and no path,
/// search, or download page is ever constructed from it.
pub const WELL_KNOWN_SITES: &[(&str, &str)] = &[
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

/// Applications whose own name looks like a host (`zoom.us.app` is the Zoom app).
pub const APP_NAMES_LIKE_HOSTS: &[&str] = &["zoom.us", "draw.io", "battle.net"];

/// Real IANA TLDs that are mostly file extensions; a one-dot name with one of these
/// stays a file name in [`planner_link`] rather than becoming a web host.
pub const FILE_LIKE_TLDS: &[&str] = &[
    "am", "bz", "cc", "java", "mk", "ml", "mm", "mov", "pl", "pm", "ps", "py", "rs", "sc", "sh",
    "so", "tf", "zip",
];

/// Frontmost file-oriented applications that keep a one-dot name (`logo.ai`) as a file
/// in [`planner_link`].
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

/// Program, script, installer, and shortcut extensions refused inside `~` paths.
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

/// Local file/app suffixes preserved as non-URLs in [`instant_link`].
const LOCAL_SUFFIXES: &[&str] = &[".app", ".exe", ".txt", ".md", ".pdf", ".docx", ".xlsx"];

/// Bundle-identifier prefixes (with >= 2 dots) preserved as non-URLs in [`instant_link`].
const BUNDLE_PREFIXES: &[&str] = &["com.", "org.", "net.", "io."];

/// Returns the HTTPS root for `name` when listed in [`WELL_KNOWN_SITES`]
/// (e.g. `"YouTube"`, `"the GitHub website"`), otherwise `None`.
#[must_use]
pub fn site_for(name: &str) -> Option<&'static str> {
    let trimmed = name
        .trim()
        .trim_matches(|c| matches!(c, '"' | '\'' | '“' | '”' | '‘' | '’'));
    let normalized = trimmed
        .to_lowercase()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");

    let without_lead = normalized.strip_prefix("the ").unwrap_or(&normalized);
    let key = without_lead
        .strip_suffix(" web site")
        .or_else(|| without_lead.strip_suffix(" website"))
        .or_else(|| without_lead.strip_suffix(" site"))
        .unwrap_or(without_lead);

    WELL_KNOWN_SITES
        .iter()
        .find_map(|&(site_key, url)| (site_key == key).then_some(url))
}

/// Returns `true` if `tld` is an ASCII top-level domain in the IANA root zone
/// (case-insensitive, zero-allocation binary search over [`IANA_TLDS`]).
#[must_use]
pub fn is_iana_tld(tld: &str) -> bool {
    let bytes = tld.as_bytes();
    if bytes.len() < 2 || bytes.len() > 63 || !bytes.iter().all(u8::is_ascii_alphabetic) {
        return false;
    }
    let mut buf = [0u8; 63];
    for (dst, &src) in buf.iter_mut().zip(bytes) {
        *dst = src.to_ascii_lowercase();
    }
    // SAFETY: `buf[..bytes.len()]` contains only ASCII lowercase alphabetic bytes.
    let lower = std::str::from_utf8(&buf[..bytes.len()]).unwrap_or("");
    IANA_TLDS.binary_search(&lower).is_ok()
}

/// Recognizes explicit schemes (even when invalid, so the planner never retries them)
/// and bare domains whose top-level domain is in the IANA root zone.
///
/// Bare local names such as `"budget.csv"`, `"Notes"`, `"Notes.app"`, `"com.apple.Safari"`,
/// and `"zoom.us"` return `None` so the client resolves them as an app or folder.
#[must_use]
pub fn instant_link(name: &str) -> Option<String> {
    let host = name.split(['/', '#', '?']).next().unwrap_or(name);
    let (domain, port) = match host.split_once(':') {
        Some((d, p)) => (d, p),
        None => (host, ""),
    };

    let lower_domain = domain.to_ascii_lowercase();
    let dot_count = domain.bytes().filter(|&b| b == b'.').count();

    let is_bundle = dot_count >= 2
        && BUNDLE_PREFIXES
            .iter()
            .any(|prefix| lower_domain.starts_with(prefix));
    let is_local_suffix = LOCAL_SUFFIXES
        .iter()
        .any(|suffix| lower_domain.ends_with(suffix));
    let is_app_host = APP_NAMES_LIKE_HOSTS.contains(&lower_domain.as_str());
    let local = is_bundle || is_local_suffix || is_app_host;

    let real_tld = domain
        .rsplit_once('.')
        .is_some_and(|(_, tld)| is_iana_tld(tld));

    if !local
        && real_tld
        && is_valid_domain(domain)
        && (port.is_empty() || port.bytes().all(|b| b.is_ascii_digit()))
    {
        return Some(format!("https://{name}"));
    }

    if extract_scheme(name).is_some() {
        return Some(name.to_owned());
    }

    None
}

/// Returns the HTTPS link a planner's `open "name"` means, else `None`.
///
/// Applies the same bare-domain rule as [`instant_link`], but keeps one-dot names as
/// files when their TLD is in [`FILE_LIKE_TLDS`] or the frontmost app (`front`) is in
/// [`FILE_APPS`]. Also enforces [`MAX_LINK_CHARS`] and [`link_error`].
/// Already-explicit URLs (e.g. `"https://example.com"`) return `None`.
#[must_use]
pub fn planner_link(name: &str, front: Option<&str>) -> Option<String> {
    let name = name.trim();
    let link = instant_link(name)?;
    if !link.starts_with("https://") || link == name {
        return None;
    }

    let host_with_port = name.split(['/', '#', '?']).next().unwrap_or(name);
    let host = host_with_port
        .split_once(':')
        .map_or(host_with_port, |(h, _)| h);

    if host.bytes().filter(|&b| b == b'.').count() == 1 {
        if let Some((_, tld)) = host.rsplit_once('.')
            && FILE_LIKE_TLDS
                .iter()
                .any(|ext| tld.eq_ignore_ascii_case(ext))
        {
            return None;
        }
        if let Some(front_app) = front {
            let folded = front_app.trim().to_lowercase();
            if FILE_APPS.contains(&folded.as_str()) {
                return None;
            }
        }
    }

    if link.chars().count() > MAX_LINK_CHARS || link_error(&link).is_some() {
        return None;
    }

    Some(link)
}

/// Validates an `open` target, returning `Err(OpenLinkError)` if refused or invalid.
///
/// Plain app names and safe `~` folder paths return `Ok(())`.
pub fn validate_link(name: &str) -> Result<(), OpenLinkError> {
    let name = name.trim();
    if is_network_or_device(name) {
        return Err(OpenLinkError::PathRefused);
    }
    if is_home_path(name) {
        return if has_program_extension(name) {
            Err(OpenLinkError::PathRefused)
        } else {
            Ok(())
        };
    }

    let Some(scheme_raw) = extract_scheme(name) else {
        return Ok(());
    };
    let scheme = scheme_raw.to_ascii_lowercase();
    if !matches!(scheme.as_str(), "http" | "https" | "mailto") {
        return Err(OpenLinkError::SchemeRefused);
    }

    if has_disallowed_raw_chars_or_bad_percent(name) || !is_unquoted_printable(name) {
        return Err(OpenLinkError::InvalidUrl);
    }

    if scheme == "mailto" {
        validate_mailto(name)
    } else {
        validate_http_url(name, scheme_raw.len())
    }
}

/// Validates an `open` target, returning the exact Freefall error message or `None`.
#[must_use]
pub fn link_error(name: &str) -> Option<&'static str> {
    validate_link(name).err().map(OpenLinkError::as_str)
}

/// High-level instant `open <name>` resolver combining [`validate_link`] and
/// [`instant_link`].
///
/// - Refuses network shares, device paths, `~` programs, unknown schemes, and malformed URLs.
/// - Promotes valid bare domains to `https://...` and validates the resulting link.
/// - Preserves safe `~` folder paths and plain app/folder names for local resolution.
pub fn resolve_instant_target(name: &str) -> Result<ResolvedOpenTarget, OpenLinkError> {
    let trimmed = name.trim();

    if let Some(url) = instant_link(trimmed) {
        validate_link(&url)?;
        return Ok(ResolvedOpenTarget::Url(url));
    }

    validate_link(trimmed)?;

    if is_home_path(trimmed) {
        return Ok(ResolvedOpenTarget::HomeFolder(trimmed.to_owned()));
    }

    Ok(ResolvedOpenTarget::AppOrFolder(trimmed.to_owned()))
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

fn is_network_or_device(s: &str) -> bool {
    let b = s.as_bytes();
    b.len() >= 2 && matches!(b[0], b'\\' | b'/') && matches!(b[1], b'\\' | b'/')
}

fn is_home_path(s: &str) -> bool {
    s == "~" || s.starts_with("~/") || s.starts_with("~\\")
}

fn has_program_extension(s: &str) -> bool {
    let trimmed = s.trim_end_matches(['.', ' ']);
    let Some((_, ext)) = trimmed.rsplit_once('.') else {
        return false;
    };
    PROGRAM_EXTENSIONS
        .iter()
        .any(|prog| ext.eq_ignore_ascii_case(prog))
}

fn extract_scheme(s: &str) -> Option<&str> {
    let bytes = s.as_bytes();
    if bytes.is_empty() || !bytes[0].is_ascii_alphabetic() {
        return None;
    }
    let mut i = 1;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b':' {
            return Some(&s[..i]);
        }
        if b.is_ascii_alphanumeric() || matches!(b, b'+' | b'.' | b'-') {
            i += 1;
        } else {
            return None;
        }
    }
    None
}

fn is_valid_domain(domain: &str) -> bool {
    if !domain.is_ascii() {
        return false;
    }
    let Some((prefix, tld)) = domain.rsplit_once('.') else {
        return false;
    };
    if !(2..=63).contains(&tld.len()) || !tld.bytes().all(|b| b.is_ascii_alphabetic()) {
        return false;
    }
    for label in prefix.split('.') {
        let bytes = label.as_bytes();
        if bytes.is_empty() || bytes.len() > 63 {
            return false;
        }
        if !bytes[0].is_ascii_alphanumeric() || !bytes[bytes.len() - 1].is_ascii_alphanumeric() {
            return false;
        }
        if !bytes
            .iter()
            .all(|b| b.is_ascii_alphanumeric() || *b == b'-')
        {
            return false;
        }
    }
    true
}

fn has_disallowed_raw_chars_or_bad_percent(s: &str) -> bool {
    let bytes = s.as_bytes();
    for (idx, ch) in s.char_indices() {
        if ch.is_whitespace() || matches!(ch, '\\' | '"' | '<' | '>') {
            return true;
        }
        if ch == '%' {
            let valid_hex = idx + 2 < bytes.len()
                && bytes[idx + 1].is_ascii_hexdigit()
                && bytes[idx + 2].is_ascii_hexdigit();
            if !valid_hex {
                return true;
            }
        }
    }
    false
}

fn hex_val(b: u8) -> u8 {
    match b {
        b'0'..=b'9' => b - b'0',
        b'a'..=b'f' => b - b'a' + 10,
        b'A'..=b'F' => b - b'A' + 10,
        _ => 0,
    }
}

fn is_unquoted_printable(s: &str) -> bool {
    let bytes = s.as_bytes();
    let mut decoded = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            let hi = hex_val(bytes[i + 1]);
            let lo = hex_val(bytes[i + 2]);
            decoded.push((hi << 4) | lo);
            i += 3;
        } else {
            decoded.push(bytes[i]);
            i += 1;
        }
    }
    let unquoted = String::from_utf8_lossy(&decoded);
    unquoted.chars().all(is_printable_char)
}

/// Matches Python's `str.isprintable()` semantics for security-relevant categories:
/// allows ASCII `0x20..=0x7E` and printable Unicode, while rejecting control chars (`Cc`),
/// format/BiDi/zero-width chars (`Cf`), line/paragraph/non-ASCII space separators
/// (`Zl`, `Zp`, `Zs` except `' '`), private-use (`Co`), and noncharacters.
fn is_printable_char(c: char) -> bool {
    if c.is_ascii() {
        return (' '..='~').contains(&c);
    }
    if c.is_control() || c.is_whitespace() {
        return false;
    }
    let u = c as u32;
    // Unicode Format (Cf), BiDi overrides/isolates, zero-width chars, BOM, soft hyphen,
    // interlinear annotations, tag characters, private-use areas, and noncharacters.
    let is_format_or_special = matches!(
        u,
        0x00AD
            | 0x0600..=0x0605
            | 0x061C
            | 0x06DD
            | 0x070F
            | 0x0890..=0x0891
            | 0x08E2
            | 0x180E
            | 0x200B..=0x200F
            | 0x202A..=0x202E
            | 0x2060..=0x206F
            | 0xFEFF
            | 0xFFF9..=0xFFFB
            | 0x110BD
            | 0x110CD
            | 0x13430..=0x1343F
            | 0x1BCA0..=0x1BCA3
            | 0x1D173..=0x1D17A
            | 0xE0000..=0xE0FFF
            | 0xE000..=0xF8FF
            | 0xF0000..=0xFFFFD
            | 0x100000..=0x10FFFD
            | 0xFDD0..=0xFDEF
    ) || (u & 0xFFFF) >= 0xFFFE;
    !is_format_or_special
}

fn validate_mailto(name: &str) -> Result<(), OpenLinkError> {
    // "mailto:" is always 7 ASCII bytes regardless of case.
    let rest = &name[7..];
    if rest.starts_with("//") || name.contains('#') {
        return Err(OpenLinkError::InvalidUrl);
    }
    let (path, query) = match rest.split_once('?') {
        Some((p, q)) => (p, Some(q)),
        None => (rest, None),
    };

    // Match `r"[^@/:,;?&%]+@[\w.-]+"` (fullmatch).
    let Some((local_part, domain_part)) = path.split_once('@') else {
        return Err(OpenLinkError::InvalidUrl);
    };
    if local_part.is_empty()
        || domain_part.is_empty()
        || local_part
            .chars()
            .any(|c| matches!(c, '@' | '/' | ':' | ',' | ';' | '?' | '&' | '%'))
        || !domain_part
            .chars()
            .all(|c| c.is_alphanumeric() || matches!(c, '_' | '.' | '-'))
    {
        return Err(OpenLinkError::InvalidUrl);
    }

    if let Some(q) = query
        && !q.is_empty()
    {
        for field in q.split('&') {
            let Some((key, _)) = field.split_once('=') else {
                return Err(OpenLinkError::InvalidUrl);
            };
            if !key.eq_ignore_ascii_case("subject") && !key.eq_ignore_ascii_case("body") {
                return Err(OpenLinkError::InvalidUrl);
            }
        }
    }

    Ok(())
}

fn validate_http_url(name: &str, scheme_len: usize) -> Result<(), OpenLinkError> {
    let rest = &name[scheme_len + 1..];
    let Some(after_slashes) = rest.strip_prefix("//") else {
        return Err(OpenLinkError::InvalidUrl);
    };
    let netloc = after_slashes
        .split(['/', '?', '#'])
        .next()
        .unwrap_or(after_slashes);

    if netloc.is_empty() || netloc.contains('@') || netloc.contains('%') || netloc.ends_with(':') {
        return Err(OpenLinkError::InvalidUrl);
    }

    let (host, port_opt) = if let Some(inner) = netloc.strip_prefix('[') {
        let Some((ipv6, trailing)) = inner.split_once(']') else {
            return Err(OpenLinkError::InvalidUrl);
        };
        if ipv6.is_empty() || ipv6.contains('[') {
            return Err(OpenLinkError::InvalidUrl);
        }
        let port = if trailing.is_empty() {
            None
        } else if let Some(p) = trailing.strip_prefix(':') {
            Some(p)
        } else {
            return Err(OpenLinkError::InvalidUrl);
        };
        (ipv6, port)
    } else {
        if netloc.contains('[') || netloc.contains(']') {
            return Err(OpenLinkError::InvalidUrl);
        }
        match netloc.split_once(':') {
            Some((h, p)) => (h, Some(p)),
            None => (netloc, None),
        }
    };

    if host.is_empty() {
        return Err(OpenLinkError::InvalidUrl);
    }

    if let Some(port_str) = port_opt {
        if port_str.is_empty() || !port_str.bytes().all(|b| b.is_ascii_digit()) {
            return Err(OpenLinkError::InvalidUrl);
        }
        let port: u16 = port_str.parse().map_err(|_| OpenLinkError::InvalidUrl)?;
        if port == 0 {
            return Err(OpenLinkError::InvalidUrl);
        }
    }

    Ok(())
}

/// Top-level domains from the IANA root zone (ASCII only, sorted ascending).
///
/// Source: `https://data.iana.org/TLD/tlds-alpha-by-domain.txt`
/// (Version 2026121600, Last Updated Wed Dec 16 07:07:02 2026 UTC).
pub const IANA_TLDS: &[&str] = &[
    "aaa",
    "aarp",
    "abb",
    "abbott",
    "abbvie",
    "abc",
    "able",
    "abogado",
    "abudhabi",
    "ac",
    "academy",
    "accenture",
    "accountant",
    "accountants",
    "aco",
    "actor",
    "ad",
    "ads",
    "adult",
    "ae",
    "aeg",
    "aero",
    "aetna",
    "af",
    "afl",
    "africa",
    "ag",
    "agakhan",
    "agency",
    "ai",
    "aig",
    "airbus",
    "airforce",
    "airtel",
    "akdn",
    "al",
    "alibaba",
    "alipay",
    "allfinanz",
    "allstate",
    "ally",
    "alsace",
    "alstom",
    "am",
    "amazon",
    "americanexpress",
    "americanfamily",
    "amex",
    "amfam",
    "amica",
    "amsterdam",
    "analytics",
    "android",
    "anquan",
    "anz",
    "ao",
    "aol",
    "apartments",
    "app",
    "apple",
    "aq",
    "aquarelle",
    "ar",
    "arab",
    "aramco",
    "archi",
    "army",
    "arpa",
    "art",
    "arte",
    "as",
    "asda",
    "asia",
    "associates",
    "at",
    "athleta",
    "attorney",
    "au",
    "auction",
    "audi",
    "audible",
    "audio",
    "auspost",
    "author",
    "auto",
    "autos",
    "aw",
    "aws",
    "ax",
    "axa",
    "az",
    "azure",
    "ba",
    "baby",
    "baidu",
    "banamex",
    "band",
    "bank",
    "bar",
    "barcelona",
    "barclaycard",
    "barclays",
    "barefoot",
    "bargains",
    "baseball",
    "basketball",
    "bauhaus",
    "bayern",
    "bb",
    "bbc",
    "bbt",
    "bbva",
    "bcg",
    "bcn",
    "bd",
    "be",
    "beats",
    "beauty",
    "beer",
    "berlin",
    "best",
    "bestbuy",
    "bet",
    "bf",
    "bg",
    "bh",
    "bharti",
    "bi",
    "bible",
    "bid",
    "bike",
    "bing",
    "bingo",
    "bio",
    "biz",
    "bj",
    "black",
    "blackfriday",
    "blockbuster",
    "blog",
    "bloomberg",
    "blue",
    "bm",
    "bms",
    "bmw",
    "bn",
    "bnpparibas",
    "bo",
    "boats",
    "boehringer",
    "bofa",
    "bom",
    "bond",
    "boo",
    "book",
    "booking",
    "bosch",
    "bostik",
    "boston",
    "bot",
    "boutique",
    "box",
    "br",
    "bradesco",
    "bridgestone",
    "broadway",
    "broker",
    "brother",
    "brussels",
    "bs",
    "bt",
    "build",
    "builders",
    "business",
    "buy",
    "buzz",
    "bv",
    "bw",
    "by",
    "bz",
    "bzh",
    "ca",
    "cab",
    "cafe",
    "cal",
    "call",
    "calvinklein",
    "cam",
    "camera",
    "camp",
    "canon",
    "capetown",
    "capital",
    "capitalone",
    "car",
    "caravan",
    "cards",
    "care",
    "career",
    "careers",
    "cars",
    "casa",
    "case",
    "cash",
    "casino",
    "cat",
    "catering",
    "catholic",
    "cba",
    "cbn",
    "cbre",
    "cc",
    "cd",
    "center",
    "ceo",
    "cern",
    "cf",
    "cfa",
    "cfd",
    "cg",
    "ch",
    "chanel",
    "channel",
    "charity",
    "chase",
    "chat",
    "cheap",
    "chintai",
    "christmas",
    "chrome",
    "church",
    "ci",
    "cipriani",
    "circle",
    "cisco",
    "citadel",
    "citi",
    "citic",
    "city",
    "ck",
    "cl",
    "claims",
    "cleaning",
    "click",
    "clinic",
    "clinique",
    "clothing",
    "cloud",
    "club",
    "clubmed",
    "cm",
    "cn",
    "co",
    "coach",
    "codes",
    "coffee",
    "college",
    "cologne",
    "com",
    "commbank",
    "community",
    "company",
    "compare",
    "computer",
    "comsec",
    "condos",
    "construction",
    "consulting",
    "contact",
    "contractors",
    "cooking",
    "cool",
    "coop",
    "corsica",
    "country",
    "coupon",
    "coupons",
    "courses",
    "cpa",
    "cr",
    "credit",
    "creditcard",
    "creditunion",
    "cricket",
    "crown",
    "crs",
    "cruise",
    "cruises",
    "cu",
    "cuisinella",
    "cv",
    "cw",
    "cx",
    "cy",
    "cymru",
    "cyou",
    "cz",
    "dad",
    "dance",
    "data",
    "date",
    "dating",
    "datsun",
    "day",
    "dclk",
    "dds",
    "de",
    "deal",
    "dealer",
    "deals",
    "degree",
    "delivery",
    "dell",
    "deloitte",
    "delta",
    "democrat",
    "dental",
    "dentist",
    "desi",
    "design",
    "dev",
    "dhl",
    "diamonds",
    "diet",
    "digital",
    "direct",
    "directory",
    "discount",
    "discover",
    "dish",
    "diy",
    "dj",
    "dk",
    "dm",
    "dnp",
    "do",
    "docs",
    "doctor",
    "dog",
    "domains",
    "dot",
    "download",
    "drive",
    "dtv",
    "dubai",
    "dupont",
    "durban",
    "dvag",
    "dvr",
    "dz",
    "earth",
    "eat",
    "ec",
    "eco",
    "edeka",
    "edu",
    "education",
    "ee",
    "eg",
    "email",
    "emerck",
    "energy",
    "engineer",
    "engineering",
    "enterprises",
    "epson",
    "equipment",
    "er",
    "ericsson",
    "erni",
    "es",
    "esq",
    "estate",
    "et",
    "eu",
    "eurovision",
    "eus",
    "events",
    "exchange",
    "expert",
    "exposed",
    "express",
    "extraspace",
    "fage",
    "fail",
    "fairwinds",
    "faith",
    "family",
    "fan",
    "fans",
    "farm",
    "farmers",
    "fashion",
    "fast",
    "fedex",
    "feedback",
    "ferrari",
    "ferrero",
    "fi",
    "fidelity",
    "fido",
    "film",
    "final",
    "finance",
    "financial",
    "fire",
    "firestone",
    "firmdale",
    "fish",
    "fishing",
    "fit",
    "fitness",
    "fj",
    "fk",
    "flickr",
    "flights",
    "flir",
    "florist",
    "flowers",
    "fly",
    "fm",
    "fo",
    "foo",
    "food",
    "football",
    "ford",
    "forex",
    "forsale",
    "forum",
    "foundation",
    "fox",
    "fr",
    "free",
    "fresenius",
    "frl",
    "frogans",
    "frontier",
    "ftr",
    "fujitsu",
    "fun",
    "fund",
    "furniture",
    "futbol",
    "fyi",
    "ga",
    "gal",
    "gallery",
    "gallo",
    "gallup",
    "game",
    "games",
    "gap",
    "garden",
    "gay",
    "gb",
    "gbiz",
    "gd",
    "gdn",
    "ge",
    "gea",
    "gent",
    "genting",
    "george",
    "gf",
    "gg",
    "ggee",
    "gh",
    "gi",
    "gift",
    "gifts",
    "gives",
    "giving",
    "gl",
    "glass",
    "gle",
    "global",
    "globo",
    "gm",
    "gmail",
    "gmbh",
    "gmo",
    "gmx",
    "gn",
    "godaddy",
    "gold",
    "goldpoint",
    "golf",
    "goodyear",
    "goog",
    "google",
    "gop",
    "got",
    "gov",
    "gp",
    "gq",
    "gr",
    "grainger",
    "graphics",
    "gratis",
    "green",
    "gripe",
    "grocery",
    "group",
    "gs",
    "gt",
    "gu",
    "gucci",
    "guge",
    "guide",
    "guitars",
    "guru",
    "gw",
    "gy",
    "hair",
    "hamburg",
    "hangout",
    "haus",
    "hbo",
    "hdfc",
    "hdfcbank",
    "health",
    "healthcare",
    "help",
    "here",
    "hermes",
    "hiphop",
    "hisamitsu",
    "hitachi",
    "hiv",
    "hk",
    "hkt",
    "hm",
    "hn",
    "hockey",
    "holdings",
    "holiday",
    "homedepot",
    "homegoods",
    "homes",
    "homesense",
    "honda",
    "horse",
    "hospital",
    "host",
    "hosting",
    "hot",
    "hotels",
    "hotmail",
    "house",
    "how",
    "hr",
    "hsbc",
    "ht",
    "hu",
    "hughes",
    "hyatt",
    "hyundai",
    "ibm",
    "icbc",
    "ice",
    "icu",
    "id",
    "ie",
    "ieee",
    "ifm",
    "ikano",
    "il",
    "im",
    "imamat",
    "imdb",
    "immo",
    "immobilien",
    "in",
    "inc",
    "industries",
    "infiniti",
    "info",
    "ing",
    "ink",
    "institute",
    "insurance",
    "insure",
    "int",
    "international",
    "intuit",
    "investments",
    "io",
    "ipiranga",
    "iq",
    "ir",
    "irish",
    "is",
    "ismaili",
    "ist",
    "istanbul",
    "it",
    "itau",
    "itv",
    "jaguar",
    "java",
    "jcb",
    "je",
    "jeep",
    "jetzt",
    "jewelry",
    "jio",
    "jll",
    "jm",
    "jmp",
    "jnj",
    "jo",
    "jobs",
    "joburg",
    "jot",
    "joy",
    "jp",
    "jpmorgan",
    "jprs",
    "juegos",
    "kaufen",
    "kddi",
    "ke",
    "kerryhotels",
    "kerryproperties",
    "kfh",
    "kg",
    "kh",
    "ki",
    "kia",
    "kids",
    "kim",
    "kindle",
    "kitchen",
    "kiwi",
    "km",
    "kn",
    "koeln",
    "komatsu",
    "kosher",
    "kp",
    "kpmg",
    "kpn",
    "kr",
    "krd",
    "kred",
    "kuokgroup",
    "kw",
    "ky",
    "kyoto",
    "kz",
    "la",
    "lacaixa",
    "lamborghini",
    "lamer",
    "land",
    "landrover",
    "lanxess",
    "lasalle",
    "lat",
    "latino",
    "latrobe",
    "law",
    "lawyer",
    "lb",
    "lc",
    "lds",
    "lease",
    "leclerc",
    "lefrak",
    "legal",
    "lego",
    "lexus",
    "lgbt",
    "li",
    "lidl",
    "life",
    "lifeinsurance",
    "lifestyle",
    "lighting",
    "like",
    "lilly",
    "limited",
    "limo",
    "lincoln",
    "link",
    "live",
    "living",
    "lk",
    "llc",
    "llp",
    "loan",
    "loans",
    "locker",
    "locus",
    "lol",
    "london",
    "lotte",
    "lotto",
    "love",
    "lpl",
    "lplfinancial",
    "lr",
    "ls",
    "lt",
    "ltd",
    "ltda",
    "lu",
    "lundbeck",
    "luxe",
    "luxury",
    "lv",
    "ly",
    "ma",
    "madrid",
    "maif",
    "maison",
    "makeup",
    "man",
    "management",
    "mango",
    "map",
    "market",
    "marketing",
    "markets",
    "marriott",
    "marshalls",
    "mattel",
    "mba",
    "mc",
    "mckinsey",
    "md",
    "me",
    "med",
    "media",
    "meet",
    "melbourne",
    "meme",
    "memorial",
    "men",
    "menu",
    "merck",
    "merckmsd",
    "mg",
    "mh",
    "miami",
    "microsoft",
    "mil",
    "mini",
    "mint",
    "mit",
    "mitsubishi",
    "mk",
    "ml",
    "mlb",
    "mls",
    "mm",
    "mma",
    "mn",
    "mo",
    "mobi",
    "mobile",
    "moda",
    "moe",
    "moi",
    "mom",
    "monash",
    "money",
    "monster",
    "mormon",
    "mortgage",
    "moscow",
    "moto",
    "motorcycles",
    "mov",
    "movie",
    "mp",
    "mq",
    "mr",
    "ms",
    "msd",
    "mt",
    "mtn",
    "mtr",
    "mu",
    "museum",
    "music",
    "mv",
    "mw",
    "mx",
    "my",
    "mz",
    "na",
    "nab",
    "nagoya",
    "name",
    "navy",
    "nba",
    "nc",
    "ne",
    "nec",
    "net",
    "netbank",
    "netflix",
    "network",
    "neustar",
    "new",
    "news",
    "next",
    "nextdirect",
    "nexus",
    "nf",
    "nfl",
    "ng",
    "ngo",
    "nhk",
    "ni",
    "nico",
    "nike",
    "nikon",
    "ninja",
    "nissan",
    "nissay",
    "nl",
    "no",
    "nokia",
    "norton",
    "now",
    "nowruz",
    "nowtv",
    "np",
    "nr",
    "nra",
    "nrw",
    "ntt",
    "nu",
    "nyc",
    "nz",
    "obi",
    "observer",
    "office",
    "okinawa",
    "olayan",
    "olayangroup",
    "ollo",
    "om",
    "omega",
    "one",
    "ong",
    "onl",
    "online",
    "ooo",
    "open",
    "oracle",
    "orange",
    "org",
    "organic",
    "origins",
    "osaka",
    "otsuka",
    "ott",
    "ovh",
    "pa",
    "page",
    "panasonic",
    "paris",
    "pars",
    "partners",
    "parts",
    "party",
    "pay",
    "pccw",
    "pe",
    "pet",
    "pf",
    "pfizer",
    "pg",
    "ph",
    "pharmacy",
    "phd",
    "philips",
    "phone",
    "photo",
    "photography",
    "photos",
    "physio",
    "pics",
    "pictet",
    "pictures",
    "pid",
    "pin",
    "ping",
    "pink",
    "pioneer",
    "pizza",
    "pk",
    "pl",
    "place",
    "play",
    "playstation",
    "plumbing",
    "plus",
    "pm",
    "pn",
    "pnc",
    "pohl",
    "poker",
    "politie",
    "porn",
    "post",
    "pr",
    "praxi",
    "press",
    "prime",
    "pro",
    "prod",
    "productions",
    "prof",
    "progressive",
    "promo",
    "properties",
    "property",
    "protection",
    "pru",
    "prudential",
    "ps",
    "pt",
    "pub",
    "pw",
    "pwc",
    "py",
    "qa",
    "qpon",
    "quebec",
    "quest",
    "racing",
    "radio",
    "re",
    "read",
    "realestate",
    "realtor",
    "realty",
    "recipes",
    "red",
    "redumbrella",
    "rehab",
    "reise",
    "reisen",
    "reit",
    "reliance",
    "ren",
    "rent",
    "rentals",
    "repair",
    "report",
    "republican",
    "rest",
    "restaurant",
    "review",
    "reviews",
    "rexroth",
    "rich",
    "richardli",
    "ricoh",
    "ril",
    "rio",
    "rip",
    "ro",
    "rocks",
    "rodeo",
    "rogers",
    "room",
    "rs",
    "rsvp",
    "ru",
    "rugby",
    "ruhr",
    "run",
    "rw",
    "rwe",
    "ryukyu",
    "sa",
    "saarland",
    "safe",
    "safety",
    "sakura",
    "sale",
    "salon",
    "samsclub",
    "samsung",
    "sandvik",
    "sandvikcoromant",
    "sanofi",
    "sap",
    "sarl",
    "sas",
    "save",
    "saxo",
    "sb",
    "sbi",
    "sbs",
    "sc",
    "scb",
    "schaeffler",
    "schmidt",
    "scholarships",
    "school",
    "schule",
    "schwarz",
    "science",
    "scot",
    "sd",
    "se",
    "search",
    "seat",
    "secure",
    "security",
    "seek",
    "select",
    "sener",
    "services",
    "seven",
    "sew",
    "sex",
    "sexy",
    "sfr",
    "sg",
    "sh",
    "shangrila",
    "sharp",
    "shell",
    "shia",
    "shiksha",
    "shoes",
    "shop",
    "shopping",
    "shouji",
    "show",
    "si",
    "silk",
    "sina",
    "singles",
    "site",
    "sj",
    "sk",
    "ski",
    "skin",
    "sky",
    "skype",
    "sl",
    "sling",
    "sm",
    "smart",
    "smile",
    "sn",
    "sncf",
    "so",
    "soccer",
    "social",
    "softbank",
    "software",
    "sohu",
    "solar",
    "solutions",
    "song",
    "sony",
    "soy",
    "spa",
    "space",
    "sport",
    "spot",
    "sr",
    "srl",
    "ss",
    "st",
    "stada",
    "staples",
    "star",
    "statebank",
    "statefarm",
    "stc",
    "stcgroup",
    "stockholm",
    "storage",
    "store",
    "stream",
    "studio",
    "study",
    "style",
    "su",
    "sucks",
    "supplies",
    "supply",
    "support",
    "surf",
    "surgery",
    "suzuki",
    "sv",
    "swatch",
    "swiss",
    "sx",
    "sy",
    "sydney",
    "systems",
    "sz",
    "tab",
    "taipei",
    "talk",
    "taobao",
    "target",
    "tatamotors",
    "tatar",
    "tattoo",
    "tax",
    "taxi",
    "tc",
    "tci",
    "td",
    "tdk",
    "team",
    "tech",
    "technology",
    "tel",
    "temasek",
    "tennis",
    "teva",
    "tf",
    "tg",
    "th",
    "thd",
    "theater",
    "theatre",
    "tiaa",
    "tickets",
    "tienda",
    "tips",
    "tires",
    "tirol",
    "tj",
    "tjmaxx",
    "tjx",
    "tk",
    "tkmaxx",
    "tl",
    "tm",
    "tmall",
    "tn",
    "to",
    "today",
    "tokyo",
    "tools",
    "top",
    "toray",
    "toshiba",
    "total",
    "tours",
    "town",
    "toyota",
    "toys",
    "tr",
    "trade",
    "trading",
    "training",
    "travel",
    "travelers",
    "travelersinsurance",
    "trust",
    "trv",
    "tt",
    "tube",
    "tui",
    "tunes",
    "tushu",
    "tv",
    "tvs",
    "tw",
    "tz",
    "ua",
    "ubank",
    "ubs",
    "ug",
    "uk",
    "unicom",
    "university",
    "uno",
    "uol",
    "ups",
    "us",
    "uy",
    "uz",
    "va",
    "vacations",
    "vana",
    "vanguard",
    "vc",
    "ve",
    "vegas",
    "ventures",
    "verisign",
    "versicherung",
    "vet",
    "vg",
    "vi",
    "viajes",
    "video",
    "vig",
    "viking",
    "villas",
    "vin",
    "vip",
    "virgin",
    "visa",
    "vision",
    "viva",
    "vivo",
    "vlaanderen",
    "vn",
    "vodka",
    "volvo",
    "vote",
    "voting",
    "voto",
    "voyage",
    "vu",
    "wales",
    "walmart",
    "walter",
    "wang",
    "wanggou",
    "watch",
    "watches",
    "weather",
    "weatherchannel",
    "web",
    "webcam",
    "weber",
    "website",
    "wed",
    "wedding",
    "weibo",
    "weir",
    "wf",
    "whoswho",
    "wien",
    "wiki",
    "williamhill",
    "win",
    "windows",
    "wine",
    "winners",
    "wme",
    "woodside",
    "work",
    "works",
    "world",
    "wow",
    "ws",
    "wtc",
    "wtf",
    "xbox",
    "xerox",
    "xin",
    "xxx",
    "xyz",
    "yachts",
    "yahoo",
    "yamaxun",
    "yandex",
    "ye",
    "yodobashi",
    "yoga",
    "yokohama",
    "you",
    "youtube",
    "yt",
    "yun",
    "za",
    "zappos",
    "zara",
    "zero",
    "zip",
    "zm",
    "zone",
    "zuerich",
    "zw",
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn curated_well_known_sites_resolve_and_strip_wrappers() {
        assert_eq!(site_for("YouTube"), Some("https://youtube.com"));
        assert_eq!(site_for("the GitHub website"), Some("https://github.com"));
        assert_eq!(site_for("  “Gmail”  "), Some("https://mail.google.com"));
        assert_eq!(
            site_for("the Google   Drive web   site"),
            Some("https://drive.google.com")
        );
        assert_eq!(
            site_for("'Google Docs site'"),
            Some("https://docs.google.com")
        );
        assert_eq!(site_for("Google Maps"), Some("https://maps.google.com"));
        assert_eq!(site_for("Wikipedia"), Some("https://wikipedia.org"));
        assert_eq!(site_for("the reddit site"), Some("https://reddit.com"));
        assert_eq!(site_for("LinkedIn"), Some("https://linkedin.com"));

        // Never synthesizes unlisted hosts or paths.
        assert_eq!(site_for("example"), None);
        assert_eq!(site_for("the site"), None);
        assert_eq!(site_for("youtube.com/watch"), None);
        assert_eq!(site_for(""), None);
    }

    #[test]
    fn iana_tld_table_is_sorted_ascii_and_complete() {
        assert_eq!(IANA_TLDS.len(), 1284);
        assert!(IANA_TLDS.windows(2).all(|w| w[0] < w[1]));
        assert!(IANA_TLDS.iter().all(|t| {
            t.is_ascii() && t.bytes().all(|b| b.is_ascii_lowercase()) && (2..=63).contains(&t.len())
        }));
        for real in ["com", "org", "io", "uk", "de", "dev", "app", "COM", "CoM"] {
            assert!(is_iana_tld(real), "{real}");
        }
        for fake in ["csv", "notatld", "heic", "local", "localhost", "", "a"] {
            assert!(!is_iana_tld(fake), "{fake}");
        }
    }

    #[test]
    fn instant_link_recognizes_domains_and_explicit_schemes() {
        let cases = [
            ("example.com", Some("https://example.com")),
            ("Amazon.com", Some("https://Amazon.com")),
            ("example.org:8443", Some("https://example.org:8443")),
            ("github.com/trending", Some("https://github.com/trending")),
            (
                "example.com/path?q=one&sort=two#top",
                Some("https://example.com/path?q=one&sort=two#top"),
            ),
            (
                "http://example.org:8080/a",
                Some("http://example.org:8080/a"),
            ),
            ("https://example.org/a!", Some("https://example.org/a!")),
            ("HTTPS://example.org", Some("HTTPS://example.org")),
            (
                "example.org:8443/path",
                Some("https://example.org:8443/path"),
            ),
            (
                "mailto:me@example.org?subject=Hi%20there&body=Hello",
                Some("mailto:me@example.org?subject=Hi%20there&body=Hello"),
            ),
            // Explicit invalid/disallowed schemes are still recognized so planner never retries.
            ("file:///tmp/test", Some("file:///tmp/test")),
            ("ftp://example.org", Some("ftp://example.org")),
            ("custom:abc", Some("custom:abc")),
            ("data:text/plain,hello", Some("data:text/plain,hello")),
        ];
        for (input, expected) in cases {
            assert_eq!(instant_link(input).as_deref(), expected, "{input}");
        }
    }

    #[test]
    fn instant_link_preserves_local_apps_bundles_and_files() {
        for local in [
            "Safari.app",
            "Notes.app",
            "com.apple.Safari",
            "org.mozilla.firefox",
            "net.whatsapp.WhatsApp",
            "io.github.app",
            "README.md",
            "budget.csv",
            "notes.notatld",
            "photo.heic",
            "report.pdf",
            "sheet.xlsx",
            "doc.docx",
            "setup.exe",
            "notes.txt",
            "Downloads",
            "Notes",
            "~/example.com",
            "/tmp/example.org",
            "zoom.us",
            "draw.io",
            "Battle.net",
            "example.com.",
            "Amazon.com..",
            "example.com!",
        ] {
            assert_eq!(instant_link(local), None, "{local}");
        }
    }

    #[test]
    fn planner_link_promotes_safe_bare_domains_only() {
        assert_eq!(
            planner_link("youtube.com", None).as_deref(),
            Some("https://youtube.com")
        );
        assert_eq!(
            planner_link("  youtube.com ", None).as_deref(),
            Some("https://youtube.com")
        );
        assert_eq!(
            planner_link("news.bbc.co.uk", None).as_deref(),
            Some("https://news.bbc.co.uk")
        );
        assert_eq!(
            planner_link("github.com/trending?since=daily", None).as_deref(),
            Some("https://github.com/trending?since=daily")
        );
        assert_eq!(
            planner_link("claude.ai", None).as_deref(),
            Some("https://claude.ai")
        );
        assert_eq!(planner_link("x.in", None).as_deref(), Some("https://x.in"));
        assert_eq!(
            planner_link("claude.ai", Some("Google Chrome")).as_deref(),
            Some("https://claude.ai")
        );
        assert_eq!(
            planner_link("news.example.ai", Some("Finder")).as_deref(),
            Some("https://news.example.ai")
        );
        assert_eq!(
            planner_link("google.co.in", None).as_deref(),
            Some("https://google.co.in")
        );

        // File-app frontmost guard on one-dot names.
        assert_eq!(planner_link("logo.ai", Some("Finder")), None);
        assert_eq!(planner_link("logo.ai", Some("Visual Studio Code")), None);
        assert_eq!(planner_link("logo.ai", Some("  File Explorer ")), None);

        // Length ceiling and malformed links.
        let too_long = format!("example.com/{}", "a".repeat(190));
        assert_eq!(planner_link(&too_long, None), None);
        assert_eq!(planner_link("example.com/a b", None), None);

        // File-like TLDs, apps, bundles, and already-explicit URLs.
        for non_host in [
            "budget.csv",
            "Notes",
            "Notes.app",
            "com.apple.Notes",
            "photo.heic",
            "zoom.us",
            "draw.io",
            "Battle.net",
            "Visual Studio Code",
            "~/example.org",
            "invoice.zip",
            "clip.mov",
            "main.py",
            "build.sh",
            "lib.rs",
            "Report.java",
            "main.tf",
            "build.mk",
            "view.mm",
            "https://example.com",
        ] {
            assert_eq!(planner_link(non_host, None), None, "{non_host}");
        }
    }

    #[test]
    fn link_error_refuses_disallowed_schemes_and_windows_drive_paths() {
        let must_deny_scheme = [
            "file:///Applications/Calculator.app",
            "FILE:///etc/passwd",
            "javascript:alert(1)",
            "JavaScript:alert(document.cookie)",
            "data:text/html,<script>alert(1)</script>",
            "data:application/x-sh;base64,ZWNobyBoaQ==",
            "vbscript:msgbox(1)",
            "ftp://example.org/file",
            "ssh://user@example.org",
            "smb://server/share",
            "afp://server/share",
            "vnc://example.org",
            "tel:+15555550100",
            "facetime:someone@example.org",
            "x-apple.systempreferences:com.apple.preference.security",
            "itms-apps://apps.apple.com/app/id1",
            "vscode://file/tmp/run.sh",
            "slack://open",
            "zoommtg://zoom.us/join",
            "shortcuts://run-shortcut?name=Anything",
            "applescript://com.apple.scripteditor?action=new&script=do%20shell%20script",
            "terminal:ls",
            "custom-app:run",
            // Windows drive paths stay unknown schemes until clients verify folder-only.
            r"C:\Projects\me",
            "D:/data",
            r"c:\temp",
            r"C:\Program Files\Freefall",
            r"C:\sites\exe",
            r"C:\Windows\System32\cmd.exe",
            r"C:\x\SETUP.EXE",
            r"C:\x\setup.exe. . ",
            "D:/x/run.bat",
            r"C:\x\a.jar",
            r"C:\x\help.chm",
            r"C:\x\app.msix",
            r"C:\x\letter.docm",
            r"C:\x\page.html",
            r"C:\x\script.py",
            "D:/x/a.JAR",
            r"C:\x:stream",
            r"C:\x\setup.exe::$DATA",
            "C:",
        ];
        for addr in must_deny_scheme {
            assert_eq!(link_error(addr), Some(REFUSED), "{addr}");
            assert_eq!(
                validate_link(addr),
                Err(OpenLinkError::SchemeRefused),
                "{addr}"
            );
        }
    }

    #[test]
    fn link_error_refuses_programs_shares_and_devices() {
        let must_deny_path = [
            "~/Downloads/setup.exe",
            r"~\Downloads\setup.msi",
            r"~\x\SETUP.EXE. . ",
            "~/tool.ps1",
            "~/launch.appref-ms.",
            r"\\server\share",
            "//server/share",
            r"\\?\C:\Windows",
            r"\\.\PhysicalDrive0",
            r"/\server\share",
        ];
        for path in must_deny_path {
            assert_eq!(link_error(path), Some(PATH_REFUSED), "{path}");
            assert_eq!(
                validate_link(path),
                Err(OpenLinkError::PathRefused),
                "{path}"
            );
        }
    }

    #[test]
    fn link_error_refuses_malformed_urls_and_extra_mailto_fields() {
        let must_deny_invalid = [
            "https:///missing",
            "https:example.org",
            "http://user@example.org",
            "https://user:secret@example.org",
            r"https://example.org\@evil.example",
            "https://example.org:99999",
            "https://example.org:0",
            "https://example.org:",
            "https://example.org:+80",
            "https://[::1",
            "https://[]/",
            "https://example.org/%00",
            "https://example.org/%0Aheader",
            "https://example.org/%E2%80%AEfdp.exe",
            "https://example.org/%zz",
            "https://example.org/a b",
            "mailto://other@example.org",
            "mailto:a@example.org?attach=example",
            "mailto:a@example.org?cc=b@example.org",
            "mailto:a@example.org?bcc=b@example.org",
            "mailto:a@example.org?attach=/etc/passwd",
            "mailto:a@example.org?subject=test%0D%0Aheader",
            "mailto:a@example.org?subject=x%0D%0ABcc:b@example.org",
            "mailto:a@example.org,b@example.org",
            "mailto:a@example.org#fragment",
            "mailto:a@example.org?subject",
            "mailto:missing",
        ];
        for addr in must_deny_invalid {
            assert_eq!(link_error(addr), Some(INVALID), "{addr}");
            assert_eq!(
                validate_link(addr),
                Err(OpenLinkError::InvalidUrl),
                "{addr}"
            );
        }
    }

    #[test]
    fn link_error_allows_safe_web_links_mail_drafts_and_home_folders() {
        let must_allow = [
            "https://example.org",
            "http://example.org/path?q=1",
            "http://example.org:8080/a",
            "https://[::1]:8443/path",
            "HTTPS://Example.org/a#top",
            "https://example.org/a!",
            "mailto:a@example.org",
            "mailto:a@example.org?subject=Hello%20there&body=See%20you%20at%205",
            "~",
            "~/Downloads",
            r"~\Documents\notes.txt",
            "Notes",
            "Safari.app",
        ];
        for target in must_allow {
            assert_eq!(link_error(target), None, "{target}");
            assert_eq!(validate_link(target), Ok(()), "{target}");
        }
    }

    #[test]
    fn resolve_instant_target_classifies_urls_folders_and_apps() {
        assert_eq!(
            resolve_instant_target("example.com"),
            Ok(ResolvedOpenTarget::Url("https://example.com".into()))
        );
        assert_eq!(
            resolve_instant_target("mailto:a@example.org?subject=Hi"),
            Ok(ResolvedOpenTarget::Url(
                "mailto:a@example.org?subject=Hi".into()
            ))
        );
        assert_eq!(
            resolve_instant_target("~/Downloads"),
            Ok(ResolvedOpenTarget::HomeFolder("~/Downloads".into()))
        );
        assert_eq!(
            resolve_instant_target("Notes"),
            Ok(ResolvedOpenTarget::AppOrFolder("Notes".into()))
        );
        assert_eq!(
            resolve_instant_target("example.com:"),
            Err(OpenLinkError::InvalidUrl)
        );
        assert_eq!(
            resolve_instant_target(r"\\server\share"),
            Err(OpenLinkError::PathRefused)
        );
        assert_eq!(
            resolve_instant_target("javascript:alert(1)"),
            Err(OpenLinkError::SchemeRefused)
        );
    }
}
