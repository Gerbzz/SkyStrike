//! Terminal-only presentation. The pipe reader never waits for a slow console.
use std::{
    io::{self, IsTerminal, Write},
    path::Path,
    sync::{
        Mutex,
        mpsc::{SyncSender, sync_channel},
    },
};

fn clean(text: &str) -> String {
    text.chars()
        .filter(|c| !c.is_control() && !matches!(c,'\u{202a}'..='\u{202e}'|'\u{2066}'..='\u{2069}'))
        .take(500)
        .collect()
}
pub struct TranscriptSink(Option<SyncSender<String>>);
impl TranscriptSink {
    pub fn new() -> Self {
        if !io::stderr().is_terminal() {
            return Self(None);
        }
        let (tx, rx) = sync_channel::<String>(32);
        let child = std::thread::Builder::new()
            .name("skystrike-transcript".into())
            .spawn(move || {
                for line in rx {
                    if writeln!(io::stderr(), "{line}").is_err() {
                        break;
                    }
                }
            });
        Self(child.ok().map(|_| tx))
    }
    pub fn push(&self, text: &str) {
        if let Some(tx) = &self.0 {
            let _ = tx.try_send(clean(text));
        }
    }
}
pub struct TerminalProgressBar(Mutex<Option<(&'static str, u64)>>);
impl TerminalProgressBar {
    pub fn new() -> Self {
        Self(Mutex::new(None))
    }
    pub fn update(&self, name: &'static str, done: u64, total: u64) {
        if !io::stderr().is_terminal() {
            return;
        }
        let Ok(mut last) = self.0.lock() else { return };
        let n = done
            .min(total)
            .saturating_mul(100)
            .checked_div(total)
            .unwrap_or(done / 1024);
        if *last == Some((name, n)) {
            return;
        }
        *last = Some((name, n));
        let suffix = if total == 0 { " KiB" } else { "%" };
        let _ = write!(io::stderr(), "\r\x1b[2K{name}  {n}{suffix}");
        let _ = io::stderr().flush();
    }
}
impl Drop for TerminalProgressBar {
    fn drop(&mut self) {
        if self.0.get_mut().is_ok_and(|state| state.is_some()) {
            let _ = write!(io::stderr(), "\r\x1b[2K");
        }
    }
}
fn local_link(path: &Path) -> Option<String> {
    if !path.is_absolute() {
        return None;
    }
    let raw = path.to_str()?.replace('\\', "/");
    let raw = raw.strip_prefix("//?/").unwrap_or(&raw);
    if raw.starts_with("//")
        || raw.to_ascii_lowercase().starts_with("unc/")
        || raw.chars().any(char::is_control)
    {
        return None;
    }
    #[cfg(windows)]
    if raw.as_bytes().get(1..3) != Some(b":/") {
        return None;
    }
    let mut uri = String::from("file:///");
    for b in raw.trim_start_matches('/').bytes() {
        if b.is_ascii_alphanumeric() || b"-._~/:".contains(&b) {
            uri.push(b as char)
        } else {
            use std::fmt::Write;
            let _ = write!(uri, "%{b:02X}");
        }
    }
    Some(format!(
        "\x1b]8;;{uri}\x1b\\Open local inventory\x1b]8;;\x1b\\"
    ))
}
pub fn inventory_link(path: &Path) {
    if io::stderr().is_terminal()
        && let Ok(path) = path.canonicalize()
        && let Some(link) = local_link(&path)
    {
        let _ = writeln!(io::stderr(), "{link}");
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn console_filters_controls_and_only_links_absolute_local_files() {
        assert_eq!(clean("x\x1b]8\x07y\u{202e}"), "x]8y");
        assert!(local_link(Path::new("https://invalid.test")).is_none());
        let root = std::env::current_dir().unwrap();
        assert!(
            local_link(&root.join("file name#%"))
                .unwrap()
                .contains("file%20name%23%25")
        );
        assert!(local_link(&root.join("bad\x1b")).is_none());
    }
}
