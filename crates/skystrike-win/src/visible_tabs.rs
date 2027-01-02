//! Native browser chrome only. No page DOM, global keyboard shortcuts, or debug port.
use crate::uia_worker::{cached_runtime_id, runtime_id, window_identity};
use skystrike_core::WindowIdentity;
use std::time::{Duration, Instant};
use windows::Win32::{Foundation::HWND, System::Com::*, UI::Accessibility::*};
type El = IUIAutomationElement;
const UNAVAILABLE: &str =
    "Cannot verify this browser's tab strip. Use a normal horizontal Chrome or Edge window.";
const CHANGED: &str = "Browser tabs changed. Check the window before trying again.";
const STOPPED: &str = "Browser focus changed or request stopped.";
fn with_uia<T>(
    hwnd: isize,
    f: impl FnOnce(IUIAutomation, El) -> Result<T, String>,
) -> Result<T, String> {
    struct Com;
    impl Drop for Com {
        fn drop(&mut self) {
            unsafe { CoUninitialize() }
        }
    }
    unsafe {
        let _com = CoInitializeEx(None, COINIT_MULTITHREADED)
            .is_ok()
            .then(|| Com); // Keep CoInitializeEx and CoUninitialize balanced.
        let a: IUIAutomation = CoCreateInstance(&CUIAutomation, None, CLSCTX_INPROC_SERVER)
            .map_err(|_| UNAVAILABLE)?;
        let root = a
            .ElementFromHandle(HWND(hwnd as _))
            .map_err(|_| UNAVAILABLE)?;
        f(a, root)
    }
}
#[derive(Clone, PartialEq, Eq, Debug)]
struct Tab {
    id: Vec<i32>,
    title: String,
    close: Option<Vec<i32>>,
}
struct Strip {
    container: El,
    request: IUIAutomationCacheRequest,
    pid: i32,
}
fn children(nodes: IUIAutomationElementArray) -> Result<Vec<El>, String> {
    unsafe {
        let n = nodes.Length().map_err(|_| UNAVAILABLE)?;
        if !(0..=128).contains(&n) {
            return Err(UNAVAILABLE.into());
        }
        (0..n)
            .map(|i| nodes.GetElement(i).map_err(|_| UNAVAILABLE.into()))
            .collect()
    }
}
fn title(s: &str) -> String {
    // Chromium sometimes appends a constantly changing RAM counter to the accessible label.
    if let Some((base, suffix)) = s.rsplit_once(" - Memory usage - ")
        && let Some((n, "MB" | "GB" | "KB")) = suffix.split_once(' ')
        && n.parse::<f64>().is_ok()
    {
        return base.trim().to_string();
    }
    s.trim().to_string()
}
impl Strip {
    fn open(window: WindowIdentity, a: IUIAutomation, mut root: El) -> Result<Self, String> {
        let native = window_identity(window.hwnd)
            .filter(|w| w.identity() == window)
            .ok_or(CHANGED)?;
        if !matches!(
            native.process_name.to_ascii_lowercase().as_str(),
            "chrome.exe" | "msedge.exe" | "brave.exe"
        ) {
            return Err(UNAVAILABLE.into());
        }
        let pid = window.pid as i32;
        // Descend through known browser UI containers only. A page or an embedded
        // tree can also expose TabItem and Close. Never search for either globally.
        unsafe {
            let any = a.CreateTrueCondition().map_err(|_| UNAVAILABLE)?;
            for classes in [
                &["BrowserRootView"][..],
                &["NonClientView"],
                &["BrowserFrameViewWin", "EdgeBrowserFrameViewWin"],
                &["BrowserView"],
                &[
                    "HorizontalTabStripRegionViewOld",
                    "HorizontalTabStripRegionView",
                    "TabStripRegionView",
                    "EdgeTabStripRegionView",
                ],
                &["TabStrip", "EdgeTabStrip"],
                &["TabContainer", "EdgeTabContainerImpl"],
            ] {
                let nodes = children(
                    root.FindAll(TreeScope_Children, &any)
                        .map_err(|_| UNAVAILABLE)?,
                )?;
                let mut valid = nodes.into_iter().filter(|n| {
                    n.CurrentProcessId().ok() == Some(pid)
                        && n.CurrentClassName()
                            .is_ok_and(|v| classes.contains(&v.to_string().as_str()))
                });
                root = valid.next().ok_or(UNAVAILABLE)?;
                if valid.next().is_some() {
                    return Err(UNAVAILABLE.into());
                }
            }
            let request = a.CreateCacheRequest().map_err(|_| UNAVAILABLE)?;
            request.SetTreeFilter(&any).map_err(|_| UNAVAILABLE)?;
            request
                .SetTreeScope(TreeScope_Subtree)
                .map_err(|_| UNAVAILABLE)?;
            for prop in [
                UIA_RuntimeIdPropertyId,
                UIA_ClassNamePropertyId,
                UIA_ProcessIdPropertyId,
                UIA_ControlTypePropertyId,
                UIA_IsEnabledPropertyId,
                UIA_NamePropertyId,
            ] {
                request.AddProperty(prop).map_err(|_| UNAVAILABLE)?;
            }
            Ok(Self {
                container: root,
                request,
                pid,
            })
        }
    }
    fn read(&self) -> Result<(Vec<Tab>, Vec<Option<El>>), String> {
        unsafe {
            let container = self
                .container
                .BuildUpdatedCache(&self.request)
                .map_err(|_| UNAVAILABLE)?;
            let items = children(container.GetCachedChildren().map_err(|_| UNAVAILABLE)?)?;
            if items.is_empty() || items.len() > 66 {
                return Err("Use a browser window with at most 64 tabs.".into());
            }
            let mut tabs: Vec<Tab> = vec![];
            let mut buttons = vec![];
            for el in items {
                // Chromium adds non-interactive layout panes after the final tab.
                if el.CachedControlType().ok() == Some(UIA_PaneControlTypeId)
                    && matches!(
                        el.CachedClassName()
                            .unwrap_or_default()
                            .to_string()
                            .as_str(),
                        "View" | "ScrollView" | "Separator"
                    )
                    && el.CachedName().is_ok_and(|s| s.is_empty())
                {
                    continue;
                }
                if el.CachedControlType().ok() != Some(UIA_TabItemControlTypeId)
                    || el.CachedProcessId().ok() != Some(self.pid)
                    || !matches!(
                        el.CachedClassName()
                            .unwrap_or_default()
                            .to_string()
                            .as_str(),
                        "Tab" | "EdgeTab"
                    )
                {
                    return Err("Unsupported tab group or layout. No shortcuts used.".into());
                }
                let id = cached_runtime_id(&el)
                    .filter(|x| !x.is_empty())
                    .ok_or(UNAVAILABLE)?;
                let name = title(&el.CachedName().map_err(|_| UNAVAILABLE)?.to_string());
                if name.is_empty()
                    || name
                        .chars()
                        .any(|c| c.is_control() || (!c.is_ascii() && c.escape_debug().count() > 1))
                    || tabs.iter().any(|t| t.id == id)
                {
                    return Err(UNAVAILABLE.into());
                }
                let mut button = None;
                let mut close = None;
                if let Ok(kids) = el.GetCachedChildren() {
                    for child in children(kids)? {
                        if child.CachedControlType().ok() == Some(UIA_ButtonControlTypeId)
                            && child.CachedProcessId().ok() == Some(self.pid)
                            && child.CachedIsEnabled().is_ok_and(|b| b.as_bool())
                            && matches!(
                                child
                                    .CachedClassName()
                                    .unwrap_or_default()
                                    .to_string()
                                    .as_str(),
                                "TabCloseButton" | "EdgeTabCloseButton"
                            )
                        {
                            let key = cached_runtime_id(&child)
                                .filter(|x| !x.is_empty())
                                .ok_or(UNAVAILABLE)?;
                            if button.is_some()
                                || tabs.iter().any(|t| t.close.as_ref() == Some(&key))
                            {
                                return Err(UNAVAILABLE.into());
                            }
                            close = Some(key);
                            button = Some(child);
                        }
                    }
                }
                tabs.push(Tab {
                    id,
                    title: name,
                    close,
                });
                buttons.push(button);
            }
            Ok((tabs, buttons))
        }
    }
}

/// Confirm a proposed TabItem against the browser process's native strip.
/// Do not treat an ARIA tab, renamed tab or duplicate title as a browser tab.
pub fn verify_tab(window: WindowIdentity, item: &skystrike_core::UiElement) -> Result<(), String> {
    if item.control_type != "TabItem"
        || !item.is_enabled
        || item.is_password
        || item.runtime_id.is_empty()
    {
        return Err(CHANGED.into());
    }
    with_uia(window.hwnd, |a, e| {
        let tabs = Strip::open(window, a, e)?.read()?.0;
        let requested = title(&item.name).to_lowercase();
        let mut matched = tabs
            .iter()
            .filter(|tab| tab.title.to_lowercase() == requested);
        if matched.next().is_none_or(|t| t.id != item.runtime_id) || matched.next().is_some() {
            return Err(CHANGED.into());
        }
        Ok(())
    })
}

pub struct Review {
    window: WindowIdentity,
    tabs: Vec<Tab>,
    keep: Vec<usize>,
}
fn matches_name(name: &str, query: &str) -> bool {
    let s = name.to_lowercase();
    let q = query.trim().to_lowercase();
    !q.is_empty()
        && s.match_indices(&q).any(|(i, _)| {
            !s[..i]
                .chars()
                .next_back()
                .is_some_and(char::is_alphanumeric)
                && !s[i + q.len()..]
                    .chars()
                    .next()
                    .is_some_and(char::is_alphanumeric)
        })
}
impl Review {
    fn from_tabs(window: WindowIdentity, tabs: Vec<Tab>, names: &[String]) -> Result<Self, String> {
        if names.is_empty() || names.len() > 8 {
            return Err("Name one to eight tabs to keep.".into());
        }
        let mut keep = vec![];
        for name in names {
            let mut found = tabs
                .iter()
                .enumerate()
                .filter(|(_, t)| matches_name(&t.title, name));
            let Some((i, _)) = found.next() else {
                return Err(
                    "A tab to keep was missing. Use a distinctive part of each tab title.".into(),
                );
            };
            if found.next().is_some() || keep.contains(&i) {
                return Err(
                    "Those titles don't identify distinct tabs. Use more specific names.".into(),
                );
            }
            keep.push(i);
        }
        if tabs
            .iter()
            .enumerate()
            .any(|(i, t)| !keep.contains(&i) && t.close.is_none())
        {
            return Err("A tab is pinned or has no verified Close control. No tabs closed.".into());
        }
        if tabs.len() - keep.len() > 32 {
            return Err("More than 32 tabs would close. Use a smaller window.".into());
        }
        Ok(Self { window, tabs, keep })
    }
    pub fn inspect(window: WindowIdentity, names: &[String]) -> Result<Self, String> {
        with_uia(window.hwnd, |a, e| {
            Self::from_tabs(window, Strip::open(window, a, e)?.read()?.0, names)
        })
    }
    pub fn kept(&self) -> impl Iterator<Item = &str> {
        self.keep.iter().map(|i| self.tabs[*i].title.as_str())
    }
    /// Positions in the reviewed strip. A reorder invalidates the whole review.
    pub fn kept_positions(&self) -> impl Iterator<Item = usize> + '_ {
        self.keep.iter().map(|i| i + 1)
    }
    pub fn close_count(&self) -> usize {
        self.tabs.len() - self.keep.len()
    }
    pub fn window(&self) -> WindowIdentity {
        self.window
    }
    pub fn apply(
        self,
        injector: &crate::input::WinInputInjector,
        active: impl Fn() -> bool,
    ) -> Result<String, String> {
        let w = self.window;
        self.apply_guarded(|| active() && injector.check_tab_window(w))
    }
    fn apply_guarded(self, guard: impl Fn() -> bool) -> Result<String, String> {
        let start = Instant::now();
        let check = || {
            if start.elapsed() < Duration::from_secs(10) && guard() {
                Ok(())
            } else {
                Err(STOPPED.to_string())
            }
        };
        check()?;
        let mut closed = 0;
        let result = with_uia(self.window.hwnd, |a, e| {
            let strip = Strip::open(self.window, a, e)?;
            let mut expected = self.tabs.clone();
            let (live, mut buttons) = strip.read()?;
            if live != expected {
                return Err(CHANGED.into());
            }
            for i in (0..self.tabs.len())
                .rev()
                .filter(|i| !self.keep.contains(i))
            {
                check()?;
                let button = buttons[i].take().ok_or(CHANGED)?;
                let wanted = expected[i].close.as_ref().ok_or(CHANGED)?;
                // DoDefaultAction on the exact native TabCloseButton avoids the
                // multi-second UIA Invoke wait on Chromium. Never fall back to keys.
                let invoke = unsafe {
                    button.GetCurrentPatternAs::<IUIAutomationLegacyIAccessiblePattern>(
                        UIA_LegacyIAccessiblePatternId,
                    )
                }
                .map_err(|_| UNAVAILABLE)?;
                if runtime_id(&button).as_ref() != Some(wanted) {
                    return Err(CHANGED.into());
                }
                check()?;
                unsafe { invoke.DoDefaultAction() }
                    .map_err(|_| "Close was not confirmed. Check the browser.")?;
                // Never repeat an invocation. Only a complete readback with exactly
                // that item gone can authorize proceeding to the next reviewed ID.
                let mut after = expected.clone();
                after.remove(i);
                let sent = Instant::now();
                loop {
                    check()?;
                    let (now, updated) = strip.read()?;
                    if now == after {
                        buttons = updated;
                        expected = after;
                        closed += 1;
                        break;
                    }
                    if now != expected {
                        return Err(CHANGED.into());
                    }
                    if sent.elapsed() > Duration::from_millis(950) {
                        return Err("Close unconfirmed. Check for a save prompt.".into());
                    }
                    std::thread::sleep(Duration::from_millis(18));
                }
            }
            Ok(format!(
                "Verified {closed} closed and {} kept in this window.",
                self.keep.len()
            ))
        });
        result.map_err(|why| format!("{why} Verified closed so far: {closed}."))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    #[test]
    #[ignore = "isolated browser only"]
    fn isolated_tabs() {
        let pid: u32 = std::env::var("SKY_TAB_FIXTURE_PID")
            .unwrap()
            .parse()
            .unwrap();
        let mut file = std::fs::OpenOptions::new()
            .append(true)
            .create_new(true)
            .open(std::env::var("SKY_TAB_FIXTURE_LOG").unwrap())
            .unwrap();
        std::panic::set_hook(Box::new(|p| {
            let mut f = std::fs::OpenOptions::new()
                .append(true)
                .open(std::env::var("SKY_TAB_FIXTURE_LOG").unwrap())
                .unwrap();
            writeln!(f, "{p}").unwrap();
        }));
        let w = crate::input::top_level_windows()
            .unwrap()
            .into_iter()
            .find(|(h, p)| {
                *p == pid
                    && crate::uia_worker::window_title_for_hwnd(*h)
                        .is_some_and(|t| t.starts_with("SkyFixture "))
            })
            .unwrap()
            .0;

        let win = window_identity(w).unwrap().identity();
        let found = crate::input::browser_windows().unwrap();
        assert!(found.iter().any(|(b, _)| b.identity() == win));
        let keep = vec![String::from("Harbor"), String::from("Forest")];
        let t = Instant::now();
        let inspect = || Review::inspect(win, &keep);
        let preview = inspect().unwrap();
        assert_eq!(preview.tabs.len(), 5);
        assert_eq!(preview.close_count(), 3);
        assert!(
            preview
                .tabs
                .iter()
                .all(|x| x.title.starts_with("SkyFixture "))
        );
        writeln!(file, "Inspect {:?}", t.elapsed()).unwrap();
        assert!(Review::inspect(win, &["SkyFixture".into()]).is_err());
        assert!(Review::inspect(win, &["Counterfeit".into()]).is_err());
        assert!(Review::inspect(win, &["Harbor".into(), "No such page".into()]).is_err());
        assert!(preview.apply_guarded(|| false).is_err());
        let mut drift = inspect().unwrap();
        drift.tabs.swap(2, 3);
        assert!(drift.apply_guarded(|| true).is_err());
        let review = inspect().unwrap();
        assert_eq!(review.close_count(), 3);
        let applied = Instant::now();
        let report = review
            .apply_guarded(|| window_identity(w).is_some_and(|x| x.identity() == win))
            .unwrap();
        writeln!(file, "{report} {:?}", applied.elapsed()).unwrap();
        let after = inspect().unwrap();
        assert_eq!(after.close_count(), 0);
        assert_eq!(
            after.kept().collect::<Vec<_>>(),
            ["SkyFixture Harbor", "SkyFixture Forest"]
        );
        writeln!(file, "PASS").unwrap();
    }
}
