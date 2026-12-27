//! Password managers and system password windows whose surfaces are blacked out
//! of every captured frame before encoding (whole-screen and Private mode),
//! unless disabled in Settings > Privacy.
//!
//! Pure-Rust clean-room port of Freefall's
//! `freefall/app/Sources/FreefallCore/PasswordManagers.swift`.
//!
//! Windows are matched by bundle ID first, then by squashed app name (lowercase
//! letters and digits only, so punctuation and renamed copies of known apps
//! still match). System Settings (`com.apple.systempreferences`) matches only
//! when its window title squashes to `"passwords"`.

use serde::{Deserialize, Serialize};

/// Known password-manager and system password/prompt bundle identifiers
/// (`PasswordManagers.bundleIDs`).
pub const BUNDLE_IDS: &[&str] = &[
    "com.1password.1password",
    "com.agilebits.onepassword7",
    "com.agilebits.onepassword-osx",
    "com.bitwarden.desktop",
    "org.keepassxc.keepassxc",
    "com.dashlane.dashlanephonefinal",
    "com.dashlane.Dashlane",
    "com.lastpass.LastPass",
    "me.proton.pass.electron",
    "ch.protonmail.pass",
    // System: Keychain Access, the Passwords app, password and Touch ID prompts.
    "com.apple.keychainaccess",
    "com.apple.Passwords",
    "com.apple.SecurityAgent",
];

/// Squashed (lowercase alphanumeric) app-name prefixes (`PasswordManagers.names`).
pub const NAMES: &[&str] = &[
    "1password",
    "bitwarden",
    "keepassxc",
    "keepass",
    "dashlane",
    "lastpass",
    "protonpass",
    "keychainaccess",
];

/// System Settings bundle ID; matches only when the window title squashes to
/// `"passwords"` (`PasswordManagers.settingsBundle`).
pub const SETTINGS_BUNDLE_ID: &str = "com.apple.systempreferences";

const fn default_onscreen() -> bool {
    true
}

const fn default_layer() -> i32 {
    -1
}

/// Axis-aligned rectangle in Quartz global points (`x` right, `y` down).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Rect {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

impl Rect {
    pub const ZERO: Self = Self {
        x: 0.0,
        y: 0.0,
        width: 0.0,
        height: 0.0,
    };

    #[inline]
    pub const fn new(x: f64, y: f64, width: f64, height: f64) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    #[inline]
    pub const fn min_x(self) -> f64 {
        self.x
    }

    #[inline]
    pub fn max_x(self) -> f64 {
        self.x + self.width
    }

    #[inline]
    pub const fn min_y(self) -> f64 {
        self.y
    }

    #[inline]
    pub fn max_y(self) -> f64 {
        self.y + self.height
    }

    /// Returns `true` if any coordinate is non-finite or either extent is `<= 0`.
    #[inline]
    pub fn is_empty(self) -> bool {
        !self.x.is_finite()
            || !self.y.is_finite()
            || !self.width.is_finite()
            || !self.height.is_finite()
            || self.width <= 0.0
            || self.height <= 0.0
    }

    /// Returns the area of the rectangle, or `0.0` if empty or non-finite.
    #[inline]
    pub fn area(self) -> f64 {
        if self.is_empty() {
            0.0
        } else {
            self.width * self.height
        }
    }

    /// Returns the non-empty intersection of `self` and `other`, or `None` if
    /// they are disjoint or only touch along an edge or corner.
    pub fn intersection(self, other: Self) -> Option<Self> {
        if self.is_empty() || other.is_empty() {
            return None;
        }
        let min_x = self.min_x().max(other.min_x());
        let min_y = self.min_y().max(other.min_y());
        let max_x = self.max_x().min(other.max_x());
        let max_y = self.max_y().min(other.max_y());
        if max_x > min_x && max_y > min_y {
            Some(Self::new(min_x, min_y, max_x - min_x, max_y - min_y))
        } else {
            None
        }
    }
}

/// One window entry from a front-to-back window list (Quartz global points),
/// mirroring the `CGWindowListCopyWindowInfo` dictionary fields inspected by
/// `PasswordManagers.rects`.
///
/// Missing optional metadata matches Swift's defaults: `is_onscreen = true`,
/// `layer = -1`, `alpha = 0.0`, `sharing_state = 0`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WindowEntry {
    pub owner_pid: i32,
    #[serde(default)]
    pub owner_name: Option<String>,
    #[serde(default)]
    pub title: Option<String>,
    pub bounds: Rect,
    #[serde(default = "default_onscreen")]
    pub is_onscreen: bool,
    #[serde(default = "default_layer")]
    pub layer: i32,
    #[serde(default)]
    pub alpha: f64,
    #[serde(default)]
    pub sharing_state: i32,
}

impl WindowEntry {
    /// Creates an on-screen window entry with non-occluding defaults
    /// (`layer = -1`, `alpha = 0.0`, `sharing_state = 0`).
    pub fn new(
        owner_pid: i32,
        owner_name: impl Into<String>,
        title: impl Into<String>,
        bounds: Rect,
    ) -> Self {
        Self {
            owner_pid,
            owner_name: Some(owner_name.into()),
            title: Some(title.into()),
            bounds,
            is_onscreen: true,
            layer: default_layer(),
            alpha: 0.0,
            sharing_state: 0,
        }
    }

    /// Configures this window as a normal, fully opaque, capture-shared front
    /// window (`layer = 0`, `alpha = 1.0`, `sharing_state = 1`).
    pub fn as_opaque_front(mut self) -> Self {
        self.layer = 0;
        self.alpha = 1.0;
        self.sharing_state = 1;
        self
    }

    pub fn with_owner_name(mut self, owner_name: Option<String>) -> Self {
        self.owner_name = owner_name;
        self
    }

    pub fn with_title(mut self, title: Option<String>) -> Self {
        self.title = title;
        self
    }

    pub fn with_onscreen(mut self, is_onscreen: bool) -> Self {
        self.is_onscreen = is_onscreen;
        self
    }

    pub fn with_layer(mut self, layer: i32) -> Self {
        self.layer = layer;
        self
    }

    pub fn with_alpha(mut self, alpha: f64) -> Self {
        self.alpha = alpha;
        self
    }

    pub fn with_sharing_state(mut self, sharing_state: i32) -> Self {
        self.sharing_state = sharing_state;
        self
    }

    /// Returns `true` when this window occludes windows behind it in capture:
    /// normal layer (`0`), fully opaque (`alpha >= 1.0`), shared with capture
    /// (`sharing_state != 0`), and not owned by `my_pid`.
    #[inline]
    pub fn is_occluder(&self, my_pid: i32) -> bool {
        self.layer == 0 && self.alpha >= 1.0 && self.sharing_state != 0 && self.owner_pid != my_pid
    }
}

/// Password-manager window matching and visible-region occlusion solver.
pub struct PasswordManagers;

impl PasswordManagers {
    /// Known password-manager and OS credential-prompt bundle IDs.
    pub const BUNDLE_IDS: &'static [&'static str] = BUNDLE_IDS;

    /// Squashed lowercase alphanumeric app-name prefixes.
    pub const NAMES: &'static [&'static str] = NAMES;

    /// System Settings bundle ID (matched only when window title squashes to `"passwords"`).
    pub const SETTINGS_BUNDLE_ID: &'static str = SETTINGS_BUNDLE_ID;

    /// Lowercases `s` and retains only Unicode alphanumeric characters.
    pub fn squash(s: &str) -> String {
        s.to_lowercase()
            .chars()
            .filter(|c| c.is_alphanumeric())
            .collect()
    }

    /// Whether a window belongs to a password manager or system password window.
    pub fn matches(bundle_id: Option<&str>, app_name: Option<&str>, title: Option<&str>) -> bool {
        if let Some(b) = bundle_id {
            if Self::BUNDLE_IDS.contains(&b) {
                return true;
            }
            if b == Self::SETTINGS_BUNDLE_ID
                && let Some(t) = title
                && Self::squash(t) == "passwords"
            {
                return true;
            }
        }
        let name = Self::squash(app_name.unwrap_or(""));
        if name == "passwords" {
            return true;
        }
        !name.is_empty() && Self::NAMES.iter().any(|prefix| name.starts_with(prefix))
    }

    /// Computes the visible parts of on-screen password-manager windows from a
    /// front-to-back window list (Quartz global points).
    ///
    /// A window in front covers a vault only when it is a normal window
    /// (`layer == 0`), fully opaque (`alpha >= 1.0`), shared with capture
    /// (`sharing_state != 0`), and not owned by `my_pid` (this app's own
    /// windows are omitted from capture, so what is behind them shows).
    ///
    /// `bundle_of` resolves a window owner's bundle ID from its PID. In Private
    /// mode, `captured_pid` is the bound process: only its own windows cover
    /// its vaults in the frame, since other apps' windows are not captured.
    pub fn rects<F>(
        windows: &[WindowEntry],
        my_pid: i32,
        captured_pid: Option<i32>,
        mut bundle_of: F,
    ) -> Vec<Rect>
    where
        F: FnMut(i32) -> Option<String>,
    {
        let mut out = Vec::new();
        let mut above = Vec::new();
        let mut above_target = Vec::new();

        for w in windows {
            if !w.is_onscreen || w.bounds.is_empty() {
                continue;
            }
            let bundle = bundle_of(w.owner_pid);
            if Self::matches(
                bundle.as_deref(),
                w.owner_name.as_deref(),
                w.title.as_deref(),
            ) {
                let occluders = if captured_pid == Some(w.owner_pid) {
                    &above_target
                } else {
                    &above
                };
                out.extend(Self::visible_parts(w.bounds, occluders));
            }
            if w.is_occluder(my_pid) {
                above.push(w.bounds);
                if captured_pid == Some(w.owner_pid) {
                    above_target.push(w.bounds);
                }
            }
        }
        out
    }

    /// Convenience wrapper over [`Self::rects`] using the current process ID
    /// (`std::process::id()`) as `my_pid`, matching Swift's default parameter.
    pub fn rects_for_current_process<F>(
        windows: &[WindowEntry],
        captured_pid: Option<i32>,
        bundle_of: F,
    ) -> Vec<Rect>
    where
        F: FnMut(i32) -> Option<String>,
    {
        Self::rects(windows, std::process::id() as i32, captured_pid, bundle_of)
    }

    /// Returns `rect` minus every rectangle in `above`, as non-overlapping rectangles.
    pub fn visible_parts(rect: Rect, above: &[Rect]) -> Vec<Rect> {
        if rect.is_empty() {
            return Vec::new();
        }
        let mut parts = vec![rect];
        for &hole in above {
            let mut next = Vec::with_capacity(parts.len());
            for p in parts {
                let Some(h) = p.intersection(hole) else {
                    next.push(p);
                    continue;
                };
                if h.min_y() > p.min_y() {
                    next.push(Rect::new(
                        p.min_x(),
                        p.min_y(),
                        p.width,
                        h.min_y() - p.min_y(),
                    ));
                }
                if h.max_y() < p.max_y() {
                    next.push(Rect::new(
                        p.min_x(),
                        h.max_y(),
                        p.width,
                        p.max_y() - h.max_y(),
                    ));
                }
                if h.min_x() > p.min_x() {
                    next.push(Rect::new(
                        p.min_x(),
                        h.min_y(),
                        h.min_x() - p.min_x(),
                        h.height,
                    ));
                }
                if h.max_x() < p.max_x() {
                    next.push(Rect::new(
                        h.max_x(),
                        h.min_y(),
                        p.max_x() - h.max_x(),
                        h.height,
                    ));
                }
            }
            parts = next;
            if parts.is_empty() {
                break;
            }
        }
        parts
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn bundle_lookup(entries: &[(i32, &str)]) -> impl Fn(i32) -> Option<String> {
        let map: HashMap<i32, String> = entries
            .iter()
            .map(|&(pid, id)| (pid, id.to_string()))
            .collect();
        move |pid| map.get(&pid).cloned()
    }

    #[test]
    fn known_apps_match_by_bundle_id_or_name() {
        for (bundle, name) in [
            ("com.1password.1password", "FixtureApp"),
            ("com.bitwarden.desktop", "FixtureApp"),
            ("org.keepassxc.keepassxc", "FixtureApp"),
            ("com.apple.keychainaccess", "FixtureApp"),
            ("com.apple.Passwords", "FixtureApp"),
            ("com.apple.SecurityAgent", "FixtureApp"),
            ("ai.freefall.fixture", "1Password 7"),
            ("ai.freefall.fixture", "Dashlane"),
            ("ai.freefall.fixture", "LastPass"),
            ("ai.freefall.fixture", "Proton Pass"),
            ("ai.freefall.fixture", "KeePassXC"),
            ("ai.freefall.fixture", "Keychain Access"),
            ("ai.freefall.fixture", "Passwords"),
        ] {
            assert!(
                PasswordManagers::matches(Some(bundle), Some(name), Some("FixtureApp")),
                "{bundle} {name}"
            );
        }
        assert!(PasswordManagers::matches(
            Some("com.apple.systempreferences"),
            Some("System Settings"),
            Some("Passwords")
        ));
        assert!(!PasswordManagers::matches(
            Some("com.apple.systempreferences"),
            Some("System Settings"),
            Some("Wi-Fi")
        ));
        assert!(!PasswordManagers::matches(
            Some("ai.freefall.fixture"),
            Some("FixtureApp"),
            Some("Bitwarden")
        ));
        assert!(!PasswordManagers::matches(None, None, None));
    }

    #[test]
    fn all_bundle_ids_and_squashed_prefixes_match() {
        for &bundle_id in PasswordManagers::BUNDLE_IDS {
            assert!(
                PasswordManagers::matches(Some(bundle_id), None, None),
                "bundle id {bundle_id}"
            );
        }
        // Bundle ID lookup is exact/case-sensitive, matching Swift's Set<String>.
        assert!(!PasswordManagers::matches(
            Some("COM.BITWARDEN.DESKTOP"),
            None,
            None
        ));
        // Every prefix matches even with punctuation, spacing, and version suffixes.
        for name in [
            "1Password - Beta",
            "Bitwarden Desktop",
            "KeePassXC 2.7.9",
            "KeePass 2",
            "Dashlane!",
            "LastPass_Vault",
            "Proton Pass",
            "Keychain-Access",
            "Pass-words!",
        ] {
            assert!(
                PasswordManagers::matches(None, Some(name), None),
                "app name {name}"
            );
        }
        assert!(!PasswordManagers::matches(
            None,
            Some("Passwords & Notes"),
            None
        ));
        assert!(!PasswordManagers::matches(None, Some("   ---   "), None));
        assert_eq!(
            PasswordManagers::squash("Proton Pass — v2.1"),
            "protonpassv21"
        );
    }

    #[test]
    fn rects_list_only_on_screen_password_manager_windows() {
        let vault = Rect::new(100.0, 80.0, 400.0, 300.0);
        let prompt = Rect::new(700.0, 200.0, 300.0, 180.0);
        let windows = [
            WindowEntry::new(
                10,
                "FixtureApp",
                "FixtureApp",
                Rect::new(0.0, 0.0, 800.0, 600.0),
            ),
            WindowEntry::new(11, "FixtureApp", "Vault", vault),
            WindowEntry::new(12, "Bitwarden", "", Rect::new(0.0, 0.0, 50.0, 50.0))
                .with_onscreen(false),
            WindowEntry::new(13, "SecurityAgent", "", prompt),
        ];
        let bundles = bundle_lookup(&[
            (10, "ai.freefall.fixture"),
            (11, "com.1password.1password"),
            (13, "com.apple.SecurityAgent"),
        ]);
        assert_eq!(
            PasswordManagers::rects(&windows, 99, None, bundles),
            vec![vault, prompt]
        );
    }

    #[test]
    fn a_vault_under_another_window_is_hidden_only_where_it_shows() {
        let vault = Rect::new(0.0, 0.0, 400.0, 300.0);
        let windows = [
            WindowEntry::new(
                99,
                "FixtureApp",
                "FixtureApp",
                Rect::new(0.0, 0.0, 100.0, 100.0),
            )
            .as_opaque_front(),
            WindowEntry::new(
                12,
                "FixtureApp",
                "FixtureApp",
                Rect::new(0.0, 200.0, 100.0, 100.0),
            )
            .as_opaque_front()
            .with_alpha(0.5),
            WindowEntry::new(
                13,
                "FixtureApp",
                "FixtureApp",
                Rect::new(100.0, 0.0, 50.0, 50.0),
            )
            .as_opaque_front()
            .with_sharing_state(0),
            WindowEntry::new(
                10,
                "FixtureApp",
                "FixtureApp",
                Rect::new(200.0, 0.0, 600.0, 400.0),
            )
            .as_opaque_front(),
            WindowEntry::new(11, "FixtureApp", "Vault", vault),
        ];
        let bundles = bundle_lookup(&[(11, "com.1password.1password")]);
        assert_eq!(
            PasswordManagers::rects(&windows, 99, None, &bundles),
            vec![Rect::new(0.0, 0.0, 200.0, 300.0)]
        );

        let covered = [
            WindowEntry::new(
                10,
                "FixtureApp",
                "FixtureApp",
                Rect::new(-10.0, -10.0, 500.0, 500.0),
            )
            .as_opaque_front(),
            WindowEntry::new(11, "FixtureApp", "Vault", vault),
        ];
        assert!(PasswordManagers::rects(&covered, 99, None, &bundles).is_empty());
    }

    #[test]
    fn private_mode_target_vault_is_not_carved_by_another_apps_window() {
        let vault = Rect::new(0.0, 0.0, 400.0, 300.0);
        let bundles = bundle_lookup(&[(11, "com.1password.1password")]);
        let vault_window = WindowEntry::new(11, "FixtureApp", "Vault", vault);

        let partial = [
            WindowEntry::new(10, "Safari", "Safari", Rect::new(200.0, 0.0, 600.0, 400.0))
                .as_opaque_front(),
            vault_window.clone(),
        ];
        assert_eq!(
            PasswordManagers::rects(&partial, 99, Some(11), &bundles),
            vec![vault]
        );

        let covered = [
            WindowEntry::new(
                10,
                "Safari",
                "Safari",
                Rect::new(-10.0, -10.0, 500.0, 500.0),
            )
            .as_opaque_front(),
            vault_window,
        ];
        assert_eq!(
            PasswordManagers::rects(&covered, 99, Some(11), &bundles),
            vec![vault]
        );
    }

    #[test]
    fn private_mode_targets_own_window_still_covers_its_vault() {
        let vault = Rect::new(0.0, 0.0, 400.0, 300.0);
        let windows = [
            WindowEntry::new(10, "Safari", "Safari", Rect::new(0.0, 0.0, 800.0, 600.0))
                .as_opaque_front(),
            WindowEntry::new(
                50,
                "System Settings",
                "Wi-Fi",
                Rect::new(0.0, 0.0, 200.0, 300.0),
            )
            .as_opaque_front(),
            WindowEntry::new(50, "System Settings", "Passwords", vault),
        ];
        let bundles = bundle_lookup(&[
            (10, "com.apple.Safari"),
            (50, "com.apple.systempreferences"),
        ]);
        assert_eq!(
            PasswordManagers::rects(&windows, 99, Some(50), &bundles),
            vec![Rect::new(200.0, 0.0, 200.0, 300.0)]
        );
        assert!(PasswordManagers::rects(&windows, 99, None, &bundles).is_empty());
    }

    #[test]
    fn private_mode_targets_own_non_covering_windows_do_not_carve_its_vault() {
        let vault = Rect::new(0.0, 0.0, 400.0, 300.0);
        let vault_window = WindowEntry::new(50, "System Settings", "Passwords", vault);
        let bundles = bundle_lookup(&[(50, "com.apple.systempreferences")]);
        let front = Rect::new(0.0, 0.0, 200.0, 300.0);

        for w in [
            WindowEntry::new(50, "System Settings", "Wi-Fi", front)
                .as_opaque_front()
                .with_alpha(0.5),
            WindowEntry::new(50, "System Settings", "Wi-Fi", front)
                .as_opaque_front()
                .with_sharing_state(0),
            WindowEntry::new(50, "System Settings", "Wi-Fi", front)
                .as_opaque_front()
                .with_layer(25),
        ] {
            let list = [w, vault_window.clone()];
            assert_eq!(
                PasswordManagers::rects(&list, 99, Some(50), &bundles),
                vec![vault]
            );
        }

        let opaque = WindowEntry::new(50, "System Settings", "Wi-Fi", front).as_opaque_front();
        let list = [opaque, vault_window];
        assert_eq!(
            PasswordManagers::rects(&list, 99, Some(50), &bundles),
            vec![Rect::new(200.0, 0.0, 200.0, 300.0)]
        );
    }

    #[test]
    fn private_mode_normal_target_still_covers_a_background_vault() {
        let vault = Rect::new(0.0, 0.0, 400.0, 300.0);
        let windows = [
            WindowEntry::new(
                10,
                "FixtureApp",
                "FixtureApp",
                Rect::new(-10.0, -10.0, 500.0, 500.0),
            )
            .as_opaque_front(),
            WindowEntry::new(11, "FixtureApp", "Vault", vault),
        ];
        let bundles = bundle_lookup(&[(11, "com.1password.1password")]);
        assert!(PasswordManagers::rects(&windows, 99, Some(10), bundles).is_empty());
    }

    #[test]
    fn visible_parts_leave_only_what_shows() {
        let r = Rect::new(0.0, 0.0, 100.0, 100.0);
        let hole = Rect::new(40.0, 40.0, 20.0, 20.0);
        let parts = PasswordManagers::visible_parts(r, &[hole]);
        let area: f64 = parts.iter().map(|p| p.area()).sum();
        assert_eq!(area, 100.0 * 100.0 - 20.0 * 20.0);
        assert!(parts.iter().all(|p| p.intersection(hole).is_none()));
        for i in 0..parts.len() {
            for j in (i + 1)..parts.len() {
                assert!(parts[i].intersection(parts[j]).is_none());
            }
        }
    }

    #[test]
    fn edge_cases_empty_negative_coords_and_front_vault() {
        // Touching edge does not split.
        let r = Rect::new(-240.0, 40.0, 80.0, 60.0);
        let adjacent = Rect::new(-160.0, 40.0, 80.0, 60.0);
        assert_eq!(PasswordManagers::visible_parts(r, &[adjacent]), vec![r]);

        // Empty / non-finite rects are skipped.
        assert!(PasswordManagers::visible_parts(Rect::new(0.0, 0.0, 0.0, 10.0), &[]).is_empty());
        assert!(
            PasswordManagers::visible_parts(Rect::new(f64::NAN, 0.0, 10.0, 10.0), &[]).is_empty()
        );

        let front_vault = Rect::new(-220.0, 45.0, 20.0, 12.0);
        let back_vault = Rect::new(-240.0, 40.0, 80.0, 60.0);
        let windows = [
            WindowEntry::new(20, "1Password", "Mini", Rect::new(0.0, 0.0, 0.0, 50.0)),
            WindowEntry::new(21, "Bitwarden", "Vault", front_vault).as_opaque_front(),
            WindowEntry::new(22, "KeePassXC", "DB", back_vault),
        ];
        let rects = PasswordManagers::rects(&windows, 99, None, |_| None);
        let total_area: f64 = rects.iter().map(|p| p.area()).sum();
        assert_eq!(total_area, back_vault.area());
        assert_eq!(rects[0], front_vault);
    }

    #[test]
    fn current_process_windows_never_occlude_vaults() {
        let me = std::process::id() as i32;
        let vault = Rect::new(10.0, 20.0, 300.0, 200.0);
        let windows = [
            WindowEntry::new(me, "SkyStrike", "Overlay", vault).as_opaque_front(),
            WindowEntry::new(me + 1, "1Password", "Vault", vault),
        ];
        assert_eq!(
            PasswordManagers::rects_for_current_process(&windows, None, |_| None),
            vec![vault]
        );
        assert_eq!(
            PasswordManagers::rects(&windows, me, Some(me), |_| None),
            vec![vault]
        );
    }

    #[test]
    fn occluder_respects_layer_alpha_and_sharing_thresholds() {
        let base =
            WindowEntry::new(10, "App", "Win", Rect::new(0.0, 0.0, 10.0, 10.0)).as_opaque_front();
        assert!(base.is_occluder(99));
        assert!(!base.clone().with_alpha(f64::NAN).is_occluder(99));
        assert!(base.clone().with_alpha(1.5).is_occluder(99));
        assert!(base.clone().with_sharing_state(-1).is_occluder(99));
        assert!(!base.clone().with_layer(-1).is_occluder(99));
        assert!(!base.clone().with_layer(1).is_occluder(99));
        assert!(!base.is_occluder(10));
    }
}
