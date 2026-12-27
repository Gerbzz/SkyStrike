use crate::types::{UiElement, WindowIdentity};

/// Maximum numeric overlay badges shown at once (`show numbers`), matching OpenSky.
pub const MAX_NUMBER_BADGES: usize = 48;
pub const BADGE_HELP: &str =
    "Badge numbers are 1–48. Turn on Numbers and say “click” followed by a visible number.";
/// Default badge radius half-extent in pixels (`28×28` badge pill).
const BADGE_HALF: i32 = 14;

/// A numbered UIA overlay badge positioned so the underlying control label remains legible.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NumberBadge {
    pub index: usize,
    pub element_id: usize,
    pub badge_x: i32,
    pub badge_y: i32,
    pub target_x: i32,
    pub target_y: i32,
    pub label: String,
}

/// Send this identity with the overlay click instead of resolving a reused number.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BadgeTarget {
    pub window: Option<WindowIdentity>,
    pub snapshot_generation: u64,
    pub badge: NumberBadge,
    pub element: UiElement,
}

/// Active `show numbers` session index.
#[derive(Debug, Default, Clone)]
pub struct NumbersIndex {
    pub window: Option<WindowIdentity>,
    pub badges: Vec<NumberBadge>,
    pub snapshot_generation: u64,
    // Keep only the (at most 48) visible controls. Matching the centre alone
    // would accept a resized control or a different role at the same location.
    targets: Vec<UiElement>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NumberCommand {
    Show,
    Hide,
    Click(usize),
    Invalid,
}

/// Parses `"show numbers"`, `"hide numbers"`, or `"click 1..48"` (digits or English number words).
pub fn parse_number_command(input: &str) -> Option<NumberCommand> {
    // A badge is a single command. Do not collapse separate DSL lines into a
    // coordinate pair, or send an invalid badge inside a script to the model.
    if input.trim().lines().count() > 1 {
        return input
            .lines()
            .any(|line| {
                matches!(
                    parse_number_command(line),
                    Some(NumberCommand::Invalid | NumberCommand::Click(_))
                )
            })
            .then_some(NumberCommand::Invalid);
    }
    let clean = crate::instant::clean_command(input)
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase();
    if clean == "show numbers" || clean == "show the numbers" || clean == "显示编号" {
        return Some(NumberCommand::Show);
    }
    if clean == "hide numbers" || clean == "hide the numbers" || clean == "隐藏编号" {
        return Some(NumberCommand::Hide);
    }
    let (rest, modified) = if let Some(rest) = clean.strip_prefix("click ") {
        (rest, false)
    } else if let Some(rest) = [
        "double click ",
        "right click ",
        "double-click ",
        "right-click ",
    ]
    .into_iter()
    .find_map(|prefix| clean.strip_prefix(prefix))
    {
        (rest, true)
    } else if numeric_target(&clean) {
        (clean.as_str(), false)
    } else {
        return None;
    };
    let rest = rest.strip_prefix("number ").unwrap_or(rest);
    if !rest.starts_with(['-', '+', '−'])
        && let Some(n) = parse_badge_number(rest)
    {
        // Badge actions support only single left clicks. Never silently
        // downgrade another gesture or hand its target to a planner.
        return Some(if !modified && (1..=MAX_NUMBER_BADGES).contains(&n) {
            NumberCommand::Click(n)
        } else {
            NumberCommand::Invalid
        });
    }
    // Keep explicit #ids, coordinate pairs and ordinary requests on their own paths.
    let numeric = numeric_target(rest) || crate::parser::looks_like_element(rest);
    if (numeric || spoken_numeric_target(rest)) && crate::parser::parse_action_line(&clean).is_err()
    {
        return Some(NumberCommand::Invalid);
    }
    None
}

fn numeric_target(text: &str) -> bool {
    // A digit-leading label such as "7zip" or "3D Viewer" belongs to UIA.
    text.trim_start_matches(['-', '+', '−', '.', ' '])
        .starts_with(|c: char| c.is_ascii_digit())
        && !text.chars().any(char::is_alphabetic)
}

fn spoken_numeric_target(text: &str) -> bool {
    let mut has_number = false;
    for word in text.split([' ', '-']) {
        match word {
            "" | "minus" | "negative" | "plus" | "point" | "and" => continue,
            "zero" | "hundred" | "thousand" | "million" => has_number = true,
            _ if parse_badge_number(word).is_some() => has_number = true,
            _ => return false,
        }
    }
    has_number
}

fn parse_badge_number(s: &str) -> Option<usize> {
    if s.bytes().all(|b| b.is_ascii_digit()) {
        return s.parse().ok();
    }
    let normalized = s.replace('-', " ");
    let parts: Vec<&str> = normalized.split_whitespace().collect();
    let unit = |w: &str| match w {
        "one" => Some(1),
        "two" => Some(2),
        "three" => Some(3),
        "four" => Some(4),
        "five" => Some(5),
        "six" => Some(6),
        "seven" => Some(7),
        "eight" => Some(8),
        "nine" => Some(9),
        "ten" => Some(10),
        "eleven" => Some(11),
        "twelve" => Some(12),
        "thirteen" => Some(13),
        "fourteen" => Some(14),
        "fifteen" => Some(15),
        "sixteen" => Some(16),
        "seventeen" => Some(17),
        "eighteen" => Some(18),
        "nineteen" => Some(19),
        _ => None,
    };
    let tens = |w: &str| match w {
        "twenty" => Some(20),
        "thirty" => Some(30),
        "forty" => Some(40),
        "fifty" => Some(50),
        "sixty" => Some(60),
        "seventy" => Some(70),
        "eighty" => Some(80),
        "ninety" => Some(90),
        _ => None,
    };
    match parts.as_slice() {
        [single] => unit(single).or_else(|| tens(single)),
        [t, u] => Some(tens(t)? + unit(u).filter(|n| *n < 10)?),
        _ => None,
    }
}

/// One-based UIA ids in the DSL are distinct from the sorted on-screen badges.
pub fn resolve_numbered_target(id: usize, elements: &[UiElement]) -> Option<&UiElement> {
    elements.get(id.checked_sub(1)?).filter(|el| {
        el.is_enabled
            && !el.runtime_id.is_empty()
            && !el.is_password
            && !el.name.trim().is_empty()
            && el.bounds[2] > el.bounds[0]
            && el.bounds[3] > el.bounds[1]
    })
}

impl NumbersIndex {
    /// Indexes visible enabled non-password UIA controls into non-overlapping numbered badges.
    pub fn build(elements: &[UiElement], screen_w: i32, screen_h: i32) -> Self {
        Self::build_in_virtual_desktop(elements, 0, 0, screen_w, screen_h, 0)
    }

    /// Keep both target and badge in absolute screen coordinates, including
    /// negative monitor origins. Only the renderer subtracts the desktop origin.
    pub fn build_in_virtual_desktop(
        elements: &[UiElement],
        origin_x: i32,
        origin_y: i32,
        screen_w: i32,
        screen_h: i32,
        snapshot_generation: u64,
    ) -> Self {
        const INSET: i32 = BADGE_HALF + 2;
        if screen_w < 2 * INSET || screen_h < 2 * INSET {
            return Self::default();
        }
        let (Some(right), Some(bottom)) = (
            origin_x.checked_add(screen_w),
            origin_y.checked_add(screen_h),
        ) else {
            return Self::default();
        };
        let xs = origin_x + INSET..=right - INSET;
        let ys = origin_y + INSET..=bottom - INSET;
        let mut candidates: Vec<(usize, &UiElement)> = elements
            .iter()
            .enumerate()
            .filter(|(i, _)| resolve_numbered_target(*i + 1, elements).is_some())
            .collect();

        candidates.sort_by_key(|(_, el)| (el.bounds[1], el.bounds[0]));

        let mut badges = Vec::new();
        let mut targets = Vec::new();
        for (raw_idx, el) in candidates {
            if badges.len() >= MAX_NUMBER_BADGES {
                break;
            }
            let [l, t, r, b] = el.bounds;
            let (cx, cy) = el.center();
            if !(origin_x..right).contains(&cx) || !(origin_y..bottom).contains(&cy) {
                continue;
            }
            let candidates_pos = [
                (l.saturating_sub(BADGE_HALF + 5), cy),
                (r.saturating_add(BADGE_HALF + 5), cy),
                (cx, b.saturating_add(BADGE_HALF + 3)),
                (cx, t.saturating_sub(BADGE_HALF + 3)),
                (
                    l.clamp(*xs.start(), *xs.end()),
                    t.clamp(*ys.start(), *ys.end()),
                ),
            ];
            let Some(chosen) = candidates_pos.into_iter().find(|&(bx, by)| {
                xs.contains(&bx)
                    && ys.contains(&by)
                    && !badges.iter().any(|prev: &NumberBadge| {
                        (prev.badge_x - bx).abs() < 33 && (prev.badge_y - by).abs() < 32
                    })
            }) else {
                continue;
            };

            let index = badges.len() + 1;
            targets.push(el.clone());
            badges.push(NumberBadge {
                index,
                element_id: raw_idx + 1,
                badge_x: chosen.0,
                badge_y: chosen.1,
                target_x: cx,
                target_y: cy,
                label: el.name.clone(),
            });
        }

        Self {
            window: None,
            badges,
            targets,
            snapshot_generation,
        }
    }

    pub fn resolve(&self, badge_index: usize) -> Option<&NumberBadge> {
        self.badges.get(badge_index.checked_sub(1)?)
    }

    pub fn badge_target(&self, index: usize) -> Option<BadgeTarget> {
        let badge = self.resolve(index)?.clone();
        let element = self.targets.get(index - 1)?.clone();
        Some(BadgeTarget {
            window: self.window,
            snapshot_generation: self.snapshot_generation,
            badge,
            element,
        })
    }

    pub fn resolve_click_for_snapshot(
        &self,
        displayed: &BadgeTarget,
        live_generation: u64,
        elements: &[UiElement],
    ) -> Option<crate::ActionCommand> {
        if displayed.element.runtime_id.is_empty()
            || live_generation == 0
            || live_generation != self.snapshot_generation
            || &self.badge_target(displayed.badge.index)? != displayed
        {
            return None;
        }
        self.resolve_click(displayed.badge.index, elements)
    }

    /// Translate a visible badge to an action only while its live target still matches.
    pub fn resolve_click(
        &self,
        badge_index: usize,
        elements: &[UiElement],
    ) -> Option<crate::ActionCommand> {
        let badge = self.resolve(badge_index)?;
        let el = resolve_numbered_target(badge.element_id, elements)?;
        (badge.index == badge_index
            && self.targets.get(badge_index - 1) == Some(el)
            && el.name == badge.label
            && el.center() == (badge.target_x, badge.target_y))
            .then_some(crate::ActionCommand::ClickElement {
                id: badge.element_id,
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numeric_clicks_are_local_and_do_not_consume_dictation_or_coordinates() {
        for text in ["click\t2", "click   2", "please click number 2", "2"] {
            assert_eq!(
                parse_number_command(text),
                Some(NumberCommand::Click(2)),
                "{text}"
            );
        }
        for text in [
            "click 0",
            "click 49",
            "click -1",
            "click - 1",
            "click .5",
            ".5",
            "“.5”",
            "click one hundred and one",
            "click fifty",
            "click zero",
            "click +2",
            "click 1.5",
            "click 9999999999999999999999999",
            "double click 100",
            "right click 0",
            "click forty-nine",
            "click fifty two",
            "click one hundred",
            "click negative one",
            "click twenty fifteen",
            "click #0",
            "wait 5\nclick 0",
            "-1",
        ] {
            assert_eq!(
                parse_number_command(text),
                Some(NumberCommand::Invalid),
                "{text}"
            );
        }
        for text in [
            "open Chrome",
            "type 49",
            "type 50 dollars",
            "find 2026",
            "find invoice 2026",
            "click #49",
            "click 10 20",
            "click 10 20\nwait 5",
            "click -10,20",
            "click the second button",
            "click 2nd place in the results",
            "click 7zip",
            "click 1password",
            "click 3d viewer",
            "click plus",
        ] {
            assert_eq!(parse_number_command(text), None, "{text}");
        }
    }

    #[test]
    fn builds_non_overlapping_badges_and_parses_commands() {
        let elements = vec![
            UiElement {
                runtime_id: vec![42, -7, 1],
                name: "File".into(),
                control_type: "MenuItem".into(),
                bounds: [40, 20, 80, 44],
                is_enabled: true,
                is_password: false,
                is_selected: None,
                is_checked: None,
                is_expanded: None,
            },
            UiElement {
                runtime_id: vec![42, -7, 1],
                name: "Secret".into(),
                control_type: "Edit".into(),
                bounds: [100, 20, 220, 44],
                is_enabled: true,
                is_password: true,
                is_selected: None,
                is_checked: None,
                is_expanded: None,
            },
            UiElement {
                runtime_id: vec![42, -7, 1],
                name: "Save".into(),
                control_type: "Button".into(),
                bounds: [250, 20, 310, 44],
                is_enabled: true,
                is_password: false,
                is_selected: None,
                is_checked: None,
                is_expanded: None,
            },
        ];

        let idx = NumbersIndex::build(&elements, 1920, 1080);
        assert_eq!(idx.badges.len(), 2);
        assert_eq!(idx.resolve(2).unwrap().element_id, 3);
        assert_eq!(
            idx.resolve_click(2, &elements),
            Some(crate::ActionCommand::ClickElement { id: 3 })
        );
        assert_eq!(idx.resolve_click(0, &elements), None);
        let mut changed = elements.clone();
        changed[2].name = "Send".into();
        assert_eq!(idx.resolve_click(2, &changed), None);
        changed[2] = elements[2].clone();
        changed[2].bounds[2] += 20;
        assert_eq!(idx.resolve_click(2, &changed), None);
        changed[2].bounds[0] -= 20;
        assert_eq!(changed[2].center(), elements[2].center());
        assert_eq!(idx.resolve_click(2, &changed), None);
        changed[2] = elements[2].clone();
        changed[2].control_type = "Edit".into();
        assert_eq!(idx.resolve_click(2, &changed), None);
        changed[2].bounds = [i32::MAX - 30, 0, i32::MAX, 40];
        assert_eq!(NumbersIndex::build(&changed, 800, 600).badges.len(), 1);
        assert!(NumbersIndex::build(&elements, 0, 0).badges.is_empty());
        assert_eq!(
            parse_number_command("“Click two?”"),
            Some(NumberCommand::Click(2))
        );

        assert_eq!(
            parse_number_command("show numbers"),
            Some(NumberCommand::Show)
        );
        assert_eq!(
            parse_number_command("click twenty-four"),
            Some(NumberCommand::Click(24))
        );
        assert_eq!(
            parse_number_command("click 2"),
            Some(NumberCommand::Click(2))
        );
        assert_eq!(
            parse_number_command("hide numbers"),
            Some(NumberCommand::Hide)
        );
    }

    #[test]
    fn negative_monitor_badges_reject_stale_generation_or_changed_bounds() {
        let mut els = [UiElement {
            runtime_id: vec![42, -7, 1],
            name: "Export".into(),
            control_type: "Button".into(),
            bounds: [-640, -510, -560, -490],
            is_enabled: true,
            is_password: false,
            is_selected: None,
            is_checked: None,
            is_expanded: None,
        }];
        let idx = NumbersIndex::build_in_virtual_desktop(&els, -1280, -720, 2560, 1440, 47);
        let target = idx.badge_target(1).unwrap();
        assert!(target.badge.badge_x < 0 && target.badge.badge_y < 0);
        assert!(idx.resolve_click_for_snapshot(&target, 47, &els).is_some());
        assert!(idx.resolve_click_for_snapshot(&target, 48, &els).is_none());
        let next = NumbersIndex::build_in_virtual_desktop(&els, -1280, -720, 2560, 1440, 48);
        assert!(next.resolve_click_for_snapshot(&target, 48, &els).is_none());
        els[0].bounds = [-650, -510, -550, -490];
        assert!(idx.resolve_click_for_snapshot(&target, 47, &els).is_none());
        // Win32 right and bottom edges are exclusive, even left of the origin.
        els[0].bounds = [-1, -1, 0, 0];
        let idx = NumbersIndex::build_in_virtual_desktop(&els, -1280, -720, 1280, 720, 49);
        let badge = idx.resolve(1).unwrap();
        assert_eq!((badge.target_x, badge.target_y), (-1, -1));
        assert!(badge.badge_x < 0 && badge.badge_y < 0);
    }
}
