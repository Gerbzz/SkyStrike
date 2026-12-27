use crate::types::UiElement;

/// Maximum numeric overlay badges shown at once (`show numbers`), matching OpenSky.
pub const MAX_NUMBER_BADGES: usize = 48;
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

/// Active `show numbers` session index.
#[derive(Debug, Default, Clone)]
pub struct NumbersIndex {
    pub badges: Vec<NumberBadge>,
    // Keep only the (at most 48) visible controls. Matching the centre alone
    // would accept a resized control or a different role at the same location.
    targets: Vec<UiElement>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NumberCommand {
    Show,
    Hide,
    Click(usize),
}

/// Parses `"show numbers"`, `"hide numbers"`, or `"click 1..48"` (digits or English number words).
pub fn parse_number_command(input: &str) -> Option<NumberCommand> {
    let clean = crate::instant::trim_command(input).to_ascii_lowercase();
    if clean == "show numbers" || clean == "show the numbers" || clean == "显示编号" {
        return Some(NumberCommand::Show);
    }
    if clean == "hide numbers" || clean == "hide the numbers" || clean == "隐藏编号" {
        return Some(NumberCommand::Hide);
    }
    let rest = clean
        .strip_prefix("click number ")
        .or_else(|| clean.strip_prefix("click "))?;
    let val = parse_badge_number(rest.trim())?;
    (1..=MAX_NUMBER_BADGES)
        .contains(&val)
        .then_some(NumberCommand::Click(val))
}

fn parse_badge_number(s: &str) -> Option<usize> {
    if let Ok(n) = s.parse::<usize>() {
        return Some(n);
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
            && !el.is_password
            && !el.name.trim().is_empty()
            && el.bounds[2] > el.bounds[0]
            && el.bounds[3] > el.bounds[1]
    })
}

impl NumbersIndex {
    /// Indexes visible enabled non-password UIA controls into non-overlapping numbered badges.
    pub fn build(elements: &[UiElement], screen_w: i32, screen_h: i32) -> Self {
        const INSET: i32 = BADGE_HALF + 2;
        if screen_w < 2 * INSET || screen_h < 2 * INSET {
            return Self::default();
        }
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
            if !(0..screen_w).contains(&cx) || !(0..screen_h).contains(&cy) {
                continue;
            }
            let candidates_pos = [
                (l.saturating_sub(BADGE_HALF + 5), cy),
                (r.saturating_add(BADGE_HALF + 5), cy),
                (cx, b.saturating_add(BADGE_HALF + 3)),
                (cx, t.saturating_sub(BADGE_HALF + 3)),
                (
                    l.clamp(INSET, screen_w - INSET),
                    t.clamp(INSET, screen_h - INSET),
                ),
            ];
            let Some(chosen) = candidates_pos.into_iter().find(|&(bx, by)| {
                (INSET..=screen_w - INSET).contains(&bx)
                    && (INSET..=screen_h - INSET).contains(&by)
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

        Self { badges, targets }
    }

    pub fn resolve(&self, badge_index: usize) -> Option<&NumberBadge> {
        self.badges.get(badge_index.checked_sub(1)?)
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
    fn builds_non_overlapping_badges_and_parses_commands() {
        let elements = vec![
            UiElement {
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
        assert_eq!(parse_number_command("click twenty fifteen"), None);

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
}
