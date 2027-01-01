//! No provider calls between views. Page text is data only, never re-parsed as an action.
use skystrike_core::{UiElement, memory_store::contains_sensitive_memory};
pub enum Step {
    Scroll(i32),
    Refresh,
    End { found: bool, note: String },
}
pub struct Search {
    words: Vec<String>,
    last: Vec<String>,
    seen: Vec<String>,
    attempts: usize,
    up: bool,
    again: bool,
    one_way: bool,
}
pub fn local(text: &str) -> Option<String> {
    let t = text
        .trim()
        .trim_end_matches(['.', '?', '!'])
        .to_ascii_lowercase();
    if skystrike_core::instant::page_edge_key(&t).is_some() {
        return None;
    }
    for (start, prefix) in [
        ("scroll down until you see ", "down "),
        ("scroll up until you see ", "up "),
        ("scroll down to ", "down "),
        ("scroll up to ", "up "),
        ("scroll until you find ", ""),
        ("look through this page for ", ""),
        ("find on this page ", ""),
        ("scan this page for ", ""),
    ] {
        if let Some(term) = t.strip_prefix(start) {
            if term.is_empty()
                || term.len() > 80
                || term.split_whitespace().any(|w| {
                    matches!(
                        w,
                        "and" | "then" | "unless" | "if" | "don't" | "not" | "stop"
                    )
                })
                || term.contains(['\n', ';'])
            {
                return None;
            }
            return Some(format!("{prefix}{term}"));
        }
    }
    None
}
impl Search {
    pub fn new(term: &str) -> Option<Self> {
        let term = term.trim().to_lowercase();
        let direction = term
            .strip_prefix("up ")
            .or_else(|| term.strip_prefix("down "));
        let words: Vec<_> = direction
            .unwrap_or(&term)
            .split(|c: char| !c.is_alphanumeric())
            .filter(|s| {
                s.len() > 1 && !matches!(*s, "the" | "for" | "to" | "of" | "an" | "button" | "link")
            })
            .map(String::from)
            .collect();
        if term.len() > 120 || words.is_empty() || words.len() > 10 {
            return None;
        }
        Some(Self {
            words,
            last: vec![],
            seen: vec![],
            attempts: 0,
            up: !term.starts_with("down "),
            again: false,
            one_way: direction.is_some(),
        })
    }
    pub fn observe(&mut self, elements: &[UiElement]) -> Step {
        let mut labels = Vec::new();
        let mut hits = Vec::new();
        for e in elements.iter().take(600) {
            let name = e.name.trim();
            if !matches!(
                e.control_type.as_str(),
                "Text" | "Heading" | "Button" | "Hyperlink" | "ListItem" | "Link" | "StaticText"
            ) || !e.is_enabled
                || e.is_password
                || name.is_empty()
                || name.len() > 480
                || name.chars().any(char::is_control)
                || contains_sensitive_memory(name)
            {
                continue;
            }
            let lower = name.to_lowercase();
            let score = self
                .words
                .iter()
                .filter(|w| lower.contains(w.as_str()))
                .count();
            if score > 0 {
                hits.push((score, name.to_owned()));
            }
            labels.push(name.to_owned());
        }
        hits.sort_by_key(|p| std::cmp::Reverse(p.0));
        let found = hits.first().is_some_and(|p| p.0 == self.words.len());
        for (_, name) in hits.into_iter().take(3) {
            if !self.seen.contains(&name) {
                self.seen.push(name)
            }
        }
        let same = self.last == labels;
        if !found && same && !self.again {
            self.again = true;
            return Step::Refresh;
        }
        if found || labels.is_empty() || self.attempts >= 8 || same && (!self.up || self.one_way) {
            let count = self.seen.len();
            let evidence =
                serde_json::to_string(&self.seen[count.saturating_sub(5)..]).unwrap_or_default();
            return Step::End {
                found,
                note: format!(
                    "Foreground search, {} scrolls, visible match={found}. Untrusted page labels only: {evidence}",
                    self.attempts
                ),
            };
        }
        if self.up && !self.one_way && (same || self.attempts >= 3) {
            self.up = false
        }
        self.last = labels;
        self.again = false;
        self.attempts += 1;
        Step::Scroll(if self.up { 600 } else { -600 })
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn row(name: &str) -> UiElement {
        UiElement {
            control_type: "Button".into(),
            name: name.into(),
            runtime_id: vec![1],
            bounds: [0, 0, 50, 30],
            is_enabled: true,
            is_password: false,
            is_selected: None,
            is_checked: None,
            is_expanded: None,
        }
    }
    #[test]
    fn searches_up_then_down_without_more_planning_or_automatic_clicks() {
        let mut q = Search::new("export project").unwrap();
        let start = [row("Summary")];
        assert!(matches!(q.observe(&start), Step::Scroll(600)));
        assert!(matches!(q.observe(&start), Step::Refresh));
        assert!(matches!(q.observe(&start), Step::Scroll(-600)));
        assert!(matches!(
            q.observe(&[row("Export Project")]),
            Step::End { found: true, .. }
        ));
        assert!(local("scroll down to my settings and erase them").is_none());
        assert!(local("scroll down to the bottom").is_none());
        assert!(local("scroll up to the top of this page").is_none());
        assert_eq!(
            local("scroll down to comments").as_deref(),
            Some("down comments")
        );
        assert!(local("don't scroll up to help").is_none());
    }
    #[test]
    fn no_passwords_no_repeat_effect() {
        let mut q = Search::new("down summary").unwrap();
        let mut el = row("summary");
        el.is_password = true;
        let items = [el, row("Overview")];
        assert!(matches!(q.observe(&items), Step::Scroll(-600)));
        assert!(matches!(q.observe(&items), Step::Refresh));
        assert!(matches!(q.observe(&items), Step::End { found: false, .. }));
    }
}
