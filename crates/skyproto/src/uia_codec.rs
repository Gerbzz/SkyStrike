use std::collections::{HashMap, VecDeque};

use serde::{Deserialize, Serialize};

use crate::ProtoError;

/// Compact 1-byte UIA role enum for binary Stream 2 transport.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum UiaRole {
    Button = 0,
    Edit = 1,
    Link = 2,
    Tab = 3,
    CheckBox = 4,
    RadioButton = 5,
    MenuItem = 6,
    Switch = 7,
    ListItem = 8,
    ComboBox = 9,
    Text = 10,
    Window = 11,
    Other = 255,
    SplitButton = 12,
    Document = 13,
    TreeItem = 14,
    List = 15,
    Tree = 16,
}

impl UiaRole {
    pub fn from_role_str(role: &str) -> Self {
        match role.trim().to_ascii_lowercase().as_str() {
            "button" => Self::Button,
            "splitbutton" => Self::SplitButton,
            "edit" => Self::Edit,
            "document" => Self::Document,
            "link" | "hyperlink" => Self::Link,
            "tab" | "tabitem" => Self::Tab,
            "checkbox" => Self::CheckBox,
            "radio" | "radiobutton" => Self::RadioButton,
            "menuitem" => Self::MenuItem,
            "switch" | "toggleswitch" => Self::Switch,
            "listitem" => Self::ListItem,
            "treeitem" => Self::TreeItem,
            "list" => Self::List,
            "tree" => Self::Tree,
            "combobox" => Self::ComboBox,
            "text" => Self::Text,
            "window" => Self::Window,
            _ => Self::Other,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Button => "Button",
            Self::Edit => "Edit",
            Self::Link => "Link",
            Self::Tab => "Tab",
            Self::CheckBox => "CheckBox",
            Self::RadioButton => "RadioButton",
            Self::MenuItem => "MenuItem",
            Self::Switch => "Switch",
            Self::ListItem => "ListItem",
            Self::ComboBox => "ComboBox",
            Self::Text => "Text",
            Self::Window => "Window",
            Self::Other => "Other",
            Self::SplitButton => "SplitButton",
            Self::Document => "Document",
            Self::TreeItem => "TreeItem",
            Self::List => "List",
            Self::Tree => "Tree",
        }
    }
}

/// Compact UIA node bitflags.
pub mod node_flags {
    pub const ENABLED: u16 = 1 << 0;
    pub const PASSWORD: u16 = 1 << 1;
    pub const OFFSCREEN: u16 = 1 << 2;
    pub const FOCUSABLE: u16 = 1 << 3;
    pub const EXPANDED: u16 = 1 << 4;
    pub const SELECTED: u16 = 1 << 5;
    pub const FOCUSED: u16 = 1 << 6;
    /// The capture lost names, bounds or part of its tree. Absence is unproven.
    pub const INCOMPLETE: u16 = 1 << 7;
    pub const CHECKED: u16 = 1 << 8;
    // Preserve Some(false) separately from a missing or indeterminate state.
    pub const CHECKED_KNOWN: u16 = 1 << 9;
    pub const SELECTED_KNOWN: u16 = 1 << 10;
    pub const EXPANDED_KNOWN: u16 = 1 << 11;

    pub fn encode_state(state: Option<bool>, known: u16, positive: u16) -> u16 {
        match state {
            Some(true) => known | positive,
            Some(false) => known,
            None => 0,
        }
    }

    pub fn decode_state(flags: u16, known: u16, positive: u16) -> Option<bool> {
        (flags & (known | positive) != 0).then_some(flags & positive != 0)
    }
}

/// Delta operation type in [`UiaDeltaPacket`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum UiaOpKind {
    Add = 0,
    Mod = 1,
    Del = 2,
}

/// Compact binary UIA node representation for Stream 2 (`postcard`) and SHM arenas.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UiaCompactNode {
    #[serde(default)]
    pub runtime_id: Vec<i32>,
    pub id: u16,
    pub role: UiaRole,
    pub flags: u16,
    pub bounds: [i16; 4],
    pub name: String,
}

impl UiaCompactNode {
    /// Clamps 32-bit screen coordinates safely into compact `i16` bounds.
    pub fn clamp_bounds(bounds: [i32; 4]) -> [i16; 4] {
        [
            bounds[0].clamp(i16::MIN as i32, i16::MAX as i32) as i16,
            bounds[1].clamp(i16::MIN as i32, i16::MAX as i32) as i16,
            bounds[2].clamp(i16::MIN as i32, i16::MAX as i32) as i16,
            bounds[3].clamp(i16::MIN as i32, i16::MAX as i32) as i16,
        ]
    }
}

/// Individual UIA delta entry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UiaNodeDelta {
    pub op: UiaOpKind,
    pub node: UiaCompactNode,
}

/// Stream 2 binary UIA delta packet (`Add` / `Mod` / `Del` or `full_sync` when >60% churn).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UiaDeltaPacket {
    pub generation: u32,
    pub hwnd: i64,
    pub full_sync: bool,
    pub ops: Vec<UiaNodeDelta>,
}

/// Builds a compact UIA delta packet between `prev` and `curr`, automatically falling back
/// to `full_sync = true` when `prev` is empty or >60% of nodes changed.
pub fn build_uia_delta_packet(
    prev: &[UiaCompactNode],
    curr: &[UiaCompactNode],
    generation: u32,
    hwnd: i64,
) -> UiaDeltaPacket {
    if prev.is_empty() {
        return UiaDeltaPacket {
            generation,
            hwnd,
            full_sync: true,
            ops: curr
                .iter()
                .cloned()
                .map(|node| UiaNodeDelta {
                    op: UiaOpKind::Add,
                    node,
                })
                .collect(),
        };
    }

    let mut prev_by_id: HashMap<u16, usize> = HashMap::with_capacity(prev.len());
    for (pos, node) in prev.iter().enumerate() {
        prev_by_id.insert(node.id, pos);
    }

    let mut prev_matched = vec![false; prev.len()];
    let mut curr_matched = vec![false; curr.len()];
    let mut ops = Vec::new();

    for (c_pos, c_node) in curr.iter().enumerate() {
        if let Some(&p_pos) = prev_by_id.get(&c_node.id) {
            let p_node = &prev[p_pos];
            if p_node.role == c_node.role && p_node.name == c_node.name {
                prev_matched[p_pos] = true;
                curr_matched[c_pos] = true;
                if p_node.runtime_id != c_node.runtime_id
                    || p_node.bounds != c_node.bounds
                    || p_node.flags != c_node.flags
                {
                    ops.push(UiaNodeDelta {
                        op: UiaOpKind::Mod,
                        node: c_node.clone(),
                    });
                }
            }
        }
    }

    let mut unmatched_prev: HashMap<(u8, &str), VecDeque<usize>> = HashMap::new();
    for (p_pos, p_node) in prev.iter().enumerate() {
        if !prev_matched[p_pos] {
            unmatched_prev
                .entry((p_node.role as u8, p_node.name.as_str()))
                .or_default()
                .push_back(p_pos);
        }
    }

    for (c_pos, c_node) in curr.iter().enumerate() {
        if curr_matched[c_pos] {
            continue;
        }
        let key = (c_node.role as u8, c_node.name.as_str());
        if let Some(p_pos) = unmatched_prev.get_mut(&key).and_then(VecDeque::pop_front) {
            prev_matched[p_pos] = true;
            curr_matched[c_pos] = true;
            let p_node = &prev[p_pos];
            if p_node.runtime_id != c_node.runtime_id
                || p_node.bounds != c_node.bounds
                || p_node.flags != c_node.flags
                || p_node.id != c_node.id
            {
                ops.push(UiaNodeDelta {
                    op: UiaOpKind::Mod,
                    node: c_node.clone(),
                });
            }
        } else {
            ops.push(UiaNodeDelta {
                op: UiaOpKind::Add,
                node: c_node.clone(),
            });
        }
    }

    for (p_pos, p_node) in prev.iter().enumerate() {
        if !prev_matched[p_pos] {
            ops.push(UiaNodeDelta {
                op: UiaOpKind::Del,
                node: p_node.clone(),
            });
        }
    }

    let total = prev.len().max(curr.len());
    if total > 0 && ops.len() * 100 > total * 60 {
        return UiaDeltaPacket {
            generation,
            hwnd,
            full_sync: true,
            ops: curr
                .iter()
                .cloned()
                .map(|node| UiaNodeDelta {
                    op: UiaOpKind::Add,
                    node,
                })
                .collect(),
        };
    }

    UiaDeltaPacket {
        generation,
        hwnd,
        full_sync: false,
        ops,
    }
}

// Version only the UIA payload. In a legacy packet the first two ASCII bytes
// would consume generation and hwnd, leaving 'A' as an invalid full_sync bool.
const UIA_WIRE_VERSION: [u8; 4] = *b"UIA6";

/// Encodes a [`UiaDeltaPacket`] using compact binary `postcard`.
pub fn encode_uia_delta(packet: &UiaDeltaPacket) -> Result<Vec<u8>, ProtoError> {
    postcard::to_allocvec(&(UIA_WIRE_VERSION, packet)).map_err(|e| ProtoError::Codec(e.to_string()))
}

/// Decodes a [`UiaDeltaPacket`] from `postcard` bytes.
pub fn decode_uia_delta(bytes: &[u8]) -> Result<UiaDeltaPacket, ProtoError> {
    let payload = bytes
        .strip_prefix(&UIA_WIRE_VERSION)
        .ok_or_else(|| ProtoError::Codec("UIA delta schema mismatch (expected UIA6)".into()))?;
    let (packet, trailing) =
        postcard::take_from_bytes(payload).map_err(|e| ProtoError::Codec(e.to_string()))?;
    if !trailing.is_empty() {
        return Err(ProtoError::Codec("UIA delta length mismatch".into()));
    }
    Ok(packet)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node(id: u16, role: UiaRole, name: &str, bounds: [i16; 4]) -> UiaCompactNode {
        UiaCompactNode {
            runtime_id: vec![42, -7, 1],
            id,
            role,
            flags: node_flags::ENABLED,
            bounds,
            name: name.to_string(),
        }
    }

    #[test]
    fn uia6_and_legacy_deltas_cannot_be_misread_in_either_direction() {
        let packet = build_uia_delta_packet(&[], &[], 1, 42);
        let legacy = postcard::to_allocvec(&packet).unwrap();
        assert!(
            matches!(decode_uia_delta(&legacy), Err(ProtoError::Codec(e)) if e.contains("schema mismatch"))
        );
        let mut current = encode_uia_delta(&packet).unwrap();
        assert!(current.starts_with(b"UIA6"));
        assert!(postcard::from_bytes::<UiaDeltaPacket>(&current).is_err());
        current.push(0);
        assert!(decode_uia_delta(&current).is_err());
    }

    #[test]
    fn incremental_delta_and_postcard_roundtrip() {
        let prev = vec![
            node(1, UiaRole::Button, "Back", [0, 0, 40, 30]),
            node(2, UiaRole::Button, "Forward", [45, 0, 85, 30]),
            node(3, UiaRole::Button, "Reload", [90, 0, 130, 30]),
            node(4, UiaRole::Button, "Home", [135, 0, 175, 30]),
            node(6, UiaRole::Button, "Settings", [180, 0, 240, 30]),
            node(7, UiaRole::Button, "Share", [245, 0, 295, 30]),
            node(8, UiaRole::Button, "Help", [300, 0, 350, 30]),
            node(9, UiaRole::Button, "Profile", [355, 0, 415, 30]),
        ];
        let mut curr = prev.clone();
        curr[1].bounds = [50, 0, 90, 30]; // Mod (1/8)
        curr.remove(2); // Del Reload (2/8)
        curr.push(node(5, UiaRole::Link, "Docs", [20, 200, 100, 220])); // Add (3/8 = 37.5% <= 60%)

        let packet = build_uia_delta_packet(&prev, &curr, 12, 0x1234);
        assert!(!packet.full_sync);
        assert_eq!(packet.ops.len(), 3);

        let encoded = encode_uia_delta(&packet).unwrap();
        let decoded = decode_uia_delta(&encoded).unwrap();
        assert_eq!(decoded, packet);
    }

    #[test]
    fn falls_back_to_full_sync_above_60_percent_churn() {
        let prev = vec![
            node(1, UiaRole::Button, "A", [0, 0, 10, 10]),
            node(2, UiaRole::Button, "B", [10, 0, 20, 10]),
            node(3, UiaRole::Button, "C", [20, 0, 30, 10]),
            node(4, UiaRole::Button, "D", [30, 0, 40, 10]),
        ];
        let curr = vec![
            node(1, UiaRole::Button, "A", [0, 0, 10, 10]),
            node(2, UiaRole::Button, "X", [10, 0, 20, 10]),
            node(3, UiaRole::Button, "Y", [20, 0, 30, 10]),
            node(4, UiaRole::Button, "Z", [30, 0, 40, 10]),
        ];

        let packet = build_uia_delta_packet(&prev, &curr, 2, 0x99);
        assert!(packet.full_sync);
        assert_eq!(packet.ops.len(), 4);
        assert!(packet.ops.iter().all(|op| op.op == UiaOpKind::Add));
    }

    #[test]
    fn replacement_at_identical_bounds_sends_signed_runtime_id_delta() {
        let previous = [
            node(1, UiaRole::Button, "Send", [0, 0, 40, 30]),
            node(2, UiaRole::Button, "Cancel", [50, 0, 90, 30]),
        ];
        let mut current = previous.clone();
        current[0].runtime_id = vec![42, -8, i32::MIN, i32::MAX];
        let delta = build_uia_delta_packet(&previous, &current, 2, 123);
        assert!(!delta.full_sync);
        let decoded = decode_uia_delta(&encode_uia_delta(&delta).unwrap()).unwrap();
        assert_eq!(decoded.ops.len(), 1);
        assert_eq!(decoded.ops[0].op, UiaOpKind::Mod);
        assert_eq!(decoded.ops[0].node, current[0]);
    }
}
