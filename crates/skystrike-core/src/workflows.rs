use std::collections::{BTreeSet, HashMap};

use serde::{Deserialize, Serialize};

use crate::types::{ActionCommand, UiElement};

pub const MAX_WORKFLOW_STEPS: usize = 40;

/// UIA state assertion supported by `wait for` / `expect` workflow steps.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum UiStateCondition {
    Selected,
    Unselected,
    Checked,
    Unchecked,
    Expanded,
    Collapsed,
}

impl UiStateCondition {
    pub fn parse_prefix(text: &str) -> Option<(Self, &str)> {
        let trimmed = text.trim();
        let (word, rest) = trimmed.split_once(char::is_whitespace)?;
        let cond = match word.to_ascii_lowercase().as_str() {
            "selected" => Self::Selected,
            "unselected" => Self::Unselected,
            "checked" => Self::Checked,
            "unchecked" => Self::Unchecked,
            "expanded" => Self::Expanded,
            "collapsed" => Self::Collapsed,
            _ => return None,
        };
        Some((cond, rest.trim()))
    }

    /// Evaluates the native UIA property against `el` (never guesses from label text).
    pub fn satisfied_by(self, el: &UiElement) -> bool {
        let role = el.control_type.to_ascii_lowercase();
        match self {
            Self::Selected => {
                matches!(role.as_str(), "tab" | "tabitem" | "radio" | "radiobutton")
                    && el.is_selected == Some(true)
            }
            Self::Unselected => {
                matches!(role.as_str(), "tab" | "tabitem" | "radio" | "radiobutton")
                    && el.is_selected == Some(false)
            }
            Self::Checked => {
                matches!(role.as_str(), "checkbox" | "switch" | "toggleswitch")
                    && el.is_checked == Some(true)
            }
            Self::Unchecked => {
                matches!(role.as_str(), "checkbox" | "switch" | "toggleswitch")
                    && el.is_checked == Some(false)
            }
            Self::Expanded => role == "menuitem" && el.is_expanded == Some(true),
            Self::Collapsed => role == "menuitem" && el.is_expanded == Some(false),
        }
    }
}

/// One compiled step in a parameterized `{{field}}` macro workflow.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum WorkflowStep {
    Wait {
        ms: u64,
    },
    ClickLabel {
        target: String,
        field: Option<String>,
    },
    WaitFor {
        target: String,
        field: Option<String>,
        condition: Option<UiStateCondition>,
    },
    Expect {
        target: String,
        field: Option<String>,
        condition: Option<UiStateCondition>,
    },
    TypeField {
        field: String,
    },
    Press {
        combo: String,
    },
}

/// Compiled macro workflow with extracted `{{field}}` parameters.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkflowTemplate {
    pub name: String,
    pub fields: Vec<String>,
    pub steps: Vec<WorkflowStep>,
}

/// Concrete bound step ready for zero-LLM replay.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BoundWorkflowStep {
    Action(ActionCommand),
    WaitFor {
        target: String,
        condition: Option<UiStateCondition>,
    },
    Expect {
        target: String,
        condition: Option<UiStateCondition>,
    },
}

fn extract_placeholder(raw: &str) -> Result<Option<String>, String> {
    let trimmed = raw.trim();
    if let Some(inner) = trimmed
        .strip_prefix("{{")
        .and_then(|s| s.strip_suffix("}}"))
    {
        let valid = !inner.is_empty()
            && inner.len() <= 32
            && inner.as_bytes()[0].is_ascii_alphabetic()
            && inner
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_');
        if valid {
            return Ok(Some(inner.to_string()));
        }
        return Err(format!("Invalid workflow field placeholder: {trimmed}"));
    }
    if trimmed.contains('{') || trimmed.contains('}') {
        return Err(format!(
            "Workflow text must use a standalone {{{{field}}}} placeholder: {trimmed}"
        ));
    }
    Ok(None)
}

/// Compiles human-readable workflow lines into a parameterized [`WorkflowTemplate`].
pub fn compile_workflow(name: &str, lines: &[&str]) -> Result<WorkflowTemplate, String> {
    if lines.is_empty() || lines.len() > MAX_WORKFLOW_STEPS {
        return Err(format!("Expected 1-{MAX_WORKFLOW_STEPS} workflow steps."));
    }
    let mut fields = BTreeSet::new();
    let mut steps = Vec::with_capacity(lines.len());

    for raw in lines {
        let line = raw.trim();
        if line.eq_ignore_ascii_case("wait") {
            steps.push(WorkflowStep::Wait { ms: 400 });
            continue;
        }
        let lower = line.to_ascii_lowercase();
        if let Some(rest) = lower.strip_prefix("click ").map(|_| line[6..].trim()) {
            let field = extract_placeholder(rest)?;
            if let Some(ref f) = field {
                fields.insert(f.clone());
            }
            steps.push(WorkflowStep::ClickLabel {
                target: rest.to_string(),
                field,
            });
        } else if let Some(rest) = lower.strip_prefix("wait for ").map(|_| line[9..].trim()) {
            let (cond, body) = match UiStateCondition::parse_prefix(rest) {
                Some((c, b)) => (Some(c), b),
                None => (None, rest),
            };
            let field = extract_placeholder(body)?;
            if let Some(ref f) = field {
                fields.insert(f.clone());
            }
            steps.push(WorkflowStep::WaitFor {
                target: body.to_string(),
                field,
                condition: cond,
            });
        } else if let Some(rest) = lower.strip_prefix("expect ").map(|_| line[7..].trim()) {
            let (cond, body) = match UiStateCondition::parse_prefix(rest) {
                Some((c, b)) => (Some(c), b),
                None => (None, rest),
            };
            let field = extract_placeholder(body)?;
            if let Some(ref f) = field {
                fields.insert(f.clone());
            }
            steps.push(WorkflowStep::Expect {
                target: body.to_string(),
                field,
                condition: cond,
            });
        } else if let Some(rest) = lower.strip_prefix("type ").map(|_| line[5..].trim()) {
            let field = extract_placeholder(rest)?
                .ok_or_else(|| "Workflow type step requires a {{field}} parameter.".to_string())?;
            fields.insert(field.clone());
            steps.push(WorkflowStep::TypeField { field });
        } else if let Some(rest) = lower.strip_prefix("press ").map(|_| line[6..].trim()) {
            let combo = crate::parser::normalize_combo(rest).map_err(|e| e.to_string())?;
            steps.push(WorkflowStep::Press { combo });
        } else {
            return Err(format!("Unknown workflow step: {line}"));
        }
    }

    Ok(WorkflowTemplate {
        name: name.trim().to_string(),
        fields: fields.into_iter().collect(),
        steps,
    })
}

/// Binds user-supplied `inputs` strictly against `template.fields` and returns replayable steps.
pub fn bind_workflow(
    template: &WorkflowTemplate,
    inputs: &HashMap<String, String>,
) -> Result<Vec<BoundWorkflowStep>, String> {
    if inputs.len() != template.fields.len()
        || template
            .fields
            .iter()
            .any(|f| inputs.get(f).is_none_or(|v| v.trim().is_empty()))
    {
        return Err(format!("Expected inputs: {}", template.fields.join(", ")));
    }

    let resolve_target = |target: &str, field: Option<&String>| -> String {
        if let Some(f) = field {
            inputs.get(f).cloned().unwrap_or_default()
        } else {
            target.to_string()
        }
    };

    let mut out = Vec::with_capacity(template.steps.len());
    for step in &template.steps {
        match step {
            WorkflowStep::Wait { ms } => {
                out.push(BoundWorkflowStep::Action(ActionCommand::Wait { ms: *ms }));
            }
            WorkflowStep::ClickLabel { target, field } => {
                out.push(BoundWorkflowStep::Action(ActionCommand::InvokeElement {
                    name: resolve_target(target, field.as_ref()),
                }));
            }
            WorkflowStep::WaitFor {
                target,
                field,
                condition,
            } => {
                out.push(BoundWorkflowStep::WaitFor {
                    target: resolve_target(target, field.as_ref()),
                    condition: *condition,
                });
            }
            WorkflowStep::Expect {
                target,
                field,
                condition,
            } => {
                out.push(BoundWorkflowStep::Expect {
                    target: resolve_target(target, field.as_ref()),
                    condition: *condition,
                });
            }
            WorkflowStep::TypeField { field } => {
                out.push(BoundWorkflowStep::Action(ActionCommand::Type {
                    text: inputs.get(field).cloned().unwrap_or_default(),
                }));
            }
            WorkflowStep::Press { combo } => {
                out.push(BoundWorkflowStep::Action(ActionCommand::Press {
                    combo: combo.clone(),
                }));
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compiles_binds_and_evaluates_uia_state_assertions() {
        let tpl = compile_workflow(
            "export-query",
            &[
                "click Search",
                "type {{query}}",
                "press enter",
                "wait for checked Auto-Save",
                "expect selected Results",
            ],
        )
        .unwrap();
        assert_eq!(tpl.fields, vec!["query".to_string()]);

        let mut inputs = HashMap::new();
        inputs.insert("query".into(), "quarterly revenue".into());
        let steps = bind_workflow(&tpl, &inputs).unwrap();
        assert_eq!(steps.len(), 5);
        assert_eq!(
            steps[1],
            BoundWorkflowStep::Action(ActionCommand::Type {
                text: "quarterly revenue".into()
            })
        );

        let checkbox = UiElement {
            runtime_id: vec![42, -7, 1],
            name: "Auto-Save".into(),
            control_type: "CheckBox".into(),
            bounds: [0, 0, 20, 20],
            is_enabled: true,
            is_password: false,
            is_selected: None,
            is_checked: Some(true),
            is_expanded: None,
        };
        assert!(UiStateCondition::Checked.satisfied_by(&checkbox));
        assert!(!UiStateCondition::Unchecked.satisfied_by(&checkbox));
    }
}
