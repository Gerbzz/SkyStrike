//! Deterministic CLI exit codes and stdout-pure JSON / stderr diagnostic output routing.

use std::io::{self, Write};

use serde::Serialize;

/// Deterministic process exit codes matching SkyStrike v0.5.0 Wave B operator contracts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
#[repr(i32)]
pub enum ExitStatusCode {
    /// Command completed successfully.
    Ok = 0,
    /// Unclassified runtime, I/O, or execution failure.
    Runtime = 1,
    /// Invalid CLI arguments or usage error.
    Usage = 2,
    /// Configuration or manifest format / validation error.
    Config = 3,
    /// Required local service, binary, pipe, or backend unavailable.
    Unavailable = 4,
    /// Refused by security policy, symlink/hardlink guard, active consumer guard, or local edit drift.
    Blocked = 5,
    /// Interrupted by SIGINT / Ctrl-C.
    SigInt = 130,
    /// Terminated by SIGTERM.
    SigTerm = 143,
}

impl ExitStatusCode {
    /// Complete list of typed operator CLI exit codes for diagnostics and schema discovery.
    pub const ALL: &'static [(Self, &'static str)] = &[
        (Self::Ok, "ok"),
        (Self::Runtime, "runtime"),
        (Self::Usage, "usage"),
        (Self::Config, "config"),
        (Self::Unavailable, "unavailable"),
        (Self::Blocked, "blocked"),
        (Self::SigInt, "sigint"),
        (Self::SigTerm, "sigterm"),
    ];

    /// Returns the numeric OS exit code.
    #[inline]
    pub const fn as_i32(self) -> i32 {
        self as i32
    }

    /// Exits the process with this exit code.
    pub fn exit(self) -> ! {
        std::process::exit(self.as_i32())
    }
}

/// Output router enforcing strict separation between machine-readable `stdout`
/// (`--json`) and human diagnostics (`stderr`).
#[derive(Debug, Clone, Copy)]
pub struct CliOutputSink {
    pub json: bool,
}

impl CliOutputSink {
    pub const fn new(json: bool) -> Self {
        Self { json }
    }

    /// Emits a structured JSON payload to `stdout` (always pure JSON, zero banners).
    pub fn write_json_to<W: Write>(&self, mut out: W, value: &serde_json::Value) -> io::Result<()> {
        let rendered = serde_json::to_string_pretty(value)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        writeln!(out, "{rendered}")?;
        out.flush()
    }

    /// Emits `value` as pretty JSON on `stdout` when `self.json == true`, or calls
    /// `human_render` to format human-readable output on `stdout` otherwise.
    pub fn emit(
        &self,
        value: &serde_json::Value,
        human_render: impl FnOnce() -> String,
    ) -> io::Result<()> {
        let mut stdout = io::stdout().lock();
        if self.json {
            self.write_json_to(&mut stdout, value)
        } else {
            writeln!(stdout, "{}", human_render())?;
            stdout.flush()
        }
    }

    /// Always writes operational diagnostics/warnings to `stderr` so `stdout`
    /// remains 100% pure JSON in `--json` mode and 100% pure JSON-RPC in `mcp` mode.
    pub fn diag(&self, msg: &str) {
        let _ = writeln!(io::stderr().lock(), "{msg}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exit_status_codes_match_contract_values() {
        assert_eq!(ExitStatusCode::Ok.as_i32(), 0);
        assert_eq!(ExitStatusCode::Runtime.as_i32(), 1);
        assert_eq!(ExitStatusCode::Usage.as_i32(), 2);
        assert_eq!(ExitStatusCode::Config.as_i32(), 3);
        assert_eq!(ExitStatusCode::Unavailable.as_i32(), 4);
        assert_eq!(ExitStatusCode::Blocked.as_i32(), 5);
        assert_eq!(ExitStatusCode::SigInt.as_i32(), 130);
        assert_eq!(ExitStatusCode::SigTerm.as_i32(), 143);
    }

    #[test]
    fn output_sink_writes_pure_json() {
        let sink = CliOutputSink::new(true);
        let mut buf = Vec::new();
        sink.write_json_to(&mut buf, &serde_json::json!({"ok": true, "count": 8}))
            .unwrap();
        let parsed: serde_json::Value = serde_json::from_slice(&buf).unwrap();
        assert_eq!(parsed["ok"], true);
        assert_eq!(parsed["count"], 8);
    }
}
