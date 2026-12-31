//! Local operator dashboard. No model request, desktop image or prompt text.
use super::operators::{health, ipc};
use serde_json::Value;
use skyproto::pipe::ControlRequest;
use std::io::{self, Write};
fn frame(host: &Value, history: &[u64], notice: &str) -> String {
    let label = |key: &str| {
        host[key]
            .as_str()
            .unwrap_or("—")
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || "_- ".contains(*c))
            .take(30)
            .collect::<String>()
    };
    let number = |key: &str| {
        host[key]
            .as_u64()
            .map_or_else(|| "-".into(), |v| v.to_string())
    };
    let flag = |key: &str| match host[key].as_bool() {
        Some(true) => "yes",
        Some(false) => "no",
        None => "—",
    };
    let ceiling = history.iter().max().copied().unwrap_or(0).max(1);
    let chart: String = history
        .iter()
        .map(|v| {
            ['.', ':', '-', '=', '+', '*', '#', '@']
                [(v.saturating_mul(7) / ceiling).min(7) as usize]
        })
        .collect();
    format!(
        "  SKYSTRIKE     LOCAL OPERATOR                         {}\n\
             ────────────────────────────────────────────────────────────\n\
               Host         {:<15}   PID         {}\n\
               Mode         {:<15}   Permission  {}\n\
               Voice ready  {:<15}   Protected   {}\n\
               Provider     {:<15}   Verified    {}\n\
             ────────────────────────────────────────────────────────────\n\
               Recent turns {:<15}   Actions     {}\n\
               Latency      {} ms    [{}]\n\n\
               P  pause    R  resume    S  stop    Q  detach\n\
               {}\n",
        env!("CARGO_PKG_VERSION"),
        label("health"),
        number("pid"),
        label("mode"),
        label("permission"),
        flag("voice_ready"),
        flag("protected"),
        label("route"),
        flag("model_verified"),
        number("recent_turns"),
        number("recent_actions"),
        number("latency_ms"),
        chart,
        notice
    )
}

struct Screen;
impl Drop for Screen {
    fn drop(&mut self) {
        let _ = write!(io::stdout(), "\x1b[0m\x1b[?25h\x1b[?1049l");
        let _ = io::stdout().flush();
    }
}
#[cfg(windows)]
struct Terminal(*mut std::ffi::c_void, u32);
#[cfg(windows)]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetStdHandle(which: u32) -> *mut std::ffi::c_void;
    fn GetConsoleMode(h: *mut std::ffi::c_void, mode: *mut u32) -> i32;
    fn SetConsoleMode(h: *mut std::ffi::c_void, mode: u32) -> i32;
}
#[cfg(windows)]
impl Terminal {
    fn enter() -> Result<Self, String> {
        let (mut mode, h) = (0, unsafe { GetStdHandle(-11i32 as u32) });
        if unsafe { GetConsoleMode(h, &mut mode) } == 0
            || unsafe { SetConsoleMode(h, mode | 4) } == 0
        {
            return Err("Virtual terminal support is unavailable".into());
        }
        Ok(Self(h, mode))
    }
}
#[cfg(windows)]
impl Drop for Terminal {
    fn drop(&mut self) {
        unsafe {
            SetConsoleMode(self.0, self.1);
        }
    }
}
#[cfg(windows)]
fn key() -> Option<char> {
    unsafe extern "C" {
        fn _kbhit() -> i32;
        fn _getch() -> i32;
    }
    for _ in 0..20 {
        if unsafe { _kbhit() } != 0 {
            let k = unsafe { _getch() };
            if k == 0 || k == 224 {
                unsafe {
                    _getch();
                }
                return None;
            }
            return char::from_u32(k as u32);
        }
        std::thread::sleep(std::time::Duration::from_millis(40));
    }
    None
}
pub fn run(once: bool) -> Result<(), String> {
    if once {
        println!("{}", frame(&health(), &[], "Snapshot"));
        return Ok(());
    }
    #[cfg(windows)]
    let _terminal = Terminal::enter()?;
    let _screen = Screen;
    print!("\x1b[?1049h\x1b[?25l");
    let mut history = Vec::new();
    let mut notice = "";
    let mut bound = None;
    loop {
        let host = health();
        let pid = host["pid"].as_u64();
        if pid != bound || host["protected"] == true {
            history.clear();
            bound = pid;
        }
        if let Some(ms) = host["latency_ms"].as_u64() {
            if history.len() >= 26 {
                history.remove(0);
            }
            history.push(ms);
        }
        print!(
            "\x1b[H\x1b[2J\x1b[38;5;208m{}\x1b[0m",
            frame(&host, &history, notice).replace('\n', "\r\n")
        );
        io::stdout().flush().map_err(|e| e.to_string())?;
        #[cfg(windows)]
        let key = key();
        #[cfg(not(windows))]
        let key = {
            let mut line = String::new();
            if io::stdin().read_line(&mut line).unwrap_or(0) == 0 {
                break;
            }
            line.chars().next()
        };
        let request = match key.map(|c| c.to_ascii_lowercase()) {
            Some('q' | '\u{1b}' | '\u{3}') => break,
            Some('s') => ControlRequest::Stop,
            Some('p') => ControlRequest::Pause,
            Some('r') if host["health"] == "paused" || host["health"] == "stopped" => {
                ControlRequest::Resume
            }
            _ => continue,
        };
        notice = if pid.is_none() || health()["pid"].as_u64() != pid {
            "Host changed"
        } else if matches!(
            ipc(request),
            Ok(skyproto::pipe::ControlResponse::StatusReport { .. })
        ) {
            "Control acknowledged"
        } else {
            "Control unavailable"
        };
    }
    Ok(())
}
#[test]
fn terminal_frame_never_interprets_control_sequences_or_prompts() {
    let h = serde_json::json!({"health":"working","route":"route\u{1b}]8;","mode":"Guide","prompt":"sensitive"});
    let text = frame(&h, &[100, 50, 0], "");
    assert!(
        text.contains("Guide")
            && text.contains("working")
            && !text.contains('\u{1b}')
            && !text.contains("sensitive")
    );
}
