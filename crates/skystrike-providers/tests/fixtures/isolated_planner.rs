// Local, deterministic stand-in for a JSON-lines planner. No network or user input.
use std::io::{Read, Write};
use std::time::Duration;

fn main() {
    let args: Vec<_> = std::env::args().collect();
    assert_eq!(args[1], "exec");
    for flag in [
        "--ignore-user-config",
        "--ephemeral",
        "--json",
        "read-only",
        "mcp_servers={}",
        "shell_tool",
        "unified_exec",
    ] {
        assert!(args.iter().any(|s| s == flag));
    }
    assert_eq!(args.last().unwrap(), "-");
    assert!(std::env::var_os("SKYSTRIKE_STUB_PRIVATE").is_none());
    let pos = args.iter().position(|s| s == "--image").unwrap();
    let image = std::path::Path::new(&args[pos + 1]);
    let model = &args[args.iter().position(|s| s == "--model").unwrap() + 1];
    assert_eq!(model, "test-gpt");
    std::thread::sleep(Duration::from_millis(220));
    let mut text = String::new();
    std::io::stdin().read_to_string(&mut text).unwrap();
    assert_eq!(std::fs::read(image).unwrap(), b"synthetic");
    let prefix = "2026-12-30T00:00:00.000Z TRACE tungstenite::protocol: Received message ";
    eprintln!(
        "{prefix}{}",
        r#"{"type":"response.reasoning_summary_text.delta","delta":"unrelated"}"#
    );
    eprintln!(
        "{prefix}{}",
        r#"{"type":"response.output_text.delta","item_id":"a","delta":"<actions>\n"}"#
    );
    eprintln!(
        "{prefix}{}",
        r#"{"type":"response.output_text.delta","item_id":"a","delta":"curve fit 0 0 1000 1000 300 500 400 200 500 500\n</actions>"}"#
    );
    std::io::stderr().flush().unwrap();
    std::thread::sleep(Duration::from_millis(100));
    if text == "cut" {
        std::process::exit(1)
    }
    assert!(text == "approved" || text == "mismatch");
    let served = if text == "mismatch" {
        "different"
    } else {
        "test-gpt"
    };
    let terminal = r#"{"type":"response.completed","response":{"model":"M","status":"completed","output":[{"type":"message","role":"assistant","phase":"final_answer","status":"completed","content":[{"type":"output_text","text":"<actions>\ncurve fit 0 0 1000 1000 300 500 400 200 500 500\n</actions>"}]}]}}"#;
    eprintln!(
        "{prefix}{}",
        terminal.replace("\"M\"", &format!("\"{served}\""))
    );
    println!(
        "{}",
        r#"{"type":"thread.started","thread_id":"fixture"}
{"type":"turn.started"}
{"type":"item.completed","item":{"id":"a","type":"agent_message","text":"<actions>\ncurve fit 0 0 1000 1000 300 500 400 200 500 500\n</actions>","phase":"final_answer"}}
{"type":"turn.completed","usage":{"input_tokens":1,"output_tokens":1}}"#
    );
}
