//! Read an answer from the terminal without keys typed before the prompt opened.
//!
//! Clean-room Rust port of Freefall's `safety/terminal.py`.
//!
//! Keys that reached the terminal before a prompt opened (the agent typing
//! while the terminal was in front, or the user typing ahead) wait in the
//! terminal's input buffer. Read as they are, a waiting `y` and Return would
//! answer the next confirmation without the user ever seeing it. Every
//! terminal prompt reads through [`ask_line`], which discards pending input
//! first and fails closed if discarding fails.
//!
//! # Platform Behavior
//!
//! - Non-terminal streams (for example piped stdin) are left untouched so
//!   scripted input continues to work as before.
//! - On Windows, [`StdinTerminal`] clears the console input buffer atomically
//!   via `FlushConsoleInputBuffer` on the stdin handle (since `std::io::stdin`
//!   reads the Win32 handle directly rather than `msvcrt`'s CRT buffer).
//! - On Unix, [`StdinTerminal`] calls `tcflush(fd, TCIFLUSH)`.
//! - Any failure or unsupported platform returns an [`io::Error`] so callers
//!   refuse the confirmation instead of reading stale keystrokes.
//!
//! [`drain_console`] and [`ConsoleInput`] preserve the exact bounded-drain
//! semantics of `terminal.py`'s `msvcrt.kbhit()` / `getwch()` loop, capped at
//! [`MAX_DRAIN`] keys so a held repeating key can never spin forever.

use std::io::{self, BufRead, IsTerminal, Write};

/// Maximum number of waiting console keys [`drain_console`] will discard before
/// failing closed. Matches `_MAX_DRAIN` in Freefall's `safety/terminal.py`.
pub const MAX_DRAIN: usize = 65_536;

/// Error message returned when console input keeps arriving past [`MAX_DRAIN`].
pub const CONSOLE_DRAIN_OVERFLOW_MSG: &str = "console input kept arriving while discarding it";

/// A stream whose typeahead buffer may be discarded before prompting.
pub trait TerminalStream {
    /// Returns `true` when this stream is attached to an interactive terminal.
    fn is_terminal(&self) -> bool;

    /// Discards all unread input currently waiting in the terminal buffer.
    ///
    /// Called only when [`TerminalStream::is_terminal`] returns `true`.
    fn flush_typeahead(&mut self) -> io::Result<()>;
}

/// Abstract character-level console input matching `msvcrt.kbhit()` / `getwch()`.
pub trait ConsoleInput {
    /// Returns `true` if at least one key is waiting to be read.
    fn key_waiting(&mut self) -> bool;

    /// Reads and discards the next waiting UTF-16 code unit from the console.
    fn read_key(&mut self) -> u16;
}

/// Adapter exposing any [`ConsoleInput`] as a [`TerminalStream`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConsoleTerminal<C> {
    pub console: C,
    pub is_tty: bool,
}

impl<C> ConsoleTerminal<C> {
    /// Wraps a [`ConsoleInput`] backend with an explicit TTY flag.
    pub fn new(console: C, is_tty: bool) -> Self {
        Self { console, is_tty }
    }
}

impl<C: ConsoleInput> TerminalStream for ConsoleTerminal<C> {
    fn is_terminal(&self) -> bool {
        self.is_tty
    }

    fn flush_typeahead(&mut self) -> io::Result<()> {
        drain_console(&mut self.console).map(|_| ())
    }
}

/// Interactive standard input stream using the OS terminal flush API.
#[derive(Debug, Clone, Copy, Default)]
pub struct StdinTerminal;

impl TerminalStream for StdinTerminal {
    fn is_terminal(&self) -> bool {
        io::stdin().is_terminal()
    }

    fn flush_typeahead(&mut self) -> io::Result<()> {
        flush_stdin_terminal()
    }
}

/// Drains waiting keys from `console`, stopping after [`MAX_DRAIN`] iterations.
///
/// Returns the number of discarded keys when the buffer empties before the cap.
/// Returns an [`io::Error`] with [`CONSOLE_DRAIN_OVERFLOW_MSG`] if input is
/// still arriving (or after draining exactly [`MAX_DRAIN`] keys without
/// observing an empty buffer), matching Freefall's `for _ in range(_MAX_DRAIN)`
/// loop exactly.
pub fn drain_console(console: &mut impl ConsoleInput) -> io::Result<usize> {
    for count in 0..MAX_DRAIN {
        if !console.key_waiting() {
            return Ok(count);
        }
        let _ = console.read_key();
    }
    Err(io::Error::other(CONSOLE_DRAIN_OVERFLOW_MSG))
}

/// Discards keys waiting in standard input's terminal buffer.
///
/// Does nothing when stdin is not a terminal (piped input is read as before).
/// Returns an error when flushing fails so callers can refuse instead of
/// reading keys that may have been typed before the prompt.
pub fn discard_typeahead() -> io::Result<()> {
    let mut stdin = StdinTerminal;
    discard_typeahead_from(&mut stdin)
}

/// Discards keys waiting in `stream`'s terminal buffer.
///
/// Does nothing when `stream` is not a terminal. Propagates any flush error so
/// the caller fails closed.
pub fn discard_typeahead_from(stream: &mut impl TerminalStream) -> io::Result<()> {
    if !stream.is_terminal() {
        return Ok(());
    }
    stream.flush_typeahead()
}

/// Discards keys waiting in an optional `stream`.
///
/// `None` (no stream attached) and non-terminal streams are no-ops.
pub fn discard_typeahead_opt<S: TerminalStream>(stream: Option<&mut S>) -> io::Result<()> {
    match stream {
        Some(stream) => discard_typeahead_from(stream),
        None => Ok(()),
    }
}

/// Prompts on stdout and reads a single line from stdin, never reading keys
/// typed before the prompt opened.
///
/// A failed flush returns an error immediately without writing the prompt or
/// reading an answer. Trailing `\n` or `\r\n` is stripped, and EOF with zero
/// bytes read returns [`io::ErrorKind::UnexpectedEof`].
pub fn ask_line(prompt: &str) -> io::Result<String> {
    discard_typeahead()?;
    let mut stdout = io::stdout().lock();
    let mut stdin = io::stdin().lock();
    write_prompt_and_read_line(prompt, &mut stdin, &mut stdout)
}

/// Injectable version of [`ask_line`] for testing and custom terminal I/O.
///
/// Always calls [`discard_typeahead_from`] before writing `prompt` or reading
/// from `reader`. If discarding fails, neither `writer` nor `reader` is
/// touched.
pub fn ask_line_with<S, R, W>(
    prompt: &str,
    stream: &mut S,
    reader: &mut R,
    writer: &mut W,
) -> io::Result<String>
where
    S: TerminalStream,
    R: BufRead,
    W: Write,
{
    discard_typeahead_from(stream)?;
    write_prompt_and_read_line(prompt, reader, writer)
}

fn write_prompt_and_read_line<R: BufRead, W: Write>(
    prompt: &str,
    reader: &mut R,
    writer: &mut W,
) -> io::Result<String> {
    if !prompt.is_empty() {
        writer.write_all(prompt.as_bytes())?;
    }
    writer.flush()?;

    let mut line = String::new();
    let bytes = reader.read_line(&mut line)?;
    if bytes == 0 {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "EOF when reading a line",
        ));
    }
    strip_line_ending(&mut line);
    Ok(line)
}

fn strip_line_ending(line: &mut String) {
    if line.ends_with('\n') {
        line.pop();
        if line.ends_with('\r') {
            line.pop();
        }
    }
}

#[cfg(windows)]
fn flush_stdin_terminal() -> io::Result<()> {
    use std::ffi::c_void;
    use std::os::windows::io::AsRawHandle;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn FlushConsoleInputBuffer(h_console_input: *mut c_void) -> i32;
    }

    let handle = io::stdin().as_raw_handle();
    if handle.is_null() || handle.addr() == usize::MAX {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "standard input handle is invalid",
        ));
    }

    // SAFETY: `handle` is the live console input handle owned by
    // `std::io::stdin()`, already checked to be a terminal and non-invalid.
    let ok = unsafe { FlushConsoleInputBuffer(handle.cast()) };
    if ok == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

#[cfg(unix)]
fn flush_stdin_terminal() -> io::Result<()> {
    #[cfg(any(
        target_os = "linux",
        target_os = "android",
        target_os = "solaris",
        target_os = "illumos",
        target_os = "aix",
        target_os = "emscripten",
    ))]
    const TCIFLUSH: i32 = 0;

    #[cfg(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "tvos",
        target_os = "watchos",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "netbsd",
        target_os = "dragonfly",
    ))]
    const TCIFLUSH: i32 = 1;

    #[cfg(any(
        target_os = "linux",
        target_os = "android",
        target_os = "solaris",
        target_os = "illumos",
        target_os = "aix",
        target_os = "emscripten",
        target_os = "macos",
        target_os = "ios",
        target_os = "tvos",
        target_os = "watchos",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "netbsd",
        target_os = "dragonfly",
    ))]
    {
        use std::os::fd::AsRawFd;

        unsafe extern "C" {
            fn tcflush(fd: i32, queue_selector: i32) -> i32;
        }

        let fd = io::stdin().as_raw_fd();
        // SAFETY: `fd` is the live file descriptor owned by `std::io::stdin()`,
        // already checked to be a terminal.
        let rc = unsafe { tcflush(fd, TCIFLUSH) };
        if rc != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }

    #[cfg(not(any(
        target_os = "linux",
        target_os = "android",
        target_os = "solaris",
        target_os = "illumos",
        target_os = "aix",
        target_os = "emscripten",
        target_os = "macos",
        target_os = "ios",
        target_os = "tvos",
        target_os = "watchos",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "netbsd",
        target_os = "dragonfly",
    )))]
    {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "tcflush TCIFLUSH is not defined for this target OS",
        ))
    }
}

#[cfg(not(any(windows, unix)))]
fn flush_stdin_terminal() -> io::Result<()> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "terminal typeahead flush is not supported on this platform",
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;
    use std::io::Cursor;

    struct FakeConsole {
        keys: Option<VecDeque<u16>>,
        reads: usize,
    }

    impl FakeConsole {
        fn with_text(text: &str) -> Self {
            Self {
                keys: Some(text.encode_utf16().collect()),
                reads: 0,
            }
        }

        fn with_count(count: usize) -> Self {
            Self {
                keys: Some(VecDeque::from(vec![b'y' as u16; count])),
                reads: 0,
            }
        }

        fn endless() -> Self {
            Self {
                keys: None,
                reads: 0,
            }
        }
    }

    impl ConsoleInput for FakeConsole {
        fn key_waiting(&mut self) -> bool {
            match &self.keys {
                Some(queue) => !queue.is_empty(),
                None => true,
            }
        }

        fn read_key(&mut self) -> u16 {
            self.reads += 1;
            match &mut self.keys {
                Some(queue) => queue.pop_front().expect("key_waiting returned true"),
                None => b'y' as u16,
            }
        }
    }

    struct FakeStream {
        is_tty: bool,
        flush_calls: usize,
        fail_with: Option<(io::ErrorKind, &'static str)>,
        pending: VecDeque<u8>,
        after_prompt: Vec<u8>,
    }

    impl FakeStream {
        fn pipe(input: &[u8]) -> Self {
            Self {
                is_tty: false,
                flush_calls: 0,
                fail_with: None,
                pending: input.iter().copied().collect(),
                after_prompt: Vec::new(),
            }
        }

        fn tty(before: &[u8], after: &[u8]) -> Self {
            Self {
                is_tty: true,
                flush_calls: 0,
                fail_with: None,
                pending: before.iter().copied().collect(),
                after_prompt: after.to_vec(),
            }
        }

        fn failing_tty(kind: io::ErrorKind, message: &'static str) -> Self {
            Self {
                is_tty: true,
                flush_calls: 0,
                fail_with: Some((kind, message)),
                pending: VecDeque::from(b"y\n".to_vec()),
                after_prompt: Vec::new(),
            }
        }
    }

    impl TerminalStream for FakeStream {
        fn is_terminal(&self) -> bool {
            self.is_tty
        }

        fn flush_typeahead(&mut self) -> io::Result<()> {
            self.flush_calls += 1;
            if let Some((kind, msg)) = self.fail_with {
                return Err(io::Error::new(kind, msg));
            }
            self.pending.clear();
            self.pending.extend(self.after_prompt.iter().copied());
            Ok(())
        }
    }

    struct FailingWriter {
        fail_on_write: bool,
        flushed: bool,
        bytes: Vec<u8>,
    }

    impl FailingWriter {
        fn new(fail_on_write: bool) -> Self {
            Self {
                fail_on_write,
                flushed: false,
                bytes: Vec::new(),
            }
        }
    }

    impl Write for FailingWriter {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            if self.fail_on_write {
                return Err(io::Error::new(io::ErrorKind::BrokenPipe, "broken pipe"));
            }
            self.bytes.extend_from_slice(buf);
            Ok(buf.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            self.flushed = true;
            if !self.fail_on_write {
                return Err(io::Error::new(io::ErrorKind::BrokenPipe, "flush failed"));
            }
            Ok(())
        }
    }

    struct RecordingWriter {
        bytes: Vec<u8>,
        flush_calls: usize,
    }

    impl RecordingWriter {
        fn new() -> Self {
            Self {
                bytes: Vec::new(),
                flush_calls: 0,
            }
        }
    }

    impl Write for RecordingWriter {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.bytes.extend_from_slice(buf);
            Ok(buf.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            self.flush_calls += 1;
            Ok(())
        }
    }

    #[test]
    fn max_drain_matches_reference() {
        assert_eq!(MAX_DRAIN, 65_536);
    }

    #[test]
    fn drain_console_empty_reads_nothing() {
        let mut console = FakeConsole::with_text("");
        let drained = drain_console(&mut console).expect("empty console drains");
        assert_eq!(drained, 0);
        assert_eq!(console.reads, 0);
    }

    #[test]
    fn drain_console_drains_waiting_keys() {
        let mut console = FakeConsole::with_text("y\r");
        let drained = drain_console(&mut console).expect("waiting keys drain");
        assert_eq!(drained, 2);
        assert_eq!(console.reads, 2);
        assert_eq!(console.keys.as_ref().map(VecDeque::len), Some(0));
    }

    #[test]
    fn drain_console_allows_just_under_limit() {
        let mut console = FakeConsole::with_count(MAX_DRAIN - 1);
        let drained = drain_console(&mut console).expect("just under cap succeeds");
        assert_eq!(drained, MAX_DRAIN - 1);
        assert_eq!(console.reads, MAX_DRAIN - 1);
    }

    #[test]
    fn drain_console_rejects_at_limit() {
        let mut console = FakeConsole::with_count(MAX_DRAIN);
        let err = drain_console(&mut console).expect_err("hitting cap must fail");
        assert_eq!(err.kind(), io::ErrorKind::Other);
        assert_eq!(err.to_string(), CONSOLE_DRAIN_OVERFLOW_MSG);
        assert_eq!(console.reads, MAX_DRAIN);
    }

    #[test]
    fn drain_console_rejects_endless_keys() {
        let mut console = FakeConsole::endless();
        let err = drain_console(&mut console).expect_err("endless keys must fail");
        assert_eq!(err.kind(), io::ErrorKind::Other);
        assert_eq!(err.to_string(), CONSOLE_DRAIN_OVERFLOW_MSG);
        assert_eq!(console.reads, MAX_DRAIN);
    }

    #[test]
    fn discard_typeahead_from_skips_non_terminal() {
        let mut stream = FakeStream::pipe(b"y\n");
        discard_typeahead_from(&mut stream).expect("pipe is untouched");
        assert_eq!(stream.flush_calls, 0);
        assert_eq!(stream.pending.make_contiguous(), b"y\n");
    }

    #[test]
    fn discard_typeahead_from_flushes_terminal() {
        let mut stream = FakeStream::tty(b"y\n", b"");
        discard_typeahead_from(&mut stream).expect("tty flushes");
        assert_eq!(stream.flush_calls, 1);
        assert!(stream.pending.is_empty());
    }

    #[test]
    fn discard_typeahead_from_propagates_flush_error() {
        let mut stream = FakeStream::failing_tty(io::ErrorKind::Other, "Input/output error");
        let err = discard_typeahead_from(&mut stream).expect_err("flush error must propagate");
        assert_eq!(stream.flush_calls, 1);
        assert_eq!(err.kind(), io::ErrorKind::Other);
        assert_eq!(err.to_string(), "Input/output error");
    }

    #[test]
    fn discard_typeahead_opt_handles_none_and_some() {
        discard_typeahead_opt::<FakeStream>(None).expect("None is a no-op");

        let mut tty = FakeStream::tty(b"y\n", b"");
        discard_typeahead_opt(Some(&mut tty)).expect("Some(tty) flushes");
        assert_eq!(tty.flush_calls, 1);
        assert!(tty.pending.is_empty());
    }

    #[test]
    fn console_terminal_skips_non_tty_and_drains_tty() {
        let mut non_tty = ConsoleTerminal::new(FakeConsole::with_text("y\r"), false);
        discard_typeahead_from(&mut non_tty).expect("non-tty skipped");
        assert_eq!(non_tty.console.reads, 0);

        let mut tty = ConsoleTerminal::new(FakeConsole::with_text("y\r"), true);
        discard_typeahead_from(&mut tty).expect("tty drained");
        assert_eq!(tty.console.reads, 2);
        assert_eq!(tty.console.keys.as_ref().map(VecDeque::len), Some(0));
    }

    #[test]
    fn ask_line_with_piped_input_does_not_flush_and_strips_lf_and_crlf() {
        let mut pipe = FakeStream::pipe(b"");
        let mut out = RecordingWriter::new();
        let mut reader = Cursor::new(b"y\n".to_vec());
        let answer = ask_line_with("[y/N] ", &mut pipe, &mut reader, &mut out).expect("reads LF");
        assert_eq!(answer, "y");
        assert_eq!(pipe.flush_calls, 0);
        assert_eq!(out.bytes, b"[y/N] ");
        assert_eq!(out.flush_calls, 1);

        let mut reader_crlf = Cursor::new(b"yes\r\n".to_vec());
        let answer_crlf =
            ask_line_with("[y/N] ", &mut pipe, &mut reader_crlf, &mut out).expect("reads CRLF");
        assert_eq!(answer_crlf, "yes");
        assert_eq!(pipe.flush_calls, 0);
    }

    #[test]
    fn ask_line_with_empty_line_returns_empty_string_not_eof() {
        let mut pipe = FakeStream::pipe(b"");
        let mut out = RecordingWriter::new();
        let mut reader = Cursor::new(b"\n".to_vec());
        let answer = ask_line_with("> ", &mut pipe, &mut reader, &mut out).expect("blank line");
        assert_eq!(answer, "");

        let mut reader_crlf = Cursor::new(b"\r\n".to_vec());
        let answer_crlf =
            ask_line_with("> ", &mut pipe, &mut reader_crlf, &mut out).expect("blank CRLF");
        assert_eq!(answer_crlf, "");
    }

    #[test]
    fn ask_line_with_eof_returns_unexpected_eof() {
        let mut pipe = FakeStream::pipe(b"");
        let mut out = RecordingWriter::new();
        let mut reader = Cursor::new(Vec::<u8>::new());
        let err =
            ask_line_with("[y/N] ", &mut pipe, &mut reader, &mut out).expect_err("EOF must error");
        assert_eq!(err.kind(), io::ErrorKind::UnexpectedEof);
    }

    #[test]
    fn ask_line_with_eof_without_trailing_newline_returns_text() {
        let mut pipe = FakeStream::pipe(b"");
        let mut out = RecordingWriter::new();
        let mut reader = Cursor::new(b"no".to_vec());
        let answer = ask_line_with("> ", &mut pipe, &mut reader, &mut out).expect("partial EOF");
        assert_eq!(answer, "no");
    }

    #[test]
    fn ask_line_with_drops_typeahead_before_prompt_and_reads_fresh_reply() {
        // Stale "y\n" was waiting before the prompt opened; only the fresh
        // "n\n" typed after the prompt may be read.
        let mut stream = FakeStream::tty(b"y\n", b"n\n");
        let mut out = RecordingWriter::new();

        discard_typeahead_from(&mut stream).expect("flush drops stale y");
        assert_eq!(stream.flush_calls, 1);
        assert_eq!(stream.pending.make_contiguous(), b"n\n");

        // Verify ask_line_with runs flush, writes prompt, flushes writer, and reads fresh bytes.
        let mut tty = FakeStream::tty(b"y\n", b"");
        let mut fresh_reader = Cursor::new(b"n\n".to_vec());
        let answer =
            ask_line_with("[y/N] ", &mut tty, &mut fresh_reader, &mut out).expect("reads reply");
        assert_eq!(answer, "n");
        assert_eq!(tty.flush_calls, 1);
        assert!(tty.pending.is_empty());
        assert_eq!(out.bytes, b"[y/N] ");
        assert_eq!(out.flush_calls, 1);
    }

    #[test]
    fn ask_line_with_flush_failure_never_writes_prompt_or_reads_answer() {
        let mut stream = FakeStream::failing_tty(io::ErrorKind::Other, "Input/output error");
        let mut out = RecordingWriter::new();
        let mut reader = Cursor::new(b"y\n".to_vec());

        let err = ask_line_with("[y/N] ", &mut stream, &mut reader, &mut out)
            .expect_err("failed flush must refuse");
        assert_eq!(err.kind(), io::ErrorKind::Other);
        assert_eq!(err.to_string(), "Input/output error");
        assert_eq!(stream.flush_calls, 1);
        assert!(out.bytes.is_empty());
        assert_eq!(out.flush_calls, 0);
        assert_eq!(reader.position(), 0);
    }

    #[test]
    fn ask_line_with_endless_windows_console_never_returns_answer() {
        let mut tty = ConsoleTerminal::new(FakeConsole::endless(), true);
        let mut out = RecordingWriter::new();
        let mut reader = Cursor::new(b"y\n".to_vec());

        let err = ask_line_with("[y/N] ", &mut tty, &mut reader, &mut out)
            .expect_err("endless console must refuse");
        assert_eq!(err.to_string(), CONSOLE_DRAIN_OVERFLOW_MSG);
        assert_eq!(tty.console.reads, MAX_DRAIN);
        assert!(out.bytes.is_empty());
        assert_eq!(reader.position(), 0);
    }

    #[test]
    fn ask_line_with_propagates_writer_failure() {
        let mut pipe = FakeStream::pipe(b"");
        let mut reader = Cursor::new(b"y\n".to_vec());

        let mut fail_write = FailingWriter::new(true);
        let err = ask_line_with("> ", &mut pipe, &mut reader, &mut fail_write)
            .expect_err("write error propagates");
        assert_eq!(err.kind(), io::ErrorKind::BrokenPipe);
        assert_eq!(reader.position(), 0);

        let mut fail_flush = FailingWriter::new(false);
        let err = ask_line_with("> ", &mut pipe, &mut reader, &mut fail_flush)
            .expect_err("flush error propagates");
        assert_eq!(err.kind(), io::ErrorKind::BrokenPipe);
        assert!(fail_flush.flushed);
        assert_eq!(reader.position(), 0);
    }

    #[test]
    fn ask_line_with_empty_prompt_still_flushes_and_reads() {
        let mut pipe = FakeStream::pipe(b"");
        let mut out = RecordingWriter::new();
        let mut reader = Cursor::new(b"ok\n".to_vec());
        let answer = ask_line_with("", &mut pipe, &mut reader, &mut out).expect("empty prompt");
        assert_eq!(answer, "ok");
        assert!(out.bytes.is_empty());
        assert_eq!(out.flush_calls, 1);
    }
}
