//! Single non-blocking-safe read from a child process pipe.
//!
//! Pure-Rust clean-room rewrite of Freefall's `PipeRead.swift`.
//!
//! In Freefall (macOS/Swift), `FileHandle.availableData` raised an uncaught
//! Objective-C `NSFileHandleOperationException` when `read(2)` failed with
//! `EAGAIN` on a non-blocking pipe (issue #591), while
//! `FileHandle.read(upToCount:)` blocked until the entire count or EOF arrived,
//! starving streaming output such as a login URL printed by a still-running
//! child process.
//!
//! [`PipeRead`] performs exactly one [`Read::read`] call and classifies the
//! outcome without panicking or blocking for more bytes:
//! - [`PipeRead::Data`] — bytes returned by the single read call.
//! - [`PipeRead::NotYet`] — retryable condition ([`ErrorKind::WouldBlock`] or
//!   [`ErrorKind::Interrupted`], corresponding to POSIX `EAGAIN`, `EWOULDBLOCK`,
//!   and `EINTR`).
//! - [`PipeRead::End`] — end of stream (`Ok(0)`) or any non-retryable I/O error.
//!
//! Unlike the original Swift helper, this module stays strictly safe and
//! cross-platform (no `unsafe`, no raw POSIX `fd` or `poll(2)`): readers are
//! generic `R: Read + ?Sized`, and [`PipeRead::wait`] retries after a bounded
//! [`WAIT_POLL_INTERVAL`] sleep when a reader reports [`PipeRead::NotYet`].

use std::io::{self, ErrorKind, Read};
use std::thread;
use std::time::Duration;

/// Default maximum number of bytes requested per pipe read (64 KiB).
pub const CHUNK_SIZE: usize = 64 * 1024;

/// Default sleep interval between retry attempts in [`PipeRead::wait`] when a
/// reader reports [`PipeRead::NotYet`].
pub const WAIT_POLL_INTERVAL: Duration = Duration::from_millis(10);

/// Outcome of a single pipe read attempt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PipeRead {
    /// Bytes the child wrote.
    Data(Vec<u8>),
    /// Nothing to read right now (`WouldBlock` or `Interrupted`): ask again later.
    NotYet,
    /// The end of the output, or a read error that waiting will not clear.
    End,
}

impl PipeRead {
    /// Default maximum number of bytes requested per pipe read (64 KiB).
    pub const CHUNK_SIZE: usize = CHUNK_SIZE;

    /// Default sleep interval between retry attempts in [`Self::wait`].
    pub const WAIT_POLL_INTERVAL: Duration = WAIT_POLL_INTERVAL;

    /// Returns `true` if `err` represents a transient condition where retrying
    /// later may succeed (`WouldBlock` or `Interrupted`).
    #[inline]
    pub fn is_retryable_error(err: &io::Error) -> bool {
        matches!(err.kind(), ErrorKind::WouldBlock | ErrorKind::Interrupted)
    }

    /// Maps an I/O read error to [`Self::NotYet`] if retryable, or [`Self::End`]
    /// otherwise.
    #[inline]
    pub fn classify_error(err: &io::Error) -> Self {
        if Self::is_retryable_error(err) {
            Self::NotYet
        } else {
            Self::End
        }
    }

    /// Performs a single read of up to [`Self::CHUNK_SIZE`] bytes from `reader`.
    pub fn next<R: Read + ?Sized>(reader: &mut R) -> Self {
        Self::next_max(reader, Self::CHUNK_SIZE)
    }

    /// Performs a single read of up to `max` bytes from `reader`.
    ///
    /// Returns [`Self::NotYet`] without calling `reader.read` when `max == 0`.
    /// Never loops to fill `max`: if the child writes a partial chunk and keeps
    /// running, those bytes are returned immediately.
    pub fn next_max<R: Read + ?Sized>(reader: &mut R, max: usize) -> Self {
        if max == 0 {
            return Self::NotYet;
        }
        let mut buf = vec![0u8; max];
        match reader.read(&mut buf) {
            Ok(0) => Self::End,
            Ok(n) => {
                buf.truncate(n);
                Self::Data(buf)
            }
            Err(err) => Self::classify_error(&err),
        }
    }

    /// For event/readability handlers: returns bytes from a single read of up to
    /// [`Self::CHUNK_SIZE`] bytes, or an empty `Vec` on [`Self::NotYet`] or
    /// [`Self::End`].
    pub fn available<R: Read + ?Sized>(reader: &mut R) -> Vec<u8> {
        Self::available_max(reader, Self::CHUNK_SIZE)
    }

    /// Like [`Self::available`], capped at `max` bytes.
    pub fn available_max<R: Read + ?Sized>(reader: &mut R, max: usize) -> Vec<u8> {
        match Self::next_max(reader, max) {
            Self::Data(data) => data,
            Self::NotYet | Self::End => Vec::new(),
        }
    }

    /// For a dedicated reading loop: returns the next chunk of up to
    /// [`Self::CHUNK_SIZE`] bytes, sleeping [`Self::WAIT_POLL_INTERVAL`] between
    /// retryable [`Self::NotYet`] results, and returning `None` at [`Self::End`].
    pub fn wait<R: Read + ?Sized>(reader: &mut R) -> Option<Vec<u8>> {
        Self::wait_max(reader, Self::CHUNK_SIZE)
    }

    /// Like [`Self::wait`], capped at `max` bytes.
    ///
    /// Returns `None` immediately when `max == 0` instead of looping forever.
    pub fn wait_max<R: Read + ?Sized>(reader: &mut R, max: usize) -> Option<Vec<u8>> {
        Self::wait_with_interval(reader, max, Self::WAIT_POLL_INTERVAL)
    }

    /// Like [`Self::wait_max`], using `poll_interval` between retryable
    /// [`Self::NotYet`] attempts.
    ///
    /// Returns `None` immediately when `max == 0` instead of looping forever.
    pub fn wait_with_interval<R: Read + ?Sized>(
        reader: &mut R,
        max: usize,
        poll_interval: Duration,
    ) -> Option<Vec<u8>> {
        if max == 0 {
            return None;
        }
        loop {
            match Self::next_max(reader, max) {
                Self::Data(data) => return Some(data),
                Self::End => return None,
                Self::NotYet => {
                    if !poll_interval.is_zero() {
                        thread::sleep(poll_interval);
                    }
                }
            }
        }
    }

    /// Returns `true` if this outcome carries data bytes.
    #[inline]
    pub fn is_data(&self) -> bool {
        matches!(self, Self::Data(_))
    }

    /// Returns `true` if this outcome is [`Self::NotYet`].
    #[inline]
    pub fn is_not_yet(&self) -> bool {
        matches!(self, Self::NotYet)
    }

    /// Returns `true` if this outcome is [`Self::End`].
    #[inline]
    pub fn is_end(&self) -> bool {
        matches!(self, Self::End)
    }

    /// Extracts the owned byte buffer if this outcome is [`Self::Data`].
    #[inline]
    pub fn into_data(self) -> Option<Vec<u8>> {
        match self {
            Self::Data(data) => Some(data),
            Self::NotYet | Self::End => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;
    use std::io::Write;

    enum Step {
        Bytes(&'static [u8]),
        Err(ErrorKind),
        Eof,
    }

    struct ScriptedReader {
        steps: VecDeque<Step>,
        calls: usize,
    }

    impl ScriptedReader {
        fn new(steps: impl IntoIterator<Item = Step>) -> Self {
            Self {
                steps: steps.into_iter().collect(),
                calls: 0,
            }
        }
    }

    impl Read for ScriptedReader {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            self.calls += 1;
            match self.steps.pop_front() {
                None | Some(Step::Eof) => Ok(0),
                Some(Step::Err(kind)) => Err(io::Error::new(kind, "scripted error")),
                Some(Step::Bytes(bytes)) => {
                    let n = bytes.len().min(buf.len());
                    buf[..n].copy_from_slice(&bytes[..n]);
                    if n < bytes.len() {
                        self.steps.push_front(Step::Bytes(&bytes[n..]));
                    }
                    Ok(n)
                }
            }
        }
    }

    #[test]
    fn data_then_end() {
        let (mut reader, mut writer) = io::pipe().expect("create pipe");
        writer.write_all(b"hello").expect("write hello");
        drop(writer);

        assert_eq!(
            PipeRead::next(&mut reader),
            PipeRead::Data(b"hello".to_vec())
        );
        assert_eq!(PipeRead::next(&mut reader), PipeRead::End);
        assert!(PipeRead::available(&mut reader).is_empty());
    }

    #[test]
    fn would_block_and_interrupted_are_not_yet() {
        let mut reader = ScriptedReader::new([
            Step::Err(ErrorKind::WouldBlock),
            Step::Err(ErrorKind::WouldBlock),
            Step::Err(ErrorKind::Interrupted),
            Step::Bytes(b"a"),
            Step::Eof,
        ]);

        assert_eq!(PipeRead::next(&mut reader), PipeRead::NotYet);
        assert!(PipeRead::available(&mut reader).is_empty());
        assert_eq!(PipeRead::next(&mut reader), PipeRead::NotYet);
        assert_eq!(PipeRead::next(&mut reader), PipeRead::Data(b"a".to_vec()));
        assert_eq!(PipeRead::next(&mut reader), PipeRead::End);
    }

    #[test]
    fn non_retryable_errors_end() {
        let fatal_kinds = [
            ErrorKind::BrokenPipe,
            ErrorKind::InvalidInput,
            ErrorKind::UnexpectedEof,
            ErrorKind::ConnectionReset,
            ErrorKind::PermissionDenied,
            ErrorKind::Other,
        ];

        for kind in fatal_kinds {
            let err = io::Error::new(kind, "fatal");
            assert!(!PipeRead::is_retryable_error(&err));
            assert_eq!(PipeRead::classify_error(&err), PipeRead::End);

            let mut reader = ScriptedReader::new([Step::Err(kind)]);
            assert_eq!(PipeRead::next(&mut reader), PipeRead::End);

            let mut reader = ScriptedReader::new([Step::Err(kind)]);
            assert!(PipeRead::available(&mut reader).is_empty());
        }
    }

    #[test]
    fn one_read_does_not_wait_for_more_while_writer_runs() {
        let (mut reader, mut writer) = io::pipe().expect("create pipe");
        writer.write_all(b"link\n").expect("write link");
        writer.flush().expect("flush link");

        assert_eq!(
            PipeRead::next(&mut reader),
            PipeRead::Data(b"link\n".to_vec())
        );
        drop(writer);
    }

    #[test]
    fn reads_are_capped_at_max() {
        let (mut reader, mut writer) = io::pipe().expect("create pipe");
        writer.write_all(b"abcdef").expect("write abcdef");
        drop(writer);

        assert_eq!(
            PipeRead::next_max(&mut reader, 4),
            PipeRead::Data(b"abcd".to_vec())
        );
        assert_eq!(
            PipeRead::next_max(&mut reader, 4),
            PipeRead::Data(b"ef".to_vec())
        );
        assert_eq!(PipeRead::next_max(&mut reader, 4), PipeRead::End);
    }

    #[test]
    fn partial_read_returns_available_bytes_immediately() {
        let mut reader = ScriptedReader::new([Step::Bytes(b"hi"), Step::Bytes(b"there")]);
        assert_eq!(
            PipeRead::next_max(&mut reader, 1024),
            PipeRead::Data(b"hi".to_vec())
        );
        assert_eq!(reader.calls, 1);
        assert_eq!(
            PipeRead::next_max(&mut reader, 1024),
            PipeRead::Data(b"there".to_vec())
        );
        assert_eq!(reader.calls, 2);
    }

    #[test]
    fn zero_max_is_not_yet_and_wait_returns_none() {
        let mut reader = ScriptedReader::new([Step::Bytes(b"ignored")]);
        assert_eq!(PipeRead::next_max(&mut reader, 0), PipeRead::NotYet);
        assert!(PipeRead::available_max(&mut reader, 0).is_empty());
        assert_eq!(PipeRead::wait_max(&mut reader, 0), None);
        assert_eq!(reader.calls, 0);
    }

    #[test]
    fn chunk_size_is_64_kib() {
        assert_eq!(CHUNK_SIZE, 64 * 1024);
        assert_eq!(PipeRead::CHUNK_SIZE, CHUNK_SIZE);

        let payload = vec![b'x'; CHUNK_SIZE + 123];
        let mut slice = payload.as_slice();
        let first = PipeRead::next(&mut slice);
        let second = PipeRead::next(&mut slice);
        let third = PipeRead::next(&mut slice);

        assert_eq!(first.into_data().map(|d| d.len()), Some(CHUNK_SIZE));
        assert_eq!(second.into_data().map(|d| d.len()), Some(123));
        assert_eq!(third, PipeRead::End);
    }

    #[test]
    fn wait_loop_retries_through_not_yet_until_end() {
        let mut reader = ScriptedReader::new([
            Step::Err(ErrorKind::WouldBlock),
            Step::Bytes(b"part1-"),
            Step::Err(ErrorKind::Interrupted),
            Step::Err(ErrorKind::WouldBlock),
            Step::Bytes(b"part2-end"),
            Step::Eof,
        ]);

        let mut all = Vec::new();
        while let Some(chunk) = PipeRead::wait_with_interval(&mut reader, 6, Duration::ZERO) {
            all.extend_from_slice(&chunk);
        }
        assert_eq!(all, b"part1-part2-end");
    }

    #[test]
    fn wait_stops_on_fatal_error() {
        let mut reader = ScriptedReader::new([
            Step::Err(ErrorKind::WouldBlock),
            Step::Bytes(b"ok"),
            Step::Err(ErrorKind::BrokenPipe),
            Step::Bytes(b"unreachable"),
        ]);

        assert_eq!(
            PipeRead::wait_with_interval(&mut reader, 16, Duration::ZERO),
            Some(b"ok".to_vec())
        );
        assert_eq!(
            PipeRead::wait_with_interval(&mut reader, 16, Duration::ZERO),
            None
        );
    }

    #[test]
    fn wait_reads_all_chunks_from_background_pipe_writer() {
        let (mut reader, mut writer) = io::pipe().expect("create pipe");
        let handle = thread::spawn(move || {
            for i in 0..5 {
                thread::sleep(Duration::from_millis(10));
                writeln!(writer, "line {i}").expect("write line");
            }
        });

        let mut all = Vec::new();
        while let Some(chunk) = PipeRead::wait(&mut reader) {
            all.extend_from_slice(&chunk);
        }
        handle.join().expect("writer thread join");

        let expected: String = (0..5).map(|i| format!("line {i}\n")).collect();
        assert_eq!(String::from_utf8(all).expect("utf8"), expected);
    }

    #[test]
    fn helper_predicates_and_into_data() {
        let data = PipeRead::Data(b"xyz".to_vec());
        assert!(data.is_data());
        assert!(!data.is_not_yet());
        assert!(!data.is_end());
        assert_eq!(data.into_data(), Some(b"xyz".to_vec()));

        let not_yet = PipeRead::NotYet;
        assert!(!not_yet.is_data());
        assert!(not_yet.is_not_yet());
        assert!(!not_yet.is_end());
        assert_eq!(not_yet.into_data(), None);

        let end = PipeRead::End;
        assert!(!end.is_data());
        assert!(!end.is_not_yet());
        assert!(end.is_end());
        assert_eq!(end.into_data(), None);
    }

    #[test]
    fn dynamically_sized_reader_works() {
        let mut inner = ScriptedReader::new([Step::Bytes(b"dyn"), Step::Eof]);
        let reader: &mut dyn Read = &mut inner;
        assert_eq!(PipeRead::available_max(reader, 8), b"dyn".to_vec());
        assert_eq!(PipeRead::next(reader), PipeRead::End);
    }
}
