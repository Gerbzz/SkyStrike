//! Integration tests for [`skystrike_core::ff_stream_guard`], verified against
//! Freefall's `tests/test_stream_repeats.py` and `brain/stream_guard.py`.

use skystrike_core::ff_stream_guard::{
    DivergenceReason, GuardedFeedOutcome, GuardedLineStream, MAX_PENDING, StreamChunk, StreamDelta,
    StreamEndOutcome, StreamGuard, StreamGuardStats,
};
use skystrike_core::parser::DslError;
use skystrike_core::{ActionCommand, CoordinateSpace, MouseButton};

const PLAN: &str = "click 100 200\ntype \"cats\"\nclick 300 400\npress return\ndone \"searched\"\n";

/// Deterministic SplitMix64 PRNG mirroring `freefall.providers.fake.unreliable`.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64)
    }

    fn range(&mut self, upper: usize) -> usize {
        (self.next_u64() as usize) % upper
    }
}

/// Splits `text` into `chunk`-char deltas, duplicates ~25% of them, swaps
/// adjacent pairs, replays an early chunk near the end, and optionally restarts
/// the full reply on attempt `1` after `restart_after` chunks.
fn unreliable(
    text: &str,
    chunk: usize,
    seed: u64,
    restart_after: Option<usize>,
) -> Vec<StreamDelta> {
    let mut rng = Rng::new(seed);
    let chars: Vec<char> = text.chars().collect();
    let mut parts = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let end = (i + chunk).min(chars.len());
        let slice: String = chars[i..end].iter().collect();
        parts.push(StreamDelta::new(slice, i as i64));
        i = end;
    }

    let mut out = Vec::new();
    for p in &parts {
        out.push(p.clone());
        if rng.next_f64() < 0.25 {
            out.push(p.clone());
        }
    }

    let mut idx = 0;
    while idx + 1 < out.len() {
        if rng.next_f64() < 0.5 {
            out.swap(idx, idx + 1);
        }
        idx += 3;
    }

    if parts.len() > 2 {
        let early = parts[rng.range(parts.len() / 2)].clone();
        let pos = out.len() - 1;
        out.insert(pos, early);
    }

    if let Some(cut) = restart_after {
        out.truncate(cut);
        for p in &parts {
            out.push(StreamDelta::with_attempt(p.text.clone(), p.offset, 1));
        }
    }
    out
}

fn through<I, C>(chunks: I) -> (String, StreamGuard)
where
    I: IntoIterator<Item = C>,
    C: Into<StreamChunk>,
{
    let mut guard = StreamGuard::new();
    let mut out = String::new();
    for c in chunks {
        out.push_str(&guard.feed(c));
    }
    (out, guard)
}

// ------------------------------------------------------------- StreamGuard (Freefall parity)

#[test]
fn unreliable_delivery_comes_out_once_and_in_order() {
    for seed in 0..40u64 {
        let chunks = unreliable(PLAN, 4, seed, None);
        let raw_concat: String = chunks.iter().map(|c| c.text.as_str()).collect();
        assert_ne!(raw_concat, PLAN, "seed {seed} must repeat or reorder");

        let (text, guard) = through(chunks);
        assert_eq!(text, PLAN, "seed {seed}");
        assert_eq!(guard.text(), PLAN, "seed {seed}");
        assert_eq!(guard.missing(), 0, "seed {seed}");
        assert_eq!(guard.diverged(), None, "seed {seed}");
        assert!(!guard.is_diverged(), "seed {seed}");
        assert!(guard.repeats() + guard.reordered() > 0, "seed {seed}");

        let stats = guard.stats();
        assert_eq!(
            stats,
            StreamGuardStats {
                attempt: guard.attempt(),
                repeats: guard.repeats(),
                reordered: guard.reordered(),
                restarts: guard.restarts(),
                missing: guard.missing(),
                diverged: guard.diverged(),
            },
            "seed {seed}"
        );
    }
}

#[test]
fn reply_started_over_runs_only_what_is_new() {
    for seed in 0..20u64 {
        let chunks = unreliable(PLAN, 4, seed, Some(6));
        let (text, guard) = through(chunks);
        assert_eq!(text, PLAN, "seed {seed}");
        assert_eq!(guard.text(), PLAN, "seed {seed}");
        assert_eq!(guard.restarts(), 1, "seed {seed}");
        assert_eq!(guard.attempt(), 1, "seed {seed}");
        assert_eq!(guard.missing(), 0, "seed {seed}");
        assert_eq!(guard.diverged(), None, "seed {seed}");
    }
}

#[test]
fn restart_with_different_lines_is_not_trusted() {
    let chunks = [
        StreamDelta::new("click 100 200\n", 0),
        StreamDelta::new("type ", 14),
        StreamDelta::with_attempt("click 999 999\n", 0, 1),
        StreamDelta::with_attempt("type \"never\"\n", 14, 1),
    ];
    let (text, guard) = through(chunks);
    assert_eq!(text, "click 100 200\ntype ");
    assert_eq!(guard.text(), "click 100 200\ntype ");
    assert_eq!(guard.diverged(), Some(DivergenceReason::RestartDiverged));
    assert!(guard.is_diverged());
    assert_eq!(
        guard.diverged_reason(),
        Some("the model started its reply over with different lines")
    );
    assert!(
        guard
            .diverged_reason()
            .expect("reason")
            .contains("different lines")
    );
}

#[test]
fn same_offset_with_different_text_is_not_trusted() {
    let (text, guard) = through([
        StreamDelta::new("click 1 1\n", 0),
        StreamDelta::new("click 2 2\n", 0),
    ]);
    assert_eq!(text, "click 1 1\n");
    assert_eq!(guard.diverged(), Some(DivergenceReason::ConflictingText));
    assert_eq!(
        guard.diverged_reason(),
        Some("the same part of the reply arrived with different text")
    );
}

#[test]
fn gap_that_never_fills_holds_back_what_follows() {
    let (text, guard) = through([
        StreamDelta::new("click 1 1\n", 0),
        StreamDelta::new("click 3 3\n", 20),
    ]);
    assert_eq!(text, "click 1 1\n");
    assert_eq!(guard.missing(), 1);
    assert_eq!(guard.reordered(), 1);
    assert_eq!(guard.diverged(), None);
}

#[test]
fn late_chunks_from_replaced_attempt_are_dropped() {
    let (text, guard) = through([
        StreamDelta::with_attempt("click 1 1\n", 0, 1),
        StreamDelta::with_attempt("click 1 1\n", 0, 0),
        StreamDelta::with_attempt("click 9 9\n", 0, -1),
    ]);
    assert_eq!(text, "click 1 1\n");
    assert_eq!(guard.attempt(), 1);
    assert_eq!(guard.restarts(), 1);
    assert_eq!(guard.repeats(), 2);
    assert_eq!(guard.diverged(), None);
}

#[test]
fn plain_text_passes_through_including_intended_repeats() {
    let mut guard = StreamGuard::new();
    let mut out = String::new();
    out.push_str(&guard.feed("scroll 1 1 0 300\n"));
    out.push_str(&guard.feed(String::from("scroll 1 1 0 300\n")));
    out.push_str(&guard.feed_plain("scroll 1 1 0 300\n"));
    assert_eq!(
        out,
        "scroll 1 1 0 300\nscroll 1 1 0 300\nscroll 1 1 0 300\n"
    );
    assert_eq!(guard.text(), out);
    assert_eq!(guard.repeats(), 0);
    assert_eq!(guard.reordered(), 0);
    assert_eq!(guard.restarts(), 0);
    assert_eq!(guard.diverged(), None);
}

#[test]
fn pending_chunks_are_bounded_at_max_pending() {
    assert_eq!(MAX_PENDING, 256);
    let mut guard = StreamGuard::new();
    for i in 0..300i64 {
        let emitted = guard.feed(StreamDelta::new("x", 10 + i));
        assert!(emitted.is_empty());
    }
    assert_eq!(guard.diverged(), Some(DivergenceReason::TooManyOutOfOrder));
    assert_eq!(
        guard.diverged_reason(),
        Some("too many chunks out of order")
    );
    assert_eq!(guard.missing(), 0);
}

// ------------------------------------------------------------- StreamGuard edge cases & invariants

#[test]
fn stream_delta_constructors_char_len_and_chunk_conversions() {
    let d0 = StreamDelta::new("café 🚀", 5);
    assert_eq!(d0.text, "café 🚀");
    assert_eq!(d0.offset, 5);
    assert_eq!(d0.attempt, 0);
    assert_eq!(d0.char_len(), 6);

    let d1 = StreamDelta::with_attempt("日本語", 12, 3);
    assert_eq!(d1.text, "日本語");
    assert_eq!(d1.offset, 12);
    assert_eq!(d1.attempt, 3);
    assert_eq!(d1.char_len(), 3);

    assert_eq!(StreamChunk::from("abc"), StreamChunk::Plain("abc".into()));
    assert_eq!(
        StreamChunk::from(String::from("def")),
        StreamChunk::Plain("def".into())
    );
    assert_eq!(StreamChunk::from(d1.clone()), StreamChunk::Delta(d1));
}

#[test]
fn divergence_reason_display_matches_as_str_for_all_variants() {
    let cases = [
        (
            DivergenceReason::NegativeOffset,
            "a chunk with a negative offset",
        ),
        (
            DivergenceReason::ConflictingText,
            "the same part of the reply arrived with different text",
        ),
        (
            DivergenceReason::TooManyOutOfOrder,
            "too many chunks out of order",
        ),
        (
            DivergenceReason::RestartDiverged,
            "the model started its reply over with different lines",
        ),
    ];
    for (reason, expected) in cases {
        assert_eq!(reason.as_str(), expected);
        assert_eq!(reason.to_string(), expected);
    }
}

#[test]
fn default_guard_and_stats_start_clean() {
    let guard = StreamGuard::default();
    assert_eq!(guard.text(), "");
    assert_eq!(guard.attempt(), 0);
    assert_eq!(guard.repeats(), 0);
    assert_eq!(guard.reordered(), 0);
    assert_eq!(guard.restarts(), 0);
    assert_eq!(guard.missing(), 0);
    assert_eq!(guard.diverged(), None);
    assert_eq!(guard.diverged_reason(), None);
    assert!(!guard.is_diverged());
    assert_eq!(guard.stats(), StreamGuardStats::default());
}

#[test]
fn multiple_restarts_and_attempt_jumps_clear_stale_pending_gaps() {
    let mut guard = StreamGuard::new();
    // Attempt 0 emits a line and leaves a stranded pending chunk at offset 40.
    assert_eq!(guard.feed_delta("click 1 1\n", 0, 0), "click 1 1\n");
    assert_eq!(guard.feed_delta("stranded\n", 40, 0), "");
    assert_eq!(guard.missing(), 1);

    // Jump straight to attempt 2: clears attempt 0's pending buffer and replays prefix.
    assert_eq!(guard.feed_delta("click 1 1\n", 0, 2), "");
    assert_eq!(guard.missing(), 0);
    assert_eq!(guard.attempt(), 2);
    assert_eq!(guard.restarts(), 1);

    // Late chunks from attempts 0 and 1 are dropped as repeats.
    assert_eq!(guard.feed_delta("stale\n", 10, 0), "");
    assert_eq!(guard.feed_delta("stale\n", 10, 1), "");
    assert_eq!(guard.repeats(), 2);

    // Attempt 2 extends with a second line.
    assert_eq!(guard.feed_delta("type \"hi\"\n", 10, 2), "type \"hi\"\n");

    // Attempt 5 replays in small pieces matching emitted prefix, then emits suffix.
    assert_eq!(guard.feed_delta("click ", 0, 5), "");
    assert_eq!(guard.feed_delta("1 1\ntype \"hi\"\n", 6, 5), "");
    assert_eq!(guard.feed_delta("done \"ok\"\n", 20, 5), "done \"ok\"\n");

    assert_eq!(guard.attempt(), 5);
    assert_eq!(guard.restarts(), 2);
    assert_eq!(guard.missing(), 0);
    assert_eq!(guard.diverged(), None);
    assert_eq!(guard.text(), "click 1 1\ntype \"hi\"\ndone \"ok\"\n");
}

#[test]
fn restart_with_shorter_mismatching_prefix_diverges_and_latches_permanently() {
    let mut guard = StreamGuard::new();
    assert_eq!(guard.feed_delta("click 100 200\n", 0, 0), "click 100 200\n");
    // Shorter prefix on attempt 1 disagrees immediately.
    assert_eq!(guard.feed_delta("clX", 0, 1), "");
    assert_eq!(guard.diverged(), Some(DivergenceReason::RestartDiverged));
    assert!(guard.is_diverged());

    // Subsequent chunks—plain, same attempt, or even a higher attempt—cannot unlatch.
    assert_eq!(guard.feed_plain("click 1 1\n"), "");
    assert_eq!(guard.feed_delta("click 100 200\n", 0, 2), "");
    assert_eq!(guard.feed_delta("done \"ok\"\n", 14, 2), "");
    assert_eq!(guard.text(), "click 100 200\n");
    assert_eq!(guard.diverged(), Some(DivergenceReason::RestartDiverged));
}

#[test]
fn partial_overlaps_merge_when_consistent_and_diverge_on_conflict() {
    // Consistent partial overlap across feed and drain.
    let (text, guard) = through([
        StreamDelta::new("def", 3),
        StreamDelta::new("efg", 4),
        StreamDelta::new("abcd", 0),
        StreamDelta::new("fgh", 5),
    ]);
    assert_eq!(text, "abcdefgh");
    assert_eq!(guard.missing(), 0);
    assert_eq!(guard.diverged(), None);

    // Conflicting partial overlap directly in feed_delta.
    let (text, guard) = through([StreamDelta::new("abcd", 0), StreamDelta::new("cXe", 2)]);
    assert_eq!(text, "abcd");
    assert_eq!(guard.diverged(), Some(DivergenceReason::ConflictingText));

    // Conflicting partial overlap discovered during drain emits nothing from the wave.
    let (text, guard) = through([
        StreamDelta::new("def", 3),
        StreamDelta::new("XXg", 4),
        StreamDelta::new("abc", 0),
    ]);
    assert_eq!(text, "");
    assert_eq!(guard.diverged(), Some(DivergenceReason::ConflictingText));
    assert_eq!(guard.missing(), 0);
}

#[test]
fn pending_chunk_completely_covered_during_drain_checks_equality() {
    // Agreeing covered pending chunk is skipped silently (already counted as reordered).
    let (text, guard) = through([StreamDelta::new("cd", 2), StreamDelta::new("abcdef", 0)]);
    assert_eq!(text, "abcdef");
    assert_eq!(guard.diverged(), None);
    assert_eq!(guard.repeats(), 0);
    assert_eq!(guard.reordered(), 1);
    assert_eq!(guard.missing(), 0);

    // Disagreeing covered pending chunk diverges without emitting.
    let (text, guard) = through([StreamDelta::new("XX", 2), StreamDelta::new("abcdef", 0)]);
    assert_eq!(text, "");
    assert_eq!(guard.diverged(), Some(DivergenceReason::ConflictingText));
    assert_eq!(guard.missing(), 0);
}

#[test]
fn pending_capacity_boundary_handles_duplicates_and_conflicts() {
    let mut guard = StreamGuard::with_max_pending(3);
    assert_eq!(guard.feed(StreamDelta::new("a", 10)), "");
    assert_eq!(guard.feed(StreamDelta::new("b", 20)), "");
    assert_eq!(guard.feed(StreamDelta::new("c", 30)), "");
    assert_eq!(guard.missing(), 3);
    assert_eq!(guard.reordered(), 3);

    // Exact duplicate at an existing pending offset does not trigger TooManyOutOfOrder.
    assert_eq!(guard.feed(StreamDelta::new("b", 20)), "");
    assert_eq!(guard.repeats(), 1);
    assert_eq!(guard.missing(), 3);
    assert_eq!(guard.diverged(), None);

    // A fourth distinct pending offset overflows max_pending = 3.
    assert_eq!(guard.feed(StreamDelta::new("d", 40)), "");
    assert_eq!(guard.diverged(), Some(DivergenceReason::TooManyOutOfOrder));
    assert_eq!(guard.missing(), 0);

    // Conflict at an existing pending offset diverges with ConflictingText.
    let mut conflict = StreamGuard::with_max_pending(3);
    assert_eq!(conflict.feed(StreamDelta::new("same", 20)), "");
    assert_eq!(conflict.feed(StreamDelta::new("diff", 20)), "");
    assert_eq!(conflict.diverged(), Some(DivergenceReason::ConflictingText));
    assert_eq!(conflict.missing(), 0);
}

#[test]
fn zero_max_pending_allows_in_order_and_rejects_first_gap() {
    let mut guard = StreamGuard::with_max_pending(0);
    assert_eq!(guard.feed(StreamDelta::new("ab", 0)), "ab");
    assert_eq!(guard.feed(StreamDelta::new("cd", 2)), "cd");
    assert_eq!(guard.diverged(), None);

    // First out-of-order chunk immediately exceeds max_pending = 0.
    assert_eq!(guard.feed(StreamDelta::new("gh", 6)), "");
    assert_eq!(guard.diverged(), Some(DivergenceReason::TooManyOutOfOrder));
}

#[test]
fn negative_offsets_diverge_immediately_including_i64_min() {
    for bad_offset in [-1i64, -42, i64::MIN] {
        let mut guard = StreamGuard::new();
        assert_eq!(
            guard.feed(StreamDelta::new("click 1 1\n", 0)),
            "click 1 1\n"
        );
        assert_eq!(guard.feed(StreamDelta::new("bad", bad_offset)), "");
        assert_eq!(guard.diverged(), Some(DivergenceReason::NegativeOffset));
        assert_eq!(
            guard.diverged_reason(),
            Some("a chunk with a negative offset")
        );
        // Remains latched afterward.
        assert_eq!(guard.feed("click 2 2\n"), "");
        assert_eq!(guard.text(), "click 1 1\n");
    }
}

#[test]
fn unicode_multibyte_offsets_overlaps_and_restarts_preserve_exact_text() {
    let full = "say \"café 🚀 日本語\"\ndone \"完了\"\n";
    let chars: Vec<char> = full.chars().collect();
    let c1: String = chars[0..8].iter().collect();
    let c2: String = chars[6..15].iter().collect();
    let c3: String = chars[15..22].iter().collect();
    let c4: String = chars[20..].iter().collect();

    let (text, guard) = through([
        StreamDelta::new(c2.clone(), 6),
        StreamDelta::new(c1.clone(), 0),
        // Restart mid-emoji/CJK boundary on attempt 1.
        StreamDelta::with_attempt(c1, 0, 1),
        StreamDelta::with_attempt(c4, 20, 1),
        StreamDelta::with_attempt(c2, 6, 1),
        StreamDelta::with_attempt(c3, 15, 1),
    ]);

    assert_eq!(text, full);
    assert_eq!(guard.text(), full);
    assert_eq!(guard.restarts(), 1);
    assert_eq!(guard.missing(), 0);
    assert_eq!(guard.diverged(), None);
}

#[test]
fn empty_deltas_and_huge_offsets_do_not_overflow_or_panic() {
    let mut guard = StreamGuard::new();
    assert_eq!(guard.feed_plain(""), "");
    assert_eq!(guard.feed(StreamDelta::new("", 0)), "");
    assert_eq!(guard.repeats(), 1);
    assert_eq!(guard.feed(StreamDelta::new("", 10)), "");
    assert_eq!(guard.reordered(), 1);
    assert_eq!(guard.feed(StreamDelta::new("abc", i64::MAX)), "");
    assert_eq!(guard.missing(), 2);
    assert_eq!(guard.diverged(), None);
}

#[test]
fn cloned_guard_evolves_independently() {
    let mut original = StreamGuard::new();
    assert_eq!(
        original.feed(StreamDelta::new("click 1 1\n", 0)),
        "click 1 1\n"
    );

    let mut forked = original.clone();
    assert_eq!(forked.feed(StreamDelta::new("bad", -1)), "");
    assert_eq!(forked.diverged(), Some(DivergenceReason::NegativeOffset));

    assert_eq!(original.diverged(), None);
    assert_eq!(
        original.feed(StreamDelta::new("done \"ok\"\n", 10)),
        "done \"ok\"\n"
    );
    assert_eq!(original.text(), "click 1 1\ndone \"ok\"\n");
}

// ------------------------------------------------------------- GuardedLineStream (brain loop & firewalls)

fn collect_plan_commands(chunks: Vec<StreamDelta>) -> (Vec<ActionCommand>, StreamGuard) {
    let mut stream = GuardedLineStream::new(CoordinateSpace::Pixels, 1920, 1080);
    let mut commands = Vec::new();
    for chunk in chunks {
        let outcome = stream.feed(chunk);
        assert_eq!(outcome.diverged, None);
        for item in outcome.items {
            commands.push(item.expect("valid DSL command"));
        }
    }
    let end = stream.finish(false);
    assert_eq!(end, StreamEndOutcome::Completed { trailing: vec![] });
    assert_eq!(stream.malformed_count(), 0);
    assert_eq!(stream.valid_count(), commands.len());
    (commands, stream.guard().clone())
}

fn expected_plan_commands() -> Vec<ActionCommand> {
    vec![
        ActionCommand::Click {
            x: 100,
            y: 200,
            button: MouseButton::Left,
            count: 1,
        },
        ActionCommand::Type {
            text: "cats".to_owned(),
        },
        ActionCommand::Click {
            x: 300,
            y: 400,
            button: MouseButton::Left,
            count: 1,
        },
        ActionCommand::Press {
            combo: "enter".to_owned(),
        },
        ActionCommand::Done {
            summary: "searched".to_owned(),
        },
    ]
}

#[test]
fn guarded_line_stream_runs_each_line_once_from_unreliable_provider() {
    let expected = expected_plan_commands();
    for seed in 0..12u64 {
        let chunks = unreliable(PLAN, 4, seed, None);
        let (commands, guard) = collect_plan_commands(chunks);
        assert_eq!(commands, expected, "seed {seed}");
        assert_eq!(guard.missing(), 0, "seed {seed}");
        assert_eq!(guard.diverged(), None, "seed {seed}");
    }
}

#[test]
fn guarded_line_stream_restart_does_not_click_again() {
    let chunks = unreliable(PLAN, 4, 3, Some(10));
    let (commands, guard) = collect_plan_commands(chunks);
    assert_eq!(commands, expected_plan_commands());
    assert_eq!(guard.restarts(), 1);
    assert_eq!(guard.attempt(), 1);
}

#[test]
fn guarded_line_stream_divergent_restart_stops_turn_and_discards_partial() {
    let mut stream = GuardedLineStream::new(CoordinateSpace::Pixels, 1920, 1080);

    let r1 = stream.feed(StreamDelta::new("click 100 200\nclick 30 40", 0));
    assert_eq!(r1.diverged, None);
    assert_eq!(
        r1.items,
        vec![Ok(ActionCommand::Click {
            x: 100,
            y: 200,
            button: MouseButton::Left,
            count: 1,
        })]
    );
    assert_eq!(stream.pending_partial_line(), "click 30 40");
    assert!(stream.has_pending_partial_line());

    let r2 = stream.feed(StreamDelta::with_attempt("click 999 999\n", 0, 1));
    assert_eq!(
        r2,
        GuardedFeedOutcome {
            emitted_text: String::new(),
            items: Vec::new(),
            diverged: Some(DivergenceReason::RestartDiverged),
        }
    );
    assert_eq!(stream.pending_partial_line(), "");
    assert!(!stream.has_pending_partial_line());

    let r3 = stream.feed(StreamDelta::with_attempt("type \"never\"\n", 14, 1));
    assert_eq!(r3.diverged, Some(DivergenceReason::RestartDiverged));
    assert!(r3.items.is_empty());

    assert_eq!(
        stream.finish(false),
        StreamEndOutcome::Diverged {
            reason: DivergenceReason::RestartDiverged,
        }
    );
    assert_eq!(stream.valid_count(), 1);
}

#[test]
fn guarded_line_stream_lines_after_lost_chunk_never_run() {
    let mut stream = GuardedLineStream::new(CoordinateSpace::Pixels, 1920, 1080);
    let r1 = stream.feed(StreamDelta::new("click 100 200\n", 0));
    assert_eq!(r1.items.len(), 1);

    // Offsets 14..30 never arrive.
    let r2 = stream.feed(StreamDelta::new("type \"late\"\n", 30));
    assert!(r2.emitted_text.is_empty());
    assert!(r2.items.is_empty());
    assert_eq!(r2.diverged, None);

    assert_eq!(
        stream.finish(false),
        StreamEndOutcome::IncompleteGap { missing: 1 }
    );
    assert_eq!(stream.valid_count(), 1);
}

#[test]
fn guarded_line_stream_preserves_deliberate_repeat_commands() {
    let mut stream = GuardedLineStream::new(CoordinateSpace::Pixels, 1920, 1080);
    let r1 = stream.feed("press tab\n");
    let r2 = stream.feed("press tab\n");
    assert_eq!(
        r1.items,
        vec![Ok(ActionCommand::Press {
            combo: "tab".to_owned(),
        })]
    );
    assert_eq!(
        r2.items,
        vec![Ok(ActionCommand::Press {
            combo: "tab".to_owned(),
        })]
    );
    assert_eq!(
        stream.finish(false),
        StreamEndOutcome::Completed { trailing: vec![] }
    );
    assert_eq!(stream.valid_count(), 2);
}

#[test]
fn guarded_line_stream_firewall_precedence_and_truncation() {
    // 1. Diverged beats EmptyReply and TruncatedPartialLine.
    let mut div = GuardedLineStream::new(CoordinateSpace::Pixels, 1920, 1080);
    div.feed(StreamDelta::new("bad", -5));
    assert_eq!(
        div.finish(true),
        StreamEndOutcome::Diverged {
            reason: DivergenceReason::NegativeOffset,
        }
    );

    // 2. IncompleteGap beats EmptyReply and TruncatedPartialLine.
    let mut gap = GuardedLineStream::new(CoordinateSpace::Pixels, 1920, 1080);
    gap.feed(StreamDelta::new("click 1 1", 20));
    assert_eq!(
        gap.finish(true),
        StreamEndOutcome::IncompleteGap { missing: 1 }
    );

    // 3. EmptyReply beats TruncatedPartialLine when reply is whitespace-only.
    let mut empty = GuardedLineStream::new(CoordinateSpace::Pixels, 1920, 1080);
    empty.feed("   \n  \t ");
    assert_eq!(empty.finish(true), StreamEndOutcome::EmptyReply);

    // 4. TruncatedPartialLine drops a cut command (e.g. `click 640 300` -> `click 640 3`).
    let mut trunc = GuardedLineStream::new(CoordinateSpace::Pixels, 1920, 1080);
    let r1 = trunc.feed("click 10 20\nclick 640 3");
    assert_eq!(r1.items.len(), 1);
    assert_eq!(trunc.pending_partial_line(), "click 640 3");
    assert_eq!(
        trunc.finish(true),
        StreamEndOutcome::TruncatedPartialLine {
            dropped_line: "click 640 3".to_owned(),
        }
    );
    assert_eq!(trunc.valid_count(), 1);

    // 5. Clean newline ending (or whitespace-only tail) completes even with truncated=true.
    let mut clean_trunc = GuardedLineStream::new(CoordinateSpace::Pixels, 1920, 1080);
    let r = clean_trunc.feed("click 10 20\n   ");
    assert_eq!(r.items.len(), 1);
    assert!(!clean_trunc.has_pending_partial_line());
    assert_eq!(
        clean_trunc.finish(true),
        StreamEndOutcome::Completed { trailing: vec![] }
    );
}

#[test]
fn guarded_line_stream_post_finish_feeds_are_ignored() {
    let mut stream = GuardedLineStream::new(CoordinateSpace::Pixels, 1920, 1080);
    stream.feed("click 10 20\n");
    assert_eq!(
        stream.finish(false),
        StreamEndOutcome::Completed { trailing: vec![] }
    );
    assert_eq!(stream.valid_count(), 1);

    let after = stream.feed("click 30 40\n");
    assert!(after.emitted_text.is_empty());
    assert!(after.items.is_empty());
    assert_eq!(after.diverged, None);
    assert_eq!(stream.valid_count(), 1);
    assert_eq!(stream.malformed_count(), 0);
}

#[test]
fn guarded_line_stream_stop_after_done_blocks_trailing_and_subsequent_commands() {
    let mut guarded =
        GuardedLineStream::new(CoordinateSpace::Pixels, 1920, 1080).with_stop_after_done(true);
    let r1 = guarded.feed("click 10 20\ndone \"all set\"\nclick 99 99\n");
    assert_eq!(r1.items.len(), 2);
    assert!(matches!(r1.items[1], Ok(ActionCommand::Done { .. })));
    assert!(guarded.done_seen());

    // Subsequent chunks and unterminated trailing lines are ignored.
    let r2 = guarded.feed("click 50 50\nclick 60 60");
    assert!(r2.items.is_empty());
    assert_eq!(
        guarded.finish(false),
        StreamEndOutcome::Completed { trailing: vec![] }
    );
    assert_eq!(guarded.valid_count(), 2);

    // Without stop_after_done (default), commands after `done` still parse.
    let mut unguarded = GuardedLineStream::new(CoordinateSpace::Pixels, 1920, 1080);
    let r = unguarded.feed("done \"ok\"\nclick 10 20\n");
    assert!(unguarded.done_seen());
    assert_eq!(r.items.len(), 2);
    assert_eq!(unguarded.valid_count(), 2);
}

#[test]
fn guarded_line_stream_malformed_accounting_and_trailing_flush() {
    let mut stream = GuardedLineStream::new(CoordinateSpace::Pixels, 1920, 1080);
    let r1 = stream.feed(StreamDelta::new("click 10 20\nbogus_verb 1\ncli", 0));
    assert_eq!(r1.items.len(), 2);
    assert!(matches!(r1.items[0], Ok(ActionCommand::Click { .. })));
    assert!(matches!(r1.items[1], Err(DslError::UnknownCommand(_))));
    assert_eq!(stream.valid_count(), 1);
    assert_eq!(stream.malformed_count(), 1);
    assert_eq!(stream.pending_partial_line(), "cli");
    assert!(stream.has_pending_partial_line());

    // Duplicate chunk dropped before LineParser.
    let dup = stream.feed(StreamDelta::new("click 10 20\n", 0));
    assert!(dup.emitted_text.is_empty());
    assert!(dup.items.is_empty());
    assert_eq!(stream.guard().repeats(), 1);

    let r2 = stream.feed(StreamDelta::new("ck 30 40", 28));
    assert!(r2.items.is_empty());
    assert_eq!(stream.pending_partial_line(), "click 30 40");

    assert_eq!(
        stream.finish(false),
        StreamEndOutcome::Completed {
            trailing: vec![Ok(ActionCommand::Click {
                x: 30,
                y: 40,
                button: MouseButton::Left,
                count: 1,
            })],
        }
    );
    assert_eq!(stream.valid_count(), 2);
    assert_eq!(stream.malformed_count(), 1);
}

#[test]
fn guarded_line_stream_with_max_pending_norm1000_and_guard_mut() {
    let mut stream = GuardedLineStream::new(CoordinateSpace::Norm1000, 0, 0).with_max_pending(1);
    // Clamped 1x1 frame still parses normalized clicks without panicking.
    let r1 = stream.feed(StreamDelta::new("click 500 500\n", 0));
    assert_eq!(r1.items.len(), 1);
    assert!(matches!(r1.items[0], Ok(ActionCommand::Click { .. })));

    // Direct guard_mut access reflects underlying state.
    assert_eq!(stream.guard_mut().feed(StreamDelta::new("a", 50)), "");
    assert_eq!(stream.guard().missing(), 1);

    // Second distinct pending offset overflows max_pending = 1.
    let r2 = stream.feed(StreamDelta::new("b", 60));
    assert_eq!(r2.diverged, Some(DivergenceReason::TooManyOutOfOrder));
    assert_eq!(
        stream.finish(false),
        StreamEndOutcome::Diverged {
            reason: DivergenceReason::TooManyOutOfOrder,
        }
    );
}
