//! Full-duplex barge-in & echo-tail suppression coordinator.
//!
//! Coordinates three tightly coupled defenses so SkyStrike never interrupts itself on its own
//! loudspeaker playback while keeping human `"stop"`, `"yes"`, and spoken barge-in instant:
//!
//! 1. **Acoustic playback match & echo-tail guard**: Wraps [`crate::echo::PlaybackMatch`]
//!    (`3 kHz` decimated delay search + sample-exact residual check at `<= 2%`) and adds a
//!    bounded post-playback echo-tail window (`echo_tail_suppress_s`) plus sustained RMS onset
//!    tracking (`barge_in_onset_ms`) for acoustic barge-in confirmation.
//! 2. **Transcript echo & question-tail classifier**: Port of Freefall's stem-LCS
//!    `TranscriptEcho` verdict logic distinguishing `User`, `Echo`, and held `Tail` replies
//!    (e.g., a question coming back with its opening `"Should I ..."` clipped off). Multilingual
//!    stop words (`"stop"`, `"arrête"`, `"停止"`, `"توقف"`, etc.) are never classified as echo,
//!    and option-choice answers skipping `"or"` pass through as `User`.
//! 3. **Full-duplex turn & tool-call gate**: Clock-injected state machine (`now_s: f64`) managing
//!    pending speech verdicts (`VERDICT_WAIT_S` / `VERDICT_STALE_S` / `VERDICT_MIN_WORDS`),
//!    barge-in cancellation of in-flight tools, spoken-stop latches refusing late tool calls,
//!    and reconnect-safe `call_id` deduplication.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::LazyLock;

use crate::echo::PlaybackMatch;
use crate::vad::chunk_rms_dbfs;

/// Default PCM16 mono playback sample rate used by [`PlaybackMatch`].
pub const DEFAULT_PLAYBACK_RATE_HZ: u32 = 24_000;
/// Agent voice counts as still playing this long after its estimated end (`PLAYBACK_SLACK_S`).
pub const PLAYBACK_SLACK_S: f64 = 1.0;
/// Default post-playback acoustic echo-tail decay guard duration.
pub const DEFAULT_ECHO_TAIL_SUPPRESS_S: f64 = 0.45;
/// Default transcript echo memory window in seconds.
pub const DEFAULT_ECHO_WINDOW_S: f64 = 10.0;
/// Default minimum matched words for a full reply echo (`_ECHO_MIN_WORDS`).
pub const DEFAULT_ECHO_MIN_WORDS: usize = 6;
/// Absolute floor of matched words to classify a transcript as an echo (`_ECHO_FLOOR_WORDS`).
pub const DEFAULT_ECHO_FLOOR_WORDS: usize = 4;
/// Minimum words for a clipped question tail (`_TAIL_FLOOR_WORDS`).
pub const DEFAULT_TAIL_FLOOR_WORDS: usize = 2;
/// Minimum fraction of heard tokens covered by the LCS with a recent reply (`_ECHO_COVER`).
pub const DEFAULT_ECHO_COVER: f64 = 0.80;
/// Maximum number of recent agent replies retained for echo comparison (`_ECHO_KEEP`).
pub const DEFAULT_ECHO_KEEP_REPLIES: usize = 8;
/// Maximum tokenized words inspected per utterance (`_ECHO_MAX_WORDS`).
pub const DEFAULT_ECHO_MAX_WORDS: usize = 400;
/// Max wait for late final user transcripts before refusing a gated tool call (`VERDICT_WAIT_S`).
pub const VERDICT_WAIT_S: f64 = 3.0;
/// Pending speech entries older than this are dropped as lost (`VERDICT_STALE_S`).
pub const VERDICT_STALE_S: f64 = 10.0;
/// Minimum word count required for a non-echo transcript immediately after an echo turn.
pub const VERDICT_MIN_WORDS: usize = 3;
/// Default sustained non-echo energy required to confirm acoustic barge-in.
pub const DEFAULT_BARGE_IN_ONSET_MS: u32 = 60;
/// Default minimum RMS level (dBFS) for acoustic barge-in and echo-tail break-through.
pub const DEFAULT_BARGE_IN_RMS_FLOOR_DBFS: f32 = -42.0;
/// Default cap on remembered finished/cancelled tool call IDs for deduplication.
pub const DEFAULT_MAX_ANSWERED_CACHE: usize = 256;

/// Tool refusal / cancellation reason when the user starts talking over the agent.
pub const BARGED_IN: &str = "stopped: the user started talking over you";
/// Tool refusal reason while a spoken stop latch is active.
pub const HEARD_STOP: &str = "refused: the user said stop; nothing runs until they ask again";
/// Tool refusal reason when the final transcript matched recent agent output.
pub const HEARD_ECHO: &str = "refused: that was SkyStrike's own words coming back, not the user; nothing runs until the user speaks";
/// Tool refusal reason when the final transcript matched only the tail of a played question.
pub const HEARD_TAIL: &str = "refused: those words are your own question as it played, without its first words, so they may be its echo; nothing runs until the user speaks again (ask them to say yes or no)";
/// Tool refusal reason when a late transcript did not arrive cleanly before `VERDICT_WAIT_S`.
pub const UNHEARD: &str = "refused: what the user just said was not transcribed in time, so it may be SkyStrike's own voice coming back; nothing ran. Ask the user to say it again";
/// Tool refusal reason when a short utterance immediately followed a confirmed echo turn.
pub const UNCLEAR: &str = "refused: right after SkyStrike's own words came back, too few words were heard to tell the user from that echo; nothing ran. Ask the user to say it again in a few more words";

/// Tools that never mutate irreversible state and bypass verdict waiting.
const DEFAULT_FREE_TOOLS: &[&str] = &["find", "check"];
/// `task` tool operations that bypass verdict waiting.
const DEFAULT_FREE_TASK_OPS: &[&str] = &["status", "stop"];

/// Words that signal the user is answering an agent prompt rather than echoing it.
const ANSWER_LEAD_WORDS: &[&str] = &[
    "yes", "yeah", "yep", "ok", "okay", "sure", "please", "no", "nope", "oui", "si", "ja", "نعم",
];

/// Polite framing tokens stripped when evaluating whole-utterance spoken stop commands.
const POLITE_TOKENS: &[&str] = &[
    "hey",
    "ok",
    "okay",
    "please",
    "skystrike",
    "freefall",
    "s'il",
    "te",
    "plait",
    "por",
    "favor",
    "bitte",
    "من",
    "فضلك",
];

/// Canonical stop phrases (normalized before matching).
const RAW_STOP_PHRASES: &[&str] = &[
    // English
    "stop",
    "stop it",
    "stop now",
    "stop that",
    "stop stop",
    "cancel",
    "cancel that",
    "cancel it",
    "abort",
    "halt",
    "never mind",
    "nevermind",
    "freeze",
    // French
    "arrête",
    "arrete",
    "arrêtez",
    "arretez",
    "arrête-toi",
    "arrête toi",
    "arrête ça",
    "stoppe",
    "annule",
    "annuler",
    // Spanish / Portuguese
    "para",
    "pare",
    "detente",
    "alto",
    "cancela",
    "basta",
    "parar",
    // German
    "stopp",
    "abbrechen",
    "aufhören",
    "hör auf",
    // Arabic
    "توقف",
    "وقف",
    "قف",
    "أوقف",
    "اوقف",
    "كفى",
    "إلغاء",
    "الغاء",
    "ألغ",
    "الغ",
    // Hindi / Chinese / Japanese / Korean / Russian
    "रुको",
    "बंद करो",
    "रुक जाओ",
    "停",
    "停止",
    "停下",
    "别动",
    "取消",
    "止めて",
    "やめて",
    "ストップ",
    "止まれ",
    "멈춰",
    "그만",
    "정지",
    "стоп",
    "остановись",
    "хватит",
    "отмена",
];

/// Non-speech annotation words stripped when inside bracketed STT tags without digits.
const NOISE_TAG_WORDS: &[&str] = &[
    "blank",
    "audio",
    "silence",
    "silent",
    "pause",
    "noise",
    "noises",
    "music",
    "laughs",
    "laughing",
    "laughter",
    "cough",
    "coughs",
    "coughing",
    "sigh",
    "sighs",
    "sighing",
    "applause",
    "clapping",
    "claps",
    "beep",
    "beeps",
    "static",
    "gunshot",
    "gunshots",
    "rustling",
    "shuffling",
    "unintelligible",
    "inaudible",
    "indistinct",
    "mumbling",
    "humming",
    "singing",
    "breathing",
    "typing",
    "ringing",
    "barking",
    "音楽",
    "雑音",
    "拍手",
    "無音",
    "咳",
    "笑い",
];

/// Configuration for [`FullDuplexBargeInCoordinator`].
#[derive(Debug, Clone, PartialEq)]
pub struct BargeInConfig {
    pub playback_rate_hz: u32,
    pub playback_slack_s: f64,
    pub echo_tail_suppress_s: f64,
    pub echo_window_s: f64,
    pub echo_min_words: usize,
    pub echo_floor_words: usize,
    pub tail_floor_words: usize,
    pub echo_cover: f64,
    pub echo_keep_replies: usize,
    pub echo_max_words: usize,
    pub verdict_wait_s: f64,
    pub verdict_stale_s: f64,
    pub verdict_min_words: usize,
    pub full_duplex: bool,
    pub late_user_transcripts: bool,
    pub speak_enabled: bool,
    pub barge_in_onset_ms: u32,
    pub barge_in_rms_floor_dbfs: f32,
    pub max_answered_cache: usize,
}

impl Default for BargeInConfig {
    fn default() -> Self {
        Self {
            playback_rate_hz: DEFAULT_PLAYBACK_RATE_HZ,
            playback_slack_s: PLAYBACK_SLACK_S,
            echo_tail_suppress_s: DEFAULT_ECHO_TAIL_SUPPRESS_S,
            echo_window_s: DEFAULT_ECHO_WINDOW_S,
            echo_min_words: DEFAULT_ECHO_MIN_WORDS,
            echo_floor_words: DEFAULT_ECHO_FLOOR_WORDS,
            tail_floor_words: DEFAULT_TAIL_FLOOR_WORDS,
            echo_cover: DEFAULT_ECHO_COVER,
            echo_keep_replies: DEFAULT_ECHO_KEEP_REPLIES,
            echo_max_words: DEFAULT_ECHO_MAX_WORDS,
            verdict_wait_s: VERDICT_WAIT_S,
            verdict_stale_s: VERDICT_STALE_S,
            verdict_min_words: VERDICT_MIN_WORDS,
            full_duplex: true,
            late_user_transcripts: false,
            speak_enabled: true,
            barge_in_onset_ms: DEFAULT_BARGE_IN_ONSET_MS,
            barge_in_rms_floor_dbfs: DEFAULT_BARGE_IN_RMS_FLOOR_DBFS,
            max_answered_cache: DEFAULT_MAX_ANSWERED_CACHE,
        }
    }
}

/// Classification of a final user transcript against recent agent speech.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TranscriptVerdict {
    /// Likely genuine user speech (or an explicit stop command / option answer).
    User,
    /// High-confidence acoustic echo of a recent agent reply.
    Echo,
    /// All matched words belong to a played agent question whose opening words were lost.
    Tail,
}

/// Why agent output or in-flight work was interrupted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InterruptReason {
    /// The user began speaking while the agent was playing audio (full-duplex client interrupt).
    BargeIn,
    /// The user uttered a standalone stop phrase.
    SpokenStop,
    /// The live backend sent an explicit `interrupted` event.
    ServerInterrupted,
}

/// Result of running a microphone PCM16 chunk through the echo & tail filter.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MicFilterOutcome {
    /// Chunk was zeroed because `>= 98%` of its energy matched active loudspeaker playback.
    SuppressedEcho,
    /// Chunk was zeroed as low-level post-playback reverb/echo-tail decay.
    SuppressedEchoTail { rms_dbfs: f32 },
    /// Chunk passed through untouched.
    PassThrough {
        rms_dbfs: f32,
        in_playback: bool,
        in_echo_tail: bool,
        /// `true` once sustained non-echo speech crosses `barge_in_onset_ms` during playback/tail.
        triggered_barge_in: bool,
    },
}

/// Settlement outcome for a pending user speech turn awaiting its final transcript.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VerdictOutcome {
    Judged,
    Echo,
    Empty,
    Short,
    Failed,
    Lost,
    Timeout,
}

/// One pending speech utterance awaiting its final transcript.
#[derive(Debug, Clone, PartialEq)]
pub struct PendingSpeech {
    pub seq: u64,
    pub item_id: Option<String>,
    pub started_at_s: f64,
    pub outcome: Option<VerdictOutcome>,
}

/// A tool call scheduled for cancellation by the coordinator.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CancelledToolCall {
    pub call_id: String,
    pub reason: &'static str,
}

/// Coordinator actions returned on speech-start, barge-in, or interrupt transitions.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CoordinatorActions {
    pub interrupt_agent: Option<InterruptReason>,
    pub stop_session: bool,
    pub cancelled_tools: Vec<CancelledToolCall>,
}

/// Coordinator actions returned when processing an incoming user transcript event.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TranscriptActions {
    pub verdict: TranscriptVerdict,
    /// Whether the UI should display this transcript as coming from the user.
    pub show_as_user: bool,
    /// Text to display when `show_as_user` is `true` (accumulated for partials, full for finals).
    pub display_text: String,
    pub settled_outcome: Option<VerdictOutcome>,
    pub actions: CoordinatorActions,
}

/// Decision returned when a tool call arrives or resumes from a verdict wait.
#[derive(Debug, Clone, PartialEq)]
pub enum ToolGateDecision {
    /// Tool call may execute immediately.
    Allow,
    /// Tool call must wait until the listed pending speech sequences settle or `deadline_s` elapses.
    HoldForVerdict {
        speech_seqs: Vec<u64>,
        deadline_s: f64,
    },
    /// Tool call is refused with a canonical message.
    Refuse { reason: &'static str },
    /// Tool call with this `call_id` is already executing.
    DuplicateRunning,
    /// Tool call with this `call_id` already completed or was cancelled.
    DuplicateAnswered { error: Option<String> },
}

/// Telemetry counters exposed by [`FullDuplexBargeInCoordinator`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BargeInMetrics {
    pub interrupts: u64,
    pub barge_in_count: u64,
    pub spoken_stops: u64,
    pub echoes_dropped: u64,
    pub tails_held: u64,
    pub calls_held: u64,
    pub calls_unheard: u64,
    pub repeated_calls: u64,
    pub mic_echo_chunks_suppressed: u64,
    pub mic_tail_chunks_suppressed: u64,
    pub mic_chunks_passed: u64,
    pub audio_barge_ins: u64,
}

/// Point-in-time snapshot of coordinator state for diagnostics or UI badges.
#[derive(Debug, Clone, PartialEq)]
pub struct CoordinatorSnapshot {
    pub agent_playing: bool,
    pub in_echo_tail: bool,
    pub heard_stop: bool,
    pub echo_turn: bool,
    pub after_echo: bool,
    pub pending_speeches: usize,
    pub active_tools: usize,
    pub remembered_replies: usize,
    pub playing_until_s: Option<f64>,
    pub echo_tail_until_s: Option<f64>,
    pub metrics: BargeInMetrics,
}

/// One remembered agent reply with stem tokens and sentence question boundaries.
#[derive(Debug, Clone)]
struct RememberedReply {
    played: bool,
    stems: Vec<String>,
    /// `(start_idx, end_idx, is_question)` slices into `stems`.
    sentences: Vec<(usize, usize, bool)>,
    /// Last stem index heard back when the reply was matched from its start.
    heard_to: Option<usize>,
}

impl RememberedReply {
    fn from_text(text: &str, played: bool, max_words: usize) -> Self {
        let mut stems = Vec::new();
        let mut sentences = Vec::new();
        for part in split_sentences(text) {
            if stems.len() >= max_words {
                break;
            }
            let remaining = max_words - stems.len();
            let part_stems: Vec<String> = tokenize_words(part)
                .into_iter()
                .take(remaining)
                .map(|w| stem_token(&w))
                .collect();
            if !part_stems.is_empty() {
                let trimmed = part.trim_end();
                let asks = trimmed.ends_with('?') || trimmed.ends_with('？');
                let start = stems.len();
                let end = start + part_stems.len();
                sentences.push((start, end, asks));
                stems.extend(part_stems);
            }
        }
        Self {
            played,
            stems,
            sentences,
            heard_to: None,
        }
    }

    fn sentence_for(&self, idx: usize) -> (usize, usize, bool) {
        self.sentences
            .iter()
            .copied()
            .find(|&(start, end, _)| start <= idx && idx < end)
            .unwrap_or((0, self.stems.len(), false))
    }

    fn leads_with_taken(&self, hits: &[usize], taken: &HashSet<usize>) -> bool {
        hits.iter().any(|&h| {
            let start = self.sentence_for(h).0;
            taken.contains(&start) || taken.contains(&(start + 1))
        })
    }

    /// Returns `true` when `idx` is an omitted `"or"` alongside at least one adjacent omitted word.
    fn skips_option(&self, idx: usize, taken: &HashSet<usize>) -> bool {
        if self.stems.get(idx).map(String::as_str) != Some("or") || taken.contains(&idx) {
            return false;
        }
        let mut lo = idx;
        while lo > 0 && !taken.contains(&(lo - 1)) {
            lo -= 1;
        }
        let mut hi = idx;
        while hi + 1 < self.stems.len() && !taken.contains(&(hi + 1)) {
            hi += 1;
        }
        hi > lo
    }

    fn hear(&mut self, hits: &[usize]) -> Option<AnswerKind> {
        if hits.is_empty() {
            return None;
        }
        let has_question = self.sentences.iter().any(|&(_, _, asks)| asks);
        let taken: HashSet<usize> = hits.iter().copied().collect();
        let leads = self.leads_with_taken(hits, &taken);
        let answer = if has_question {
            self.classify_answer_with(hits, &taken, leads)
        } else {
            None
        };
        if leads {
            self.heard_to = hits.last().copied();
        }
        answer
    }

    fn classify_answer_with(
        &self,
        hits: &[usize],
        taken: &HashSet<usize>,
        leads: bool,
    ) -> Option<AnswerKind> {
        if leads {
            return None;
        }
        if let Some(heard_to) = self.heard_to
            && hits[0] > heard_to
        {
            return None;
        }
        let first = hits[0];
        let last = hits[hits.len() - 1];
        if (first..last).any(|i| self.skips_option(i, taken)) {
            return Some(AnswerKind::OptionChoice);
        }
        if hits.iter().all(|&h| self.sentence_for(h).2) {
            return Some(AnswerKind::QuestionTail);
        }
        None
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AnswerKind {
    OptionChoice,
    QuestionTail,
}

/// Stem-LCS transcript echo & question-tail classifier.
#[derive(Debug, Clone)]
pub struct EchoTailClassifier {
    window_s: f64,
    min_words: usize,
    floor_words: usize,
    tail_floor_words: usize,
    cover: f64,
    keep_replies: usize,
    max_words: usize,
    recent: VecDeque<(f64, RememberedReply)>,
}

impl Default for EchoTailClassifier {
    fn default() -> Self {
        Self::new(
            DEFAULT_ECHO_WINDOW_S,
            DEFAULT_ECHO_MIN_WORDS,
            DEFAULT_ECHO_FLOOR_WORDS,
            DEFAULT_TAIL_FLOOR_WORDS,
            DEFAULT_ECHO_COVER,
            DEFAULT_ECHO_KEEP_REPLIES,
            DEFAULT_ECHO_MAX_WORDS,
        )
    }
}

impl EchoTailClassifier {
    pub fn new(
        window_s: f64,
        min_words: usize,
        floor_words: usize,
        tail_floor_words: usize,
        cover: f64,
        keep_replies: usize,
        max_words: usize,
    ) -> Self {
        Self {
            window_s: window_s.max(0.0),
            min_words: min_words.max(1),
            floor_words: floor_words.max(1),
            tail_floor_words: tail_floor_words.max(1),
            cover: cover.clamp(0.0, 1.0),
            keep_replies: keep_replies.max(1),
            max_words: max_words.max(1),
            recent: VecDeque::new(),
        }
    }

    pub fn from_config(cfg: &BargeInConfig) -> Self {
        Self::new(
            cfg.echo_window_s,
            cfg.echo_min_words,
            cfg.echo_floor_words,
            cfg.tail_floor_words,
            cfg.echo_cover,
            cfg.echo_keep_replies,
            cfg.echo_max_words,
        )
    }

    pub fn window_s(&self) -> f64 {
        self.window_s
    }

    pub fn len(&self) -> usize {
        self.recent.len()
    }

    pub fn is_empty(&self) -> bool {
        self.recent.is_empty()
    }

    pub fn clear(&mut self) {
        self.recent.clear();
    }

    /// Records an agent reply (or partial reply before barge-in) at timestamp `now_s`.
    pub fn note(&mut self, text: &str, now_s: f64, played: bool) {
        let reply = RememberedReply::from_text(text, played, self.max_words);
        if reply.stems.len() >= self.floor_words {
            self.recent.push_back((now_s, reply));
            while self.recent.len() > self.keep_replies {
                self.recent.pop_front();
            }
        }
    }

    /// Classifies a final user transcript as [`TranscriptVerdict::User`], [`TranscriptVerdict::Echo`],
    /// or [`TranscriptVerdict::Tail`].
    pub fn verdict(&mut self, text: &str, now_s: f64) -> TranscriptVerdict {
        self.recent.retain(|(ts, _)| now_s - *ts <= self.window_s);
        let words: Vec<String> = tokenize_words(text)
            .into_iter()
            .take(self.max_words)
            .collect();
        if words.is_empty() || contains_stop_word(&words) {
            return TranscriptVerdict::User;
        }
        let heard: Vec<String> = words.iter().map(|w| stem_token(w)).collect();
        let mut verdict = TranscriptVerdict::User;

        for (_, reply) in &mut self.recent {
            if reply.stems.is_empty() {
                continue;
            }
            if ANSWER_LEAD_WORDS.contains(&words[0].as_str())
                && reply.stems[0] != stem_token(&words[0])
            {
                continue;
            }
            let need = reply.stems.len().clamp(self.floor_words, self.min_words);
            let hits = lcs_positions_in_b(&heard, &reply.stems);
            // Update every remembered reply so a split continuation ("Should I delete..." / "the old invoices")
            // still remembers how far the first chunk got.
            let answer = reply.hear(&hits);
            if (hits.len() as f64) < self.cover * (heard.len() as f64) {
                continue;
            }
            if answer.is_none() && words.len() >= self.floor_words && hits.len() >= need {
                verdict = TranscriptVerdict::Echo;
            } else if answer == Some(AnswerKind::QuestionTail)
                && reply.played
                && verdict == TranscriptVerdict::User
                && (words.len() >= self.floor_words
                    || (self.tail_floor_words <= words.len() && words.len() == hits.len()))
            {
                verdict = TranscriptVerdict::Tail;
            }
        }
        verdict
    }

    pub fn is_echo(&mut self, text: &str, now_s: f64) -> bool {
        self.verdict(text, now_s) == TranscriptVerdict::Echo
    }
}

#[derive(Debug, Clone)]
struct ActiveTool {
    started_at_s: f64,
}

/// Full-duplex barge-in & echo-tail suppression coordinator combining acoustic playback match,
/// post-playback echo-tail gating, transcript echo/tail verdicts, and tool-call safety gating.
pub struct FullDuplexBargeInCoordinator {
    config: BargeInConfig,
    playback_match: PlaybackMatch,
    echo: EchoTailClassifier,
    playing_until_s: f64,
    echo_tail_until_s: f64,
    voice_out_t_s: f64,
    last_echo_t_s: f64,
    speech_start_t_s: f64,
    acoustic_barge_in_ms: u32,
    heard_stop: bool,
    echo_turn: bool,
    echo_error: &'static str,
    after_echo: bool,
    reply_played: bool,
    user_text: String,
    agent_text: String,
    next_speech_seq: u64,
    due: VecDeque<PendingSpeech>,
    active_tools: HashMap<String, ActiveTool>,
    answered_order: VecDeque<String>,
    answered: HashMap<String, Option<String>>,
    metrics: BargeInMetrics,
}

impl Default for FullDuplexBargeInCoordinator {
    fn default() -> Self {
        Self::new(BargeInConfig::default())
    }
}

impl FullDuplexBargeInCoordinator {
    pub fn new(config: BargeInConfig) -> Self {
        let echo = EchoTailClassifier::from_config(&config);
        Self {
            config,
            playback_match: PlaybackMatch::new(),
            echo,
            playing_until_s: f64::NEG_INFINITY,
            echo_tail_until_s: f64::NEG_INFINITY,
            voice_out_t_s: f64::NEG_INFINITY,
            last_echo_t_s: f64::NEG_INFINITY,
            speech_start_t_s: f64::NEG_INFINITY,
            acoustic_barge_in_ms: 0,
            heard_stop: false,
            echo_turn: false,
            echo_error: HEARD_ECHO,
            after_echo: false,
            reply_played: false,
            user_text: String::new(),
            agent_text: String::new(),
            next_speech_seq: 1,
            due: VecDeque::new(),
            active_tools: HashMap::new(),
            answered_order: VecDeque::new(),
            answered: HashMap::new(),
            metrics: BargeInMetrics::default(),
        }
    }

    pub fn config(&self) -> &BargeInConfig {
        &self.config
    }

    pub fn metrics(&self) -> &BargeInMetrics {
        &self.metrics
    }

    pub fn heard_stop(&self) -> bool {
        self.heard_stop
    }

    pub fn echo_turn(&self) -> bool {
        self.echo_turn
    }

    pub fn after_echo(&self) -> bool {
        self.after_echo
    }

    pub fn echo_error(&self) -> &'static str {
        self.echo_error
    }

    pub fn is_agent_playing(&self, now_s: f64) -> bool {
        now_s < self.playing_until_s + self.config.playback_slack_s
    }

    pub fn is_in_echo_tail(&self, now_s: f64) -> bool {
        !self.is_agent_playing(now_s) && now_s < self.echo_tail_until_s
    }

    pub fn snapshot(&self, now_s: f64) -> CoordinatorSnapshot {
        CoordinatorSnapshot {
            agent_playing: self.is_agent_playing(now_s),
            in_echo_tail: self.is_in_echo_tail(now_s),
            heard_stop: self.heard_stop,
            echo_turn: self.echo_turn,
            after_echo: self.after_echo,
            pending_speeches: self.due.iter().filter(|p| p.outcome.is_none()).count(),
            active_tools: self.active_tools.len(),
            remembered_replies: self.echo.len(),
            playing_until_s: self
                .playing_until_s
                .is_finite()
                .then_some(self.playing_until_s),
            echo_tail_until_s: self
                .echo_tail_until_s
                .is_finite()
                .then_some(self.echo_tail_until_s),
            metrics: self.metrics.clone(),
        }
    }

    /// Resets transient session state while keeping configuration.
    pub fn reset(&mut self) {
        self.playback_match.clear();
        self.echo.clear();
        self.playing_until_s = f64::NEG_INFINITY;
        self.echo_tail_until_s = f64::NEG_INFINITY;
        self.voice_out_t_s = f64::NEG_INFINITY;
        self.last_echo_t_s = f64::NEG_INFINITY;
        self.speech_start_t_s = f64::NEG_INFINITY;
        self.acoustic_barge_in_ms = 0;
        self.heard_stop = false;
        self.echo_turn = false;
        self.echo_error = HEARD_ECHO;
        self.after_echo = false;
        self.reply_played = false;
        self.user_text.clear();
        self.agent_text.clear();
        self.due.clear();
        self.active_tools.clear();
        self.answered_order.clear();
        self.answered.clear();
        self.metrics = BargeInMetrics::default();
    }

    /// Records outgoing TTS/live agent playback PCM16 mono samples (at `playback_rate_hz`).
    /// Returns `true` if playback audio should be emitted to the loudspeaker, or `false` if
    /// suppressed because `speak_enabled` is `false` or a spoken stop latch is active.
    pub fn append_playback_pcm(&mut self, samples: &[i16], now_s: f64) -> bool {
        if !self.config.speak_enabled || self.heard_stop || samples.is_empty() {
            return false;
        }
        let rate = self.config.playback_rate_hz.max(1) as f64;
        let duration_s = (samples.len() as f64) / rate;
        let base = if self.playing_until_s.is_finite() {
            self.playing_until_s.max(now_s)
        } else {
            now_s
        };
        self.playing_until_s = base + duration_s;
        self.echo_tail_until_s =
            self.playing_until_s + self.config.playback_slack_s + self.config.echo_tail_suppress_s;
        self.voice_out_t_s = now_s;
        self.reply_played = true;
        self.playback_match.append_playback(samples, now_s);
        true
    }

    /// Filters a microphone PCM16 chunk against recent playback echo and the post-playback
    /// acoustic echo-tail window.
    ///
    /// Soft human barge-in speech passes through untouched and accumulates onset time until
    /// `barge_in_onset_ms` confirms an acoustic barge-in.
    pub fn filter_mic_chunk(&mut self, mic: &mut [i16], now_s: f64) -> MicFilterOutcome {
        if mic.is_empty() {
            return MicFilterOutcome::PassThrough {
                rms_dbfs: -120.0,
                in_playback: self.is_agent_playing(now_s),
                in_echo_tail: self.is_in_echo_tail(now_s),
                triggered_barge_in: false,
            };
        }

        if self.playback_match.filter_mic_chunk(mic, now_s) {
            self.acoustic_barge_in_ms = 0;
            self.metrics.mic_echo_chunks_suppressed += 1;
            return MicFilterOutcome::SuppressedEcho;
        }

        let (_rms, rms_dbfs) = chunk_rms_dbfs(mic);
        let in_playback = self.is_agent_playing(now_s);
        let in_echo_tail = !in_playback && now_s < self.echo_tail_until_s;

        if in_echo_tail && rms_dbfs < self.config.barge_in_rms_floor_dbfs {
            mic.fill(0);
            self.acoustic_barge_in_ms = 0;
            self.metrics.mic_tail_chunks_suppressed += 1;
            return MicFilterOutcome::SuppressedEchoTail { rms_dbfs };
        }

        let mut triggered_barge_in = false;
        if (in_playback || in_echo_tail) && rms_dbfs >= self.config.barge_in_rms_floor_dbfs {
            let rate = u64::from(self.config.playback_rate_hz.max(1));
            let chunk_ms = (((mic.len() as u64) * 1000) / rate).max(1) as u32;
            self.acoustic_barge_in_ms = self.acoustic_barge_in_ms.saturating_add(chunk_ms);
            if self.config.full_duplex
                && self.config.barge_in_onset_ms > 0
                && self.acoustic_barge_in_ms >= self.config.barge_in_onset_ms
            {
                self.acoustic_barge_in_ms = 0;
                self.metrics.audio_barge_ins += 1;
                triggered_barge_in = true;
            }
        } else {
            self.acoustic_barge_in_ms = 0;
        }

        self.metrics.mic_chunks_passed += 1;
        MicFilterOutcome::PassThrough {
            rms_dbfs,
            in_playback,
            in_echo_tail,
            triggered_barge_in,
        }
    }

    /// Handles a user speech-start event (VAD onset).
    ///
    /// On full-duplex sessions, immediately cancels running tool calls and interrupts active
    /// agent playback while preserving the partial agent text in [`EchoTailClassifier`] so an
    /// echo of the interrupted reply is still caught when its transcript arrives.
    pub fn on_user_speech_start(
        &mut self,
        item_id: Option<&str>,
        now_s: f64,
    ) -> CoordinatorActions {
        let was_after_echo = self.after_echo || self.echo_turn;
        self.user_text.clear();
        self.echo_turn = false;
        self.echo_error = HEARD_ECHO;
        self.after_echo = was_after_echo;
        self.speech_start_t_s = now_s;
        self.acoustic_barge_in_ms = 0;

        self.prune_stale_due(now_s);
        let seq = self.next_speech_seq;
        self.next_speech_seq += 1;
        self.due.push_back(PendingSpeech {
            seq,
            item_id: item_id.map(str::to_owned),
            started_at_s: now_s,
            outcome: None,
        });

        let mut actions = CoordinatorActions::default();
        if self.config.full_duplex {
            self.heard_stop = false;
            actions = self.execute_barge_in(now_s);
        }
        actions
    }

    /// Appends an outgoing agent transcript delta. Ignored while `heard_stop` is latched.
    pub fn on_agent_transcript_delta(&mut self, text: &str) -> bool {
        if self.heard_stop {
            return false;
        }
        self.agent_text.push_str(text);
        true
    }

    /// Records the finished agent turn into the echo classifier and clears active turn buffers.
    pub fn on_agent_turn_complete(&mut self, now_s: f64) {
        if !self.agent_text.trim().is_empty() {
            self.echo.note(&self.agent_text, now_s, self.reply_played);
        }
        self.agent_text.clear();
        self.reply_played = false;
    }

    /// Handles an explicit `interrupted` event from a non-full-duplex server backend.
    pub fn on_server_interrupted(&mut self, now_s: f64) -> CoordinatorActions {
        let text = std::mem::take(&mut self.agent_text);
        if !text.trim().is_empty() {
            self.echo.note(&text, now_s, self.reply_played);
        }
        self.reply_played = false;
        self.playing_until_s = f64::NEG_INFINITY;
        self.echo_tail_until_s = self
            .echo_tail_until_s
            .max(now_s + self.config.echo_tail_suppress_s);
        self.metrics.interrupts += 1;
        CoordinatorActions {
            interrupt_agent: Some(InterruptReason::ServerInterrupted),
            stop_session: false,
            cancelled_tools: Vec::new(),
        }
    }

    /// Handles a failed input transcript event, settling the matching (or oldest) pending speech.
    pub fn on_transcript_failed(&mut self, item_id: Option<&str>, now_s: f64) {
        self.settle_speech(item_id, VerdictOutcome::Failed, now_s);
    }

    /// Handles a partial or final user transcript, running echo/tail verdict classification and
    /// whole-utterance spoken stop detection.
    pub fn on_user_transcript(
        &mut self,
        text: &str,
        is_final: bool,
        item_id: Option<&str>,
        last_piece: Option<&str>,
        now_s: f64,
    ) -> TranscriptActions {
        self.prune_stale_due(now_s);
        let display_text = if is_final {
            self.user_text.clear();
            text.to_owned()
        } else {
            self.user_text.push_str(text);
            self.user_text.clone()
        };

        if !is_final {
            return TranscriptActions {
                verdict: TranscriptVerdict::User,
                show_as_user: true,
                display_text,
                settled_outcome: None,
                actions: CoordinatorActions::default(),
            };
        }

        let verdict = self.echo.verdict(text, now_s);
        match verdict {
            TranscriptVerdict::Echo => {
                self.metrics.echoes_dropped += 1;
                self.last_echo_t_s = now_s;
                let cancelled = self.refuse_turn(HEARD_ECHO);
                self.settle_speech(item_id, VerdictOutcome::Echo, now_s);
                TranscriptActions {
                    verdict,
                    show_as_user: false,
                    display_text: String::new(),
                    settled_outcome: Some(VerdictOutcome::Echo),
                    actions: CoordinatorActions {
                        interrupt_agent: None,
                        stop_session: false,
                        cancelled_tools: cancelled,
                    },
                }
            }
            TranscriptVerdict::Tail => {
                self.metrics.tails_held += 1;
                self.last_echo_t_s = now_s;
                let cancelled = self.refuse_turn(HEARD_TAIL);
                self.settle_speech(item_id, VerdictOutcome::Echo, now_s);
                TranscriptActions {
                    verdict,
                    show_as_user: true,
                    display_text,
                    settled_outcome: Some(VerdictOutcome::Echo),
                    actions: CoordinatorActions {
                        interrupt_agent: None,
                        stop_session: false,
                        cancelled_tools: cancelled,
                    },
                }
            }
            TranscriptVerdict::User => {
                self.echo_turn = false;
                self.echo_error = HEARD_ECHO;
                let wc = echo_word_count(text);
                let outcome = if wc == 0 {
                    VerdictOutcome::Empty
                } else {
                    let recent_echo = now_s - self.last_echo_t_s <= self.config.echo_window_s;
                    let short = wc < self.config.verdict_min_words;
                    let result = if self.after_echo && recent_echo && short {
                        VerdictOutcome::Short
                    } else {
                        VerdictOutcome::Judged
                    };
                    self.after_echo = false;
                    result
                };
                self.settle_speech(item_id, outcome, now_s);

                let stop_triggered = self.config.full_duplex
                    && (is_spoken_stop(text) || last_piece.is_some_and(is_spoken_stop));
                let actions = if stop_triggered {
                    self.execute_spoken_stop(now_s)
                } else {
                    CoordinatorActions::default()
                };

                TranscriptActions {
                    verdict,
                    show_as_user: true,
                    display_text,
                    settled_outcome: Some(outcome),
                    actions,
                }
            }
        }
    }

    /// Evaluates whether an incoming tool call may run immediately, must wait for pending final
    /// transcripts, or must be refused/deduplicated.
    pub fn check_tool_call(
        &mut self,
        call_id: &str,
        tool_name: &str,
        task_op: Option<&str>,
        now_s: f64,
    ) -> ToolGateDecision {
        if !call_id.is_empty() {
            if self.active_tools.contains_key(call_id) {
                self.metrics.repeated_calls += 1;
                return ToolGateDecision::DuplicateRunning;
            }
            if let Some(error) = self.answered.get(call_id) {
                self.metrics.repeated_calls += 1;
                return ToolGateDecision::DuplicateAnswered {
                    error: error.clone(),
                };
            }
        }
        if self.heard_stop {
            return ToolGateDecision::Refuse { reason: HEARD_STOP };
        }
        if self.echo_turn {
            return ToolGateDecision::Refuse {
                reason: self.echo_error,
            };
        }
        if is_verdict_free_tool(tool_name, task_op) {
            return ToolGateDecision::Allow;
        }
        let due_seqs = self.verdict_due_seqs(now_s);
        if !due_seqs.is_empty() {
            self.metrics.calls_held += 1;
            return ToolGateDecision::HoldForVerdict {
                speech_seqs: due_seqs,
                deadline_s: now_s + self.config.verdict_wait_s,
            };
        }
        ToolGateDecision::Allow
    }

    /// Re-evaluates a previously held tool call after speech verdicts settle or `deadline_s` passes.
    pub fn resolve_held_tool(
        &mut self,
        tool_name: &str,
        task_op: Option<&str>,
        speech_seqs: &[u64],
        deadline_s: f64,
        now_s: f64,
    ) -> ToolGateDecision {
        if is_verdict_free_tool(tool_name, task_op) || speech_seqs.is_empty() {
            return ToolGateDecision::Allow;
        }
        self.prune_stale_due(now_s);

        let mut all_judged = true;
        let mut saw_echo = false;
        let mut saw_short = false;
        let mut saw_waiting = false;

        for &seq in speech_seqs {
            let outcome = match self.due.iter().find(|p| p.seq == seq) {
                Some(pending) => match pending.outcome {
                    Some(done) => done,
                    None if now_s >= deadline_s => VerdictOutcome::Timeout,
                    None => {
                        saw_waiting = true;
                        continue;
                    }
                },
                None => VerdictOutcome::Lost,
            };
            if outcome != VerdictOutcome::Judged {
                all_judged = false;
            }
            if outcome == VerdictOutcome::Echo {
                saw_echo = true;
            }
            if outcome == VerdictOutcome::Short {
                saw_short = true;
            }
        }

        if saw_waiting && !saw_echo {
            return ToolGateDecision::HoldForVerdict {
                speech_seqs: speech_seqs.to_vec(),
                deadline_s,
            };
        }
        if all_judged && !saw_waiting {
            return ToolGateDecision::Allow;
        }
        self.metrics.calls_unheard += 1;
        if saw_echo {
            ToolGateDecision::Refuse {
                reason: self.echo_error,
            }
        } else if saw_short {
            ToolGateDecision::Refuse { reason: UNCLEAR }
        } else {
            ToolGateDecision::Refuse { reason: UNHEARD }
        }
    }

    /// Marks a tool call as running at timestamp `now_s`.
    pub fn register_tool_start(&mut self, call_id: &str, now_s: f64) {
        if !call_id.is_empty() {
            self.active_tools.insert(
                call_id.to_owned(),
                ActiveTool {
                    started_at_s: now_s,
                },
            );
        }
    }

    /// Marks a tool call as completed (or cancelled) and records it in the dedup cache.
    pub fn finish_tool_call(&mut self, call_id: &str, error: Option<String>) {
        if call_id.is_empty() {
            return;
        }
        self.active_tools.remove(call_id);
        self.record_answered(call_id, error);
    }

    fn record_answered(&mut self, call_id: &str, error: Option<String>) {
        if !self.answered.contains_key(call_id) {
            self.answered_order.push_back(call_id.to_owned());
            while self.answered_order.len() > self.config.max_answered_cache.max(1) {
                if let Some(evicted) = self.answered_order.pop_front() {
                    self.answered.remove(&evicted);
                }
            }
        }
        self.answered.insert(call_id.to_owned(), error);
    }

    fn execute_barge_in(&mut self, now_s: f64) -> CoordinatorActions {
        let drained: Vec<String> = self
            .active_tools
            .drain()
            .map(|(call_id, _)| call_id)
            .collect();
        let mut cancelled_tools: Vec<CancelledToolCall> = drained
            .into_iter()
            .map(|call_id| {
                self.record_answered(&call_id, Some(BARGED_IN.to_owned()));
                CancelledToolCall {
                    call_id,
                    reason: BARGED_IN,
                }
            })
            .collect();
        cancelled_tools.sort_by(|a, b| a.call_id.cmp(&b.call_id));

        let mut interrupt_agent = None;
        if self.is_agent_playing(now_s) {
            self.playing_until_s = f64::NEG_INFINITY;
            self.echo_tail_until_s = self
                .echo_tail_until_s
                .max(now_s + self.config.echo_tail_suppress_s);
            let partial = std::mem::take(&mut self.agent_text);
            if !partial.trim().is_empty() {
                self.echo.note(&partial, now_s, self.reply_played);
            }
            self.reply_played = false;
            self.metrics.interrupts += 1;
            self.metrics.barge_in_count += 1;
            interrupt_agent = Some(InterruptReason::BargeIn);
        }

        CoordinatorActions {
            interrupt_agent,
            stop_session: false,
            cancelled_tools,
        }
    }

    fn execute_spoken_stop(&mut self, now_s: f64) -> CoordinatorActions {
        self.heard_stop = true;
        self.playing_until_s = f64::NEG_INFINITY;
        self.echo_tail_until_s = self
            .echo_tail_until_s
            .max(now_s + self.config.echo_tail_suppress_s);
        let partial = std::mem::take(&mut self.agent_text);
        if !partial.trim().is_empty() {
            self.echo.note(&partial, now_s, self.reply_played);
        }
        self.reply_played = false;
        self.metrics.interrupts += 1;
        self.metrics.spoken_stops += 1;

        let drained: Vec<String> = self
            .active_tools
            .drain()
            .map(|(call_id, _)| call_id)
            .collect();
        let mut cancelled_tools: Vec<CancelledToolCall> = drained
            .into_iter()
            .map(|call_id| {
                self.record_answered(&call_id, Some(HEARD_STOP.to_owned()));
                CancelledToolCall {
                    call_id,
                    reason: HEARD_STOP,
                }
            })
            .collect();
        cancelled_tools.sort_by(|a, b| a.call_id.cmp(&b.call_id));

        CoordinatorActions {
            interrupt_agent: Some(InterruptReason::SpokenStop),
            stop_session: true,
            cancelled_tools,
        }
    }

    fn refuse_turn(&mut self, error: &'static str) -> Vec<CancelledToolCall> {
        self.echo_turn = true;
        self.echo_error = error;
        let speech_start = self.speech_start_t_s;
        let mut to_cancel = Vec::new();
        self.active_tools.retain(|call_id, tool| {
            if tool.started_at_s >= speech_start {
                to_cancel.push(call_id.clone());
                false
            } else {
                true
            }
        });
        to_cancel.sort();
        for cid in &to_cancel {
            self.record_answered(cid, Some(error.to_owned()));
        }
        to_cancel
            .into_iter()
            .map(|call_id| CancelledToolCall {
                call_id,
                reason: error,
            })
            .collect()
    }

    fn verdict_due_seqs(&mut self, now_s: f64) -> Vec<u64> {
        self.prune_stale_due(now_s);
        if !self.config.late_user_transcripts {
            return Vec::new();
        }
        let pending_seqs: Vec<u64> = self
            .due
            .iter()
            .filter(|p| p.outcome.is_none())
            .map(|p| p.seq)
            .collect();
        if pending_seqs.is_empty() {
            return Vec::new();
        }
        let played_at = self.voice_out_t_s.max(self.playing_until_s);
        let voiced_recently =
            self.config.speak_enabled && now_s - played_at <= self.config.echo_window_s;
        if voiced_recently || self.after_echo {
            pending_seqs
        } else {
            Vec::new()
        }
    }

    fn settle_speech(&mut self, item_id: Option<&str>, outcome: VerdictOutcome, now_s: f64) {
        self.prune_stale_due(now_s);
        let has_any_id = self
            .due
            .iter()
            .any(|p| p.outcome.is_none() && p.item_id.is_some());
        let idx = if let Some(id) = item_id.filter(|s| !s.is_empty())
            && has_any_id
        {
            self.due
                .iter()
                .position(|p| p.outcome.is_none() && p.item_id.as_deref() == Some(id))
        } else {
            self.due.iter().position(|p| p.outcome.is_none())
        };
        if let Some(i) = idx {
            self.due[i].outcome = Some(outcome);
        }
    }

    fn prune_stale_due(&mut self, now_s: f64) {
        for entry in &mut self.due {
            if entry.outcome.is_none() && now_s - entry.started_at_s > self.config.verdict_stale_s {
                entry.outcome = Some(VerdictOutcome::Lost);
            }
        }
        // Keep a bounded window of already-settled entries so held tools can inspect their verdicts.
        while self.due.len() > 64 {
            if self.due.front().is_some_and(|p| p.outcome.is_some()) {
                self.due.pop_front();
            } else {
                break;
            }
        }
    }
}

/// Counts tokens in a transcript as the echo classifier measures them (noise tags excluded,
/// CJK/Kana characters counted individually).
pub fn echo_word_count(text: &str) -> usize {
    tokenize_words(text).len().min(DEFAULT_ECHO_MAX_WORDS)
}

/// Returns `true` when the entire utterance (ignoring noise tags, polite framing, and 2-3x
/// repetition) is a standalone multilingual stop command.
///
/// `"stop the timer"` returns `false`; `"stop."`, `"please stop"`, `"stop stop"`, and
/// `"（停止）"` return `true`.
pub fn is_spoken_stop(text: &str) -> bool {
    let stripped = strip_all_brackets(text);
    if is_stop_normalized(&normalize_text(&stripped)) {
        return true;
    }
    let ascii_only = strip_ascii_brackets(text);
    is_stop_normalized(&normalize_text(&ascii_only))
}

fn is_verdict_free_tool(tool_name: &str, task_op: Option<&str>) -> bool {
    if DEFAULT_FREE_TOOLS.contains(&tool_name) {
        return true;
    }
    tool_name == "task" && DEFAULT_FREE_TASK_OPS.contains(&task_op.unwrap_or("status"))
}

fn stop_phrase_set() -> &'static HashSet<String> {
    static STOP_SET: LazyLock<HashSet<String>> =
        LazyLock::new(|| RAW_STOP_PHRASES.iter().map(|s| normalize_text(s)).collect());
    &STOP_SET
}

fn cjk_stop_phrases() -> &'static [&'static str] {
    static CJK_STOP: LazyLock<Vec<&'static str>> = LazyLock::new(|| {
        stop_phrase_set()
            .iter()
            .filter(|phrase| phrase.chars().count() > 1 && phrase.chars().all(is_no_space_char))
            .map(String::as_str)
            .collect()
    });
    &CJK_STOP
}

fn is_stop_normalized(norm: &str) -> bool {
    if norm.is_empty() {
        return false;
    }
    let parts: Vec<&str> = norm.split_whitespace().collect();
    let mut start = 0;
    let mut end = parts.len();
    while start < end && POLITE_TOKENS.contains(&parts[start]) {
        start += 1;
    }
    while end > start && POLITE_TOKENS.contains(&parts[end - 1]) {
        end -= 1;
    }
    let parts = &parts[start..end];
    if parts.is_empty() {
        return false;
    }
    let stop_set = stop_phrase_set();
    if parts.len() == 1 {
        return stop_set.contains(parts[0]);
    }
    let trimmed = parts.join(" ");
    if stop_set.contains(&trimmed) {
        return true;
    }
    if matches!(parts.len(), 2 | 3)
        && parts.iter().all(|&p| p == parts[0])
        && stop_set.contains(parts[0])
    {
        return true;
    }
    false
}

fn contains_stop_word(words: &[String]) -> bool {
    let stop_set = stop_phrase_set();
    if words.iter().any(|w| stop_set.contains(w.as_str())) {
        return true;
    }
    if words.len() >= 2 {
        let mut pair_buf = String::new();
        for pair in words.windows(2) {
            pair_buf.clear();
            pair_buf.push_str(&pair[0]);
            pair_buf.push(' ');
            pair_buf.push_str(&pair[1]);
            if stop_set.contains(pair_buf.as_str()) {
                return true;
            }
        }
    }
    if words.iter().any(|w| w.chars().any(is_no_space_char)) {
        let cjk_joined: String = words.iter().map(String::as_str).collect();
        return cjk_stop_phrases()
            .iter()
            .any(|&phrase| cjk_joined.contains(phrase));
    }
    false
}

fn is_no_space_char(c: char) -> bool {
    matches!(
        c,
        '\u{3040}'..='\u{30ff}'
            | '\u{3400}'..='\u{4dbf}'
            | '\u{4e00}'..='\u{9fff}'
            | '\u{f900}'..='\u{faff}'
    )
}

fn tokenize_words(text: &str) -> Vec<String> {
    let cleaned = clean_noise_tags(text);
    let norm = normalize_text(&cleaned);
    let mut tokens = Vec::new();
    let mut current = String::new();
    for ch in norm.chars() {
        if ch.is_whitespace() {
            if !current.is_empty() {
                tokens.push(std::mem::take(&mut current));
            }
        } else if is_no_space_char(ch) {
            if !current.is_empty() {
                tokens.push(std::mem::take(&mut current));
            }
            tokens.push(ch.to_string());
        } else {
            current.push(ch);
        }
    }
    if !current.is_empty() {
        tokens.push(current);
    }
    tokens
}

fn clean_noise_tags(text: &str) -> String {
    let outside = strip_all_brackets(text);
    if !outside.chars().any(char::is_alphanumeric) {
        return String::new();
    }
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '♪' || ch == '♫' {
            out.push(' ');
            continue;
        }
        let close = match ch {
            '[' => Some(']'),
            '(' => Some(')'),
            '（' => Some('）'),
            '［' => Some('］'),
            '【' => Some('】'),
            '*' => Some('*'),
            _ => None,
        };
        if let Some(end_ch) = close {
            let mut inner = String::new();
            let mut closed = false;
            for c in chars.by_ref() {
                if c == end_ch {
                    closed = true;
                    break;
                }
                inner.push(c);
            }
            if !closed {
                out.push(ch);
                out.push_str(&inner);
            } else if is_noise_group(&inner) {
                out.push(' ');
            } else {
                out.push(ch);
                out.push_str(&inner);
                out.push(end_ch);
            }
        } else {
            out.push(ch);
        }
    }
    collapse_whitespace(&out)
}

fn collapse_whitespace(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for word in s.split_whitespace() {
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(word);
    }
    out
}

fn is_noise_group(inner: &str) -> bool {
    if inner.chars().any(|c| c.is_ascii_digit()) {
        return false;
    }
    let mut has_word = false;
    for w in inner
        .split(|c: char| !c.is_alphanumeric())
        .filter(|s| !s.is_empty())
    {
        has_word = true;
        if NOISE_TAG_WORDS
            .iter()
            .any(|&tag| tag.eq_ignore_ascii_case(w))
        {
            return true;
        }
    }
    !has_word
}

fn strip_all_brackets(text: &str) -> String {
    strip_brackets_inner(text, true)
}

fn strip_ascii_brackets(text: &str) -> String {
    strip_brackets_inner(text, false)
}

fn strip_brackets_inner(text: &str, include_fullwidth: bool) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '♪' || ch == '♫' {
            out.push(' ');
            continue;
        }
        let close = match ch {
            '[' => Some(']'),
            '(' => Some(')'),
            '*' => Some('*'),
            '（' if include_fullwidth => Some('）'),
            '［' if include_fullwidth => Some('］'),
            '【' if include_fullwidth => Some('】'),
            _ => None,
        };
        if let Some(end_ch) = close {
            let mut inner = String::new();
            let mut closed = false;
            for c in chars.by_ref() {
                if c == end_ch {
                    closed = true;
                    break;
                }
                inner.push(c);
            }
            if closed {
                out.push(' ');
            } else {
                out.push(ch);
                out.push_str(&inner);
            }
        } else {
            out.push(ch);
        }
    }
    out
}

fn normalize_text(text: &str) -> String {
    let mut buf = String::with_capacity(text.len());
    let mut pending_space = false;
    for raw in text.chars() {
        let raw = if raw == '’' { '\'' } else { raw };
        for ch in raw.to_lowercase() {
            // Strip Latin combining accents and Arabic short vowels / tatweel.
            if matches!(
                ch,
                '\u{0300}'..='\u{036f}' | '\u{064b}'..='\u{065f}' | '\u{0670}' | '\u{0640}'
            ) {
                continue;
            }
            let mapped = match ch {
                'à' | 'á' | 'â' | 'ã' | 'ä' | 'å' => 'a',
                'ç' => 'c',
                'è' | 'é' | 'ê' | 'ë' => 'e',
                'ì' | 'í' | 'î' | 'ï' => 'i',
                'ñ' => 'n',
                'ò' | 'ó' | 'ô' | 'õ' | 'ö' => 'o',
                'ù' | 'ú' | 'û' | 'ü' => 'u',
                'ý' | 'ÿ' => 'y',
                'أ' | 'إ' | 'آ' => 'ا',
                _ => ch,
            };
            if mapped.is_alphanumeric() || mapped == '\'' || mapped == '-' {
                if pending_space && !buf.is_empty() {
                    buf.push(' ');
                }
                pending_space = false;
                buf.push(mapped);
            } else if !buf.is_empty() {
                pending_space = true;
            }
        }
    }
    let start = buf
        .find(|c: char| c != ' ' && c != '\'' && c != '-')
        .unwrap_or(buf.len());
    let end = buf
        .rfind(|c: char| c != ' ' && c != '\'' && c != '-')
        .map_or(start, |i| {
            i + buf[i..].chars().next().map_or(0, char::len_utf8)
        });
    if start == 0 && end == buf.len() {
        buf
    } else {
        buf[start..end].to_owned()
    }
}

fn stem_token(word: &str) -> String {
    match word {
        "i" | "you" | "we" | "me" | "us" => return "_p".to_owned(),
        "my" | "your" | "our" => return "_pp".to_owned(),
        _ => {}
    }
    let mut s = word.strip_suffix("'s").unwrap_or(word).to_owned();
    if !s.is_ascii() || s.len() <= 3 {
        return s;
    }
    for (suffix, keep) in [
        ("ies", "y"),
        ("ied", "y"),
        ("ing", ""),
        ("ed", ""),
        ("s", ""),
    ] {
        if s.ends_with(suffix) && s.len() - suffix.len() >= 3 && !s.ends_with("ss") {
            let new_len = s.len() - suffix.len();
            s.truncate(new_len);
            s.push_str(keep);
            break;
        }
    }
    // Collapse trailing doubled consonant (e.g., "stopped" -> "stopp" -> "stop").
    let bytes = s.as_bytes();
    if bytes.len() >= 2 {
        let last = bytes[bytes.len() - 1];
        let prev = bytes[bytes.len() - 2];
        if last == prev && is_ascii_consonant(last) {
            s.pop();
        }
    }
    if s.len() > 3 && s.ends_with('e') {
        s.pop();
    }
    s
}

fn is_ascii_consonant(b: u8) -> bool {
    b.is_ascii_lowercase() && !matches!(b, b'a' | b'e' | b'i' | b'o' | b'u')
}

fn split_sentences(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0;
    let mut iter = text.char_indices().peekable();
    while let Some((i, ch)) = iter.next() {
        let is_fullwidth_end = matches!(ch, '。' | '？' | '！');
        let is_ascii_end = matches!(ch, '.' | '?' | '!')
            && matches!(
                iter.peek().map(|&(_, next)| next),
                None | Some(' ' | '\t' | '\n' | '\r' | '.' | '?' | '!')
            );
        if is_fullwidth_end {
            let end = i + ch.len_utf8();
            let slice = &text[start..end];
            if !slice.trim().is_empty() {
                out.push(slice);
            }
            start = end;
        } else if is_ascii_end {
            let mut end = i + ch.len_utf8();
            while let Some(&(ni, nch)) = iter.peek() {
                if matches!(nch, '.' | '?' | '!') {
                    iter.next();
                    end = ni + nch.len_utf8();
                } else {
                    break;
                }
            }
            if iter.peek().is_none_or(|&(_, nch)| nch.is_whitespace()) {
                let slice = &text[start..end];
                if !slice.trim().is_empty() {
                    out.push(slice);
                }
                start = end;
            }
        }
    }
    if start < text.len() {
        let tail = &text[start..];
        if !tail.trim().is_empty() {
            out.push(tail);
        }
    }
    out
}

/// Returns the indices in `b` belonging to a longest common subsequence of `a` and `b`.
fn lcs_positions_in_b(a: &[String], b: &[String]) -> Vec<usize> {
    let m = a.len();
    let n = b.len();
    if m == 0 || n == 0 {
        return Vec::new();
    }
    let width = n + 1;
    let mut dp = vec![0u16; (m + 1) * width];
    for (i, x) in a.iter().enumerate() {
        let prev_row = i * width;
        let cur_row = (i + 1) * width;
        for (j, y) in b.iter().enumerate() {
            dp[cur_row + j + 1] = if x == y {
                dp[prev_row + j] + 1
            } else {
                dp[prev_row + j + 1].max(dp[cur_row + j])
            };
        }
    }
    let lcs_len = dp[m * width + n] as usize;
    if lcs_len == 0 {
        return Vec::new();
    }
    let mut i = m;
    let mut j = n;
    let mut hits = Vec::with_capacity(lcs_len);
    while i > 0 && j > 0 {
        if a[i - 1] == b[j - 1] {
            hits.push(j - 1);
            i -= 1;
            j -= 1;
        } else if dp[(i - 1) * width + j] >= dp[i * width + (j - 1)] {
            i -= 1;
        } else {
            j -= 1;
        }
    }
    hits.reverse();
    hits
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine_wave(len: usize, freq_step: f64, amp: f64) -> Vec<i16> {
        (0..len)
            .map(|i| (((i as f64) * freq_step).sin() * amp) as i16)
            .collect()
    }

    #[test]
    fn suppresses_pure_echo_and_low_tail_decay_while_passing_barge_in() {
        let cfg = BargeInConfig {
            barge_in_onset_ms: 40,
            ..Default::default()
        };
        let mut coord = FullDuplexBargeInCoordinator::new(cfg);

        // 200 ms of 24 kHz playback starting at t = 1.0 -> ends at t = 1.2,
        // slack until t = 2.2, echo tail until t = 2.65.
        let playback = sine_wave(4_800, 0.13, 14_000.0);
        assert!(coord.append_playback_pcm(&playback, 1.0));
        assert!(coord.is_agent_playing(1.5));
        assert!(coord.is_in_echo_tail(2.3));
        assert!(!coord.is_in_echo_tail(2.8));

        // Pure attenuated playback echo (60%) is zeroed.
        let mut pure_echo: Vec<i16> = playback[480..1200]
            .iter()
            .map(|&s| ((s as f32) * 0.6) as i16)
            .collect();
        assert_eq!(
            coord.filter_mic_chunk(&mut pure_echo, 1.05),
            MicFilterOutcome::SuppressedEcho
        );
        assert!(pure_echo.iter().all(|&s| s == 0));

        // Low-level post-playback reverb tail is suppressed inside the tail window.
        let mut tail_decay = vec![80i16; 720]; // ~-52 dBFS < -42 dBFS floor
        assert!(matches!(
            coord.filter_mic_chunk(&mut tail_decay, 2.3),
            MicFilterOutcome::SuppressedEchoTail { .. }
        ));
        assert!(tail_decay.iter().all(|&s| s == 0));

        // Sustained human barge-in speech breaks through immediately and fires onset at 40 ms.
        let mut voice1 = sine_wave(720, 0.41, 8_000.0); // 30 ms
        let out1 = coord.filter_mic_chunk(&mut voice1, 1.25);
        assert!(matches!(
            out1,
            MicFilterOutcome::PassThrough {
                triggered_barge_in: false,
                ..
            }
        ));
        assert!(voice1.iter().any(|&s| s != 0));

        let mut voice2 = sine_wave(720, 0.41, 8_000.0); // +30 ms = 60 ms >= 40 ms
        let out2 = coord.filter_mic_chunk(&mut voice2, 1.28);
        assert!(matches!(
            out2,
            MicFilterOutcome::PassThrough {
                triggered_barge_in: true,
                ..
            }
        ));
        assert_eq!(coord.metrics().audio_barge_ins, 1);
    }

    #[test]
    fn echo_classifier_distinguishes_echo_question_tail_option_answer_and_stop() {
        let mut cls = EchoTailClassifier::default();
        cls.note("I scrolled down and clicked the export button.", 10.0, true);
        assert_eq!(
            cls.verdict("scroll down and click export button", 11.0),
            TranscriptVerdict::Echo
        );
        assert_eq!(
            cls.verdict("stop scrolling right now", 11.2),
            TranscriptVerdict::User
        );

        // Question tail with clipped "Should I" is held as Tail when reply played.
        cls.note(
            "Should I delete the old invoices from Downloads?",
            20.0,
            true,
        );
        assert_eq!(
            cls.verdict("delete the old invoices from Downloads", 21.0),
            TranscriptVerdict::Tail
        );
        // Short clipped 2-word question tail ("delete them") is also held.
        cls.note("Should I delete them?", 25.0, true);
        assert_eq!(cls.verdict("delete them", 25.5), TranscriptVerdict::Tail);

        // Picking one side of an "or" question passes as User.
        cls.note(
            "Should I reply to Anna or to Ben about the meeting on Friday?",
            30.0,
            true,
        );
        assert_eq!(
            cls.verdict("reply to Ben about the meeting on Friday", 31.0),
            TranscriptVerdict::User
        );

        // Leading "Yes" answer is always User.
        cls.note("Should I open the Downloads folder now?", 35.0, true);
        assert_eq!(
            cls.verdict("Yes, open the Downloads folder now", 36.0),
            TranscriptVerdict::User
        );

        // Unplayed reply never triggers a Tail hold.
        cls.note(
            "Should I archive all screenshots from yesterday?",
            40.0,
            false,
        );
        assert_eq!(
            cls.verdict("archive all screenshots from yesterday", 41.0),
            TranscriptVerdict::User
        );
    }

    #[test]
    fn full_duplex_barge_in_cancels_running_tools_and_preserves_partial_reply_for_echo() {
        let mut coord = FullDuplexBargeInCoordinator::default();
        let pcm = sine_wave(48_000, 0.09, 8_000.0); // 2 s playback
        assert!(coord.append_playback_pcm(&pcm, 0.0));
        assert!(coord.on_agent_transcript_delta("I opened Settings and changed the display"));

        coord.register_tool_start("call_1", 0.4);
        let actions = coord.on_user_speech_start(Some("u1"), 0.5);
        assert_eq!(actions.interrupt_agent, Some(InterruptReason::BargeIn));
        assert_eq!(actions.cancelled_tools.len(), 1);
        assert_eq!(actions.cancelled_tools[0].call_id, "call_1");
        assert_eq!(actions.cancelled_tools[0].reason, BARGED_IN);
        assert_eq!(coord.metrics().interrupts, 1);
        assert_eq!(coord.metrics().barge_in_count, 1);

        // Interrupted partial reply was recorded, so if it echoes back it is dropped.
        let t_act = coord.on_user_transcript(
            "opened Settings and changed the display",
            true,
            Some("u1"),
            None,
            1.0,
        );
        assert_eq!(t_act.verdict, TranscriptVerdict::Echo);
        assert!(!t_act.show_as_user);
        assert!(coord.echo_turn());
        assert_eq!(
            coord.check_tool_call("call_2", "act", None, 1.1),
            ToolGateDecision::Refuse { reason: HEARD_ECHO }
        );
        // Duplicate of cancelled call returns DuplicateAnswered.
        assert_eq!(
            coord.check_tool_call("call_1", "act", None, 1.1),
            ToolGateDecision::DuplicateAnswered {
                error: Some(BARGED_IN.to_owned())
            }
        );
    }

    #[test]
    fn spoken_stop_latches_and_refuses_late_calls_until_next_speech() {
        let mut coord = FullDuplexBargeInCoordinator::default();
        assert!(coord.append_playback_pcm(&sine_wave(24_000, 0.1, 6_000.0), 0.0));
        coord.register_tool_start("c_run", 0.1);

        let _ = coord.on_user_speech_start(Some("u1"), 0.2);
        assert!(!is_spoken_stop("stop the timer"));
        assert!(is_spoken_stop("Please stop."));
        assert!(is_spoken_stop("stop stop"));
        assert!(is_spoken_stop("（停止）"));

        let res = coord.on_user_transcript("Stop.", true, Some("u1"), None, 0.5);
        assert_eq!(res.verdict, TranscriptVerdict::User);
        assert!(res.actions.stop_session);
        assert_eq!(
            res.actions.interrupt_agent,
            Some(InterruptReason::SpokenStop)
        );
        assert!(coord.heard_stop());

        // Late playback and tool calls are blocked while heard_stop is latched.
        assert!(!coord.append_playback_pcm(&sine_wave(480, 0.1, 6_000.0), 0.6));
        assert!(!coord.on_agent_transcript_delta("late text"));
        assert_eq!(
            coord.check_tool_call("late_1", "act", None, 0.7),
            ToolGateDecision::Refuse { reason: HEARD_STOP }
        );

        // Next user speech lifts the stop latch.
        let _ = coord.on_user_speech_start(Some("u2"), 1.0);
        assert!(!coord.heard_stop());
        assert_eq!(
            coord.check_tool_call("c_next", "act", None, 1.1),
            ToolGateDecision::Allow
        );
    }

    #[test]
    fn late_transcript_verdict_hold_gates_tools_and_blocks_short_post_echo_noise() {
        let cfg = BargeInConfig {
            late_user_transcripts: true,
            ..Default::default()
        };
        let mut coord = FullDuplexBargeInCoordinator::new(cfg);

        // Play audio so incoming speech is suspected of possible echo.
        assert!(coord.append_playback_pcm(&sine_wave(24_000, 0.1, 6_000.0), 0.0));
        coord.on_agent_transcript_delta("I opened the report and checked every total.");
        coord.on_agent_turn_complete(0.5);

        let _ = coord.on_user_speech_start(Some("item_1"), 1.0);
        // Free tools bypass verdict holding.
        assert_eq!(
            coord.check_tool_call("f1", "find", None, 1.1),
            ToolGateDecision::Allow
        );
        assert_eq!(
            coord.check_tool_call("t1", "task", Some("status"), 1.1),
            ToolGateDecision::Allow
        );

        // Mutating tool call is held for verdict.
        let held = coord.check_tool_call("a1", "act", None, 1.1);
        let (seqs, deadline) = match held {
            ToolGateDecision::HoldForVerdict {
                speech_seqs,
                deadline_s,
            } => (speech_seqs, deadline_s),
            other => panic!("expected HoldForVerdict, got {other:?}"),
        };

        // Timeout refuses with UNHEARD.
        assert_eq!(
            coord.resolve_held_tool("act", None, &seqs, deadline, deadline + 0.1),
            ToolGateDecision::Refuse { reason: UNHEARD }
        );

        // Confirmed echo followed by a very short 1-word utterance -> UNCLEAR.
        let _ = coord.on_user_transcript(
            "opened the report and checked every total",
            true,
            Some("item_1"),
            None,
            1.5,
        );
        let _ = coord.on_user_speech_start(Some("item_2"), 2.0);
        let held2 = coord.check_tool_call("a2", "act", None, 2.05);
        let (seqs2, deadline2) = match held2 {
            ToolGateDecision::HoldForVerdict {
                speech_seqs,
                deadline_s,
            } => (speech_seqs, deadline_s),
            other => panic!("expected HoldForVerdict, got {other:?}"),
        };
        let t2 = coord.on_user_transcript("you", true, Some("item_2"), None, 2.2);
        assert_eq!(t2.settled_outcome, Some(VerdictOutcome::Short));
        assert_eq!(
            coord.resolve_held_tool("act", None, &seqs2, deadline2, 2.25),
            ToolGateDecision::Refuse { reason: UNCLEAR }
        );

        // Clear user utterance of >=3 words clears the gate and allows execution.
        let _ = coord.on_user_speech_start(Some("item_3"), 3.0);
        let held3 = coord.check_tool_call("a3", "act", None, 3.05);
        let (seqs3, deadline3) = match held3 {
            ToolGateDecision::HoldForVerdict {
                speech_seqs,
                deadline_s,
            } => (speech_seqs, deadline_s),
            other => panic!("expected HoldForVerdict, got {other:?}"),
        };
        let t3 = coord.on_user_transcript("open the calendar app", true, Some("item_3"), None, 3.2);
        assert_eq!(t3.settled_outcome, Some(VerdictOutcome::Judged));
        assert_eq!(
            coord.resolve_held_tool("act", None, &seqs3, deadline3, 3.25),
            ToolGateDecision::Allow
        );
    }

    #[test]
    fn clean_noise_tags_drops_annotations_and_keeps_dictated_brackets() {
        assert_eq!(clean_noise_tags("[BLANK_AUDIO]"), "");
        assert_eq!(clean_noise_tags("(coughing) open mail"), "open mail");
        assert_eq!(
            clean_noise_tags("search for (2024) revenue"),
            "search for (2024) revenue"
        );
        assert_eq!(clean_noise_tags("translate (hello)"), "translate (hello)");
    }
}
