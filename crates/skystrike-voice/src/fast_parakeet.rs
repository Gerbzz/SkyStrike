//! Fast CPU-native NVIDIA Parakeet TDT 0.6B v3 INT8 ONNX recognizer (`0%` GPU).
//!
//! Directly configures `ort::session::Session` per stage (`nemo128.onnx`,
//! `encoder-model.int8.onnx`, `decoder_joint-model.int8.onnx`) with P-core friendly
//! intra-op thread counts, sequential execution (`inter_threads = 1`,
//! `parallel_execution = false`), GraphOptimizationLevel::Level3, reusable decoder
//! scratch buffers, and true TDT duration-jump greedy decoding (`[0, 1, 2, 3, 4]`).

use std::fs;
use std::path::Path;

use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::TensorRef;

use crate::VoiceError;
use crate::models::{ensure_ort_for_root, ensure_ort_initialized, resolve_onnxruntime_dylib};

/// Leading silence prepended to non-empty `16 kHz` audio (`64 ms` = `1_024` samples)
/// so the first spoken syllable is never clipped while avoiding excess dead zeros
/// on top of VAD's existing 100-200 ms pre-roll.
pub const LEADING_SILENCE_SAMPLES: usize = 1_024;

/// Maximum non-blank symbols emitted on the same encoder frame when TDT predicts
/// duration `0`, preventing infinite decode loops on degenerate inputs.
pub const MAX_SYMBOLS_PER_STEP: usize = 10;

/// Parakeet TDT 0.6B v3 duration classes mapped from `logits[vocab_size..]`.
pub const TDT_DURATIONS: [usize; 5] = [0, 1, 2, 3, 4];

const PREPROCESSOR_FILE: &str = "nemo128.onnx";
const ENCODER_FILE: &str = "encoder-model.int8.onnx";
const DECODER_JOINT_FILE: &str = "decoder_joint-model.int8.onnx";
const VOCAB_FILE: &str = "vocab.txt";

/// Per-stage ONNX Runtime CPU threading tuned to avoid hybrid Intel P+E core
/// thread-pool barrier stalls while keeping GPU usage at 0%.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParakeetThreadConfig {
    pub preprocessor_intra: usize,
    pub encoder_intra: usize,
    pub decoder_intra: usize,
    pub inter_threads: usize,
}

impl ParakeetThreadConfig {
    /// Computes optimal CPU intra/inter thread counts for a machine with `cores` logical CPUs.
    pub const fn for_cores(cores: usize) -> Self {
        let encoder_intra = if cores < 4 {
            4
        } else if cores > 8 {
            8
        } else {
            cores
        };
        let decoder_intra = 1;
        Self {
            preprocessor_intra: 1,
            encoder_intra,
            decoder_intra,
            inter_threads: 1,
        }
    }

    /// Detects host logical parallelism and returns the tuned [`ParakeetThreadConfig`].
    pub fn detect() -> Self {
        let cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        Self::for_cores(cores)
    }
}

/// Parsed SentencePiece vocabulary (`vocab.txt`) for Parakeet TDT 0.6B v3.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParakeetVocab {
    tokens: Vec<String>,
    blank_idx: i32,
}

impl ParakeetVocab {
    /// Parses `<token> <id>` lines from `vocab.txt`, replacing SentencePiece `▁` (`U+2581`)
    /// with `' '` and locating the mandatory `<blk>` blank token ID.
    pub fn parse(content: &str) -> Result<Self, VoiceError> {
        let mut max_id = 0usize;
        let mut entries: Vec<(String, usize)> = Vec::new();
        let mut blank_idx: Option<i32> = None;

        for raw_line in content.lines() {
            let line = raw_line.trim_end_matches(['\r', '\n']);
            if line.trim().is_empty() {
                continue;
            }
            let Some((raw_token, raw_id)) = line.rsplit_once(' ') else {
                continue;
            };
            let Ok(id) = raw_id.trim().parse::<usize>() else {
                continue;
            };
            let id_i32 = i32::try_from(id).map_err(|_| {
                VoiceError::Bridge(format!("Parakeet vocab token id exceeds i32: {id}"))
            })?;
            if raw_token == "<blk>" {
                blank_idx = Some(id_i32);
            }
            max_id = max_id.max(id);
            entries.push((raw_token.to_owned(), id));
        }

        let blank_idx = blank_idx.ok_or_else(|| {
            VoiceError::Bridge("Parakeet vocab.txt is missing required <blk> token".into())
        })?;
        if entries.is_empty() {
            return Err(VoiceError::Bridge("Parakeet vocab.txt is empty".into()));
        }

        let mut tokens = vec![String::new(); max_id + 1];
        for (raw_token, id) in entries {
            if is_special_token(&raw_token) {
                tokens[id].clear();
            } else {
                tokens[id] = raw_token.replace('\u{2581}', " ");
            }
        }

        Ok(Self { tokens, blank_idx })
    }

    /// Reads and parses `vocab.txt` from disk.
    pub fn load(path: &Path) -> Result<Self, VoiceError> {
        let content = fs::read_to_string(path).map_err(|e| {
            VoiceError::Bridge(format!(
                "Cannot read Parakeet vocab {}: {e}",
                path.display()
            ))
        })?;
        Self::parse(&content)
    }

    /// Total vocabulary size (including `<blk>`).
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    /// Returns `true` when the vocabulary contains no entries.
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// Token ID of `<blk>`.
    pub fn blank_idx(&self) -> i32 {
        self.blank_idx
    }

    /// Returns the decoded piece for `id`, or `None` for out-of-range IDs.
    pub fn get(&self, id: i32) -> Option<&str> {
        let idx = usize::try_from(id).ok()?;
        self.tokens.get(idx).map(String::as_str)
    }

    /// Decodes SentencePiece token IDs into trimmed text, skipping `<blk>` and
    /// special `<...>` control tokens and collapsing duplicate ASCII spaces.
    pub fn decode_tokens(&self, ids: &[i32]) -> String {
        let mut out = String::with_capacity(ids.len().saturating_mul(4));
        for &id in ids {
            if id == self.blank_idx {
                continue;
            }
            let Some(piece) = self.get(id) else {
                continue;
            };
            if piece.is_empty() || is_special_token(piece) {
                continue;
            }
            for ch in piece.chars() {
                if ch == ' ' {
                    if !out.is_empty() && !out.ends_with(' ') {
                        out.push(' ');
                    }
                } else {
                    out.push(ch);
                }
            }
        }
        out.trim().to_owned()
    }
}

/// Returns `true` for SentencePiece / NeMo special control tokens such as
/// `<blk>`, `<unk>`, `<pad>`, `<|nospeech|>`, `<|pnc|>`, `<|endoftext|>`, etc.
#[inline]
fn is_special_token(token: &str) -> bool {
    token.len() >= 2 && token.starts_with('<') && token.ends_with('>')
}

/// Result of one greedy TDT decoder-joint step at encoder frame `t`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TdtStepDecision {
    pub token_id: i32,
    pub is_blank: bool,
    pub duration: usize,
    pub next_t: usize,
    pub next_symbols_on_frame: usize,
}

#[inline]
fn argmax_f32(slice: &[f32]) -> Option<usize> {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &val) in slice.iter().enumerate() {
        if val > best_val {
            best_val = val;
            best_idx = idx;
        }
    }
    if best_val > f32::NEG_INFINITY {
        Some(best_idx)
    } else {
        slice.iter().position(|v| !v.is_nan())
    }
}

/// Evaluates one greedy TDT decoding step from flat joint-network `logits`.
///
/// - Token logits occupy `logits[..vocab_size]`.
/// - Duration logits occupy `logits[vocab_size..]` and index into [`TDT_DURATIONS`] (`[0, 1, 2, 3, 4]`).
/// - Blank tokens never update decoder LSTM state and always advance by `duration.max(1)`.
/// - Non-blank tokens with `duration > 0` jump directly by `duration` and reset `symbols_on_frame`.
/// - Non-blank tokens with `duration == 0` stay on frame `t` until `max_symbols_per_step` is reached,
///   at which point `t` is forced forward by `1` to guarantee loop termination.
pub fn tdt_greedy_step(
    logits: &[f32],
    vocab_size: usize,
    blank_idx: i32,
    t: usize,
    symbols_on_frame: usize,
    max_symbols_per_step: usize,
) -> Result<TdtStepDecision, VoiceError> {
    if vocab_size == 0 || logits.len() < vocab_size {
        return Err(VoiceError::Bridge(format!(
            "Parakeet decoder logits length {} is smaller than vocab size {}",
            logits.len(),
            vocab_size
        )));
    }

    let token_logits = &logits[..vocab_size];
    let token_id = argmax_f32(token_logits)
        .and_then(|idx| i32::try_from(idx).ok())
        .unwrap_or(blank_idx);
    let is_blank = token_id == blank_idx;

    let dur_logits = &logits[vocab_size..];
    let duration = if !dur_logits.is_empty() {
        let dur_idx = argmax_f32(dur_logits).unwrap_or(usize::from(is_blank));
        TDT_DURATIONS.get(dur_idx).copied().unwrap_or(dur_idx)
    } else if is_blank {
        1
    } else {
        0
    };

    let (next_t, next_symbols_on_frame) = if is_blank {
        (t.saturating_add(duration.max(1)), 0)
    } else if duration > 0 {
        (t.saturating_add(duration), 0)
    } else {
        let emitted = symbols_on_frame.saturating_add(1);
        if emitted >= max_symbols_per_step.max(1) {
            (t.saturating_add(1), 0)
        } else {
            (t, emitted)
        }
    };

    Ok(TdtStepDecision {
        token_id,
        is_blank,
        duration,
        next_t,
        next_symbols_on_frame,
    })
}

/// Writes `LEADING_SILENCE_SAMPLES` (`64 ms`) of leading zeros followed by `samples`
/// into `out`. Returns `false` when `samples` is empty so inference is skipped.
pub(crate) fn prepare_padded_waveform(samples: &[f32], out: &mut Vec<f32>) -> bool {
    out.clear();
    if samples.is_empty() {
        return false;
    }
    out.reserve(LEADING_SILENCE_SAMPLES + samples.len());
    out.resize(LEADING_SILENCE_SAMPLES, 0.0);
    out.extend_from_slice(samples);
    true
}

fn build_cpu_session(
    path: &Path,
    intra_threads: usize,
    inter_threads: usize,
    label: &str,
) -> Result<Session, VoiceError> {
    let mut builder = Session::builder()
        .map_err(|e| VoiceError::Bridge(format!("Parakeet {label} ORT builder error: {e}")))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| VoiceError::Bridge(format!("Parakeet {label} opt-level error: {e}")))?
        .with_intra_threads(intra_threads)
        .map_err(|e| VoiceError::Bridge(format!("Parakeet {label} intra-threads error: {e}")))?
        .with_inter_threads(inter_threads)
        .map_err(|e| VoiceError::Bridge(format!("Parakeet {label} inter-threads error: {e}")))?
        .with_parallel_execution(false)
        .map_err(|e| VoiceError::Bridge(format!("Parakeet {label} parallel-execution error: {e}")))?
        .with_execution_providers([ort::ep::CPU::default().build()])
        .map_err(|e| VoiceError::Bridge(format!("Parakeet {label} CPU EP error: {e}")))?;

    builder.commit_from_file(path).map_err(|e| {
        VoiceError::Bridge(format!(
            "Parakeet {label} load failed from {}: {e}",
            path.display()
        ))
    })
}

fn read_decoder_state_shape(session: &Session, input_name: &str) -> Result<[usize; 3], VoiceError> {
    let shape = session
        .inputs()
        .iter()
        .find(|input| input.name() == input_name)
        .ok_or_else(|| {
            VoiceError::Bridge(format!("Parakeet decoder missing input '{input_name}'"))
        })?
        .dtype()
        .tensor_shape()
        .ok_or_else(|| {
            VoiceError::Bridge(format!(
                "Parakeet decoder input '{input_name}' is not a tensor"
            ))
        })?;

    if shape.len() != 3 || shape[0] <= 0 || shape[2] <= 0 {
        return Err(VoiceError::Bridge(format!(
            "Unexpected shape for Parakeet decoder input '{input_name}': {shape:?}"
        )));
    }
    Ok([shape[0] as usize, 1, shape[2] as usize])
}

fn shape_element_count(shape: [usize; 3], label: &str) -> Result<usize, VoiceError> {
    shape[0]
        .checked_mul(shape[1])
        .and_then(|v| v.checked_mul(shape[2]))
        .ok_or_else(|| VoiceError::Bridge(format!("Overflow in Parakeet {label} state shape")))
}

/// Fast CPU-only Parakeet TDT 0.6B v3 INT8 ONNX recognizer with tuned P-core threading,
/// reusable decoder scratch buffers, and true TDT duration-jump greedy decoding.
pub struct FastParakeetV3 {
    preprocessor: Session,
    encoder: Session,
    decoder_joint: Session,
    vocab: ParakeetVocab,
    threads: ParakeetThreadConfig,
    state1_shape: [usize; 3],
    state2_shape: [usize; 3],
    // Reusable inference buffers to avoid per-step heap allocations.
    audio_buf: Vec<f32>,
    enc_step_buf: Vec<f32>,
    state1_buf: Vec<f32>,
    state2_buf: Vec<f32>,
    token_ids_buf: Vec<i32>,
}

impl FastParakeetV3 {
    /// Loads `nemo128.onnx`, `encoder-model.int8.onnx`, `decoder_joint-model.int8.onnx`,
    /// and `vocab.txt` from `model_dir` using detected P-core CPU threading.
    pub fn load(model_dir: &Path) -> Result<Self, VoiceError> {
        Self::load_with_threads(model_dir, ParakeetThreadConfig::detect())
    }

    /// Loads Parakeet TDT 0.6B v3 INT8 sessions from `model_dir` with explicit CPU threading.
    pub fn load_with_threads(
        model_dir: &Path,
        threads: ParakeetThreadConfig,
    ) -> Result<Self, VoiceError> {
        let vocab_path = model_dir.join(VOCAB_FILE);
        let preprocessor_path = model_dir.join(PREPROCESSOR_FILE);
        let encoder_path = model_dir.join(ENCODER_FILE);
        let decoder_path = model_dir.join(DECODER_JOINT_FILE);

        let vocab = ParakeetVocab::load(&vocab_path)?;
        for (label, path) in [
            ("preprocessor", &preprocessor_path),
            ("encoder", &encoder_path),
            ("decoder_joint", &decoder_path),
        ] {
            if !path.is_file() {
                return Err(VoiceError::Bridge(format!(
                    "Missing Parakeet {label} model file: {}",
                    path.display()
                )));
            }
        }

        if let Some(root) = model_dir
            .parent()
            .filter(|root| resolve_onnxruntime_dylib(root).is_some())
        {
            ensure_ort_for_root(root)?;
        } else {
            ensure_ort_initialized()?;
        }

        let (preprocessor, encoder, decoder_joint) = std::thread::scope(|s| {
            let pre_handle = s.spawn(|| {
                build_cpu_session(
                    &preprocessor_path,
                    threads.preprocessor_intra,
                    threads.inter_threads,
                    "preprocessor",
                )
            });
            let dec_handle = s.spawn(|| {
                build_cpu_session(
                    &decoder_path,
                    threads.decoder_intra,
                    threads.inter_threads,
                    "decoder_joint",
                )
            });
            let enc_res = build_cpu_session(
                &encoder_path,
                threads.encoder_intra,
                threads.inter_threads,
                "encoder",
            );
            let pre_res = pre_handle.join().map_err(|_| {
                VoiceError::Bridge("Parakeet preprocessor load thread panicked".into())
            })?;
            let dec_res = dec_handle.join().map_err(|_| {
                VoiceError::Bridge("Parakeet decoder_joint load thread panicked".into())
            })?;
            Ok::<_, VoiceError>((pre_res?, enc_res?, dec_res?))
        })?;

        let state1_shape = read_decoder_state_shape(&decoder_joint, "input_states_1")?;
        let state2_shape = read_decoder_state_shape(&decoder_joint, "input_states_2")?;
        let state1_len = shape_element_count(state1_shape, "input_states_1")?;
        let state2_len = shape_element_count(state2_shape, "input_states_2")?;

        tracing::info!(
            "Loaded FastParakeetV3 (vocab={}, blank={}, threads=pre:{}/enc:{}/dec:{}, states={:?}/{:?})",
            vocab.len(),
            vocab.blank_idx(),
            threads.preprocessor_intra,
            threads.encoder_intra,
            threads.decoder_intra,
            state1_shape,
            state2_shape,
        );

        Ok(Self {
            preprocessor,
            encoder,
            decoder_joint,
            vocab,
            threads,
            state1_shape,
            state2_shape,
            audio_buf: Vec::with_capacity(LEADING_SILENCE_SAMPLES + 16_000 * 4),
            enc_step_buf: Vec::with_capacity(1_024),
            state1_buf: vec![0.0; state1_len],
            state2_buf: vec![0.0; state2_len],
            token_ids_buf: Vec::with_capacity(128),
        })
    }

    /// Active CPU thread configuration used by this recognizer's ONNX sessions.
    pub fn thread_config(&self) -> ParakeetThreadConfig {
        self.threads
    }

    /// Number of entries in the loaded SentencePiece vocabulary (including `<blk>`).
    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    /// Blank token ID (`<blk>`) used by the TDT transducer.
    pub fn blank_idx(&self) -> i32 {
        self.vocab.blank_idx()
    }

    /// Transcribes `16 kHz` normalized `[-1.0, 1.0]` mono `f32` speech samples.
    ///
    /// Empty slices return `Ok(String::new())` immediately without invoking ONNX Runtime.
    /// Non-empty audio is automatically prepended with 64 ms (`1_024` samples) of zero silence.
    pub fn transcribe_samples(&mut self, samples_16k: &[f32]) -> Result<String, VoiceError> {
        let Self {
            preprocessor,
            encoder,
            decoder_joint,
            vocab,
            state1_shape,
            state2_shape,
            audio_buf,
            enc_step_buf,
            state1_buf,
            state2_buf,
            token_ids_buf,
            ..
        } = self;

        if !prepare_padded_waveform(samples_16k, audio_buf) {
            return Ok(String::new());
        }

        // 1. Preprocessor (`nemo128.onnx`): [1, N] f32 + [1] i64 -> features [1, 128, F], features_lens [1].
        let padded_len = audio_buf.len();
        let waveforms_lens = [padded_len as i64];
        let t_waveforms = TensorRef::from_array_view(([1usize, padded_len], audio_buf.as_slice()))
            .map_err(|e| VoiceError::Bridge(format!("Parakeet waveforms tensor error: {e}")))?;
        let t_waveforms_lens = TensorRef::from_array_view(([1usize], waveforms_lens.as_slice()))
            .map_err(|e| {
                VoiceError::Bridge(format!("Parakeet waveforms_lens tensor error: {e}"))
            })?;

        let preproc_outputs = preprocessor
            .run(ort::inputs![
                "waveforms" => t_waveforms,
                "waveforms_lens" => t_waveforms_lens,
            ])
            .map_err(|e| VoiceError::Bridge(format!("Parakeet preprocessor failed: {e}")))?;

        let (feat_shape, feat_data) = preproc_outputs
            .get("features")
            .ok_or_else(|| {
                VoiceError::Bridge("Parakeet preprocessor missing output 'features'".into())
            })?
            .try_extract_tensor::<f32>()
            .map_err(|e| VoiceError::Bridge(format!("Parakeet features extract error: {e}")))?;
        let (_, feat_lens_data) = preproc_outputs
            .get("features_lens")
            .ok_or_else(|| {
                VoiceError::Bridge("Parakeet preprocessor missing output 'features_lens'".into())
            })?
            .try_extract_tensor::<i64>()
            .map_err(|e| {
                VoiceError::Bridge(format!("Parakeet features_lens extract error: {e}"))
            })?;

        if feat_shape.len() != 3 || feat_shape[0] != 1 || feat_shape[1] <= 0 || feat_shape[2] < 0 {
            return Err(VoiceError::Bridge(format!(
                "Unexpected Parakeet features shape: {feat_shape:?}"
            )));
        }
        let feat_bins = feat_shape[1] as usize;
        let feat_frames = feat_shape[2] as usize;
        if feat_frames == 0 || feat_lens_data.is_empty() {
            return Ok(String::new());
        }

        // 2. Encoder (`encoder-model.int8.onnx`): [1, 128, F] + [1] -> outputs [1, D, T], encoded_lengths [1].
        let t_audio_signal =
            TensorRef::from_array_view(([1usize, feat_bins, feat_frames], feat_data)).map_err(
                |e| VoiceError::Bridge(format!("Parakeet audio_signal tensor error: {e}")),
            )?;
        let t_length = TensorRef::from_array_view(([feat_lens_data.len()], feat_lens_data))
            .map_err(|e| VoiceError::Bridge(format!("Parakeet length tensor error: {e}")))?;

        let enc_outputs = encoder
            .run(ort::inputs![
                "audio_signal" => t_audio_signal,
                "length" => t_length,
            ])
            .map_err(|e| VoiceError::Bridge(format!("Parakeet encoder failed: {e}")))?;
        drop(preproc_outputs);

        let (enc_shape, enc_data) = enc_outputs
            .get("outputs")
            .ok_or_else(|| VoiceError::Bridge("Parakeet encoder missing output 'outputs'".into()))?
            .try_extract_tensor::<f32>()
            .map_err(|e| {
                VoiceError::Bridge(format!("Parakeet encoder outputs extract error: {e}"))
            })?;
        let (_, enc_lens_data) = enc_outputs
            .get("encoded_lengths")
            .ok_or_else(|| {
                VoiceError::Bridge("Parakeet encoder missing output 'encoded_lengths'".into())
            })?
            .try_extract_tensor::<i64>()
            .map_err(|e| {
                VoiceError::Bridge(format!("Parakeet encoded_lengths extract error: {e}"))
            })?;

        if enc_shape.len() != 3 || enc_shape[0] != 1 || enc_shape[1] < 0 || enc_shape[2] < 0 {
            return Err(VoiceError::Bridge(format!(
                "Unexpected Parakeet encoder output shape: {enc_shape:?}"
            )));
        }
        let hidden_dim = enc_shape[1] as usize;
        let enc_total_frames = enc_shape[2] as usize;
        let encoded_len = (*enc_lens_data.first().unwrap_or(&0)).max(0) as usize;
        let encoded_len = encoded_len.min(enc_total_frames);
        if hidden_dim == 0 || encoded_len == 0 {
            return Ok(String::new());
        }
        if enc_data.len() < hidden_dim.saturating_mul(enc_total_frames) {
            return Err(VoiceError::Bridge(
                "Parakeet encoder output buffer shorter than tensor shape".into(),
            ));
        }

        // 3. True TDT greedy decoding with duration jumps and zero per-step heap allocations.
        state1_buf.fill(0.0);
        state2_buf.fill(0.0);
        token_ids_buf.clear();
        enc_step_buf.resize(hidden_dim, 0.0);

        let vocab_size = vocab.len();
        let blank_idx = vocab.blank_idx();
        let target_len_arr = [1i32];

        let mut last_token = blank_idx;
        let mut t = 0usize;
        let mut symbols_on_frame = 0usize;
        let mut loaded_frame: Option<usize> = None;

        while t < encoded_len {
            if loaded_frame != Some(t) {
                for (d, slot) in enc_step_buf.iter_mut().enumerate() {
                    *slot = enc_data[d * enc_total_frames + t];
                }
                loaded_frame = Some(t);
            }

            let target_arr = [last_token];
            let t_enc =
                TensorRef::from_array_view(([1usize, hidden_dim, 1usize], enc_step_buf.as_slice()))
                    .map_err(|e| {
                        VoiceError::Bridge(format!("Parakeet decoder encoder_outputs error: {e}"))
                    })?;
            let t_targets = TensorRef::from_array_view(([1usize, 1usize], target_arr.as_slice()))
                .map_err(|e| {
                VoiceError::Bridge(format!("Parakeet decoder targets error: {e}"))
            })?;
            let t_target_len = TensorRef::from_array_view(([1usize], target_len_arr.as_slice()))
                .map_err(|e| {
                    VoiceError::Bridge(format!("Parakeet decoder target_length error: {e}"))
                })?;
            let t_s1 = TensorRef::from_array_view((*state1_shape, state1_buf.as_slice())).map_err(
                |e| VoiceError::Bridge(format!("Parakeet decoder input_states_1 error: {e}")),
            )?;
            let t_s2 = TensorRef::from_array_view((*state2_shape, state2_buf.as_slice())).map_err(
                |e| VoiceError::Bridge(format!("Parakeet decoder input_states_2 error: {e}")),
            )?;

            let dec_outputs = decoder_joint
                .run(ort::inputs![
                    "encoder_outputs" => t_enc,
                    "targets" => t_targets,
                    "target_length" => t_target_len,
                    "input_states_1" => t_s1,
                    "input_states_2" => t_s2,
                ])
                .map_err(|e| VoiceError::Bridge(format!("Parakeet decoder step failed: {e}")))?;

            let (_, logits) = dec_outputs
                .get("outputs")
                .ok_or_else(|| {
                    VoiceError::Bridge("Parakeet decoder missing output 'outputs'".into())
                })?
                .try_extract_tensor::<f32>()
                .map_err(|e| {
                    VoiceError::Bridge(format!("Parakeet decoder logits extract error: {e}"))
                })?;

            let decision = tdt_greedy_step(
                logits,
                vocab_size,
                blank_idx,
                t,
                symbols_on_frame,
                MAX_SYMBOLS_PER_STEP,
            )?;

            if !decision.is_blank {
                let (_, out_s1) = dec_outputs
                    .get("output_states_1")
                    .ok_or_else(|| {
                        VoiceError::Bridge(
                            "Parakeet decoder missing output 'output_states_1'".into(),
                        )
                    })?
                    .try_extract_tensor::<f32>()
                    .map_err(|e| {
                        VoiceError::Bridge(format!("Parakeet output_states_1 extract error: {e}"))
                    })?;
                let (_, out_s2) = dec_outputs
                    .get("output_states_2")
                    .ok_or_else(|| {
                        VoiceError::Bridge(
                            "Parakeet decoder missing output 'output_states_2'".into(),
                        )
                    })?
                    .try_extract_tensor::<f32>()
                    .map_err(|e| {
                        VoiceError::Bridge(format!("Parakeet output_states_2 extract error: {e}"))
                    })?;

                if out_s1.len() != state1_buf.len() || out_s2.len() != state2_buf.len() {
                    return Err(VoiceError::Bridge(format!(
                        "Parakeet decoder state size mismatch: got ({}, {}), expected ({}, {})",
                        out_s1.len(),
                        out_s2.len(),
                        state1_buf.len(),
                        state2_buf.len()
                    )));
                }
                state1_buf.copy_from_slice(out_s1);
                state2_buf.copy_from_slice(out_s2);
                last_token = decision.token_id;
                token_ids_buf.push(decision.token_id);
            }

            t = decision.next_t;
            symbols_on_frame = decision.next_symbols_on_frame;
        }

        Ok(vocab.decode_tokens(token_ids_buf))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send<T: Send>() {}

    #[test]
    fn fast_parakeet_is_send() {
        assert_send::<FastParakeetV3>();
    }

    #[test]
    fn thread_config_clamps_hybrid_and_low_core_counts() {
        // Low core counts: preprocessor=1, encoder clamped to [4, 8], decoder pinned to 1
        // to avoid thread-pool barrier overhead on tiny per-step LSTM/joint evaluations.
        assert_eq!(
            ParakeetThreadConfig::for_cores(0),
            ParakeetThreadConfig {
                preprocessor_intra: 1,
                encoder_intra: 4,
                decoder_intra: 1,
                inter_threads: 1,
            }
        );
        assert_eq!(
            ParakeetThreadConfig::for_cores(1),
            ParakeetThreadConfig {
                preprocessor_intra: 1,
                encoder_intra: 4,
                decoder_intra: 1,
                inter_threads: 1,
            }
        );
        assert_eq!(
            ParakeetThreadConfig::for_cores(2),
            ParakeetThreadConfig {
                preprocessor_intra: 1,
                encoder_intra: 4,
                decoder_intra: 1,
                inter_threads: 1,
            }
        );
        assert_eq!(
            ParakeetThreadConfig::for_cores(6),
            ParakeetThreadConfig {
                preprocessor_intra: 1,
                encoder_intra: 6,
                decoder_intra: 1,
                inter_threads: 1,
            }
        );
        // 24-core hybrid Intel P+E CPU: encoder capped at 8 P-cores, decoder pinned to 1, preproc at 1.
        assert_eq!(
            ParakeetThreadConfig::for_cores(24),
            ParakeetThreadConfig {
                preprocessor_intra: 1,
                encoder_intra: 8,
                decoder_intra: 1,
                inter_threads: 1,
            }
        );

        let detected = ParakeetThreadConfig::detect();
        assert_eq!(detected.preprocessor_intra, 1);
        assert!((4..=8).contains(&detected.encoder_intra));
        assert_eq!(detected.decoder_intra, 1);
        assert_eq!(detected.inter_threads, 1);
    }

    #[test]
    fn vocab_parsing_and_sentencepiece_decoding_skip_specials_and_blank() {
        let sample = "\
<unk> 0\r\n\
<|nospeech|> 1\n\
<|pnc|> 2\n\
▁Scroll 3\n\
▁down 4\n\
. 5\n\
▁don 6\n\
' 7\n\
t 8\n\
▁ 9\n\
<blk> 10\n";

        let vocab = ParakeetVocab::parse(sample).unwrap();
        assert_eq!(vocab.len(), 11);
        assert_eq!(vocab.blank_idx(), 10);
        assert_eq!(vocab.get(0), Some(""));
        assert_eq!(vocab.get(3), Some(" Scroll"));
        assert_eq!(vocab.get(10), Some(""));
        assert_eq!(vocab.get(99), None);
        assert_eq!(vocab.get(-1), None);

        // Normal SentencePiece tokens with leading ▁, punctuation, specials, blank, and bare ▁.
        let decoded = vocab.decode_tokens(&[0, 1, 2, 3, 10, 9, 4, 5, 10]);
        assert_eq!(decoded, "Scroll down.");

        // Contractions without spaces before apostrophe/suffix.
        let contraction = vocab.decode_tokens(&[6, 7, 8, 5]);
        assert_eq!(contraction, "don't.");

        // Only blank/special/whitespace tokens yield an empty string.
        assert_eq!(vocab.decode_tokens(&[0, 1, 2, 9, 10]), "");
        assert_eq!(vocab.decode_tokens(&[]), "");
    }

    #[test]
    fn vocab_parse_requires_blank_token() {
        let err = ParakeetVocab::parse("<unk> 0\n▁hello 1\n").unwrap_err();
        assert!(err.to_string().contains("<blk>"));
    }

    #[test]
    fn tdt_greedy_step_handles_duration_jumps_blank_advance_and_max_symbol_guard() {
        let vocab_size = 5;
        let blank_idx = 4;

        // 1. Blank with duration=4 jumps 4 frames and resets per-frame symbol count.
        let mut logits = vec![-1.0f32; vocab_size + TDT_DURATIONS.len()];
        logits[blank_idx as usize] = 5.0;
        logits[vocab_size + 4] = 9.0; // duration 4
        let d =
            tdt_greedy_step(&logits, vocab_size, blank_idx, 10, 3, MAX_SYMBOLS_PER_STEP).unwrap();
        assert!(d.is_blank);
        assert_eq!(d.token_id, blank_idx);
        assert_eq!(d.duration, 4);
        assert_eq!(d.next_t, 14);
        assert_eq!(d.next_symbols_on_frame, 0);

        // 2. Blank with duration=0 MUST still advance t by 1 (never stalls/infinite-loops).
        logits.fill(-1.0);
        logits[blank_idx as usize] = 5.0;
        logits[vocab_size] = 9.0; // duration 0
        let d =
            tdt_greedy_step(&logits, vocab_size, blank_idx, 7, 2, MAX_SYMBOLS_PER_STEP).unwrap();
        assert!(d.is_blank);
        assert_eq!(d.duration, 0);
        assert_eq!(d.next_t, 8);
        assert_eq!(d.next_symbols_on_frame, 0);

        // 3. Non-blank with duration=3 jumps directly by 3 and resets symbols_on_frame.
        logits.fill(-1.0);
        logits[2] = 7.0;
        logits[vocab_size + 3] = 8.0; // duration 3
        let d =
            tdt_greedy_step(&logits, vocab_size, blank_idx, 5, 4, MAX_SYMBOLS_PER_STEP).unwrap();
        assert!(!d.is_blank);
        assert_eq!(d.token_id, 2);
        assert_eq!(d.duration, 3);
        assert_eq!(d.next_t, 8);
        assert_eq!(d.next_symbols_on_frame, 0);

        // 4. Non-blank with duration=0 stays on the same frame below MAX_SYMBOLS_PER_STEP...
        logits.fill(-1.0);
        logits[1] = 6.0;
        logits[vocab_size] = 8.0; // duration 0
        let d =
            tdt_greedy_step(&logits, vocab_size, blank_idx, 5, 8, MAX_SYMBOLS_PER_STEP).unwrap();
        assert!(!d.is_blank);
        assert_eq!(d.token_id, 1);
        assert_eq!(d.duration, 0);
        assert_eq!(d.next_t, 5);
        assert_eq!(d.next_symbols_on_frame, 9);

        // 5. ...and forces t += 1 once MAX_SYMBOLS_PER_STEP (10) is hit!
        let d =
            tdt_greedy_step(&logits, vocab_size, blank_idx, 5, 9, MAX_SYMBOLS_PER_STEP).unwrap();
        assert!(!d.is_blank);
        assert_eq!(d.token_id, 1);
        assert_eq!(d.duration, 0);
        assert_eq!(d.next_t, 6);
        assert_eq!(d.next_symbols_on_frame, 0);

        // 6. Standard RNN-T logits without duration suffix still advance cleanly.
        let rnnt_blank = vec![0.0, 0.0, 0.0, 0.0, 3.0];
        let d = tdt_greedy_step(
            &rnnt_blank,
            vocab_size,
            blank_idx,
            2,
            0,
            MAX_SYMBOLS_PER_STEP,
        )
        .unwrap();
        assert!(d.is_blank);
        assert_eq!(d.duration, 1);
        assert_eq!(d.next_t, 3);

        // 7. Short logits buffer returns an explicit error rather than panicking.
        assert!(tdt_greedy_step(&[0.0; 3], vocab_size, blank_idx, 0, 0, 10).is_err());
    }

    #[test]
    fn empty_and_non_empty_waveform_padding_reuses_buffer() {
        let mut buf = Vec::with_capacity(8_192);
        assert!(!prepare_padded_waveform(&[], &mut buf));
        assert!(buf.is_empty());

        let speech = [0.25f32, -0.5, 0.75];
        assert!(prepare_padded_waveform(&speech, &mut buf));
        assert_eq!(buf.len(), LEADING_SILENCE_SAMPLES + speech.len());
        assert!(buf[..LEADING_SILENCE_SAMPLES].iter().all(|&s| s == 0.0));
        assert_eq!(&buf[LEADING_SILENCE_SAMPLES..], &speech);

        // Reusing with empty input clears cleanly without reallocating.
        let cap_before = buf.capacity();
        assert!(!prepare_padded_waveform(&[], &mut buf));
        assert!(buf.is_empty());
        assert_eq!(buf.capacity(), cap_before);
    }

    #[test]
    fn vocab_parsing_handles_unicode_and_malformed_lines() {
        let sample = "\
\n\
   \n\
malformed_without_id\n\
bad_id not_a_number\n\
<|de|> 0\n\
▁café 3\n\
▁über 5\n\
<blk> 7\n";
        let vocab = ParakeetVocab::parse(sample).unwrap();
        assert_eq!(vocab.len(), 8);
        assert_eq!(vocab.blank_idx(), 7);
        assert_eq!(vocab.decode_tokens(&[0, 3, 5, 7]), "café über");
    }

    #[test]
    fn tdt_greedy_step_handles_nan_logits_and_full_trajectory_termination() {
        let vocab_size = 4;
        let blank_idx = 3;

        // All-NaN logits fall back to blank and advance t by 1 cleanly.
        let nan_logits = vec![f32::NAN; vocab_size + TDT_DURATIONS.len()];
        let d = tdt_greedy_step(
            &nan_logits,
            vocab_size,
            blank_idx,
            4,
            2,
            MAX_SYMBOLS_PER_STEP,
        )
        .unwrap();
        assert!(d.is_blank);
        assert_eq!(d.next_t, 5);
        assert_eq!(d.next_symbols_on_frame, 0);

        // Simulated 12-frame sequence: 2x blank(dur=4) -> 2x token(dur=0) -> 1x token(dur=2) -> blank(dur=4).
        let encoded_len = 12usize;
        let mut t = 0usize;
        let mut sym = 0usize;
        let mut emitted = Vec::new();
        let mut steps = 0usize;
        let script: [(i32, usize); 6] = [(3, 4), (3, 4), (1, 0), (2, 0), (1, 2), (3, 4)];
        while t < encoded_len {
            let (tok, dur) = script[steps.min(script.len() - 1)];
            let mut logits = vec![-5.0f32; vocab_size + TDT_DURATIONS.len()];
            logits[tok as usize] = 5.0;
            logits[vocab_size + dur] = 5.0;
            let d = tdt_greedy_step(&logits, vocab_size, blank_idx, t, sym, MAX_SYMBOLS_PER_STEP)
                .unwrap();
            if !d.is_blank {
                emitted.push(d.token_id);
            }
            t = d.next_t;
            sym = d.next_symbols_on_frame;
            steps += 1;
            assert!(steps <= encoded_len * MAX_SYMBOLS_PER_STEP);
        }
        assert_eq!(emitted, vec![1, 2, 1]);
        assert_eq!(steps, 6, "TDT jumps should finish 12 frames in 6 steps");
    }

    #[test]
    fn argmax_f32_handles_empty_nan_infinities_and_ties() {
        assert_eq!(argmax_f32(&[]), None);
        assert_eq!(argmax_f32(&[f32::NAN, f32::NAN]), None);
        assert_eq!(argmax_f32(&[f32::NEG_INFINITY, f32::NEG_INFINITY]), Some(0));
        assert_eq!(argmax_f32(&[f32::NAN, f32::NEG_INFINITY]), Some(1));
        assert_eq!(argmax_f32(&[f32::NEG_INFINITY, f32::NAN]), Some(0));
        assert_eq!(argmax_f32(&[f32::NAN, 1.0, 2.0, 2.0]), Some(2));
        assert_eq!(argmax_f32(&[f32::INFINITY, 1.0]), Some(0));
        assert_eq!(argmax_f32(&[-10.0, -5.0, -7.0]), Some(1));
    }

    #[test]
    fn load_rejects_missing_model_directory() {
        let missing = std::env::temp_dir().join(format!(
            "skystrike_fast_parakeet_missing_{}",
            std::process::id()
        ));
        let err = FastParakeetV3::load(&missing)
            .err()
            .expect("missing directory must fail");
        assert!(err.to_string().contains("vocab"));
    }

    #[test]
    #[ignore = "requires cached Parakeet V3 INT8 model and ONNX Runtime"]
    fn live_fast_parakeet_release_benchmark() {
        #[cfg(windows)]
        use std::time::Instant;
        #[cfg(windows)]
        use transcribe_rs::onnx::Quantization;
        #[cfg(windows)]
        use transcribe_rs::onnx::parakeet::{ParakeetModel, ParakeetParams};

        let root = crate::models::default_models_root();
        let model_dir =
            crate::models::model_dir(&root, crate::models::VoiceModelId::ParakeetV3Int8);
        assert!(
            model_dir.join(ENCODER_FILE).is_file(),
            "Cached Parakeet V3 model missing at {}",
            model_dir.display()
        );
        crate::models::ensure_ort_for_root(&root).unwrap();

        #[cfg(windows)]
        let t_load = Instant::now();
        let mut fast = FastParakeetV3::load(&model_dir).unwrap();
        #[cfg(windows)]
        let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(fast.transcribe_samples(&[]).unwrap(), "");
        let warmup_text = fast.transcribe_samples(&[0.0; 16_000]).unwrap();
        assert!(
            warmup_text.is_empty(),
            "silence warmup should decode empty, got {warmup_text:?}"
        );

        #[cfg(windows)]
        {
            let phrases = [
                ("Scroll down.", "scroll down"),
                ("Open Discord and send a message to Alex.", "open discord"),
            ];
            let mut clips: Vec<(&str, &str, Vec<f32>)> = Vec::new();
            for (phrase, expected) in phrases {
                let (rate, pcm) = crate::tts::synthesize_text_to_pcm16(phrase, None).unwrap();
                let resampled = crate::wasapi::resample_mono_i16(&pcm, rate, 16_000);
                let f32_audio = crate::engine::prepare_stt_audio(&resampled);
                clips.push((phrase, expected, f32_audio));
            }

            eprintln!(
                "FastParakeetV3 loaded in {load_ms:.1} ms (threads={:?})",
                fast.thread_config()
            );
            for (phrase, expected, audio) in &clips {
                let dur_ms = (audio.len() as f64 / 16_000.0) * 1000.0;
                // Warm run + 3 timed runs
                let _ = fast.transcribe_samples(audio).unwrap();
                let mut times = Vec::new();
                let mut last_text = String::new();
                for _ in 0..3 {
                    let start = Instant::now();
                    last_text = fast.transcribe_samples(audio).unwrap();
                    times.push(start.elapsed().as_secs_f64() * 1000.0);
                }
                times.sort_by(|a, b| a.total_cmp(b));
                let median_ms = times[times.len() / 2];
                eprintln!(
                    "FastParakeetV3 [{dur_ms:.0} ms audio] median={median_ms:.1} ms (runs={times:.1?}) text={last_text:?} (src={phrase:?})"
                );
                assert!(
                    last_text.to_lowercase().contains(expected),
                    "FastParakeetV3 mismatch: got {last_text:?}, expected substring {expected:?}"
                );
            }

            // Apples-to-apples comparison against legacy transcribe-rs ParakeetModel on CPU.
            transcribe_rs::set_ort_accelerator(transcribe_rs::OrtAccelerator::CpuOnly);
            let mut legacy = ParakeetModel::load(&model_dir, &Quantization::Int8).unwrap();
            let _ = legacy
                .transcribe_with(&[0.0; 16_000], &ParakeetParams::default())
                .unwrap();
            for (phrase, _expected, audio) in &clips {
                let dur_ms = (audio.len() as f64 / 16_000.0) * 1000.0;
                let _ = legacy
                    .transcribe_with(audio, &ParakeetParams::default())
                    .unwrap();
                let mut times = Vec::new();
                let mut last_text = String::new();
                for _ in 0..3 {
                    let start = Instant::now();
                    last_text = legacy
                        .transcribe_with(audio, &ParakeetParams::default())
                        .unwrap()
                        .text;
                    times.push(start.elapsed().as_secs_f64() * 1000.0);
                }
                times.sort_by(|a, b| a.total_cmp(b));
                let median_ms = times[times.len() / 2];
                eprintln!(
                    "Legacy transcribe-rs [{dur_ms:.0} ms audio] median={median_ms:.1} ms (runs={times:.1?}) text={last_text:?} (src={phrase:?})"
                );
            }
        }
    }
}
