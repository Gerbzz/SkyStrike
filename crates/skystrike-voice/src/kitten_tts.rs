//! Pure-Rust **KittenTTS-2 Nano** neural Text-to-Speech engine (`24 kHz`, 17M params, INT8 ONNX).
//!
//! Runs 100% locally on CPU via ONNX Runtime (`ort`, `load-dynamic`) with **zero `espeak-ng`**,
//! **zero Python**, and **zero GPU contention** during gaming. Uses KittenML's official
//! `KittenML/kitten-tts-2-nano` English package (`kitten_tts_2_nano_en.onnx`, `voices_en.npz`,
//! `vocab.json`, `cmu_misaki_us.json`), verified with pinned SHA-256 digests.

use std::borrow::Cow;
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use flate2::read::DeflateDecoder;
use ort::session::Session;
use ort::value::TensorRef;
use sha2::{Digest, Sha256};
use skyproto::transport::HttpKeepAlivePool;

use crate::VoiceError;
use crate::models::{default_models_root, ensure_ort_for_root, resolve_onnxruntime_dylib};
use crate::tts::TtsVoiceInfo;

/// Output PCM sample rate of KittenTTS-2 Nano (`24 kHz` mono).
pub const KITTEN_SAMPLE_RATE_HZ: u32 = 24_000;
/// Voice ID prefix distinguishing KittenTTS neural voices from Windows WinRT voice IDs.
pub const KITTEN_VOICE_PREFIX: &str = "kitten:";
/// Subdirectory under `%LOCALAPPDATA%\PWDS\SkyStrike\models\`.
pub const KITTEN_MODEL_SUBDIR: &str = "kitten-tts-2-nano";
/// Default natural neural voice selected when KittenTTS is installed.
pub const DEFAULT_KITTEN_VOICE_ID: &str = "kitten:danny";

const END_TOKEN_ID: i64 = 10;
const STYLE_DIM: usize = 256;
const MAX_TOKENS_PER_CHUNK: usize = 420;
const MAX_STYLE_ROWS: usize = 510;
const FADE_SAMPLES: usize = 120; // 5 ms @ 24 kHz
const INTER_CHUNK_GAP_SAMPLES: usize = 3_600; // 150 ms @ 24 kHz

/// Artifact descriptor for SHA-256 verified KittenTTS-2 Nano downloads.
#[derive(Debug, Clone, Copy)]
pub struct KittenArtifact {
    pub filename: &'static str,
    pub url: &'static str,
    pub expected_bytes: u64,
    pub expected_sha256: &'static str,
}

/// Official `KittenML/kitten-tts-2-nano` English INT8 files (~24.8 MiB total, Apache-2.0).
pub const KITTEN_EN_ARTIFACTS: &[KittenArtifact] = &[
    KittenArtifact {
        filename: "kitten_tts_2_nano_en.onnx",
        url: "https://huggingface.co/KittenML/kitten-tts-2-nano/resolve/main/kitten_tts_2_nano_en.onnx",
        expected_bytes: 17_364_795,
        expected_sha256: "3a63a18b3f5cb1dbd99d7f53cb60fdb995e23a21e98d21f9f32d378668dab98e",
    },
    KittenArtifact {
        filename: "voices_en.npz",
        url: "https://huggingface.co/KittenML/kitten-tts-2-nano/resolve/main/voices_en.npz",
        expected_bytes: 5_224_846,
        expected_sha256: "8dd673489b0130f23dd32d8c8b7cd49cf454cad029eaa6f0cd8c0f386c374e3e",
    },
    KittenArtifact {
        filename: "vocab.json",
        url: "https://huggingface.co/KittenML/kitten-tts-2-nano/resolve/main/vocab.json",
        expected_bytes: 1_313,
        expected_sha256: "f96ba7baac25095152c28d9d23bca33685cd7411aad802f9fb1c9a3d2b06d046",
    },
    KittenArtifact {
        filename: "cmu_misaki_us.json",
        url: "https://huggingface.co/KittenML/kitten-tts-2-nano/resolve/main/g2p/cmu_misaki_us.json",
        expected_bytes: 3_418_388,
        expected_sha256: "ae564e1a76df3501058a5ec99d135d016759c9475042fb6c3811374daee1ef04",
    },
];

/// Built-in English neural voices bundled inside `voices_en.npz`.
#[derive(Debug, Clone, Copy)]
pub struct KittenVoiceSpec {
    pub key: &'static str,
    pub display_name: &'static str,
    pub tagline: &'static str,
}

pub const KITTEN_EN_VOICES: &[KittenVoiceSpec] = &[
    KittenVoiceSpec {
        key: "danny",
        display_name: "Kitten · Danny",
        tagline: "Cheerful host · Male",
    },
    KittenVoiceSpec {
        key: "serena",
        display_name: "Kitten · Serena",
        tagline: "Gentle & clear · Female",
    },
    KittenVoiceSpec {
        key: "grace",
        display_name: "Kitten · Grace",
        tagline: "Warm & soothing · Female",
    },
    KittenVoiceSpec {
        key: "max",
        display_name: "Kitten · Max",
        tagline: "Energetic · Male",
    },
    KittenVoiceSpec {
        key: "iris",
        display_name: "Kitten · Iris",
        tagline: "Calm guide · Female",
    },
    KittenVoiceSpec {
        key: "vincent",
        display_name: "Kitten · Vincent",
        tagline: "Calm guide · Male",
    },
    KittenVoiceSpec {
        key: "martha",
        display_name: "Kitten · Martha",
        tagline: "Journalist · Female",
    },
    KittenVoiceSpec {
        key: "eleanor",
        display_name: "Kitten · Eleanor",
        tagline: "Storyteller · Female",
    },
    KittenVoiceSpec {
        key: "otis",
        display_name: "Kitten · Otis",
        tagline: "Deep & warm · Male",
    },
    KittenVoiceSpec {
        key: "edith",
        display_name: "Kitten · Edith",
        tagline: "Soft · Female",
    },
];

/// Returns `true` when `voice_id` addresses a KittenTTS neural voice (`kitten:<key>`).
pub fn is_kitten_voice_id(voice_id: &str) -> bool {
    voice_id.starts_with(KITTEN_VOICE_PREFIX)
}

/// Extracts the normalized KittenTTS voice key (`danny`, `serena`, ...) from `kitten:<key>`.
pub fn parse_kitten_voice_key(voice_id: &str) -> Option<&'static str> {
    let raw = voice_id.strip_prefix(KITTEN_VOICE_PREFIX)?;
    KITTEN_EN_VOICES
        .iter()
        .find(|v| v.key.eq_ignore_ascii_case(raw))
        .map(|v| v.key)
}

/// Returns the catalog of all 10 KittenTTS-2 Nano English neural voices.
pub fn kitten_voice_catalog() -> Vec<TtsVoiceInfo> {
    KITTEN_EN_VOICES
        .iter()
        .map(|v| TtsVoiceInfo {
            id: format!("{KITTEN_VOICE_PREFIX}{}", v.key),
            display_name: v.display_name.to_owned(),
            language: format!("Neural · {}", v.tagline),
        })
        .collect()
}

/// Canonical model directory: `<models_root>/kitten-tts-2-nano`.
pub fn kitten_model_dir(models_root: &Path) -> PathBuf {
    models_root.join(KITTEN_MODEL_SUBDIR)
}

/// Total expected download footprint in bytes (~24.8 MiB).
pub fn total_download_bytes() -> u64 {
    KITTEN_EN_ARTIFACTS.iter().map(|a| a.expected_bytes).sum()
}

/// Checks whether all required KittenTTS-2 Nano English artifacts are present on disk.
pub fn is_installed_in(models_root: &Path) -> bool {
    let dir = kitten_model_dir(models_root);
    KITTEN_EN_ARTIFACTS.iter().all(|a| {
        fs::metadata(dir.join(a.filename))
            .is_ok_and(|meta| meta.is_file() && meta.len() == a.expected_bytes)
    })
}

/// Checks whether KittenTTS-2 Nano AND ONNX Runtime are ready to run immediately.
pub fn is_ready_in(models_root: &Path) -> bool {
    is_installed_in(models_root) && resolve_onnxruntime_dylib(models_root).is_some()
}

/// Removes cached KittenTTS-2 Nano model files and drops any loaded ONNX session.
pub fn remove_installed_in(models_root: &Path) -> Result<(), VoiceError> {
    reset_cached_engine();
    let dir = kitten_model_dir(models_root);
    if dir.exists() {
        fs::remove_dir_all(&dir)
            .map_err(|e| VoiceError::Bridge(format!("Cannot remove KittenTTS files: {e}")))?;
    }
    Ok(())
}

/// Downloads and SHA-256 verifies all 4 KittenTTS-2 Nano English files into `models_root`.
/// Also ensures ONNX Runtime (`onnxruntime.dll`) is provisioned if not yet present.
pub async fn install_kitten_tts_to(models_root: &Path) -> Result<PathBuf, VoiceError> {
    if resolve_onnxruntime_dylib(models_root).is_none() {
        crate::models::download_onnxruntime_to(models_root, |_| {}).await?;
    }
    let dir = kitten_model_dir(models_root);
    fs::create_dir_all(&dir)
        .map_err(|e| VoiceError::Bridge(format!("Cannot create KittenTTS directory: {e}")))?;

    let pool = HttpKeepAlivePool::new();

    for art in KITTEN_EN_ARTIFACTS {
        let dst = dir.join(art.filename);
        if verify_file_sha256(&dst, art.expected_bytes, art.expected_sha256).is_ok() {
            continue;
        }
        let tmp = dir.join(format!("{}.part", art.filename));
        let client = pool
            .client_for(art.url)
            .await
            .map_err(|e| VoiceError::Bridge(format!("Cannot initialize HTTP client: {e}")))?;
        let resp =
            client.get(art.url).send().await.map_err(|e| {
                VoiceError::Bridge(format!("Download {} failed: {e}", art.filename))
            })?;
        if !resp.status().is_success() {
            return Err(VoiceError::Bridge(format!(
                "Download {} returned HTTP {}",
                art.filename,
                resp.status()
            )));
        }
        let bytes = resp
            .bytes()
            .await
            .map_err(|e| VoiceError::Bridge(format!("Read {} failed: {e}", art.filename)))?;
        if bytes.len() as u64 != art.expected_bytes {
            return Err(VoiceError::Bridge(format!(
                "Size mismatch for {}: got {} expected {}",
                art.filename,
                bytes.len(),
                art.expected_bytes
            )));
        }
        let digest = sha256_hex(&bytes);
        if digest != art.expected_sha256 {
            return Err(VoiceError::Bridge(format!(
                "SHA-256 mismatch for {}: got {digest}",
                art.filename
            )));
        }
        let mut f = File::create(&tmp)
            .map_err(|e| VoiceError::Bridge(format!("Cannot create {}: {e}", tmp.display())))?;
        f.write_all(&bytes)
            .and_then(|()| f.flush())
            .map_err(|e| VoiceError::Bridge(format!("Cannot write {}: {e}", tmp.display())))?;
        drop(f);
        if dst.exists() {
            let _ = fs::remove_file(&dst);
        }
        fs::rename(&tmp, &dst)
            .map_err(|e| VoiceError::Bridge(format!("Cannot finalize {}: {e}", dst.display())))?;
    }
    reset_cached_engine();
    Ok(dir)
}

fn sha256_hex(data: &[u8]) -> String {
    let digest = Sha256::digest(data);
    let mut out = String::with_capacity(64);
    for b in digest {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

fn verify_file_sha256(path: &Path, expected_bytes: u64, expected_hex: &str) -> Result<(), String> {
    let meta = fs::metadata(path).map_err(|e| e.to_string())?;
    if !meta.is_file() || meta.len() != expected_bytes {
        return Err("size mismatch".into());
    }
    let mut f = File::open(path).map_err(|e| e.to_string())?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 65_536];
    loop {
        let n = f.read(&mut buf).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let got: String = hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    if got == expected_hex {
        Ok(())
    } else {
        Err("sha256 mismatch".into())
    }
}

/// Synthesis telemetry returned alongside generated PCM16 samples.
#[derive(Debug, Clone, Copy)]
pub struct KittenSynthMetrics {
    pub synth_ms: f64,
    pub audio_ms: f64,
    pub chunks: usize,
}

struct VoicePack {
    rows: usize,
    data: Vec<f32>, // rows * STYLE_DIM
}

impl VoicePack {
    fn style_for_token_len(&self, token_len: usize) -> &[f32] {
        let row = token_len
            .saturating_sub(1)
            .min(self.rows.saturating_sub(1))
            .min(MAX_STYLE_ROWS - 1);
        let start = row * STYLE_DIM;
        &self.data[start..start + STYLE_DIM]
    }
}

/// Returns the tuned ONNX Runtime intra-op CPU thread count (`4..=8`) for low-latency
/// KittenTTS-2 Nano synthesis without saturating gaming or live audio threads.
pub fn recommended_intra_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .clamp(4, 8)
}

/// Loaded KittenTTS-2 Nano ONNX inference engine (CPU-only, zero GPU contention).
pub struct KittenTtsEngine {
    session: Session,
    voices: HashMap<String, VoicePack>,
    vocab: HashMap<char, i64>,
    cmu: HashMap<String, String>,
    model_dir: PathBuf,
    tokens_buf: Vec<i64>,
}

impl KittenTtsEngine {
    /// Loads `kitten_tts_2_nano_en.onnx`, `voices_en.npz`, `vocab.json`, and `cmu_misaki_us.json`
    /// from `models_root/kitten-tts-2-nano` using CPUExecutionProvider (`4..=8` intra-op threads).
    pub fn load_from_root(models_root: &Path) -> Result<Self, VoiceError> {
        let dir = kitten_model_dir(models_root);
        if !is_installed_in(models_root) {
            return Err(VoiceError::Bridge(
                "KittenTTS-2 Nano model files are not installed yet".into(),
            ));
        }
        ensure_ort_for_root(models_root)?;

        let vocab_raw = fs::read_to_string(dir.join("vocab.json"))
            .map_err(|e| VoiceError::Bridge(format!("Cannot read KittenTTS vocab.json: {e}")))?;
        let vocab = parse_vocab_json(&vocab_raw)?;

        let cmu_raw = fs::read_to_string(dir.join("cmu_misaki_us.json")).map_err(|e| {
            VoiceError::Bridge(format!("Cannot read KittenTTS cmu_misaki_us.json: {e}"))
        })?;
        let cmu: HashMap<String, String> = serde_json::from_str(&cmu_raw)
            .map_err(|e| VoiceError::Bridge(format!("Invalid cmu_misaki_us.json: {e}")))?;

        let npz_bytes = fs::read(dir.join("voices_en.npz"))
            .map_err(|e| VoiceError::Bridge(format!("Cannot read voices_en.npz: {e}")))?;
        let voices = parse_voices_npz(&npz_bytes)?;

        let model_path = dir.join("kitten_tts_2_nano_en.onnx");
        let intra_threads = recommended_intra_threads();
        let mut builder = Session::builder()
            .map_err(|e| VoiceError::Bridge(format!("Cannot create KittenTTS ORT builder: {e}")))?
            .with_intra_threads(intra_threads)
            .map_err(|e| VoiceError::Bridge(format!("Cannot configure KittenTTS threads: {e}")))?
            .with_inter_threads(1)
            .map_err(|e| {
                VoiceError::Bridge(format!("Cannot configure KittenTTS inter-threads: {e}"))
            })?;
        let session = builder.commit_from_file(&model_path).map_err(|e| {
            VoiceError::Bridge(format!(
                "Cannot initialize KittenTTS ONNX session from {}: {e}",
                model_path.display()
            ))
        })?;

        Ok(Self {
            session,
            voices,
            vocab,
            cmu,
            model_dir: dir,
            tokens_buf: Vec::with_capacity(MAX_STYLE_ROWS),
        })
    }

    /// Synthesizes English `text` using `voice_key` (`"danny"`, `"serena"`, ...) at `speed` (`1.0` default).
    pub fn synthesize_pcm16(
        &mut self,
        text: &str,
        voice_key: &str,
        speed: f32,
    ) -> Result<(Vec<i16>, KittenSynthMetrics), VoiceError> {
        let started = Instant::now();
        let key: Cow<'_, str> = if self.voices.contains_key(voice_key) {
            Cow::Borrowed(voice_key)
        } else {
            let lower = voice_key.to_ascii_lowercase();
            if !self.voices.contains_key(&lower) {
                return Err(VoiceError::AudioDevice(format!(
                    "Unknown KittenTTS voice '{voice_key}'"
                )));
            }
            Cow::Owned(lower)
        };
        let speed = speed.clamp(0.65, 1.5);
        let chunks = phonemize_and_chunk(text, &self.cmu, &self.vocab);
        if chunks.is_empty() {
            return Ok((
                Vec::new(),
                KittenSynthMetrics {
                    synth_ms: 0.0,
                    audio_ms: 0.0,
                    chunks: 0,
                },
            ));
        }

        let mut pcm16: Vec<i16> = Vec::new();
        let chunk_count = chunks.len();
        for (idx, token_ids) in chunks.into_iter().enumerate() {
            self.run_chunk_into_pcm16(&key, &token_ids, speed, idx == 0, &mut pcm16)?;
        }

        let audio_ms = (pcm16.len() as f64 / f64::from(KITTEN_SAMPLE_RATE_HZ)) * 1000.0;
        let synth_ms = started.elapsed().as_secs_f64() * 1000.0;
        Ok((
            pcm16,
            KittenSynthMetrics {
                synth_ms,
                audio_ms,
                chunks: chunk_count,
            },
        ))
    }

    fn run_chunk_into_pcm16(
        &mut self,
        voice_key: &str,
        phoneme_ids: &[i64],
        speed: f32,
        keep_start: bool,
        out: &mut Vec<i16>,
    ) -> Result<(), VoiceError> {
        let usable = &phoneme_ids[..phoneme_ids.len().min(MAX_STYLE_ROWS - 3)];
        self.tokens_buf.clear();
        self.tokens_buf.push(0);
        self.tokens_buf.extend_from_slice(usable);
        self.tokens_buf.push(END_TOKEN_ID);
        self.tokens_buf.push(0);

        let style_slice = self
            .voices
            .get(voice_key)
            .ok_or_else(|| VoiceError::AudioDevice(format!("Missing voice pack '{voice_key}'")))?
            .style_for_token_len(self.tokens_buf.len());
        let speed_arr = [speed];

        let ids_tensor = TensorRef::from_array_view((
            [1usize, self.tokens_buf.len()],
            self.tokens_buf.as_slice(),
        ))
        .map_err(|e| VoiceError::Bridge(format!("KittenTTS input_ids tensor error: {e}")))?;
        let style_tensor = TensorRef::from_array_view(([1usize, STYLE_DIM], style_slice))
            .map_err(|e| VoiceError::Bridge(format!("KittenTTS style tensor error: {e}")))?;
        let speed_tensor = TensorRef::from_array_view(([1usize], speed_arr.as_slice()))
            .map_err(|e| VoiceError::Bridge(format!("KittenTTS speed tensor error: {e}")))?;

        let outputs = self
            .session
            .run(ort::inputs![
                "input_ids" => ids_tensor,
                "style" => style_tensor,
                "speed" => speed_tensor,
            ])
            .map_err(|e| VoiceError::Bridge(format!("KittenTTS inference failed: {e}")))?;

        let (_, wav_slice) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| VoiceError::Bridge(format!("KittenTTS waveform output error: {e}")))?;

        let duration_bounds = if outputs.len() > 1 {
            if let Ok((_, d_i64)) = outputs[1].try_extract_tensor::<i64>() {
                summarize_durations_i64(d_i64)
            } else if let Ok((_, d_f32)) = outputs[1].try_extract_tensor::<f32>() {
                summarize_durations_f32(d_f32)
            } else {
                None
            }
        } else {
            None
        };

        postprocess_chunk_into_pcm16(wav_slice, duration_bounds, keep_start, out);
        Ok(())
    }
}

fn summarize_durations_i64(durations: &[i64]) -> Option<(i64, i64, i64)> {
    if durations.len() < 2 {
        return None;
    }
    let total = durations.iter().copied().sum::<i64>().max(1);
    Some((durations[0], durations[durations.len() - 1], total))
}

fn summarize_durations_f32(durations: &[f32]) -> Option<(i64, i64, i64)> {
    if durations.len() < 2 {
        return None;
    }
    let first = durations[0].round() as i64;
    let last = durations[durations.len() - 1].round() as i64;
    let total = durations
        .iter()
        .map(|&v| v.round() as i64)
        .sum::<i64>()
        .max(1);
    Some((first, last, total))
}

fn trim_bounds(
    raw_len: usize,
    duration_bounds: Option<(i64, i64, i64)>,
    keep_start: bool,
) -> (usize, usize) {
    if raw_len == 0 {
        return (0, 0);
    }
    let mut start = 0usize;
    let mut end = raw_len;
    if let Some((first_dur, last_dur, total)) = duration_bounds {
        let spf = ((raw_len as f64 / total as f64).round() as usize).max(1);
        let lead = if keep_start {
            0
        } else {
            (first_dur - 1).max(0) as usize * spf
        };
        let trail = (last_dur - 1).max(0) as usize * spf;
        if lead + trail + spf < raw_len {
            start = lead;
            end = raw_len - trail;
        }
    }
    (start, end)
}

#[inline]
fn clamp_finite(sample: f32) -> f32 {
    if sample.is_finite() {
        sample.clamp(-1.0, 1.0)
    } else {
        0.0
    }
}

fn postprocess_chunk_into_pcm16(
    raw: &[f32],
    duration_bounds: Option<(i64, i64, i64)>,
    keep_start: bool,
    out: &mut Vec<i16>,
) {
    let (start, end) = trim_bounds(raw.len(), duration_bounds, keep_start);
    let slice = &raw[start..end];
    if slice.is_empty() {
        return;
    }
    let gap = if out.is_empty() {
        0
    } else {
        INTER_CHUNK_GAP_SAMPLES
    };
    let len = slice.len();
    out.reserve(gap + len);
    if gap > 0 {
        out.resize(out.len() + gap, 0);
    }

    let fade = FADE_SAMPLES.min(len / 8);
    if fade > 1 {
        let inv_denom = 1.0 / (fade - 1) as f32;
        for (i, &s) in slice[..fade].iter().enumerate() {
            let gained = clamp_finite(s) * (i as f32 * inv_denom);
            out.push((gained * 32_767.0).round() as i16);
        }
        for &s in &slice[fade..len - fade] {
            out.push((clamp_finite(s) * 32_767.0).round() as i16);
        }
        for (offset, &s) in slice[len - fade..].iter().enumerate() {
            let gained = clamp_finite(s) * ((fade - 1 - offset) as f32 * inv_denom);
            out.push((gained * 32_767.0).round() as i16);
        }
    } else {
        for &s in slice {
            out.push((clamp_finite(s) * 32_767.0).round() as i16);
        }
    }
}

#[cfg(test)]
fn postprocess_chunk(raw: &[f32], durations: &[i64], keep_start: bool) -> Vec<f32> {
    let (start, end) = trim_bounds(raw.len(), summarize_durations_i64(durations), keep_start);
    let mut out: Vec<f32> = raw[start..end].iter().map(|&s| clamp_finite(s)).collect();
    let fade = FADE_SAMPLES.min(out.len() / 8);
    if fade > 1 {
        let denom = (fade - 1) as f32;
        for i in 0..fade {
            let gain = i as f32 / denom;
            out[i] *= gain;
            let tail = out.len() - 1 - i;
            out[tail] *= gain;
        }
    }
    out
}

/// Core instant-response phrases pre-synthesized into the `0 ms` RAM PCM clip bank.
pub const COMMON_KITTEN_CLIPS: &[&str] = &[
    "This one?",
    "On it.",
    "Done.",
    "Stopped.",
    "Paused.",
    "Listening.",
    "Got it.",
    "Scrolled.",
];

type StaticClipBank = HashMap<(String, String), (Vec<i16>, u32)>;

fn static_clip_bank() -> &'static Mutex<StaticClipBank> {
    static BANK: OnceLock<Mutex<StaticClipBank>> = OnceLock::new();
    BANK.get_or_init(|| Mutex::new(HashMap::new()))
}

fn canonical_clip_voice_key(voice_id: &str) -> Option<&'static str> {
    let trimmed = voice_id.trim();
    parse_kitten_voice_key(trimmed).or_else(|| {
        KITTEN_EN_VOICES
            .iter()
            .find(|v| v.key.eq_ignore_ascii_case(trimmed))
            .map(|v| v.key)
    })
}

fn normalize_clip_phrase(text: &str) -> String {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let mut out = String::with_capacity(trimmed.len());
    let mut prev_space = false;
    for ch in trimmed.chars() {
        if ch.is_whitespace() {
            if !prev_space && !out.is_empty() {
                out.push(' ');
                prev_space = true;
            }
        } else {
            for lc in ch.to_lowercase() {
                out.push(lc);
            }
            prev_space = false;
        }
    }
    out.trim_end_matches(|c: char| c.is_whitespace() || c == '.')
        .to_owned()
}

/// Looks up a pre-synthesized PCM16 clip (`(pcm16, sample_rate_hz)`) in the `0 ms` RAM
/// static clip bank for a KittenTTS voice and normalized phrase.
pub fn lookup_cached_tts_clip(voice_id: &str, text: &str) -> Option<(Vec<i16>, u32)> {
    let voice_key = canonical_clip_voice_key(voice_id)?;
    let normalized = normalize_clip_phrase(text);
    if normalized.is_empty() {
        return None;
    }
    let bank = static_clip_bank().lock().ok()?;
    bank.get(&(voice_key.to_owned(), normalized)).cloned()
}

fn store_cached_tts_clip(voice_key: &str, text: &str, pcm: Vec<i16>, sample_rate_hz: u32) {
    if pcm.is_empty() || sample_rate_hz == 0 {
        return;
    }
    let normalized = normalize_clip_phrase(text);
    if normalized.is_empty() {
        return;
    }
    if let Ok(mut bank) = static_clip_bank().lock() {
        bank.insert((voice_key.to_owned(), normalized), (pcm, sample_rate_hz));
    }
}

fn populate_common_clips_best_effort(models_root: &Path, voice_key: &str) {
    if !is_ready_in(models_root) {
        return;
    }
    let expected_dir = kitten_model_dir(models_root);
    for &phrase in COMMON_KITTEN_CLIPS {
        if lookup_cached_tts_clip(voice_key, phrase).is_some() {
            continue;
        }
        // Acquire and release the engine lock per phrase so live user replies are never starved.
        let synth = {
            let Ok(mut guard) = global_engine_slot().lock() else {
                return;
            };
            let need_reload = guard
                .as_ref()
                .is_none_or(|engine| engine.model_dir != expected_dir);
            if need_reload {
                let Ok(loaded) = KittenTtsEngine::load_from_root(models_root) else {
                    return;
                };
                *guard = Some(loaded);
            }
            let Some(engine) = guard.as_mut() else {
                return;
            };
            engine.synthesize_pcm16(phrase, voice_key, 1.0)
        };
        if let Ok((pcm, _metrics)) = synth {
            store_cached_tts_clip(voice_key, phrase, pcm, KITTEN_SAMPLE_RATE_HZ);
        }
    }
}

/// Synthesizes and caches [`COMMON_KITTEN_CLIPS`] for `voice_id` on a background thread
/// (non-blocking, best-effort) so frequent confirmations play with `0 ms` ONNX latency.
pub fn prewarm_common_kitten_clips(voice_id: &str) {
    let Some(voice_key) = canonical_clip_voice_key(voice_id) else {
        return;
    };
    let root = default_models_root();
    if !is_ready_in(&root) {
        return;
    }
    let _ = std::thread::Builder::new()
        .name("skystrike-kitten-clip-bank".into())
        .spawn(move || {
            populate_common_clips_best_effort(&root, voice_key);
        });
}

fn global_engine_slot() -> &'static Mutex<Option<KittenTtsEngine>> {
    static ENGINE: OnceLock<Mutex<Option<KittenTtsEngine>>> = OnceLock::new();
    ENGINE.get_or_init(|| Mutex::new(None))
}

/// Drops the cached ONNX session and clears the RAM clip bank (e.g. after model reinstall or removal).
pub fn reset_cached_engine() {
    if let Ok(mut guard) = global_engine_slot().lock() {
        *guard = None;
    }
    if let Ok(mut bank) = static_clip_bank().lock() {
        bank.clear();
    }
}

/// Pre-loads the KittenTTS-2 Nano ONNX session and voice pack on a low-priority background
/// thread at app startup so the very first spoken reply or voice preview has zero load wait,
/// then populates the `0 ms` RAM static clip bank in the background (best-effort).
pub fn prewarm_background(models_root: PathBuf) {
    if !is_ready_in(&models_root) {
        return;
    }
    let _ = std::thread::Builder::new()
        .name("skystrike-kitten-prewarm".into())
        .spawn(move || {
            let expected_dir = kitten_model_dir(&models_root);
            let warmup_voice = {
                let Ok(mut guard) = global_engine_slot().lock() else {
                    return;
                };
                if guard
                    .as_ref()
                    .is_some_and(|engine| engine.model_dir == expected_dir)
                {
                    guard.as_ref().and_then(|engine| {
                        if engine.voices.contains_key("danny") {
                            Some("danny".to_owned())
                        } else {
                            engine.voices.keys().next().cloned()
                        }
                    })
                } else if let Ok(mut engine) = KittenTtsEngine::load_from_root(&models_root) {
                    // Run a tiny 1-token warmup inference so the very first spoken reply
                    // avoids a cold ORT JIT / arena allocation stall.
                    let voice_key = if engine.voices.contains_key("danny") {
                        Some("danny".to_owned())
                    } else {
                        engine.voices.keys().next().cloned()
                    };
                    if let Some(ref vk) = voice_key {
                        let warmup_token = engine
                            .vocab
                            .get(&'.')
                            .or_else(|| engine.vocab.get(&'a'))
                            .or_else(|| engine.vocab.get(&' '))
                            .copied()
                            .unwrap_or(16);
                        let mut scratch = Vec::new();
                        let _ = engine.run_chunk_into_pcm16(
                            vk,
                            &[warmup_token],
                            1.0,
                            true,
                            &mut scratch,
                        );
                    }
                    *guard = Some(engine);
                    voice_key
                } else {
                    None
                }
            };
            if let Some(voice_key) = warmup_voice {
                populate_common_clips_best_effort(&models_root, &voice_key);
            }
        });
}

fn resolve_voice_key(voice_id: &str) -> &'static str {
    parse_kitten_voice_key(voice_id)
        .or_else(|| {
            KITTEN_EN_VOICES
                .iter()
                .find(|v| v.key.eq_ignore_ascii_case(voice_id))
                .map(|v| v.key)
        })
        .unwrap_or("danny")
}

/// Synthesizes `text` via the process-cached KittenTTS-2 Nano engine, lazy-loading once on first use.
pub fn synthesize_pcm16_cached(
    text: &str,
    voice_id: &str,
    speed: f32,
) -> Result<(u32, Vec<i16>, KittenSynthMetrics), VoiceError> {
    let voice_key = resolve_voice_key(voice_id);
    let root = default_models_root();
    let expected_dir = kitten_model_dir(&root);

    let mut guard = global_engine_slot()
        .lock()
        .map_err(|_| VoiceError::Bridge("KittenTTS engine lock poisoned".into()))?;
    let need_reload = guard
        .as_ref()
        .is_none_or(|engine| engine.model_dir != expected_dir);
    if need_reload {
        *guard = Some(KittenTtsEngine::load_from_root(&root)?);
    }
    let engine = guard
        .as_mut()
        .ok_or_else(|| VoiceError::Bridge("KittenTTS engine unavailable".into()))?;
    let (pcm, metrics) = engine.synthesize_pcm16(text, voice_key, speed)?;
    Ok((KITTEN_SAMPLE_RATE_HZ, pcm, metrics))
}

/// Synthesizes `text` with `voice_id` (`"kitten:danny"`, `"danny"`, ...) on the warm
/// process-cached KittenTTS-2 Nano ONNX session.
pub fn synthesize_pcm16_with_voice(
    text: &str,
    voice_id: &str,
    speed: f32,
) -> Result<(u32, Vec<i16>, KittenSynthMetrics), VoiceError> {
    synthesize_pcm16_cached(text, voice_id, speed)
}

fn parse_vocab_json(raw: &str) -> Result<HashMap<char, i64>, VoiceError> {
    let map: HashMap<String, i64> = serde_json::from_str(raw)
        .map_err(|e| VoiceError::Bridge(format!("Invalid KittenTTS vocab.json: {e}")))?;
    let mut out = HashMap::with_capacity(map.len());
    for (k, v) in map {
        let mut chars = k.chars();
        if let (Some(c), None) = (chars.next(), chars.next()) {
            out.insert(c, v);
        }
    }
    Ok(out)
}

/// Parses a NumPy `.npz` (ZIP of `.npy` float32 `[rows, 256]` arrays) without external zip crates.
fn parse_voices_npz(bytes: &[u8]) -> Result<HashMap<String, VoicePack>, VoiceError> {
    let mut out = HashMap::new();
    let eocd_pos = find_eocd(bytes)
        .ok_or_else(|| VoiceError::Bridge("Invalid voices_en.npz: missing ZIP EOCD".into()))?;
    let cd_size = read_u32_le(bytes, eocd_pos + 12)? as usize;
    let cd_offset = read_u32_le(bytes, eocd_pos + 16)? as usize;
    let cd_end = cd_offset
        .checked_add(cd_size)
        .filter(|&end| end <= bytes.len())
        .ok_or_else(|| VoiceError::Bridge("Invalid voices_en.npz central directory".into()))?;

    let mut cursor = cd_offset;
    while cursor + 46 <= cd_end {
        if &bytes[cursor..cursor + 4] != b"PK\x01\x02" {
            break;
        }
        let method = read_u16_le(bytes, cursor + 10)?;
        let comp_size = read_u32_le(bytes, cursor + 20)? as usize;
        let name_len = read_u16_le(bytes, cursor + 28)? as usize;
        let extra_len = read_u16_le(bytes, cursor + 30)? as usize;
        let comment_len = read_u16_le(bytes, cursor + 32)? as usize;
        let local_offset = read_u32_le(bytes, cursor + 42)? as usize;

        let name_start = cursor + 46;
        let name_end = name_start + name_len;
        if name_end > cd_end {
            break;
        }
        let name = std::str::from_utf8(&bytes[name_start..name_end]).unwrap_or("");
        cursor = name_end + extra_len + comment_len;

        let Some(stem) = name.strip_suffix(".npy") else {
            continue;
        };
        if local_offset + 30 > bytes.len()
            || &bytes[local_offset..local_offset + 4] != b"PK\x03\x04"
        {
            return Err(VoiceError::Bridge(format!(
                "Corrupt ZIP local header for {name}"
            )));
        }
        let l_name_len = read_u16_le(bytes, local_offset + 26)? as usize;
        let l_extra_len = read_u16_le(bytes, local_offset + 28)? as usize;
        let data_start = local_offset + 30 + l_name_len + l_extra_len;
        let data_end = data_start
            .checked_add(comp_size)
            .filter(|&end| end <= bytes.len())
            .ok_or_else(|| VoiceError::Bridge(format!("Truncated ZIP payload for {name}")))?;

        let raw_npy = match method {
            0 => bytes[data_start..data_end].to_vec(),
            8 => {
                let mut dec = DeflateDecoder::new(&bytes[data_start..data_end]);
                let mut buf = Vec::new();
                dec.read_to_end(&mut buf)
                    .map_err(|e| VoiceError::Bridge(format!("DEFLATE error in {name}: {e}")))?;
                buf
            }
            other => {
                return Err(VoiceError::Bridge(format!(
                    "Unsupported ZIP compression method {other} for {name}"
                )));
            }
        };
        let pack = parse_npy_f32_style(&raw_npy, name)?;
        out.insert(stem.to_ascii_lowercase(), pack);
    }

    if out.is_empty() {
        return Err(VoiceError::Bridge(
            "voices_en.npz contained no voices".into(),
        ));
    }
    Ok(out)
}

fn find_eocd(bytes: &[u8]) -> Option<usize> {
    if bytes.len() < 22 {
        return None;
    }
    let min_pos = bytes.len().saturating_sub(65_557);
    for pos in (min_pos..=bytes.len() - 22).rev() {
        if &bytes[pos..pos + 4] == b"PK\x05\x06" {
            return Some(pos);
        }
    }
    None
}

fn read_u16_le(bytes: &[u8], off: usize) -> Result<u16, VoiceError> {
    let slice = bytes
        .get(off..off + 2)
        .ok_or_else(|| VoiceError::Bridge("Unexpected EOF reading u16".into()))?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_u32_le(bytes: &[u8], off: usize) -> Result<u32, VoiceError> {
    let slice = bytes
        .get(off..off + 4)
        .ok_or_else(|| VoiceError::Bridge("Unexpected EOF reading u32".into()))?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn parse_npy_f32_style(npy: &[u8], name: &str) -> Result<VoicePack, VoiceError> {
    if npy.len() < 12 || &npy[0..6] != b"\x93NUMPY" {
        return Err(VoiceError::Bridge(format!("Invalid .npy magic in {name}")));
    }
    let major = npy[6];
    let (header_len, header_start) = match major {
        1 => (read_u16_le(npy, 8)? as usize, 10usize),
        2 | 3 => (read_u32_le(npy, 8)? as usize, 12usize),
        v => {
            return Err(VoiceError::Bridge(format!(
                "Unsupported .npy version {v} in {name}"
            )));
        }
    };
    let data_start = header_start
        .checked_add(header_len)
        .filter(|&end| end <= npy.len())
        .ok_or_else(|| VoiceError::Bridge(format!("Truncated .npy header in {name}")))?;
    let header = std::str::from_utf8(&npy[header_start..data_start]).unwrap_or("");
    if !header.contains("<f4") && !header.contains("float32") {
        return Err(VoiceError::Bridge(format!(
            "Unsupported dtype in {name} (expected <f4): {header}"
        )));
    }
    let payload = &npy[data_start..];
    if !payload.len().is_multiple_of(4) {
        return Err(VoiceError::Bridge(format!(
            "Unaligned float32 payload in {name}"
        )));
    }
    let mut data = Vec::with_capacity(payload.len() / 4);
    for chunk in payload.as_chunks::<4>().0 {
        data.push(f32::from_le_bytes(*chunk));
    }
    if data.len() < STYLE_DIM || !data.len().is_multiple_of(STYLE_DIM) {
        return Err(VoiceError::Bridge(format!(
            "Unexpected style vector size {} in {name}",
            data.len()
        )));
    }
    let rows = data.len() / STYLE_DIM;
    Ok(VoicePack { rows, data })
}

// ---------------------------------------------------------------------------
// Zero-espeak pure-Rust English Text Normalization & Misaki IPA Phonemizer
// ---------------------------------------------------------------------------

fn phonemize_and_chunk(
    text: &str,
    cmu: &HashMap<String, String>,
    vocab: &HashMap<char, i64>,
) -> Vec<Vec<i64>> {
    let normalized = normalize_english_text(text);
    let sentences = split_sentences(&normalized);
    let mut chunks = Vec::new();
    let comma_id = vocab.get(&',').copied().unwrap_or(3);

    for sentence in sentences {
        let phonemes = phonemize_sentence(&sentence, cmu);
        let mut ids = Vec::with_capacity(phonemes.chars().count());
        for ch in phonemes.chars() {
            if let Some(&id) = vocab.get(&ch) {
                ids.push(id);
            } else if matches!(ch, '(' | ')') {
                ids.push(comma_id);
            }
        }
        if ids.is_empty() {
            continue;
        }
        if ids.len() <= MAX_TOKENS_PER_CHUNK {
            chunks.push(ids);
        } else {
            let space_id = vocab.get(&' ').copied().unwrap_or(16);
            let mut start = 0usize;
            while start < ids.len() {
                let mut end = (start + MAX_TOKENS_PER_CHUNK).min(ids.len());
                if end < ids.len()
                    && let Some(split) = ids[start..end].iter().rposition(|&id| id == space_id)
                    && split > 20
                {
                    end = start + split;
                }
                let slice = ids[start..end].to_vec();
                if !slice.is_empty() {
                    chunks.push(slice);
                }
                start = end;
                while start < ids.len() && ids[start] == space_id {
                    start += 1;
                }
            }
        }
    }
    chunks
}

pub(crate) fn normalize_english_text(raw: &str) -> String {
    let mut cleaned = String::with_capacity(raw.len() + 16);
    for ch in raw.chars() {
        match ch {
            '\u{2018}' | '\u{2019}' => cleaned.push('\''),
            '\u{201C}' | '\u{201D}' => cleaned.push('"'),
            '\u{2013}' | '\u{2014}' => cleaned.push_str(", "),
            '\u{2026}' => cleaned.push_str("..."),
            '*' | '`' | '_' | '#' | '~' => {}
            '&' => cleaned.push_str(" and "),
            '%' => cleaned.push_str(" percent"),
            '+' => cleaned.push_str(" plus "),
            '/' => cleaned.push(' '),
            '\n' | '\r' | '\t' => cleaned.push(' '),
            c => cleaned.push(c),
        }
    }

    // Expand common technical / version / currency / number tokens cleanly.
    let mut out = Vec::new();
    for raw_tok in cleaned.split_whitespace() {
        let tok = raw_tok.trim();
        if tok.is_empty() {
            continue;
        }
        if let Some(rest) = tok.strip_prefix('$') {
            let clean_num = rest.trim_end_matches(['.', ',', '!', '?']);
            if let Ok(val) = clean_num.replace(',', "").parse::<u64>() {
                out.push(number_to_words(val));
                out.push(if val == 1 {
                    "dollar".into()
                } else {
                    "dollars".into()
                });
                continue;
            }
        }
        if let Some(ver) = tok
            .strip_prefix('v')
            .or_else(|| tok.strip_prefix('V'))
            .filter(|s| s.contains('.') && s.chars().all(|c| c.is_ascii_digit() || c == '.'))
        {
            out.push("version".into());
            let parts: Vec<String> = ver
                .split('.')
                .filter(|p| !p.is_empty())
                .map(|p| {
                    p.parse::<u64>()
                        .map(number_to_words)
                        .unwrap_or_else(|_| p.to_owned())
                })
                .collect();
            out.push(parts.join(" point "));
            continue;
        }
        match tok.to_ascii_lowercase().as_str() {
            "mr." => out.push("mister".into()),
            "mrs." => out.push("missus".into()),
            "ms." => out.push("miz".into()),
            "dr." => out.push("doctor".into()),
            "vs." | "vs" => out.push("versus".into()),
            "e.g." => out.push("for example".into()),
            "i.e." => out.push("that is".into()),
            "etc." => out.push("et cetera".into()),
            _ => out.push(expand_numbers_in_token(tok)),
        }
    }
    out.join(" ")
}

fn expand_numbers_in_token(tok: &str) -> String {
    let lead_end = tok.find(|c: char| c.is_alphanumeric()).unwrap_or(tok.len());
    let trail_start = tok
        .rfind(|c: char| c.is_alphanumeric())
        .map_or(lead_end, |i| {
            i + tok[i..].chars().next().map_or(0, char::len_utf8)
        });
    if lead_end >= trail_start {
        return tok.to_owned();
    }
    let prefix = &tok[..lead_end];
    let core = &tok[lead_end..trail_start];
    let suffix = &tok[trail_start..];

    let no_commas = core.replace(',', "");
    if let Ok(n) = no_commas.parse::<u64>() {
        return format!("{prefix}{}{suffix}", number_to_words(n));
    }
    if let Some((a, b)) = no_commas.split_once('.')
        && let (Ok(int_part), true) = (
            a.parse::<u64>(),
            !b.is_empty() && b.chars().all(|c| c.is_ascii_digit()),
        )
    {
        let frac: Vec<&str> = b.chars().map(digit_word).collect();
        return format!(
            "{prefix}{} point {}{suffix}",
            number_to_words(int_part),
            frac.join(" ")
        );
    }
    if let Some(stem) = core.strip_suffix("ms")
        && let Ok(n) = stem.parse::<u64>()
    {
        return format!("{prefix}{} milliseconds{suffix}", number_to_words(n));
    }
    if let Some(stem) = core.strip_suffix("MB")
        && let Ok(n) = stem.parse::<u64>()
    {
        return format!("{prefix}{} megabytes{suffix}", number_to_words(n));
    }
    if let Some(stem) = core.strip_suffix("kHz")
        && let Ok(n) = stem.parse::<u64>()
    {
        return format!("{prefix}{} kilohertz{suffix}", number_to_words(n));
    }
    tok.to_owned()
}

fn digit_word(d: char) -> &'static str {
    match d {
        '0' => "zero",
        '1' => "one",
        '2' => "two",
        '3' => "three",
        '4' => "four",
        '5' => "five",
        '6' => "six",
        '7' => "seven",
        '8' => "eight",
        '9' => "nine",
        _ => "",
    }
}

fn number_to_words(n: u64) -> String {
    const ONES: [&str; 20] = [
        "zero",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
        "eleven",
        "twelve",
        "thirteen",
        "fourteen",
        "fifteen",
        "sixteen",
        "seventeen",
        "eighteen",
        "nineteen",
    ];
    const TENS: [&str; 10] = [
        "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
    ];

    if n < 20 {
        return ONES[n as usize].to_owned();
    }
    if n < 100 {
        let t = (n / 10) as usize;
        let r = (n % 10) as usize;
        return if r == 0 {
            TENS[t].to_owned()
        } else {
            format!("{} {}", TENS[t], ONES[r])
        };
    }
    if n < 1_000 {
        let h = n / 100;
        let r = n % 100;
        return if r == 0 {
            format!("{} hundred", ONES[h as usize])
        } else {
            format!("{} hundred {}", ONES[h as usize], number_to_words(r))
        };
    }
    if n < 1_000_000 {
        let th = n / 1_000;
        let r = n % 1_000;
        return if r == 0 {
            format!("{} thousand", number_to_words(th))
        } else {
            format!("{} thousand {}", number_to_words(th), number_to_words(r))
        };
    }
    // Large numbers: pronounce digit-by-digit cleanly.
    n.to_string()
        .chars()
        .map(digit_word)
        .collect::<Vec<_>>()
        .join(" ")
}

fn split_sentences(text: &str) -> Vec<String> {
    let mut sentences = Vec::new();
    let mut cur = String::new();
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        cur.push(c);
        if matches!(c, '.' | '!' | '?' | ';') {
            while chars
                .peek()
                .is_some_and(|&nc| matches!(nc, '.' | '!' | '?'))
            {
                if let Some(nc) = chars.next() {
                    cur.push(nc);
                }
            }
            let trimmed = cur.trim();
            if !trimmed.is_empty() {
                sentences.push(trimmed.to_owned());
            }
            cur.clear();
        }
    }
    let tail = cur.trim();
    if !tail.is_empty() {
        sentences.push(tail.to_owned());
    }
    sentences
}

fn phonemize_sentence(sentence: &str, cmu: &HashMap<String, String>) -> String {
    let mut out = String::with_capacity(sentence.len() * 2);
    let mut word = String::new();

    let flush_word = |w: &mut String, out: &mut String| {
        if w.is_empty() {
            return;
        }
        let ph = phonemize_word(w, cmu);
        if !ph.is_empty() {
            if !out.is_empty() && !out.ends_with([' ', '(', '"', '“']) {
                out.push(' ');
            }
            out.push_str(&ph);
        }
        w.clear();
    };

    for ch in sentence.chars() {
        if ch.is_alphabetic() || ch == '\'' || ch == '-' {
            word.push(ch);
        } else {
            flush_word(&mut word, &mut out);
            if matches!(ch, ',' | '.' | '!' | '?' | ';' | ':' | '—' | '…') {
                out.push(ch);
            }
        }
    }
    flush_word(&mut word, &mut out);
    out
}

fn tech_override(lower: &str) -> Option<&'static str> {
    match lower {
        "skystrike" => Some("skˈIstɹIk"),
        "demostrike" => Some("dˈɛmO stɹˈIk"),
        "filmstrike" => Some("fˈɪlm stɹˈIk"),
        "antigravity" => Some("ˌæntiɡɹˈævɪti"),
        "gemini" => Some("ʤˈɛmɪnˌI"),
        "kittentts" => Some("kˈɪtən tˈi tˈi ˈɛs"),
        "kitten" => Some("kˈɪtən"),
        "tts" => Some("tˈi tˈi ˈɛs"),
        "stt" => Some("ˈɛs tˈi tˈi"),
        "vad" => Some("vˈi ˈA dˈi"),
        "hud" => Some("hˈʌd"),
        "ui" => Some("jˈu ˈI"),
        "ux" => Some("jˈu ˈɛks"),
        "api" => Some("ˈA pˈi ˈI"),
        "url" => Some("jˈu ɑɹ ˈɛl"),
        "cpu" => Some("sˈi pˈi jˈu"),
        "gpu" => Some("ʤˈi pˈi jˈu"),
        "onnx" => Some("ˈɑnɪks"),
        "poe" => Some("pˈi ˈO ˈi"),
        "chrome" => Some("kɹˈOm"),
        "exile" => Some("ˈɛkzIl"),
        "cyclone" => Some("sˈIklOn"),
        "ok" | "okay" => Some("ˌOkˈA"),
        "i'm" => Some("ˈIm"),
        "don't" => Some("dˈOnt"),
        "can't" => Some("kˈænt"),
        "won't" => Some("wˈOnt"),
        "it's" => Some("ˈɪts"),
        "that's" => Some("ðˈæts"),
        "you're" => Some("jˈʊɹ"),
        "we're" => Some("wˈɪɹ"),
        "isn't" => Some("ˈɪzənt"),
        "didn't" => Some("dˈɪdənt"),
        "couldn't" => Some("kˈʊdənt"),
        "wouldn't" => Some("wˈʊdənt"),
        "shouldn't" => Some("ʃˈʊdənt"),
        "let's" => Some("lˈɛts"),
        _ => None,
    }
}

fn phonemize_word<'a>(raw_word: &str, cmu: &'a HashMap<String, String>) -> Cow<'a, str> {
    let trimmed = raw_word.trim_matches(|c| c == '\'' || c == '-');
    if trimmed.is_empty() {
        return Cow::Borrowed("");
    }
    let lower: Cow<'_, str> = if trimmed.bytes().all(|b| !b.is_ascii_uppercase()) {
        Cow::Borrowed(trimmed)
    } else {
        Cow::Owned(trimmed.to_ascii_lowercase())
    };

    if let Some(ov) = tech_override(&lower) {
        return Cow::Borrowed(ov);
    }
    if let Some(hit) = lookup_cmu(&lower, cmu) {
        return hit;
    }

    // Split hyphenated compounds (e.g. "voice-back", "dry-run").
    if trimmed.contains('-') {
        let mut joined = String::new();
        for part in trimmed.split('-').filter(|p| !p.is_empty()) {
            let ph = phonemize_word(part, cmu);
            if !ph.is_empty() {
                if !joined.is_empty() {
                    joined.push(' ');
                }
                joined.push_str(&ph);
            }
        }
        if !joined.is_empty() {
            return Cow::Owned(joined);
        }
    }

    // Split CamelCase identifiers (e.g. "SkyStrike", "OpenSky").
    if trimmed.chars().skip(1).any(|c| c.is_ascii_uppercase())
        && trimmed.chars().any(|c| c.is_ascii_lowercase())
    {
        let mut camel_parts = Vec::new();
        let mut cur = String::new();
        for ch in trimmed.chars() {
            if ch.is_ascii_uppercase() && !cur.is_empty() {
                camel_parts.push(cur);
                cur = String::new();
            }
            cur.push(ch);
        }
        if !cur.is_empty() {
            camel_parts.push(cur);
        }
        if camel_parts.len() > 1 {
            let mut joined = String::new();
            for part in &camel_parts {
                let ph = phonemize_word(part, cmu);
                if !ph.is_empty() {
                    if !joined.is_empty() {
                        joined.push(' ');
                    }
                    joined.push_str(&ph);
                }
            }
            if !joined.is_empty() {
                return Cow::Owned(joined);
            }
        }
    }

    // Short all-caps acronyms (2..=4 letters not found in CMUdict) -> spell letters.
    if trimmed.len() >= 2 && trimmed.len() <= 4 && trimmed.chars().all(|c| c.is_ascii_uppercase()) {
        return Cow::Owned(
            trimmed
                .chars()
                .filter_map(letter_phoneme)
                .collect::<Vec<_>>()
                .join(" "),
        );
    }

    // Fallback English grapheme-to-phoneme rules in Misaki IPA alphabet.
    Cow::Owned(fallback_g2p_en(&lower))
}

fn lookup_cmu<'a>(lower: &str, cmu: &'a HashMap<String, String>) -> Option<Cow<'a, str>> {
    if let Some(p) = cmu.get(lower) {
        return Some(Cow::Borrowed(p.as_str()));
    }
    if let Some(stem) = lower.strip_suffix("'s")
        && let Some(base) = cmu.get(stem)
    {
        return Some(Cow::Owned(append_plural_s(base)));
    }
    if let Some(stem) = lower.strip_suffix("es")
        && stem.len() > 2
        && let Some(base) = cmu.get(stem)
    {
        return Some(Cow::Owned(append_plural_s(base)));
    }
    if let Some(stem) = lower.strip_suffix('s')
        && stem.len() > 2
        && !lower.ends_with("ss")
        && let Some(base) = cmu.get(stem)
    {
        return Some(Cow::Owned(append_plural_s(base)));
    }
    if let Some(stem) = lower.strip_suffix("ed")
        && stem.len() > 2
        && let Some(base) = cmu.get(stem)
    {
        return Some(Cow::Owned(append_past_ed(base)));
    }
    if let Some(stem) = lower.strip_suffix("ing")
        && stem.len() > 2
        && let Some(base) = cmu.get(stem)
    {
        return Some(Cow::Owned(format!("{base}ɪŋ")));
    }
    None
}

fn append_plural_s(base: &str) -> String {
    match base.chars().last() {
        Some('p' | 't' | 'k' | 'f' | 'θ') => format!("{base}s"),
        Some('s' | 'z' | 'ʃ' | 'ʒ' | 'ʧ' | 'ʤ') => format!("{base}ᵻz"),
        _ => format!("{base}z"),
    }
}

fn append_past_ed(base: &str) -> String {
    match base.chars().last() {
        Some('t' | 'd') => format!("{base}ᵻd"),
        Some('p' | 'k' | 'f' | 's' | 'ʃ' | 'ʧ' | 'θ') => format!("{base}t"),
        _ => format!("{base}d"),
    }
}

fn letter_phoneme(c: char) -> Option<&'static str> {
    match c.to_ascii_uppercase() {
        'A' => Some("ˈA"),
        'B' => Some("bˈi"),
        'C' => Some("sˈi"),
        'D' => Some("dˈi"),
        'E' => Some("ˈi"),
        'F' => Some("ˈɛf"),
        'G' => Some("ʤˈi"),
        'H' => Some("ˈAʧ"),
        'I' => Some("ˈI"),
        'J' => Some("ʤˈA"),
        'K' => Some("kˈA"),
        'L' => Some("ˈɛl"),
        'M' => Some("ˈɛm"),
        'N' => Some("ˈɛn"),
        'O' => Some("ˈO"),
        'P' => Some("pˈi"),
        'Q' => Some("kjˈu"),
        'R' => Some("ˈɑɹ"),
        'S' => Some("ˈɛs"),
        'T' => Some("tˈi"),
        'U' => Some("jˈu"),
        'V' => Some("vˈi"),
        'W' => Some("dˈʌbəljˌu"),
        'X' => Some("ˈɛks"),
        'Y' => Some("wˈI"),
        'Z' => Some("zˈi"),
        _ => None,
    }
}

fn fallback_g2p_en(word: &str) -> String {
    let bytes = word.as_bytes();
    let mut out = String::with_capacity(word.len() * 2);
    let mut i = 0usize;
    let n = bytes.len();

    while i < n {
        let rem = &word[i..];
        if rem.starts_with("tion") {
            out.push_str("ʃən");
            i += 4;
        } else if rem.starts_with("sion") {
            out.push_str("ʒən");
            i += 4;
        } else if rem.starts_with("tch") {
            out.push('ʧ');
            i += 3;
        } else if rem.starts_with("igh") {
            out.push('I');
            i += 3;
        } else if rem.starts_with("sh") {
            out.push('ʃ');
            i += 2;
        } else if rem.starts_with("ch") {
            out.push('ʧ');
            i += 2;
        } else if rem.starts_with("th") {
            out.push('θ');
            i += 2;
        } else if rem.starts_with("ph") {
            out.push('f');
            i += 2;
        } else if rem.starts_with("ng") {
            out.push('ŋ');
            i += 2;
        } else if rem.starts_with("ck") {
            out.push('k');
            i += 2;
        } else if rem.starts_with("qu") {
            out.push_str("kw");
            i += 2;
        } else if rem.starts_with("wh") {
            out.push('w');
            i += 2;
        } else if rem.starts_with("ee") || rem.starts_with("ea") {
            out.push('i');
            i += 2;
        } else if rem.starts_with("oo") {
            out.push('u');
            i += 2;
        } else if rem.starts_with("ai") || rem.starts_with("ay") {
            out.push('A');
            i += 2;
        } else if rem.starts_with("oa") {
            out.push('O');
            i += 2;
        } else if rem.starts_with("ou") || rem.starts_with("ow") {
            out.push('W');
            i += 2;
        } else if rem.starts_with("oi") || rem.starts_with("oy") {
            out.push('Y');
            i += 2;
        } else if rem.starts_with("ar") {
            out.push_str("ɑɹ");
            i += 2;
        } else if rem.starts_with("er") || rem.starts_with("ir") || rem.starts_with("ur") {
            out.push('ɚ');
            i += 2;
        } else if rem.starts_with("or") {
            out.push_str("ɔɹ");
            i += 2;
        } else {
            let Some(c) = rem.chars().next() else {
                break;
            };
            let step = c.len_utf8();
            // Skip duplicate adjacent ASCII consonants (e.g. "tt" -> "t").
            if c.is_ascii_alphabetic()
                && !matches!(c, 'a' | 'e' | 'i' | 'o' | 'u')
                && i + 1 < n
                && bytes[i + 1] == bytes[i]
            {
                i += 1;
                continue;
            }
            match c {
                'a' => out.push('æ'),
                'b' => out.push('b'),
                'c' => {
                    if i + 1 < n && matches!(bytes[i + 1] as char, 'e' | 'i' | 'y') {
                        out.push('s');
                    } else {
                        out.push('k');
                    }
                }
                'd' => out.push('d'),
                'e' => {
                    if i + 1 < n {
                        out.push('ɛ');
                    }
                }
                'f' => out.push('f'),
                'g' => out.push('ɡ'),
                'h' => out.push('h'),
                'i' => out.push('ɪ'),
                'j' => out.push('ʤ'),
                'k' => out.push('k'),
                'l' => out.push('l'),
                'm' => out.push('m'),
                'n' => out.push('n'),
                'o' => out.push('ɑ'),
                'p' => out.push('p'),
                'q' => out.push('k'),
                'r' => out.push('ɹ'),
                's' => out.push('s'),
                't' => out.push('t'),
                'u' => out.push('ʌ'),
                'v' => out.push('v'),
                'w' => out.push('w'),
                'x' => out.push_str("ks"),
                'y' => out.push(if i == 0 { 'j' } else { 'i' }),
                'z' => out.push('z'),
                _ => {}
            }
            i += step;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn voice_catalog_and_ids_are_well_formed() {
        let voices = kitten_voice_catalog();
        assert_eq!(voices.len(), 10);
        assert_eq!(voices[0].id, DEFAULT_KITTEN_VOICE_ID);
        for v in &voices {
            assert!(is_kitten_voice_id(&v.id));
            assert!(parse_kitten_voice_key(&v.id).is_some());
        }
        assert!(!is_kitten_voice_id("HKEY_LOCAL_MACHINE\\David"));
        assert_eq!(parse_kitten_voice_key("kitten:SERENA"), Some("serena"));
    }

    #[test]
    fn normalizer_expands_versions_numbers_and_strips_markdown() {
        let norm = normalize_english_text("**SkyStrike** v0.4.2 ran in 45ms for $12!");
        assert!(norm.contains("SkyStrike"));
        assert!(norm.contains("version zero point four point two"));
        assert!(norm.contains("forty five milliseconds"));
        assert!(norm.contains("twelve dollars"));
        assert!(!norm.contains('*'));
    }

    #[test]
    fn phonemizer_uses_cmu_overrides_and_splits_camel_case() {
        let mut cmu = HashMap::new();
        cmu.insert("hello".into(), "həlˈO".into());
        cmu.insert("world".into(), "wˈɜɹld".into());
        cmu.insert("open".into(), "ˈOpən".into());
        cmu.insert("sky".into(), "skˈI".into());

        let mut vocab = HashMap::new();
        for (idx, ch) in " ,.!?;:həlˈOwɜɹdskIɪtən".chars().enumerate() {
            vocab.insert(ch, idx as i64 + 1);
        }

        let chunks = phonemize_and_chunk("Hello OpenSky, SkyStrike!", &cmu, &vocab);
        assert_eq!(chunks.len(), 1);
        assert!(chunks[0].len() > 8);
    }

    #[test]
    fn postprocess_trims_end_frames_and_applies_smooth_fades() {
        let raw = vec![0.8f32; 2400];
        let durations = vec![2i64, 10, 10, 2]; // total 24 -> 100 samples/frame
        let first = postprocess_chunk(&raw, &durations, true);
        // keep_start=true keeps lead; trail=(2-1)*100=100 trimmed -> 2300 samples
        assert_eq!(first.len(), 2300);
        assert!(first[0].abs() < 1e-4);
        assert!(first[first.len() - 1].abs() < 1e-4);
        assert!((first[500] - 0.8).abs() < 1e-4);

        let second = postprocess_chunk(&raw, &durations, false);
        // lead=100, trail=100 -> 2200 samples
        assert_eq!(second.len(), 2200);

        // Verify direct PCM16 postprocessing matches f32 postprocessing + inter-chunk gap.
        let mut pcm_direct = Vec::new();
        let bounds = summarize_durations_i64(&durations);
        postprocess_chunk_into_pcm16(&raw, bounds, true, &mut pcm_direct);
        assert_eq!(pcm_direct.len(), first.len());
        assert_eq!(pcm_direct[0], 0);
        assert_eq!(pcm_direct[pcm_direct.len() - 1], 0);
        assert!((i32::from(pcm_direct[500]) - (0.8 * 32_767.0_f32).round() as i32).abs() <= 1);

        postprocess_chunk_into_pcm16(&raw, bounds, false, &mut pcm_direct);
        assert_eq!(
            pcm_direct.len(),
            first.len() + INTER_CHUNK_GAP_SAMPLES + second.len()
        );
        assert!(
            pcm_direct[first.len()..first.len() + INTER_CHUNK_GAP_SAMPLES]
                .iter()
                .all(|&s| s == 0)
        );
    }

    #[test]
    fn fallback_g2p_handles_utf8_accented_words_without_panicking() {
        let cmu = HashMap::new();
        let mut vocab = HashMap::new();
        for (idx, ch) in " ,.!?;:kæfɛpɑmɪn".chars().enumerate() {
            vocab.insert(ch, idx as i64 + 1);
        }

        let cafe = fallback_g2p_en("café");
        let pokemon = fallback_g2p_en("pokémon");
        assert!(!cafe.is_empty());
        assert!(!pokemon.is_empty());

        let chunks = phonemize_and_chunk("café Pokémon", &cmu, &vocab);
        assert_eq!(chunks.len(), 1);
        assert!(!chunks[0].is_empty());
    }

    #[test]
    fn recommended_threads_clamps_within_low_latency_bounds() {
        let threads = recommended_intra_threads();
        assert!((4..=8).contains(&threads));
    }

    #[test]
    fn static_clip_bank_normalizes_phrases_and_isolates_voices() {
        assert_eq!(COMMON_KITTEN_CLIPS.len(), 8);
        assert_eq!(normalize_clip_phrase("  On   it.  "), "on it");
        assert_eq!(normalize_clip_phrase("This one?"), "this one?");
        assert_eq!(normalize_clip_phrase("   "), "");

        // Unknown / non-Kitten voice IDs must never collide with a Kitten voice pack.
        assert_eq!(canonical_clip_voice_key("HKEY_LOCAL_MACHINE\\David"), None);
        assert_eq!(canonical_clip_voice_key("kitten:SERENA"), Some("serena"));
        assert_eq!(canonical_clip_voice_key("otis"), Some("otis"));

        let probe_phrase = "Unit test clip bank probe.";
        let sample_pcm = vec![123i16, -456, 789];
        store_cached_tts_clip(
            "edith",
            probe_phrase,
            sample_pcm.clone(),
            KITTEN_SAMPLE_RATE_HZ,
        );

        // Equivalent voice prefix / casing / whitespace / trailing period all hit in RAM.
        assert_eq!(
            lookup_cached_tts_clip("kitten:EDITH", "  unit  test clip bank probe  "),
            Some((sample_pcm.clone(), KITTEN_SAMPLE_RATE_HZ))
        );
        // Different voice misses cleanly.
        assert_eq!(lookup_cached_tts_clip("kitten:danny", probe_phrase), None);
        // Non-Kitten voice misses cleanly.
        assert_eq!(lookup_cached_tts_clip("windows:edith", probe_phrase), None);
        // Question mark stays distinct from statement form.
        assert_eq!(
            lookup_cached_tts_clip("kitten:edith", "Unit test clip bank probe?"),
            None
        );

        // Clean up test entry without clearing unrelated entries.
        if let Ok(mut bank) = static_clip_bank().lock() {
            bank.remove(&("edith".to_owned(), normalize_clip_phrase(probe_phrase)));
        }
        assert_eq!(lookup_cached_tts_clip("kitten:edith", probe_phrase), None);
    }

    #[test]
    fn parses_stored_npz_voice_pack() {
        // Build minimal valid uncompressed ZIP containing one 2x256 float32 .npy entry.
        let mut npy = Vec::new();
        npy.extend_from_slice(b"\x93NUMPY\x01\x00");
        let hdr = "{'descr': '<f4', 'fortran_order': False, 'shape': (2, 256), }   \n";
        npy.extend_from_slice(&(hdr.len() as u16).to_le_bytes());
        npy.extend_from_slice(hdr.as_bytes());
        for i in 0..(2 * STYLE_DIM) {
            npy.extend_from_slice(&(i as f32 * 0.001).to_le_bytes());
        }

        let name = b"danny.npy";
        let mut zip = Vec::new();
        // Local file header
        zip.extend_from_slice(b"PK\x03\x04");
        zip.extend_from_slice(&20u16.to_le_bytes()); // version
        zip.extend_from_slice(&0u16.to_le_bytes()); // flags
        zip.extend_from_slice(&0u16.to_le_bytes()); // STORE
        zip.extend_from_slice(&0u16.to_le_bytes()); // mod time
        zip.extend_from_slice(&0u16.to_le_bytes()); // mod date
        zip.extend_from_slice(&0u32.to_le_bytes()); // crc
        zip.extend_from_slice(&(npy.len() as u32).to_le_bytes()); // comp
        zip.extend_from_slice(&(npy.len() as u32).to_le_bytes()); // uncomp
        zip.extend_from_slice(&(name.len() as u16).to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(name);
        zip.extend_from_slice(&npy);

        let cd_offset = zip.len() as u32;
        // Central directory header
        zip.extend_from_slice(b"PK\x01\x02");
        zip.extend_from_slice(&20u16.to_le_bytes());
        zip.extend_from_slice(&20u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes()); // STORE
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u32.to_le_bytes());
        zip.extend_from_slice(&(npy.len() as u32).to_le_bytes());
        zip.extend_from_slice(&(npy.len() as u32).to_le_bytes());
        zip.extend_from_slice(&(name.len() as u16).to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u32.to_le_bytes());
        zip.extend_from_slice(&0u32.to_le_bytes()); // local_offset
        zip.extend_from_slice(name);
        let cd_size = (zip.len() as u32) - cd_offset;

        // EOCD
        zip.extend_from_slice(b"PK\x05\x06");
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&1u16.to_le_bytes());
        zip.extend_from_slice(&1u16.to_le_bytes());
        zip.extend_from_slice(&cd_size.to_le_bytes());
        zip.extend_from_slice(&cd_offset.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());

        let voices = parse_voices_npz(&zip).unwrap();
        let pack = voices.get("danny").unwrap();
        assert_eq!(pack.rows, 2);
        assert_eq!(pack.style_for_token_len(1).len(), STYLE_DIM);
        assert!((pack.style_for_token_len(2)[0] - 0.256).abs() < 1e-4);
    }

    #[test]
    #[ignore = "requires installed KittenTTS-2 Nano model and onnxruntime.dll"]
    fn live_kitten_clause_streaming_cuts_ttfa() {
        let root = default_models_root();
        assert!(
            is_ready_in(&root),
            "KittenTTS not ready in {}",
            root.display()
        );
        let reply = "Opening Google Chrome now. Let me know what you want to search for.";
        let clauses = crate::tts::split_tts_clauses(reply);
        assert_eq!(clauses.len(), 2);

        // Warm the cached ONNX session once before measuring warm TTFA.
        let (rate0, pcm0, _m0) =
            synthesize_pcm16_with_voice("Ready.", DEFAULT_KITTEN_VOICE_ID, 1.0)
                .expect("warmup synth failed");
        assert_eq!(rate0, KITTEN_SAMPLE_RATE_HZ);
        assert!(!pcm0.is_empty());

        let (rate_full, pcm_full, m_full) =
            synthesize_pcm16_with_voice(reply, DEFAULT_KITTEN_VOICE_ID, 1.0)
                .expect("full reply synth failed");
        let (rate_c1, pcm_c1, m_c1) =
            synthesize_pcm16_with_voice(&clauses[0], DEFAULT_KITTEN_VOICE_ID, 1.0)
                .expect("clause #1 synth failed");
        let (rate_c2, pcm_c2, m_c2) =
            synthesize_pcm16_with_voice(&clauses[1], DEFAULT_KITTEN_VOICE_ID, 1.0)
                .expect("clause #2 synth failed");

        assert_eq!(rate_full, KITTEN_SAMPLE_RATE_HZ);
        assert_eq!(rate_c1, KITTEN_SAMPLE_RATE_HZ);
        assert_eq!(rate_c2, KITTEN_SAMPLE_RATE_HZ);
        assert!(!pcm_full.is_empty());
        assert!(!pcm_c1.is_empty());
        assert!(!pcm_c2.is_empty());
        eprintln!(
            "KittenTTS warm synth (intra_threads={}): full={:.1}ms ({:.0}ms audio), clause1={:.1}ms ({:.0}ms audio), clause2={:.1}ms ({:.0}ms audio), speedup={:.2}x",
            recommended_intra_threads(),
            m_full.synth_ms,
            m_full.audio_ms,
            m_c1.synth_ms,
            m_c1.audio_ms,
            m_c2.synth_ms,
            m_c2.audio_ms,
            m_full.synth_ms / m_c1.synth_ms.max(0.1),
        );
        assert!(
            m_c1.synth_ms < m_full.synth_ms,
            "expected clause #1 ({:.1}ms) faster than full reply ({:.1}ms)",
            m_c1.synth_ms,
            m_full.synth_ms
        );
    }
}
