//! Pure-Rust port of OpenSky's `app/audio.js` `PCM` `AudioWorkletProcessor`.
//!
//! Accumulates mono floating-point audio samples from `inputs[0][0]` at the
//! context's native sample rate, clamps and scales each sample using the exact
//! `Math.max(-1, Math.min(1, sample)) * 32767` -> `Int16Array` conversion, and
//! emits fixed 20 ms little-endian PCM16 blocks (`sample_rate / 50` samples,
//! `sample_rate / 25` bytes).

use crate::VoiceError;

/// Registered worklet processor name (`registerProcessor("pcm", PCM)`).
pub const PROCESSOR_NAME: &str = "pcm";

/// Duration of each emitted PCM16 block in milliseconds.
pub const BLOCK_DURATION_MS: u32 = 20;

/// Number of 20 ms blocks produced per second (`1000 / 20`).
pub const BLOCKS_PER_SECOND: u32 = 50;

/// Default capture sample rate used by OpenSky's audio bar when none is configured.
pub const DEFAULT_SAMPLE_RATE_HZ: u32 = 24_000;

/// Full-scale multiplier applied after clamping to `[-1.0, 1.0]`.
pub const PCM16_SCALE: f64 = 32_767.0;

/// Returns whether `sample_rate_hz` divides evenly into 20 ms blocks.
#[inline]
pub const fn is_valid_sample_rate(sample_rate_hz: u32) -> bool {
    sample_rate_hz > 0 && sample_rate_hz.is_multiple_of(BLOCKS_PER_SECOND)
}

/// Returns the number of mono PCM16 samples in one 20 ms block at `sample_rate_hz`.
#[inline]
pub const fn block_sample_len(sample_rate_hz: u32) -> usize {
    (sample_rate_hz / BLOCKS_PER_SECOND) as usize
}

/// Returns the byte length of one 20 ms little-endian PCM16 block (`sample_rate_hz / 25`).
#[inline]
pub const fn block_byte_len(sample_rate_hz: u32) -> usize {
    block_sample_len(sample_rate_hz) * size_of::<i16>()
}

/// Converts a floating-point audio sample to `i16` matching JavaScript's
/// `Int16Array` assignment `Math.max(-1, Math.min(1, sample)) * 32767`:
///
/// - `NaN` becomes `0`.
/// - Values are widened to `f64`, clamped to `[-1.0, 1.0]`, and multiplied by `32767.0`.
/// - Fractional values truncate toward zero (`-1.0` maps to `-32767`, not `-32768`).
#[inline]
pub fn f32_to_pcm16_js(sample: f32) -> i16 {
    if sample.is_nan() {
        return 0;
    }
    let clamped = f64::from(sample).clamp(-1.0, 1.0);
    (clamped * PCM16_SCALE) as i16
}

/// Encodes mono PCM16 samples as little-endian bytes into a newly allocated buffer.
pub fn samples_to_le_bytes(samples: &[i16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(std::mem::size_of_val(samples));
    samples_to_le_bytes_into(samples, &mut out);
    out
}

/// Appends mono PCM16 samples as little-endian bytes into `out`.
pub fn samples_to_le_bytes_into(samples: &[i16], out: &mut Vec<u8>) {
    out.reserve(std::mem::size_of_val(samples));
    for &sample in samples {
        out.extend_from_slice(&sample.to_le_bytes());
    }
}

/// Fixed 20 ms mono PCM16 chunker matching OpenSky's `PCM` `AudioWorkletProcessor`.
#[derive(Debug, Clone)]
pub struct PcmProcessor {
    sample_rate_hz: u32,
    chunk: Vec<i16>,
    offset: usize,
}

impl Default for PcmProcessor {
    fn default() -> Self {
        Self::new(DEFAULT_SAMPLE_RATE_HZ).expect("DEFAULT_SAMPLE_RATE_HZ is divisible by 50")
    }
}

impl PcmProcessor {
    /// Creates a new processor for an AudioContext running at `sample_rate_hz`.
    ///
    /// Returns [`VoiceError::Packetizer`] if `sample_rate_hz` is zero or not divisible
    /// by [`BLOCKS_PER_SECOND`] (50), preventing fractional 20 ms block lengths.
    pub fn new(sample_rate_hz: u32) -> Result<Self, VoiceError> {
        if !is_valid_sample_rate(sample_rate_hz) {
            return Err(VoiceError::Packetizer(format!(
                "invalid PCM processor sample rate {sample_rate_hz} Hz: must be non-zero and divisible by {BLOCKS_PER_SECOND}"
            )));
        }
        Ok(Self {
            sample_rate_hz,
            chunk: vec![0i16; block_sample_len(sample_rate_hz)],
            offset: 0,
        })
    }

    /// Configured native sample rate in Hz.
    #[inline]
    pub const fn sample_rate_hz(&self) -> u32 {
        self.sample_rate_hz
    }

    /// Number of mono PCM16 samples per emitted 20 ms block.
    #[inline]
    pub fn block_samples(&self) -> usize {
        self.chunk.len()
    }

    /// Byte length of each emitted little-endian PCM16 20 ms block.
    #[inline]
    pub fn block_bytes(&self) -> usize {
        self.chunk.len() * size_of::<i16>()
    }

    /// Number of partial-block samples currently buffered waiting for the next 20 ms boundary.
    #[inline]
    pub const fn buffered_samples(&self) -> usize {
        self.offset
    }

    /// Discards any buffered partial block and resets the write cursor to zero.
    pub fn reset(&mut self) {
        self.offset = 0;
    }

    /// Feeds mono floating-point samples into the accumulator and invokes `on_block`
    /// with each completed 20 ms PCM16 slice.
    ///
    /// Always returns `true` to keep the processor alive, matching `AudioWorkletProcessor.process`.
    pub fn process_mono_with<F>(&mut self, samples: &[f32], mut on_block: F) -> bool
    where
        F: FnMut(&[i16]),
    {
        for &sample in samples {
            self.chunk[self.offset] = f32_to_pcm16_js(sample);
            self.offset += 1;
            if self.offset == self.chunk.len() {
                on_block(&self.chunk);
                self.offset = 0;
            }
        }
        true
    }

    /// Mirrors `AudioWorkletProcessor.process(inputs)` by consuming `inputs[0][0]`
    /// (empty when absent) and invoking `on_block` for each completed 20 ms slice.
    ///
    /// Always returns `true` to keep the processor alive.
    pub fn process_inputs_with<F>(&mut self, inputs: &[&[&[f32]]], on_block: F) -> bool
    where
        F: FnMut(&[i16]),
    {
        let channel = inputs
            .first()
            .and_then(|channels| channels.first())
            .copied()
            .unwrap_or(&[]);
        self.process_mono_with(channel, on_block)
    }

    /// Feeds mono floating-point samples and returns all completed 20 ms PCM16 blocks.
    pub fn process_mono(&mut self, samples: &[f32]) -> Vec<Vec<i16>> {
        let mut blocks = Vec::new();
        self.process_mono_with(samples, |chunk| blocks.push(chunk.to_vec()));
        blocks
    }

    /// Feeds mono floating-point samples and returns all completed 20 ms little-endian
    /// PCM16 byte buffers (matching `this.port.postMessage(this.chunk.buffer)`).
    pub fn process_mono_bytes(&mut self, samples: &[f32]) -> Vec<Vec<u8>> {
        let mut blocks = Vec::new();
        self.process_mono_with(samples, |chunk| blocks.push(samples_to_le_bytes(chunk)));
        blocks
    }

    /// Mirrors `AudioWorkletProcessor.process(inputs)` and returns completed 20 ms PCM16 blocks.
    pub fn process_inputs(&mut self, inputs: &[&[&[f32]]]) -> Vec<Vec<i16>> {
        let mut blocks = Vec::new();
        self.process_inputs_with(inputs, |chunk| blocks.push(chunk.to_vec()));
        blocks
    }

    /// Mirrors `AudioWorkletProcessor.process(inputs)` and returns completed 20 ms
    /// little-endian PCM16 byte buffers.
    pub fn process_inputs_bytes(&mut self, inputs: &[&[&[f32]]]) -> Vec<Vec<u8>> {
        let mut blocks = Vec::new();
        self.process_inputs_with(inputs, |chunk| blocks.push(samples_to_le_bytes(chunk)));
        blocks
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_dimensions_match_audio_worklet_rates() {
        assert_eq!(PROCESSOR_NAME, "pcm");
        assert_eq!(BLOCK_DURATION_MS, 20);
        assert_eq!(BLOCKS_PER_SECOND, 50);

        for (rate, samples, bytes) in [
            (8_000, 160, 320),
            (16_000, 320, 640),
            (24_000, 480, 960),
            (44_100, 882, 1_764),
            (48_000, 960, 1_920),
        ] {
            assert!(is_valid_sample_rate(rate));
            assert_eq!(block_sample_len(rate), samples);
            assert_eq!(block_byte_len(rate), bytes);
            assert_eq!(bytes, (rate / 25) as usize);

            let proc = PcmProcessor::new(rate).unwrap();
            assert_eq!(proc.sample_rate_hz(), rate);
            assert_eq!(proc.block_samples(), samples);
            assert_eq!(proc.block_bytes(), bytes);
            assert_eq!(proc.buffered_samples(), 0);
        }

        let default_proc = PcmProcessor::default();
        assert_eq!(default_proc.sample_rate_hz(), DEFAULT_SAMPLE_RATE_HZ);
        assert_eq!(default_proc.block_samples(), 480);
        assert_eq!(default_proc.block_bytes(), 960);
    }

    #[test]
    fn rejects_invalid_sample_rates() {
        for bad_rate in [0, 1, 25, 49, 11_025, 24_001] {
            assert!(!is_valid_sample_rate(bad_rate));
            assert!(matches!(
                PcmProcessor::new(bad_rate),
                Err(VoiceError::Packetizer(_))
            ));
        }
    }

    #[test]
    fn sample_conversion_matches_js_int16array_semantics() {
        assert_eq!(f32_to_pcm16_js(0.0), 0);
        assert_eq!(f32_to_pcm16_js(-0.0), 0);
        assert_eq!(f32_to_pcm16_js(1.0), 32_767);
        assert_eq!(f32_to_pcm16_js(-1.0), -32_767);
        assert_eq!(f32_to_pcm16_js(1.5), 32_767);
        assert_eq!(f32_to_pcm16_js(-1.5), -32_767);
        assert_eq!(f32_to_pcm16_js(f32::INFINITY), 32_767);
        assert_eq!(f32_to_pcm16_js(f32::NEG_INFINITY), -32_767);
        assert_eq!(f32_to_pcm16_js(f32::NAN), 0);
        // Truncates toward zero: +/-16383.5 -> +/-16383
        assert_eq!(f32_to_pcm16_js(0.5), 16_383);
        assert_eq!(f32_to_pcm16_js(-0.5), -16_383);
        // Small magnitude truncates to zero.
        assert_eq!(f32_to_pcm16_js(1e-6), 0);
        assert_eq!(f32_to_pcm16_js(-1e-6), 0);
        // f32 -> f64 widening matches Float32Array element read in JS.
        assert_eq!(f32_to_pcm16_js(0.1), 3_276);
        assert_eq!(f32_to_pcm16_js(-0.1), -3_276);
    }

    #[test]
    fn carries_partial_blocks_across_calls_and_emits_multiple_blocks() {
        let mut proc = PcmProcessor::new(16_000).unwrap();
        let block = 320;

        // First render quantum (128 samples, standard Web Audio quantum).
        let q1 = vec![0.25f32; 128];
        assert!(proc.process_mono(&q1).is_empty());
        assert_eq!(proc.buffered_samples(), 128);

        // Second quantum fills 256/320.
        let q2 = vec![-0.25f32; 128];
        assert!(proc.process_mono(&q2).is_empty());
        assert_eq!(proc.buffered_samples(), 256);

        // Large push finishes block 1, emits block 2, and leaves 44 samples buffered.
        let mut q3 = Vec::with_capacity(block + 64 + 44);
        q3.extend(std::iter::repeat_n(0.5f32, 64));
        q3.extend(std::iter::repeat_n(1.5f32, block));
        q3.extend(std::iter::repeat_n(-1.5f32, 44));

        let blocks = proc.process_mono(&q3);
        assert_eq!(blocks.len(), 2);
        assert_eq!(proc.buffered_samples(), 44);

        let b0 = &blocks[0];
        assert_eq!(b0.len(), block);
        assert!(b0[..128].iter().all(|&s| s == f32_to_pcm16_js(0.25)));
        assert!(b0[128..256].iter().all(|&s| s == f32_to_pcm16_js(-0.25)));
        assert!(b0[256..320].iter().all(|&s| s == f32_to_pcm16_js(0.5)));

        let b1 = &blocks[1];
        assert_eq!(b1.len(), block);
        assert!(b1.iter().all(|&s| s == 32_767));
    }

    #[test]
    fn emits_little_endian_byte_buffers_matching_rate_over_25() {
        let mut proc = PcmProcessor::new(24_000).unwrap();
        let mut input = vec![0.0f32; 480];
        input[0] = 1.0;
        input[1] = -1.0;
        input[2] = 0.5;
        input[3] = -0.5;
        input[4] = f32::NAN;

        let byte_blocks = proc.process_mono_bytes(&input);
        assert_eq!(byte_blocks.len(), 1);
        let bytes = &byte_blocks[0];
        assert_eq!(bytes.len(), 960);

        let decoded: Vec<i16> = bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&pair| i16::from_le_bytes(pair))
            .collect();
        assert_eq!(decoded[0], 32_767);
        assert_eq!(decoded[1], -32_767);
        assert_eq!(decoded[2], 16_383);
        assert_eq!(decoded[3], -16_383);
        assert_eq!(decoded[4], 0);
        assert!(decoded[5..].iter().all(|&s| s == 0));
    }

    #[test]
    fn process_inputs_reads_first_channel_and_ignores_missing_inputs() {
        let mut proc = PcmProcessor::new(8_000).unwrap();

        // Missing inputs/channels keep processor alive and emit nothing.
        assert!(proc.process_inputs_with(&[], |_| panic!("unexpected block")));
        assert!(proc.process_inputs_with(&[&[]], |_| panic!("unexpected block")));
        assert!(proc.process_inputs_with(&[&[&[]]], |_| panic!("unexpected block")));
        assert_eq!(proc.buffered_samples(), 0);

        // Channel 0 is consumed; channel 1 and input 1 are ignored.
        let ch0 = vec![0.5f32; 160];
        let ch1 = vec![-1.0f32; 160];
        let other_input = vec![1.0f32; 160];
        let input0: [&[f32]; 2] = [&ch0, &ch1];
        let input1: [&[f32]; 1] = [&other_input];
        let inputs: [&[&[f32]]; 2] = [&input0, &input1];

        let blocks = proc.process_inputs(&inputs);
        assert_eq!(blocks.len(), 1);
        assert!(blocks[0].iter().all(|&s| s == 16_383));

        let byte_blocks = proc.process_inputs_bytes(&inputs);
        assert_eq!(byte_blocks.len(), 1);
        assert_eq!(byte_blocks[0].len(), 320);
        assert_eq!(
            i16::from_le_bytes([byte_blocks[0][0], byte_blocks[0][1]]),
            16_383
        );
    }

    #[test]
    fn reset_discards_buffered_partial_block() {
        let mut proc = PcmProcessor::new(24_000).unwrap();
        assert!(proc.process_mono(&vec![0.1f32; 200]).is_empty());
        assert_eq!(proc.buffered_samples(), 200);

        proc.reset();
        assert_eq!(proc.buffered_samples(), 0);

        // Next full block contains only the post-reset samples.
        let blocks = proc.process_mono(&vec![-1.0f32; 480]);
        assert_eq!(blocks.len(), 1);
        assert!(blocks[0].iter().all(|&s| s == -32_767));
    }

    #[test]
    fn zero_silence_still_produces_20ms_blocks() {
        let mut proc = PcmProcessor::new(24_000).unwrap();
        let mut count = 0usize;
        let keep_alive = proc.process_mono_with(&vec![0.0f32; 480 * 3], |chunk| {
            assert_eq!(chunk.len(), 480);
            assert!(chunk.iter().all(|&s| s == 0));
            count += 1;
        });
        assert!(keep_alive);
        assert_eq!(count, 3);
        assert_eq!(proc.buffered_samples(), 0);
    }
}
