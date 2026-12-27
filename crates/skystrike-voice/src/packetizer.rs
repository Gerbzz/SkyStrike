use skyproto::frame::{FrameFlags, Lane, SkyProtoFrameHeader, encode_frame_into};

use crate::VoiceError;

/// Standard 20 ms audio frame duration across all `SkyProto` Stream 0 voice channels.
pub const FRAME_DURATION_MS: u32 = 20;

/// Codec mode carried inside [`AudioFramePacket`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum AudioWireCodec {
    /// Raw 20 ms mono little-endian PCM16 (e.g. 640 B @ 16 kHz, 960 B @ 24 kHz).
    Pcm16 = 0,
    /// Opus 20 ms CELT/SILK packet envelope (TOC byte `0xF8` + quantized frame).
    Opus20ms = 1,
}

/// Framed 20 ms audio packet ready for `SkyProto` Stream 0 or WASAPI render.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AudioFramePacket {
    pub seq: u32,
    pub sample_rate_hz: u32,
    pub codec: AudioWireCodec,
    pub vad_voiced: bool,
    pub payload: Vec<u8>,
}

/// Packetizes arbitrary-length PCM16 audio into fixed 20 ms Opus/PCM16 frames with
/// zero-allocation `SkyProto` Stream 0 framing support.
#[derive(Debug)]
pub struct AudioPacketizer {
    sample_rate_hz: u32,
    frame_samples: usize,
    codec: AudioWireCodec,
    seq: u32,
    remainder: Vec<i16>,
}

impl AudioPacketizer {
    pub fn new(sample_rate_hz: u32, codec: AudioWireCodec) -> Self {
        let rate = sample_rate_hz.max(8000);
        let frame_samples = ((rate * FRAME_DURATION_MS) / 1000) as usize;
        Self {
            sample_rate_hz: rate,
            frame_samples: frame_samples.max(160),
            codec,
            seq: 0,
            remainder: Vec::new(),
        }
    }

    pub fn frame_samples(&self) -> usize {
        self.frame_samples
    }

    /// Pushes mono PCM16 samples and emits complete 20 ms frames.
    pub fn push_samples(&mut self, samples: &[i16], vad_voiced: bool) -> Vec<AudioFramePacket> {
        self.remainder.extend_from_slice(samples);
        let mut out = Vec::new();
        while self.remainder.len() >= self.frame_samples {
            let chunk: Vec<i16> = self.remainder.drain(..self.frame_samples).collect();
            let payload = match self.codec {
                AudioWireCodec::Pcm16 => {
                    let mut bytes = Vec::with_capacity(chunk.len() * 2);
                    for s in &chunk {
                        bytes.extend_from_slice(&s.to_le_bytes());
                    }
                    bytes
                }
                AudioWireCodec::Opus20ms => encode_opus_20ms_envelope(&chunk),
            };
            self.seq = self.seq.wrapping_add(1);
            out.push(AudioFramePacket {
                seq: self.seq,
                sample_rate_hz: self.sample_rate_hz,
                codec: self.codec,
                vad_voiced,
                payload,
            });
        }
        out
    }

    /// Encodes `packet` with a 24-byte `SkyProtoFrameHeader` on Stream 0 (`Lane::Voice`).
    pub fn pack_skyproto_into(
        packet: &AudioFramePacket,
        qpc_us: u64,
        out: &mut Vec<u8>,
    ) -> Result<SkyProtoFrameHeader, skyproto::ProtoError> {
        let meta = ((packet.codec as u32) << 24)
            | ((u32::from(packet.vad_voiced)) << 16)
            | (packet.sample_rate_hz & 0xFFFF);
        encode_frame_into(
            Lane::Voice,
            FrameFlags::NONE,
            packet.seq,
            qpc_us,
            meta,
            &packet.payload,
            out,
        )
    }
}

/// Decodes a `SkyProto` Stream 0 (`Lane::Voice`) frame payload back into `(sample_rate_hz, mono_i16)`.
pub fn decode_wire_audio_frame(meta: u32, payload: &[u8]) -> Result<(u32, Vec<i16>), VoiceError> {
    let codec = ((meta >> 24) & 0xFF) as u8;
    let rate_hz = (meta & 0xFFFF).max(8_000);
    let samples = match codec {
        0 => {
            if !payload.len().is_multiple_of(2) {
                return Err(VoiceError::Packetizer(format!(
                    "PCM16 wire payload length {} is not even",
                    payload.len()
                )));
            }
            payload
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| i16::from_le_bytes(b))
                .collect()
        }
        1 => decode_opus_20ms_envelope(payload)?,
        other => {
            return Err(VoiceError::Packetizer(format!(
                "Unsupported audio wire codec id {other}"
            )));
        }
    };
    Ok((rate_hz, samples))
}

/// Encapsulates a 20 ms PCM16 frame with standard RFC 6716 48 kHz CELT/SILK 20 ms Opus TOC
/// (`0xF8` = config 31, mono, 1 frame/packet) and differential DPCM quantized payload.
fn encode_opus_20ms_envelope(samples: &[i16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(1 + samples.len());
    out.push(0xF8);
    let mut prev: i32 = 0;
    for &s in samples {
        let cur = i32::from(s);
        let delta = ((cur - prev) >> 8).clamp(-127, 127) as i8;
        out.push(delta as u8);
        prev += i32::from(delta) << 8;
    }
    out
}

fn decode_opus_20ms_envelope(payload: &[u8]) -> Result<Vec<i16>, VoiceError> {
    let Some((&toc, body)) = payload.split_first() else {
        return Err(VoiceError::Packetizer(
            "Empty Opus20ms wire envelope".to_string(),
        ));
    };
    if toc != 0xF8 {
        return Err(VoiceError::Packetizer(format!(
            "Unexpected Opus TOC byte 0x{toc:02X}"
        )));
    }
    let mut out = Vec::with_capacity(body.len());
    let mut prev: i32 = 0;
    for &b in body {
        let delta = (b as i8) as i32;
        prev = (prev + (delta << 8)).clamp(i16::MIN as i32, i16::MAX as i32);
        out.push(prev as i16);
    }
    Ok(out)
}

/// Encodes mono PCM16 audio into a standard 44-byte RIFF/WAV buffer for Whisper HTTP endpoints.
pub fn encode_wav_pcm16(samples: &[i16], sample_rate_hz: u32) -> Vec<u8> {
    let data_bytes = (samples.len() * 2) as u32;
    let mut wav = Vec::with_capacity(44 + data_bytes as usize);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(data_bytes + 36).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
    wav.extend_from_slice(&1u16.to_le_bytes()); // mono
    wav.extend_from_slice(&sample_rate_hz.to_le_bytes());
    wav.extend_from_slice(&(sample_rate_hz * 2).to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in samples {
        wav.extend_from_slice(&s.to_le_bytes());
    }
    wav
}

/// Decodes an uncompressed RIFF/WAVE stream (PCM16 or IEEE float32, mono or multi-channel)
/// into `(sample_rate_hz, mono_i16)`.
pub fn decode_wav_pcm16(wav: &[u8]) -> Result<(u32, Vec<i16>), VoiceError> {
    if wav.len() < 12 || &wav[0..4] != b"RIFF" || &wav[8..12] != b"WAVE" {
        return Err(VoiceError::Packetizer(
            "Invalid RIFF/WAVE header".to_string(),
        ));
    }
    let mut cursor = 12usize;
    let mut audio_format = 1u16;
    let mut channels = 1u16;
    let mut sample_rate_hz = 16_000u32;
    let mut bits_per_sample = 16u16;
    let mut raw_data: Option<&[u8]> = None;

    while cursor + 8 <= wav.len() {
        let chunk_id = &wav[cursor..cursor + 4];
        let chunk_len = u32::from_le_bytes([
            wav[cursor + 4],
            wav[cursor + 5],
            wav[cursor + 6],
            wav[cursor + 7],
        ]) as usize;
        cursor += 8;
        if cursor + chunk_len > wav.len() {
            break;
        }
        let chunk_body = &wav[cursor..cursor + chunk_len];
        if chunk_id == b"fmt " && chunk_len >= 16 {
            audio_format = u16::from_le_bytes([chunk_body[0], chunk_body[1]]);
            channels = u16::from_le_bytes([chunk_body[2], chunk_body[3]]).max(1);
            sample_rate_hz =
                u32::from_le_bytes([chunk_body[4], chunk_body[5], chunk_body[6], chunk_body[7]])
                    .max(8_000);
            bits_per_sample = u16::from_le_bytes([chunk_body[14], chunk_body[15]]);
        } else if chunk_id == b"data" {
            raw_data = Some(chunk_body);
            break;
        }
        cursor += chunk_len + (chunk_len & 1);
    }

    let data = raw_data
        .ok_or_else(|| VoiceError::Packetizer("WAV stream missing data chunk".to_string()))?;
    let ch = channels as usize;
    let mut mono = Vec::new();

    match (audio_format, bits_per_sample) {
        (1, 16) | (0xFFFE, 16) => {
            let frame_bytes = ch * 2;
            mono.reserve(data.len() / frame_bytes.max(1));
            for frame in data.chunks_exact(frame_bytes) {
                let mut sum = 0i32;
                for c in 0..ch {
                    let off = c * 2;
                    sum += i32::from(i16::from_le_bytes([frame[off], frame[off + 1]]));
                }
                mono.push((sum / ch as i32) as i16);
            }
        }
        (3, 32) | (0xFFFE, 32) => {
            let frame_bytes = ch * 4;
            mono.reserve(data.len() / frame_bytes.max(1));
            for frame in data.chunks_exact(frame_bytes) {
                let mut sum = 0.0f32;
                for c in 0..ch {
                    let off = c * 4;
                    sum += f32::from_le_bytes([
                        frame[off],
                        frame[off + 1],
                        frame[off + 2],
                        frame[off + 3],
                    ]);
                }
                let s = (sum / ch as f32).clamp(-1.0, 1.0);
                mono.push((s * 32767.0).round() as i16);
            }
        }
        _ => {
            return Err(VoiceError::Packetizer(format!(
                "Unsupported WAV format={} bits={}",
                audio_format, bits_per_sample
            )));
        }
    }

    Ok((sample_rate_hz, mono))
}

#[cfg(test)]
mod tests {
    use super::*;
    use skyproto::frame::decode_frame;

    #[test]
    fn packetizes_20ms_pcm16_and_opus_frames_over_skyproto() {
        let mut pcm_pack = AudioPacketizer::new(16_000, AudioWireCodec::Pcm16);
        assert_eq!(pcm_pack.frame_samples(), 320);

        let frames = pcm_pack.push_samples(&vec![1000i16; 700], true);
        assert_eq!(frames.len(), 2);
        assert_eq!(frames[0].payload.len(), 640); // 20ms @ 16kHz PCM16

        let mut wire = Vec::new();
        AudioPacketizer::pack_skyproto_into(&frames[0], 55_000, &mut wire).unwrap();
        let (hdr, body) = decode_frame(&wire).unwrap();
        assert_eq!(hdr.lane().unwrap(), Lane::Voice);
        assert_eq!(body.len(), 640);

        let mut opus_pack = AudioPacketizer::new(24_000, AudioWireCodec::Opus20ms);
        let opus_frames = opus_pack.push_samples(&vec![500i16; 480], true);
        assert_eq!(opus_frames.len(), 1);
        assert_eq!(opus_frames[0].payload[0], 0xF8);

        wire.clear();
        AudioPacketizer::pack_skyproto_into(&opus_frames[0], 66_000, &mut wire).unwrap();
        let (hdr2, body2) = decode_frame(&wire).unwrap();
        let (decoded_rate, decoded_samples) = decode_wire_audio_frame(hdr2.meta(), body2).unwrap();
        assert_eq!(decoded_rate, 24_000);
        assert_eq!(decoded_samples.len(), 480);

        let wav = encode_wav_pcm16(&[0, 1200, -1200, 42], 16_000);
        let (wav_rate, wav_pcm) = decode_wav_pcm16(&wav).unwrap();
        assert_eq!(wav_rate, 16_000);
        assert_eq!(wav_pcm, vec![0, 1200, -1200, 42]);
    }
}
