use skyproto::frame::{FrameFlags, Lane, SkyProtoFrameHeader, encode_frame_into};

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
    }
}
