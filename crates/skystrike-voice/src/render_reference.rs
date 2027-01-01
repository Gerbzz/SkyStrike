//! WASAPI loopback for a short-lived, local echo reference. The capture
//! worker owns both clients, so closing the mic also closes this stream.
use super::*;
use crate::playback::{FRAME, PlaybackRejector};
use windows::Win32::{
    Media::Audio::{
        AUDCLNT_BUFFERFLAGS_DATA_DISCONTINUITY, AUDCLNT_BUFFERFLAGS_SILENT,
        AUDCLNT_SHAREMODE_SHARED, AUDCLNT_STREAMFLAGS_LOOPBACK, IAudioCaptureClient, IAudioClient,
        IMMDevice, IMMDeviceEnumerator, MMDeviceEnumerator, eConsole, eRender,
    },
    System::Com::{CLSCTX_ALL, CoCreateInstance, CoTaskMemFree},
};

struct Reference {
    id: String,
    client: IAudioClient,
    packets: IAudioCaptureClient,
    format: WasapiSampleFormat,
    channels: u16,
    mono: Vec<i16>,
    resample: StreamingResampler,
}
impl Drop for Reference {
    fn drop(&mut self) {
        unsafe {
            let _ = self.client.Stop();
        }
        self.mono.fill(0);
    }
}
fn output() -> Option<(IMMDevice, String)> {
    unsafe {
        let enumerator: IMMDeviceEnumerator =
            CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL).ok()?;
        let device = enumerator.GetDefaultAudioEndpoint(eRender, eConsole).ok()?;
        let ptr = device.GetId().ok()?;
        if ptr.is_null() {
            return None;
        }
        let id = ptr.to_string().ok();
        CoTaskMemFree(Some(ptr.0.cast()));
        Some((device, id?))
    }
}
impl Reference {
    fn open(device: IMMDevice, id: String) -> Option<Self> {
        unsafe {
            let client: IAudioClient = device.Activate(CLSCTX_ALL, None).ok()?;
            let fmt = client.GetMixFormat().ok()?;
            let info = inspect_mix_format(fmt).ok().and_then(|info| {
                client
                    .Initialize(
                        AUDCLNT_SHAREMODE_SHARED,
                        AUDCLNT_STREAMFLAGS_LOOPBACK,
                        1_000_000,
                        0,
                        fmt,
                        None,
                    )
                    .ok()?;
                Some(info)
            });
            CoTaskMemFree(Some(fmt.cast()));
            let (rate, channels, format) = info?;
            let packets = client.GetService().ok()?;
            client.Start().ok()?;
            Some(Self {
                id,
                client,
                packets,
                format,
                channels,
                mono: Vec::with_capacity(rate as usize / 20),
                resample: StreamingResampler::new(rate, 16_000),
            })
        }
    }

    fn drain(&mut self, gate: &mut PlaybackRejector) -> windows::core::Result<bool> {
        let mut received = false;
        // No unbounded draining and no blocking wait on a silent output.
        for _ in 0..12 {
            unsafe {
                if self.packets.GetNextPacketSize()? == 0 {
                    break;
                }
                let (mut data, mut n, mut flags) = (std::ptr::null_mut(), 0, 0);
                self.packets
                    .GetBuffer(&mut data, &mut n, &mut flags, None, None)?;
                if flags & AUDCLNT_BUFFERFLAGS_DATA_DISCONTINUITY.0 as u32 != 0 {
                    gate.clear();
                }
                if data.is_null() || flags & AUDCLNT_BUFFERFLAGS_SILENT.0 as u32 != 0 {
                    self.mono.clear();
                    self.mono.resize(n as usize, 0);
                } else {
                    let len = n as usize * self.channels as usize;
                    match self.format {
                        WasapiSampleFormat::Float32 => downmix_f32_to_mono_i16_into(
                            std::slice::from_raw_parts(data.cast(), len),
                            self.channels,
                            &mut self.mono,
                        ),
                        WasapiSampleFormat::Pcm16 => downmix_i16_to_mono_i16_into(
                            std::slice::from_raw_parts(data.cast(), len),
                            self.channels,
                            &mut self.mono,
                        ),
                        WasapiSampleFormat::Pcm24 => downmix_i24_to_mono_i16_into(
                            std::slice::from_raw_parts(data, len * 3),
                            self.channels,
                            &mut self.mono,
                        ),
                        WasapiSampleFormat::Pcm32 => downmix_i32_to_mono_i16_into(
                            std::slice::from_raw_parts(data.cast(), len),
                            self.channels,
                            &mut self.mono,
                        ),
                    }
                }
                self.packets.ReleaseBuffer(n)?;
            }
            let samples = self.resample.push(&self.mono);
            gate.reference(&samples);
            received = true;
        }
        Ok(received)
    }
}

pub(super) struct SpeakerGuard {
    render: Option<Reference>,
    gate: PlaybackRejector,
    check: Instant,
    last: Option<Instant>,
    pending: Vec<i16>,
}
impl SpeakerGuard {
    pub(super) fn new() -> Self {
        Self {
            render: None,
            gate: PlaybackRejector::default(),
            check: Instant::now(),
            last: None,
            pending: Vec::with_capacity(FRAME * 3),
        }
    }
    pub(super) fn refresh(&mut self, stop: &AudioStop) {
        let now = Instant::now();
        if now >= self.check {
            self.check = now + Duration::from_secs(2);
            let selected = output();
            if self.render.as_ref().map(|r| &r.id) != selected.as_ref().map(|r| &r.1) {
                self.gate.clear();
                self.last = None;
                self.render = selected.and_then(|(dev, id)| Reference::open(dev, id));
            }
        }
        if self
            .last
            .is_some_and(|t| t.elapsed() > Duration::from_millis(400))
        {
            self.gate.clear();
            self.last = None;
        }
        if let Some(render) = &mut self.render {
            match render.drain(&mut self.gate) {
                Ok(true) => self.last = Some(now),
                Ok(false) => {}
                Err(_) => {
                    self.render = None;
                    self.gate.clear();
                    self.last = None;
                }
            }
        }
        stop.playback_reference
            .store(self.render.is_some(), Ordering::Release);
    }

    pub(super) fn submit(&mut self, tx: &mpsc::UnboundedSender<Vec<i16>>, pcm: Vec<i16>) -> bool {
        if self.last.is_none() && self.pending.is_empty() {
            return pcm.is_empty() || tx.send(pcm).is_ok();
        }
        self.pending.extend_from_slice(&pcm);
        // Keep at most one short packet of look-ahead while playback is active.
        // This covers output/mic packet boundaries without waiting on the device.
        let look_ahead = if self.last.is_some() { FRAME / 2 } else { 0 };
        while self.pending.len() >= FRAME + look_ahead {
            let mut frame = self.pending.drain(..FRAME).collect::<Vec<_>>();
            self.gate.filter(&mut frame);
            if tx.send(frame).is_err() {
                return false;
            }
        }
        if self.last.is_none() && !self.pending.is_empty() {
            return tx.send(std::mem::take(&mut self.pending)).is_ok();
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reference_stays_local_across_packet_boundaries_and_disconnect() {
        let (tx, mut rx) = mpsc::unbounded_channel();
        let mut guard = SpeakerGuard::new();
        // No loopback device is opened here. Unavailable reference passes through.
        assert!(guard.submit(&tx, vec![22; 113]));
        assert_eq!(rx.try_recv().unwrap(), vec![22; 113]);
        guard.last = Some(Instant::now());
        let playback = (0..FRAME)
            .map(|i| ((i * 1301 % 20000) as i16) - 10000)
            .collect::<Vec<_>>();
        guard.gate.reference(&playback);
        assert!(guard.submit(&tx, playback[..123].to_vec()));
        assert!(guard.submit(&tx, playback[123..].to_vec()));
        assert!(rx.try_recv().is_err());
        assert!(guard.submit(&tx, vec![0; FRAME / 2]));
        assert_eq!(rx.try_recv().unwrap(), vec![0; FRAME]);
        assert!(guard.submit(&tx, vec![0; FRAME]));
        assert_eq!(rx.try_recv().unwrap(), vec![0; FRAME]);
        guard.last = None;
        guard.gate.clear();
        assert!(guard.submit(&tx, vec![44; 16]));
        let mut expected = vec![0; FRAME / 2];
        expected.extend_from_slice(&[44; 16]);
        assert_eq!(rx.try_recv().unwrap(), expected);
        assert!(rx.try_recv().is_err());
        drop(rx);
        assert!(!guard.submit(&tx, vec![0; FRAME]));
    }
}
