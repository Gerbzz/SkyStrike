//! Local, bounded render-reference rejection for 16 kHz mono microphone packets.
//! Output is always gated microphone audio. Render samples never enter a
//! recognizer, an outbound queue, or any persistent store.
pub const FRAME: usize = 320;
const HISTORY: usize = 16_000 * 4 / 10;
const RMS_FLOOR: f64 = 12.0;

#[derive(Default)]
pub struct PlaybackRejector {
    history: Vec<i16>,
    coarse: Vec<f32>,
    last: Option<usize>,
    // Gain from a strong playback-only match. Reuse when another voice
    // overlaps instead of muting both speakers.
    gain: Option<f64>,
    tail: u8,
}

impl PlaybackRejector {
    pub fn clear(&mut self) {
        self.history.fill(0);
        self.history.clear();
        self.coarse.fill(0.);
        self.coarse.clear();
        self.last = None;
        self.gain = None;
        self.tail = 0;
    }

    pub fn reference(&mut self, pcm: &[i16]) {
        if pcm.is_empty() {
            return;
        }
        let pcm = &pcm[pcm.len().saturating_sub(HISTORY)..];
        let drop = (self.history.len() + pcm.len()).saturating_sub(HISTORY);
        self.history.drain(..drop);
        self.last = self.last.and_then(|i| i.checked_sub(drop));
        self.history.extend_from_slice(pcm);
    }

    fn fit(&self, mic: &[i16], energy: f64, lo: usize, hi: usize) -> (usize, f64, f64) {
        let mut best = (lo, 0., 0.);
        for i in lo..=hi {
            let samples = &self.history[i..i + FRAME];
            let mut xy = 0i64;
            let mut xx = 0i64;
            for (&x, &y) in samples.iter().zip(mic) {
                xy += i64::from(x) * i64::from(y);
                xx += i64::from(x) * i64::from(x);
            }
            if (xx as f64) < FRAME as f64 * RMS_FLOOR.powi(2) {
                continue;
            }
            let gain = xy as f64 / xx as f64;
            let explained = xy as f64 * gain / energy;
            if gain.abs() <= 4. && explained > best.2 {
                best = (i, gain, explained);
            }
        }
        best
    }

    fn locate(&mut self, mic: &[i16], energy: f64) -> Option<(usize, f64, f64)> {
        let end = self.history.len().checked_sub(FRAME)?;
        if let Some(i) = self.last.filter(|i| *i <= end + 4) {
            let hit = self.fit(mic, energy, i.saturating_sub(4), (i + 4).min(end));
            if hit.2 > 0.30 {
                return Some(hit);
            }
        }
        // Sum over four samples before the coarse correlation to suppress
        // aliasing. Refine the best lag at the native sample rate.
        let mut block = [0f32; FRAME / 4];
        let mean = |s: &[i16; 4]| s.iter().map(|&v| v as f32).sum::<f32>() * 0.25;
        for (out, s) in block.iter_mut().zip(mic.as_chunks::<4>().0.iter()) {
            *out = mean(s);
        }
        self.coarse.clear();
        self.coarse
            .extend(self.history.as_chunks::<4>().0.iter().map(mean));
        let mut peak = 0.;
        let mut at = 0;
        let mut xx = self.coarse[..block.len()]
            .iter()
            .map(|&n| f64::from(n).powi(2))
            .sum::<f64>();
        for (i, win) in self.coarse.windows(block.len()).enumerate() {
            if i > 0 {
                xx +=
                    f64::from(*win.last().unwrap()).powi(2) - f64::from(self.coarse[i - 1]).powi(2);
            }
            if xx < RMS_FLOOR.powi(2) * block.len() as f64 {
                continue;
            }
            let xy = win.iter().zip(&block).map(|(x, y)| x * y).sum::<f32>() as f64;
            let strength = xy * xy / xx;
            if strength > peak {
                peak = strength;
                at = i * 4;
            }
        }
        if peak <= 0. {
            return None;
        }
        let hit = self.fit(mic, energy, at.saturating_sub(6), (at + 6).min(end));
        (hit.2 >= 0.42).then_some(hit)
    }

    // A room can return several delayed versions of the same output. Test
    // whether a few nearby lags also account for the residual. Use this
    // only for a playback-only decision. Never send the fitted reflections
    // downstream, or use them to modify a second speaker's words.
    fn echoes_explain_residual(&self, pos: usize, energy: f64, residual: &[f32; FRAME]) -> bool {
        const RANGE: usize = 16_000 / 50;
        let start = pos.saturating_sub(RANGE);
        let end = (pos + RANGE).min(self.history.len() - FRAME);
        let mut remaining = residual.map(|v| v.round() as i16);
        for _ in 0..4 {
            let power = remaining.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>();
            if power <= energy * 0.12 {
                return true;
            }
            let (p, g, ratio) = self.fit(&remaining, power, start, end);
            if ratio < 0.19 {
                return false;
            }
            for (y, &x) in remaining.iter_mut().zip(&self.history[p..p + FRAME]) {
                *y = (f64::from(*y) - f64::from(x) * g).round() as i16;
            }
        }
        remaining.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>() <= energy * 0.12
    }

    /// Suppress a delayed copy of playback. Never add render content to a
    /// quiet mic. A substantial independent residual remains available for Stop.
    pub fn filter(&mut self, mic: &mut [i16]) {
        if mic.len() != FRAME || self.history.len() < FRAME {
            return;
        }
        let energy = mic.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>();
        // Avoid chopping ambient hiss into speech-shaped fragments after a
        // strong match. Limit the hangover to 60 ms and very quiet tails.
        // A louder independent signal bypasses the hangover immediately.
        let tail = self.tail > 0;
        self.tail = self.tail.saturating_sub(1);
        let tail_floor = FRAME as f64 * 64.0_f64.powi(2);
        if tail && energy < tail_floor {
            mic.fill(0);
            self.last = self.last.map(|i| i + FRAME);
            return;
        }
        if energy < FRAME as f64 * RMS_FLOOR.powi(2) {
            self.last = None;
            return;
        }
        let Some((pos, mut gain, explained)) = self.locate(mic, energy) else {
            self.last = None;
            return;
        };
        let locked = self
            .last
            .is_some_and(|previous| previous.abs_diff(pos) <= 4);
        self.last = Some(pos + FRAME);
        if explained >= 0.88 {
            self.gain = Some(gain);
            self.tail = 3;
            mic.fill(0);
            return;
        }
        if locked
            && let Some(prev) = self.gain
            && (gain - prev).abs() < prev.abs() * 0.35
        {
            gain = prev;
        }
        if !locked && explained < 0.52 {
            return;
        }
        // Subtract only the projection explained by a strong delayed match.
        // Bound each residual by the captured block's energy, and never let
        // the reference synthesize a signal on an empty input.
        let mut residual = [0f32; FRAME];
        let mut power = 0f64;
        for ((v, &y), &x) in residual
            .iter_mut()
            .zip(mic.iter())
            .zip(&self.history[pos..pos + FRAME])
        {
            *v = f32::from(y) - f32::from(x) * gain as f32;
            power += f64::from(*v).powi(2);
        }
        if power < energy * 0.12 || self.echoes_explain_residual(pos, energy, &residual) {
            self.tail = 3;
            mic.fill(0);
        } else if tail && power < tail_floor {
            mic.fill(0);
        } else if power < energy {
            for (y, v) in mic.iter_mut().zip(residual) {
                *y = v.round() as i16;
            }
        }
    }
}

impl Drop for PlaybackRejector {
    fn drop(&mut self) {
        self.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn source(seed: u32, len: usize) -> Vec<i16> {
        let mut z = seed;
        let mut y = 0;
        (0..len)
            .map(|_| {
                z = z.wrapping_mul(1664525).wrapping_add(1013904223);
                y = (y * 3 + ((z >> 16) as i32 - 32768)) / 4;
                y as i16
            })
            .collect()
    }
    fn power(samples: &[i16]) -> i64 {
        samples.iter().map(|&v| i64::from(v).pow(2)).sum()
    }
    #[test]
    fn playback_shifted_leak_and_independent_voice() {
        for lag in [0, 91, 513, 2759] {
            let speaker = source(13, FRAME * 40 + lag);
            let mut gate = PlaybackRejector::default();
            gate.reference(&speaker[..lag]);
            for n in 0..40 {
                let i = n * FRAME;
                gate.reference(&speaker[i + lag..i + lag + FRAME]);
                let mut mic: Vec<_> = speaker[i..i + FRAME].iter().map(|v| v / 2).collect();
                gate.filter(&mut mic);
                assert_eq!(power(&mic), 0, "lag {lag}, frame {n}");
            }
            let person = source(57, FRAME);
            let mut mic = person.clone();
            gate.filter(&mut mic);
            assert_eq!(mic, person);
            let mut blank = vec![0; FRAME];
            gate.filter(&mut blank);
            assert_eq!(power(&blank), 0);
            gate.clear();
            gate.filter(&mut mic);
            assert_eq!(mic, person);
        }
    }
    #[test]
    fn quiet_tail_expires_and_does_not_gate_a_new_speaker() {
        let speaker = source(421, FRAME);
        let mut gate = PlaybackRejector::default();
        gate.reference(&speaker);
        let mut mic = speaker.clone();
        gate.filter(&mut mic);
        assert_eq!(power(&mic), 0);
        for _ in 0..3 {
            mic.fill(30);
            gate.filter(&mut mic);
            assert_eq!(power(&mic), 0);
        }
        mic.fill(30);
        gate.filter(&mut mic);
        assert_eq!(mic, vec![30; FRAME]);
        gate.filter(&mut speaker.clone());
        let person = source(77, FRAME);
        mic.clone_from(&person);
        gate.filter(&mut mic);
        assert_eq!(mic, person);
    }

    #[test]
    fn playback_overlap_retains_the_quieter_person() {
        let mut gate = PlaybackRejector::default();
        let speaker = source(882, FRAME * 2);
        gate.reference(&speaker);
        let mut mic = speaker[..FRAME].iter().map(|s| s / 2).collect::<Vec<_>>();
        gate.filter(&mut mic);
        let user = source(66, FRAME)
            .into_iter()
            .map(|s| s / 3)
            .collect::<Vec<_>>();
        for ((s, x), u) in mic.iter_mut().zip(&speaker[FRAME..]).zip(&user) {
            *s = *x / 2 + *u;
        }
        gate.filter(&mut mic);
        let diff = mic
            .iter()
            .zip(&user)
            .map(|(a, b)| a - b)
            .collect::<Vec<_>>();
        assert!(power(&diff) * 100 < power(&user), "independent voice lost");
    }
}
