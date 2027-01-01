//! Offline test. Set SKYSTRIKE_SPEECH_TEST_MODELS to the local SkyStrike model directory.
//! No microphone, speaker, external provider, desktop capture, or input dispatch.
#![cfg(windows)]
use skystrike_core::{
    ActionCommand,
    instant::{InstantContext, is_stop_command, match_instant, spoken_shortcut},
};
use skystrike_voice::{
    engine::{LocalMultiEngineRecognizer, SpeechEngineConfig, ensure_ort_initialized},
    models::{AcceleratorMode, SpeechEngineKind},
    tts::synthesize_text_to_pcm16,
    wasapi::resample_mono_i16,
};

#[test]
#[ignore = "Requires local Windows synthesis and cached Parakeet V3 and ONNX Runtime"]
fn spoken_interrupts_with_parakeet() {
    let root = std::path::PathBuf::from(std::env::var_os("SKYSTRIKE_SPEECH_TEST_MODELS").unwrap());
    assert!(root.is_dir());
    ensure_ort_initialized(&root, AcceleratorMode::Auto).unwrap();
    let mut rec = LocalMultiEngineRecognizer::new(SpeechEngineConfig {
        models_root: root,
        engine: SpeechEngineKind::ParakeetV3,
        ..SpeechEngineConfig::default()
    });
    let mut mistakes = vec![];
    for (phrase, stop) in [
        ("Stop.", true),
        ("No, no, no, stop!", true),
        ("No no stop drawing.", true),
        ("Stop! Stop! Stop!", true),
        ("Please stop that now.", true),
        ("Draw a stop sign.", false),
        ("Don't stop drawing.", false),
        ("Scroll down.", false),
        ("Open Discord.", false),
        ("Draw a dog.", false),
        ("Can't you type in Notepad?", false),
        ("Type in hello from Gerbs", false),
        (
            "Open Blender and make a three dimensional baseball bat.",
            false,
        ),
    ] {
        let (hz, raw) = synthesize_text_to_pcm16(phrase, None).unwrap();
        let mut pcm = vec![0_i16; 4000];
        pcm.extend(resample_mono_i16(&raw, hz, 16_000));
        pcm.extend([0_i16; 4000]);
        let start = std::time::Instant::now();
        let out = rec.transcribe_16k_pcm16(&pcm).unwrap();
        let elapsed = start.elapsed().as_millis();
        assert_eq!(out.engine_used, SpeechEngineKind::ParakeetV3);
        let heard_stop = is_stop_command(&out.text);
        if phrase == "Type in hello from Gerbs" {
            assert!(
                matches!(match_instant(spoken_shortcut(&out.text),&InstantContext::default()),Some(ActionCommand::Type{text}) if text=="hello from Gerbs"),
                "Unexpected payload {:?}",
                out.text
            );
        }
        if phrase.starts_with("Open Blender") {
            assert!(out.text.to_lowercase().contains("baseball bat"));
        }
        if phrase.starts_with("Can\'t you") {
            assert!(out.text.to_lowercase().contains("notepad"));
        }
        println!(
            "Synthetic {phrase:?} => {:?} | stop={heard_stop} expected={stop} | decode {elapsed} ms",
            out.text
        );
        if heard_stop != stop {
            mistakes.push(phrase);
        }
    }
    assert!(mistakes.is_empty(), "Mismatches {mistakes:?}");
}

#[test]
#[ignore = "Requires cached Parakeet, Silero and Windows offline speech synthesis"]
fn speech_boundaries_with_parakeet() {
    use skystrike_voice::{
        neural_vad::{HybridVoiceDetector, SileroNeuralVad},
        vad::VadSignal,
    };
    let root = std::path::PathBuf::from(std::env::var_os("SKYSTRIKE_SPEECH_TEST_MODELS").unwrap());
    ensure_ort_initialized(&root, AcceleratorMode::Auto).unwrap();
    let mut rec = LocalMultiEngineRecognizer::new(SpeechEngineConfig {
        models_root: root.clone(),
        engine: SpeechEngineKind::ParakeetV3,
        ..Default::default()
    });
    let mut previous = HybridVoiceDetector::new(16000);
    previous.set_hangover_ms(1050, 1750);
    previous.set_trailing_pad_ms(Some(300));
    previous
        .attach_silero(SileroNeuralVad::load(&root.join("vad/silero_vad_v4.onnx"), 0.45).unwrap());
    let mut detector = HybridVoiceDetector::for_commands();
    detector
        .attach_silero(SileroNeuralVad::load(&root.join("vad/silero_vad_v4.onnx"), 0.45).unwrap());
    let canonical = |s: &str| {
        s.chars()
            .filter(|c| c.is_alphanumeric())
            .flat_map(char::to_lowercase)
            .collect::<String>()
    };
    let (mut old_matches, mut new_matches, mut total) = (0, 0, 0);
    for phrase in [
        "Can't you type in Notepad?",
        "Type in hello from Gerbs.",
        "Open Paint and draw a dog.",
        "Open Blender and make a three dimensional baseball bat.",
        "Don't stop drawing.",
        "No, no, no, stop.",
        "Scroll down.",
        "Open Blender.|Draw a baseball bat.",
        "Type in|hello from Gerbs.",
        "Please open the browser and show me the results.",
        "Scroll up a little bit.",
        "Find the download button on this page.",
        "Do not click anything.",
        "Can you hear me now?",
        "Open Notepad and write a short note.",
    ] {
        let mut speech = vec![];
        for part in phrase.split('|') {
            if !speech.is_empty() {
                speech.extend(vec![0; 16 * 830]);
            }
            let (hz, raw) = synthesize_text_to_pcm16(part, None).unwrap();
            let resampled = resample_mono_i16(&raw, hz, 16000);
            let start = resampled
                .iter()
                .position(|x| x.unsigned_abs() > 60)
                .unwrap()
                .saturating_sub(320);
            let end = (resampled
                .iter()
                .rposition(|x| x.unsigned_abs() > 60)
                .unwrap()
                + 320)
                .min(resampled.len());
            speech.extend_from_slice(&resampled[start..end]);
        }
        for gain in [1, 10] {
            previous.reset();
            detector.reset();
            let mut pcm = vec![0_i16; 8000];
            pcm.extend(speech.iter().map(|s| s / gain));
            pcm.extend(vec![0; 16 * 1650]);
            let mut old = vec![];
            let mut utterances = vec![];
            let mut candidate = None;
            for frame in pcm.chunks(320) {
                for e in previous.feed(frame) {
                    if let VadSignal::SpeechEnd { pcm } = e {
                        old.push(pcm);
                    }
                }
                for e in detector.feed(frame) {
                    if let VadSignal::SpeechEnd { pcm } = e {
                        assert_eq!(candidate.take(), Some(pcm.clone()));
                        utterances.push(pcm);
                    }
                }
                if let Some(audio) = detector.settled_audio() {
                    candidate = Some(audio.to_vec());
                }
            }
            let full = rec
                .transcribe_16k_pcm16(&pcm[4000..pcm.len() - 16 * 1400])
                .unwrap()
                .text;
            let segments: Vec<_> = old
                .iter()
                .map(|u| rec.transcribe_16k_pcm16(u).unwrap().text)
                .collect();
            let normalized: Vec<_> = utterances
                .iter()
                .map(|u| rec.transcribe_command(u).unwrap().text)
                .collect();
            assert_eq!(normalized.len(), 1, "split or missing command for {phrase}");
            total += 1;
            let expected = canonical(phrase);
            old_matches += usize::from(segments.len() == 1 && canonical(&segments[0]) == expected);
            new_matches += usize::from(canonical(&normalized[0]) == expected);
            let words = normalized[0].to_lowercase();
            if phrase.contains("baseball") {
                assert!(
                    words.contains("blender") && words.contains("baseball bat"),
                    "{words}"
                );
            }
            if phrase == "Type in hello from Gerbs." {
                assert!(words.contains("hello from gerbs"), "{words}");
            }
            if phrase.contains("Notepad?") {
                assert!(
                    words.contains("notepad") && words.contains("type"),
                    "{words}"
                );
            }
            assert_eq!(is_stop_command(&words), phrase == "No, no, no, stop.");
            println!(
                "gain 1/{gain} {phrase:?} segmented {segments:?} norm {normalized:?} vs {full:?}"
            );
        }
    }
    println!(
        "Words matched on {old_matches}/{total} original and {new_matches}/{total} revised synthetic commands"
    );
    assert!(new_matches >= old_matches && new_matches + 1 >= total);
}

/// Separate from the tuning clips. Measure recognition with other voices
/// and deterministic room noise. No device or live speech is used here.
#[test]
#[ignore = "Requires installed Windows English voices, Silero and Parakeet"]
fn speech_with_background_noise() {
    use skystrike_voice::{
        neural_vad::{HybridVoiceDetector, SileroNeuralVad},
        tts::enumerate_tts_voices,
        vad::VadSignal,
    };
    let root = std::path::PathBuf::from(std::env::var_os("SKYSTRIKE_SPEECH_TEST_MODELS").unwrap());
    ensure_ort_initialized(&root, AcceleratorMode::Auto).unwrap();
    let mut rec = LocalMultiEngineRecognizer::new(SpeechEngineConfig {
        models_root: root.clone(),
        engine: SpeechEngineKind::ParakeetV3,
        ..Default::default()
    });
    let mut old = HybridVoiceDetector::new(16000);
    old.set_hangover_ms(1050, 1750);
    old.set_trailing_pad_ms(Some(300));
    let mut revised = HybridVoiceDetector::for_commands();
    for vad in [&mut old, &mut revised] {
        vad.attach_silero(
            SileroNeuralVad::load(&root.join("vad/silero_vad_v4.onnx"), 0.45).unwrap(),
        );
    }
    let mut samples = 0;
    let mut matches = [0, 0];
    let mut seed = 42u32;
    let mut voices = 0;
    let words = |s: &str| {
        s.chars()
            .filter(|c| c.is_alphanumeric())
            .flat_map(char::to_lowercase)
            .collect::<String>()
    };
    for v in enumerate_tts_voices()
        .into_iter()
        .filter(|v| v.language.starts_with("en-") && !v.id.starts_with("kitten:"))
        .take(3)
    {
        voices += 1;
        for phrase in [
            "Show me the previous page.",
            "Move the window to the left.",
            "Please do not send the message.",
            "Could you open the calculator?",
            "Type a short sentence about the weather.",
            "Find the print button.",
            "Don't stop reading.",
            "Stop now.",
        ] {
            let (hz, raw) = synthesize_text_to_pcm16(phrase, Some(&v.id)).unwrap();
            let mut pcm = vec![0; 8000];
            pcm.extend(resample_mono_i16(&raw, hz, 16000));
            pcm.extend(vec![0; 32000]);
            for s in &mut pcm {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                *s = *s / 4 + (seed >> 24) as i16 - 128;
            }
            samples += 1;
            for (n, detector) in [&mut old, &mut revised].into_iter().enumerate() {
                detector.reset();
                let mut heard = vec![];
                for frame in pcm.chunks(320) {
                    for e in detector.feed(frame) {
                        if let VadSignal::SpeechEnd { pcm } = e {
                            let out = if n == 0 {
                                rec.transcribe_16k_pcm16(&pcm)
                            } else {
                                rec.transcribe_command(&pcm)
                            }
                            .unwrap();
                            heard.push(out.text);
                        }
                    }
                }
                if heard.len() == 1 && words(&heard[0]) == words(phrase) {
                    matches[n] += 1;
                } else {
                    println!("fixture {samples}, variant {n}, {phrase:?} => {heard:?}");
                }
                if n == 1 && phrase == "Don't stop reading." {
                    assert!(!heard.iter().any(|t| is_stop_command(t)));
                }
            }
        }
    }
    println!(
        "Noisy synthetic sample, {voices} voices, {samples} trials, original {}, revised {}",
        matches[0], matches[1]
    );
    assert!(samples > 0);
    assert!(
        matches[1] >= matches[0],
        "speech regression in noisy fixture"
    );
}

#[test]
#[ignore = "Requires cached Parakeet, Silero and Windows offline speech synthesis"]
fn spoken_browser_navigation_with_parakeet() {
    use skystrike_voice::{
        neural_vad::{HybridVoiceDetector, SileroNeuralVad},
        vad::VadSignal,
    };
    let root = std::path::PathBuf::from(std::env::var_os("SKYSTRIKE_SPEECH_TEST_MODELS").unwrap());
    ensure_ort_initialized(&root, AcceleratorMode::Auto).unwrap();
    let mut rec = LocalMultiEngineRecognizer::new(SpeechEngineConfig {
        models_root: root.clone(),
        engine: SpeechEngineKind::ParakeetV3,
        ..Default::default()
    });
    rec.warmup_active_engine().unwrap();
    let mut vad = HybridVoiceDetector::for_commands();
    vad.attach_silero(SileroNeuralVad::load(&root.join("vad/silero_vad_v4.onnx"), 0.45).unwrap());
    let ctx = InstantContext {
        active_app: Some("chrome.exe".into()),
        ..Default::default()
    };
    let wheel = |dy| ActionCommand::Scroll {
        x: None,
        y: None,
        dx: 0,
        dy,
    };
    let key = |k: &str| ActionCommand::Press {
        combo: k.to_owned(),
    };
    for (phrase, expected) in [
        ("Scroll down.", wheel(-600)),
        ("Can you scroll down more?", wheel(-960)),
        (
            "I want to scroll down all the way to the bottom.",
            key("end"),
        ),
        ("Scroll up to the top of the page.", key("home")),
    ] {
        let (hz, raw) = synthesize_text_to_pcm16(phrase, None).unwrap();
        let wave = resample_mono_i16(&raw, hz, 16_000);
        for gain in [1, 10] {
            vad.reset();
            let mut audio = vec![0; 8000];
            audio.extend(wave.iter().map(|s| s / gain));
            audio.extend(vec![0; 32_000]);
            let mut actions = vec![];
            for frame in audio.chunks(320) {
                for event in vad.feed(frame) {
                    if let VadSignal::SpeechEnd { pcm } = event {
                        let start = std::time::Instant::now();
                        let out = rec.transcribe_command(&pcm).unwrap();
                        assert_eq!(out.engine_used, SpeechEngineKind::ParakeetV3);
                        let action = match_instant(spoken_shortcut(&out.text), &ctx);
                        println!(
                            "Synthetic {phrase:?} 1/{gain} -> {:?} -> {action:?}, decode and parse {} ms",
                            out.text,
                            start.elapsed().as_millis()
                        );
                        actions.push(action);
                    }
                }
            }
            assert_eq!(actions, [Some(expected.clone())], "{phrase} gain 1/{gain}");
        }
    }
}

#[test]
#[ignore = "Requires cached Parakeet, Silero and Windows offline speech synthesis"]
fn spoken_browser_selection_with_parakeet() {
    use skystrike_voice::{
        neural_vad::{HybridVoiceDetector, SileroNeuralVad},
        vad::VadSignal,
    };
    let root = std::path::PathBuf::from(std::env::var_os("SKYSTRIKE_SPEECH_TEST_MODELS").unwrap());
    ensure_ort_initialized(&root, AcceleratorMode::Auto).unwrap();
    let mut rec = LocalMultiEngineRecognizer::new(SpeechEngineConfig {
        models_root: root.clone(),
        engine: SpeechEngineKind::ParakeetV3,
        ..Default::default()
    });
    rec.warmup_active_engine().unwrap();
    let mut vad = HybridVoiceDetector::for_commands();
    vad.attach_silero(SileroNeuralVad::load(&root.join("vad/silero_vad_v4.onnx"), 0.45).unwrap());
    let words = |s: &str| {
        s.to_lowercase()
            .chars()
            .filter(|c| c.is_alphanumeric())
            .collect::<String>()
    };
    for phrase in [
        "Open up my browser.",
        "Open up the other browser that's already open.",
        "Close all the browser tabs except Harbor and Forest.",
    ] {
        let (hz, raw) = synthesize_text_to_pcm16(phrase, None).unwrap();
        let wave = resample_mono_i16(&raw, hz, 16_000);
        for gain in [1, 10] {
            vad.reset();
            let mut audio = vec![0; 8000];
            audio.extend(wave.iter().map(|s| s / gain));
            audio.extend(vec![0; 32_000]);
            let mut actions = vec![];
            for frame in audio.chunks(320) {
                for event in vad.feed(frame) {
                    if let VadSignal::SpeechEnd { pcm } = event {
                        let start = std::time::Instant::now();
                        let out = rec.transcribe_command(&pcm).unwrap();
                        assert_eq!(out.engine_used, SpeechEngineKind::ParakeetV3);
                        println!(
                            "Synthetic {phrase:?} 1/{gain} -> {:?}, decode {} ms",
                            out.text,
                            start.elapsed().as_millis()
                        );
                        actions.push(words(&out.text));
                    }
                }
            }
            assert_eq!(actions, [words(phrase)], "{phrase} gain 1/{gain}");
        }
    }
}

#[test]
#[ignore = "Needs local Parakeet V3, Silero and two Windows TTS voices. In-memory audio only."]
fn speaker_reference_conflicting_commands() {
    use skystrike_voice::{
        neural_vad::{HybridVoiceDetector, SileroNeuralVad},
        playback::{FRAME, PlaybackRejector},
        tts::enumerate_tts_voices,
        vad::VadSignal,
    };
    let root = std::path::PathBuf::from(std::env::var_os("SKYSTRIKE_SPEECH_TEST_MODELS").unwrap());
    ensure_ort_initialized(&root, AcceleratorMode::Auto).unwrap();
    let mut rec = LocalMultiEngineRecognizer::new(SpeechEngineConfig {
        models_root: root.clone(),
        engine: SpeechEngineKind::ParakeetV3,
        ..Default::default()
    });
    rec.warmup_active_engine().unwrap();
    let voices = enumerate_tts_voices()
        .into_iter()
        .filter(|v| v.language.starts_with("en-") && !v.id.starts_with("kitten:"))
        .take(2)
        .collect::<Vec<_>>();
    assert_eq!(voices.len(), 2);
    let speech = |voice: usize, phrase: &str| {
        let (hz, raw) = synthesize_text_to_pcm16(phrase, Some(&voices[voice].id)).unwrap();
        resample_mono_i16(&raw, hz, 16_000)
    };
    let mut speaker = vec![0i16; 8000];
    speaker.extend(speech(0, "Open Notepad. Scroll down. Open Notepad."));
    speaker.extend(vec![0; 40_000]);
    let mut vad = HybridVoiceDetector::for_commands();
    vad.attach_silero(SileroNeuralVad::load(&root.join("vad/silero_vad_v4.onnx"), 0.45).unwrap());
    // A real negative control, two direct paths and a more reverberant
    // speaker with colored output and two delayed reflections.
    for (intent, delay, room, enabled) in [
        ("", 127, false, false),
        ("", 127, false, true),
        ("", 1903, false, true),
        ("Open Microsoft Paint.", 463, false, true),
        ("Stop.", 1363, false, true),
        ("Scroll up.", 539, false, true),
        ("", 1545, true, true),
        ("Stop.", 841, true, true),
        ("Scroll up.", 712, true, true),
    ] {
        vad.reset();
        let mut other = vec![0; 16_000];
        if !intent.is_empty() {
            other.extend(speech(1, intent));
        }
        let mut gate = PlaybackRejector::default();
        let mut recognized = vec![];
        let mut seed = 2027u32;
        let mut peak = std::time::Duration::ZERO;
        for (frame, pcm) in speaker.as_chunks::<FRAME>().0.iter().enumerate() {
            gate.reference(pcm);
            let mut mic = [0i16; FRAME];
            for (n, v) in mic.iter_mut().enumerate() {
                let i = frame * FRAME + n;
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let at = |lag| i.checked_sub(lag).map_or(0, |s| speaker[s] as i32);
                let leak = if room {
                    at(delay) / 4 + at(delay + 1) / 10 + at(delay + 89) / 12 - at(delay + 209) / 16
                } else {
                    at(delay) * 4 / 10 + at(delay + 3) / 16 + at(delay + 112) / 24
                };
                *v = (leak + other.get(i).copied().unwrap_or(0) as i32 / 2 + (seed >> 26) as i32
                    - 32)
                    .clamp(-32768, 32767) as i16;
            }
            let before = std::time::Instant::now();
            if enabled {
                gate.filter(&mut mic);
            }
            peak = peak.max(before.elapsed());
            for event in vad.feed(&mic) {
                if let VadSignal::SpeechEnd { pcm } = event {
                    let out = rec.transcribe_command(&pcm).unwrap();
                    if !out.text.trim().is_empty() {
                        recognized.push(out.text);
                    }
                }
            }
        }
        println!(
            "speaker mix enabled {enabled} room {room} phrase {intent:?} delay {delay}, decoded {recognized:?}, maximum filter time {peak:?}"
        );
        if !enabled {
            assert!(
                recognized
                    .iter()
                    .any(|s| s.to_ascii_lowercase().contains("notepad")),
                "control never reached recognition"
            );
            continue;
        }
        if intent.is_empty() {
            assert!(recognized.is_empty());
            continue;
        }
        assert_eq!(recognized.len(), 1);
        let ctx = InstantContext::default();
        if intent == "Stop." {
            assert!(is_stop_command(&recognized[0]));
        } else {
            let expected = match_instant(intent, &ctx).unwrap();
            assert_eq!(match_instant(&recognized[0], &ctx), Some(expected));
        }
    }
}

#[test]
#[ignore = "Uses two local Windows voices and cached Parakeet and Silero models"]
fn paint_spoken_handoff_with_a_pause() {
    use skystrike_voice::{
        neural_vad::{HybridVoiceDetector, SileroNeuralVad},
        tts::enumerate_tts_voices,
        vad::VadSignal,
    };
    let root = std::path::PathBuf::from(std::env::var_os("SKYSTRIKE_SPEECH_TEST_MODELS").unwrap());
    ensure_ort_initialized(&root, AcceleratorMode::Auto).unwrap();
    let mut rec = LocalMultiEngineRecognizer::new(SpeechEngineConfig {
        models_root: root.clone(),
        engine: SpeechEngineKind::ParakeetV3,
        ..Default::default()
    });
    rec.warmup_active_engine().unwrap();
    let voices = enumerate_tts_voices()
        .into_iter()
        .filter(|v| v.language.starts_with("en-") && !v.id.starts_with("kitten:"))
        .take(2)
        .collect::<Vec<_>>();
    assert_eq!(voices.len(), 2);
    for (voice_number, voice) in voices.iter().enumerate() {
        let synth = |phrase: &str| {
            let (hz, raw) = synthesize_text_to_pcm16(phrase, Some(&voice.id)).unwrap();
            let s = resample_mono_i16(&raw, hz, 16_000);
            let first = s.iter().position(|v| v.unsigned_abs() > 45).unwrap();
            let last = s.iter().rposition(|v| v.unsigned_abs() > 45).unwrap();
            s[first..=last].to_vec()
        };
        for pause in [0, 420] {
            let mut vad = HybridVoiceDetector::for_commands();
            vad.attach_silero(
                SileroNeuralVad::load(&root.join("vad/silero_vad_v4.onnx"), 0.45).unwrap(),
            );
            let mut signal = vec![0; 8000];
            if pause == 0 {
                signal.extend(synth("Open Paint, and draw a dog."));
            } else {
                signal.extend(synth("Open Microsoft Paint."));
                signal.extend(vec![0; pause * 16]);
                signal.extend(synth("Draw a dog."));
            }
            signal.extend(vec![0; 40000]);
            let mut phrases = vec![];
            for chunk in signal.chunks(320) {
                for e in vad.feed(chunk) {
                    if let VadSignal::SpeechEnd { pcm } = e {
                        phrases.push(rec.transcribe_command(&pcm).unwrap().text);
                    }
                }
            }
            println!("Synthetic speaker {voice_number}, pause {pause}ms -> {phrases:?}");
            assert_eq!(phrases.len(), 1);
            let Some((ActionCommand::LaunchApp { target }, tail)) =
                skystrike_core::instant::split_leading_live_clause(
                    &phrases[0],
                    &InstantContext::default(),
                )
            else {
                panic!("missing the Paint task in {phrases:?}");
            };
            assert!(matches!(
                target.to_ascii_lowercase().as_str(),
                "paint" | "mspaint"
            ));
            assert_eq!(
                tail.trim_matches(|c: char| !c.is_alphanumeric())
                    .to_ascii_lowercase(),
                "draw a dog"
            );
        }
    }
}
