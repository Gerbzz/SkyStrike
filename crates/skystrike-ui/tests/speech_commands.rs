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
