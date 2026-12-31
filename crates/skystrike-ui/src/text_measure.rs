//! System font shaping for callouts. Approval prompts keep the stricter audited
//! bitmap alphabet. They must never rely on a possibly missing fallback glyph.
use cosmic_text::{Attrs, Buffer, Color, FontSystem, Metrics, Shaping, SwashCache, Wrap};
use skystrike_core::i18n::{Locale, sanitize_bidi_and_controls};
use std::cell::RefCell;
use tiny_skia::Pixmap;
use unicode_segmentation::UnicodeSegmentation;

pub fn locale() -> Locale {
    static LOCALE: std::sync::OnceLock<Locale> = std::sync::OnceLock::new();
    *LOCALE.get_or_init(|| {
        sys_locale::get_locale()
            .as_deref()
            .and_then(Locale::from_tag)
            .unwrap_or_else(Locale::detect_from_env)
    })
}

thread_local! {
    static FONTS:RefCell<(FontSystem,SwashCache)>=RefCell::new((FontSystem::new(),SwashCache::new()));
}

fn shape(text: &str, size: f32, draw: Option<(&mut Pixmap, i32, i32, [u8; 4])>) -> Option<f32> {
    if text.is_empty() || !size.is_finite() || !(2.0..=256.).contains(&size) {
        return None;
    }
    let safe: String = sanitize_bidi_and_controls(text)
        .graphemes(true)
        .take(512)
        .collect();
    FONTS.with(|cell| {
        let (fonts, cache) = &mut *cell.borrow_mut();
        let mut b = Buffer::new(fonts, Metrics::new(size, size * 1.25));
        b.set_wrap(fonts, Wrap::None);
        b.set_text(fonts, &safe, &Attrs::new(), Shaping::Advanced, None);
        b.shape_until_scroll(fonts, false);
        let width = b.layout_runs().next()?.line_w;
        if let Some((surface, x, y, c)) = draw {
            let w = surface.width() as i32;
            let h = surface.height() as i32;
            let data = surface.data_mut();
            b.draw(
                fonts,
                cache,
                Color::rgba(c[0], c[1], c[2], c[3]),
                |dx, dy, _, _, col| {
                    let (px, py) = (x.saturating_add(dx), y.saturating_add(dy));
                    if !(0..w).contains(&px) || !(0..h).contains(&py) {
                        return;
                    }
                    let offset = (py as usize * w as usize + px as usize) * 4;
                    let a = u32::from(col.a());
                    for (dst, src) in
                        data[offset..offset + 4]
                            .iter_mut()
                            .zip([col.r(), col.g(), col.b(), 255])
                    {
                        *dst =
                            ((u32::from(src) * a + u32::from(*dst) * (255 - a) + 127) / 255) as u8;
                    }
                },
            );
        }
        Some(width)
    })
}

pub fn measure(text: &str, size: f32) -> Option<f32> {
    shape(text, size, None)
}
pub fn draw(surface: &mut Pixmap, text: &str, x: f32, y: f32, size: f32, c: [u8; 4]) -> bool {
    shape(
        text,
        size,
        Some((surface, x.round() as i32, y.round() as i32, c)),
    )
    .is_some()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(all(windows, not(feature = "portable-backend")))]
    #[test]
    #[ignore = "requires an installed WinRT English OCR language pack"]
    fn windows_ocr_reads_known_rendered_controls() {
        use skystrike_win::ocr::{OcrConfig, PixelFormat, WinRtOcrEngine};
        let mut panel = Pixmap::new(640, 128).unwrap();
        panel.fill(tiny_skia::Color::WHITE);
        assert!(draw(
            &mut panel,
            "Open Discord",
            28.,
            24.,
            46.,
            [0, 0, 0, 255]
        ));
        let result = WinRtOcrEngine::new(OcrConfig::default())
            .recognize(panel.data(), 640, 128, PixelFormat::Rgba8, None)
            .unwrap();
        let hits = result.match_query("Discord");
        assert!(!hits.is_empty(), "{:?}", result.words);
        let (x, y) = hits[0].center();
        assert!((80..450).contains(&x) && (20..110).contains(&y));
        println!(
            "WinRT OCR matched synthetic Discord control at {x},{y} in {} ms",
            result.elapsed_ms
        );
    }
    #[test]
    fn shaped_multilingual_callouts_use_the_measured_layout() {
        if !cfg!(windows) {
            return;
        }
        let mut surface = Pixmap::new(500, 50).unwrap();
        for s in [
            "English",
            "中文",
            "日本語",
            "한국어",
            "Привет",
            "العربية",
            "🙂",
        ] {
            let w = measure(s, 18.).unwrap();
            assert!(w > 0. && w < 500.);
            assert!(draw(&mut surface, s, 1., 1., 18., [255; 4]));
            assert!(surface.data().iter().any(|b| *b != 0));
            surface.fill(tiny_skia::Color::TRANSPARENT);
        }
    }
}
