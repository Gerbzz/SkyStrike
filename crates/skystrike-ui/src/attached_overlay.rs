//! Convert owner-pipe overlay requests into the host's existing timed renderer.
//! Input bounds are the client's last observation, in physical screen pixels.
use crate::overlay::OverlayAnnotation;
use skystrike_core::{mcp_server::OverlayAnnotationShape as Shape, region_guard::ScreenRect};

pub(crate) fn decode(raw: &[u8], screen: (i32, i32, u32, u32)) -> Option<Vec<OverlayAnnotation>> {
    if raw.len() > 32768 {
        return None;
    }
    let (r, shapes): (ScreenRect, Vec<Shape>) = serde_json::from_slice(raw).ok()?;
    if shapes.len() > 16 {
        return None;
    }
    let contains = |a: (i32, i32, u32, u32), b: &ScreenRect| {
        b.is_valid()
            && b.x >= a.0
            && b.y >= a.1
            && i64::from(b.x) + i64::from(b.width) <= i64::from(a.0) + i64::from(a.2)
            && i64::from(b.y) + i64::from(b.height) <= i64::from(a.1) + i64::from(a.3)
    };
    if !contains(screen, &r) {
        return None;
    }
    let x = |v: f64| r.x as f32 + (v * (r.width - 1) as f64).round() as f32;
    let y = |v: f64| r.y as f32 + (v * (r.height - 1) as f64).round() as f32;
    shapes
        .into_iter()
        .enumerate()
        .map(|(i, s)| {
            s.validate(i).ok()?;
            let id = format!("mcp-{i}");
            let (a, label) = match s {
                Shape::Circle {
                    center,
                    radius_px,
                    label,
                } => (
                    OverlayAnnotation::strike_circle(
                        id,
                        x(center.x),
                        y(center.y),
                        radius_px as f32,
                    ),
                    label,
                ),
                Shape::Arrow { from, to, label } => (
                    OverlayAnnotation::strike_arrow(id, x(from.x), y(from.y), x(to.x), y(to.y)),
                    label,
                ),
                Shape::NormalizedRect {
                    top_left: p,
                    bottom_right: q,
                    label,
                } => (
                    OverlayAnnotation::strike_box(
                        id,
                        x(p.x),
                        y(p.y),
                        (x(q.x) - x(p.x)).max(1.),
                        (y(q.y) - y(p.y)).max(1.),
                    ),
                    label,
                ),
                Shape::Label { at, text } => (
                    OverlayAnnotation::strike_circle(id, x(at.x), y(at.y), 8.),
                    Some(text),
                ),
                Shape::Box { bounds: b, label } => {
                    if !contains((r.x, r.y, r.width, r.height), &b) {
                        return None;
                    }
                    (
                        OverlayAnnotation::strike_box(
                            id,
                            b.x as f32,
                            b.y as f32,
                            b.width as f32,
                            b.height as f32,
                        ),
                        label,
                    )
                }
            };
            Some(if let Some(text) = label {
                a.with_label(format!("MCP · {text}"))
            } else {
                a
            })
        })
        .collect()
}
#[test]
fn attached_overlay_uses_observed_monitor_and_rejects_invalid_batches() {
    use crate::overlay::OverlayShape;
    use serde_json::json;
    let bounds = ScreenRect {
        x: -120,
        y: 0,
        width: 101,
        height: 101,
    };
    let decode_batch = |shapes| {
        decode(
            &serde_json::to_vec(&(bounds, shapes)).unwrap(),
            (-150, 0, 210, 120),
        )
    };
    let circle = json!({"circle":{"center":{"x":0.5,"y":0.5},"radius_px":3,"label":"sample"}});
    let a = decode_batch(json!([circle])).unwrap();
    assert!(matches!(
        a[0].shape,
        OverlayShape::Circle {
            cx: -70.,
            cy: 50.,
            ..
        }
    ));
    assert_eq!(a[0].label.as_deref(), Some("MCP · sample"));
    assert!(decode_batch(json!([circle,{"label":{"at":{"x":2,"y":0},"text":"bad"}}])).is_none());
    assert!(decode_batch(json!([])).unwrap().is_empty());
}
