//! Fit overlapping outlines in simple freehand sketches before dispatch.
//! The planner supplies visible foreground objects first. A later curve may
//! enter an earlier silhouette at its ends. Keep its one visible arc only.
//! No path connects disjoint pieces and no new desktop action is added.
use super::*;
type Point = (i32, i32);

/// A numeric reference for a correction, never implicit arguments for the parser.
#[derive(Clone, Copy)]
pub(super) struct Canvas {
    window: WindowIdentity,
    placement: continuity::Placement,
    frame: VisionGeometry,
    bounds: [u16; 4],
}
impl Canvas {
    /// Called only on a complete, successfully parsed batch containing strokes.
    pub(super) fn remember(
        plan: &str,
        window: WindowIdentity,
        placement: continuity::Placement,
        frame: VisionGeometry,
    ) -> Option<Self> {
        // Native calls have already passed schema and complete-batch validation.
        let native = plan
            .trim_start()
            .starts_with(['{', '['])
            .then(|| serde_json::from_str::<serde_json::Value>(plan).ok())
            .flatten();
        let envelope = native.as_ref().and_then(|root| {
            let call = root
                .get("tool_calls")
                .unwrap_or(root)
                .get(0)
                .unwrap_or(root);
            let call = call.get("function").unwrap_or(call);
            if call.get("name")?.as_str()? != "draw_paths" {
                return None;
            }
            let args = call.get("arguments").or_else(|| call.get("args"))?;
            let parsed;
            let value = if let Some(s) = args.as_str() {
                parsed = serde_json::from_str::<serde_json::Value>(s).ok()?;
                &parsed
            } else {
                args
            };
            Some(format!(
                "<actions>\n{}\n</actions>",
                value.get("paths")?.as_str()?
            ))
        });
        let plan = envelope.as_deref().unwrap_or(plan);
        let mut bounds = None;
        for line in plan
            .trim()
            .strip_prefix("<actions>")?
            .strip_suffix("</actions>")?
            .lines()
        {
            let mut words = line.split_ascii_whitespace();
            if !matches!(
                words.next(),
                Some("curve" | "loop" | "oval" | "stroke" | "ink" | "sym")
            ) {
                continue;
            }
            match words.next()? {
                "same" if bounds.is_some() => continue,
                "fit" => (),
                _ => return None,
            }
            let mut rect = [0; 4];
            for v in &mut rect {
                *v = words.next()?.parse::<u16>().ok()?;
            }
            let [l, t, r, b] = rect;
            if r > 1000 || b > 1000 || l >= r || t >= b || bounds.is_some_and(|old| old != rect) {
                return None;
            }
            bounds = Some(rect);
        }
        Some(Self {
            window,
            placement,
            frame,
            bounds: bounds?,
        })
    }
    pub(super) fn placement(self) -> continuity::Placement {
        self.placement
    }
    pub(super) fn review_rect(
        self,
        window: WindowIdentity,
        frame: VisionGeometry,
        monitor: [i32; 4],
    ) -> Option<[i32; 4]> {
        if window != self.window || self.frame != frame || frame.monitor_rect != monitor {
            return None;
        }
        let [l, t, r, b] = self.bounds;
        let (left, top) = frame.map_norm1000_to_screen(l.into(), t.into());
        let (right, bottom) = frame.map_norm1000_to_screen(r.into(), b.into());
        // Retain a narrow margin so a broken contour at the edge is visible.
        let x = left.saturating_sub(8).max(monitor[0]);
        let y = top.saturating_sub(8).max(monitor[1]);
        let width = right.saturating_add(9).min(monitor[2]).checked_sub(x)?;
        let height = bottom.saturating_add(9).min(monitor[3]).checked_sub(y)?;
        (width >= 96 && height >= 96 && width <= 4096 && height <= 4096)
            .then_some([x, y, width, height])
    }
    pub(super) fn hint(
        self,
        window: Option<WindowIdentity>,
        placement: Option<continuity::Placement>,
        frame: VisionGeometry,
    ) -> Option<String> {
        if Some(self.window) != window
            || placement.as_ref() != Some(&self.placement)
            || self.frame != frame
        {
            return None;
        }
        let [l, t, r, b] = self.bounds;
        Some(format!(
            "Prior fitted area was fit {l} {t} {r} {b}. Recheck it against the current canvas before use."
        ))
    }
}
fn inside(poly: &[Point], (x, y): (f64, f64)) -> bool {
    let mut within = false;
    for edge in poly.windows(2) {
        let (a, b) = (edge[0], edge[1]);
        let (x1, y1, x2, y2) = (a.0 as f64, a.1 as f64, b.0 as f64, b.1 as f64);
        if (y1 > y) != (y2 > y) && x < x1 + (x2 - x1) * (y - y1) / (y2 - y1) {
            within = !within
        }
    }
    within
}
fn trim_back(points: &[Point], front: &[Point]) -> Option<Vec<Point>> {
    if points.len() < 5 || front.len() < 5 || front.first() != front.last() {
        return None;
    }
    let closed = points.first() == points.last();
    let count = points.len() - usize::from(closed);
    let hidden: Vec<_> = points[..count]
        .iter()
        .map(|&(x, y)| inside(front, (x.into(), y.into())))
        .collect();
    let buried = hidden.iter().filter(|v| **v).count();
    // Preserve nested detail, tangencies and ambiguous, mostly hidden paths.
    if buried < 2 || buried * 3 > count * 2 {
        return None;
    }
    let start = if closed {
        hidden.iter().position(|v| *v)?
    } else {
        0
    };
    let mut result = Vec::new();
    let mut entered = false;
    for i in 0..(count + usize::from(closed)) {
        let j = (start + i) % count;
        let p = points[j];
        if i > 0 {
            let prev = (j + count - 1) % count;
            if hidden[j] != hidden[prev] {
                if entered && !hidden[j] {
                    return None;
                }
                if hidden[j] {
                    entered = true
                }
                let a = points[prev];
                let at = |t: f64| {
                    (
                        a.0 as f64 + (p.0 as f64 - a.0 as f64) * t,
                        a.1 as f64 + (p.1 as f64 - a.1 as f64) * t,
                    )
                };
                let (mut lo, mut hi) = (0., 1.);
                for _ in 0..24 {
                    let mid = (lo + hi) * 0.5;
                    if inside(front, at(mid)) == hidden[prev] {
                        lo = mid
                    } else {
                        hi = mid
                    }
                }
                let (x, y) = at(hi);
                result.push((x.round() as i32, y.round() as i32));
            }
        }
        if !hidden[j] {
            result.push(p)
        }
    }
    result.dedup();
    (result.len() >= 3 && result.len() <= points.len() && result.first() != result.last())
        .then_some(result)
}

pub(super) fn compose(request: &str, cmds: &mut [ActionCommand]) -> usize {
    if !drawing_request(request)
        || cmds.len() > 96
        || !cmds
            .iter()
            .all(|cmd| matches!(cmd, ActionCommand::Stroke { .. }))
    {
        return 0;
    }
    let lower = request.to_ascii_lowercase();
    if [
        "overlap",
        "intersect",
        "transparent",
        "diagram",
        "venn",
        "grid",
        "wireframe",
        "logo",
        "pattern",
        "letter",
        "graph",
        "abstract",
        "x-ray",
    ]
    .iter()
    .any(|w| lower.contains(w))
    {
        return 0;
    }
    let mut front: Vec<Vec<Point>> = vec![];
    let mut adjusted = 0;
    for cmd in cmds {
        let ActionCommand::Stroke { points } = cmd else {
            continue;
        };
        if points.len() > 64 {
            continue;
        }
        let original = points.clone();
        for mask in &front {
            if let Some(visible) = trim_back(points, mask) {
                *points = visible;
            }
        }
        adjusted += usize::from(*points != original);
        if original.len() >= 5 && original.first() == original.last() && front.len() < 16 {
            let extent = |axis: fn(&Point) -> i32| {
                let (lo, hi) = original
                    .iter()
                    .map(axis)
                    .fold((i32::MAX, i32::MIN), |(lo, hi), x| (lo.min(x), hi.max(x)));
                hi.abs_diff(lo)
            };
            if extent(|p| p.0) >= 32 && extent(|p| p.1) >= 32 {
                front.push(original)
            }
        }
    }
    adjusted
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn repair_uses_a_standalone_fit_and_only_hints_for_same_view() {
        let example = "<actions>\ncurve fit 200 300 800 900 300 600 500 700 700 600\noval same 400 400 50 65\n</actions>";
        let parse = |text: &str| {
            parse_planner_response_in_space(text, CoordinateSpace::Norm1000, 1280, 960)
        };
        assert!(matches!(parse(example),Ok(PlannerResponse::Actions(v)) if v.len()==2));
        #[cfg(all(windows, not(feature = "portable-backend")))]
        let layout = continuity::Placement {
            bounds: [0, 0, 800, 600],
            desktop: [0, 0, 1280, 960],
            dpi: 96,
        };
        #[cfg(any(not(windows), feature = "portable-backend"))]
        let layout = ();
        let w = WindowIdentity {
            hwnd: 1,
            pid: 2,
            creation_time_100ns: 3,
        };
        let frame = VisionGeometry {
            monitor_rect: [0, 0, 1280, 960],
            frame_w: 1280,
            frame_h: 960,
        };
        let c = Canvas::remember(example, w, layout, frame).unwrap();
        let [x, y, width, height] = c.review_rect(w, frame, frame.monitor_rect).unwrap();
        assert!(x >= 0 && y >= 0 && x + width <= 1280 && y + height <= 960);
        assert!(width > 750 && width < 810 && height > 550 && height < 620);
        assert!(
            c.review_rect(WindowIdentity { pid: 9, ..w }, frame, frame.monitor_rect)
                .is_none()
        );
        assert!(c.review_rect(w, frame, [-1280, 0, 0, 960]).is_none());
        assert!(
            c.hint(Some(w), Some(layout), frame)
                .unwrap()
                .contains("fit 200 300 800 900")
        );
        assert!(
            c.hint(Some(WindowIdentity { pid: 22, ..w }), Some(layout), frame)
                .is_none()
        );
        assert!(
            c.hint(
                Some(w),
                Some(layout),
                VisionGeometry {
                    frame_w: 960,
                    ..frame
                }
            )
            .is_none()
        );
        assert!(c.hint(Some(w), None, frame).is_none());
        assert!(
            Canvas::remember(
                &example.replace("same", "fit 0 0 500 500"),
                w,
                layout,
                frame
            )
            .is_none()
        );
        assert!(parse(&example.replace("fit 200 300 800 900", "same")).is_err());
    }
    fn outline(points: Vec<Point>) -> ActionCommand {
        ActionCommand::Stroke { points }
    }
    #[test]
    fn freehand_batch_clips_only_occluded_arcs_before_the_input_gate() {
        let goal = "Open Paint and draw a dog";
        assert!(drawing_request(goal));
        assert!(drawing_request("Open up Paint, then sketch a bird."));
        assert!(drawing_request("Open Blender and draw a dog"));
        for s in [
            "open Paint and draw a dog and save it",
            "open Paint and type hello",
            "open Paint and draw a 3D model in Blender",
        ] {
            assert!(!drawing_request(s), "{s}")
        }
        let front = outline(vec![
            (-110, 10),
            (-10, 10),
            (-10, 110),
            (-110, 110),
            (-110, 10),
        ]);
        let back = outline(vec![
            (-100, 70),
            (-60, 60),
            (-20, 70),
            (-20, 170),
            (-60, 200),
            (-100, 170),
            (-100, 70),
        ]);
        let detail = outline(vec![(-62, 30), (-60, 35), (-58, 30), (-60, 28), (-62, 30)]);
        let prior = vec![front.clone(), back.clone(), detail.clone()];
        let mut cmds = prior.clone();
        assert_eq!(compose(goal, &mut cmds), 1);
        assert_eq!(cmds[0], front);
        assert_eq!(
            cmds[1],
            outline(vec![
                (-20, 110),
                (-20, 170),
                (-60, 200),
                (-100, 170),
                (-100, 110)
            ])
        );
        assert_eq!(cmds[2], detail);
        for s in [
            "draw overlapping rings",
            "draw a wireframe diagram",
            "draw a 3D object",
        ] {
            let mut c = prior.clone();
            assert_eq!(compose(s, &mut c), 0);
            assert_eq!(c, prior);
        }
    }
    #[test]
    fn never_join_disjoint_visible_lines_across_a_foreground_object() {
        let front = [(10, 10), (80, 10), (80, 80), (10, 80), (10, 10)];
        assert!(
            trim_back(
                &[(0, 20), (5, 20), (20, 20), (40, 20), (90, 20), (120, 20)],
                &front
            )
            .is_none()
        );
        assert_eq!(
            trim_back(
                &[(20, 20), (40, 20), (90, 20), (120, 20), (140, 20)],
                &front
            ),
            Some(vec![(80, 20), (90, 20), (120, 20), (140, 20)])
        );
    }

    // A deliberately intersecting test sketch. Only this test owns these points.
    #[test]
    fn planner_paths_remove_body_seam_without_erasing_nested_features() {
        let sample = r#"<actions>
loop fit 0 0 1000 1000 500 108 630 149 673 275 630 413 500 471 370 413 327 275 370 149
loop same 367 160 283 140 220 254 234 397 309 389 357 311
mirror
oval same 433 281 16 20
mirror
loop same 468 343 500 338 532 343 500 367
curve same 500 367 500 391 476 398 451 387
mirror
loop same 500 322 653 395 723 575 691 749 500 784 309 749 277 575 347 395
curve same 331 684 319 852 352 880 423 875 443 842 447 740
mirror
curve same 309 529 249 496 210 442 165 460 196 555 302 595
</actions>"#;
        let PlannerResponse::Actions(before) =
            parse_planner_response_in_space(sample, CoordinateSpace::Norm1000, 600, 600).unwrap()
        else {
            panic!()
        };
        let mut after = before.clone();
        let n = compose("open Paint and draw a dog", &mut after);
        assert_eq!(before.len(), 12);
        assert_eq!(before.len(), after.len());
        assert_eq!(&before[3..8], &after[3..8], "nested facial features");
        let (ActionCommand::Stroke { points: front }, ActionCommand::Stroke { points: back }) =
            (&after[0], &after[8])
        else {
            panic!()
        };
        assert!(
            back[1..back.len() - 1]
                .iter()
                .all(|&(x, y)| !inside(front, (x as f64, y as f64)))
        );
        assert!(n >= 3);
        println!("12 synthetic planner paths, {n} clipped, all nested details preserved");
        if let Some(dir) = std::env::var_os("SKYSTRIKE_TEST_SKETCH_DIR") {
            use std::io::Write;
            for (name, paths) in [("before", &before), ("after", &after)] {
                let mut file =
                    std::fs::File::create_new(PathBuf::from(&dir).join(format!("{name}.txt")))
                        .unwrap();
                for cmd in paths {
                    let ActionCommand::Stroke { points } = cmd else {
                        panic!()
                    };
                    for (x, y) in points {
                        write!(file, "{x},{y} ").unwrap();
                    }
                    writeln!(file).unwrap();
                }
            }
        }
    }
}
