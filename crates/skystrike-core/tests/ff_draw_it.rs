//! Integration tests for `skystrike_core::ff_draw_model` and `skystrike_core::ff_draw_geom`
//! mirrored against Freefall's `freefall/tests/test_draw.py` and `DrawTests.swift`.

use std::f64::consts::PI;

use skystrike_core::ff_draw_geom as geom;
use skystrike_core::ff_draw_model as model;

const W: i32 = 128;
const H: i32 = 96;

fn parse_draw(line: &str) -> model::DrawSpec {
    match model::DrawParser::parse_line(line, Some(W), Some(H)) {
        Some(model::DrawParseOutcome::Draw(spec)) => spec,
        other => panic!("expected Draw for {line:?}, got {other:?}"),
    }
}

fn parse_rejected(line: &str) -> String {
    match model::DrawParser::parse_line(line, Some(W), Some(H)) {
        Some(model::DrawParseOutcome::Rejected(reason)) => reason,
        other => panic!("expected Rejected for {line:?}, got {other:?}"),
    }
}

fn model_shape_to_geom(shape: model::DrawShape) -> geom::DrawShape {
    match shape {
        model::DrawShape::Box => geom::DrawShape::Box,
        model::DrawShape::Highlight => geom::DrawShape::Highlight,
        model::DrawShape::Circle => geom::DrawShape::Circle,
        model::DrawShape::Ellipse => geom::DrawShape::Ellipse,
        model::DrawShape::Line => geom::DrawShape::Line,
        model::DrawShape::Arrow => geom::DrawShape::Arrow,
        model::DrawShape::Stroke => geom::DrawShape::Stroke,
        model::DrawShape::Step => geom::DrawShape::Step,
        model::DrawShape::Label => geom::DrawShape::Label,
        model::DrawShape::Card => geom::DrawShape::Card,
        model::DrawShape::Text => geom::DrawShape::Text,
        model::DrawShape::Pen => geom::DrawShape::Pen,
        model::DrawShape::Marker => geom::DrawShape::Marker,
        model::DrawShape::Erase => geom::DrawShape::Erase,
        model::DrawShape::Answer => geom::DrawShape::Answer,
    }
}

fn to_geom_spec(spec: &model::DrawSpec) -> geom::DrawSpec {
    geom::DrawSpec {
        shape: model_shape_to_geom(spec.shape),
        nums: spec.nums.clone(),
        element: spec.element.map(|e| e as i32),
        step: spec.step.map(|s| s as i32),
        text: spec.text.clone(),
        id: spec.id.clone(),
        color: spec.color.clone(),
        keep: spec.keep,
        icon: spec.icon.clone(),
        width: spec.width.map(|w| w as i32),
        speed: spec.speed.map(|s| s as i32),
        straight: spec.straight,
    }
}

#[allow(clippy::too_many_arguments)]
fn make_board_item(
    uid: &str,
    shape: geom::DrawShape,
    name: Option<&str>,
    keep: bool,
    start: f64,
    rect: geom::Rect2D,
    window: Option<u32>,
    on_element: bool,
) -> geom::DrawItem {
    let mut spec = geom::DrawSpec::new(shape);
    spec.id = name.map(ToOwned::to_owned);
    spec.keep = keep;
    if shape == geom::DrawShape::Answer {
        spec.text = Some("answer".to_string());
    }
    geom::DrawItem::new(
        uid,
        spec,
        geom::DrawPlacement::new(rect),
        start,
        geom::draw_limits::LIFE_SECS,
        geom::draw_limits::DEFAULT_DRAW_TIME_SECS,
        window,
        on_element,
    )
}

// ---------------------------------------------------------------------------
// 1. Grammar, canonical line round-trips, aliases, and lenient formatting
// ---------------------------------------------------------------------------

#[test]
fn every_shape_parses_to_canonical_line_and_roundtrips() {
    let cases: [(&str, model::DrawSpec); 19] = [
        (
            r#"box 10 10 50 20 "Save" @s color=red keep"#,
            model::DrawSpec::new(model::DrawShape::Box)
                .with_nums([10, 10, 50, 20])
                .with_text("Save")
                .with_id("s")
                .with_color("red")
                .with_keep(true),
        ),
        (
            "rect 1 1 5 5",
            model::DrawSpec::new(model::DrawShape::Box).with_nums([1, 1, 5, 5]),
        ),
        (
            "highlight 2 3 10 12",
            model::DrawSpec::new(model::DrawShape::Highlight).with_nums([2, 3, 10, 12]),
        ),
        (
            "circle 40 40 15",
            model::DrawSpec::new(model::DrawShape::Circle).with_nums([40, 40, 15]),
        ),
        (
            "ellipse 10 10 30 20",
            model::DrawSpec::new(model::DrawShape::Ellipse).with_nums([10, 10, 30, 20]),
        ),
        (
            "oval 10 10 30 20",
            model::DrawSpec::new(model::DrawShape::Ellipse).with_nums([10, 10, 30, 20]),
        ),
        (
            "line 0 0 50 50 width=6",
            model::DrawSpec::new(model::DrawShape::Line)
                .with_nums([0, 0, 50, 50])
                .with_width(6),
        ),
        (
            r#"arrow 10 80 40 18 "Go" straight"#,
            model::DrawSpec::new(model::DrawShape::Arrow)
                .with_nums([10, 80, 40, 18])
                .with_text("Go")
                .with_straight(true),
        ),
        (
            "stroke 1 1 20 20 40 5 speed=slow",
            model::DrawSpec::new(model::DrawShape::Stroke)
                .with_nums([1, 1, 20, 20, 40, 5])
                .with_speed(300),
        ),
        (
            r#"step 2 40 40 "Then this""#,
            model::DrawSpec::new(model::DrawShape::Step)
                .with_step(2)
                .with_nums([40, 40])
                .with_text("Then this"),
        ),
        (
            r#"label 30 30 "Here" icon=star.fill"#,
            model::DrawSpec::new(model::DrawShape::Label)
                .with_nums([30, 30])
                .with_text("Here")
                .with_icon("star.fill"),
        ),
        (
            r#"card 30 30 "Line one\nLine two""#,
            model::DrawSpec::new(model::DrawShape::Card)
                .with_nums([30, 30])
                .with_text("Line one\nLine two"),
        ),
        (
            r#"text 10 10 "hi" blue"#,
            model::DrawSpec::new(model::DrawShape::Text)
                .with_nums([10, 10])
                .with_text("hi")
                .with_color("blue"),
        ),
        (
            "pen 10 10 20 0 0 20 speed=fast width=3",
            model::DrawSpec::new(model::DrawShape::Pen)
                .with_nums([10, 10, 20, 0, 0, 20])
                .with_width(3)
                .with_speed(1600),
        ),
        (
            "highlighter 5 5 40 0",
            model::DrawSpec::new(model::DrawShape::Marker).with_nums([5, 5, 40, 0]),
        ),
        (
            "erase @s",
            model::DrawSpec::new(model::DrawShape::Erase).with_id("s"),
        ),
        (
            "erase 0 0 10 10",
            model::DrawSpec::new(model::DrawShape::Erase).with_nums([0, 0, 10, 10]),
        ),
        (
            r###"answer "## Steps\n1. Open\n2. Click""###,
            model::DrawSpec::new(model::DrawShape::Answer).with_text("## Steps\n1. Open\n2. Click"),
        ),
        (
            "answer the search is at the top",
            model::DrawSpec::new(model::DrawShape::Answer).with_text("the search is at the top"),
        ),
    ];

    for (line, expected) in cases {
        let parsed = parse_draw(line);
        assert_eq!(parsed, expected, "line: {line}");
        let canonical = parsed.format_line();
        let reparsed = parse_draw(&canonical);
        assert_eq!(reparsed, parsed, "canonical round-trip failed for: {line}");
        assert_eq!(reparsed.format_line(), canonical);
    }

    assert_eq!(
        parse_draw("pen 10 10 20 0 0 20 speed=fast width=3").format_line(),
        "pen 10 10 20 0 0 20 width=3 speed=1600"
    );
    assert_eq!(
        parse_draw("ink box 1 1 5 5"),
        model::DrawSpec::new(model::DrawShape::Box).with_nums([1, 1, 5, 5])
    );
    assert_eq!(
        model::DrawParser::parse_line("clear", Some(W), Some(H)),
        Some(model::DrawParseOutcome::ClearInk)
    );
    assert_eq!(
        model::DrawParser::parse_line("ink clear", Some(W), Some(H)),
        Some(model::DrawParseOutcome::ClearInk)
    );
}

#[test]
fn draw_shape_enum_metadata_and_aliases_are_consistent() {
    assert_eq!(model::DrawShape::ALL.len(), 15);
    for shape in model::DrawShape::ALL {
        let verb = shape.as_str();
        assert_eq!(model::DrawShape::from_verb(verb), Some(shape));
        assert_eq!(verb.parse::<model::DrawShape>(), Ok(shape));
        assert_eq!(shape.to_string(), verb);
        assert!(model::DrawParser::is_draw_verb(verb));
    }
    assert!(model::DrawParser::is_draw_verb("clear"));
    assert!("notashape".parse::<model::DrawShape>().is_err());

    for &(alias, canonical) in model::DrawParser::ALIASES {
        assert_eq!(model::DrawParser::resolve_alias(alias), canonical);
        let expected = model::DrawShape::from_verb(canonical).unwrap();
        assert_eq!(
            model::DrawShape::from_verb_or_alias(&alias.to_ascii_uppercase()),
            Some(expected)
        );
    }
}

#[test]
fn lenient_formatting_bullets_call_syntax_and_tokenizer() {
    assert_eq!(
        parse_draw("1. `rectangle(1, 2, 10, 20);`"),
        model::DrawSpec::new(model::DrawShape::Box).with_nums([1, 2, 10, 20])
    );
    assert_eq!(
        parse_draw("- badge 4 #9 \u{201C}Next\u{201D}"),
        model::DrawSpec::new(model::DrawShape::Step)
            .with_step(4)
            .with_element(9)
            .with_text("Next")
    );
    assert_eq!(
        parse_draw("* callout 10 10 'Line\\t1' colour=teal id=note_1"),
        model::DrawSpec::new(model::DrawShape::Card)
            .with_nums([10, 10])
            .with_text("Line\t1")
            .with_color("teal")
            .with_id("note_1")
    );
    assert_eq!(
        parse_draw("• polyline 1, 1, 5, 5, 10, 10"),
        model::DrawSpec::new(model::DrawShape::Stroke).with_nums([1, 1, 5, 5, 10, 10])
    );
    assert_eq!(
        parse_draw("> eraser @old"),
        model::DrawSpec::new(model::DrawShape::Erase).with_id("old")
    );
    assert_eq!(
        parse_draw("answer: it is in the sidebar").text_of(),
        "it is in the sidebar"
    );
    assert_eq!(
        parse_draw(r#"answer: "quoted \"hi\"""#).text_of(),
        r#"quoted "hi""#
    );

    // Tokenizer handles commas, tabs, escapes, and rejects unterminated quotes.
    assert_eq!(
        model::DrawParser::tokenize(r#"10, 20 "a \"b\", c" color=red"#),
        Some(vec![
            "10".to_string(),
            "20".to_string(),
            r#""a \"b\", c""#.to_string(),
            "color=red".to_string(),
        ])
    );
    assert_eq!(model::DrawParser::tokenize(r#""unterminated"#), None);
}

#[test]
fn element_ref_shapes_accept_and_reject_properly() {
    let box_el = parse_draw(r#"box #2 "Search" color=#ff3b30cc"#);
    assert_eq!(box_el.shape, model::DrawShape::Box);
    assert_eq!(box_el.element, Some(2));
    assert_eq!(box_el.text.as_deref(), Some("Search"));
    assert_eq!(box_el.color.as_deref(), Some("#ff3b30cc"));
    assert_eq!(box_el.format_line(), r#"box #2 "Search" color=#ff3b30cc"#);

    assert_eq!(parse_draw(r#"step 3 #1 "Type""#).step, Some(3));
    assert_eq!(parse_draw(r#"step 3 #1 "Type""#).element, Some(1));
    assert_eq!(
        parse_draw(r#"answer #1 "That one""#),
        model::DrawSpec::new(model::DrawShape::Answer)
            .with_element(1)
            .with_text("That one")
    );
    assert_eq!(parse_draw("highlight #3").element, Some(3));
    assert_eq!(parse_draw("circle #4").element, Some(4));
    assert_eq!(parse_draw("ellipse #5").element, Some(5));
    assert_eq!(parse_draw(r#"arrow #6 "Click""#).element, Some(6));
    assert_eq!(parse_draw(r#"label #7 "Tag""#).element, Some(7));
    assert_eq!(parse_draw(r#"card #8 "Body""#).element, Some(8));
    assert_eq!(
        parse_draw(&format!("box #{}", model::DrawLimits::MAX_ELEMENT_ID)).element,
        Some(model::DrawLimits::MAX_ELEMENT_ID)
    );

    // Non-element shapes reject #N.
    for line in [
        "line #1",
        "stroke #1",
        r#"text #1 "hi""#,
        "pen #1",
        "marker #1",
        "erase #1",
    ] {
        assert!(
            parse_rejected(line).contains("not #N"),
            "expected 'not #N' for {line}"
        );
    }

    // Out-of-range element IDs rejected.
    assert!(parse_rejected("box #0").contains("no element #0"));
    assert!(
        parse_rejected(&format!("box #{}", model::DrawLimits::MAX_ELEMENT_ID + 1))
            .contains("no element")
    );
}

// ---------------------------------------------------------------------------
// 2. Validation, error messages, and prose disambiguation
// ---------------------------------------------------------------------------

#[test]
fn validation_rejects_invalid_geometry_options_and_limits() {
    let cases = [
        ("box 100 90 50 20", "runs outside screenshot"),
        ("box 128 0 1 1", "outside screenshot"),
        ("box 1 1 0 5", "positive W H"),
        ("box 1 1 5 -2", "positive W H"),
        ("pen 120 10 50 0", "runs outside screenshot at 170,10"),
        ("pen 10 10 -20 0", "runs outside screenshot at -10,10"),
        ("stroke 1 1", "2-48 points"),
        ("stroke 1 1 200 1", "outside screenshot"),
        ("box 1 1 5 5 frobnicate", "unknown box option"),
        ("box 1 1 5 5 color=chartreuse", "unknown color"),
        ("box 1 1 5 5 @no!", "bad id"),
        ("step 0 5 5", "1-99"),
        ("step 100 5 5", "1-99"),
        ("line 1 1 1 1", "two different points"),
        ("arrow 5 5 5 5", "two different points"),
        ("label 5 5", "label needs"),
        (r#"label 5 5 """#, "label needs text"),
        ("erase 1 1 5 5 @x", "erase needs"),
        ("erase @s keep", "erase needs"),
        ("line 0 0 5 5 width=0", "width must be"),
        ("line 0 0 5 5 width=30", "width must be"),
        ("pen 1 1 2 2 speed=9", "speed must be"),
        ("pen 1 1 2 2 speed=4001", "speed must be"),
        ("box 1 1 5 5 speed=fast", "unknown box option"),
        ("box 1 1 5 5 straight", "unknown box option"),
        ("box 1 1 5 5 icon=star.fill", "unknown box option"),
        (r#"label 5 5 "open"#, "unterminated"),
        ("circle 64 48 0", "positive R"),
        ("circle 64 48 200", "larger than the screenshot"),
        (r#"line 1 1 5 5 "nope""#, "takes no text"),
        ("ink bogus 1 2 3", "ink needs a shape"),
    ];

    for (line, expected_substr) in cases {
        let reason = parse_rejected(line);
        assert!(
            reason.contains(expected_substr),
            "{line} -> expected {expected_substr:?} in {reason:?}"
        );
    }

    // Exact boundary lengths for label, text, card, answer, stroke, pen, id.
    let label_120 = format!(
        r#"label 5 5 "{}""#,
        "x".repeat(model::DrawLimits::MAX_LABEL)
    );
    assert_eq!(parse_draw(&label_120).text_of().len(), 120);
    let label_121 = format!(
        r#"label 5 5 "{}""#,
        "x".repeat(model::DrawLimits::MAX_LABEL + 1)
    );
    assert!(parse_rejected(&label_121).contains("1-120 printable"));

    let card_600 = format!(r#"card 5 5 "{}""#, "x".repeat(model::DrawLimits::MAX_CARD));
    assert_eq!(parse_draw(&card_600).text_of().len(), 600);
    let card_601 = format!(
        r#"card 5 5 "{}""#,
        "x".repeat(model::DrawLimits::MAX_CARD + 1)
    );
    assert!(parse_rejected(&card_601).contains("600"));

    let answer_4000 = format!(r#"answer "{}""#, "x".repeat(model::DrawLimits::MAX_ANSWER));
    assert_eq!(parse_draw(&answer_4000).text_of().len(), 4000);
    let answer_4001 = format!(
        r#"answer "{}""#,
        "x".repeat(model::DrawLimits::MAX_ANSWER + 1)
    );
    assert!(parse_rejected(&answer_4001).contains("4000"));

    // Control characters inside card/answer are rejected.
    assert!(parse_rejected("answer \"hello\x07world\"").contains("control characters"));

    // Stroke max points (48 ok, 49 rejected).
    let stroke_48 = format!("stroke {}", "1 1 ".repeat(48));
    assert_eq!(parse_draw(&stroke_48).nums.len(), 96);
    let stroke_49 = format!("stroke {}", "1 1 ".repeat(49));
    assert!(parse_rejected(&stroke_49).contains("2-48 points"));

    // Pen max moves (64 ok, 65 rejected).
    let pen_64 = format!("pen 1 1 {}", "1 0 ".repeat(64));
    assert_eq!(parse_draw(&pen_64).nums.len(), 2 + 128);
    let pen_65 = format!("pen 1 1 {}", "1 0 ".repeat(65));
    assert!(parse_rejected(&pen_65).contains("1-64 moves"));

    // ID length boundary (24 ok, 25 rejected).
    let id_24 = format!("box 1 1 5 5 @{}", "a".repeat(24));
    assert_eq!(
        parse_draw(&id_24).id.as_deref(),
        Some("a".repeat(24).as_str())
    );
    let id_25 = format!("box 1 1 5 5 @{}", "a".repeat(25));
    assert!(parse_rejected(&id_25).contains("bad id"));

    // Valid edge values.
    assert_eq!(parse_draw("step 99 5 5").step, Some(99));
    assert_eq!(parse_draw("line 0 0 5 5 width=24").width, Some(24));
    assert_eq!(parse_draw("pen 1 1 2 2 speed=50").speed, Some(50));
    assert_eq!(parse_draw("pen 1 1 2 2 speed=4000").speed, Some(4000));
    assert_eq!(parse_draw("pen 1 1 2 2 speed=normal").speed, Some(700));
    assert_eq!(parse_draw("circle 64 48 128").nums, vec![64, 48, 128]);
}

#[test]
fn prose_comments_and_non_draw_lines_return_none() {
    for line in [
        "",
        "   \t  ",
        "# comment",
        "// another comment",
        "click 10 20",
        "Step 1: open settings",
        "Label the field",
        "Line 3 of the file",
        "Text me later",
        "Answer the question",
        "Erase the field",
        "Box it up",
        "Pen the note",
        "clear the field first",
        "Clear the desktop",
        "Ink the paper",
    ] {
        assert_eq!(
            model::DrawParser::parse_line(line, Some(W), Some(H)),
            None,
            "expected None for {line:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// 3. Normalized 0..=1000 grid scaling to physical frame pixels
// ---------------------------------------------------------------------------

#[test]
fn grid_lines_scale_to_frame_pixels_like_clicks() {
    // 1000 x 500 frame on the 0..=1000 grid: x by ~1, y by ~0.5.
    let grid_parse = |line: &str| match model::DrawParser::parse_line(line, Some(1001), Some(1001))
    {
        Some(model::DrawParseOutcome::Draw(spec)) => spec,
        other => panic!("expected grid Draw for {line:?}, got {other:?}"),
    };

    let box_px = grid_parse(r#"box 100 100 200 200 "Here""#)
        .to_frame_pixels(1000, 500)
        .unwrap();
    assert_eq!(box_px.nums, vec![100, 50, 200, 100]);
    assert_eq!(box_px.format_line(), r#"box 100 50 200 100 "Here""#);

    let pen_px = grid_parse("pen 100 100 100 100")
        .to_frame_pixels(1000, 500)
        .unwrap();
    assert_eq!(pen_px.nums, vec![100, 50, 100, 50]);

    let stroke_px = grid_parse("stroke 0 0 500 500")
        .to_frame_pixels(1000, 500)
        .unwrap();
    assert_eq!(stroke_px.nums, vec![0, 0, 500, 250]);

    let step_px = grid_parse("step 1 500 500")
        .to_frame_pixels(1000, 500)
        .unwrap();
    assert_eq!(step_px.nums, vec![500, 250]);

    let answer_px = grid_parse(r#"answer 500 500 "x""#)
        .to_frame_pixels(1000, 500)
        .unwrap();
    assert_eq!(answer_px.nums, vec![500, 250]);

    let circle_px = grid_parse("circle 500 500 100")
        .to_frame_pixels(1000, 500)
        .unwrap();
    assert_eq!(circle_px.nums, vec![500, 250, 75]);

    // Element-anchored and unanchored answers pass through untouched.
    let el_box = grid_parse("box #2").to_frame_pixels(1000, 500).unwrap();
    assert_eq!(el_box.element, Some(2));
    assert!(el_box.nums.is_empty());

    let free_ans = grid_parse(r#"answer "hello""#)
        .to_frame_pixels(1000, 500)
        .unwrap();
    assert!(free_ans.nums.is_empty());

    // Error cases: non-positive frame, collapsing line/arrow, collapsing pen.
    assert!(
        model::DrawSpec::new(model::DrawShape::Box)
            .with_nums([10, 10, 50, 50])
            .to_frame_pixels(0, 500)
            .is_err()
    );
    assert!(
        model::DrawSpec::new(model::DrawShape::Arrow)
            .with_nums([10, 10, 11, 10])
            .to_frame_pixels(10, 10)
            .unwrap_err()
            .contains("two different points in pixels")
    );
    assert!(
        model::DrawSpec::new(model::DrawShape::Pen)
            .with_nums([10, 10, 1, 0])
            .to_frame_pixels(10, 10)
            .unwrap_err()
            .contains("longer than one pixel")
    );
}

// ---------------------------------------------------------------------------
// 4. Budget, legacy v1 detection, security, colors, lifetimes, and feedback
// ---------------------------------------------------------------------------

#[test]
fn budget_enforces_per_turn_per_window_kept_answers_and_release() {
    let mut b = model::DrawBudget::new();
    b.per_turn = 3;
    b.per_window = 5;
    b.window_secs = 10.0;
    b.max_kept = 2;
    b.answers_per_turn = 2;

    let k0 = parse_draw("box 1 1 5 5 @k0 keep");
    let k1 = parse_draw("box 1 1 5 5 @k1 keep");
    let k2 = parse_draw("box 1 1 5 5 @k2 keep");
    let plain = parse_draw("box 1 1 5 5");

    assert!(b.check(Some(&k0), 0.0).is_ok());
    assert!(b.check(Some(&k1), 0.0).is_ok());
    assert!(b.check(Some(&k2), 0.0).unwrap_err().contains("kept"));

    // Erasing @k0 frees its kept slot; k2 now succeeds.
    assert!(b.check(Some(&parse_draw("erase @k0")), 0.0).is_ok());
    assert!(b.check(Some(&k2), 0.0).is_ok());
    assert_eq!(b.kept_count(), 2);

    // 4th draw in the same turn is refused.
    assert!(
        b.check(Some(&plain), 0.0)
            .unwrap_err()
            .contains("this turn")
    );

    // New turn: 2 more draws hit per_window (3 + 2 = 5).
    b.new_turn();
    assert!(b.check(Some(&plain), 1.0).is_ok());
    assert!(b.check(Some(&plain), 1.0).is_ok());

    b.new_turn();
    assert!(b.check(Some(&plain), 2.0).unwrap_err().contains("too fast"));
    // Once the 10 s window moves on, drawing succeeds again.
    assert!(b.check(Some(&plain), 20.0).is_ok());

    // Answer cards are capped at 2 per turn.
    b.new_turn();
    let ans_a = parse_draw(r#"answer "a""#);
    let ans_b = parse_draw(r#"answer "b""#);
    let ans_c = parse_draw(r#"answer "c""#);
    assert!(b.check(Some(&ans_a), 30.0).is_ok());
    assert!(b.check(Some(&ans_b), 30.0).is_ok());
    assert!(
        b.check(Some(&ans_c), 30.0)
            .unwrap_err()
            .contains("answer cards")
    );

    // Clear frees all kept slots.
    assert!(b.check(None, 30.0).is_ok());
    assert_eq!(b.kept_count(), 0);

    // Dismissed and release free named and anonymous kept slots.
    let mut b2 = model::DrawBudget::new();
    b2.max_kept = 2;
    let named = parse_draw("box 1 1 5 5 @a keep");
    let anon = parse_draw("box 1 1 5 5 keep");
    let c_kept = parse_draw("box 1 1 5 5 @c keep");
    let d_kept = parse_draw("box 1 1 5 5 @d keep");
    assert!(b2.check(Some(&named), 0.0).is_ok());
    assert!(b2.check(Some(&anon), 0.0).is_ok());
    assert!(b2.check(Some(&c_kept), 0.0).unwrap_err().contains("kept"));

    b2.dismissed(&["a".to_string()]);
    assert!(b2.check(Some(&c_kept), 0.0).is_ok());

    b2.release(&anon);
    assert!(b2.check(Some(&d_kept), 0.0).is_ok());
    assert_eq!(b2.kept_count(), 2);

    // Releasing a non-kept drawing is a no-op.
    b2.release(&parse_draw("box 1 1 5 5 @x"));
    assert_eq!(b2.kept_count(), 2);

    // Redrawing @c without `keep` frees its kept slot.
    assert!(b2.check(Some(&parse_draw("box 1 1 5 5 @c")), 0.0).is_ok());
    assert_eq!(b2.kept_count(), 1);
}

#[test]
fn legacy_v1_detection_matches_freefall() {
    assert!(parse_draw("circle 40 18 12").is_legacy());
    assert!(parse_draw("highlight 4 10 80 16").is_legacy());
    assert!(parse_draw("arrow 1 1 9 9").is_legacy());

    for line in [
        r#"circle 40 18 12 "x""#,
        "arrow 1 1 9 9 red",
        "arrow 1 1 9 9 straight",
        "highlight 4 10 80 16 keep",
        "highlight 4 10 80 16 @h",
        "circle #1",
        "box 1 1 5 5",
        "pen 1 1 2 2",
        r#"answer "x""#,
    ] {
        assert!(
            !parse_draw(line).is_legacy(),
            "should not be legacy: {line}"
        );
    }
}

#[test]
fn security_links_secrets_system_icons_and_alpha_floor() {
    // Links become plain text.
    let ans = parse_draw(
        r#"answer "Open [the docs](https://evil.example/x) or <https://evil.example/y> now""#,
    );
    assert_eq!(ans.text_of(), "Open the docs or https://evil.example/y now");
    let raw = ans.format_line();
    assert!(!raw.contains("](") && !raw.contains("<https"));
    assert_eq!(
        parse_draw(r#"card 5 5 "See [here](javascript:alert(1)""#).text_of(),
        "See here"
    );
    assert_eq!(
        model::DrawParser::strip_links("no [link] here (ok)"),
        "no [link] here (ok)"
    );

    // Drawn words never ask for a password or verification code.
    for line in [
        r#"label 5 5 "Enter your password""#,
        r#"answer "Please type the verification code we sent""#,
        r#"card 5 5 "Confirm your Apple ID passcode here""#,
        r#"text 5 5 "What is your PIN?""#,
        r#"box 1 1 5 5 "Re-enter password""#,
        r#"step 1 5 5 "Paste the 2FA code""#,
    ] {
        assert!(
            parse_rejected(line).contains("password or code"),
            "expected secret refusal for {line}"
        );
    }
    // Benign mentions of passwords or code are allowed.
    for line in [
        r#"label 5 5 "Password""#,
        r#"answer "Open Settings > Passwords to see saved logins""#,
        r#"box 1 1 5 5 "Password field""#,
        r#"answer "The code is in the README""#,
    ] {
        let _ = parse_draw(line);
    }

    // Refused OS icons and near-invisible alpha.
    for icon in model::DrawLimits::REFUSED_ICONS {
        let line = format!(r#"label 5 5 "x" icon={icon}"#);
        assert!(parse_rejected(&line).contains("not allowed"));
    }
    assert_eq!(
        parse_draw(r#"label 5 5 "x" icon=lock.fill"#)
            .icon
            .as_deref(),
        Some("lock.fill")
    );
    assert!(parse_rejected("box 1 1 5 5 color=#ff000010").contains("nearly invisible"));
    assert_eq!(
        parse_draw("box 1 1 5 5 color=#ff000040").color.as_deref(),
        Some("#ff000040")
    );

    // Color resolver enforces MIN_ALPHA floor and matches across both modules.
    for &name in model::DrawLimits::COLORS {
        let m_col = model::DrawColor::rgba(Some(name)).expect("model named color");
        let g_col = geom::DrawColor::rgba(Some(name)).expect("geom named color");
        assert!((m_col.r - g_col.r).abs() < 1e-12);
        assert!((m_col.g - g_col.g).abs() < 1e-12);
        assert!((m_col.b - g_col.b).abs() < 1e-12);
        assert!((m_col.a - g_col.a).abs() < 1e-12);
        assert_eq!(m_col.to_u8_rgba()[3], 0xFF);
    }
    let m_faint = model::DrawColor::rgba(Some("#12345601")).unwrap();
    let g_faint = geom::DrawColor::rgba(Some("#12345601")).unwrap();
    assert!((m_faint.a - f64::from(model::DrawLimits::MIN_ALPHA) / 255.0).abs() < 1e-12);
    assert!((m_faint.a - g_faint.a).abs() < 1e-12);
    assert_eq!(model::DrawColor::rgba(Some("#12345")), None);
    assert_eq!(geom::DrawColor::rgba(Some("#12345")), None);
}

#[test]
fn feedback_lines_history_words_and_lifetimes() {
    assert!(
        model::DrawEventKind::Cleared
            .feedback_line(&[], true)
            .contains("cleared your drawings")
    );
    assert_eq!(
        model::DrawEventKind::Cleared.feedback_line(&[], false),
        "Your drawings were cleared."
    );
    let moved = model::DrawEventKind::Moved.feedback_line(&["save"], false);
    assert!(moved.contains("@save") && moved.contains("look again"));
    assert_eq!(
        model::DrawEventKind::Dismissed.feedback_line(&["a"], true),
        "The user dismissed @a. Do not draw it again unless asked."
    );
    assert_eq!(
        model::DrawEventKind::Dismissed.feedback_line(&["a"], false),
        "The client removed @a."
    );
    assert!(
        model::DrawEventKind::Paused
            .feedback_line(&[], true)
            .contains("paused")
    );
    assert_eq!(
        model::DrawEventKind::Resumed.feedback_line(&[], true),
        "Drawing is back on."
    );

    // DrawWords parity between ff_draw_model and ff_draw_geom, plus 40-char truncation.
    let long_label = "a".repeat(55);
    let long_box = model::DrawSpec::new(model::DrawShape::Box).with_text(long_label.clone());
    assert_eq!(
        model::DrawWords::done(&long_box),
        format!("Highlighted \"{}\"", "a".repeat(40))
    );
    assert_eq!(
        model::DrawWords::done(&long_box),
        geom::DrawWords::done(&to_geom_spec(&long_box))
    );
    for shape in model::DrawShape::ALL {
        let mut s = model::DrawSpec::new(shape);
        if shape == model::DrawShape::Step {
            s.step = Some(4);
        }
        if shape.needs_text() || shape.takes_label() {
            s.text = Some("Note".to_string());
        }
        assert_eq!(
            model::DrawWords::done(&s),
            geom::DrawWords::done(&to_geom_spec(&s)),
            "DrawWords mismatch for {shape:?}"
        );
    }

    // DrawLifetime curves.
    let box_spec = parse_draw("box 1 1 5 5");
    let life = box_spec.lifetime(10.0, 6.0, 0.45);
    assert!(!life.is_kept());
    assert_eq!(life.opacity_at(10.0), 0.0);
    assert!((life.opacity_at(10.075) - 0.5).abs() < 1e-9);
    assert_eq!(life.opacity_at(10.2), 1.0);
    assert!((life.opacity_at(life.until_secs + 0.4) - 0.5).abs() < 1e-9);
    assert_eq!(life.opacity_at(life.until_secs + 0.8), 0.0);
    assert!(!life.is_gone_at(life.until_secs + 0.8));
    assert!(life.is_gone_at(life.until_secs + 0.801));

    // Paced ink/stroke is linear; regular shapes use cubic ease-out.
    let pen_spec = parse_draw("pen 1 1 5 0");
    let pen_life = pen_spec.lifetime(0.0, 6.0, 2.0);
    assert!((pen_life.progress_at(1.0, model::DrawShape::Pen, false) - 0.5).abs() < 1e-12);
    assert!((pen_life.progress_at(1.0, model::DrawShape::Stroke, false) - 0.5).abs() < 1e-12);
    assert!((pen_life.progress_at(1.0, model::DrawShape::Box, false) - 0.875).abs() < 1e-12);
    assert_eq!(pen_life.progress_at(0.0, model::DrawShape::Pen, true), 1.0);

    let ans_spec = parse_draw(r#"answer "Always kept""#);
    assert!(ans_spec.effective_keep());
    let ans_life = model::DrawLifetime::standard(&ans_spec, 0.0);
    assert!(ans_life.is_kept());
    assert_eq!(ans_life.opacity_at(1e9), 1.0);
    assert!(!ans_life.is_gone_at(1e9));
}

// ---------------------------------------------------------------------------
// 5. ff_draw_geom: Rect2D, FrameMapping, DrawGeometry, Smooth, Polyline
// ---------------------------------------------------------------------------

#[test]
fn rect2d_null_standardization_and_frame_mapping_invariants() {
    let inverted = geom::Rect2D::new(100.0, 80.0, -40.0, -20.0);
    let std_r = inverted.standardized();
    assert_eq!(std_r, geom::Rect2D::new(60.0, 60.0, 40.0, 20.0));
    assert_eq!(inverted.center(), geom::Point2D::new(80.0, 70.0));

    // Half-open containment.
    assert!(std_r.contains_point(geom::Point2D::new(60.0, 60.0)));
    assert!(!std_r.contains_point(geom::Point2D::new(100.0, 60.0)));
    assert!(!std_r.contains_point(geom::Point2D::new(60.0, 80.0)));

    // Excessive inset produces NULL.
    let collapsed = std_r.inset_by(25.0, 0.0);
    assert!(collapsed.is_null());
    assert!(!collapsed.intersects(std_r));
    assert_eq!(collapsed.intersection_area(std_r), 0.0);
    assert!(collapsed.offset_by(10.0, 10.0).is_null());

    // Intersection area.
    let a = geom::Rect2D::new(0.0, 0.0, 20.0, 20.0);
    let b = geom::Rect2D::new(10.0, 15.0, 20.0, 20.0);
    assert_eq!(a.intersection_area(b), 50.0);

    // FrameMapping sizing, clamping, and round-trip.
    assert_eq!(
        geom::FrameMapping::frame_size(1440.0, 900.0, 2.0, 1280),
        (1280, 800)
    );
    assert_eq!(
        geom::FrameMapping::frame_size(800.0, 600.0, 1.0, 1280),
        (800, 600)
    );
    let disp = geom::DisplayGeometry::new(2, -1920.0, 100.0, 1920.0, 1080.0, 1.0);
    assert!(disp.contains(-1920.0, 100.0));
    assert!(!disp.contains(0.0, 100.0));
    assert_eq!(
        geom::DisplayGeometry::quartz_to_appkit(10.0, 200.0, 1080.0),
        (10.0, 880.0)
    );

    let m = geom::FrameMapping::new(960, 540, disp);
    let p = m.to_global(100.0, 50.0);
    assert_eq!(m.to_shot(p.x, p.y), Some((100, 50)));
    assert_eq!(m.to_shot(50.0, 50.0), None);
    // Out-of-bounds pixels clamp to frame edges.
    assert_eq!(m.to_global(-50.0, -50.0), m.to_global(0.0, 0.0));
    assert_eq!(m.to_global(9999.0, 9999.0), m.to_global(959.0, 539.0));
}

#[test]
fn draw_geometry_places_pixel_and_element_shapes_accurately() {
    let disp = geom::DisplayGeometry::new(1, 0.0, 0.0, 1000.0, 500.0, 2.0);
    let m = geom::FrameMapping::new(1000, 500, disp);
    let bounds = geom::OverlayGeometry::frame(&disp);

    // Pixel box: (10, 20, 100, 50) -> exact 1:1 pt rect.
    let mut box_spec = geom::DrawSpec::new(geom::DrawShape::Box);
    box_spec.nums = vec![10, 20, 100, 50];
    let bp = geom::DrawGeometry::place(&box_spec, Some(&m), None, Some(bounds)).unwrap();
    assert!((bp.rect.x - 10.0).abs() < 1e-9);
    assert!((bp.rect.y - 20.0).abs() < 1e-9);
    assert!((bp.rect.width - 100.0).abs() < 1e-9);
    assert!((bp.rect.height - 50.0).abs() < 1e-9);

    // Missing mapping returns None for coordinate shapes.
    assert_eq!(geom::DrawGeometry::place(&box_spec, None, None, None), None);

    // Element-targeted shapes.
    let el = geom::Rect2D::new(400.0, 200.0, 100.0, 40.0);
    for (shape, expected_rect) in [
        (geom::DrawShape::Box, el.inset_by(-4.0, -4.0)),
        (geom::DrawShape::Highlight, el.inset_by(-4.0, -4.0)),
        (geom::DrawShape::Ellipse, el.inset_by(-10.0, -8.0)),
        (geom::DrawShape::Label, el),
        (geom::DrawShape::Card, el),
        (geom::DrawShape::Answer, el),
    ] {
        let spec = geom::DrawSpec::new(shape);
        let placed = geom::DrawGeometry::place_on_element(&spec, el, Some(bounds)).unwrap();
        assert_eq!(
            placed.rect, expected_rect,
            "element placement for {shape:?}"
        );
    }
    // Non-element shape returns None from place_on_element.
    assert_eq!(
        geom::DrawGeometry::place_on_element(
            &geom::DrawSpec::new(geom::DrawShape::Line),
            el,
            Some(bounds)
        ),
        None
    );

    // Arrow to element near top-left corner picks an alternate direction inside bounds.
    let top_left_el = geom::Rect2D::new(5.0, 5.0, 30.0, 20.0);
    let (start, end) = geom::DrawGeometry::arrow_to_element(
        top_left_el,
        Some(bounds),
        geom::draw_limits::DEFAULT_ARROW_REACH,
    );
    assert!(bounds.inset_by(12.0, 12.0).contains_point(start));
    assert!(!top_left_el.contains_point(end));
    assert!(top_left_el.inset_by(-7.0, -7.0).contains_point(end));

    // Edge point from center returns center.
    assert_eq!(
        geom::DrawGeometry::edge_point(el, el.center(), el.center()),
        el.center()
    );
}

#[test]
fn curved_arrows_ellipses_catmull_rom_polyline_and_anchors() {
    let a = geom::Point2D::new(0.0, 100.0);
    let b = geom::Point2D::new(200.0, 100.0);
    let ctrl = geom::DrawGeometry::arrow_control(a, b, false).unwrap();
    assert!((ctrl.x - 100.0).abs() < 1e-9 && (ctrl.y - 60.0).abs() < 1e-9);
    assert_eq!(geom::DrawGeometry::arrow_control(a, b, true), None);

    // Sampled straight vs curved arrow.
    assert_eq!(geom::DrawGeometry::sample_arrow(a, b, true, 16), vec![a, b]);
    let curved = geom::DrawGeometry::sample_arrow(a, b, false, 10);
    assert_eq!(curved.len(), 11);
    assert_eq!(curved[0], a);
    assert_eq!(curved[10], b);

    // Arrowhead geometry.
    let angle = geom::DrawGeometry::head_angle(a, b, Some(ctrl));
    let size = geom::DrawGeometry::head_size_for_width(3.0);
    let (left, right) = geom::DrawGeometry::head_corners(b, angle, size);
    assert!((b.distance_to(left) - size).abs() < 1e-9);
    assert!((b.distance_to(right) - size).abs() < 1e-9);
    let expected_spread = 2.0 * size * (PI / 7.0).sin();
    assert!((left.distance_to(right) - expected_spread).abs() < 1e-9);

    // Circle & ellipse points start at 12 o'clock and close cleanly.
    let circle = geom::DrawGeometry::circle_points(geom::Point2D::new(20.0, 30.0), 10.0, 2);
    // Clamped to minimum 3 segments -> 4 points.
    assert_eq!(circle.len(), 4);
    assert!((circle[0].x - 20.0).abs() < 1e-9 && (circle[0].y - 20.0).abs() < 1e-9);
    assert!((circle[3].x - circle[0].x).abs() < 1e-9 && (circle[3].y - circle[0].y).abs() < 1e-9);

    // Catmull-Rom cubic Bezier interpolates every control point.
    let pts = [
        geom::Point2D::new(0.0, 0.0),
        geom::Point2D::new(30.0, 40.0),
        geom::Point2D::new(80.0, 10.0),
    ];
    let segs = geom::Smooth::segments(&pts);
    assert_eq!(segs.len(), 2);
    let p_start =
        geom::Smooth::cubic_bezier_point(pts[0], segs[0].c1, segs[0].c2, segs[0].end, 0.0);
    let p_end = geom::Smooth::cubic_bezier_point(pts[0], segs[0].c1, segs[0].c2, segs[0].end, 1.0);
    assert_eq!(p_start, pts[0]);
    assert_eq!(p_end, pts[1]);

    // Polyline pacing and clamping.
    let l_shape = [
        geom::Point2D::ZERO,
        geom::Point2D::new(100.0, 0.0),
        geom::Point2D::new(100.0, 100.0),
    ];
    assert!((geom::Polyline::length(&l_shape) - 200.0).abs() < 1e-9);
    assert_eq!(
        geom::Polyline::point_at(&l_shape, -1.0),
        Some(geom::Point2D::ZERO)
    );
    assert_eq!(
        geom::Polyline::point_at(&l_shape, 0.5),
        Some(geom::Point2D::new(100.0, 0.0))
    );
    assert_eq!(
        geom::Polyline::point_at(&l_shape, 2.0),
        Some(geom::Point2D::new(100.0, 100.0))
    );
    assert_eq!(geom::Polyline::duration(&l_shape, 200.0), 1.0);
    assert_eq!(geom::Polyline::duration(&l_shape, 10_000.0), 0.2);
    assert_eq!(geom::Polyline::duration(&l_shape, 10.0), 6.0);

    // Connector endpoints & label anchor fallback chain.
    let card = geom::Rect2D::new(300.0, 200.0, 160.0, 80.0);
    let target = geom::Rect2D::new(100.0, 220.0, 60.0, 40.0);
    assert!(geom::DrawGeometry::connector_endpoints(card, target).is_some());
    assert_eq!(
        geom::DrawGeometry::connector_endpoints(
            geom::Rect2D::new(165.0, 220.0, 100.0, 40.0),
            target
        ),
        None
    );

    let bounds = geom::Rect2D::new(0.0, 0.0, 400.0, 300.0);
    let lsize = geom::Size2D::new(100.0, 20.0);
    // Step badge near left edge flips label to the right side.
    let step_left = geom::DrawPlacement::with_points_and_anchor(
        geom::Rect2D::new(0.0, 100.0, 26.0, 26.0),
        Vec::new(),
        geom::Point2D::new(15.0, 113.0),
    );
    let step_anchor =
        geom::DrawGeometry::label_anchor(geom::DrawShape::Step, &step_left, lsize, Some(bounds));
    assert!(step_anchor.x > step_left.anchor.x);
}

// ---------------------------------------------------------------------------
// 6. DrawBoard, OverlayGeometry, OwnWindowFilter, and AnswerBlock
// ---------------------------------------------------------------------------

#[test]
fn draw_board_eviction_replacement_window_ops_and_expiry() {
    let mut board = geom::DrawBoard::new();
    let unit = geom::Rect2D::new(10.0, 10.0, 20.0, 20.0);

    // Fill 1 kept + 23 transient drawings = MAX_ON_SCREEN (24).
    board
        .add(make_board_item(
            "kept-0",
            geom::DrawShape::Box,
            Some("pinned"),
            true,
            0.0,
            unit,
            Some(1),
            false,
        ))
        .unwrap();
    for i in 0..(geom::draw_limits::MAX_ON_SCREEN - 1) {
        board
            .add(make_board_item(
                &format!("tmp-{i}"),
                geom::DrawShape::Box,
                None,
                false,
                i as f64,
                unit,
                None,
                false,
            ))
            .unwrap();
    }
    assert_eq!(board.items().len(), geom::draw_limits::MAX_ON_SCREEN);

    // Adding a 25th evicts oldest non-kept ("tmp-0"), preserving "pinned".
    let evicted = board
        .add(make_board_item(
            "tmp-new",
            geom::DrawShape::Box,
            None,
            false,
            50.0,
            unit,
            None,
            false,
        ))
        .unwrap();
    assert_eq!(evicted, vec!["tmp-0".to_string()]);
    assert!(board.items().iter().any(|it| it.name() == Some("pinned")));

    // Window move translates non-element drawings only; skips on_element = true.
    // Adding "el-tracked" while at MAX_ON_SCREEN evicts the next oldest non-kept ("tmp-1").
    let evicted_for_el = board
        .add(make_board_item(
            "el-tracked",
            geom::DrawShape::Box,
            Some("el"),
            true,
            1.0,
            unit,
            Some(1),
            true,
        ))
        .unwrap();
    assert_eq!(evicted_for_el, vec!["tmp-1".to_string()]);
    let moved_ids = board.move_window(1, 30.0, -5.0);
    assert_eq!(moved_ids, vec!["kept-0".to_string()]);
    let pinned = board.items().iter().find(|it| it.id == "kept-0").unwrap();
    assert_eq!(pinned.place.rect.origin(), geom::Point2D::new(40.0, 5.0));

    // set_place updates placement in place.
    let new_place = geom::DrawPlacement::new(geom::Rect2D::new(200.0, 200.0, 50.0, 50.0));
    board.set_place("el-tracked", new_place.clone());
    assert_eq!(
        board
            .items()
            .iter()
            .find(|it| it.id == "el-tracked")
            .unwrap()
            .place,
        new_place
    );

    // dismiss_by_id & drop_window ("tmp-1" was already evicted when "el-tracked" was added).
    assert!(board.dismiss_by_id("tmp-1").is_none());
    assert!(board.dismiss_by_id("tmp-2").is_some());
    let dropped = board.drop_window(1);
    assert_eq!(dropped.len(), 2);

    // Expire removes all remaining transient items.
    board.expire(1000.0);
    assert!(board.items().is_empty());

    // Board full of kept items refuses new non-kept item when max_on_screen == max_kept.
    let mut small = geom::DrawBoard::new();
    small.max_on_screen = 2;
    small.max_kept = 2;
    small
        .add(make_board_item(
            "a",
            geom::DrawShape::Box,
            Some("a"),
            true,
            0.0,
            unit,
            None,
            false,
        ))
        .unwrap();
    small
        .add(make_board_item(
            "b",
            geom::DrawShape::Box,
            Some("b"),
            true,
            0.0,
            unit,
            None,
            false,
        ))
        .unwrap();
    assert!(matches!(
        small.add(make_board_item(
            "c",
            geom::DrawShape::Box,
            None,
            false,
            0.0,
            unit,
            None,
            false,
        )),
        Err(geom::DrawError::Limit(_))
    ));
}

#[test]
fn overlay_multidisplay_non_overlapping_callouts_window_filter_and_markdown() {
    let main = geom::DisplayGeometry::new(1, 0.0, 0.0, 1512.0, 982.0, 2.0);
    let left = geom::DisplayGeometry::new(2, -1920.0, 100.0, 1920.0, 1080.0, 1.0);
    let ds = [main, left];

    // Seam-spanning rectangle touches both displays.
    let seam = geom::Rect2D::new(-20.0, 300.0, 40.0, 20.0);
    let mut ids: Vec<u32> = geom::OverlayGeometry::displays_touching(seam, &ds)
        .into_iter()
        .map(|d| d.id)
        .collect();
    ids.sort_unstable();
    assert_eq!(ids, vec![1, 2]);

    // Nearest display lookup for an off-screen point.
    assert_eq!(
        geom::OverlayGeometry::display_for(geom::Point2D::new(-10.0, 20.0), &ds).map(|d| d.id),
        Some(1)
    );
    assert_eq!(geom::OverlayGeometry::pixel_aligned(10.3, 0.0), 10.3);
    assert_eq!(geom::OverlayGeometry::pixel_aligned(10.3, 2.0), 10.5);

    // Non-overlapping callout placement avoids both anchor and prior callouts.
    let bounds = geom::OverlayGeometry::frame(&main);
    let anchor = geom::Rect2D::new(600.0, 400.0, 80.0, 30.0);
    let sz = geom::Size2D::new(220.0, 80.0);
    let mut placed: Vec<geom::Rect2D> = Vec::new();
    for _ in 0..4 {
        let next = geom::OverlayGeometry::place_callout_non_overlapping(
            sz,
            Some(anchor),
            geom::Point2D::ZERO,
            bounds,
            &placed,
            16.0,
            40.0,
            6.0,
        );
        assert!(bounds.contains_rect(next));
        assert!(!next.intersects(anchor));
        for prev in &placed {
            assert!(!next.intersects(*prev), "callout overlapped {prev:?}");
        }
        placed.push(next);
    }

    // OwnWindowFilter all 4 combinations.
    let overlays = [10_u32, 11];
    assert!(geom::OwnWindowFilter::choose(false, true, &overlays).shows(10, true));
    assert!(!geom::OwnWindowFilter::choose(false, true, &overlays).shows(99, true));
    assert!(!geom::OwnWindowFilter::choose(false, false, &overlays).shows(10, true));
    assert!(geom::OwnWindowFilter::choose(true, true, &overlays).shows(99, true));
    assert!(!geom::OwnWindowFilter::choose(true, false, &overlays).shows(10, true));
    assert!(geom::OwnWindowFilter::choose(true, false, &overlays).shows(99, true));

    // AnswerBlock markdown parsing edge cases (CRLF, unclosed fence, #### stays paragraph).
    let md = "# Title\r\n#### Not heading\r\n***\r\n• Bullet\r\n1000. Too many digits\r\n```\nlet x = 1;";
    assert_eq!(
        geom::AnswerBlock::parse(md),
        vec![
            geom::AnswerBlock::Heading {
                level: 1,
                text: "Title".to_string()
            },
            geom::AnswerBlock::Paragraph("#### Not heading".to_string()),
            geom::AnswerBlock::Rule,
            geom::AnswerBlock::Bullet("Bullet".to_string()),
            geom::AnswerBlock::Paragraph("1000. Too many digits".to_string()),
            geom::AnswerBlock::Code("let x = 1;".to_string()),
        ]
    );
    assert_eq!(geom::AnswerBlock::plain("  hello \r\n"), "hello");
}

// ---------------------------------------------------------------------------
// 7. End-to-end integration: parse -> budget -> grid scale -> place -> board
// ---------------------------------------------------------------------------

#[test]
fn end_to_end_parse_budget_scale_place_and_board_lifecycle() {
    let disp = geom::DisplayGeometry::new(1, 0.0, 0.0, 1440.0, 900.0, 2.0);
    let (fw, fh) = geom::FrameMapping::frame_size(disp.width_pt, disp.height_pt, disp.scale, 1280);
    let mapping = geom::FrameMapping::new(fw, fh, disp);
    let bounds = geom::OverlayGeometry::frame(&disp);

    let mut budget = model::DrawBudget::new();
    let mut board = geom::DrawBoard::new();

    let script = [
        r#"box 100 100 200 100 "Search" @search color=blue keep"#,
        "pen 100 300 200 0 0 100 speed=fast",
        r###"answer "## Steps\n1. Click Search""###,
    ];

    for (idx, line) in script.iter().enumerate() {
        let parsed = match model::DrawParser::parse_line(line, Some(1001), Some(1001)) {
            Some(model::DrawParseOutcome::Draw(s)) => s,
            other => panic!("unexpected parse result for {line}: {other:?}"),
        };
        budget.check(Some(&parsed), idx as f64).unwrap();
        let px_spec = parsed.to_frame_pixels(fw, fh).unwrap();
        let g_spec = to_geom_spec(&px_spec);

        let place = if g_spec.shape == geom::DrawShape::Answer && g_spec.nums.is_empty() {
            let rect = geom::OverlayGeometry::place_card(
                geom::Size2D::new(360.0, 200.0),
                None,
                geom::Point2D::ZERO,
                bounds,
                geom::draw_limits::DEFAULT_CARD_MARGIN,
                geom::draw_limits::DEFAULT_CARD_TOP_INSET,
            );
            geom::DrawPlacement::new(rect)
        } else {
            geom::DrawGeometry::place(&g_spec, Some(&mapping), None, Some(bounds))
                .expect("shape should place cleanly")
        };

        let draw_time = if g_spec.shape.is_ink() {
            geom::Polyline::duration(&place.points, f64::from(g_spec.speed.unwrap_or(700)))
        } else {
            geom::draw_limits::DEFAULT_DRAW_TIME_SECS
        };

        let item = geom::DrawItem::new(
            format!("item-{idx}"),
            g_spec,
            place,
            idx as f64,
            geom::draw_limits::LIFE_SECS,
            draw_time,
            None,
            false,
        );
        board.add(item).unwrap();
    }

    assert_eq!(board.items().len(), 3);
    // Box (@search keep) + Answer (kept by default) = 2 kept items on board.
    assert_eq!(board.kept_count(), 2);
    assert_eq!(budget.kept_count(), 1); // Budget tracks explicit `keep` flags.

    // Erase @search across both budget and board.
    let erase_spec = parse_draw("erase @search");
    budget.check(Some(&erase_spec), 5.0).unwrap();
    assert!(board.erase_by_name("search").is_some());
    assert_eq!(budget.kept_count(), 0);
    assert_eq!(board.items().len(), 2);

    // Clear resets both budget and board.
    budget.check(None, 6.0).unwrap();
    assert_eq!(board.clear(), 2);
    assert!(board.items().is_empty());
}
