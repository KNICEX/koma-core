//! Exercise the public decoder with synthetic inputs and no model files.
use super::*;
use opencv::core::{Point as Pixel, Scalar, Size};

fn flat(tone: u8) -> Maps {
    Maps {
        image: Array2::from_elem((384, 384), tone),
        edge: Array2::zeros((384, 384)),
        center: Array2::ones((384, 384)),
        text: Array2::zeros((384, 384)),
    }
}
fn prepare(maps: Maps) -> Result<PreparedPage> {
    PreparedPage::from_maps(maps, |_, _| panic!("unexpected local inference"))
}
#[test]
fn blank_is_empty_and_trace_is_opt_in() -> Result<()> {
    let page = prepare(flat(255))?;
    let prediction = page.decode(0.02, Options::default())?;
    assert!(prediction.panels.is_empty());
    assert_eq!(
        serde_json::to_value(prediction)?,
        serde_json::json!({"panels":[],"reading_order":{"rtl":[],"ltr":[]},"diagnostics":[]})
    );
    assert!(page.decode_grid(f64::NAN).is_err());
    Ok(())
}
#[test]
fn repeated_decoding_respects_ocr_in_both_orientations() -> Result<()> {
    for vertical in [false, true] {
        let mut maps = flat(120);
        let mut text = maps.text.clone();
        maps.edge.row_mut(190).fill(1.);
        text.slice_mut(s![160..231, 80..91]).fill(1.);
        if vertical {
            maps.edge.swap_axes(0, 1);
            text.swap_axes(0, 1);
        }
        let page = prepare(maps)?;
        let plain = page.decode(
            0.02,
            Options {
                trace: true,
                debug: false,
            },
        )?;
        assert_eq!(plain.panels.len(), 2);
        assert_eq!(plain.reading_order.ltr, [0, 1]);
        assert_eq!(
            plain.reading_order.rtl,
            if vertical { [1, 0] } else { [0, 1] }
        );
        assert_eq!(plain.trace.unwrap().grid, page.decode_grid(0.02)?);
        let protected = prepare(Maps { text, ..page.maps })?;
        assert_eq!(protected.boxes.len(), 1);
        for t in [0.02, 0.5] {
            assert_eq!(protected.decode_grid(t)?.len(), 1);
        }
    }
    Ok(())
}
fn protrusion() -> Result<Maps> {
    let mut maps = flat(255);
    let mut image = mat(maps.image.view())?;
    let center = Pixel::new(192, 178);
    imgproc::circle(
        &mut image,
        center,
        48,
        Scalar::all(0.),
        -1,
        imgproc::LINE_8,
        0,
    )?;
    maps.image = array(&image)?;
    for i in 0..384 {
        if maps.image[[156, i]] != 0 {
            maps.edge[[156, i]] = 1.;
        }
    }
    let mut edge = mat(maps.edge.view())?;
    imgproc::ellipse(
        &mut edge,
        center,
        Size::new(48, 48),
        0.,
        207.,
        333.,
        Scalar::all(1.),
        3,
        imgproc::LINE_8,
        0,
    )?;
    maps.edge = array(&edge)?;
    Ok(maps)
}
#[test]
fn crop_is_shared_and_ocr_can_veto_it_before_inference() -> Result<()> {
    let page = PreparedPage::from_maps(protrusion()?, |_, view| {
        assert_eq!(view.dim(), (230, 288));
        let rim = filter(
            view.mapv(|x| if x == 0 { 1f32 } else { 0. }).view(),
            3,
            3,
            imgproc::MORPH_GRADIENT,
        )?;
        array(&resize(&mat(rim.view())?, 384, 384, imgproc::INTER_LINEAR)?)
    })?;
    assert!(page.curve.is_some());
    for t in [0.02, 0.5] {
        page.decode_grid(t)?;
    }
    let mut maps = protrusion()?;
    maps.text.slice_mut(s![145..205, 180..190]).fill(1.);
    assert!(prepare(maps)?.curve.is_none());
    Ok(())
}
#[test]
fn unscaled_outlines_reach_both_original_extents() -> Result<()> {
    let mut maps = flat(120);
    maps.image = Array2::from_elem((900, 600), 120);
    let page = prepare(maps)?;
    assert_eq!(page.image_size(), [600, 900]);
    let result = page.decode(
        0.02,
        Options {
            debug: true,
            trace: false,
        },
    )?;
    assert_eq!(result.panels.len(), 1);
    assert_eq!(result.reading_order.rtl, [0]);
    assert_eq!(result.reading_order.ltr, [0]);
    assert!(result.panels[0].points.contains(&Point { x: 600, y: 900 }));
    assert_eq!(result.diagnostics.len(), 3);
    Ok(())
}
#[test]
fn mismatched_maps_are_rejected_before_opencv() {
    let mut maps = flat(100);
    maps.center = Array2::zeros((768, 768));
    assert!(prepare(maps).is_err());
}
#[test]
fn short_caption_needs_a_light_interior_and_ocr() -> Result<()> {
    let mut maps = flat(0);
    maps.image.slice_mut(s![125..255, 143..241]).fill(255);
    for y in [160, 187] {
        maps.image.slice_mut(s![y..y + 16, 178..192]).fill(0);
    }
    assert!(text::detect(&maps.text, &maps.image)?.is_empty());
    maps.text.slice_mut(s![155..212, 177..194]).fill(1.);
    assert!(text::detect(&maps.text, &maps.image)?
        .iter()
        .any(|t| t.enclosed));
    maps.image.slice_mut(s![130..250, 148..236]).fill(0);
    assert!(!text::detect(&maps.text, &maps.image)?
        .iter()
        .any(|t| t.enclosed));
    Ok(())
}

#[test]
fn isolated_weak_strokes_and_dense_patches_do_not_split_a_scene() -> Result<()> {
    let mut maps = flat(120);
    maps.edge.slice_mut(s![..,100..;50]).fill(0.13);
    maps.edge.slice_mut(s![100..260, 90..210]).fill(0.92);
    assert_eq!(prepare(maps)?.decode_grid(0.02)?.len(), 1);
    Ok(())
}
#[test]
fn a_balloon_centered_over_a_gap_blocks_a_straight_cut() -> Result<()> {
    let mut m = flat(0);
    m.image.slice_mut(s![187..198, ..]).fill(255);
    let mut image = mat(m.image.view())?;
    for (tone, thickness) in [(255., -1), (0., 2)] {
        imgproc::circle(
            &mut image,
            Pixel::new(192, 192),
            43,
            Scalar::all(tone),
            thickness,
            imgproc::LINE_8,
            0,
        )?;
    }
    m.image = array(&image)?;
    m.edge.row_mut(192).fill(1.);
    m.edge.slice_mut(s![192, 150..235]).fill(0.04);
    assert_eq!(prepare(m)?.decode_grid(0.02)?.len(), 1);
    Ok(())
}
