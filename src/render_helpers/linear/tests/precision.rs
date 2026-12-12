use super::*;

fn gray(code: u32) -> u32 {
    code | (code << 10) | (code << 20) | (3 << 30)
}

fn check_codes<R: NiriRenderer>(renderer: &mut R) {
    // Every PQ10 code, including black and peak white, at every Bayer phase.
    let ramp: Vec<_> = (0..256)
        .flat_map(|y| (0..256).map(move |x| gray((y / 8) * 32 + x / 8)))
        .collect();
    let texture = TextureBuffer::from_memory(
        renderer,
        bytemuck::cast_slice(&ramp),
        Fourcc::Abgr2101010,
        (256, 256),
        false,
        1.,
        Transform::Normal,
        vec![],
    )
    .unwrap()
    .with_content_color(PQ);
    let elements = [TextureRenderElement::from_texture_buffer(
        texture,
        (0., 0.),
        1.,
        None,
        None,
        Kind::Unspecified,
    )];
    let size = (256, 256).into();
    let mut tracker = OutputDamageTracker::new(size, 1., Transform::Normal);
    let mut output = renderer
        .create_buffer(Fourcc::Abgr2101010, (256, 256).into())
        .unwrap();
    let mut composition = OutputComposition::default();
    composition.set_dither_10bit(true);
    composition.prepare(renderer, size, HDR, true, None);
    assert!(composition.linear());
    let (pixels, _) = draw(
        renderer,
        &mut composition,
        &mut tracker,
        &mut output,
        &elements,
    );
    assert_eq!(pixels.len(), ramp.len());
    for (i, (actual, expected)) in pixels.into_iter().zip(ramp).enumerate() {
        assert_eq!(actual, expected, "pixel {i}, PQ10 code {}", expected & 1023);
    }
}

fn check_dither<R: NiriRenderer>(renderer: &mut R) {
    // Exact binary16 levels for 25, 50, 100 and 200 nits and their ST 2084 codes.
    let patches = [
        (0x3400u16, 385.207644_f64),
        (0x3800, 450.408050),
        (0x3c00, 519.764225),
        (0x4000, 592.453310),
    ];
    let row = patches.map(|(v, _)| [[v, v, v, 0x3c00]; 8]);
    let texture = TextureBuffer::from_memory(
        renderer,
        bytemuck::cast_slice(&[row; 8]),
        Fourcc::Abgr16161616f,
        (32, 8),
        false,
        1.,
        Transform::Normal,
        vec![],
    )
    .unwrap()
    .with_content_color(ContentColor::Linear {
        gamut: ContentGamut::Bt2020,
        max_lum: 100,
        ref_lum: 203,
    });
    let elements = [TextureRenderElement::from_texture_buffer(
        texture,
        (0., 0.),
        1.,
        None,
        None,
        Kind::Unspecified,
    )];
    let size = (32, 8).into();
    let mut tracker = OutputDamageTracker::new(size, 1., Transform::Normal);
    let mut output = renderer
        .create_buffer(Fourcc::Abgr2101010, (32, 8).into())
        .unwrap();
    let mut composition = OutputComposition::default();
    let mut redraw = |enabled: Option<bool>, changed: bool| {
        if let Some(enabled) = enabled {
            composition.set_dither_10bit(enabled);
        }
        assert_eq!(
            composition.prepare(renderer, size, HDR, true, None),
            changed
        );
        assert!(composition.linear());
        let (pixels, damage) = draw(
            renderer,
            &mut composition,
            &mut tracker,
            &mut output,
            &elements,
        );
        if changed {
            assert_eq!(damage, [Rectangle::from_size(size)]);
        } else {
            assert!(damage.is_empty());
        }
        pixels
    };
    let plain = redraw(None, true);
    let dithered = redraw(Some(true), true);
    assert_eq!(redraw(Some(true), false), dithered);
    assert_eq!(redraw(Some(false), true), plain);
    assert_eq!(redraw(Some(true), true), dithered);

    let hdr = HdrCapture {
        reference_luminance: 203.,
        peak_luminance: 1000.,
        linear_blending: true,
        target_primaries: None,
    };
    let (captured, _) = composition.capture(renderer, size, hdr, |renderer, composition| {
        draw(renderer, composition, &mut tracker, &mut output, &elements)
    });
    assert_eq!(captured, plain);

    let mut sums = [0.; 4];
    for (i, &pixel) in dithered.iter().enumerate() {
        let patch = (i % 32) / 8;
        let expected = patches[patch].1;
        let code = pixel & 1023;
        // Hardware conversion to UNORM can truncate or round. With dithering off
        // the entire patch must still be one uniform, adjacent PQ code.
        let uniform = plain[patch * 8] & 1023;
        assert_eq!(plain[i], gray(uniform));
        assert!((f64::from(uniform) - expected).abs() < 1.);
        assert_eq!(pixel, gray(code));
        assert!((f64::from(code) - expected).abs() < 1.);
        sums[patch] += f64::from(code);
    }
    for (sum, (_, expected)) in sums.into_iter().zip(patches) {
        let mean = sum / 64.;
        assert!((mean - expected).abs() < 0.025, "{mean} vs {expected}");
    }
}

#[test]
fn pq10_dither_gles() {
    if let Some(mut renderer) = gpu::gles_renderer() {
        check_codes(&mut renderer);
        check_dither(&mut renderer);
    }
}

#[test]
fn pq10_dither_vulkan() {
    if let Some(mut renderer) = gpu::vulkan_renderer() {
        check_codes(&mut renderer);
        check_dither(&mut renderer);
    }
}
