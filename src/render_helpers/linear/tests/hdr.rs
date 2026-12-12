//! Compare real Wayland surface draws against a double-precision BT.2100 reference.

use glam::{DMat3, DVec3};
use smithay::backend::renderer::TextureFilter;
use smithay::reexports::wayland_protocols::wp::color_management::v1::client::wp_color_manager_v1::{
    Primaries, RenderIntent, TransferFunction as Tf,
};
use smithay::reexports::wayland_server::protocol::wl_shm;
use wayland_client::protocol::wl_shm::Format;

use super::*;
use crate::render_helpers::surface::push_elements_from_surface_tree;
use crate::tests::Fixture;

const BT2020_Y: DVec3 = DVec3::new(0.2627, 0.6780, 0.0593);

fn pq(nits: f64) -> f64 {
    let y = (nits.max(0.) / 10000.).powf(2610. / 16384.);
    ((3424. / 4096. + 2413. / 128. * y) / (1. + 2392. / 128. * y)).powf(2523. / 32.)
}

fn inverse_hlg(v: f64) -> f64 {
    let a = 0.17883277;
    let b = 1. - 4. * a;
    let c = 0.5 - a * (4.0_f64 * a).ln();
    if v <= 0.5 {
        v * v / 3.
    } else {
        (((v - c) / a).exp() + b) / 12.
    }
}

fn tone_map(rgb: DVec3, peak: f64, white: f64, target: f64) -> DVec3 {
    // Full ICtCp matrix round trip using the rational coefficients in BT.2100.
    let lms =
        DMat3::from_cols_array(&[1688., 683., 99., 2146., 2951., 309., 262., 462., 3688.]) / 4096.;
    let ictcp = DMat3::from_cols_array(&[
        2048., 6610., 17933., 2048., -13613., -17390., 0., 7003., -543.,
    ]) / 4096.;
    let mut color = ictcp * (lms * rgb).map(pq);
    let intensity = nits(color.x);
    let knee = (target * (peak + white) - peak * white) / peak.powi(2);
    let mapped_intensity = intensity * (white + intensity * knee) / (white + intensity);
    color.x = pq(mapped_intensity);
    let mapped = lms.inverse() * (ictcp.inverse() * color).map(|x| nits(x.max(0.)));

    // Intersect the ray from gray with each violated RGB plane independently.
    let gray = mapped
        .dot(BT2020_Y)
        .min((mapped_intensity + target) / 2.)
        .clamp(0., target);
    let mut scale = 1_f64;
    for channel in mapped.to_array() {
        let bound = channel.clamp(0., target);
        if channel != bound {
            scale = scale.min((bound - gray) / (channel - gray));
        }
    }
    DVec3::splat(gray).lerp(mapped, scale).max(DVec3::ZERO)
}

fn unpack(pixel: u32) -> DVec3 {
    DVec3::from_array([0, 10, 20].map(|shift| f64::from((pixel >> shift) & 1023u32) / 1023.))
}

fn pack(rgb: DVec3, alpha: u32) -> u32 {
    let [r, g, b] = (rgb * (1023. * f64::from(alpha) / 3.))
        .round()
        .as_uvec3()
        .to_array();
    r | (g << 10) | (b << 20) | (alpha << 30)
}

fn reference(
    tf: Tf,
    primaries: Primaries,
    max_cll: Option<u32>,
    pixel: u32,
    blend: Option<(f64, f64)>,
    linear: bool,
) -> (DVec3, DVec3) {
    let to_2020 = DMat3::from_cols_array(&[
        0.627404, 0.069097, 0.016391, 0.329283, 0.919540, 0.088013, 0.043313, 0.011362, 0.895595,
    ]);
    let matrix = if primaries == Primaries::Srgb {
        to_2020
    } else {
        DMat3::IDENTITY
    };
    let alpha = f64::from(pixel >> 30) / 3.;
    let signal = unpack(pixel) / alpha;
    let (white, target) = blend.unwrap_or((203., 203.));
    let (mut rgb, peak) = if tf == Tf::Hlg {
        let scene = matrix * signal.map(inverse_hlg);
        let y = scene.dot(BT2020_Y);
        (scene * (1000. * y.powf(0.2)), Some(1000.))
    } else {
        let peak = max_cll
            .map(f64::from)
            .or_else(|| blend.is_none().then_some(10000.));
        (matrix * signal.map(nits), peak)
    };
    rgb *= white / 203.;
    if let Some(peak) = peak.map(|p| p * white / 203.).filter(|p| *p > target) {
        rgb = tone_map(rgb, peak, white.min(target), target);
    }
    let scene = rgb * alpha;
    let encoded = if blend.is_none() {
        (to_2020.inverse() * rgb / white).map(|x| x.clamp(0., 1.).powf(1. / 2.2)) * alpha
    } else if linear {
        scene.map(|x| pq(x.min(10000.)))
    } else {
        rgb.map(|x| pq(x.min(10000.))) * alpha
    };
    (encoded, scene)
}

fn check_saturated_light(label: &str, i: usize, expected: DVec3, scene: DVec3, clipped: DVec3) {
    // With high gain, projecting a bright primary onto the gamut boundary can
    // amplify roundoff relative to a weak channel. Check linear luminance to
    // 0.2% and each channel to one code in the final PQ10 signal.
    let y = expected.dot(BT2020_Y);
    let expected_pq = expected.map(pq);
    for (path, rgb) in [("scene", scene), ("clipped", clipped)] {
        let y_error = (rgb - expected).dot(BT2020_Y).abs();
        let pq_error = (rgb.map(pq) - expected_pq).abs().max_element() * 1023.;
        assert!(
            y_error < y * 0.002 && pq_error < 1.,
            "{label} {path} sample {i} got {rgb:?} nit, expected {expected:?} nit, \
             Y error {y_error} nit, PQ10 error {pq_error}"
        );
    }
}

pub(super) fn read_half(pixel: &[u8]) -> DVec3 {
    DVec3::from_array([0, 2, 4].map(|i| {
        let bits = u16::from_ne_bytes([pixel[i], pixel[i + 1]]);
        let exponent = i32::from((bits >> 10) & 31);
        assert!(
            exponent < 31 && bits >> 15 == 0,
            "invalid FP16 value {bits:#x}"
        );
        let significand = (bits & 1023) + if exponent == 0 { 0 } else { 1024 };
        f64::from(significand) * 2f64.powi(exponent.max(1) - 25)
    }))
}

// Exercise the embedded blend stage and its per-program uniform block as well
// as the renderer's built-in texture path. Zero radii leave every sample visible.
fn draw_clipped<R: NiriRenderer>(
    renderer: &mut R,
    surface: &blend::BlendSurfaceRenderElement<R>,
    color: FrameColor,
) -> Vec<DVec3> {
    use smithay::backend::renderer::gles::Uniform;
    use smithay::backend::renderer::vulkan::OwnedCustomUniform;

    use crate::render_helpers::shader_element::uniform_to_custom_owned;
    use crate::render_helpers::shaders::{mat3_uniform, NiriTexProgram};

    let program = Shaders::get(renderer)
        .unwrap()
        .clipped_surface
        .clone()
        .unwrap();
    let rect = surface.geometry(Scale::from(1.));
    let mut texture = renderer
        .create_buffer(Fourcc::Abgr16161616f, (rect.size.w, 1).into())
        .unwrap();
    let mut fb = renderer.bind(&mut texture).unwrap();
    assert!(blend::set_color(renderer, color));
    let mut frame = renderer
        .render(&mut fb, rect.size, Transform::Normal)
        .unwrap();
    frame.clear(Color32F::BLACK, &[rect]).unwrap();
    let mut uniforms = vec![
        Uniform::new("niri_scale", 1f32),
        Uniform::new("geo_size", (rect.size.w as f32, 1f32)),
        Uniform::new("corner_radius", [0f32; 4]),
        mat3_uniform("input_to_geo", glam::Mat3::IDENTITY),
    ];
    match (R::native_frame(&mut frame), program) {
        (NativeFrame::Gles(frame), NiriTexProgram::Gles(program)) => {
            uniforms.extend(FrameBlendState::uniforms_for_content(
                frame,
                surface.content(),
            ));
            frame.override_default_tex_program(program, uniforms);
        }
        (NativeFrame::Vulkan(frame), NiriTexProgram::Vulkan(program)) => {
            let mut values: Vec<_> = uniforms
                .iter()
                .filter_map(uniform_to_custom_owned)
                .collect();
            values.extend(
                blend::vulkan_blend_custom_uniforms(frame, surface.content())
                    .into_iter()
                    .map(|u| OwnedCustomUniform {
                        name: u.name.to_owned(),
                        value: u.value,
                    }),
            );
            frame.set_tex_program_override(Some((program, values)));
        }
        _ => unreachable!(),
    }
    surface
        .inner()
        .draw(&mut frame, surface.src(), rect, &[rect], &[], None)
        .unwrap();
    frame.finish().unwrap().wait().unwrap();
    blend::set_color(renderer, FrameColor::default());
    let mapping = renderer
        .copy_framebuffer(&fb, Rectangle::from_size(fb.size()), Fourcc::Abgr16161616f)
        .unwrap();
    renderer
        .map_texture(&mapping)
        .unwrap()
        .chunks_exact(8)
        .map(read_half)
        .collect()
}

fn check_surface<R: NiriRenderer>(
    renderer: &mut R,
    tf: Tf,
    primaries: Primaries,
    max_cll: Option<u32>,
) {
    let ramp = if tf == Tf::Hlg {
        [0., 0.125, 0.25, 0.5, 0.75, 1.]
    } else {
        [0., 5000., 6000., 7500., 9000., 10000.].map(pq)
    };
    let mut row = ramp.map(|x| pack(DVec3::splat(x), 3)).to_vec();
    // A colored patch distinguishes luminance-dependent gain from per-channel
    // gamma. The translucent patch checks unpremultiplication and blend order.
    row.push(pack(DVec3::new(0.75, 0.5, 0.375), 3));
    row.push(pack(DVec3::new(0.4, 0.65, 0.7), 2));
    // With 2x gain this PQ sample straddles 10,000 cd/m² in LMS.
    row.push(pack(DVec3::new(1., 0.91, 0.8), 3));
    let saturated = row.len();
    let bt2020_pq = tf == Tf::St2084Pq && primaries == Primaries::Bt2020;
    if bt2020_pq {
        // At 203/1000 nits channel clipping turns every red into (1000, 0, 0).
        // At 1200/1000 even green's Y exceeds the peak. Magenta exercises the
        // opposite face of the cube with negative green after the ICtCp round trip.
        for (rgb, levels) in [
            (DVec3::X, [7000., 8000., 9000., 10000.]),
            (DVec3::new(0.2, 1., 0.1), [3500., 5000., 7500., 10000.]),
            (DVec3::new(1., 0., 1.), [1000., 2000., 3000., 4000.]),
        ] {
            row.extend(levels.map(|n| pack((rgb * n).map(pq), 3)));
        }
    }
    let width = row.len() as i32;
    let mut f = Fixture::new();
    f.niri()
        .shm_state
        .update_formats([wl_shm::Format::Abgr2101010]);
    f.add_output(1, (100, 100));
    let id = f.add_client();
    let window = f.client(id).create_window();
    let surface = window.surface.clone();
    window.commit();
    f.roundtrip(id);
    let client = f.client(id);
    let manager = client.state.color_manager.as_ref().unwrap();
    let creator = manager.create_parametric_creator(&client.qh, ());
    creator.set_tf_named(tf);
    creator.set_primaries_named(primaries);
    if let Some(peak) = max_cll {
        creator.set_max_cll(peak);
    }
    let image = creator.create(&client.qh, ());
    let cm = manager.get_surface(&surface, &client.qh, ());
    cm.set_image_description(&image, RenderIntent::Perceptual);
    let window = client.window(&surface);
    window.set_size(width as u16, 1);
    window.attach_shm_pixels(
        width as u16,
        1,
        Format::Abgr2101010,
        bytemuck::cast_slice(&row),
    );
    window.ack_last_and_commit();
    f.double_roundtrip(id);
    let server = f
        .niri()
        .layout
        .focus()
        .unwrap()
        .toplevel()
        .wl_surface()
        .clone();
    let mut live = Vec::new();
    push_elements_from_surface_tree(
        renderer,
        &server,
        Default::default(),
        Scale::from(1.),
        1.,
        Kind::Unspecified,
        &mut |e| live.push(e),
    );
    assert_eq!(live.len(), 1);
    if tf == Tf::Hlg {
        assert!(matches!(live[0].content(), ContentColor::Hlg { .. }));
        assert!(live[0].underlying_storage(renderer).is_none());
    }

    let size = (width, 1).into();
    let mut tracker = OutputDamageTracker::new(size, 1., Transform::Normal);
    let mut output = renderer
        .create_buffer(Fourcc::Abgr2101010, (width, 1).into())
        .unwrap();
    let mut composition = OutputComposition::default();
    for blend in [
        HDR,
        Some((406., 1000.)),
        Some((100., 600.)),
        Some((1200., 1000.)),
        None,
    ] {
        for linear in [false, true] {
            composition.prepare(renderer, size, blend, linear, None);
            assert_eq!(composition.linear(), blend.is_some() && linear);
            let (pixels, _) = draw(renderer, &mut composition, &mut tracker, &mut output, &live);
            let scene = composition.linear.as_ref().map(|target| {
                let mapping = renderer
                    .copy_texture(
                        &target.sample,
                        Rectangle::from_size((width, 1).into()),
                        Fourcc::Abgr16161616f,
                    )
                    .unwrap();
                renderer
                    .map_texture(&mapping)
                    .unwrap()
                    .chunks_exact(8)
                    .map(|px| read_half(px) * 100.)
                    .collect::<Vec<_>>()
            });
            // A second content tone map in the final pass would darken this
            // already mapped highlight ramp, even though all samples are neutral.
            if linear && blend == HDR && primaries == Primaries::Bt2020 && max_cll.is_some() {
                composition.prepare(renderer, size, blend, true, Some(dv_target()));
                let (limited, _) =
                    draw(renderer, &mut composition, &mut tracker, &mut output, &live);
                assert_eq!(&limited[..6], &pixels[..6]);
                // The display gamut can reduce chroma again, but it must keep
                // the luminance of the already tone-mapped linear scene.
                let scene = scene.as_ref().unwrap();
                for i in saturated..row.len() {
                    let before = scene[i].dot(BT2020_Y);
                    let after = unpack(limited[i]).map(nits).dot(BT2020_Y);
                    assert!(
                        (after - before).abs() < before * 0.007,
                        "display gamut changed sample {i} from {before} to {after} nit"
                    );
                }
            }
            let clipped = draw_clipped(renderer, &live[0], composition.color);
            let label =
                format!("{tf:?} {primaries:?} MaxCLL={max_cll:?} {blend:?} linear={linear}");
            let mapped_ramps = bt2020_pq && max_cll.is_some() && blend.is_some();
            if mapped_ramps {
                for ramp in pixels[saturated..].chunks(4) {
                    let luminance = ramp
                        .iter()
                        .map(|&p| unpack(p).map(nits).dot(BT2020_Y))
                        .collect::<Vec<_>>();
                    assert!(
                        luminance.windows(2).all(|y| y[0] < y[1]),
                        "{label} saturated ramp lost detail: {luminance:?}"
                    );
                }
            } else if bt2020_pq && max_cll.is_none() && blend == HDR {
                assert_eq!(&pixels[saturated..], &row[saturated..], "{label}");
            }
            for (i, &pixel) in row.iter().enumerate() {
                let (encoded, light) = reference(tf, primaries, max_cll, pixel, blend, linear);
                let actual = unpack(pixels[i]);
                assert_eq!(pixels[i] >> 30, 3);
                assert!(
                    (actual - encoded).abs().max_element() * 1023. < 2.,
                    "{label} sample {i} got {actual:?}, expected {encoded:?}"
                );
                if mapped_ramps && linear && i >= saturated {
                    let scene = scene.as_ref().unwrap();
                    check_saturated_light(&label, i, light, scene[i], clipped[i] * 100.);
                    continue;
                }
                let expected = if scene.is_some() {
                    light / 100.
                } else {
                    encoded
                };
                assert!(
                    (clipped[i] - expected)
                        .abs()
                        .cmple(expected * 0.003 + DVec3::splat(0.0005))
                        .all(),
                    "{label} clipped sample {i} got {:?}, expected {expected:?}",
                    clipped[i]
                );
                if let Some(scene) = &scene {
                    let error = (scene[i] - light).abs();
                    assert!(
                        error.cmple(light * 0.003 + DVec3::splat(0.05)).all(),
                        "{label} sample {i} got {:?} nit, expected {light:?}",
                        scene[i]
                    );
                }
            }
            if primaries == Primaries::Bt2020
                && ((tf == Tf::Hlg && blend == HDR)
                    || (max_cll == Some(10000) && blend == Some((406., 1000.))))
            {
                let levels = pixels[..6]
                    .iter()
                    .map(|&p| nits(unpack(p).x))
                    .collect::<Vec<_>>();
                eprintln!("{label} PQ10 readback {levels:.2?} nit");
                if let Some(scene) = &scene {
                    let values = scene[..6].iter().map(|rgb| rgb.x).collect::<Vec<_>>();
                    eprintln!("FP16 readback {values:.2?} nit");
                }
                assert!(levels.windows(2).all(|p| p[0] < p[1]));
                assert!((levels[5] - 1000.).abs() < 6.);
                if tf == Tf::Hlg {
                    assert!((levels[4] - 203.).abs() < 2.);
                }
            }
        }
    }
}

fn check_pixels<R: NiriRenderer>(renderer: &mut R) {
    // Each reference sample represents one texel. Even at 1:1, linear filtering
    // can mix a trace of the last highlight into black before PQ encoding.
    renderer.downscale_filter(TextureFilter::Nearest).unwrap();
    renderer.upscale_filter(TextureFilter::Nearest).unwrap();
    for primaries in [Primaries::Bt2020, Primaries::Srgb] {
        check_surface(renderer, Tf::Hlg, primaries, None);
        check_surface(renderer, Tf::St2084Pq, primaries, Some(10000));
    }
    // No declared peak on HDR means the client may already have mapped its PQ output.
    check_surface(renderer, Tf::St2084Pq, Primaries::Bt2020, None);
}

#[test]
fn hlg_and_pq_highlights_gles() {
    if let Some(mut renderer) = gpu::gles_renderer() {
        check_pixels(&mut renderer);
    }
}

#[test]
fn hlg_and_pq_highlights_vulkan() {
    if let Some(mut renderer) = gpu::vulkan_renderer() {
        check_pixels(&mut renderer);
    }
}
