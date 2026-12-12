use smithay::backend::renderer::element::{Element, Kind};
use smithay::backend::renderer::gles::ffi;
use smithay::utils::Scale;

use super::*;
use crate::render_helpers::blend::{ContentColor, ContentGamut, HdrPeak};
use crate::render_helpers::solid_color::{SolidColorBuffer, SolidColorRenderElement};
use crate::render_helpers::texture::{TextureBuffer, TextureRenderElement};
use crate::tests::gpu;

mod hdr;
mod precision;

const HDR: Option<(f64, f64)> = Some((203., 1000.));
const PQ: ContentColor = ContentColor::HdrPq {
    gamut: ContentGamut::Bt2020,
    peak: HdrPeak::DisplayReferred,
    ref_lum: 203,
};

fn nits(pq: f64) -> f64 {
    let p = pq.powf(32. / 2523.);
    10000. * ((p - 3424. / 4096.).max(0.) / (2413. / 128. - 2392. / 128. * p)).powf(16384. / 2610.)
}

pub(crate) fn dv_target() -> Chromaticities {
    use smithay_drm_extras::display_info::DolbyVisionCapabilities;

    // Synthetic CTA extension with one V2 low-latency RGB block.
    let mut edid = [0u8; 256];
    edid[..8].copy_from_slice(&[0, 255, 255, 255, 255, 255, 255, 0]);
    edid[126] = 1;
    edid[128..144].copy_from_slice(&[
        2, 3, 16, 0, 0xeb, 1, 0x46, 0xd0, 0, 0x40, 0x08, 0x65, 0x91, 0x52, 0x56, 0x8f,
    ]);
    for block in edid.chunks_exact_mut(128) {
        block[127] = block.iter().fold(0u8, |sum, byte| sum.wrapping_sub(*byte));
    }
    let dv = DolbyVisionCapabilities::from_edid(&edid).unwrap();
    colorimetry::target_primaries(dv.primaries).unwrap()
}

// Linear BT.2020, five nits per code. The last two highlights have a channel
// above the 800 nit target but their luminance still fits.
// Each row gives the input, plain PQ10 and protected PQ10 from an independent
// D65 XYZ calculation intersecting the constant-Y ray with the target RGB planes.
const PATCHES: [([u8; 4], [u32; 3], [u32; 3]); 10] = [
    ([0, 0, 0, 255], [0; 3], [0; 3]),
    ([80, 80, 80, 255], [668; 3], [668; 3]),
    ([160, 160, 160, 255], [744; 3], [744; 3]),
    ([80, 60, 40, 255], [668, 636, 592], [668, 636, 592]),
    ([80, 0, 0, 255], [668, 0, 0], [648, 377, 377]),
    ([0, 80, 0, 255], [0, 668, 0], [517, 654, 517]),
    ([0, 0, 80, 255], [0, 0, 668], [321, 321, 598]),
    ([200, 200, 200, 255], [769; 3], [769; 3]),
    ([200, 100, 100, 255], [769, 692, 692], [735, 711, 711]),
    ([0, 200, 0, 255], [0, 769, 0], [686, 741, 686]),
];

pub(crate) fn gamut_patches<R: NiriRenderer>(
    renderer: &mut R,
) -> TextureRenderElement<R::NiriTextureId> {
    let texture = TextureBuffer::from_memory(
        renderer,
        bytemuck::cast_slice(&PATCHES.map(|(input, ..)| input)),
        Fourcc::Abgr8888,
        (PATCHES.len() as i32, 1),
        false,
        1.,
        Transform::Normal,
        vec![],
    )
    .unwrap()
    .with_content_color(ContentColor::Linear {
        gamut: ContentGamut::Bt2020,
        max_lum: 1275,
        ref_lum: 203,
    });
    TextureRenderElement::from_texture_buffer(texture, (0., 0.), 1., None, None, Kind::Unspecified)
}

pub(crate) fn check_gamut_pixels(pixels: &[u32], limited: bool) {
    assert_eq!(pixels.len(), PATCHES.len());
    for (i, (&pixel, (_, plain, protected))) in pixels.iter().zip(PATCHES).enumerate() {
        let rgb = if limited { protected } else { plain };
        let actual = [0, 10, 20].map(|shift| (pixel >> shift) & 1023u32);
        assert!(
            actual.into_iter().zip(rgb).all(|(a, b)| a.abs_diff(b) <= 1),
            "patch {i} limited={limited} got {actual:?}, expected {rgb:?}"
        );
    }
}

pub(crate) fn half_pq<R: NiriRenderer>(renderer: &mut R) -> TextureRenderElement<R::NiriTextureId> {
    // Exact binary16 values for PQ 0.75 premultiplied by 0.5 alpha.
    let bytes = [0x3600u16, 0x3600, 0x3600, 0x3800]
        .into_iter()
        .flat_map(u16::to_ne_bytes)
        .collect::<Vec<_>>();
    let texture = TextureBuffer::from_memory(
        renderer,
        &bytes,
        Fourcc::Abgr16161616f,
        (1, 1),
        false,
        1.,
        Transform::Normal,
        vec![],
    )
    .unwrap()
    .with_content_color(PQ);
    TextureRenderElement::from_texture_buffer(texture, (0., 0.), 1., None, None, Kind::Unspecified)
}

pub(crate) fn check_half_pq(capture: &str, code: u32, linear: bool) {
    let actual = nits(f64::from(code) / 1023.);
    let expected = if linear { nits(0.75) / 2. } else { nits(0.375) };
    eprintln!(
        "{capture} linear={linear}, 50% of {:.2} nit over black, PQ10 {code} = {actual:.2} nit",
        nits(0.75)
    );
    assert!(
        (actual - expected).abs() < expected * 0.007,
        "{actual} vs {expected}"
    );
}

fn draw<R: NiriRenderer>(
    renderer: &mut R,
    composition: &mut OutputComposition<R::Offscreen, R::NiriTextureId>,
    tracker: &mut OutputDamageTracker,
    output: &mut R::Offscreen,
    elements: &[impl RenderElement<R>],
) -> (Vec<u32>, Vec<Rectangle<i32, Physical>>) {
    let mut fb = renderer.bind(output).unwrap();
    let result = composition
        .render(tracker, renderer, &mut fb, 1, elements, Color32F::BLACK)
        .unwrap();
    composition.finish(renderer);
    assert_eq!(FrameColor::for_renderer(renderer), FrameColor::default());
    result.sync.wait().unwrap();
    gpu::check_gl_error(renderer).unwrap();
    for element in elements {
        assert!(result.states.states.contains_key(element.id()));
    }
    let damage = result.damage.cloned().unwrap_or_default();
    let mapping = renderer
        .copy_framebuffer(&fb, Rectangle::from_size(fb.size()), Fourcc::Abgr2101010)
        .unwrap();
    let pixels = renderer
        .map_texture(&mapping)
        .unwrap()
        .chunks_exact(4)
        .map(|p| u32::from_ne_bytes(p.try_into().unwrap()))
        .collect();
    (pixels, damage)
}

fn check_pixels<R: NiriRenderer>(renderer: &mut R, backend: &str) {
    let size = (4, 2).into();
    let mut tracker = OutputDamageTracker::new(size, 1., Transform::Normal);
    let mut output = renderer
        .create_buffer(Fourcc::Abgr2101010, (4, 2).into())
        .unwrap();
    let mut composition = OutputComposition::default();
    let mut elements = Vec::new();
    // Exact half floats. The first two samples express the same coverage as
    // premultiplied pixel alpha and as element opacity, respectively.
    let scrgb = ContentColor::Linear {
        gamut: ContentGamut::Srgb,
        max_lum: 80,
        ref_lum: 203,
    };
    for (x, (rgb, alpha, opacity, content)) in [
        (0x3600u16, 0x3800u16, 1., PQ),                // 0.375 / 0.5 = 0.75 PQ
        (0x3a00, 0x3c00, 0.5, PQ),                     // 0.75 PQ
        (0x4400, 0x3800, 1., scrgb),                   // 4 / 0.5 = 8 scRGB
        (0x3800, 0x3800, 1., ContentColor::default()), // 0.5 / 0.5 = SDR white
    ]
    .into_iter()
    .enumerate()
    {
        let data = [rgb, rgb, rgb, alpha]
            .into_iter()
            .flat_map(u16::to_ne_bytes)
            .collect::<Vec<_>>();
        let buffer = TextureBuffer::from_memory(
            renderer,
            &data,
            Fourcc::Abgr16161616f,
            (1, 1),
            false,
            1.,
            Transform::Normal,
            vec![],
        )
        .unwrap()
        .with_content_color(content);
        elements.push(TextureRenderElement::from_texture_buffer(
            buffer,
            (x as f64, 0.),
            opacity,
            None,
            None,
            Kind::Unspecified,
        ));
    }
    for (blend, requested) in [
        (HDR, false),
        (HDR, true),
        (None, true),
        (HDR, true),
        (HDR, false),
    ] {
        assert!(composition.prepare(renderer, size, blend, requested, None));
        let linear = blend.is_some() && requested;
        assert_eq!(composition.linear(), linear);
        let (pixels, damage) = draw(
            renderer,
            &mut composition,
            &mut tracker,
            &mut output,
            &elements,
        );
        assert_eq!(damage, [Rectangle::from_size(size)]);
        let levels = pixels[..4]
            .iter()
            .map(|p| {
                let red = p & 1023;
                assert!(red.abs_diff((p >> 10) & 1023) <= 1 && red.abs_diff((p >> 20) & 1023) <= 1);
                assert_eq!(p >> 30, 3);
                red as f64 / 1023.
            })
            .collect::<Vec<_>>();
        if blend.is_none() {
            for code in levels {
                assert!((code - 0.5).abs() < 0.002, "SDR {code}");
            }
            continue;
        }
        let actual = levels.into_iter().map(nits).collect::<Vec<_>>();
        eprintln!("{backend} linear={linear}: 50% of {:.2} nit over black, PQ10 readback {actual:.2?} nit", nits(0.75));
        if linear {
            for (&value, expected) in
                actual
                    .iter()
                    .zip([nits(0.75) / 2., nits(0.75) / 2., 320., 101.5])
            {
                assert!(
                    (value - expected).abs() < expected * 0.007,
                    "{value} vs {expected}"
                );
            }
            let sample = &composition.linear.as_ref().unwrap().sample;
            assert_eq!(sample.format(), Some(Fourcc::Abgr16161616f));
            let mapping = renderer
                .copy_texture(
                    sample,
                    Rectangle::from_size((1, 1).into()),
                    Fourcc::Abgr16161616f,
                )
                .unwrap();
            let bytes = renderer.map_texture(&mapping).unwrap();
            // Binary16 has a 1/256 step in [4, 8). Read the actual scene before PQ encoding.
            let bits = u16::from_ne_bytes([bytes[0], bytes[1]]);
            let light = (4. + (f64::from(bits) - f64::from(0x4400)) / 256.) * 100.;
            eprintln!(
                "{backend} RGBA16F readback {light:.2} nit, expected {:.2} nit",
                nits(0.75) / 2.
            );
            assert!((light - nits(0.75) / 2.).abs() < 0.6);
        } else {
            assert!((actual[0] - nits(0.375)).abs() < 0.3);
        }
    }
}

fn check_target_gamut<R: NiriRenderer>(renderer: &mut R) {
    let target = dv_target();
    let elements = [gamut_patches(renderer)];
    let size = elements[0].geometry(1.0.into()).size;
    let mut tracker = OutputDamageTracker::new(size, 1., Transform::Normal);
    let mut output = renderer
        .create_buffer(Fourcc::Abgr2101010, (size.w, 1).into())
        .unwrap();
    let mut composition = OutputComposition::default();
    let blend = Some((203., 800.));
    for (linear, primaries, changed) in [
        (true, None, true),
        (true, Some(target), true),
        (true, Some(target), false),
        (true, None, true),
        (false, Some(target), true),
    ] {
        assert_eq!(
            composition.prepare(renderer, size, blend, linear, primaries),
            changed
        );
        let limited = linear && primaries.is_some();
        assert_eq!(composition.target_primaries().is_some(), limited);
        let (pixels, damage) = draw(
            renderer,
            &mut composition,
            &mut tracker,
            &mut output,
            &elements,
        );
        assert_eq!(!damage.is_empty(), changed);
        if changed {
            assert_eq!(damage, [Rectangle::from_size(size)]);
        }
        check_gamut_pixels(&pixels, limited);
        if limited && changed {
            eprintln!(
                "BT.2020 red 400 nit, limited PQ10 {:?}",
                [0, 10, 20].map(|s| (pixels[4] >> s) & 1023u32)
            );
            // The FP16 scene must still contain the original saturated red.
            let sample = &composition.linear.as_ref().unwrap().sample;
            let mapping = renderer
                .copy_texture(
                    sample,
                    Rectangle::new((4, 0).into(), (1, 1).into()),
                    Fourcc::Abgr16161616f,
                )
                .unwrap();
            let bytes = renderer.map_texture(&mapping).unwrap();
            let red = hdr::read_half(bytes) * 100.;
            assert!((red.x - 400.).abs() < 1. && red.y == 0. && red.z == 0.);
        }
    }
}

#[test]
fn ll_dv_gamut_gles() {
    if let Some(mut renderer) = gpu::gles_renderer() {
        check_target_gamut(&mut renderer);
    }
}

#[test]
fn ll_dv_gamut_vulkan() {
    if let Some(mut renderer) = gpu::vulkan_renderer() {
        check_target_gamut(&mut renderer);
    }
}

fn check_damage<R: NiriRenderer>(renderer: &mut R) {
    let size = (12, 9).into();
    let mut output = renderer
        .create_buffer(Fourcc::Abgr2101010, (12, 9).into())
        .unwrap();
    let mut composition = OutputComposition::default();
    for transform in [
        Transform::Normal,
        Transform::_90,
        Transform::_180,
        Transform::_270,
        Transform::Flipped,
        Transform::Flipped90,
        Transform::Flipped180,
        Transform::Flipped270,
    ] {
        let scale = Scale::from(1.5);
        let mut tracker = OutputDamageTracker::new(size, scale, transform);
        let mut patch = SolidColorBuffer::new((2., 2.), [1.; 4]);
        let element = |patch: &SolidColorBuffer| {
            SolidColorRenderElement::from_buffer(patch, (2., 0.), 1., Kind::Unspecified)
        };
        let elements = [element(&patch)];
        composition.prepare(renderer, size, HDR, false, None);
        let (reference, _) = draw(
            renderer,
            &mut composition,
            &mut tracker,
            &mut output,
            &elements,
        );
        composition.prepare(renderer, size, HDR, true, None);
        assert!(composition.linear());
        let (actual, _) = draw(
            renderer,
            &mut composition,
            &mut tracker,
            &mut output,
            &elements,
        );
        assert_eq!(actual, reference, "{transform:?}");
        assert!(!composition.prepare(renderer, size, HDR, true, None));
        let (idle, damage) = draw(
            renderer,
            &mut composition,
            &mut tracker,
            &mut output,
            &elements,
        );
        assert_eq!(idle, actual);
        assert!(damage.is_empty());
        patch.set_color([0.5; 4]);
        let (updated, damage) = draw(
            renderer,
            &mut composition,
            &mut tracker,
            &mut output,
            &[element(&patch)],
        );
        assert_eq!(damage, [elements[0].geometry(scale)]);
        assert_eq!(updated.iter().filter(|p| **p & 1023 != 0).count(), 9);
        for (pixel, original) in updated.iter().zip(actual) {
            let expected = if original & 1023 == 0 { 0. } else { 101.5 };
            assert!(
                (nits((pixel & 1023) as f64 / 1023.) - expected).abs() < 1.,
                "{transform:?}"
            );
        }
    }
}

fn check_blur<R: NiriRenderer>(renderer: &mut R)
where
    crate::render_helpers::framebuffer_effect::FramebufferEffectElement: RenderElement<R>,
{
    use crate::render_helpers::background_effect::RenderParams;
    use crate::render_helpers::blur::BlurOptions;
    use crate::render_helpers::framebuffer_effect::FramebufferEffect;

    let mut composition = OutputComposition::default();
    let size = (16, 16).into();
    let mut tracker = OutputDamageTracker::new(size, 1., Transform::Normal);
    let mut output = renderer
        .create_buffer(Fourcc::Abgr2101010, (16, 16).into())
        .unwrap();
    let effect = FramebufferEffect::new().render(
        None,
        RenderParams {
            geometry: Rectangle::from_size((16., 16.).into()),
            subregion: None,
            clip: None,
            scale: 1.,
        },
        Some(BlurOptions {
            passes: 2,
            offset: 1.,
        }),
        0.,
        0.,
    );
    for linear in [false, true, false, true] {
        composition.prepare(renderer, size, HDR, linear, None);
        assert_eq!(composition.linear(), linear);
        let mut fb = renderer.bind(&mut output).unwrap();
        let result = composition
            .render(
                &mut tracker,
                renderer,
                &mut fb,
                1,
                std::slice::from_ref(&effect),
                [1., 0., 0., 1.].into(),
            )
            .unwrap();
        assert!(result.states.states[effect.id()].needs_capture);
        result.sync.wait().unwrap();
        composition.finish(renderer);
        gpu::check_gl_error(renderer).unwrap();
        if linear {
            // Linear BT.2020 desaturation of sRGB red preserves its luminance.
            let mapping = renderer
                .copy_framebuffer(
                    &fb,
                    Rectangle::new((8, 8).into(), (1, 1).into()),
                    Fourcc::Abgr2101010,
                )
                .unwrap();
            let bytes = renderer.map_texture(&mapping).unwrap();
            let pixel = u32::from_ne_bytes(bytes[..4].try_into().unwrap());
            for shift in [0, 10, 20] {
                let actual = nits(((pixel >> shift) & 1023) as f64 / 1023.);
                assert!(
                    (actual - 203. * 0.2126).abs() < 0.6,
                    "blurred gray {actual} nit"
                );
            }
        }
    }
}

#[test]
fn single_pixel_wayland_pq_uses_the_surface_transfer_function() {
    use smithay::utils::Point;

    use crate::render_helpers::surface::{
        push_elements_from_surface_tree, render_snapshot_from_surface_tree,
    };
    use crate::tests::Fixture;

    let Some(mut renderer) = gpu::gles_renderer() else {
        return;
    };
    let mut f = Fixture::new();
    f.add_output(1, (100, 100));
    let id = f.add_client();
    let window = f.client(id).create_window();
    let surface = window.surface.clone();
    window.commit();
    f.roundtrip(id);
    f.client(id).create_and_attach_bt2100_description(&surface);
    let window = f.client(id).window(&surface);
    window.set_size(2, 2);
    let rgb = 0x6000_0000; // 0.75 PQ premultiplied by 0.5.
    let buffer = window
        .spbm
        .create_u32_rgba_buffer(rgb, rgb, rgb, 0x8000_0000, &window.qh, ());
    surface.attach(Some(&buffer), 0, 0);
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
    let mut composition = OutputComposition::default();
    let size = (2, 2).into();
    let mut tracker = OutputDamageTracker::new(size, 1., Transform::Normal);
    let mut output: smithay::backend::renderer::gles::GlesTexture =
        smithay::backend::renderer::Offscreen::create_buffer(
            &mut renderer,
            Fourcc::Abgr2101010,
            (2, 2).into(),
        )
        .unwrap();
    composition.prepare(&mut renderer, size, HDR, true, None);
    let mut live = Vec::new();
    push_elements_from_surface_tree(
        &mut renderer,
        &server,
        Point::default(),
        Scale::from(1.),
        1.,
        Kind::Unspecified,
        &mut |e| live.push(e),
    );
    assert_eq!(live.len(), 1);
    let mut frozen = Vec::new();
    render_snapshot_from_surface_tree(&mut renderer, &server, Point::default(), &mut frozen);
    assert_eq!(frozen.len(), 1);
    let (pixels, _) = draw(
        &mut renderer,
        &mut composition,
        &mut tracker,
        &mut output,
        &live,
    );
    for pixel in pixels {
        let actual = nits((pixel & 1023) as f64 / 1023.);
        assert!(
            (actual - nits(0.75) / 2.).abs() < 3.5,
            "Wayland {actual} nit"
        );
    }
}

#[test]
fn fp16_probe_failure_keeps_pq_and_retries_after_resize() {
    use smithay::backend::renderer::gles::GlesTexture;
    use smithay::backend::renderer::Offscreen as _;

    let Some(mut renderer) = gpu::gles_renderer() else {
        return;
    };
    let mut composition = OutputComposition::default();
    // A zero-width texture is not framebuffer-complete even on an FP16-capable GPU.
    let hdr = HdrCapture {
        reference_luminance: 203.,
        peak_luminance: 1000.,
        linear_blending: true,
        target_primaries: Some(dv_target()),
    };
    composition.capture(
        &mut renderer,
        (0, 2).into(),
        hdr,
        |renderer, composition| {
            assert!(!composition.linear());
            assert_eq!(composition.target_primaries(), None);
            assert_eq!(FrameColor::for_renderer(renderer).encoding, Encoding::Pq);
        },
    );
    assert_eq!(
        FrameColor::for_renderer(&mut renderer),
        FrameColor::default()
    );
    let mut tracker = OutputDamageTracker::new((2, 2), 1., Transform::Normal);
    let mut output: GlesTexture = renderer
        .create_buffer(Fourcc::Abgr2101010, (2, 2).into())
        .unwrap();
    let solid = SolidColorBuffer::new((2., 2.), [1.; 4]);
    let elements = [SolidColorRenderElement::from_buffer(
        &solid,
        (0., 0.),
        1.,
        Kind::Unspecified,
    )];
    let (pixels, _) = draw(
        &mut renderer,
        &mut composition,
        &mut tracker,
        &mut output,
        &elements,
    );
    assert!((nits((pixels[0] & 1023) as f64 / 1023.) - 203.).abs() < 1.);
    composition.prepare(
        &mut renderer,
        (2, 2).into(),
        HDR,
        true,
        hdr.target_primaries,
    );
    assert!(composition.linear());
    assert_eq!(composition.target_primaries(), hdr.target_primaries);
    composition.finish(&mut renderer);
}

#[test]
fn capture_rebuilds_in_pq_after_a_failed_linear_pass() {
    use smithay::backend::renderer::gles::GlesTexture;
    use smithay::backend::renderer::{Bind as _, Offscreen as _};
    use smithay::output::{Output, PhysicalProperties, Subpixel};

    let Some(mut renderer) = gpu::gles_renderer() else {
        return;
    };
    let size = (1, 1).into();
    let mut texture: GlesTexture = renderer
        .create_buffer(Fourcc::Abgr2101010, (1, 1).into())
        .unwrap();
    let mut target = renderer.bind(&mut texture).unwrap();
    // A tracker with no active mode fails inside the first pass, after scene preparation.
    let inactive = Output::new(
        "inactive".into(),
        PhysicalProperties {
            size: (0, 0).into(),
            subpixel: Subpixel::Unknown,
            make: String::new(),
            model: String::new(),
            serial_number: String::new(),
        },
    );
    let hdr = HdrCapture {
        reference_luminance: 203.,
        peak_luminance: 1000.,
        linear_blending: true,
        target_primaries: Some(dv_target()),
    };
    let mut attempts = Vec::new();
    let mut composition = OutputComposition::default();
    let sync = composition
        .capture(&mut renderer, size, hdr, |renderer, composition| {
            attempts.push(FrameColor::for_renderer(renderer).encoding);
            assert_eq!(
                composition.target_primaries().is_some(),
                attempts.len() == 1
            );
            let mut damage = if attempts.len() == 1 {
                OutputDamageTracker::from_output(&inactive)
            } else {
                OutputDamageTracker::new(size, 1., Transform::Normal)
            };
            let elements = [half_pq(renderer)];
            composition
                .render(
                    &mut damage,
                    renderer,
                    &mut target,
                    0,
                    &elements,
                    Color32F::BLACK,
                )
                .map(|result| result.sync)
        })
        .unwrap();
    sync.wait().unwrap();
    assert_eq!(attempts, [Encoding::Linear, Encoding::Pq]);
    assert_eq!(
        FrameColor::for_renderer(&mut renderer),
        FrameColor::default()
    );
    assert!(!composition.linear());
}

/// Exercise TtyRenderer's real render-device intermediate, MultiFrame copy and
/// final fence using GBM on render nodes only. No DRM master or modeset.
#[test]
#[ignore = "requires two DRM render nodes with 10-bit rendering"]
fn linear_blending_cross_gpu() -> anyhow::Result<()> {
    use std::fs::OpenOptions;
    use std::os::fd::OwnedFd;

    use smithay::backend::allocator::dmabuf::{AsDmabuf, Dmabuf};
    use smithay::backend::allocator::gbm::{GbmAllocator, GbmBufferFlags, GbmDevice};
    use smithay::backend::allocator::Allocator;
    use smithay::backend::drm::{DrmNode, NodeType};
    use smithay::backend::renderer::multigpu::GpuManager;
    use smithay::backend::renderer::{Bind, ExportMem};
    use smithay::utils::DeviceFd;

    use crate::backend::tty_renderer::{GlesApi, TtyGpuManager, VulkanApi};
    use crate::render_helpers::renderer::{AsGlesRenderer, AsVulkanRenderer};
    use crate::render_helpers::{resources, shaders};

    fn open(path: &str) -> anyhow::Result<(DrmNode, GbmDevice<DeviceFd>)> {
        let node = DrmNode::from_path(path)?;
        ensure!(node.ty() == NodeType::Render, "expected a DRM render node");
        let file = OpenOptions::new().read(true).write(true).open(path)?;
        ensure!(DrmNode::from_file(&file)? == node, "render node changed");
        Ok((node, GbmDevice::new(DeviceFd::from(OwnedFd::from(file)))?))
    }

    gpu::init_logging();
    let (source, a) = open(
        &std::env::var("NIRI_MULTIGPU_SOURCE").unwrap_or_else(|_| "/dev/dri/renderD129".into()),
    )?;
    let (target, b) = open(
        &std::env::var("NIRI_MULTIGPU_TARGET").unwrap_or_else(|_| "/dev/dri/renderD128".into()),
    )?;
    ensure!(source != target, "two distinct GPUs are required");
    let format = Fourcc::Abgr2101010;
    let mut allocator = GbmAllocator::new(b.clone(), GbmBufferFlags::RENDERING);
    for vulkan in [false, true] {
        let init_guard = vulkan.then(gpu::lock_vulkan_init);
        let mut gpus = if vulkan {
            TtyGpuManager::Vulkan(GpuManager::new(VulkanApi::default())?)
        } else {
            TtyGpuManager::Gles(GpuManager::new(GlesApi::default())?)
        };
        gpus.add_node(source, a.clone())?;
        gpus.add_node(target, b.clone())?;
        let backend = if vulkan { "Vulkan" } else { "GLES" };
        let mut renderer = gpus.renderer(&source, &target, format)?;
        drop(init_guard);
        if let Some(gles) = renderer.as_gles_renderer() {
            resources::init(gles);
            shaders::init(gles);
            FrameBlendState::init(gles);
        } else {
            shaders::init_vulkan(renderer.as_vulkan_renderer().unwrap());
        }
        let modifiers = Bind::<Dmabuf>::supported_formats(&renderer)
            .unwrap_or_default()
            .iter()
            .filter(|f| f.code == format)
            .map(|f| f.modifier)
            .collect::<Vec<_>>();
        let mut buffer = allocator
            .create_buffer(64, 64, format, &modifiers)?
            .export()?;
        let mut target_fb = renderer.bind(&mut buffer)?;
        let mut tracker = OutputDamageTracker::new((64, 64), 1., Transform::Normal);
        let mut composition = TtyComposition::default();
        let data = [0x3600u16, 0x3600, 0x3600, 0x3800].map(u16::to_ne_bytes);
        let image = TextureBuffer::from_memory(
            &mut renderer,
            data.as_flattened(),
            Fourcc::Abgr16161616f,
            (1, 1),
            false,
            1.,
            Transform::Normal,
            vec![],
        )?
        .with_content_color(PQ);
        let elements = [TextureRenderElement::from_texture_buffer(
            image,
            (0., 0.),
            1.,
            None,
            Some((64., 64.).into()),
            Kind::Unspecified,
        )];
        for (linear, primaries) in [
            (false, None),
            (true, None),
            (true, Some(dv_target())),
            (false, None),
            (true, None),
        ] {
            composition.prepare(&mut renderer, (64, 64).into(), HDR, linear, primaries);
            assert_eq!(composition.linear(), linear);
            let res = composition.render(
                &mut tracker,
                &mut renderer,
                &mut target_fb,
                1,
                &elements,
                Color32F::BLACK,
            )?;
            composition.finish(&mut renderer);
            res.sync.wait()?;
            let mapping = renderer.copy_framebuffer(
                &target_fb,
                Rectangle::from_size((64, 64).into()),
                format,
            )?;
            let pixels = renderer.map_texture(&mapping)?;
            let expected = if linear { nits(0.75) / 2. } else { nits(0.375) };
            let mut measured = 0.;
            for p in pixels.chunks_exact(4) {
                measured = nits((u32::from_ne_bytes(p.try_into().unwrap()) & 1023) as f64 / 1023.);
                assert!(
                    (measured - expected).abs() < 3.5,
                    "{backend} {measured} vs {expected}"
                );
            }
            eprintln!(
                "{backend} {source} -> {target} linear={linear}, DMA-BUF PQ10 {measured:.2} nit"
            );
        }
    }
    Ok(())
}

#[test]
fn linear_blending_gles() {
    let Some(mut renderer) = gpu::gles_renderer() else {
        return;
    };
    renderer
        .with_context(|gl| unsafe {
            eprintln!(
                "GLES {:?}",
                std::ffi::CStr::from_ptr(gl.GetString(ffi::RENDERER).cast())
            );
        })
        .unwrap();
    check_pixels(&mut renderer, "GLES");
    check_damage(&mut renderer);
    check_blur(&mut renderer);
}

#[test]
fn linear_blending_vulkan() {
    let Some(mut renderer) = gpu::vulkan_renderer() else {
        return;
    };
    eprintln!("Vulkan {}", renderer.physical_device().name());
    check_pixels(&mut renderer, "Vulkan");
    check_damage(&mut renderer);
    check_blur(&mut renderer);
}
