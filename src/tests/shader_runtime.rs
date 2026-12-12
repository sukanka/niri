//! Runtime tests for the shaders.
//!
//! Compiling a shader proves that its source is valid. It does not prove that the code
//! drawing with it sets up everything the shader reads: a uniform that was renamed, retyped
//! or forgotten is only discovered when a draw actually happens, on a renderer, on a device.
//! These tests do that draw, using the same shader programs and render elements the
//! compositor uses, and they check that every uniform the program uses was bound.
//!
//! They need a renderer, but not a particular one: a software rasterizer (llvmpipe,
//! lavapipe) works as well as a GPU, so they run on any host and in CI. Without any usable
//! driver they skip themselves; see [`super::gpu`] for the harness and for
//! `NIRI_TEST_REQUIRE_GPU`, which turns skips into failures.

use std::time::Duration;

use niri_config::{Color, Config, CornerRadius, GradientInterpolation};
use niri_ipc::SizeChange;
use smithay::backend::renderer::element::surface::{
    render_elements_from_surface_tree, WaylandSurfaceRenderElement,
};
use smithay::backend::renderer::element::utils::{
    CropRenderElement, Relocate, RelocateRenderElement, RescaleRenderElement,
};
use smithay::backend::renderer::element::{Element as _, Id, Kind};
use smithay::backend::renderer::gles::{GlesRenderer, GlesTexture};
use smithay::backend::renderer::utils::RendererSurfaceStateUserData;
use smithay::backend::renderer::{Renderer as _, Texture as _};
use smithay::desktop::layer_map_for_output;
use smithay::reexports::wayland_protocols_wlr::layer_shell::v1::client::zwlr_layer_shell_v1::Layer as ClientLayer;
use smithay::reexports::wayland_protocols_wlr::layer_shell::v1::client::zwlr_layer_surface_v1::Anchor;
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface as ServerSurface;
use smithay::utils::{Physical, Point, Rectangle, Scale, Size};
use smithay::wayland::compositor::with_states;
use wayland_client::protocol::wl_surface::WlSurface;

use super::client::{ClientId, LayerConfigureProps};
use super::{gpu, Fixture};
use crate::backend::tty::wayland_scanout_candidates;
use crate::layout::tile::TileRenderElement;
use crate::render_helpers::background_effect::{BackgroundEffectElement, RenderParams};
use crate::render_helpers::blur::BlurOptions;
use crate::render_helpers::border::BorderRenderElement;
use crate::render_helpers::clipped_surface::ClippedSurfaceRenderElement;
use crate::render_helpers::framebuffer_effect::{FramebufferEffect, FramebufferEffectElement};
use crate::render_helpers::offscreen::{AnimationTexture, OffscreenBuffer};
use crate::render_helpers::renderer::NiriCaptureRenderer;
use crate::render_helpers::resize::ResizeRenderElement;
use crate::render_helpers::shaders::ProgramType;
use crate::render_helpers::shadow::ShadowRenderElement;
use crate::render_helpers::solid_color::{SolidColorBuffer, SolidColorRenderElement};
use crate::render_helpers::xray::XrayPos;
use crate::render_helpers::{blend, shaders, RenderCtx, RenderTarget};

/// Reference and peak luminance of an HDR frame, in cd/m².
///
/// Every shader carries the shared blend stage, whose uniforms only do something in HDR
/// frames, so the whole test suite runs twice: once in SDR, once in this blend space.
const HDR_BLEND: Option<(f64, f64)> = Some((203., 1000.));

// Custom animation shaders, in the shape users write them (the wiki examples are prose with
// placeholders, so they can't be compiled directly). Each one reads every uniform and texture
// its interface offers, so that the coverage check has something to verify: a uniform the
// GLSL never mentions is optimized out of the linked program and proves nothing.

// An expanding circle, like the wiki example, with a per-window jitter.
const CUSTOM_OPEN_SHADER: &str = "\
vec4 open_color(vec3 coords_geo, vec3 size_geo) {
    vec3 coords_tex = niri_geo_to_tex * coords_geo;
    vec4 color = texture2D(niri_tex, coords_tex.st);

    vec2 coords = (coords_geo.xy - vec2(0.5)) * size_geo.xy * 2.0 / length(size_geo.xy);
    float radius = niri_clamped_progress * (0.9 + 0.2 * fract(niri_random_seed));
    if (radius * radius <= dot(coords, coords))
        color = vec4(0.0);

    // Fade in on the unclamped progress, so that uniform is read as well.
    return color * clamp(niri_progress, 0.0, 1.0);
}
";

// The window slides down by a per-window amount while it fades out.
const CUSTOM_CLOSE_SHADER: &str = "\
vec4 close_color(vec3 coords_geo, vec3 size_geo) {
    float shift = niri_clamped_progress * (0.5 + fract(niri_random_seed));
    coords_geo = vec3(coords_geo.xy - vec2(0.0, shift * 20.0 / size_geo.y), 1.0);

    vec3 coords_tex = niri_geo_to_tex * coords_geo;
    vec4 color = texture2D(niri_tex, coords_tex.st);

    return color * clamp(1.0 - niri_progress, 0.0, 1.0);
}
";

// A crossfade between the previous and the next window contents.

const CUSTOM_RESIZE_SHADER: &str = "\
vec4 resize_color(vec3 coords_curr_geo, vec3 size_curr_geo) {
    vec3 coords_next = niri_geo_to_tex_next * niri_curr_geo_to_next_geo * coords_curr_geo;
    vec3 coords_prev = niri_geo_to_tex_prev * niri_curr_geo_to_prev_geo * coords_curr_geo;

    vec4 color = texture2D(niri_tex_next, coords_next.st);
    vec4 color_prev = texture2D(niri_tex_prev, coords_prev.st);
    color = mix(color_prev, color, niri_clamped_progress);

    return color * clamp(niri_progress, 0.0, 1.0);
}
";

// =============================================================================
// Individual shader elements.
// =============================================================================

#[test]
fn border_draws_gles() {
    let Some(mut renderer) = gpu::gles_renderer() else {
        return;
    };

    for blend in [None, HDR_BLEND] {
        blend::set_frame_blend(&mut renderer, blend);

        gpu::render_offscreen_audited(&mut renderer, size(), 1., &[border_element()])
            .unwrap()
            .assert_drew(&[ProgramType::Border]);
    }
}

#[test]
fn border_draws_vulkan() {
    let Some(mut renderer) = gpu::vulkan_renderer() else {
        return;
    };

    for blend in [None, HDR_BLEND] {
        blend::set_frame_blend_vulkan(&mut renderer, blend);

        gpu::render_offscreen_audited(&mut renderer, size(), 1., &[border_element()])
            .unwrap()
            .assert_drew(&[ProgramType::Border]);
    }
}

#[test]
fn shadow_draws_gles() {
    let Some(mut renderer) = gpu::gles_renderer() else {
        return;
    };

    for blend in [None, HDR_BLEND] {
        blend::set_frame_blend(&mut renderer, blend);

        gpu::render_offscreen_audited(&mut renderer, size(), 1., &[shadow_element()])
            .unwrap()
            .assert_drew(&[ProgramType::Shadow]);
    }
}

#[test]
fn shadow_draws_vulkan() {
    let Some(mut renderer) = gpu::vulkan_renderer() else {
        return;
    };

    for blend in [None, HDR_BLEND] {
        blend::set_frame_blend_vulkan(&mut renderer, blend);

        gpu::render_offscreen_audited(&mut renderer, size(), 1., &[shadow_element()])
            .unwrap()
            .assert_drew(&[ProgramType::Shadow]);
    }
}

/// Draws the resize animation shader, both the built-in one and a user's custom one.
///
/// The custom shader goes through the same prelude and epilogue that a user's
/// `custom-shader` does, so this covers the whole interface niri promises them.
#[test]
fn resize_draws_gles() {
    let Some(mut renderer) = gpu::gles_renderer() else {
        return;
    };

    for custom in [None, Some(CUSTOM_RESIZE_SHADER)] {
        shaders::set_custom_resize_program(&mut renderer, custom);

        for blend in [None, HDR_BLEND] {
            blend::set_frame_blend(&mut renderer, blend);

            let (prev, next) = (offscreen(&mut renderer), offscreen(&mut renderer));
            let elem = resize_element(&prev, &next);
            gpu::render_offscreen_audited(&mut renderer, size(), 1., &[elem])
                .unwrap()
                .assert_drew(&[ProgramType::Resize]);
        }
    }

    shaders::set_custom_resize_program(&mut renderer, None);
}

#[test]
fn resize_draws_vulkan() {
    let Some(mut renderer) = gpu::vulkan_renderer() else {
        return;
    };

    for custom in [None, Some(CUSTOM_RESIZE_SHADER)] {
        shaders::set_custom_resize_program(&mut renderer, custom);

        for blend in [None, HDR_BLEND] {
            blend::set_frame_blend_vulkan(&mut renderer, blend);

            let (prev, next) = (offscreen(&mut renderer), offscreen(&mut renderer));
            let elem = resize_element(&prev, &next);
            gpu::render_offscreen_audited(&mut renderer, size(), 1., &[elem])
                .unwrap()
                .assert_drew(&[ProgramType::Resize]);
        }
    }

    shaders::set_custom_resize_program(&mut renderer, None);
}

#[test]
fn resize_matches_direct_color_on_gles_and_vulkan() {
    use smithay::backend::allocator::Fourcc;
    use smithay::backend::renderer::element::RenderElement;
    use smithay::utils::Transform;

    use crate::render_helpers::render_to_vec;

    fn check<R: NiriCaptureRenderer>(renderer: &mut R, hdr: bool)
    where
        ResizeRenderElement: RenderElement<R>,
    {
        let scale = Scale::from(1.);
        let prev = offscreen(renderer);
        let next = offscreen(renderer);
        let expected_format = if hdr {
            crate::render_helpers::renderer::supported_hdr_format(renderer)
        } else {
            Fourcc::Abgr8888
        };
        assert_eq!(prev.texture.format(), Some(expected_format));
        assert_eq!(next.texture.format(), Some(expected_format));
        let resize = resize_element(&prev, &next);
        let direct = SolidColorBuffer::new((100., 100.), [0.5, 0.2, 0.8, 1.]);
        let direct = SolidColorRenderElement::from_buffer(&direct, (0., 0.), 1., Kind::Unspecified);
        let expected = render_to_vec(
            renderer,
            (100, 100).into(),
            scale,
            Transform::Normal,
            Fourcc::Abgr8888,
            std::iter::once(direct),
        )
        .unwrap();
        let pixels = render_to_vec(
            renderer,
            (100, 100).into(),
            scale,
            Transform::Normal,
            Fourcc::Abgr8888,
            std::iter::once(resize),
        )
        .unwrap();
        let center = (50 * 100 + 50) * 4;
        for (a, b) in pixels[center..center + 4]
            .iter()
            .zip(&expected[center..center + 4])
        {
            assert!(a.abs_diff(*b) <= 2, "HDR={hdr}: got {a}, expected {b}");
        }
    }

    if let Some(mut renderer) = gpu::gles_renderer() {
        for blend in [None, HDR_BLEND] {
            blend::set_frame_blend(&mut renderer, blend);
            check(&mut renderer, blend.is_some());
        }
    }
    if let Some(mut renderer) = gpu::vulkan_renderer() {
        for blend in [None, HDR_BLEND] {
            blend::set_frame_blend_vulkan(&mut renderer, blend);
            check(&mut renderer, blend.is_some());
        }
    }
}

/// Draws the framebuffer effect: the blur and postprocess programs that sit behind
/// semi-transparent windows and layer surfaces.
#[test]
fn framebuffer_effect_draws_gles() {
    let Some(mut renderer) = gpu::gles_renderer() else {
        return;
    };

    for blend in [None, HDR_BLEND] {
        blend::set_frame_blend(&mut renderer, blend);

        gpu::render_offscreen_audited(&mut renderer, size(), 1., &[framebuffer_effect_element()])
            .unwrap()
            .assert_drew_texture(&["blur", "postprocess_and_clip"]);
    }
}

#[test]
fn framebuffer_effect_draws_vulkan() {
    let Some(mut renderer) = gpu::vulkan_renderer() else {
        return;
    };

    for blend in [None, HDR_BLEND] {
        blend::set_frame_blend_vulkan(&mut renderer, blend);

        gpu::render_offscreen_audited(&mut renderer, size(), 1., &[framebuffer_effect_element()])
            .unwrap()
            .assert_drew_texture(&["blur", "postprocess_and_clip"]);
    }
}

// =============================================================================
// Whole scenes, assembled by the compositor.
// =============================================================================

/// Renders an output with every shader-backed decoration enabled.
///
/// Unlike the tests above, nothing here constructs render elements by hand: the layout does,
/// from the config, exactly as it does on a real output. This is what catches an element that
/// the compositor builds differently from how its shader expects.
#[test]
fn scene_with_effects_draws_gles() {
    let Some(mut f) = set_up(effects_config()) else {
        return;
    };
    add_window(&mut f);
    settle(&mut f);

    let mut drawn = Vec::new();
    for blend in [None, HDR_BLEND] {
        let audit = render_scene(&mut f, blend);
        audit.assert_drew(&[ProgramType::Border, ProgramType::Shadow]);
        drawn.extend(audit.texture_programs);
    }

    // The window's own texture goes through the rounded-corner clip, and the blur behind it
    // through the blur and postprocess programs. Effects that cache their result only render
    // on the first pass, so the passes are checked together.
    assert!(drawn.contains(&"clipped_surface"), "drawn: {drawn:?}");
    assert!(drawn.contains(&"blur"), "drawn: {drawn:?}");
    assert!(drawn.contains(&"postprocess_and_clip"), "drawn: {drawn:?}");
}

/// Renders the window opening animation, with and without a custom shader.
#[test]
fn scene_window_open_draws_gles() {
    for custom in [None, Some(CUSTOM_OPEN_SHADER)] {
        let mut config = effects_config();
        config.animations.window_open.custom_shader = custom.map(str::to_owned);

        let Some(mut f) = set_up(config) else {
            return;
        };
        add_window(&mut f);

        // Halfway into the 1s opening animation.
        set_time(&mut f, Duration::from_millis(500));

        for blend in [None, HDR_BLEND] {
            let audit = render_scene(&mut f, blend);
            if custom.is_some() {
                audit.assert_drew(&[ProgramType::Open]);
            }
        }
    }
}

/// Renders the window closing animation, with and without a custom shader.
#[test]
fn scene_window_close_draws_gles() {
    for custom in [None, Some(CUSTOM_CLOSE_SHADER)] {
        let mut config = effects_config();
        config.animations.window_close.custom_shader = custom.map(str::to_owned);

        let Some(mut f) = set_up(config) else {
            return;
        };
        let (id, surface) = add_window(&mut f);
        settle(&mut f);

        // Unmapping snapshots the window into a closing animation.
        let window = f.client(id).window(&surface);
        window.attach_null();
        window.commit();
        f.double_roundtrip(id);

        set_time(&mut f, Duration::from_millis(500));

        for blend in [None, HDR_BLEND] {
            let audit = render_scene(&mut f, blend);
            if custom.is_some() {
                audit.assert_drew(&[ProgramType::Close]);
            }
        }
    }
}

/// Sample a highlight, a midtone and a half-transparent highlight over black
/// after the final output encode. The last patch distinguishes linear and PQ blending.
fn close_patches(
    f: &mut Fixture,
    target: RenderTarget,
    reference: Option<f64>,
    linear: bool,
) -> [u32; 3] {
    use smithay::backend::allocator::Fourcc;
    use smithay::backend::renderer::damage::OutputDamageTracker;
    use smithay::backend::renderer::{Bind as _, Color32F, ExportMem as _, Offscreen as _};
    use smithay::utils::Transform;

    use crate::render_helpers::linear::OutputComposition;

    let output = f.niri_output(1);
    let size = output.current_mode().unwrap().size;
    f.niri().update_render_elements(Some(&output));
    let state = f.niri_state();
    let renderer = state.backend.headless().renderer().unwrap();
    let mut composition = OutputComposition::default();
    composition.prepare(renderer, size, reference.map(|r| (r, 1500.)), linear, None);
    assert_eq!(composition.linear(), linear);
    let elements = state.niri.render_to_vec(
        RenderCtx {
            renderer,
            target,
            xray: None,
        },
        &output,
        false,
    );

    let mut tracker = OutputDamageTracker::new(size, 1., Transform::Normal);
    let mut texture: GlesTexture = renderer
        .create_buffer(Fourcc::Abgr2101010, (size.w, size.h).into())
        .unwrap();
    let mut fb = renderer.bind(&mut texture).unwrap();
    composition
        .render(
            &mut tracker,
            renderer,
            &mut fb,
            0,
            &elements,
            Color32F::BLACK,
        )
        .unwrap()
        .sync
        .wait()
        .unwrap();
    composition.finish(renderer);
    let mapping = renderer
        .copy_framebuffer(&fb, Rectangle::from_size(fb.size()), Fourcc::Abgr2101010)
        .unwrap();
    let bytes = renderer.map_texture(&mapping).unwrap();
    let patches = [size.w / 6, size.w / 2, 5 * size.w / 6].map(|x| {
        let i = ((size.h / 2 * size.w + x) * 4) as usize;
        u32::from_ne_bytes(bytes[i..i + 4].try_into().unwrap()) & 1023
    });
    gpu::check_gl_error(renderer).unwrap();
    patches
}

#[test]
fn scene_window_close_preserves_committed_hdr_and_capture_privacy_gles() {
    use smithay::reexports::wayland_protocols::wp::color_management::v1::client::wp_color_manager_v1::{
        Primaries, RenderIntent, TransferFunction,
    };
    use smithay::wayland::color::management::ImageDescription;
    use wayland_client::protocol::wl_shm;

    use crate::backend::{FrameColor, OutputColorState};

    for (linear, custom) in [(false, false), (true, false), (false, true), (true, true)] {
        let mut config = Config::parse_mem(
            r#"
            hotkey-overlay { skip-at-startup; }
            window-rule { block-out-from "screencast"; }
            animations { window-close { duration-ms 1000; curve "linear"; }; }
        "#,
        )
        .unwrap();
        if custom {
            config.animations.window_close.custom_shader = Some(CUSTOM_CLOSE_SHADER.into());
        }
        let Some(mut f) = set_up(config) else { return };
        let output = f.niri_output(1);
        let (id, surface) = add_window(&mut f);
        change_fullscreen(&mut f, id, &surface, true);
        settle(&mut f);
        let tf = if linear {
            TransferFunction::Hlg
        } else {
            TransferFunction::St2084Pq
        };
        f.client(id).create_and_attach_hdr_description(
            &surface,
            tf,
            Primaries::Bt2020,
            RenderIntent::Perceptual,
        );
        let (bright, mid) = if linear { (225, 110) } else { (177, 100) };
        let pixels: Vec<_> = [(bright, 255), (mid, 255), (bright / 2, 128)]
            .into_iter()
            .flat_map(|(v, a)| [v, v, v, a].repeat(4))
            .collect();
        let window = f.client(id).window(&surface);
        window.attach_shm_pixels(12, 1, wl_shm::Format::Argb8888, &pixels);
        window.commit();
        f.double_roundtrip(id);
        settle(&mut f);
        OutputColorState::set_committed_frame(
            &output,
            FrameColor {
                description: ImageDescription {
                    luminances: Some((0, 10000, 250)),
                    mastering_luminance: Some((0, 1500)),
                    ..ImageDescription::WINDOWS_BT2100
                },
                signal: None,
                peak_override: None,
                linear_blending: linear,
            },
        );

        let live = close_patches(&mut f, RenderTarget::Output, Some(250.), linear);
        let other = close_patches(&mut f, RenderTarget::Output, Some(100.), !linear);
        assert!(
            live[0] > 650 && live[1] < 500 && (live[2] > 500) == linear,
            "unexpected live {tf:?} patches {live:?}"
        );
        let renderer = f.niri_state().backend.headless().renderer().unwrap();
        blend::set_sdr_capture_blend(renderer, 133.);
        let window = f.client(id).window(&surface);
        window.attach_null();
        window.commit();
        f.double_roundtrip(id);
        {
            use smithay::backend::allocator::Fourcc;
            use smithay::backend::renderer::{Bind as _, Frame as _, Offscreen as _};
            use smithay::utils::Transform;

            // The unmap hook temporarily changed a non-default SDR capture state.
            let renderer = f.niri_state().backend.headless().renderer().unwrap();
            let mut tex: GlesTexture = renderer
                .create_buffer(Fourcc::Abgr8888, (1, 1).into())
                .unwrap();
            let mut fb = renderer.bind(&mut tex).unwrap();
            let frame = renderer
                .render(&mut fb, (1, 1).into(), Transform::Normal)
                .unwrap();
            assert!(!blend::FrameBlendState::is_hdr_frame(&frame));
            assert_eq!(blend::FrameBlendState::ref_lum_scale(&frame), 0.0133);
            frame.finish().unwrap().wait().unwrap();
        }
        set_time(&mut f, Duration::ZERO);
        for (reference, mode, expected) in [(250., linear, live), (100., !linear, other)] {
            let frozen = close_patches(&mut f, RenderTarget::Output, Some(reference), mode);
            // A flattened backdrop keeps its original blend. Only the opaque patches
            // can match a live recomposition in the other output's blend space.
            let count = if mode == linear { 3 } else { 2 };
            assert!(
                frozen
                    .into_iter()
                    .zip(expected)
                    .take(count)
                    .all(|(a, b)| a.abs_diff(b) <= 3),
                "{tf:?}, custom={custom}, linear={mode}: {frozen:?} vs {expected:?}"
            );
        }
        let shared = close_patches(&mut f, RenderTarget::ScreenCapture, None, false);
        assert!(
            shared[0] > 1010 && (100..800).contains(&shared[1]),
            "{tf:?}: {shared:?}"
        );
        assert_eq!(
            close_patches(&mut f, RenderTarget::Screencast, None, false),
            [0, 0, 0]
        );
    }
}

#[test]
fn closing_linear_snapshot_preserves_highlights_on_another_renderer() {
    use smithay::backend::allocator::Fourcc;
    use smithay::utils::Transform;

    use crate::render_helpers::linear::HdrCapture;
    use crate::render_helpers::render_to_vec;
    use crate::render_helpers::snapshot::{baked_texture, BakedTexture, UnmapRenderer};
    use crate::render_helpers::texture::{
        set_texture_portability, TextureRenderElement, UniversalTextureRenderElement,
    };

    let Some(mut source) = gpu::gles_renderer() else {
        return;
    };
    let Some(mut destination) = gpu::vulkan_renderer() else {
        return;
    };
    set_texture_portability(&mut source, true);
    let scale = Scale::from(1.);
    let white = SolidColorBuffer::new((4., 4.), [1.; 4]);
    let white = SolidColorRenderElement::from_buffer(&white, (0., 0.), 1., Kind::Unspecified);
    let hdr = HdrCapture {
        reference_luminance: 250.,
        peak_luminance: 1000.,
        linear_blending: true,
        target_primaries: None,
    };
    let baked = {
        let guard = UnmapRenderer::new(&mut source, Some(hdr)).unwrap();
        let (element, _, _) = OffscreenBuffer::default()
            .render(guard.renderer, scale, &[white.clone()])
            .unwrap();
        let image = (element.texture().clone(), element.geometry(scale));
        BakedTexture::take(baked_texture(guard.renderer, scale, Some(image))).unwrap()
    };
    drop(source);
    blend::set_frame_blend_vulkan(&mut destination, Some((250., 1000.)));
    let element = UniversalTextureRenderElement(TextureRenderElement::from_texture_buffer(
        baked.for_draw(&mut destination),
        (0., 0.),
        1.,
        None,
        None,
        Kind::Unspecified,
    ));
    let expected = render_to_vec(
        &mut destination,
        (4, 4).into(),
        scale,
        Transform::Normal,
        Fourcc::Abgr8888,
        std::iter::once(white),
    )
    .unwrap();
    let actual = render_to_vec(
        &mut destination,
        (4, 4).into(),
        scale,
        Transform::Normal,
        Fourcc::Abgr8888,
        std::iter::once(element),
    )
    .unwrap();
    assert!(expected[0] > 145);
    assert!(
        actual
            .iter()
            .zip(&expected)
            .all(|(a, b)| a.abs_diff(*b) <= 1),
        "{actual:?} vs {expected:?}"
    );
}

/// Renders the window resize animation, with and without a custom shader.
#[test]
fn scene_window_resize_draws_gles() {
    for custom in [None, Some(CUSTOM_RESIZE_SHADER)] {
        let mut config = effects_config();
        config.animations.window_resize.custom_shader = custom.map(str::to_owned);

        let Some(mut f) = set_up(config) else {
            return;
        };
        let (id, surface) = add_window(&mut f);
        settle(&mut f);

        f.niri()
            .layout
            .set_window_height(None, SizeChange::AdjustFixed(-100));
        f.double_roundtrip(id);

        ack_configured_size(&mut f, id, &surface);
        f.double_roundtrip(id);

        set_time(&mut f, Duration::from_millis(500));

        for blend in [None, HDR_BLEND] {
            let audit = render_scene(&mut f, blend);
            audit.assert_drew(&[ProgramType::Resize]);
        }
    }
}

/// Renders the overview, which draws the workspace backdrop and shadows.
#[test]
fn scene_overview_draws_gles() {
    let Some(mut f) = set_up(effects_config()) else {
        return;
    };
    add_window(&mut f);
    settle(&mut f);

    f.niri().layout.toggle_overview();
    f.niri_complete_animations();

    let mut drawn = Vec::new();
    for blend in [None, HDR_BLEND] {
        let audit = render_scene(&mut f, blend);
        audit.assert_drew(&[ProgramType::Border, ProgramType::Shadow]);
        drawn.extend(audit.texture_programs);
    }

    assert!(drawn.contains(&"clipped_surface"), "drawn: {drawn:?}");
    assert!(drawn.contains(&"postprocess_and_clip"), "drawn: {drawn:?}");
}

/// Renders a window whose contents are HDR (PQ, BT.2020), like a video player's.
///
/// HDR content is the one case where the texture shaders do more than pass through: into an
/// HDR frame it is tone mapped down to the output's peak, and into an SDR frame (a
/// screenshot, a screencast) it is converted back to SDR.
#[test]
fn scene_hdr_content_draws_gles() {
    use niri_config::output::Hdr;
    use smithay::reexports::wayland_protocols::wp::color_management::v1::client::wp_color_manager_v1::{
        Primaries, RenderIntent, TransferFunction,
    };

    // No corner radius here: a clipped surface runs the blend stage inside its own shader,
    // while an unclipped one goes through the renderer's texture program, which is what this
    // test is after.
    let mut config = Config::parse_mem(
        r"
        layout {
            border {
                on
                width 4
            }
        }
        ",
    )
    .unwrap();
    config.outputs.0.push(niri_config::Output {
        name: "headless-1".to_owned(),
        hdr: Some(Hdr::default()),
        ..Default::default()
    });

    let Some(mut f) = set_up(config) else {
        return;
    };
    let (id, surface) = add_window(&mut f);

    f.client(id).create_and_attach_hdr_description(
        &surface,
        TransferFunction::St2084Pq,
        Primaries::Bt2020,
        RenderIntent::Perceptual,
    );
    f.client(id).window(&surface).commit();
    f.double_roundtrip(id);
    settle(&mut f);

    // An HDR frame whose peak is below the content's: the content is tone mapped.
    render_scene(&mut f, Some((203., 400.))).assert_drew_texture(&["texture_hdr"]);

    // An SDR frame: the same content is converted back to SDR.
    render_scene(&mut f, None).assert_drew_texture(&["texture_hdr_to_sdr"]);
}

/// Exercise the real surface shaders and read pixels back while switching the output
/// between PQ and the SDR fallback used after a rejected HDR connector state. Reuse one
/// renderer across the three content descriptions to catch stale gamut/tone-map uniforms.
#[test]
fn hdr_neutral_pixels_survive_sdr_fallback_and_blend_switches_gles() {
    use std::io::Write as _;
    use std::os::fd::{AsFd as _, FromRawFd as _};

    use smithay::backend::allocator::Fourcc;
    use smithay::backend::drm::Curve1DType;
    use smithay::backend::renderer::ExportMem as _;
    use smithay::reexports::wayland_protocols::wp::color_management::v1::client::wp_color_manager_v1::{
        Primaries, RenderIntent, TransferFunction,
    };
    use smithay::reexports::wayland_server::protocol::wl_shm as server_shm;
    use smithay::utils::Transform;
    use smithay::wayland::color::management::get_surface_description;
    use wayland_client::protocol::wl_shm;

    use crate::render_helpers::blend::{BlendSurfaceRenderElement, ContentColor};

    let Some(mut renderer) = gpu::gles_renderer() else {
        return;
    };

    for kind in ["PQ", "scRGB", "Windows-BT2100"] {
        let mut f = Fixture::new();
        // Use FP16 SHM only in this fixture so that scRGB includes HDR white and
        // highlights above 1.0, without needing a DRM device or DMA-BUF allocation.
        f.niri()
            .shm_state
            .update_formats([server_shm::Format::Abgr16161616f]);
        f.add_output(1, (100, 100));
        let id = f.add_client();
        let window = f.client(id).create_window();
        let surface = window.surface.clone();
        window.commit();
        f.roundtrip(id);

        match kind {
            "PQ" => f.client(id).create_and_attach_hdr_description(
                &surface,
                TransferFunction::St2084Pq,
                Primaries::Bt2020,
                RenderIntent::Perceptual,
            ),
            "scRGB" => f.client(id).create_and_attach_scrgb_description(&surface),
            _ => f.client(id).create_and_attach_bt2100_description(&surface),
        }

        // Exactly representable FP16 samples. The corresponding scRGB luminances
        // reach 640 nits; PQ samples include the range below and above SDR white.
        let (half, levels): ([u16; 8], [f64; 8]) = if kind == "scRGB" {
            (
                [0, 0x2800, 0x3000, 0x3800, 0x3c00, 0x4100, 0x4400, 0x4800],
                [0., 0.03125, 0.125, 0.5, 1., 2.5, 4., 8.],
            )
        } else {
            (
                [0, 0x3000, 0x3400, 0x3600, 0x3800, 0x3900, 0x3a00, 0x3c00],
                [0., 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 1.],
            )
        };
        let pixels = half
            .into_iter()
            .flat_map(|value| [value, value, value, 0x3c00])
            .flat_map(u16::to_ne_bytes)
            .collect::<Vec<_>>();
        let fd = unsafe { libc::memfd_create(c"niri-test-hdr-gray".as_ptr(), libc::MFD_CLOEXEC) };
        assert!(fd >= 0);
        let mut file = unsafe { std::fs::File::from_raw_fd(fd) };
        file.write_all(&pixels).unwrap();
        let client = f.client(id);
        let pool = client.state.shm.as_ref().unwrap().create_pool(
            file.as_fd(),
            pixels.len() as i32,
            &client.qh,
            (),
        );
        let buffer = pool.create_buffer(0, 8, 1, 64, wl_shm::Format::Abgr16161616f, &client.qh, ());
        pool.destroy();
        let window = client.window(&surface);
        window.set_size(8, 1);
        surface.attach(Some(&buffer), 0, 0);
        surface.damage_buffer(0, 0, 8, 1);
        window.ack_last_and_commit();
        f.double_roundtrip(id);

        let server_surface = f
            .niri()
            .layout
            .focus()
            .unwrap()
            .toplevel()
            .wl_surface()
            .clone();
        let inner = with_states(&server_surface, |states| {
            WaylandSurfaceRenderElement::from_surface(
                &mut renderer,
                &server_surface,
                states,
                (0., 0.).into(),
                1.,
                Kind::Unspecified,
            )
            .unwrap()
            .unwrap()
        });
        let content = ContentColor::from_description(get_surface_description(&server_surface).0);
        let element = BlendSurfaceRenderElement::new(inner, content);
        let mut renders = Vec::new();
        for output_blend in [
            Some((200., 600.)),
            None,
            Some((400., 1000.)),
            None,
            Some((200., 600.)),
        ] {
            blend::set_frame_blend(&mut renderer, output_blend);
            let mapping = crate::render_helpers::render_and_download(
                &mut renderer,
                (8, 1).into(),
                Scale::from(1.),
                Transform::Normal,
                Fourcc::Abgr8888,
                std::iter::once(&element),
            )
            .unwrap();
            let pixels = renderer.map_texture(&mapping).unwrap().to_vec();
            gpu::check_gl_error(&mut renderer).unwrap();
            let mut previous = 0;
            for (i, rgba) in pixels.chunks_exact(4).enumerate() {
                assert_eq!(rgba[3], 255, "{kind}, {output_blend:?}, sample {i}");
                assert!(
                    rgba[..3].iter().max().unwrap() - rgba[..3].iter().min().unwrap() <= 1,
                    "non-neutral {kind}, {output_blend:?}, sample {i}: {rgba:?}"
                );
                assert!(
                    rgba[0] >= previous,
                    "gray ramp is not monotonic: {pixels:?}"
                );
                previous = rgba[0];
                // Display-referred content has no tone mapping. Check its absolute
                // response too, so a stale transform cannot pass merely by staying gray.
                if kind != "PQ" {
                    let linear = if kind == "scRGB" {
                        levels[i]
                    } else {
                        Curve1DType::Pq125Eotf.eval(levels[i])
                    };
                    let expected = if let Some((reference, _)) = output_blend {
                        Curve1DType::Pq125InvEotf.eval(linear * reference / 203.)
                    } else {
                        (linear * 80. / 203.).clamp(0., 1.).powf(1. / 2.2)
                    };
                    assert!(
                        (f64::from(rgba[0]) - expected * 255.).abs() <= 2.,
                        "wrong luminance for {kind}, {output_blend:?}, sample {i}: {rgba:?}, expected {expected}"
                    );
                }
            }
            assert!(pixels[0] <= 1, "black lifted: {kind}, {output_blend:?}");
            assert!(
                pixels[28] > 128,
                "white not drawn: {kind}, {output_blend:?}"
            );
            renders.push(pixels);
        }
        assert_eq!(renders[0], renders[4], "HDR state not restored for {kind}");
        assert_eq!(renders[1], renders[3], "SDR state not restored for {kind}");
    }
    blend::set_frame_blend(&mut renderer, None);
}

/// Renders the recent-windows (MRU) overlay, which fades window previews out with the
/// gradient-fade shader.
#[test]
fn scene_recent_windows_draws_gles() {
    use crate::ui::mru::WindowMru;

    let mut config = effects_config();
    // The overlay only renders once its open delay has passed.
    config.recent_windows.open_delay_ms = 0;

    let Some(mut f) = set_up(config) else {
        return;
    };
    for _ in 0..2 {
        let (id, surface) = add_window(&mut f);
        // The overlay fades out long titles with the gradient shader, so give it one.
        f.client(id)
            .window(&surface)
            .xdg_toplevel
            .set_title("a window with a fairly long title to fade out".to_owned());
        f.client(id).window(&surface).commit();
        f.double_roundtrip(id);
    }
    settle(&mut f);

    // Same as the switch-focus bind, without going through the input path.
    {
        let niri = f.niri();
        let wmru = WindowMru::new(niri);
        assert!(!wmru.is_empty(), "no windows for the MRU overlay");
        let clock = niri.clock.clone();
        let output = niri.layout.active_output().unwrap().clone();
        niri.window_mru_ui.open(clock, wmru, output);
    }
    settle(&mut f);

    let mut drawn = Vec::new();
    for blend in [None, HDR_BLEND] {
        drawn.extend(render_scene(&mut f, blend).texture_programs);
    }

    assert!(drawn.contains(&"gradient_fade"), "drawn: {drawn:?}");
}

/// Renders a scene with a layer-shell background and a window blurring it through the xray
/// path, which samples the backdrop once instead of the whole framebuffer.
#[test]
fn scene_xray_layer_surface_draws_gles() {
    use smithay::reexports::wayland_protocols_wlr::layer_shell::v1::client::zwlr_layer_shell_v1::Layer;
    use smithay::reexports::wayland_protocols_wlr::layer_shell::v1::client::zwlr_layer_surface_v1::Anchor;

    use super::client::LayerConfigureProps;

    let config = r##"
        layout {
            border {
                on
                width 4
            }
        }

        window-rule {
            geometry-corner-radius 12
            clip-to-geometry true
            opacity 0.8
            background-effect {
                xray true
                blur true
            }
        }
    "##;
    let Some(mut f) = set_up(Config::parse_mem(config).unwrap()) else {
        return;
    };

    // A wallpaper for the xray blur to sample.
    let id = f.add_client();
    let layer = f
        .client(id)
        .create_layer(None, Layer::Background, "wallpaper");
    let surface = layer.surface.clone();
    layer.set_configure_props(LayerConfigureProps {
        anchor: Some(Anchor::Left | Anchor::Right | Anchor::Top | Anchor::Bottom),
        ..Default::default()
    });
    layer.commit();
    f.roundtrip(id);

    let layer = f.client(id).layer(&surface);
    let (w, h) = layer.configures_received.last().unwrap().1.size;
    layer.attach_new_shm_buffer(w as u16, h as u16);
    layer.set_size(w as u16, h as u16);
    layer.ack_last_and_commit();
    f.double_roundtrip(id);

    add_window(&mut f);
    settle(&mut f);

    let mut drawn = Vec::new();
    for blend in [None, HDR_BLEND] {
        let audit = render_scene(&mut f, blend);
        audit.assert_drew(&[ProgramType::Border]);
        drawn.extend(audit.texture_programs);
    }

    assert!(drawn.contains(&"blur"), "drawn: {drawn:?}");
    assert!(drawn.contains(&"postprocess_and_clip"), "drawn: {drawn:?}");
    assert!(drawn.contains(&"clipped_surface"), "drawn: {drawn:?}");
}

/// A fullscreen tile puts an opaque backdrop in front of its background effects, even
/// when the client's buffer is translucent. Check the elements that are constructed:
/// checking shader draws alone would also pass when damage tracking hides the effects.
#[test]
fn scene_fullscreen_background_effects_are_culled_gles() {
    for xray in [false, true] {
        for translucent in [false, true] {
            let mut config = effects_config();
            config.window_rules[0].background_effect.xray = Some(xray);
            let Some(mut f) = set_up(config) else {
                return;
            };
            let (id, surface) = add_window(&mut f);
            if translucent {
                let window = f.client(id).window(&surface);
                let buffer =
                    window
                        .spbm
                        .create_u32_rgba_buffer(0, 0, 0, u32::MAX / 2, &window.qh, ());
                window.surface.attach(Some(&buffer), 0, 0);
                window.commit();
                f.double_roundtrip(id);
            }
            settle(&mut f);
            assert_tile_background_effects(&mut f, xray, true);

            change_fullscreen(&mut f, id, &surface, true);
            settle(&mut f);
            assert_tile_background_effects(&mut f, xray, false);

            f.niri().layout.toggle_overview();
            settle(&mut f);
            assert_tile_background_effects(&mut f, xray, true);
            f.niri().layout.toggle_overview();
            settle(&mut f);
            assert_tile_background_effects(&mut f, xray, false);

            change_fullscreen(&mut f, id, &surface, false);
            settle(&mut f);
            assert_tile_background_effects(&mut f, xray, true);
        }
    }
}

/// During the fullscreen transition the backdrop is still translucent, so effects must
/// survive in both directions until the fully opaque fullscreen state is reached.
#[test]
fn scene_fullscreen_transition_keeps_background_effects_gles() {
    for xray in [false, true] {
        let mut config = effects_config();
        config.window_rules[0].background_effect.xray = Some(xray);
        let Some(mut f) = set_up(config) else {
            return;
        };
        let (id, surface) = add_window(&mut f);
        settle(&mut f);

        change_fullscreen(&mut f, id, &surface, true);
        set_time(&mut f, Duration::from_millis(500));
        assert_tile_background_effects(&mut f, xray, true);
        settle(&mut f);
        assert_tile_background_effects(&mut f, xray, false);

        change_fullscreen(&mut f, id, &surface, false);
        set_time(&mut f, Duration::from_millis(500));
        assert_tile_background_effects(&mut f, xray, true);
    }
}

/// Geometry wrappers retain the client's Wayland storage and must not lose its color
/// transform just because the window is cropped, moved or scaled by the layout.
#[test]
fn wayland_scanout_candidates_preserve_surface_wrappers_gles() {
    let Some(mut f) = set_up(Config::default()) else {
        return;
    };
    add_window(&mut f);
    let surface = f
        .niri()
        .layout
        .focus()
        .unwrap()
        .toplevel()
        .wl_surface()
        .clone();
    let renderer = f.niri_state().backend.headless().renderer().unwrap();
    let mut elements: Vec<WaylandSurfaceRenderElement<GlesRenderer>> =
        render_elements_from_surface_tree(
            renderer,
            &surface,
            (0, 0),
            1.,
            1.,
            Kind::ScanoutCandidate,
        );
    assert_eq!(elements.len(), 1);
    let element = elements.pop().unwrap();
    let expected = std::collections::HashSet::from([element.id().clone()]);
    assert_eq!(
        wayland_scanout_candidates(renderer, std::slice::from_ref(&element)),
        expected
    );

    let element = blend::BlendSurfaceRenderElement::new(element, blend::ContentColor::default());
    assert_eq!(
        wayland_scanout_candidates(renderer, std::slice::from_ref(&element)),
        expected
    );

    let element = RescaleRenderElement::from_element(element, Point::from((0, 0)), 1.25);
    assert_eq!(
        wayland_scanout_candidates(renderer, std::slice::from_ref(&element)),
        expected
    );
    let crop = Rectangle::new((2, 3).into(), (40, 50).into());
    let element = CropRenderElement::from_element(element, 1., crop).unwrap();
    assert_eq!(
        wayland_scanout_candidates(renderer, std::slice::from_ref(&element)),
        expected
    );
    let element = RelocateRenderElement::from_element(element, (10, 20), Relocate::Relative);
    assert_eq!(
        wayland_scanout_candidates(renderer, std::slice::from_ref(&element)),
        expected
    );
}

/// Shader clipping retains a surface ID but requires composition. Neither the clipped
/// element nor a texture baked from it should receive a Wayland scanout color transform.
#[test]
fn wayland_scanout_candidates_exclude_clipped_and_offscreen_gles() {
    let Some(mut f) = set_up(Config::default()) else {
        return;
    };
    add_window(&mut f);
    let surface = f
        .niri()
        .layout
        .focus()
        .unwrap()
        .toplevel()
        .wl_surface()
        .clone();
    let renderer = f.niri_state().backend.headless().renderer().unwrap();
    let mut elements: Vec<WaylandSurfaceRenderElement<GlesRenderer>> =
        render_elements_from_surface_tree(
            renderer,
            &surface,
            (0, 0),
            1.,
            1.,
            Kind::ScanoutCandidate,
        );
    assert_eq!(elements.len(), 1);
    let element = elements.pop().unwrap();
    let id = element.id().clone();
    assert!(wayland_scanout_candidates(renderer, std::slice::from_ref(&element)).contains(&id));

    let scale = Scale::from(1.);
    let geometry = element.geometry(scale).to_logical(1).to_f64();
    let shader = ClippedSurfaceRenderElement::shader(renderer)
        .unwrap()
        .clone();
    let clipped = ClippedSurfaceRenderElement::new(
        element,
        scale,
        geometry,
        shader,
        CornerRadius::from(12.),
        blend::ContentColor::default(),
    );
    assert_eq!(clipped.id(), &id);
    assert!(wayland_scanout_candidates(renderer, std::slice::from_ref(&clipped)).is_empty());

    let buffer = OffscreenBuffer::default();
    let (offscreen, _sync, _data) = buffer.render(renderer, scale, &[clipped]).unwrap();
    assert!(wayland_scanout_candidates(renderer, &[offscreen]).is_empty());
}

/// Building an element already imports its buffer. Verify the fullscreen fast path before
/// drawing, then verify that the first visible frame imports the most recent hidden buffers.
#[test]
fn fullscreen_avoids_hidden_window_and_wallpaper_imports_gles() {
    let Some(mut f) = set_up(no_animation_config()) else {
        return;
    };
    let (wallpaper_client, wallpaper, server_wallpaper) =
        add_textured_layer(&mut f, ClientLayer::Background, "import-wallpaper");
    let (background_client, background) = add_window(&mut f);
    let server_background = focused_server_surface(&mut f);
    let (game_client, game) = add_window(&mut f);
    change_fullscreen(&mut f, game_client, &game, true);
    settle(&mut f);

    replace_window_buffer(&mut f, background_client, &background, (37, 29));
    replace_layer_buffer(&mut f, wallpaper_client, &wallpaper, (53, 41));
    assert_eq!(imported_texture_size(&mut f, &server_background), None);
    assert_eq!(imported_texture_size(&mut f, &server_wallpaper), None);

    let ids = scene_element_ids(&mut f, RenderTarget::Output);
    assert!(!ids.contains(&Id::from_wayland_resource(&server_background)));
    assert!(!ids.contains(&Id::from_wayland_resource(&server_wallpaper)));
    assert_eq!(imported_texture_size(&mut f, &server_background), None);
    assert_eq!(imported_texture_size(&mut f, &server_wallpaper), None);

    // Changes arriving while the game stays fullscreen must not be lost or imported early.
    replace_window_buffer(&mut f, background_client, &background, (43, 31));
    replace_layer_buffer(&mut f, wallpaper_client, &wallpaper, (59, 47));
    scene_element_ids(&mut f, RenderTarget::Output);
    assert_eq!(imported_texture_size(&mut f, &server_background), None);
    assert_eq!(imported_texture_size(&mut f, &server_wallpaper), None);

    change_fullscreen(&mut f, game_client, &game, false);
    settle(&mut f);
    let ids = scene_element_ids(&mut f, RenderTarget::Output);
    assert!(ids.contains(&Id::from_wayland_resource(&server_background)));
    assert!(ids.contains(&Id::from_wayland_resource(&server_wallpaper)));
    assert_eq!(
        imported_texture_size(&mut f, &server_background),
        Some((43, 31))
    );
    assert_eq!(
        imported_texture_size(&mut f, &server_wallpaper),
        Some((59, 47))
    );
}

#[test]
fn fullscreen_xray_overlay_restores_background_imports_gles() {
    let mut config = Config::parse_mem(
        r#"
        layer-rule {
            match namespace="^import-overlay$"
            opacity 0.7
            background-effect {
                xray true
                blur true
            }
        }
        "#,
    )
    .unwrap();
    config.animations.off = true;
    let Some(mut f) = set_up(config) else {
        return;
    };
    let (wallpaper_client, wallpaper, server_wallpaper) =
        add_textured_layer(&mut f, ClientLayer::Background, "import-wallpaper");
    let (game_client, game) = add_window(&mut f);
    change_fullscreen(&mut f, game_client, &game, true);
    settle(&mut f);

    replace_layer_buffer(&mut f, wallpaper_client, &wallpaper, (53, 41));
    scene_element_ids(&mut f, RenderTarget::Output);
    assert_eq!(imported_texture_size(&mut f, &server_wallpaper), None);

    let (overlay_client, overlay, server_overlay) =
        add_textured_layer(&mut f, ClientLayer::Overlay, "import-overlay");
    settle(&mut f);
    let ids = scene_element_ids(&mut f, RenderTarget::Output);
    assert!(ids.contains(&Id::from_wayland_resource(&server_overlay)));
    assert_eq!(
        imported_texture_size(&mut f, &server_wallpaper),
        Some((53, 41))
    );
    let audit = render_scene(&mut f, None);
    assert!(
        audit.texture_programs.contains(&"postprocess_and_clip"),
        "the overlay must still sample its xray background: {:?}",
        audit.texture_programs
    );

    let layer = f.client(overlay_client).layer(&overlay);
    layer.attach_null();
    layer.commit();
    f.double_roundtrip(overlay_client);
    settle(&mut f);
    replace_layer_buffer(&mut f, wallpaper_client, &wallpaper, (61, 43));
    scene_element_ids(&mut f, RenderTarget::Output);
    assert_eq!(imported_texture_size(&mut f, &server_wallpaper), None);
}

#[test]
fn fullscreen_overview_restores_hidden_surface_imports_gles() {
    let Some(mut f) = set_up(no_animation_config()) else {
        return;
    };
    let (wallpaper_client, wallpaper, server_wallpaper) =
        add_textured_layer(&mut f, ClientLayer::Background, "import-wallpaper");
    let (background_client, background) = add_window(&mut f);
    let server_background = focused_server_surface(&mut f);
    let (game_client, game) = add_window(&mut f);
    change_fullscreen(&mut f, game_client, &game, true);
    settle(&mut f);
    replace_window_buffer(&mut f, background_client, &background, (37, 29));
    replace_layer_buffer(&mut f, wallpaper_client, &wallpaper, (53, 41));

    f.niri().layout.toggle_overview();
    settle(&mut f);
    let ids = scene_element_ids(&mut f, RenderTarget::Output);
    assert!(ids.contains(&Id::from_wayland_resource(&server_background)));
    assert!(ids.contains(&Id::from_wayland_resource(&server_wallpaper)));
    assert_eq!(
        imported_texture_size(&mut f, &server_background),
        Some((37, 29))
    );
    assert_eq!(
        imported_texture_size(&mut f, &server_wallpaper),
        Some((53, 41))
    );

    f.niri().layout.toggle_overview();
    settle(&mut f);
    replace_window_buffer(&mut f, background_client, &background, (43, 31));
    replace_layer_buffer(&mut f, wallpaper_client, &wallpaper, (59, 47));
    scene_element_ids(&mut f, RenderTarget::Output);
    assert_eq!(imported_texture_size(&mut f, &server_background), None);
    assert_eq!(imported_texture_size(&mut f, &server_wallpaper), None);
}

#[test]
fn fullscreen_transitions_keep_background_imports_gles() {
    let config = Config::parse_mem(
        r#"
        animations {
            window-resize {
                duration-ms 1000
                curve "linear"
            }
        }
        "#,
    )
    .unwrap();
    let Some(mut f) = set_up(config) else {
        return;
    };
    let (wallpaper_client, wallpaper, server_wallpaper) =
        add_textured_layer(&mut f, ClientLayer::Background, "import-wallpaper");
    let (game_client, game) = add_window(&mut f);
    settle(&mut f);

    change_fullscreen(&mut f, game_client, &game, true);
    set_time(&mut f, Duration::from_millis(500));
    replace_layer_buffer(&mut f, wallpaper_client, &wallpaper, (53, 41));
    assert_eq!(imported_texture_size(&mut f, &server_wallpaper), None);
    let ids = scene_element_ids(&mut f, RenderTarget::Output);
    assert!(ids.contains(&Id::from_wayland_resource(&server_wallpaper)));
    assert_eq!(
        imported_texture_size(&mut f, &server_wallpaper),
        Some((53, 41))
    );

    settle(&mut f);
    replace_layer_buffer(&mut f, wallpaper_client, &wallpaper, (59, 47));
    scene_element_ids(&mut f, RenderTarget::Output);
    assert_eq!(imported_texture_size(&mut f, &server_wallpaper), None);

    change_fullscreen(&mut f, game_client, &game, false);
    set_time(&mut f, Duration::from_millis(500));
    replace_layer_buffer(&mut f, wallpaper_client, &wallpaper, (61, 43));
    let ids = scene_element_ids(&mut f, RenderTarget::Output);
    assert!(ids.contains(&Id::from_wayland_resource(&server_wallpaper)));
    assert_eq!(
        imported_texture_size(&mut f, &server_wallpaper),
        Some((61, 43))
    );
}

#[test]
fn fullscreen_capture_targets_keep_background_imports_gles() {
    let Some(mut f) = set_up(no_animation_config()) else {
        return;
    };
    let (wallpaper_client, wallpaper, server_wallpaper) =
        add_textured_layer(&mut f, ClientLayer::Background, "import-wallpaper");
    let (game_client, game) = add_window(&mut f);
    change_fullscreen(&mut f, game_client, &game, true);
    settle(&mut f);

    for target in [RenderTarget::Screencast, RenderTarget::ScreenCapture] {
        replace_layer_buffer(&mut f, wallpaper_client, &wallpaper, (53, 41));
        assert_eq!(imported_texture_size(&mut f, &server_wallpaper), None);
        let ids = scene_element_ids(&mut f, target);
        assert!(ids.contains(&Id::from_wayland_resource(&server_wallpaper)));
        assert_eq!(
            imported_texture_size(&mut f, &server_wallpaper),
            Some((53, 41))
        );

        // A capture must not disable the ordinary output's ability to skip hidden imports.
        replace_layer_buffer(&mut f, wallpaper_client, &wallpaper, (59, 47));
        scene_element_ids(&mut f, RenderTarget::Output);
        assert_eq!(imported_texture_size(&mut f, &server_wallpaper), None);
    }
}

// =============================================================================
// Helpers.
// =============================================================================

fn no_animation_config() -> Config {
    let mut config = Config::default();
    config.animations.off = true;
    config
}

fn focused_server_surface(f: &mut Fixture) -> ServerSurface {
    f.niri()
        .layout
        .focus()
        .unwrap()
        .toplevel()
        .wl_surface()
        .clone()
}

fn add_textured_layer(
    f: &mut Fixture,
    layer: ClientLayer,
    namespace: &str,
) -> (ClientId, WlSurface, ServerSurface) {
    let client = f.add_client();
    let layer = f.client(client).create_layer(None, layer, namespace);
    let surface = layer.surface.clone();
    layer.set_configure_props(LayerConfigureProps {
        anchor: Some(Anchor::Left | Anchor::Right | Anchor::Top | Anchor::Bottom),
        ..Default::default()
    });
    layer.commit();
    f.roundtrip(client);
    let layer = f.client(client).layer(&surface);
    let (w, h) = layer.configures_received.last().unwrap().1.size;
    layer.attach_new_shm_buffer(w as u16, h as u16);
    layer.set_size(w as u16, h as u16);
    layer.ack_last_and_commit();
    f.double_roundtrip(client);

    let output = f.niri_output(1);
    let server_surface = layer_map_for_output(&output)
        .layers()
        .find(|layer| layer.namespace() == namespace)
        .expect("layer must be mapped")
        .wl_surface()
        .clone();
    (client, surface, server_surface)
}

fn replace_window_buffer(f: &mut Fixture, client: ClientId, surface: &WlSurface, size: (u16, u16)) {
    let window = f.client(client).window(surface);
    window.attach_new_shm_buffer(size.0, size.1);
    window.surface.commit();
    f.double_roundtrip(client);
}

fn replace_layer_buffer(f: &mut Fixture, client: ClientId, surface: &WlSurface, size: (u16, u16)) {
    let layer = f.client(client).layer(surface);
    layer.attach_new_shm_buffer(size.0, size.1);
    layer.surface.commit();
    f.double_roundtrip(client);
}

fn imported_texture_size(f: &mut Fixture, surface: &ServerSurface) -> Option<(i32, i32)> {
    let context = f
        .niri_state()
        .backend
        .headless()
        .renderer()
        .unwrap()
        .context_id();
    with_states(surface, |states| {
        let data = states.data_map.get::<RendererSurfaceStateUserData>()?;
        data.lock()
            .unwrap()
            .texture::<GlesTexture>(context)
            .map(|texture| texture.size().into())
    })
}

/// Construct the scene without drawing it, so imported textures expose work done too early
/// for DRM's later occlusion pass to avoid it.
fn scene_element_ids(f: &mut Fixture, target: RenderTarget) -> Vec<Id> {
    let output = f.niri_output(1);
    f.niri().update_render_elements(Some(&output));
    let state = f.niri_state();
    let renderer = state.backend.headless().renderer().unwrap();
    let ctx = RenderCtx {
        renderer,
        target,
        xray: None,
    };
    state
        .niri
        .render_to_vec(ctx, &output, false)
        .iter()
        .map(|element| element.id().clone())
        .collect()
}

fn change_fullscreen(f: &mut Fixture, id: ClientId, surface: &WlSurface, fullscreen: bool) {
    set_time(f, Duration::ZERO);
    let window = f.client(id).window(surface);
    if fullscreen {
        window.set_fullscreen(None);
    } else {
        window.unset_fullscreen();
    }
    f.double_roundtrip(id);
    ack_configured_size(f, id, surface);
    f.double_roundtrip(id);
}

fn assert_tile_background_effects(f: &mut Fixture, xray: bool, expected: bool) {
    for target in [
        RenderTarget::Output,
        RenderTarget::Screencast,
        RenderTarget::ScreenCapture,
    ] {
        let output = f.niri_output(1);
        f.niri().update_render_elements(Some(&output));

        let state = f.niri_state();
        let renderer = state.backend.headless().renderer().unwrap();
        let mut ctx = RenderCtx {
            renderer,
            target,
            xray: None,
        };
        state.niri.fill_xray_elements(ctx.r(), &output);
        ctx.xray = Some(&state.niri.output_state[&output].xray);

        let workspace = state.niri.layout.active_workspace().unwrap();
        let monitor = state.niri.layout.monitor_for_output(&output).unwrap();
        let (_, workspace_geo) = monitor
            .workspaces_with_render_geo()
            .find(|(ws, _)| ws.id() == workspace.id())
            .unwrap();
        let xray_pos = XrayPos::new(workspace_geo.loc, monitor.overview_zoom());
        let (tile, location, _) = workspace.tiles_with_render_positions().next().unwrap();
        let mut effects = Vec::new();
        tile.render(
            ctx,
            location,
            xray_pos.offset(location),
            true,
            &mut |elem| {
                if let TileRenderElement::BackgroundEffect(effect) = elem {
                    effects.push(match effect {
                        BackgroundEffectElement::FramebufferEffect(_) => "framebuffer",
                        BackgroundEffectElement::Xray(_) => "xray",
                        BackgroundEffectElement::ExtraDamage(_) => "damage",
                    });
                }
            },
        );
        state.niri.clear_xray_elements(&output);

        if expected {
            let required = if xray { "xray" } else { "framebuffer" };
            assert!(
                effects.contains(&required),
                "missing {required} background effect for {target:?}: {effects:?}"
            );
            if xray {
                assert!(effects.contains(&"damage"), "effects: {effects:?}");
            }
        } else {
            assert!(
                effects.is_empty(),
                "fullscreen backdrop should occlude effects for {target:?}: {effects:?}"
            );
        }
    }
}

fn size() -> Size<i32, Physical> {
    Size::from((256, 256))
}

fn border_element() -> BorderRenderElement {
    BorderRenderElement::new(
        Size::from((200., 200.)),
        Rectangle::new(Point::from((0., 0.)), Size::from((200., 200.))),
        GradientInterpolation::default(),
        Color::from_rgba8_unpremul(255, 0, 0, 255),
        Color::from_rgba8_unpremul(0, 0, 255, 255),
        0.5,
        Rectangle::new(Point::from((10., 10.)), Size::from((180., 180.))),
        4.,
        CornerRadius::from(8.),
        1.,
        1.,
    )
}

fn shadow_element() -> ShadowRenderElement {
    ShadowRenderElement::new(
        Size::from((200., 200.)),
        Rectangle::new(Point::from((0., 0.)), Size::from((200., 200.))),
        Color::from_rgba8_unpremul(0, 0, 0, 128),
        8.,
        CornerRadius::from(8.),
        1.,
        Rectangle::new(Point::from((10., 10.)), Size::from((180., 180.))),
        CornerRadius::from(4.),
        1.,
    )
}

/// A window's background effect: blurs whatever is already in the framebuffer, then applies
/// the postprocess (noise, saturation) and the rounded-corner clip.
fn framebuffer_effect_element() -> FramebufferEffectElement {
    let geometry = Rectangle::new(Point::from((20., 20.)), Size::from((200., 200.)));

    FramebufferEffect::new().render(
        None,
        RenderParams {
            geometry,
            subregion: None,
            clip: Some((geometry, CornerRadius::from(12.))),
            scale: 1.,
        },
        Some(BlurOptions {
            passes: 2,
            offset: 3.,
        }),
        0.05,
        1.5,
    )
}

/// A texture with something rendered into it, to feed the animation shaders.
///
/// The buffer is returned along with the texture because it owns it: dropping it while the
/// element still refers to the texture would recreate it on the next render.
struct Offscreen {
    _buffer: OffscreenBuffer,
    texture: AnimationTexture,
    geo: Rectangle<i32, Physical>,
}

fn offscreen<R: NiriCaptureRenderer>(renderer: &mut R) -> Offscreen
where
    R::Error: Send + Sync + 'static,
{
    let buffer = OffscreenBuffer::default();
    let color = SolidColorBuffer::new(Size::from((100., 100.)), [0.5, 0.2, 0.8, 1.]);
    let elem =
        SolidColorRenderElement::from_buffer(&color, Point::from((0., 0.)), 1., Kind::Unspecified);

    let (elem, _sync, _data) = buffer
        .render(renderer, Scale::from(1.), &[elem])
        .expect("error rendering the offscreen buffer");

    Offscreen {
        texture: elem.texture().clone(),
        geo: elem.geometry(Scale::from(1.)),
        _buffer: buffer,
    }
}

fn resize_element(prev: &Offscreen, next: &Offscreen) -> ResizeRenderElement {
    ResizeRenderElement::new(
        Rectangle::new(Point::from((0., 0.)), Size::from((100., 100.))),
        Scale::from(1.),
        (prev.texture.clone(), prev.geo),
        Size::from((100., 150.)),
        (next.texture.clone(), next.geo),
        Size::from((100., 100.)),
        0.5,
        0.5,
        CornerRadius::from(8.),
        true,
        1.,
    )
}

/// A config with every shader-backed decoration turned on.
fn effects_config() -> Config {
    let config = r##"
        layout {
            gaps 16
            focus-ring {
                width 4
                active-gradient from="#f00" to="#00f" angle=45 relative-to="workspace-view"
            }
            border {
                on
                width 4
                active-gradient from="#f0f" to="#0ff" angle=180 in="oklch longer hue"
            }
            shadow {
                on
                softness 30
                spread 5
                offset x=0 y=5
            }
            tab-indicator {
                width 4
                gap 4
                active-gradient from="#f00" to="#00f" angle=45
            }
        }

        window-rule {
            geometry-corner-radius 12
            clip-to-geometry true
            background-effect {
                blur true
                noise 0.05
                saturation 3
            }
        }

        animations {
            window-open {
                duration-ms 1000
                curve "linear"
            }
            window-close {
                duration-ms 1000
                curve "linear"
            }
            window-resize {
                duration-ms 1000
                curve "linear"
            }
        }
    "##;
    Config::parse_mem(config).unwrap()
}

/// Sets up a fixture with a renderer, the config's custom shaders, and one output.
///
/// Returns `None` (after reporting a skip) when the host has no renderer, same as
/// [`gpu::gles_renderer`].
fn set_up(config: Config) -> Option<Fixture> {
    gpu::init_logging();

    let resize = config.animations.window_resize.custom_shader.clone();
    let close = config.animations.window_close.custom_shader.clone();
    let open = config.animations.window_open.custom_shader.clone();

    let mut f = Fixture::with_config(config);
    if let Err(err) = f.niri_state().backend.headless().add_renderer() {
        gpu::skip("the headless backend's renderer", &err);
        return None;
    }

    // The headless backend doesn't do this itself, unlike the winit and TTY backends.
    let renderer = f.niri_state().backend.headless().renderer().unwrap();
    shaders::set_custom_resize_program(renderer, resize.as_deref());
    shaders::set_custom_close_program(renderer, close.as_deref());
    shaders::set_custom_open_program(renderer, open.as_deref());

    f.add_output(1, (800, 600));
    Some(f)
}

/// Maps a window with a real (textured) buffer attached, and puts the clock at zero.
///
/// The window is left in its opening animation; call [`settle`] for a static scene.
fn add_window(f: &mut Fixture) -> (ClientId, WlSurface) {
    let id = f.add_client();
    let window = f.client(id).create_window();
    let surface = window.surface.clone();
    window.commit();
    f.roundtrip(id);

    let window = f.client(id).window(&surface);
    let (w, h) = window.configures_received.last().unwrap().1.size;
    window.attach_new_shm_buffer(w as u16, h as u16);
    ack_configured_size(f, id, &surface);
    f.double_roundtrip(id);

    set_time(f, Duration::ZERO);

    (id, surface)
}

/// Acks the last configure and commits at the size it asked for.
///
/// The size has to follow, or the compositor sees no size change and skips the resize
/// animation that some of these tests are after.
fn ack_configured_size(f: &mut Fixture, id: ClientId, surface: &WlSurface) {
    let window = f.client(id).window(surface);
    let (w, h) = window.configures_received.last().unwrap().1.size;
    window.set_size(w as u16, h as u16);
    window.ack_last_and_commit();
}

/// Runs every animation to its end, leaving a settled scene.
fn settle(f: &mut Fixture) {
    f.niri_complete_animations();
}

/// Puts the animation clock at `time`, then advances the animations to it.
///
/// Same dance as in the animation tests: the clock is adjustable and keeps its own current
/// time, so it has to be reset to zero before the wanted time can be set.
fn set_time(f: &mut Fixture, time: Duration) {
    let niri = f.niri();

    let now = niri.clock.now();
    niri.clock.set_unadjusted(now);
    let _ = niri.clock.now();
    niri.clock.set_unadjusted(Duration::ZERO);
    niri.clock.set_rate(1.0);
    let _ = niri.clock.now();

    niri.clock.set_unadjusted(time);
    let _ = niri.clock.now();

    // Freeze so that the niri loop callback doesn't replace it with the monotonic time.
    niri.clock.set_rate(0.0);

    niri.advance_animations();
}

/// Renders everything the compositor would put on the output, in the given blend space.
fn render_scene(f: &mut Fixture, blend: Option<(f64, f64)>) -> gpu::Audit {
    let output = f.niri_output(1);

    // The compositor does this at the top of every redraw; the layout checks that render
    // elements were updated at the time it is now rendering at.
    f.niri().update_render_elements(Some(&output));

    let size = output.current_mode().unwrap().size;
    let state = f.niri_state();

    let elements = {
        let renderer = state.backend.headless().renderer().unwrap();
        blend::set_frame_blend(renderer, blend);

        let ctx = RenderCtx {
            renderer,
            target: RenderTarget::Output,
            xray: None,
        };
        state.niri.render_to_vec(ctx, &output, true)
    };

    let renderer = state.backend.headless().renderer().unwrap();
    let audit = gpu::render_offscreen_audited(renderer, size, 1., &elements).unwrap();

    blend::set_frame_blend(renderer, None);

    audit
}
