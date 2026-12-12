use std::any::Any;
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::os::unix::fs::FileExt;

use anyhow::{ensure, Context as _};
use smithay::backend::allocator::dmabuf::Dmabuf;
use smithay::backend::allocator::{Buffer as _, Fourcc};
use smithay::backend::renderer::damage::OutputDamageTracker;
use smithay::backend::renderer::element::{Kind, RenderElement};
use smithay::backend::renderer::sync::SyncPoint;
use smithay::backend::renderer::{Color32F, ContextId, ErasedContextId, Texture};
use smithay::utils::{Physical, Scale, Size, Transform};

use super::{allocate_shmbuf, CastFormat, HdrFormat, ShmLayout, Shmbuf};
use crate::backend::tty_renderer::TtyOffscreen;
use crate::render_helpers::blend::set_sdr_capture_blend;
use crate::render_helpers::linear::{HdrCapture, OutputComposition};
use crate::render_helpers::renderer::NiriCaptureRenderer;
use crate::render_helpers::solid_color::{SolidColorBuffer, SolidColorRenderElement};
use crate::render_helpers::{copy_framebuffer, create_texture};

// A successful allocation alone does not establish 10-bit readback support. Test the
// same render, download and SHM path with two adjacent PQ codes before advertising HDR.
pub(in crate::screencasting) fn test_hdr_readback<R: NiriCaptureRenderer>(
    renderer: &mut R,
    size: Size<i32, Physical>,
) -> anyhow::Result<()> {
    ShmLayout::new((size.w.try_into()?, size.h.try_into()?).into())?;
    let texture = create_texture(renderer, size, Fourcc::Abgr2101010)?;
    ensure!(
        texture.format() == Some(Fourcc::Abgr2101010)
            && texture.size() == size.to_logical(1).to_buffer(1, Transform::Normal),
        "unsupported HDR target"
    );
    drop(texture);
    let mut cache = RenderCache::default();
    let size = (2, 1).into();
    let hdr = HdrCapture {
        reference_luminance: 203.,
        peak_luminance: 500.,
        linear_blending: false,
        target_primaries: None,
    };
    let buffer = allocate_shmbuf((2, 1).into())?;
    let elements = [1., 0.996]
        .into_iter()
        .enumerate()
        .map(|(x, gray)| {
            let solid = SolidColorBuffer::new((1., 1.), [gray, gray, gray, 1.]);
            SolidColorRenderElement::from_buffer(&solid, (x as f64, 0.), 1., Kind::Unspecified)
        })
        .collect::<Vec<_>>();
    cache.render_hdr_probe(renderer, size, hdr, HdrFormat::Xbgr210, &buffer, |_| {
        &elements
    })?;
    let mut bytes = [0; 8];
    File::from(buffer.fd).read_exact_at(&mut bytes, 0)?;
    for (pixel, code) in bytes.chunks_exact(4).zip([594, 593]) {
        let word = u32::from_le_bytes(pixel.try_into().unwrap());
        for shift in [0, 10, 20] {
            ensure!((word >> shift) & 1023 == code, "unexpected PQ readback");
        }
    }
    Ok(())
}

#[derive(Debug, PartialEq)]
struct Parameters {
    context: ErasedContextId,
    size: Size<i32, Physical>,
    scale: Scale<f64>,
    reference_luminance: f64,
    // The final gamut can change without any scene damage, even at the same peak.
    hdr: Option<(HdrFormat, HdrCapture)>,
}

#[derive(Debug)]
struct ShmFrame {
    texture: TtyOffscreen,
    format: Fourcc,
    damage: OutputDamageTracker,
    /// SHM buffers which already contain the current image, including for cursor-only frames.
    copied: HashSet<i64>,
}

/// Damage belongs to the actual destination buffer, independently of the tracker used to
/// decide whether to dequeue a frame. Polling under backpressure cannot consume this damage.
#[derive(Debug, Default)]
pub(super) struct RenderCache {
    parameters: Option<Parameters>,
    dmabufs: HashMap<i64, OutputDamageTracker>,
    // Share one offscreen texture across SHM buffers, instead of retaining a full image per slot.
    shm: Option<ShmFrame>,
    // Casts outlive the renderer borrow. Keep the typed FP16 target with its damage history.
    composition: Option<Box<dyn Any>>,
}

impl RenderCache {
    pub(super) fn take_composition<R: NiriCaptureRenderer>(
        &mut self,
    ) -> Box<OutputComposition<R::Offscreen, R::NiriTextureId>> {
        self.composition
            .take()
            .and_then(|c| c.downcast().ok())
            .unwrap_or_default()
    }

    pub(super) fn restore_composition<R: NiriCaptureRenderer>(
        &mut self,
        composition: Box<OutputComposition<R::Offscreen, R::NiriTextureId>>,
    ) {
        if self.parameters.as_ref().is_some_and(|p| p.hdr.is_some()) {
            self.composition = Some(composition);
        }
    }

    pub(super) fn is_prepared_for(&self, format: CastFormat) -> bool {
        let Some(params) = &self.parameters else {
            return false;
        };
        match format {
            CastFormat::Hdr(layout) => params.hdr.is_some_and(|(f, ..)| f == layout),
            _ => params.hdr.is_none(),
        }
    }

    pub(super) fn prepare<R: NiriCaptureRenderer>(
        &mut self,
        renderer: &R,
        size: Size<i32, Physical>,
        scale: Scale<f64>,
        reference_luminance: f64,
        hdr: Option<(HdrFormat, HdrCapture)>,
    ) -> bool {
        let parameters = Parameters {
            context: ContextId::erased(&renderer.context_id()),
            size,
            scale,
            reference_luminance,
            hdr,
        };
        if self.parameters.as_ref() == Some(&parameters) {
            return false;
        }
        *self = Self {
            parameters: Some(parameters),
            ..Self::default()
        };
        true
    }

    // Exercise the same scene preparation, damage and readback without a live PipeWire stream.
    fn render_hdr_probe<R, E, Scene>(
        &mut self,
        renderer: &mut R,
        size: Size<i32, Physical>,
        hdr: HdrCapture,
        format: HdrFormat,
        buffer: &Shmbuf,
        mut build: impl FnMut(&mut R) -> Scene,
    ) -> anyhow::Result<bool>
    where
        R: NiriCaptureRenderer,
        E: RenderElement<R>,
        Scene: AsRef<[E]>,
    {
        let mut composition = self.take_composition::<R>();
        let result = composition.capture(renderer, size, hdr, |renderer, composition| {
            let elements = build(renderer);
            let params = Some((format, composition.effective_hdr(hdr)));
            let changed = self.prepare(renderer, size, 1.0.into(), hdr.reference_luminance, params);
            self.render_shm(
                renderer,
                1,
                buffer,
                Fourcc::Abgr2101010,
                elements.as_ref(),
                Some(composition),
            )?;
            Ok(changed)
        });
        self.restore_composition::<R>(composition);
        result
    }

    pub(super) fn remove_buffer(&mut self, fd: i64) {
        self.dmabufs.remove(&fd);
        if let Some(shm) = &mut self.shm {
            shm.copied.remove(&fd);
        }
    }

    pub(super) fn render_dmabuf<R: NiriCaptureRenderer>(
        &mut self,
        renderer: &mut R,
        fd: i64,
        mut dmabuf: Dmabuf,
        elements: &[impl RenderElement<R>],
    ) -> anyhow::Result<SyncPoint> {
        let _span = tracy_client::span!("RenderCache::render_dmabuf");
        let params = self.parameters.as_ref().unwrap();
        ensure!(params.hdr.is_none(), "HDR requires SHM");
        let size = params.size;
        ensure!(
            dmabuf.width() == size.w as u32 && dmabuf.height() == size.h as u32,
            "invalid capture buffer size"
        );
        let mut target = renderer.bind(&mut dmabuf).context("error binding dmabuf")?;
        self.render_dmabuf_target(renderer, fd, &mut target, elements)
    }

    fn render_dmabuf_target<R: NiriCaptureRenderer>(
        &mut self,
        renderer: &mut R,
        fd: i64,
        target: &mut R::Framebuffer<'_>,
        elements: &[impl RenderElement<R>],
    ) -> anyhow::Result<SyncPoint> {
        let params = self.parameters.as_ref().unwrap();
        set_sdr_capture_blend(renderer, params.reference_luminance);
        let damage = self.dmabufs.entry(fd).or_insert_with(|| {
            OutputDamageTracker::new(params.size, params.scale, Transform::Normal)
        });
        let result = (|| {
            let result = damage
                .render_output(renderer, target, 1, elements, Color32F::TRANSPARENT)
                .context("error rendering to dmabuf")?;
            Ok(result.sync)
        })();
        if result.is_err() {
            self.dmabufs.remove(&fd);
        }
        result
    }

    pub(super) fn render_shm<R: NiriCaptureRenderer>(
        &mut self,
        renderer: &mut R,
        fd: i64,
        buffer: &Shmbuf,
        fourcc: Fourcc,
        elements: &[impl RenderElement<R>],
        composition: Option<&mut OutputComposition<R::Offscreen, R::NiriTextureId>>,
    ) -> anyhow::Result<()> {
        let _span = tracy_client::span!("RenderCache::render_shm");
        let params = self.parameters.as_ref().context("capture format changed")?;
        ensure!(
            params
                .hdr
                .map(|(_, hdr)| (hdr.linear_blending, hdr.target_primaries))
                == composition
                    .as_ref()
                    .map(|c| (c.linear(), c.target_primaries())),
            "capture blend space changed"
        );
        let layout = ShmLayout::new((params.size.w.try_into()?, params.size.h.try_into()?).into())?;
        ensure!(buffer.layout == layout, "invalid capture buffer layout");
        let expected_size = layout.size_usize();
        let texture_size = params.size.to_logical(1).to_buffer(1, Transform::Normal);

        // Return the cache only on success: a failed draw or readback must retry with full damage.
        let mut shm = match self.shm.take().filter(|shm| shm.format == fourcc) {
            Some(shm) => shm,
            None => ShmFrame {
                texture: R::wrap_offscreen(create_texture(renderer, params.size, fourcc)?),
                format: fourcc,
                damage: OutputDamageTracker::new(params.size, params.scale, Transform::Normal),
                copied: HashSet::new(),
            },
        };
        {
            if params.hdr.is_some() {
                ensure!(
                    fourcc == Fourcc::Abgr2101010
                        && shm.texture.format() == Some(fourcc)
                        && shm.texture.size() == texture_size,
                    "expected full-size ABGR2101010 texture"
                );
            }
            let texture =
                R::unwrap_offscreen(&mut shm.texture).context("wrong capture renderer")?;
            let mut target = renderer
                .bind(texture)
                .context("error binding capture texture")?;
            let result = if let Some(composition) = composition {
                composition.render(
                    &mut shm.damage,
                    renderer,
                    &mut target,
                    1,
                    elements,
                    Color32F::BLACK,
                )
            } else {
                set_sdr_capture_blend(renderer, params.reference_luminance);
                shm.damage
                    .render_output(renderer, &mut target, 1, elements, Color32F::TRANSPARENT)
            }
            .context("error rendering capture texture")?;
            if result.damage.is_some() {
                shm.copied.clear();
            }
            if !shm.copied.contains(&fd) {
                let mapping = copy_framebuffer(renderer, &target, fourcc)?;
                drop(target);
                if params.hdr.is_some() {
                    ensure!(
                        Texture::format(&mapping) == Some(fourcc) && mapping.size() == texture_size,
                        "expected full-size ABGR2101010 readback"
                    );
                }
                let bytes = renderer
                    .map_texture(&mapping)
                    .context("error mapping capture texture")?;
                ensure!(
                    bytes.len() >= expected_size,
                    "short capture texture mapping"
                );
                if params.hdr.is_some() {
                    ensure!(bytes.len() == expected_size, "padded HDR readback");
                    if let Some(gles) = renderer.as_gles_renderer() {
                        let error = gles.with_context(|gl| unsafe { gl.GetError() })?;
                        ensure!(
                            error == smithay::backend::renderer::gles::ffi::NO_ERROR,
                            "GLES error reading HDR frame: {error:#x}"
                        );
                    }
                }
                buffer.mapping.copy_frame(
                    &bytes[..expected_size],
                    params.hdr.map(|(format, ..)| format),
                );
                shm.copied.insert(fd);
            }
        }
        self.shm = Some(shm);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::slice;

    use smithay::backend::renderer::element::Element as _;

    use super::*;
    use crate::render_helpers::linear::tests::{
        check_gamut_pixels, check_half_pq, dv_target, gamut_patches, half_pq,
    };
    use crate::tests::gpu;

    fn pixels(buffer: &Shmbuf) -> Vec<u8> {
        let mut bytes = vec![0; buffer.layout.size_usize()];
        File::from(buffer.fd.try_clone().unwrap())
            .read_exact_at(&mut bytes, 0)
            .unwrap();
        bytes
    }

    fn texture_id(cache: &RenderCache) -> String {
        match &cache.shm.as_ref().unwrap().texture {
            TtyOffscreen::Gles(texture) => format!("{:?}", texture.tex_id()),
            TtyOffscreen::Vulkan(texture) => format!("{:?}", texture.image()),
            _ => unreachable!(),
        }
    }

    fn shm_buffer_rotation<R: NiriCaptureRenderer>(renderer: &mut R) {
        let mut cache = RenderCache::default();
        let size = (2, 1).into();
        assert!(cache.prepare(renderer, size, 1.0.into(), 203., None));
        let a = allocate_shmbuf((2, 1).into()).unwrap();
        let b = allocate_shmbuf((2, 1).into()).unwrap();
        let mut solid = SolidColorBuffer::new((1., 1.), [1., 0., 0., 1.]);
        let red = [SolidColorRenderElement::from_buffer(
            &solid,
            (0., 0.),
            1.,
            Kind::Unspecified,
        )];
        cache
            .render_shm(renderer, 1, &a, Fourcc::Argb8888, &red, None)
            .unwrap();
        let initial_texture = texture_id(&cache);
        let red_pixels = [0, 0, 255, 255, 0, 0, 0, 0];
        assert_eq!(pixels(&a), red_pixels);
        cache
            .render_shm(renderer, 2, &b, Fourcc::Argb8888, &red, None)
            .unwrap();
        assert_eq!(pixels(&b), red_pixels);

        // No scene change: a cursor metadata frame can reuse either slot's complete image.
        assert!(!cache.prepare(renderer, size, 1.0.into(), 203., None));
        cache
            .render_shm(renderer, 1, &a, Fourcc::Argb8888, &red, None)
            .unwrap();
        assert_eq!(pixels(&a), red_pixels);
        assert_eq!(texture_id(&cache), initial_texture);

        // Only one pixel changes. A slot not yet returned by the consumer stays intact;
        // when it returns it must receive the latest contents, even after intervening frames.
        solid.set_color([0., 1., 0., 1.]);
        let green = [SolidColorRenderElement::from_buffer(
            &solid,
            (0., 0.),
            1.,
            Kind::Unspecified,
        )];
        cache
            .render_shm(renderer, 1, &a, Fourcc::Argb8888, &green, None)
            .unwrap();
        let green_pixels = [0, 255, 0, 255, 0, 0, 0, 0];
        assert_eq!(pixels(&a), green_pixels);
        assert_eq!(pixels(&b), red_pixels);
        cache
            .render_shm(renderer, 2, &b, Fourcc::Argb8888, &green, None)
            .unwrap();
        assert_eq!(pixels(&b), green_pixels);
        assert_eq!(texture_id(&cache), initial_texture);

        // Removing a PipeWire buffer invalidates its contents even if the fd is reused.
        cache.remove_buffer(2);
        b.mapping.clear();
        cache
            .render_shm(renderer, 2, &b, Fourcc::Argb8888, &green, None)
            .unwrap();
        assert_eq!(pixels(&b), green_pixels);

        assert!(cache.prepare(renderer, size, 1.0.into(), 250., None));
        assert!(cache.shm.is_none(), "color changes need a fresh full frame");
        cache
            .render_shm(
                renderer,
                1,
                &a,
                Fourcc::Argb8888,
                &[] as &[SolidColorRenderElement],
                None,
            )
            .unwrap();
        assert_eq!(
            pixels(&a),
            [0; 8],
            "a removed window must not leave stale pixels"
        );
    }

    fn dmabuf_target_rotation<R: NiriCaptureRenderer>(renderer: &mut R) {
        let mut cache = RenderCache::default();
        cache.prepare(renderer, (2, 1).into(), 1.0.into(), 203., None);
        // Offscreen targets exercise the same per-buffer damage path without requiring a
        // particular GBM device or DMA-BUF modifier to be available to this renderer.
        let mut a = create_texture(renderer, (2, 1).into(), Fourcc::Abgr8888).unwrap();
        let mut b = create_texture(renderer, (2, 1).into(), Fourcc::Abgr8888).unwrap();
        let mut solid = SolidColorBuffer::new((1., 1.), [1., 0., 0., 1.]);
        for (fd, color) in [
            (1, [1., 0., 0., 1.]),
            (2, [1., 0., 0., 1.]),
            (1, [0., 1., 0., 1.]),
            (2, [0., 1., 0., 1.]),
        ] {
            let texture = if fd == 1 { &mut a } else { &mut b };
            solid.set_color(color);
            let element =
                SolidColorRenderElement::from_buffer(&solid, (0., 0.), 1., Kind::Unspecified);
            let mut target = renderer.bind(texture).unwrap();
            let _sync = cache
                .render_dmabuf_target(renderer, fd, &mut target, &[element])
                .unwrap();
            let mapping = copy_framebuffer(renderer, &target, Fourcc::Abgr8888).unwrap();
            let expected = [
                (color[0] * 255.) as u8,
                (color[1] * 255.) as u8,
                0,
                255,
                0,
                0,
                0,
                0,
            ];
            assert_eq!(renderer.map_texture(&mapping).unwrap(), expected);
        }
        for (fd, texture) in [(1, &mut a), (2, &mut b)] {
            let mut target = renderer.bind(texture).unwrap();
            let _sync = cache
                .render_dmabuf_target(renderer, fd, &mut target, &[] as &[SolidColorRenderElement])
                .unwrap();
            let mapping = copy_framebuffer(renderer, &target, Fourcc::Abgr8888).unwrap();
            assert_eq!(renderer.map_texture(&mapping).unwrap(), [0; 8]);
        }
    }

    fn hdr_shm_capture<R: NiriCaptureRenderer>(renderer: &mut R) {
        let size = (1, 4).into();
        test_hdr_readback(renderer, size).unwrap();
        let mut cache = RenderCache::default();
        let buffer = allocate_shmbuf((1, 4).into()).unwrap();
        let scale = Scale::from(1.);
        let elements: Vec<_> = [1., 0.996, 0.992, 0.]
            .into_iter()
            .enumerate()
            .map(|(i, gray)| {
                let solid = SolidColorBuffer::new((1., 1.), [gray, gray, gray, 1.]);
                SolidColorRenderElement::from_buffer(&solid, (0., i as f64), 1., Kind::Unspecified)
            })
            .collect();
        let hdr = HdrCapture {
            reference_luminance: 203.,
            peak_luminance: 800.,
            linear_blending: false,
            target_primaries: None,
        };
        for format in HdrFormat::ALL {
            assert!(cache
                .render_hdr_probe(renderer, size, hdr, format, &buffer, |_| &elements)
                .unwrap());
            assert!(cache.is_prepared_for(CastFormat::Hdr(format)));
            assert!(!cache.is_prepared_for(CastFormat::Bgrx));
            let shift = if matches!(format, HdrFormat::Rgbx102 | HdrFormat::Bgrx102) {
                2
            } else {
                0
            };
            let codes: Vec<_> = pixels(&buffer)
                .chunks_exact(4)
                .map(|p| (u32::from_le_bytes(p.try_into().unwrap()) >> shift) & 1023)
                .collect();
            assert_eq!(codes, [594, 593, 592, 0]);
            assert!(!cache.prepare(renderer, size, scale, 203., Some((format, hdr))));
        }
        let pixel = half_pq(renderer);
        for (linear_blending, changed) in
            [(false, true), (true, true), (true, false), (false, true)]
        {
            let hdr = HdrCapture {
                peak_luminance: 1000.,
                linear_blending,
                ..hdr
            };
            let actual = cache
                .render_hdr_probe(renderer, size, hdr, HdrFormat::Xbgr210, &buffer, |_| {
                    slice::from_ref(&pixel)
                })
                .unwrap();
            assert_eq!(actual, changed);
            let word = u32::from_le_bytes(pixels(&buffer)[..4].try_into().unwrap());
            check_half_pq("PipeWire SHM", word & 1023, linear_blending);
        }
        // Reuse one slot with no scene damage, changing only the final target.
        let patches = [gamut_patches(renderer)];
        let patch_size = patches[0].geometry(scale).size;
        let slot = allocate_shmbuf((patch_size.w as u32, 1).into()).unwrap();
        for (limited, changed) in [(false, true), (true, true), (true, false), (false, true)] {
            let blend = HdrCapture {
                linear_blending: true,
                target_primaries: limited.then(dv_target),
                ..hdr
            };
            let actual = cache
                .render_hdr_probe(
                    renderer,
                    patch_size,
                    blend,
                    HdrFormat::Xbgr210,
                    &slot,
                    |_| &patches,
                )
                .unwrap();
            assert_eq!(actual, changed);
            check_gamut_pixels(bytemuck::cast_slice(&pixels(&slot)), limited);
        }
        let check_sdr = |renderer: &mut R| {
            let sdr = crate::render_helpers::render_to_vec(
                renderer,
                size,
                scale,
                Transform::Normal,
                Fourcc::Abgr8888,
                elements.iter().rev(),
            )
            .unwrap();
            assert_eq!(&sdr[..4], &[255; 4]);
            sdr
        };
        let sdr = check_sdr(renderer);
        let wrong_stride = allocate_shmbuf((2, 2).into()).unwrap();
        let hdr = HdrCapture {
            linear_blending: true,
            ..hdr
        };
        assert!(cache
            .render_hdr_probe(
                renderer,
                size,
                hdr,
                HdrFormat::Xrgb210,
                &wrong_stride,
                |_| &elements
            )
            .is_err());
        assert_eq!(
            check_sdr(renderer),
            sdr,
            "HDR state leaked after a failed capture"
        );
        assert!(cache.shm.is_none());
        assert!(!cache.is_prepared_for(CastFormat::Hdr(HdrFormat::Xbgr210)));
        // A format callback may retire the HDR stream while its target is in use.
        let old = cache.take_composition::<R>();
        assert!(old.linear());
        assert!(cache.prepare(renderer, size, scale, 203., None));
        cache.restore_composition::<R>(old);
        assert!(cache.composition.is_none());
        cache
            .render_shm(renderer, 1, &buffer, Fourcc::Argb8888, &elements, None)
            .unwrap();
        assert_eq!(pixels(&buffer), sdr);
        gpu::check_gl_error(renderer).unwrap();
    }

    #[test]
    fn hdr_window_content_and_screencast_privacy() {
        use smithay::reexports::wayland_protocols::ext::session_lock::v1::server::ext_session_lock_v1::ExtSessionLockV1;
        use smithay::reexports::wayland_server::backend::ObjectId;
        use smithay::reexports::wayland_server::protocol::wl_shm;
        use smithay::reexports::wayland_server::Resource as _;
        use wayland_client::protocol::wl_shm::Format;

        use crate::backend::OutputColorState;
        use crate::niri::LockState;
        use crate::tests::Fixture;

        let config = niri_config::Config::parse_mem(
            r#"
            hotkey-overlay { skip-at-startup; }
            window-rule {
                match title="private"
                block-out-from "screencast"
            }"#,
        )
        .unwrap();
        let mut f = Fixture::with_config(config);
        if let Err(err) = f.niri_state().backend.headless().add_renderer() {
            gpu::skip("the headless backend's renderer", &err);
            return;
        }
        f.niri()
            .shm_state
            .update_formats([wl_shm::Format::Abgr2101010]);
        f.add_output(1, (160, 120));
        let output = f.niri_output(1);
        OutputColorState::set_committed(
            &output,
            f.niri().output_description_for_blend(&output, true),
        );
        let id = f.add_client();
        let window = f.client(id).create_window();
        let surface = window.surface.clone();
        window.set_fullscreen(None);
        window.commit();
        f.roundtrip(id);
        f.client(id).create_and_attach_bt2100_description(&surface);
        let window = f.client(id).window(&surface);
        let abgr = 777_u32 | (700 << 10) | (635 << 20) | (3 << 30);
        window.attach_shm_pixels(1, 1, Format::Abgr2101010, &abgr.to_le_bytes());
        window.set_size(160, 120);
        window.ack_last_and_commit();
        f.double_roundtrip(id);
        f.niri_complete_animations();

        let mut cache = RenderCache::default();
        let buffer = allocate_shmbuf((160, 120).into()).unwrap();
        let mut center = |f: &mut Fixture, linear_blending| {
            let state = f.niri_state();
            state.niri.update_render_elements(Some(&output));
            let renderer = state.backend.headless().renderer().unwrap();
            let size = (160, 120).into();
            let hdr = HdrCapture {
                reference_luminance: 203.,
                peak_luminance: 500.,
                linear_blending,
                target_primaries: None,
            };
            cache
                .render_hdr_probe(
                    renderer,
                    size,
                    hdr,
                    HdrFormat::Rgbx102,
                    &buffer,
                    |renderer| {
                        let mut elements = Vec::new();
                        state
                            .niri
                            .append_cast_output(renderer, &output, &mut elements);
                        elements
                    },
                )
                .unwrap();
            let offset = (60 * 160 + 80) * 4;
            u32::from_le_bytes(pixels(&buffer)[offset..offset + 4].try_into().unwrap()) >> 2
        };
        assert_eq!(center(&mut f, false), (777 << 20) | (700 << 10) | 635);
        let live = center(&mut f, true);
        assert_ne!(live, 0);
        let lock = ExtSessionLockV1::from_id(&f.niri().display_handle, ObjectId::null()).unwrap();
        f.niri()
            .output_state
            .get_mut(&output)
            .unwrap()
            .lock_color_buffer
            .set_color([1.; 4]);
        // A transition holds a copy of the unlocked desktop above the live scene.
        let state = f.niri_state();
        state
            .niri
            .do_screen_transition(&mut state.backend, Some(1000));
        state.niri.lock_state = LockState::Locked(lock);
        let locked = center(&mut f, true);
        for shift in [0, 10, 20] {
            assert!(
                (593..=595).contains(&((locked >> shift) & 1023)),
                "lock background"
            );
        }
        f.niri()
            .output_state
            .get_mut(&output)
            .unwrap()
            .lock_color_buffer
            .set_color(Color32F::BLACK);
        assert_eq!(center(&mut f, true), 0, "transition over lock background");
        let niri = f.niri();
        let now = niri.clock.now_unadjusted();
        niri.clock
            .set_unadjusted(now + std::time::Duration::from_secs(2));
        niri.advance_animations();
        niri.lock_state = LockState::Unlocked;
        assert_eq!(center(&mut f, true), live);
        f.client(id).window(&surface).set_title("private");
        f.double_roundtrip(id);
        f.niri_complete_animations();
        assert_eq!(center(&mut f, true), 0);
        assert_eq!(center(&mut f, false), 0);
    }

    #[test]
    fn hdr_shm_gles() {
        if let Some(mut renderer) = gpu::gles_renderer() {
            hdr_shm_capture(&mut renderer);
        }
    }

    #[test]
    fn hdr_shm_vulkan() {
        if let Some(mut renderer) = gpu::vulkan_renderer() {
            hdr_shm_capture(&mut renderer);
        }
    }

    #[test]
    fn shm_capture_rotation_gles() {
        if let Some(mut renderer) = gpu::gles_renderer() {
            shm_buffer_rotation(&mut renderer);
        }
    }

    #[test]
    fn shm_capture_rotation_vulkan() {
        if let Some(mut renderer) = gpu::vulkan_renderer() {
            shm_buffer_rotation(&mut renderer);
        }
    }

    #[test]
    fn dmabuf_damage_rotation_gles() {
        if let Some(mut renderer) = gpu::gles_renderer() {
            dmabuf_target_rotation(&mut renderer);
        }
    }

    #[test]
    fn dmabuf_damage_rotation_vulkan() {
        if let Some(mut renderer) = gpu::vulkan_renderer() {
            dmabuf_target_rotation(&mut renderer);
        }
    }
}
