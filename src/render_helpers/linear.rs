//! Per-output HDR composition. Keep the original scene in the DRM damage tracker,
//! including framebuffer effects and the presentation states of individual surfaces.

use anyhow::{ensure, Context as _};
use smithay::backend::allocator::Fourcc;
use smithay::backend::renderer::damage::{Error, OutputDamageTracker, RenderOutputResult};
use smithay::backend::renderer::element::RenderElement;
use smithay::backend::renderer::gles::GlesTexProgram;
use smithay::backend::renderer::multigpu::MultiTexture;
use smithay::backend::renderer::vulkan::ColorBlendParams;
use smithay::backend::renderer::{Color32F, DebugFlags, ErasedContextId, Frame, Texture};
use smithay::utils::{Physical, Rectangle, Size, Transform};
use smithay::wayland::color::management::{Chromaticities, Primaries};

use super::blend::{self, FrameBlendState};
use super::colorimetry;
use super::renderer::{create_intermediate, Encoding, FrameColor, NativeFrame, NiriRenderer};
use super::shaders::Shaders;
use crate::backend::tty_renderer::TtyOffscreen;

#[cfg(test)]
pub(crate) mod tests;

pub(crate) type TtyComposition = OutputComposition<TtyOffscreen, MultiTexture>;

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct HdrCapture {
    pub reference_luminance: f64,
    pub peak_luminance: f64,
    pub linear_blending: bool,
    pub target_primaries: Option<Chromaticities>,
}

#[derive(Debug)]
pub(crate) struct OutputComposition<T, S> {
    color: FrameColor,
    dither_10bit: bool,
    invalidate: bool,
    // Keep a failed allocation keyed by context and size too. Retry on a mode,
    // renderer or configuration change instead of allocating every repaint.
    key: Option<(ErasedContextId, Size<i32, Physical>)>,
    linear: Option<LinearTarget<T, S>>,
}

#[derive(Debug)]
struct LinearTarget<T, S> {
    texture: T,
    sample: S,
    gles_program: Option<GlesTexProgram>,
    target_primaries: Option<Chromaticities>,
    encode: ColorBlendParams,
}

impl<T, S> Default for OutputComposition<T, S> {
    fn default() -> Self {
        Self {
            color: FrameColor::default(),
            dither_10bit: false,
            invalidate: false,
            key: None,
            linear: None,
        }
    }
}

impl<T: Texture, S: Texture + 'static> OutputComposition<T, S> {
    pub fn linear(&self) -> bool {
        self.linear.is_some()
    }

    pub fn target_primaries(&self) -> Option<Chromaticities> {
        self.linear.as_ref()?.target_primaries
    }

    #[cfg(feature = "xdp-gnome-screencast")]
    pub fn effective_hdr(&self, hdr: HdrCapture) -> HdrCapture {
        HdrCapture {
            linear_blending: self.linear(),
            target_primaries: self.target_primaries(),
            ..hdr
        }
    }

    /// Set before `prepare` for a 10-bit scanout buffer. Captures leave this off.
    pub fn set_dither_10bit(&mut self, enabled: bool) {
        self.dither_10bit = enabled;
    }

    /// Select the space before building the scene, since animation snapshots and
    /// background effects can already render here. Return whether to invalidate age.
    pub fn prepare<R: NiriRenderer<Offscreen = T, NiriTextureId = S>>(
        &mut self,
        renderer: &mut R,
        size: Size<i32, Physical>,
        blend: Option<(f64, f64)>,
        requested: bool,
        target_primaries: Option<Chromaticities>,
    ) -> bool {
        let key = (requested && blend.is_some()).then(|| (renderer.context_id().erased(), size));
        let mut changed = self.key != key;
        if changed {
            self.key = key;
            self.linear = None;
            if self.key.is_some() {
                match LinearTarget::new(renderer, size) {
                    Ok(target) => self.linear = Some(target),
                    Err(err) => {
                        warn!("linear HDR blending unavailable, using PQ blending: {err:#}")
                    }
                }
            }
        }
        let color = FrameColor::output(blend, self.linear());
        let previous = self.target_primaries();
        if let Some(linear) = &mut self.linear {
            let mode = if self.dither_10bit { 2. } else { 1. };
            changed |= linear.encode.encode_pq != mode;
            linear.encode.encode_pq = mode;
            linear.set_target(target_primaries, color.max_luminance);
        }
        let changed = changed || self.color != color || previous != self.target_primaries();
        self.invalidate |= changed;
        self.color = color;
        blend::set_color(renderer, color);
        changed
    }

    pub fn render<'d, R: NiriRenderer<Offscreen = T, NiriTextureId = S>>(
        &mut self,
        tracker: &'d mut OutputDamageTracker,
        renderer: &mut R,
        target: &mut R::Framebuffer<'_>,
        age: usize,
        elements: &[impl RenderElement<R>],
        clear: Color32F,
    ) -> Result<RenderOutputResult<'d>, Error<R::Error>> {
        // A capture while building the scene may have installed other defaults.
        if !blend::set_color(renderer, self.color) {
            return Err(Error::Rendering(R::missing_color_shader()));
        }
        // Age zero repaints the buffer but does not invalidate cached backdrop
        // captures. A transfer-function change also needs fresh effect contents.
        if std::mem::take(&mut self.invalidate) {
            *tracker = OutputDamageTracker::from_mode_source(tracker.mode().clone());
        }
        let Some(linear) = &mut self.linear else {
            return tracker.render_output(renderer, target, age, elements, clear);
        };
        let result = linear.render(tracker, renderer, target, age, elements, clear);
        if result.is_err() {
            // The temporary image may be incomplete. Never submit it, and let the
            // next frame rebuild its scene in PQ with fresh swapchain contents.
            self.linear = None;
            self.color.encoding = Encoding::Pq;
            self.invalidate = true;
            warn!("linear HDR composition failed, falling back to PQ blending");
        }
        result
    }

    /// Build snapshots and draw in the same space. If the linear pass itself fails,
    /// rebuild the scene once in PQ before returning any pixels to the caller.
    pub fn capture<R: NiriRenderer<Offscreen = T, NiriTextureId = S>, V>(
        &mut self,
        renderer: &mut R,
        size: Size<i32, Physical>,
        hdr: HdrCapture,
        mut draw: impl FnMut(&mut R, &mut Self) -> V,
    ) -> V {
        // Even a 10-bit capture must not bake in the display's dither pattern.
        let dither_10bit = std::mem::take(&mut self.dither_10bit);
        let blend = Some((hdr.reference_luminance, hdr.peak_luminance));
        self.prepare(
            renderer,
            size,
            blend,
            hdr.linear_blending,
            hdr.target_primaries,
        );
        let linear = self.linear();
        let mut result = draw(renderer, self);
        if linear && !self.linear() {
            self.prepare(renderer, size, blend, hdr.linear_blending, None);
            result = draw(renderer, self);
        }
        self.finish(renderer);
        self.dither_10bit = dither_10bit;
        result
    }

    pub fn finish(&self, renderer: &mut impl NiriRenderer) {
        blend::set_color(renderer, FrameColor::default());
    }
}

impl<T: Texture, S: Texture> LinearTarget<T, S> {
    // The display matrix belongs only to the final encode. Snapshots and effects
    // still sample the unmodified linear BT.2020 scene.
    fn set_target(&mut self, primaries: Option<Chromaticities>, peak: f32) {
        if self.target_primaries != primaries {
            let bt2020 = Chromaticities::from_named(Primaries::Bt2020);
            let matrix = primaries.and_then(|p| colorimetry::gamut_matrix(&bt2020, &p));
            self.target_primaries = matrix.and(primaries);
            self.encode.use_gamut = if matrix.is_some() { 1. } else { 0. };
            self.encode.gamut = matrix.map(colorimetry::column_major).unwrap_or_default();
        }
        self.encode.tm_out_scale = if self.target_primaries.is_some() {
            peak / 10000.
        } else {
            0.
        };
    }

    fn new<R: NiriRenderer<Offscreen = T, NiriTextureId = S>>(
        renderer: &mut R,
        size: Size<i32, Physical>,
    ) -> anyhow::Result<Self> {
        let gles_program = if renderer.as_gles_renderer().is_some() {
            Some(
                Shaders::get(renderer)
                    .and_then(|s| s.texture_hdr.clone())
                    .context("missing PQ shader")?,
            )
        } else {
            None
        };
        let size = size.to_logical(1).to_buffer(1, Transform::Normal);
        let texture = create_intermediate(renderer, Fourcc::Abgr16161616f, size)?;
        ensure!(
            texture.format() == Some(Fourcc::Abgr16161616f),
            "expected RGBA16F"
        );
        let sample = renderer
            .sample_offscreen(&texture)
            .context("cannot sample linear target")?;
        Ok(Self {
            texture,
            sample,
            gles_program,
            target_primaries: None,
            encode: ColorBlendParams {
                encode_pq: 1.,
                ..Default::default()
            },
        })
    }

    fn render<'d, R: NiriRenderer<Offscreen = T, NiriTextureId = S>>(
        &mut self,
        tracker: &'d mut OutputDamageTracker,
        renderer: &mut R,
        target: &mut R::Framebuffer<'_>,
        age: usize,
        elements: &[impl RenderElement<R>],
        clear: Color32F,
    ) -> Result<RenderOutputResult<'d>, Error<R::Error>> {
        let (size, _, transform): (Size<i32, Physical>, _, Transform) =
            tracker.mode().try_into()?;
        let mut scene = renderer.bind(&mut self.texture).map_err(Error::Rendering)?;
        let mut result = tracker.render_output(renderer, &mut scene, age, elements, clear)?;
        // Release the GLES write lock before sampling the same texture.
        drop(scene);
        if let Some(damage) = result.damage {
            let flags = renderer.debug_flags();
            renderer.set_debug_flags(DebugFlags::empty());
            let encoded = (|| {
                let mut frame = renderer.render(target, size, transform.invert())?;
                frame.wait(&result.sync)?;
                let params = self.encode;
                match R::native_frame(&mut frame) {
                    NativeFrame::Gles(gles) => gles.override_default_tex_program(
                        self.gles_program.clone().expect("validated GLES encoder"),
                        FrameBlendState::uniforms_for_params(params).into(),
                    ),
                    NativeFrame::Vulkan(vk) => vk.set_color_params_override(Some(params)),
                }
                // The scene already has the output transform. Undo it on the source
                // so damage stays in output coordinates throughout both passes.
                let dst = Rectangle::from_size(frame.output_size());
                frame.render_texture_from_to(
                    &self.sample,
                    Rectangle::from_size(self.texture.size().to_f64()),
                    dst,
                    damage,
                    &[dst],
                    transform,
                    1.,
                )?;
                frame.finish()
            })();
            renderer.set_debug_flags(flags);
            result.sync = encoded.map_err(Error::Rendering)?;
        }
        Ok(result)
    }
}
