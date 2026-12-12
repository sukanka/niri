use std::cell::{Cell, RefCell};

use anyhow::Context as _;
use smithay::backend::allocator::Fourcc;
use smithay::backend::renderer::damage::OutputDamageTracker;
use smithay::backend::renderer::element::utils::{Relocate, RelocateRenderElement};
use smithay::backend::renderer::element::{
    Element, Id, Kind, RenderElement, RenderElementStates, UnderlyingStorage,
};
use smithay::backend::renderer::gles::{GlesError, GlesFrame, GlesRenderer};
use smithay::backend::renderer::sync::SyncPoint;
use smithay::backend::renderer::utils::{
    CommitCounter, DamageBag, DamageSet, DamageSnapshot, OpaqueRegions,
};
use smithay::backend::renderer::{
    Color32F, ContextId as SmithayContextId, Frame as _, Texture as _,
};
use smithay::utils::user_data::UserDataMap;
use smithay::utils::{Buffer, Logical, Physical, Point, Rectangle, Scale, Size, Transform};

use super::encompassing_geo;
use super::renderer::{
    create_intermediate, with_format_fallback, AsGlesFrame as _, FrameColor, HasOffscreen,
    NiriCaptureRenderer,
};
use super::texture::with_texture_color;
use crate::backend::tty::{TtyFrame, TtyRenderer, TtyRendererError};
use crate::backend::tty_renderer::TtyOffscreen;

/// Buffer for offscreen rendering.
#[derive(Debug)]
pub struct OffscreenBuffer {
    id: Id,

    /// The cached texture buffer.
    ///
    /// Lazily created when `render` is called. Recreated when necessary.
    inner: RefCell<Option<Inner>>,
    /// Keep commit numbers monotonic across target and blend-space changes.
    outer_damage: RefCell<DamageBag<i32, Buffer>>,
}

#[derive(Debug)]
struct Inner {
    /// The texture with offscreened contents.
    texture: TtyOffscreen,
    color: FrameColor,
    hdr_source: bool,
    /// Id of the renderer context that the texture comes from.
    renderer_context_id: smithay::backend::renderer::ErasedContextId,
    /// Scale of the texture.
    scale: Scale<f64>,
    /// Damage tracker for drawing to the texture.
    damage: OutputDamageTracker,
}

/// Pixels passed between the offscreen pass and an animation. The format alone
/// cannot distinguish SDR, HDR and an HDR pass that fell back to 8-bit storage.
#[derive(Debug, Clone)]
pub struct AnimationTexture {
    pub(super) texture: TtyOffscreen,
    pub(super) color: FrameColor,
}

impl std::ops::Deref for AnimationTexture {
    type Target = TtyOffscreen;

    fn deref(&self) -> &Self::Target {
        &self.texture
    }
}

impl From<TtyOffscreen> for AnimationTexture {
    fn from(texture: TtyOffscreen) -> Self {
        Self {
            texture,
            color: FrameColor::default(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct OffscreenRenderElement {
    id: Id,
    texture: AnimationTexture,
    renderer_context_id: smithay::backend::renderer::ErasedContextId,
    scale: Scale<f64>,
    damage: DamageSnapshot<i32, Buffer>,
    offset: Point<f64, Logical>,
    src_size: Size<i32, Buffer>,
    alpha: f32,
    kind: Kind,
}

#[derive(Debug)]
pub struct OffscreenData {
    /// Id of the offscreen element.
    pub id: Id,
    /// States for the render into the offscreen buffer.
    pub states: RenderElementStates,
}

/// OutputDamageTracker starts its own frame. Observe its color on the first visible
/// draw, before sampling clients. If the space changed, restart with a clean target
/// and full damage. No probe frame or readback is needed on stable or idle frames.
struct ObserveColor<'a, E> {
    element: E,
    pass: &'a PassColor,
}

struct PassColor {
    previous: Cell<Option<FrameColor>>,
    observed: Cell<Option<FrameColor>>,
    hdr_source: bool,
}

impl PassColor {
    fn accepts(&self, color: FrameColor) -> bool {
        // A fresh FP16 snapshot is suitable in either space. Only restart when
        // the allocation was too narrow or partial damage would mix encodings.
        self.previous
            .get()
            .map_or(self.hdr_source || !color.hdr, |old| color == old)
    }
}

impl<E: Element> Element for ObserveColor<'_, E> {
    fn id(&self) -> &Id {
        self.element.id()
    }
    fn current_commit(&self) -> CommitCounter {
        self.element.current_commit()
    }
    fn geometry(&self, scale: Scale<f64>) -> Rectangle<i32, Physical> {
        self.element.geometry(scale)
    }
    fn transform(&self) -> Transform {
        self.element.transform()
    }
    fn src(&self) -> Rectangle<f64, Buffer> {
        self.element.src()
    }
    fn damage_since(
        &self,
        scale: Scale<f64>,
        commit: Option<CommitCounter>,
    ) -> DamageSet<i32, Physical> {
        self.element.damage_since(scale, commit)
    }
    fn opaque_regions(&self, scale: Scale<f64>) -> OpaqueRegions<i32, Physical> {
        self.element.opaque_regions(scale)
    }
    fn alpha(&self) -> f32 {
        self.element.alpha()
    }
    fn kind(&self) -> Kind {
        self.element.kind()
    }
    fn is_framebuffer_effect(&self) -> bool {
        self.element.is_framebuffer_effect()
    }
}

impl<E> ObserveColor<'_, E> {
    fn matches<R: HasOffscreen>(&self, frame: &mut R::Frame<'_, '_>) -> bool {
        let color = self.pass.observed.get().unwrap_or_else(|| {
            let color = FrameColor::from_frame::<R>(frame);
            self.pass.observed.set(Some(color));
            color
        });
        self.pass.accepts(color)
    }
}

impl<R: HasOffscreen, E: RenderElement<R>> RenderElement<R> for ObserveColor<'_, E> {
    fn capture_framebuffer(
        &self,
        frame: &mut R::Frame<'_, '_>,
        src: Rectangle<f64, Buffer>,
        dst: Rectangle<i32, Physical>,
        cache: &UserDataMap,
    ) -> Result<(), R::Error> {
        if self.matches::<R>(frame) {
            self.element.capture_framebuffer(frame, src, dst, cache)?;
        }
        Ok(())
    }

    fn draw(
        &self,
        frame: &mut R::Frame<'_, '_>,
        src: Rectangle<f64, Buffer>,
        dst: Rectangle<i32, Physical>,
        damage: &[Rectangle<i32, Physical>],
        opaque_regions: &[Rectangle<i32, Physical>],
        cache: Option<&UserDataMap>,
    ) -> Result<(), R::Error> {
        if self.matches::<R>(frame) {
            self.element
                .draw(frame, src, dst, damage, opaque_regions, cache)?;
        }
        Ok(())
    }
}

impl OffscreenBuffer {
    pub fn render<R: NiriCaptureRenderer>(
        &self,
        renderer: &mut R,
        scale: Scale<f64>,
        elements: &[impl RenderElement<R>],
    ) -> anyhow::Result<(OffscreenRenderElement, SyncPoint, OffscreenData)>
    where
        R::Error: Send + Sync + 'static,
    {
        self.render_with_precision(renderer, scale, elements, false)
    }

    pub(super) fn render_with_precision<R: NiriCaptureRenderer>(
        &self,
        renderer: &mut R,
        scale: Scale<f64>,
        elements: &[impl RenderElement<R>],
        hdr_source: bool,
    ) -> anyhow::Result<(OffscreenRenderElement, SyncPoint, OffscreenData)> {
        let _span = tracy_client::span!("OffscreenBuffer::render");

        let geo = encompassing_geo(scale, elements.iter());
        let mut inner = self.inner.borrow_mut();
        let known = FrameColor::for_renderer(renderer);
        let pass = PassColor {
            previous: Cell::new(known.or_else(|| inner.as_ref().map(|i| i.color))),
            observed: Cell::new(None),
            hdr_source,
        };
        let elements = Vec::from_iter(elements.iter().map(|ele| ObserveColor {
            element: RelocateRenderElement::from_element(
                ele,
                geo.loc.upscale(-1),
                Relocate::Relative,
            ),
            pass: &pass,
        }));

        // Guard against empty elements producing a zero size.
        let mut src_size = geo.size;
        if src_size.w == 0 || src_size.h == 0 {
            src_size = Size::new(1, 1);
        }

        let src_size = src_size.to_logical(1).to_buffer(1, Transform::Normal);
        let offset = geo.loc.to_f64().to_logical(scale);

        // Check if we need to create or recreate the texture.
        let size_string;
        let mut reason = "";
        if let Some(Inner {
            texture,
            renderer_context_id,
            hdr_source: prev_hdr_source,
            color,
            ..
        }) = inner.as_mut()
        {
            let old_size = texture.size();
            if old_size.w < src_size.w || old_size.h < src_size.h {
                size_string = format!(
                    "size increased from {} × {} to {} × {}",
                    old_size.w, old_size.h, src_size.w, src_size.h
                );
                reason = &size_string;

                *inner = None;
            } else if *prev_hdr_source != hdr_source || known.is_some_and(|c| c != *color) {
                reason = "content precision or blend space changed";
                *inner = None;
            } else if !texture.is_unique_reference() {
                reason = "not unique";

                *inner = None;
            } else if *renderer_context_id != SmithayContextId::erased(&renderer.context_id()) {
                reason = "renderer id changed";

                *inner = None;
            }
        } else {
            reason = "first render";
        }

        loop {
            let slot = &mut *inner;
            let inner = if let Some(inner) = slot.as_mut() {
                inner
            } else {
                trace!("creating new texture: {reason}");
                let span = tracy_client::span!("creating offscreen buffer");
                span.emit_text(reason);

                let preferred = if hdr_source {
                    Fourcc::Abgr16161616f
                } else {
                    pass.previous.get().unwrap_or_default().format()
                };
                let texture = with_format_fallback(preferred, |format| {
                    create_intermediate(renderer, format, src_size)
                })
                .context("error creating texture")?;
                let texture = R::wrap_offscreen(texture);

                let buffer_size = src_size.to_logical(1, Transform::Normal).to_physical(1);
                let damage = OutputDamageTracker::new(buffer_size, scale, Transform::Normal);

                self.outer_damage.borrow_mut().reset();
                slot.insert(Inner {
                    texture,
                    color: pass.previous.get().unwrap_or_default(),
                    hdr_source,
                    renderer_context_id: SmithayContextId::erased(&renderer.context_id()),
                    scale,
                    damage,
                })
            };

            // When leaving the old texture as is, its size might be bigger than src_size.
            let texture_size = inner.texture.size();
            let buffer_size = texture_size.to_logical(1, Transform::Normal).to_physical(1);

            // Recreate the damage tracker if the scale changes. We already recreate it for buffer
            // size changes, and transform is always Normal.
            if inner.scale != scale {
                inner.scale = scale;

                trace!("recreating damage tracker due to scale change");
                inner.damage = OutputDamageTracker::new(buffer_size, scale, Transform::Normal);
                self.outer_damage.borrow_mut().reset();
            }

            let res = {
                let texture = R::unwrap_offscreen(&mut inner.texture)
                    .context("offscreen texture renderer mismatch")?;
                let mut target = renderer.bind(texture)?;
                inner
                    .damage
                    .render_output(renderer, &mut target, 1, &elements, Color32F::TRANSPARENT)
                    .context("error rendering")?
            };

            if let Some(color) = pass.observed.get() {
                if !pass.accepts(color) {
                    pass.previous.set(Some(color));
                    reason = "blend space changed";
                    *slot = None;
                    continue;
                }
                inner.color = color;
            }

            // Add the resulting damage to the outer tracker.
            if let Some(damage) = res.damage {
                // OutputDamageTracker gives us Physical coordinate space, but it's actually the
                // Buffer space because we were rendering to a texture.
                let size = buffer_size.to_logical(1);
                let damage = damage
                    .iter()
                    .map(|rect| rect.to_logical(1).to_buffer(1, Transform::Normal, &size));
                self.outer_damage.borrow_mut().add(damage);
            }

            let elem = OffscreenRenderElement {
                id: self.id.clone(),
                texture: AnimationTexture {
                    texture: inner.texture.clone(),
                    color: inner.color,
                },
                renderer_context_id: inner.renderer_context_id.clone(),
                scale,
                damage: self.outer_damage.borrow().snapshot(),
                offset,
                src_size,
                alpha: 1.,
                kind: Kind::Unspecified,
            };

            let data = OffscreenData {
                id: self.id.clone(),
                states: res.states,
            };

            return Ok((elem, res.sync, data));
        }
    }
}

impl Default for OffscreenBuffer {
    fn default() -> Self {
        OffscreenBuffer {
            inner: RefCell::new(None),
            outer_damage: RefCell::default(),
            id: Id::new(),
        }
    }
}

impl OffscreenRenderElement {
    pub fn texture(&self) -> &AnimationTexture {
        &self.texture
    }

    pub fn offset(&self) -> Point<f64, Logical> {
        self.offset
    }

    pub fn with_alpha(mut self, alpha: f32) -> Self {
        self.alpha = alpha;
        self
    }

    pub fn with_offset(mut self, offset: Point<f64, Logical>) -> Self {
        self.offset = offset;
        self
    }

    pub fn logical_size(&self) -> Size<f64, Logical> {
        self.src_size
            .to_f64()
            .to_logical(self.scale, Transform::Normal)
    }

    fn damage_since(&self, commit: Option<CommitCounter>) -> DamageSet<i32, Buffer> {
        self.damage
            .damage_since(commit)
            .unwrap_or_else(|| DamageSet::from_slice(&[Rectangle::from_size(self.texture.size())]))
    }
}

impl OffscreenRenderElement {
    fn draw_gles(
        &self,
        frame: &mut GlesFrame<'_, '_>,
        src: Rectangle<f64, Buffer>,
        dest: Rectangle<i32, Physical>,
        damage: &[Rectangle<i32, Physical>],
        opaque_regions: &[Rectangle<i32, Physical>],
    ) -> Result<(), GlesError> {
        let TtyOffscreen::Gles(texture) = &*self.texture else {
            return Ok(());
        };
        let content = self.texture.color.for_draw(FrameColor::gles(frame));
        with_texture_color::<GlesRenderer, _>(frame, content, |frame| {
            frame.render_texture_from_to(
                texture,
                src,
                dest,
                damage,
                opaque_regions,
                Transform::Normal,
                self.alpha,
                None,
                &[],
            )
        })
    }
}

impl Element for OffscreenRenderElement {
    fn id(&self) -> &Id {
        &self.id
    }

    fn current_commit(&self) -> CommitCounter {
        self.damage.current_commit()
    }

    fn geometry(&self, scale: Scale<f64>) -> Rectangle<i32, Physical> {
        let logical_geo = Rectangle::new(self.offset, self.logical_size());
        logical_geo.to_physical_precise_round(scale)
    }

    fn transform(&self) -> Transform {
        Transform::Normal
    }

    fn src(&self) -> Rectangle<f64, Buffer> {
        Rectangle::from_size(self.src_size).to_f64()
    }

    fn damage_since(
        &self,
        scale: Scale<f64>,
        commit: Option<CommitCounter>,
    ) -> DamageSet<i32, Physical> {
        let texture_size = self.texture.size().to_f64();
        let src = self.src();

        self.damage_since(commit)
            .into_iter()
            .filter_map(|region| {
                let mut region = region.to_f64().intersection(src)?;

                region.loc -= src.loc;
                region = region.upscale(texture_size / src.size);

                let logical = region.to_logical(self.scale, Transform::Normal, &src.size);
                Some(logical.to_physical_precise_up(scale))
            })
            .collect()
    }

    fn opaque_regions(&self, _scale: Scale<f64>) -> OpaqueRegions<i32, Physical> {
        OpaqueRegions::default()
    }

    fn alpha(&self) -> f32 {
        self.alpha
    }

    fn kind(&self) -> Kind {
        self.kind
    }
}

impl RenderElement<GlesRenderer> for OffscreenRenderElement {
    fn draw(
        &self,
        frame: &mut GlesFrame<'_, '_>,
        src: Rectangle<f64, Buffer>,
        dest: Rectangle<i32, Physical>,
        damage: &[Rectangle<i32, Physical>],
        opaque_regions: &[Rectangle<i32, Physical>],
        _cache: Option<&UserDataMap>,
    ) -> Result<(), GlesError> {
        if SmithayContextId::erased(&frame.context_id()) != self.renderer_context_id {
            warn!("trying to render texture from different renderer");
            return Ok(());
        }
        self.draw_gles(frame, src, dest, damage, opaque_regions)
    }

    fn underlying_storage(&self, _renderer: &mut GlesRenderer) -> Option<UnderlyingStorage<'_>> {
        // If scanout for things other than Wayland buffers is implemented, this will need to take
        // the target GPU into account.
        None
    }
}

impl<'render> RenderElement<TtyRenderer<'render>> for OffscreenRenderElement {
    fn draw(
        &self,
        frame: &mut TtyFrame<'_, '_, '_>,
        src: Rectangle<f64, Buffer>,
        dst: Rectangle<i32, Physical>,
        damage: &[Rectangle<i32, Physical>],
        opaque_regions: &[Rectangle<i32, Physical>],
        cache: Option<&UserDataMap>,
    ) -> Result<(), TtyRendererError<'render>> {
        {
            use smithay::backend::renderer::Frame as _;
            if SmithayContextId::erased(&frame.context_id()) != self.renderer_context_id {
                warn!("trying to render texture from different renderer");
                return Ok(());
            }
        }

        if let (TtyFrame::Vulkan(multi), TtyOffscreen::Vulkan(texture)) =
            (&mut *frame, &*self.texture)
        {
            let vk_frame: &mut smithay::backend::renderer::vulkan::VulkanFrame<'_, '_> =
                multi.as_mut();
            let content = self.texture.color.for_draw(FrameColor::vulkan(vk_frame));
            return with_texture_color::<smithay::backend::renderer::vulkan::VulkanRenderer, _>(
                vk_frame,
                content,
                |frame| {
                    frame.render_texture_from_to(
                        texture,
                        src,
                        dst,
                        damage,
                        opaque_regions,
                        Transform::Normal,
                        self.alpha,
                    )
                },
            )
            .map_err(|err| {
                TtyRendererError::Vulkan(smithay::backend::renderer::multigpu::Error::Render(err))
            });
        }

        let Some(gles_frame) = frame.as_gles_frame() else {
            return Ok(());
        };
        let _ = cache;
        self.draw_gles(gles_frame, src, dst, damage, opaque_regions)
            .map_err(Into::into)
    }

    fn underlying_storage(
        &self,
        _renderer: &mut TtyRenderer<'render>,
    ) -> Option<UnderlyingStorage<'_>> {
        // If scanout for things other than Wayland buffers is implemented, this will need to take
        // the target GPU into account.
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render_helpers::blend::set_frame_blend;
    use crate::render_helpers::render_to_vec;
    use crate::render_helpers::solid_color::{SolidColorBuffer, SolidColorRenderElement};
    use crate::tests::gpu;

    #[test]
    fn offscreen_reuse_preserves_encoding_and_damage() {
        let Some(mut renderer) = gpu::gles_renderer() else {
            return;
        };
        let scale = Scale::from(1.);
        let buffer = OffscreenBuffer::default();
        let hdr_format = crate::render_helpers::renderer::supported_hdr_format(&mut renderer);
        let mut prev_commit = None;
        for blend in [None, Some((203., 800.)), Some((400., 800.)), None] {
            set_frame_blend(&mut renderer, blend);
            let solid = SolidColorBuffer::new((4., 4.), [0.2, 0.4, 0.8, 1.]);
            let elements = [SolidColorRenderElement::from_buffer(
                &solid,
                (0., 0.),
                1.,
                Kind::Unspecified,
            )];
            let expected = render_to_vec(
                &mut renderer,
                (4, 4).into(),
                scale,
                Transform::Normal,
                Fourcc::Abgr8888,
                elements.iter(),
            )
            .unwrap();
            let (first, _, _) = buffer.render(&mut renderer, scale, &elements).unwrap();
            assert_eq!(first.texture.color.hdr, blend.is_some());
            let expected_format = if blend.is_some() {
                hdr_format
            } else {
                Fourcc::Abgr8888
            };
            assert_eq!(first.texture.format(), Some(expected_format));
            assert_ne!(prev_commit, Some(first.current_commit()));
            prev_commit = Some(first.current_commit());
            let id = first.texture.texture.clone().into_gles().unwrap().tex_id();
            let actual = render_to_vec(
                &mut renderer,
                (4, 4).into(),
                scale,
                Transform::Normal,
                Fourcc::Abgr8888,
                std::iter::once(first),
            )
            .unwrap();
            assert!(
                actual
                    .iter()
                    .zip(&expected)
                    .all(|(a, b)| a.abs_diff(*b) <= 1),
                "{blend:?}: {actual:?}"
            );
            let (cached, _, _) = buffer.render(&mut renderer, scale, &elements).unwrap();
            assert_eq!(Some(cached.current_commit()), prev_commit);
            assert_eq!(cached.texture.texture.into_gles().unwrap().tex_id(), id);
        }
    }
}
