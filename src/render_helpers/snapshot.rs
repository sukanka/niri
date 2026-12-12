use std::cell::{OnceCell, RefCell};

use niri_config::BlockOutFrom;
use smithay::backend::renderer::element::{Element, Kind, RenderElement};
use smithay::backend::renderer::ErasedContextId;
use smithay::utils::{Logical, Physical, Point, Rectangle, Scale, Size, Transform};

use super::blend::{self, ContentColor};
use super::linear::HdrCapture;
use super::offscreen::{AnimationTexture, OffscreenBuffer};
use super::texture::{
    needs_portable_textures, TextureRenderElement, UniversalTextureRenderElement,
};
use super::ToRenderElement;
use crate::backend::tty_renderer::TtyOffscreen;
use crate::render_helpers::renderer::{Encoding, FrameColor, NiriCaptureRenderer, NiriRenderer};
use crate::render_helpers::texture::TextureBuffer;
use crate::render_helpers::{RenderCtx, RenderTarget};

/// Prebaked tiles may have no surviving elements. Lazy snapshots can always be
/// recomposed from their frozen, independently color-managed source buffers.
pub type SnapshotTexture = OnceCell<SnapshotCache>;

/// Unmapping happens outside the normal output render. Select its committed scene
/// space before preparing Xray and nested animations, then restore the caller's state.
pub(crate) struct UnmapRenderer<'a, R: NiriRenderer> {
    pub renderer: &'a mut R,
    previous: FrameColor,
}

impl<'a, R: NiriRenderer> UnmapRenderer<'a, R> {
    pub fn new(renderer: &'a mut R, hdr: Option<HdrCapture>) -> Option<Self> {
        let color = hdr.map_or_else(FrameColor::default, |hdr| {
            FrameColor::output(
                Some((hdr.reference_luminance, hdr.peak_luminance)),
                hdr.linear_blending,
            )
        });
        Self::with_color(renderer, color)
    }

    fn with_color(renderer: &'a mut R, color: FrameColor) -> Option<Self> {
        let previous = FrameColor::for_renderer(renderer);
        let guard = Self { renderer, previous };
        blend::set_color(guard.renderer, color).then_some(guard)
    }
}

impl<R: NiriRenderer> Drop for UnmapRenderer<'_, R> {
    fn drop(&mut self) {
        blend::set_color(self.renderer, self.previous);
    }
}

#[derive(Debug)]
pub struct BakedTexture {
    pub(crate) buffer: TextureBuffer<TtyOffscreen>,
    pub(crate) geo: Rectangle<i32, Physical>,
    color: FrameColor,
    portable_pq: Option<Box<(ErasedContextId, TextureBuffer<TtyOffscreen>)>>,
}

impl BakedTexture {
    /// Reuse the original migration backing across the whole closing animation.
    pub(crate) fn take(cell: SnapshotTexture) -> Option<Box<Self>> {
        match cell.into_inner()? {
            SnapshotCache::Baked(texture) => texture,
            SnapshotCache::Lazy(_) => None,
        }
    }

    fn make_portable<R: NiriCaptureRenderer>(&mut self, renderer: &mut R) -> anyhow::Result<()>
    where
        UniversalTextureRenderElement: RenderElement<R>,
    {
        if self.color.encoding != Encoding::Linear || !needs_portable_textures(renderer) {
            return self.buffer.make_portable(renderer);
        }

        // Some destination GPUs only accept UNORM uploads. Preserve values above 100 nits
        // by encoding the already composited scene once for migration. Keep the original
        // linear texture locally and read back only the portable version.
        let pq = FrameColor {
            encoding: Encoding::Pq,
            ..self.color
        };
        let source = renderer.context_id().map::<TtyOffscreen>().erased();
        let guard = UnmapRenderer::with_color(renderer, pq)
            .ok_or_else(|| anyhow::anyhow!("missing PQ encoder for closing snapshot"))?;
        let scale = self.buffer.texture_scale();
        let element = UniversalTextureRenderElement(TextureRenderElement::from_texture_buffer(
            self.buffer
                .clone()
                .with_content_color(self.color.for_draw(pq).unwrap()),
            Point::default(),
            1.,
            None,
            None,
            Kind::Unspecified,
        ));
        let (elem, _sync, _) =
            OffscreenBuffer::default().render(guard.renderer, scale, &[element])?;
        let mut buffer = TextureBuffer::from_texture(
            guard.renderer,
            elem.texture().texture.clone(),
            scale,
            Transform::Normal,
            Vec::new(),
        );
        buffer.make_portable(guard.renderer)?;
        self.portable_pq = Some(Box::new((source, buffer)));
        Ok(())
    }

    fn source(&self, renderer: &impl NiriRenderer) -> (&TextureBuffer<TtyOffscreen>, FrameColor) {
        if let Some((source, buffer)) = self.portable_pq.as_deref() {
            if *source != renderer.context_id().map::<TtyOffscreen>().erased() {
                return (
                    buffer,
                    FrameColor {
                        encoding: Encoding::Pq,
                        ..self.color
                    },
                );
            }
        }
        (&self.buffer, self.color)
    }

    pub(crate) fn animation_texture(
        &self,
        renderer: &mut impl NiriRenderer,
    ) -> anyhow::Result<AnimationTexture> {
        let (buffer, color) = self.source(renderer);
        Ok(AnimationTexture {
            texture: buffer.texture_for_renderer(renderer)?,
            color,
        })
    }

    pub(crate) fn for_draw(&self, renderer: &mut impl NiriRenderer) -> TextureBuffer<TtyOffscreen> {
        let (buffer, color) = self.source(renderer);
        match color.for_draw(FrameColor::for_renderer(renderer)) {
            Some(content) => buffer.clone().with_content_color(content),
            None => buffer.clone().for_copy(),
        }
    }
}

#[derive(Debug)]
pub enum SnapshotCache {
    Baked(Option<Box<BakedTexture>>),
    Lazy(Box<[RefCell<Option<RenderedSnapshot>>; RenderTarget::COUNT]>),
}

#[derive(Debug)]
pub struct RenderedSnapshot {
    context: ErasedContextId,
    scale: Scale<f64>,
    image: AnimationTexture,
    geo: Rectangle<i32, Physical>,
}

/// Caches frozen pixels before their source GPU can disappear (e.g. when unplugging an output).
pub fn baked_texture<R: NiriCaptureRenderer>(
    renderer: &mut R,
    scale: Scale<f64>,
    texture: Option<(AnimationTexture, Rectangle<i32, Physical>)>,
) -> SnapshotTexture
where
    UniversalTextureRenderElement: RenderElement<R>,
{
    OnceCell::from(SnapshotCache::Baked(texture.and_then(|(image, geo)| {
        let AnimationTexture { texture, color } = image;
        let buffer =
            TextureBuffer::from_texture(renderer, texture, scale, Transform::Normal, Vec::new());
        let mut baked = BakedTexture {
            buffer,
            geo,
            color,
            portable_pq: None,
        };
        if let Err(err) = baked.make_portable(renderer) {
            warn!("error preserving snapshot for another GPU: {err:#}");
            return None;
        }
        Some(Box::new(baked))
    })))
}

/// Snapshot of a render.
#[derive(Debug)]
pub struct RenderSnapshot<C, B> {
    /// Contents for a normal render.
    ///
    /// Relative to the geometry.
    pub contents: Vec<C>,

    /// Contents that are not blocked out, but the background is blocked out.
    ///
    /// If `None` then the background doesn't have any blocked-out surfaces, and normal `contents`
    /// can be used instead.
    pub contents_with_blocked_out_bg: Option<Vec<C>>,

    /// Blocked-out contents.
    ///
    /// Relative to the geometry.
    pub blocked_out_contents: Vec<B>,

    /// Where the contents were blocked out from at the time of the snapshot.
    pub block_out_from: Option<BlockOutFrom>,

    /// Visual size of the element at the point of the snapshot.
    pub size: Size<f64, Logical>,

    /// Contents rendered into a texture (lazily, unless prebaked).
    pub texture: SnapshotTexture,

    /// Contents with blocked-out bg rendered into a texture (lazily, unless prebaked).
    pub texture_with_blocked_out_bg: SnapshotTexture,

    /// Blocked-out contents rendered into a texture (lazily, unless prebaked).
    pub blocked_out_texture: SnapshotTexture,
}

fn bake<R, E>(
    cell: &SnapshotTexture,
    elements: impl FnOnce() -> (Vec<E>, bool),
    renderer: &mut R,
    target: RenderTarget,
    scale: Scale<f64>,
) -> Option<(AnimationTexture, Rectangle<i32, Physical>)>
where
    R: NiriCaptureRenderer,
    R::Error: Send + Sync + 'static,
    E: RenderElement<R>,
{
    let cache = match cell.get_or_init(|| SnapshotCache::Lazy(Box::default())) {
        SnapshotCache::Baked(texture) => {
            let baked = texture.as_deref()?;
            let image = baked
                .animation_texture(renderer)
                .map_err(|err| warn!("error importing snapshot on another GPU: {err:#}"))
                .ok()?;
            return Some((image, baked.geo));
        }
        SnapshotCache::Lazy(cache) => &cache[target as usize],
    };
    let context = renderer.context_id().erased();
    let mut cache = cache.borrow_mut();
    if let Some(cached) = cache.as_ref() {
        if cached.context == context
            && cached.scale == scale
            && FrameColor::for_renderer(renderer) == cached.image.color
        {
            return Some((cached.image.clone(), cached.geo));
        }
    }
    let _span = tracy_client::span!("RenderSnapshot::texture");
    let (elements, hdr) = elements();
    if elements.is_empty() {
        return None;
    }
    let (element, _sync, _) = OffscreenBuffer::default()
        .render_with_precision(renderer, scale, &elements, hdr)
        .map_err(|err| warn!("error rendering snapshot contents to texture: {err:?}"))
        .ok()?;
    let image = element.texture().clone();
    let geo = element.geometry(scale);
    // Reuse the portable source buffers on other GPUs. Avoid reading back a second,
    // already converted copy which could be inappropriate for a different target.
    *cache = Some(RenderedSnapshot {
        context,
        scale,
        image: image.clone(),
        geo,
    });
    Some((image, geo))
}

impl<C, B, EB> RenderSnapshot<C, B>
where
    C: ToRenderElement<RenderElement = UniversalTextureRenderElement>,
    B: ToRenderElement<RenderElement = EB>,
{
    fn bake_contents<R: NiriCaptureRenderer>(
        &self,
        renderer: &mut R,
        target: RenderTarget,
        scale: Scale<f64>,
        blocked_bg: bool,
    ) -> Option<(AnimationTexture, Rectangle<i32, Physical>)>
    where
        UniversalTextureRenderElement: RenderElement<R>,
    {
        let (cell, contents) = if blocked_bg {
            (
                &self.texture_with_blocked_out_bg,
                self.contents_with_blocked_out_bg.as_ref()?,
            )
        } else {
            (&self.texture, &self.contents)
        };
        bake(
            cell,
            || {
                let elements: Vec<_> = contents
                    .iter()
                    .map(|baked| {
                        baked.to_render_element(Point::from((0., 0.)), scale, 1., Kind::Unspecified)
                    })
                    .collect();
                let hdr = elements.iter().any(|element| {
                    element
                        .0
                        .buffer()
                        .content_color()
                        .is_some_and(|color| !matches!(color, ContentColor::Sdr { .. }))
                });
                (elements, hdr)
            },
            renderer,
            target,
            scale,
        )
    }
    /// Normal contents rendered to a texture.
    pub fn contents_texture<R>(
        &self,
        renderer: &mut R,
        scale: Scale<f64>,
    ) -> Option<(TtyOffscreen, Rectangle<i32, Physical>)>
    where
        R: NiriCaptureRenderer,
        R::Error: Send + Sync + 'static,
        UniversalTextureRenderElement: RenderElement<R>,
    {
        self.bake_contents(renderer, RenderTarget::Output, scale, false)
            .map(|(image, geo)| (image.texture, geo))
    }

    /// Contents with blocked-out bg rendered to a texture, if they differ from normal contents.
    pub fn contents_with_blocked_out_bg_texture<R>(
        &self,
        renderer: &mut R,
        scale: Scale<f64>,
    ) -> Option<(TtyOffscreen, Rectangle<i32, Physical>)>
    where
        R: NiriCaptureRenderer,
        R::Error: Send + Sync + 'static,
        UniversalTextureRenderElement: RenderElement<R>,
    {
        self.bake_contents(renderer, RenderTarget::ScreenCapture, scale, true)
            .map(|(image, geo)| (image.texture, geo))
    }

    /// Blocked-out contents rendered to a texture.
    pub fn blocked_out_texture<R>(
        &self,
        renderer: &mut R,
        scale: Scale<f64>,
    ) -> Option<(TtyOffscreen, Rectangle<i32, Physical>)>
    where
        R: NiriCaptureRenderer,
        R::Error: Send + Sync + 'static,
        EB: RenderElement<R>,
    {
        self.bake_blocked(renderer, RenderTarget::Screencast, scale)
            .map(|(image, geo)| (image.texture, geo))
    }

    fn bake_blocked<R: NiriCaptureRenderer>(
        &self,
        renderer: &mut R,
        target: RenderTarget,
        scale: Scale<f64>,
    ) -> Option<(AnimationTexture, Rectangle<i32, Physical>)>
    where
        EB: RenderElement<R>,
    {
        bake(
            &self.blocked_out_texture,
            || {
                let elements = self
                    .blocked_out_contents
                    .iter()
                    .map(|baked| {
                        baked.to_render_element(Point::from((0., 0.)), scale, 1., Kind::Unspecified)
                    })
                    .collect();
                (elements, false)
            },
            renderer,
            target,
            scale,
        )
    }

    pub fn texture<R>(
        &self,
        ctx: RenderCtx<R>,
        scale: Scale<f64>,
    ) -> Option<(AnimationTexture, Rectangle<i32, Physical>)>
    where
        R: NiriCaptureRenderer,
        R::Error: Send + Sync + 'static,
        UniversalTextureRenderElement: RenderElement<R>,
        EB: RenderElement<R>,
    {
        if ctx.target.should_block_out(self.block_out_from) {
            self.bake_blocked(ctx.renderer, ctx.target, scale)
        } else {
            let blocked_bg =
                ctx.target != RenderTarget::Output && self.contents_with_blocked_out_bg.is_some();
            self.bake_contents(ctx.renderer, ctx.target, scale, blocked_bg)
        }
    }
}

#[cfg(test)]
mod tests {
    use smithay::backend::allocator::Fourcc;
    use smithay::backend::renderer::Texture as _;
    use smithay::wayland::color::management::ImageDescription;

    use super::*;
    use crate::layout::LayoutElementRenderSnapshot;
    use crate::render_helpers::blend::{set_color, set_sdr_capture_blend};
    use crate::render_helpers::solid_color::SolidColorBuffer;
    use crate::render_helpers::texture::TextureRenderElement;
    use crate::render_helpers::{render_to_vec, BakedBuffer};
    use crate::tests::gpu;

    #[test]
    fn hdr_snapshot_separates_output_capture_and_blocked_variants() {
        let Some(mut renderer) = gpu::gles_renderer() else {
            return;
        };
        let buffer = TextureBuffer::from_memory(
            &mut renderer,
            &[128, 128, 128, 255],
            Fourcc::Abgr8888,
            (1, 1),
            false,
            1.,
            Transform::Normal,
            Vec::new(),
        )
        .unwrap()
        .with_content_color(ContentColor::from_description(Some(
            ImageDescription::WINDOWS_BT2100,
        )))
        .map_texture(TtyOffscreen::Gles);
        let snapshot = LayoutElementRenderSnapshot {
            contents: vec![BakedBuffer {
                buffer,
                location: Point::default(),
                src: None,
                dst: None,
            }],
            contents_with_blocked_out_bg: None,
            blocked_out_contents: vec![BakedBuffer {
                buffer: SolidColorBuffer::new((1., 1.), [0., 0., 0., 1.]),
                location: Point::default(),
                src: None,
                dst: None,
            }],
            block_out_from: Some(BlockOutFrom::Screencast),
            size: (1., 1.).into(),
            texture: OnceCell::new(),
            texture_with_blocked_out_bg: OnceCell::new(),
            blocked_out_texture: OnceCell::new(),
        };
        let hdr_format = crate::render_helpers::renderer::supported_hdr_format(&mut renderer);
        let mut render = |target, scale, linear| {
            if target == RenderTarget::Output {
                set_color(
                    &mut renderer,
                    FrameColor::output(Some((203., 1000.)), linear),
                );
            } else {
                set_sdr_capture_blend(&mut renderer, 203.);
            }
            let (image, _) = snapshot
                .texture(
                    RenderCtx {
                        renderer: &mut renderer,
                        target,
                        xray: None,
                    },
                    Scale::from(scale),
                )
                .unwrap();
            let texture = image.texture.into_gles().unwrap();
            // GLES need not support UNSIGNED_BYTE reads from a floating-point FBO.
            let raw = TextureBuffer::from_texture(
                &renderer,
                texture.clone(),
                1.,
                Transform::Normal,
                Vec::new(),
            )
            .for_copy();
            let copy = TextureRenderElement::from_texture_buffer(
                raw,
                (0., 0.),
                1.,
                None,
                None,
                Kind::Unspecified,
            );
            let red = render_to_vec(
                &mut renderer,
                (1, 1).into(),
                Scale::from(1.),
                Transform::Normal,
                Fourcc::Abgr8888,
                std::iter::once(copy),
            )
            .unwrap()[0];
            (texture, image.color, red)
        };
        let (output, color, red) = render(RenderTarget::Output, 1., false);
        assert!(color.hdr() && red.abs_diff(128) <= 1);
        assert_eq!(output.format(), Some(hdr_format));
        let linear = hdr_format == Fourcc::Abgr16161616f;
        let (cached, encoding, sample) = render(RenderTarget::Output, 1., linear);
        if linear {
            assert_ne!(encoding, color);
            assert_ne!(cached.tex_id(), output.tex_id());
            assert!(sample.abs_diff(240) <= 2, "linear sample {sample}");
        }
        let (_, capture, sdr) = render(RenderTarget::ScreenCapture, 1., false);
        assert!(!capture.hdr() && sdr > 150);
        let (blocked, _, black) = render(RenderTarget::Screencast, 1., false);
        assert_eq!(black, 0);
        assert_eq!(blocked.format(), Some(Fourcc::Abgr8888));
        assert_eq!(
            render(RenderTarget::Output, 1., linear).0.tex_id(),
            cached.tex_id()
        );
        assert_eq!(render(RenderTarget::Output, 2., false).0.width(), 2);
    }
}
