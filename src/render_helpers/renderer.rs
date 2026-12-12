use smithay::backend::allocator::dmabuf::Dmabuf;
use smithay::backend::allocator::Fourcc;
use smithay::backend::renderer::gles::{GlesFrame, GlesRenderer, GlesTexture};
use smithay::backend::renderer::vulkan::VulkanFrame;
use smithay::backend::renderer::{
    Bind, ExportMem, ImportAll, ImportMem, Offscreen, Renderer, Texture,
};
use smithay::utils::{Buffer, Size};

use super::blend::{ContentColor, ContentGamut, FrameBlendState, HdrPeak};
use crate::backend::tty::{TtyFrame, TtyRenderer};
use crate::backend::tty_renderer::TtyOffscreen;

/// Trait with our main renderer requirements to save on the typing.
pub trait NiriRenderer:
    ImportAll
    + ImportMem
    + ExportMem
    + Bind<Dmabuf>
    + Renderer<TextureId = Self::NiriTextureId, Error = Self::NiriError>
    + AsGlesRenderer
    + AsVulkanRenderer
    + HasOffscreen
    + Offscreen<<Self as HasOffscreen>::Offscreen>
    + Bind<<Self as HasOffscreen>::Offscreen>
    + crate::render_helpers::blend::CaptureBlend
{
    // Associated types to work around the instability of associated type bounds.
    type NiriTextureId: Texture + Clone + Send + 'static;
    type NiriError: std::error::Error + Send + Sync + 'static;
}

impl<R> NiriRenderer for R
where
    R: ImportAll
        + ImportMem
        + ExportMem
        + Bind<Dmabuf>
        + AsGlesRenderer
        + AsVulkanRenderer
        + HasOffscreen
        + Offscreen<<R as HasOffscreen>::Offscreen>
        + Bind<<R as HasOffscreen>::Offscreen>
        + crate::render_helpers::blend::CaptureBlend,
    R::TextureId: Texture + Clone + Send + 'static,
    R::Error: std::error::Error + Send + Sync + 'static,
{
    type NiriTextureId = R::TextureId;
    type NiriError = R::Error;
}

/// Trait for getting the underlying `GlesRenderer`, if any.
///
/// Returns `None` for the Vulkan renderer; GLES-specific functionality (custom shaders,
/// offscreen effects) degrades gracefully in that case.
pub trait AsGlesRenderer {
    fn as_gles_renderer(&mut self) -> Option<&mut GlesRenderer>;
}

impl AsGlesRenderer for GlesRenderer {
    fn as_gles_renderer(&mut self) -> Option<&mut GlesRenderer> {
        Some(self)
    }
}

impl AsGlesRenderer for TtyRenderer<'_> {
    fn as_gles_renderer(&mut self) -> Option<&mut GlesRenderer> {
        match self {
            TtyRenderer::Gles(renderer) => Some(renderer.as_mut()),
            TtyRenderer::Vulkan(_) => None,
        }
    }
}

impl AsGlesRenderer for smithay::backend::renderer::vulkan::VulkanRenderer {
    fn as_gles_renderer(&mut self) -> Option<&mut GlesRenderer> {
        None
    }
}

/// Trait for getting the underlying `GlesFrame`, if any.
pub trait AsGlesFrame<'frame, 'buffer>
where
    Self: 'frame,
{
    fn as_gles_frame(&mut self) -> Option<&mut GlesFrame<'frame, 'buffer>>;
}

impl<'frame, 'buffer> AsGlesFrame<'frame, 'buffer> for GlesFrame<'frame, 'buffer> {
    fn as_gles_frame(&mut self) -> Option<&mut GlesFrame<'frame, 'buffer>> {
        Some(self)
    }
}

impl<'frame, 'buffer> AsGlesFrame<'frame, 'buffer> for TtyFrame<'_, 'frame, 'buffer> {
    fn as_gles_frame(&mut self) -> Option<&mut GlesFrame<'frame, 'buffer>> {
        match self {
            TtyFrame::Gles(frame) => Some(frame.as_mut()),
            TtyFrame::Vulkan(_) => None,
        }
    }
}

/// Trait for getting the underlying `VulkanRenderer`, if any.
pub trait AsVulkanRenderer {
    fn as_vulkan_renderer(
        &mut self,
    ) -> Option<&mut smithay::backend::renderer::vulkan::VulkanRenderer>;
}

impl AsVulkanRenderer for GlesRenderer {
    fn as_vulkan_renderer(
        &mut self,
    ) -> Option<&mut smithay::backend::renderer::vulkan::VulkanRenderer> {
        None
    }
}

impl AsVulkanRenderer for TtyRenderer<'_> {
    fn as_vulkan_renderer(
        &mut self,
    ) -> Option<&mut smithay::backend::renderer::vulkan::VulkanRenderer> {
        match self {
            TtyRenderer::Gles(_) => None,
            TtyRenderer::Vulkan(renderer) => Some(renderer.as_mut()),
        }
    }
}

impl AsVulkanRenderer for smithay::backend::renderer::vulkan::VulkanRenderer {
    fn as_vulkan_renderer(
        &mut self,
    ) -> Option<&mut smithay::backend::renderer::vulkan::VulkanRenderer> {
        Some(self)
    }
}

/// Access to draw overrides without bypassing the outer MultiFrame's texture handling.
pub enum NativeFrame<'a, 'frame, 'buffer> {
    Gles(&'a mut GlesFrame<'frame, 'buffer>),
    Vulkan(&'a mut VulkanFrame<'frame, 'buffer>),
}

/// The offscreen render target texture type of a renderer.
pub trait HasOffscreen: Renderer {
    type Offscreen: Texture + Clone + Send + 'static;

    fn native_frame<'a, 'f, 'b>(frame: &'a mut Self::Frame<'f, 'b>) -> NativeFrame<'a, 'f, 'b>
    where
        Self: 'f,
        'b: 'f;

    /// Wraps the renderer's offscreen texture into the renderer-agnostic enum.
    fn wrap_offscreen(texture: Self::Offscreen) -> TtyOffscreen;
    /// Unwraps the renderer-agnostic enum back into this renderer's texture type.
    fn unwrap_offscreen(texture: &mut TtyOffscreen) -> Option<&mut Self::Offscreen>;
    /// Wraps the renderer's surface texture into the renderer-agnostic enum.
    fn wrap_texture(texture: Self::TextureId) -> TtyOffscreen;
}

impl HasOffscreen for GlesRenderer {
    type Offscreen = GlesTexture;

    fn native_frame<'a, 'f, 'b>(frame: &'a mut Self::Frame<'f, 'b>) -> NativeFrame<'a, 'f, 'b>
    where
        Self: 'f,
        'b: 'f,
    {
        NativeFrame::Gles(frame)
    }

    fn wrap_offscreen(texture: GlesTexture) -> TtyOffscreen {
        TtyOffscreen::Gles(texture)
    }

    fn unwrap_offscreen(texture: &mut TtyOffscreen) -> Option<&mut GlesTexture> {
        match texture {
            TtyOffscreen::Gles(texture) => Some(texture),
            _ => None,
        }
    }

    fn wrap_texture(texture: GlesTexture) -> TtyOffscreen {
        TtyOffscreen::Gles(texture)
    }
}

impl HasOffscreen for TtyRenderer<'_> {
    type Offscreen = crate::backend::tty_renderer::TtyOffscreen;

    fn native_frame<'a, 'f, 'b>(frame: &'a mut Self::Frame<'f, 'b>) -> NativeFrame<'a, 'f, 'b>
    where
        Self: 'f,
        'b: 'f,
    {
        match frame {
            TtyFrame::Gles(multi) => NativeFrame::Gles(multi.as_mut()),
            TtyFrame::Vulkan(multi) => NativeFrame::Vulkan(multi.as_mut()),
        }
    }

    fn wrap_offscreen(texture: TtyOffscreen) -> TtyOffscreen {
        texture
    }

    fn unwrap_offscreen(texture: &mut TtyOffscreen) -> Option<&mut TtyOffscreen> {
        Some(texture)
    }

    fn wrap_texture(texture: Self::TextureId) -> TtyOffscreen {
        TtyOffscreen::Multi(texture)
    }
}

impl HasOffscreen for smithay::backend::renderer::vulkan::VulkanRenderer {
    type Offscreen = smithay::backend::renderer::vulkan::VulkanTexture;

    fn native_frame<'a, 'f, 'b>(frame: &'a mut Self::Frame<'f, 'b>) -> NativeFrame<'a, 'f, 'b>
    where
        Self: 'f,
        'b: 'f,
    {
        NativeFrame::Vulkan(frame)
    }

    fn wrap_offscreen(texture: Self::Offscreen) -> TtyOffscreen {
        TtyOffscreen::Vulkan(texture)
    }

    fn unwrap_offscreen(texture: &mut TtyOffscreen) -> Option<&mut Self::Offscreen> {
        match texture {
            TtyOffscreen::Vulkan(texture) => Some(texture),
            _ => None,
        }
    }

    fn wrap_texture(texture: Self::TextureId) -> TtyOffscreen {
        TtyOffscreen::Vulkan(texture)
    }
}

/// The requested precision is part of the cache key even if the allocation falls back.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(super) struct FrameColor {
    pub hdr: bool,
    pub ref_lum_scale: f32,
}

impl FrameColor {
    /// Vulkan exposes the default texture parameters before rendering. On GLES the
    /// blend state is available only on the actual frame created by the damage tracker.
    pub fn for_renderer(renderer: &mut impl NiriRenderer) -> Option<Self> {
        let renderer = renderer.as_vulkan_renderer()?;
        Some(match renderer.default_color_params() {
            Some(params) if params.hdr_pq > 0.5 => Self {
                hdr: true,
                ref_lum_scale: params.ref_lum_scale,
            },
            _ => Self::default(),
        })
    }

    pub fn from_frame<R: HasOffscreen>(frame: &mut R::Frame<'_, '_>) -> Self {
        match R::native_frame(frame) {
            NativeFrame::Gles(frame) => Self::gles(frame),
            NativeFrame::Vulkan(frame) => Self::vulkan(frame),
        }
    }

    pub fn gles(frame: &GlesFrame) -> Self {
        if frame
            .egl_context()
            .user_data()
            .get::<FrameBlendState>()
            .is_none()
        {
            return Self::default();
        }
        if FrameBlendState::is_hdr_frame(frame) {
            Self {
                hdr: true,
                ref_lum_scale: FrameBlendState::ref_lum_scale(frame),
            }
        } else {
            Self::default()
        }
    }

    pub fn vulkan(frame: &VulkanFrame) -> Self {
        let params = FrameBlendState::vulkan_params_for_content(frame, ContentColor::default());
        if params.hdr_pq > 0.5 {
            Self {
                hdr: true,
                ref_lum_scale: params.ref_lum_scale,
            }
        } else {
            Self::default()
        }
    }

    /// Composited pixels pass through unchanged in the same space. An element built
    /// before the output blend was selected can still need the regular SDR encode.
    pub fn for_draw(self, target: Self) -> Option<ContentColor> {
        if !self.hdr {
            return Some(ContentColor::default());
        }
        (self != target).then(|| ContentColor::HdrPq {
            gamut: ContentGamut::Bt2020,
            peak: HdrPeak::DisplayReferred,
            ref_lum: (self.ref_lum_scale * 10000.).round().max(1.) as u32,
        })
    }

    pub fn format(self) -> Fourcc {
        if self.hdr {
            Fourcc::Abgr16161616f
        } else {
            Fourcc::Abgr8888
        }
    }
}

/// A GLES texture can be sampleable but not color-renderable. Validate a non-default
/// allocation before using it, including for effects that attach the texture themselves.
pub(super) fn create_intermediate<R: NiriRenderer>(
    renderer: &mut R,
    format: Fourcc,
    size: Size<i32, Buffer>,
) -> Result<R::Offscreen, R::Error> {
    let mut texture = renderer.create_buffer(format, size)?;
    if format != Fourcc::Abgr8888 {
        renderer.bind(&mut texture)?;
    }
    Ok(texture)
}

#[cfg(test)]
pub(crate) fn supported_hdr_format(renderer: &mut impl NiriRenderer) -> Fourcc {
    if create_intermediate(renderer, Fourcc::Abgr16161616f, (4, 4).into()).is_ok() {
        Fourcc::Abgr16161616f
    } else {
        Fourcc::Abgr8888
    }
}

pub(super) fn with_format_fallback<T, E>(
    preferred: Fourcc,
    mut create: impl FnMut(Fourcc) -> Result<T, E>,
) -> Result<T, E> {
    match create(preferred) {
        Err(_) if preferred != Fourcc::Abgr8888 => create(Fourcc::Abgr8888),
        result => result,
    }
}

/// Renderer bounds needed by the generic capture helpers (screenshots, screencopy,
/// screencasting): offscreen render targets of the renderer's own texture type plus the
/// SDR-capture blend control.
pub trait NiriCaptureRenderer:
    NiriRenderer
    + HasOffscreen
    + Offscreen<<Self as HasOffscreen>::Offscreen>
    + Bind<<Self as HasOffscreen>::Offscreen>
    + crate::render_helpers::blend::CaptureBlend
{
}

impl<R> NiriCaptureRenderer for R where
    R: NiriRenderer
        + HasOffscreen
        + Offscreen<<R as HasOffscreen>::Offscreen>
        + Bind<<R as HasOffscreen>::Offscreen>
        + crate::render_helpers::blend::CaptureBlend
{
}
