use smithay::backend::allocator::dmabuf::Dmabuf;
use smithay::backend::allocator::Fourcc;
use smithay::backend::renderer::gles::{GlesFrame, GlesRenderer, GlesTexture};
use smithay::backend::renderer::multigpu::MultiTexture;
use smithay::backend::renderer::vulkan::VulkanFrame;
use smithay::backend::renderer::{
    Bind, ExportMem, ImportAll, ImportMem, Offscreen, Renderer, Texture,
};
use smithay::utils::{Buffer, Size};

use super::blend::{ContentColor, ContentGamut, FrameBlendState, HdrPeak};
use crate::backend::tty::{TtyFrame, TtyRenderer};
use crate::backend::tty_renderer::{GlesApi, TtyOffscreen, VulkanApi};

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
    /// Fail the frame if a required conversion cannot run. Raw linear values
    /// must never be used as a fallback on an encoded target.
    fn missing_color_shader() -> Self::Error;
    /// Get a sampleable handle for a render-device intermediate.
    fn sample_offscreen(&self, texture: &Self::Offscreen) -> Option<Self::TextureId>;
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

    fn missing_color_shader() -> Self::Error {
        smithay::backend::renderer::gles::GlesError::ShaderCompileError
    }

    fn sample_offscreen(&self, texture: &GlesTexture) -> Option<GlesTexture> {
        Some(texture.clone())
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

    fn missing_color_shader() -> Self::Error {
        smithay::backend::renderer::gles::GlesError::ShaderCompileError.into()
    }

    fn sample_offscreen(&self, texture: &TtyOffscreen) -> Option<MultiTexture> {
        match (self, texture) {
            (Self::Gles(renderer), TtyOffscreen::Gles(texture)) => {
                MultiTexture::from_native_texture::<GlesApi>(
                    &renderer.as_ref().context_id(),
                    texture.clone(),
                )
            }
            (Self::Vulkan(renderer), TtyOffscreen::Vulkan(texture)) => {
                MultiTexture::from_native_texture::<VulkanApi>(
                    &renderer.as_ref().context_id(),
                    texture.clone(),
                )
            }
            _ => None,
        }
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

    fn missing_color_shader() -> Self::Error {
        smithay::backend::renderer::vulkan::VulkanError::ShaderCompile(
            "missing color shader".into(),
        )
    }

    fn sample_offscreen(&self, texture: &Self::Offscreen) -> Option<Self::TextureId> {
        Some(texture.clone())
    }

    fn wrap_texture(texture: Self::TextureId) -> TtyOffscreen {
        TtyOffscreen::Vulkan(texture)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Encoding {
    Sdr,
    Pq,
    /// Linear BT.2020 with 1.0 at 100 cd/m².
    Linear,
}

/// Include the transfer function and tone mapping in cache keys. Both HDR encodings
/// use the same texture format but require different sampling and blending.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct FrameColor {
    pub encoding: Encoding,
    pub ref_lum_scale: f32,
    pub max_luminance: f32,
}

impl Default for FrameColor {
    fn default() -> Self {
        Self::sdr(super::blend::DEFAULT_REFERENCE_LUMINANCE)
    }
}

impl FrameColor {
    pub fn sdr(reference: f64) -> Self {
        Self {
            encoding: Encoding::Sdr,
            ref_lum_scale: (reference / 10000.) as f32,
            max_luminance: reference as f32,
        }
    }

    pub fn output(blend: Option<(f64, f64)>, linear: bool) -> Self {
        let Some((reference, peak)) = blend else {
            return Self::default();
        };
        Self {
            encoding: if linear {
                Encoding::Linear
            } else {
                Encoding::Pq
            },
            ref_lum_scale: (reference / 10000.) as f32,
            max_luminance: peak as f32,
        }
    }

    pub fn hdr(self) -> bool {
        self.encoding != Encoding::Sdr
    }

    pub fn for_renderer(renderer: &mut impl NiriRenderer) -> Self {
        let data = if let Some(gles) = renderer.as_gles_renderer() {
            gles.egl_context().user_data()
        } else if let Some(vk) = renderer.as_vulkan_renderer() {
            vk.user_data()
        } else {
            return Self::default();
        };
        data.get::<FrameBlendState>()
            .map(FrameBlendState::color)
            .unwrap_or_default()
    }

    /// Linear values can exceed 1.0. Retrying in UNORM would silently clip highlights.
    pub fn with_format_fallback<T, E>(
        self,
        preferred: Fourcc,
        mut create: impl FnMut(Fourcc) -> Result<T, E>,
    ) -> Result<T, E> {
        if self.encoding == Encoding::Linear {
            create(Fourcc::Abgr16161616f)
        } else {
            with_format_fallback(preferred, create)
        }
    }

    pub fn gles(frame: &GlesFrame) -> Self {
        frame
            .egl_context()
            .user_data()
            .get::<FrameBlendState>()
            .map(FrameBlendState::color)
            .unwrap_or_default()
    }

    pub fn vulkan(frame: &VulkanFrame) -> Self {
        frame
            .user_data()
            .get::<FrameBlendState>()
            .map(FrameBlendState::color)
            .unwrap_or_default()
    }

    /// A cached composite is already in its source gamut and transfer function.
    pub fn for_draw(self, target: Self) -> Option<ContentColor> {
        if self.encoding == Encoding::Sdr {
            return Some(ContentColor::default());
        }
        if self == target {
            return None;
        }
        let gamut = ContentGamut::Bt2020;
        let ref_lum = (self.ref_lum_scale * 10000.).round().max(1.) as u32;
        Some(if self.encoding == Encoding::Linear {
            ContentColor::Linear {
                gamut,
                max_lum: 100,
                ref_lum,
            }
        } else {
            ContentColor::HdrPq {
                gamut,
                peak: HdrPeak::DisplayReferred,
                ref_lum,
            }
        })
    }

    pub fn format(self) -> Fourcc {
        if self.hdr() {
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
