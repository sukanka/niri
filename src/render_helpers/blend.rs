//! Per-output blend space for windowed HDR support.
//!
//! The fast path blends electrical sRGB or PQ. With linear blending enabled the
//! scene and its effects use linear BT.2020 (1.0 = 100 cd/m²) and only the final
//! primary-plane pass encodes PQ.

use std::cell::Cell;

use smithay::backend::drm::{Curve1DType, PostBlendEncode, ScanoutColorTransform};
use smithay::backend::renderer::element::surface::WaylandSurfaceRenderElement;
use smithay::backend::renderer::element::{Element, Id, Kind, RenderElement, UnderlyingStorage};
use smithay::backend::renderer::gles::{
    GlesFrame, GlesRenderer, Uniform, UniformName, UniformType, UniformValue,
};
use smithay::backend::renderer::utils::{CommitCounter, DamageSet, OpaqueRegions};
use smithay::backend::renderer::vulkan::{ColorBlendParams, VulkanFrame, VulkanRenderer};
use smithay::backend::renderer::{Color32F, ImportAll, Renderer};
use smithay::utils::user_data::UserDataMap;
use smithay::utils::{Buffer, Physical, Point, Rectangle, Scale, Transform};
use smithay::wayland::color::management::{
    Chromaticities, ImageDescription, Primaries as CmPrimaries, PrimariesOption,
    TransferFunction as CmTransferFunction,
};

use super::colorimetry::{self, Mat3};
use super::renderer::{Encoding, FrameColor, NiriRenderer};
use super::shaders::Shaders;
use super::texture::with_texture_color;
use crate::backend::tty::TtyRenderer;

/// Default SDR reference white in cd/m² (BT.2408).
pub const DEFAULT_REFERENCE_LUMINANCE: f64 = 203.;

/// Number of uniforms in a complete `niri_blend` parameter block.
pub const BLEND_UNIFORM_COUNT: usize = 17;

/// Relative headroom below which tone mapping is skipped and clipping suffices (KWin uses the
/// same epsilon).
const TONEMAP_ETA: f64 = 1.001;

/// Whether tone mapping is enabled at all; `NIRI_DISABLE_TONEMAPPING=1` restores the previous
/// clip-at-the-output-volume behavior (mirroring `KWIN_DISABLE_TONEMAPPING`).
fn tonemapping_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("NIRI_DISABLE_TONEMAPPING").is_none_or(|v| v != "1"))
}

/// Whether content peaking at `content_max` cd/m² needs tone mapping into an output peaking
/// at `output_max` cd/m² (with a little headroom slack, like KWin, so clipping handles
/// near-misses).
///
/// `content_max` is the peak after the reference-white rescale. `None` skips tone mapping.
fn tonemap_needed(content_max: Option<f64>, output_max: f64) -> bool {
    tonemapping_enabled()
        && output_max > 0.
        && content_max.is_some_and(|max| max > output_max * TONEMAP_ETA)
}

/// The linear-light scale taking PQ or HLG from its own reference white to the output's,
/// where `scale` is the output reference luminance / 10,000 (the `niri_ref_lum_scale` uniform).
///
/// 1.0 when the two match, which is when BT.2020-container PQ content can pass through
/// numerically.
fn hdr_ref_scale(scale: f32, ref_lum: u32) -> f32 {
    scale * 10000.0 / ref_lum as f32
}

/// Whether [`hdr_ref_scale`] is far enough from 1.0 to be worth applying (the shaders use the
/// same epsilon).
pub(super) fn hdr_ref_scale_needed(scale: f32, ref_lum: u32) -> bool {
    let s = hdr_ref_scale(scale, ref_lum);
    s > 0. && (s - 1.).abs() > 0.00001
}

/// The parameter `v` of the modified Reinhard curve `f(l) = l * (1 + l*v) / (1 + l)` (KWin's
/// `ColorTonemapper`), solved so that `f(input_range) = output_range`, with the ranges
/// relative to the reference white. The curve satisfies `f(0) = 0` and `f(x) <= x`, and with
/// `input_range -> infinity`, `f(1) = 0.5`: reference-white content dims by at most half.
fn tonemap_curve_v(input_range: f64, output_range: f64) -> f64 {
    (output_range * (1. + input_range) - input_range) / (input_range * input_range)
}

/// Fallback display target in cd/m² when neither EDID nor configuration supplies one.
pub const DEFAULT_HDR_PEAK_LUMINANCE: u16 = 500;

/// HDR rendering, captures and output descriptions share the same display peak.
/// SDR outputs peak at the reference white.
pub fn output_peak_luminance(blend_hdr: bool, reference_luminance: f64, edid_max: u16) -> f64 {
    if blend_hdr {
        if edid_max > 0 {
            f64::from(edid_max)
        } else {
            f64::from(DEFAULT_HDR_PEAK_LUMINANCE)
        }
    } else {
        reference_luminance
    }
}

/// The container gamut of content, relative to the two spaces niri blends in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ContentGamut {
    /// sRGB / BT.709 container primaries (also the assumption for surfaces without a
    /// description).
    #[default]
    Srgb,
    /// BT.2020 container primaries, i.e. the HDR blend space's own gamut.
    Bt2020,
    /// Any other container primaries: a named set like Display-P3 or raw client-provided
    /// chromaticities. Converted in linear light during composition and scanout using the
    /// same matrix (see [`colorimetry::gamut_matrix`]).
    Custom(Chromaticities),
}

impl ContentGamut {
    /// The container gamut described by an image description's primaries.
    pub fn from_primaries(primaries: &PrimariesOption) -> Self {
        let chroma = primaries
            .values
            .or_else(|| primaries.named.map(Chromaticities::from_named));
        match chroma {
            None => ContentGamut::Srgb,
            Some(c) if c == Chromaticities::from_named(CmPrimaries::Srgb) => ContentGamut::Srgb,
            Some(c) if c == Chromaticities::from_named(CmPrimaries::Bt2020) => ContentGamut::Bt2020,
            Some(c) => ContentGamut::Custom(c),
        }
    }

    /// The linear-light matrix converting this gamut into the blend space (`true` = BT.2020,
    /// `false` = BT.709/sRGB); `None` means no conversion is needed.
    ///
    /// The known pairs use the same constants as the shaders; custom chromaticities are
    /// computed (and produce the constants to ~1e-6 for the known primaries).
    fn matrix_to(self, bt2020: bool) -> Option<Mat3> {
        match (self, bt2020) {
            (ContentGamut::Srgb, false) | (ContentGamut::Bt2020, true) => None,
            (ContentGamut::Srgb, true) => Some(BT709_TO_BT2020),
            (ContentGamut::Bt2020, false) => Some(BT2020_TO_BT709),
            (ContentGamut::Custom(c), _) => {
                let target = if bt2020 {
                    CmPrimaries::Bt2020
                } else {
                    CmPrimaries::Srgb
                };
                // Degenerate chromaticities (never sent by well-behaved clients) fall back
                // to no conversion rather than producing garbage.
                colorimetry::gamut_matrix(&c, &Chromaticities::from_named(target))
                    .filter(|m| *m != colorimetry::IDENTITY)
            }
        }
    }
}

/// Peak luminance information for tone mapping, in cd/m².
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HdrPeak {
    /// A declared content peak or the nominal HLG peak.
    Known(u32),
    /// PQ without a content peak. Use the encoding limit when converting to SDR.
    Unspecified(u32),
    /// Windows BT.2100 content is exempt from tone mapping.
    DisplayReferred,
}

impl HdrPeak {
    fn from_description(desc: &ImageDescription) -> Self {
        if desc.windows_bt2100 {
            return Self::DisplayReferred;
        }
        let peak = desc
            .max_cll
            .filter(|&max| max > 0)
            .or_else(|| desc.mastering_luminance.map(|(_, max)| max))
            .filter(|&max| max > 0);
        let max_lum = desc.luminances_or_default().1.max(1);
        if desc.transfer == CmTransferFunction::Hlg {
            // HLG has a reference display even without content metadata. MaxCLL
            // can narrow the range to map without changing the signal calibration.
            Self::Known(peak.unwrap_or(max_lum).min(max_lum))
        } else {
            peak.map_or(Self::Unspecified(max_lum), Self::Known)
        }
    }

    /// Peak in the output blend space after scaling to its reference white.
    fn scaled_for_output(self, hdr_output: bool, ref_scale: f64) -> Option<f64> {
        let peak = match self {
            Self::Known(peak) => peak,
            Self::Unspecified(peak) if !hdr_output => peak,
            _ => return None,
        };
        Some(f64::from(peak) * ref_scale)
    }
}

/// How a surface's content relates to the output blend space, derived from its committed
/// image description.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContentColor {
    /// Electrical sRGB-transfer content; encoded into the blend space on HDR outputs.
    /// Non-sRGB container gamuts are converted in linear light after the 2.2 decode.
    Sdr {
        /// The container primaries of the content.
        gamut: ContentGamut,
    },
    /// Client content encoded as HDR PQ.
    /// BT.2020-container content passes through numerically on HDR frames; other containers
    /// are decoded, converted and re-encoded. Converted back to SDR for capture.
    ///
    /// Content whose peak luminance exceeds what the output can represent is tone mapped
    /// during composition (a modified Reinhard curve on the ICtCp intensity, like KWin):
    /// on SDR frames the headroom above reference white is compressed instead of clipped,
    /// and on HDR outputs a known content peak is compressed into the sink's EDID peak.
    /// PQ without a content peak may already be mapped by the client and is left unmapped
    /// on HDR outputs.
    HdrPq {
        /// The container primaries of the content.
        gamut: ContentGamut,
        /// Content peak used to decide whether to tone map.
        peak: HdrPeak,
        /// Reference white luminance of the content in cd/m².
        ref_lum: u32,
    },
    /// BT.2100 HLG needs a scene-to-display transform on every output. The primary
    /// volume defines signal white and peak independently of the content light level.
    Hlg {
        gamut: ContentGamut,
        max_lum: u32,
        ref_lum: u32,
        peak: HdrPeak,
    },
    /// Extended-linear content: Windows scRGB or a parametric `ext_linear` image description
    /// (what Mesa's Vulkan WSI attaches for `VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT`
    /// swapchains). Linear light where encoded 1.0 = `max_lum` cd/m²; encoded into the blend
    /// space with the fixed absolute mapping. Immune to tone mapping by definition: only
    /// clamped to the output volume, never rescaled by the SDR reference luminance.
    ///
    /// Unlike other content this is also transformed on SDR outputs (reference white anchored
    /// to display white, HDR headroom clamped away): the raw linear values would otherwise
    /// blow bright colors out to white in the framebuffer.
    Linear {
        /// The container primaries of the content.
        gamut: ContentGamut,
        /// Luminance of encoded 1.0 in cd/m² (80 for scRGB and default ext_linear).
        max_lum: u32,
        /// Reference white luminance in cd/m² (203 for scRGB, 80 for default ext_linear).
        ref_lum: u32,
    },
}

impl Default for ContentColor {
    fn default() -> Self {
        ContentColor::Sdr {
            gamut: ContentGamut::Srgb,
        }
    }
}

impl ContentColor {
    /// Use the same reference-white scaling, metadata rules and tolerances as a PQ draw.
    pub(crate) fn needs_hdr_tone_mapping(self, reference: u32, peak: u32) -> bool {
        let output = FrameColor::output(Some((reference.into(), peak.into())), false);
        FrameBlendState::params(output, self).tonemap > 0.5
    }

    /// The content color of a surface with the given committed image description.
    pub fn from_description(desc: Option<ImageDescription>) -> Self {
        let Some(desc) = desc else {
            return Self::default();
        };
        let gamut = ContentGamut::from_primaries(&desc.primaries);
        if desc.windows_scrgb || desc.transfer == CmTransferFunction::ExtLinear {
            let (_, max_lum, ref_lum) = desc.luminances_or_default();
            return ContentColor::Linear {
                gamut,
                max_lum: max_lum.max(1),
                ref_lum: ref_lum.max(1),
            };
        }
        // An SDR transfer in a BT.2020 container is still wide-gamut SDR.
        match desc.transfer {
            CmTransferFunction::Hlg => {
                let (_, max_lum, ref_lum) = desc.luminances_or_default();
                ContentColor::Hlg {
                    gamut,
                    max_lum: max_lum.max(1),
                    ref_lum: ref_lum.max(1),
                    peak: HdrPeak::from_description(&desc),
                }
            }
            CmTransferFunction::St2084Pq => ContentColor::HdrPq {
                gamut,
                peak: HdrPeak::from_description(&desc),
                ref_lum: desc.luminances_or_default().2.max(1),
            },
            _ => ContentColor::Sdr { gamut },
        }
    }
}

/// BT.709 -> BT.2020 primaries in linear light (D65), row-major. Matches the shaders'
/// `to_bt2020` exactly, so plane color pipelines and gamut uniforms built from it reproduce
/// the GLES blend output ([`colorimetry::gamut_matrix`] computes the same values to ~1e-6).
const BT709_TO_BT2020: Mat3 = [
    0.627404, 0.329283, 0.043313, //
    0.069097, 0.919540, 0.011362, //
    0.016391, 0.088013, 0.895595,
];

/// BT.2020 -> BT.709 primaries in linear light (D65), matching the shaders' `to_bt709`.
const BT2020_TO_BT709: Mat3 = [
    1.660491, -0.587641, -0.072850, //
    -0.124550, 1.132900, -0.008349, //
    -0.018151, -0.100579, 1.118730,
];

/// Embeds a linear 3x3 matrix into the 3x4 (with offset column) layout of
/// `struct drm_color_ctm_3x4`.
fn mat3_to_ctm(m: Mat3) -> [f64; 12] {
    [
        m[0], m[1], m[2], 0.0, //
        m[3], m[4], m[5], 0.0, //
        m[6], m[7], m[8], 0.0,
    ]
}

/// The plane color transform reproducing what the blend shaders do to content of this color
/// during composition, for direct scanout via the kernel color pipeline (drm_colorop) API.
///
/// `blend_hdr` and `reference_luminance` describe the output: an HDR (PQ/BT.2020) blend space
/// with the configured SDR reference white, or an SDR output (where the shaders assume the
/// default 203 cd/m² reference, so callers should pass that). `peak_luminance` is the
/// output's peak in cd/m² (see [`output_peak_luminance`]): content the shaders would *tone
/// map* into that peak returns `None`, since the parametric decode/multiply/matrix/encode
/// pipeline cannot express the tone mapping curve — the element must stay composited so the
/// shaders can apply it.
///
/// The math mirrors `niri_blend` in `shaders/hdr.frag` stage by stage; the kernel's named
/// `PQ 125` curves use a linear scale of 1.0 = 80 cd/m², hence the /80 in the multipliers
/// (the shaders scale against 10,000 cd/m² instead, which cancels out identically).
///
/// Container gamuts are converted with the same matrices the shaders use (constants for the
/// known sRGB/BT.2020 pairs, [`colorimetry::gamut_matrix`] for custom primaries), so scanout
/// and composition stay numerically identical.
pub fn scanout_color_transform(
    content: ContentColor,
    blend_hdr: bool,
    reference_luminance: f64,
    peak_luminance: f64,
) -> Option<ScanoutColorTransform> {
    if let ContentColor::HdrPq { peak, ref_lum, .. } = content {
        let scaled = peak.scaled_for_output(blend_hdr, reference_luminance / f64::from(ref_lum));
        if tonemap_needed(scaled, peak_luminance) {
            return None;
        }
    }

    Some(if blend_hdr {
        match content {
            // A per-channel plane curve cannot express the luminance-dependent HLG OOTF.
            ContentColor::Hlg { .. } => return None,
            // Pure 2.2 decode, scale reference white to its luminance, convert the gamut,
            // encode as PQ.
            ContentColor::Sdr { gamut } => ScanoutColorTransform {
                decode: Some(Curve1DType::Gamma22),
                multiplier: reference_luminance / 80.,
                ctm: gamut.matrix_to(true).map(mat3_to_ctm),
                encode: Some(Curve1DType::Pq125InvEotf),
            },
            // BT.2020-container PQ at the output's reference white is already encoded in
            // the blend space; other containers, and content whose reference white differs,
            // are decoded, scaled and gamut-converted in linear light and re-encoded
            // (matching the shaders' niri_pq_gamut and reference-rescale paths).
            ContentColor::HdrPq { gamut, ref_lum, .. } => {
                let ctm = gamut.matrix_to(true);
                let multiplier = reference_luminance / f64::from(ref_lum);
                if ctm.is_none() && (multiplier - 1.0).abs() < 0.0001 {
                    ScanoutColorTransform::IDENTITY
                } else {
                    ScanoutColorTransform {
                        decode: Some(Curve1DType::Pq125Eotf),
                        multiplier,
                        ctm: ctm.map(mat3_to_ctm),
                        encode: Some(Curve1DType::Pq125InvEotf),
                    }
                }
            }
            // Absolute mapping: encoded 1.0 = max_lum cd/m², anchored to the output's
            // reference white (display-referred, never tone mapped).
            ContentColor::Linear {
                gamut,
                max_lum,
                ref_lum,
            } => ScanoutColorTransform {
                decode: None,
                // Scale the content's reference white to the output reference white.
                // The DRM PQ125 curves use 80 cd/m² as their linear unit.
                multiplier: f64::from(max_lum) / 80. * reference_luminance / f64::from(ref_lum),
                ctm: gamut.matrix_to(true).map(mat3_to_ctm),
                encode: Some(Curve1DType::Pq125InvEotf),
            },
        }
    } else {
        match content {
            ContentColor::Hlg { .. } => return None,
            // SDR content on an SDR output passes through, whatever its container gamut
            // (the shaders don't convert wide-gamut SDR on SDR outputs either).
            ContentColor::Sdr { .. } => ScanoutColorTransform::IDENTITY,
            // PQ decode, anchor the reference white to display white (clamping the headroom
            // away at the encode), convert the gamut, gamma-encode. Only reachable with tone
            // mapping disabled (or display-referred content): PQ content above the reference
            // white otherwise tone maps and returns `None` above.
            ContentColor::HdrPq { gamut, ref_lum, .. } => ScanoutColorTransform {
                decode: Some(Curve1DType::Pq125Eotf),
                // The content's own reference white lands on display white, matching the
                // shaders' HDR-to-SDR path (which rescales to the output reference white and
                // then divides by it).
                multiplier: 80. / f64::from(ref_lum),
                ctm: gamut.matrix_to(false).map(mat3_to_ctm),
                encode: Some(Curve1DType::Gamma22Inv),
            },
            // Reference white anchored to display white via the content's own reference
            // luminance, HDR headroom clamped away by the encode curve.
            ContentColor::Linear {
                gamut,
                max_lum,
                ref_lum,
            } => ScanoutColorTransform {
                decode: None,
                multiplier: f64::from(max_lum) / f64::from(ref_lum),
                ctm: gamut.matrix_to(false).map(mat3_to_ctm),
                encode: Some(Curve1DType::Gamma22Inv),
            },
        }
    })
}

/// The post-blend encode for an HDR (PQ blend space) output: the plane outputs linear light
/// normalized to the output's peak luminance, and the CRTC gamma LUT encodes it to PQ.
pub fn hdr_post_blend_encode(peak_luminance: f64) -> PostBlendEncode {
    PostBlendEncode {
        encode: Curve1DType::Pq125InvEotf,
        // The DRM PQ125 curves use 80 cd/m² as their linear unit.
        linear_max: peak_luminance / 80.,
    }
}

/// The plane half of a [`PostBlendEncode`]: `transform` without its encode stage, normalized so
/// that the plane outputs 1.0 for [`PostBlendEncode::linear_max`].
///
/// Returns `None` for transforms that don't end in `encode.encode`. The normalization is
/// applied through the multiplier, ahead of the gamut matrix, which is only equivalent because
/// the gamut matrices carry no offset.
pub fn post_blend_linear_transform(
    transform: ScanoutColorTransform,
    encode: PostBlendEncode,
) -> Option<ScanoutColorTransform> {
    if transform.encode != Some(encode.encode) {
        return None;
    }
    Some(ScanoutColorTransform {
        multiplier: transform.multiplier / encode.linear_max,
        encode: None,
        ..transform
    })
}

/// The blend state of the frame currently being rendered, stored in the renderer's EGL user
/// data (like [`super::shaders::Shaders`]).
///
/// Shader uniform values persist in GL program objects across draws, so on HDR frames every
/// draw sets the blend uniforms from this state, and on SDR frames sets them back to zero.
#[derive(Debug, Default)]
pub struct FrameBlendState(Cell<FrameColor>);

impl FrameBlendState {
    pub fn init(renderer: &mut GlesRenderer) {
        renderer
            .egl_context()
            .user_data()
            .insert_if_missing(Self::default);
    }

    pub(super) fn color(&self) -> FrameColor {
        self.0.get()
    }

    fn set(data: &UserDataMap, color: FrameColor) {
        data.insert_if_missing(Self::default);
        data.get::<Self>().unwrap().0.set(color);
    }

    pub fn is_hdr_frame(frame: &GlesFrame) -> bool {
        FrameColor::gles(frame).hdr()
    }

    pub fn ref_lum_scale(frame: &GlesFrame) -> f32 {
        FrameColor::gles(frame).ref_lum_scale
    }

    /// The compile-time declarations for every uniform the `niri_blend` stage (and the gamut
    /// uniforms) can set per draw.
    ///
    /// Every shader program that receives uniforms from [`Self::uniforms`],
    /// [`Self::uniforms_for_content`] or [`Self::uniforms_for_blend_space`]
    /// must include these in its uniform list: smithay rejects per-draw uniforms that were not
    /// declared when the program was compiled. Over-declaring is harmless (names the GLSL does
    /// not use resolve to location -1, which GL ignores), so programs declare the full set
    /// even when they only use a subset.
    pub fn uniform_names() -> [UniformName<'static>; BLEND_UNIFORM_COUNT] {
        [
            UniformName::new("niri_hdr_pq", UniformType::_1f),
            UniformName::new("niri_linear_target", UniformType::_1f),
            UniformName::new("niri_encode_pq", UniformType::_1f),
            UniformName::new("niri_ref_lum_scale", UniformType::_1f),
            UniformName::new("niri_hdr_ref_scale", UniformType::_1f),
            UniformName::new("niri_hlg_scale", UniformType::_1f),
            UniformName::new("niri_linear", UniformType::_1f),
            UniformName::new("niri_linear_scale", UniformType::_1f),
            UniformName::new("niri_linear_to_ref", UniformType::_1f),
            UniformName::new("niri_hdr_to_sdr", UniformType::_1f),
            UniformName::new("niri_pq_gamut", UniformType::_1f),
            UniformName::new("niri_use_gamut", UniformType::_1f),
            UniformName::new("niri_gamut", UniformType::Matrix3x3),
            UniformName::new("niri_tonemap", UniformType::_1f),
            UniformName::new("niri_tm_v", UniformType::_1f),
            UniformName::new("niri_tm_ref_scale", UniformType::_1f),
            UniformName::new("niri_tm_out_scale", UniformType::_1f),
        ]
    }

    /// The tone mapping uniforms for a draw of content peaking at `max_in` cd/m² into an
    /// output peaking at `max_out` cd/m² with reference white `ref_lum` cd/m², or the
    /// disabled state when tone mapping does not apply.
    ///
    /// The curve parameter `v` is derived like KWin's `ColorTonemapper` so that
    /// `f(input_range) = output_range` (ranges relative to the reference white); the shader
    /// applies `f(l) = l * (1 + l*v) / (1 + l)` to the ICtCp intensity.
    fn tonemap_values(
        enabled: bool,
        max_in: f64,
        ref_lum: f64,
        max_out: f64,
    ) -> (f32, f32, f32, f32) {
        if !enabled || ref_lum <= 0. || max_out <= 0. {
            return (0.0, 0.0, 0.0, 0.0);
        }
        // Keep the input gain, but anchor the curve within the display volume.
        // Otherwise v can be negative and brighter highlights can get darker.
        let ref_lum = ref_lum.min(max_out);
        let input_range = max_in / ref_lum;
        let output_range = max_out / ref_lum;
        let v = tonemap_curve_v(input_range, output_range);
        (
            1.0,
            v as f32,
            (ref_lum / 10000.) as f32,
            (max_out / 10000.) as f32,
        )
    }

    /// The `niri_blend` uniform values for content already rendered in the frame blend space.
    pub fn uniforms_for_blend_space(frame: &GlesFrame) -> [Uniform<'static>; BLEND_UNIFORM_COUNT] {
        Self::uniforms_for_params(ColorBlendParams {
            ref_lum_scale: Self::ref_lum_scale(frame),
            linear_target: f32::from(FrameColor::gles(frame).encoding == Encoding::Linear),
            ..Default::default()
        })
    }

    /// The `niri_blend` uniform values for a draw of SDR content in this frame.
    pub fn uniforms(frame: &GlesFrame) -> [Uniform<'static>; BLEND_UNIFORM_COUNT] {
        Self::uniforms_for_content(frame, ContentColor::default())
    }

    /// The `niri_blend` uniform values for a draw in this frame; [`ContentColor::HdrPq`]
    /// exempts BT.2020-container PQ content from SDR-to-HDR conversion (other containers are
    /// re-encoded through the gamut matrix), [`ContentColor::Linear`] selects the absolute
    /// extended-linear encode. HLG always needs decoding. Both PQ and HLG are converted
    /// to SDR when drawn into SDR capture buffers.
    pub fn uniforms_for_content(
        frame: &GlesFrame,
        content: ContentColor,
    ) -> [Uniform<'static>; BLEND_UNIFORM_COUNT] {
        Self::uniforms_for_params(Self::params(FrameColor::gles(frame), content))
    }

    pub fn vulkan_params_for_content(
        frame: &VulkanFrame,
        content: ContentColor,
    ) -> ColorBlendParams {
        Self::params(FrameColor::vulkan(frame), content)
    }

    pub(super) fn params(color: FrameColor, content: ContentColor) -> ColorBlendParams {
        let mut params = Self::values_for_content(
            color.hdr(),
            color.ref_lum_scale,
            color.max_luminance,
            content,
        );
        if color.encoding == Encoding::Linear {
            params.linear_target = 1.;
            // Even a display-referred BT.2020 source must run through the PQ EOTF.
            // The gamut matrix is identity when no primary conversion is needed.
            if matches!(content, ContentColor::HdrPq { .. }) {
                params.pq_gamut = 1.;
            }
        }
        params
    }

    pub(super) fn uniforms_for_params(
        values: ColorBlendParams,
    ) -> [Uniform<'static>; BLEND_UNIFORM_COUNT] {
        [
            Uniform::new("niri_hdr_pq", values.hdr_pq),
            Uniform::new("niri_linear_target", values.linear_target),
            Uniform::new("niri_encode_pq", values.encode_pq),
            Uniform::new("niri_ref_lum_scale", values.ref_lum_scale),
            Uniform::new("niri_hdr_ref_scale", values.hdr_ref_scale),
            Uniform::new("niri_hlg_scale", values.hlg_scale),
            Uniform::new("niri_linear", values.linear),
            Uniform::new("niri_linear_scale", values.linear_scale),
            Uniform::new("niri_linear_to_ref", values.linear_to_ref),
            Uniform::new("niri_hdr_to_sdr", values.hdr_to_sdr),
            Uniform::new("niri_pq_gamut", values.pq_gamut),
            Uniform::new("niri_use_gamut", values.use_gamut),
            Uniform::new(
                "niri_gamut",
                UniformValue::Matrix3x3 {
                    matrices: vec![values.gamut],
                    transpose: false,
                },
            ),
            Uniform::new("niri_tonemap", values.tonemap),
            Uniform::new("niri_tm_v", values.tm_v),
            Uniform::new("niri_tm_ref_scale", values.tm_ref_scale),
            Uniform::new("niri_tm_out_scale", values.tm_out_scale),
        ]
    }

    /// Computes the raw `niri_blend` parameter block for a draw.
    fn values_for_content(
        hdr_pq: bool,
        scale: f32,
        max_luminance: f32,
        content: ContentColor,
    ) -> ColorBlendParams {
        // Map the peak in the same units as the shader, after scaling the content
        // reference white. SDR captures use the frame reference white as their peak.
        let (peak, hdr_ref_scale) = match content {
            ContentColor::HdrPq { peak, ref_lum, .. } | ContentColor::Hlg { peak, ref_lum, .. } => {
                (Some(peak), hdr_ref_scale(scale, ref_lum))
            }
            _ => (None, 1.0),
        };
        let sdr_to_hdr = hdr_pq && peak.is_none();
        let hdr_to_sdr = !hdr_pq && peak.is_some();
        let scaled_max = peak.and_then(|p| p.scaled_for_output(hdr_pq, f64::from(hdr_ref_scale)));
        let tonemap = tonemap_needed(scaled_max, f64::from(max_luminance));

        // The HLG OOTF and ICtCp both operate in BT.2020. On SDR frames the
        // shader converts to BT.709 only after tone mapping.
        let gamut = match content {
            ContentColor::Sdr { .. } if !hdr_pq => None,
            ContentColor::Sdr { gamut } | ContentColor::Hlg { gamut, .. } => {
                Some(gamut.matrix_to(true))
            }
            ContentColor::HdrPq { gamut, .. } => {
                let matrix = gamut.matrix_to(true);
                // On HDR frames, BT.2020-container PQ passes through without any transform
                // (unless it needs tone mapping, which forces the decode/re-encode path).
                if hdr_pq && matrix.is_none() && !tonemap {
                    None
                } else {
                    Some(matrix)
                }
            }
            ContentColor::Linear { gamut, .. } => Some(gamut.matrix_to(hdr_pq)),
        };
        let pq_gamut = hdr_pq && matches!(content, ContentColor::HdrPq { .. }) && gamut.is_some();
        let hlg_scale = match content {
            ContentColor::Hlg { max_lum, .. } => max_lum as f32 / 10000.,
            _ => 0.,
        };

        let (linear, linear_scale, linear_to_ref) = match content {
            ContentColor::Linear {
                max_lum, ref_lum, ..
            } => (
                1.0f32,
                // Scale the content's reference white to the output reference white.
                // `scale` is output reference luminance / 10000.
                max_lum as f32 * scale / ref_lum as f32,
                max_lum as f32 / ref_lum as f32,
            ),
            _ => (0.0, 0.0, 0.0),
        };

        let use_gamut = gamut.is_some();
        let m = gamut.flatten().unwrap_or(colorimetry::IDENTITY);

        let (tm, tm_v, tm_ref_scale, tm_out_scale) = Self::tonemap_values(
            tonemap,
            scaled_max.unwrap_or(0.),
            f64::from(scale) * 10000.,
            f64::from(max_luminance),
        );

        ColorBlendParams {
            linear_target: 0.,
            encode_pq: 0.,
            hdr_pq: if sdr_to_hdr { 1.0 } else { 0.0 },
            ref_lum_scale: scale,
            hdr_ref_scale,
            hlg_scale,
            linear,
            linear_scale,
            linear_to_ref,
            hdr_to_sdr: if hdr_to_sdr { 1.0 } else { 0.0 },
            pq_gamut: if pq_gamut { 1.0 } else { 0.0 },
            use_gamut: if use_gamut { 1.0 } else { 0.0 },
            gamut: colorimetry::column_major(m),
            tonemap: tm,
            tm_v,
            tm_ref_scale,
            tm_out_scale,
        }
    }
}

/// Select the fast SDR or PQ path for capture and non-DRM targets.
pub fn set_frame_blend(renderer: &mut GlesRenderer, blend: Option<(f64, f64)>) {
    set_gles_color(renderer, FrameColor::output(blend, false));
}

fn set_gles_color(renderer: &mut GlesRenderer, color: FrameColor) -> bool {
    FrameBlendState::set(renderer.egl_context().user_data(), color);
    let program = if color.hdr() {
        Shaders::get(renderer)
            .and_then(|s| s.texture_hdr.clone())
            .map(|program| {
                let params = FrameBlendState::params(color, ContentColor::default());
                (program, FrameBlendState::uniforms_for_params(params).into())
            })
    } else {
        None
    };
    let ready = !color.hdr() || program.is_some();
    renderer.set_default_tex_program_override(program);
    renderer.set_solid_color_transform(solid_transform(color));
    ready
}

fn solid_transform(color: FrameColor) -> Option<Box<dyn Fn(Color32F) -> Color32F>> {
    color
        .hdr()
        .then(|| Box::new(move |c| color.transform_solid(c)) as Box<_>)
}

/// The `niri_blend` values of a Vulkan frame as custom shader uniforms, for niri's own
/// shader programs (which embed the blend stage).
pub fn vulkan_blend_custom_uniforms(
    frame: &VulkanFrame,
    content: ContentColor,
) -> [smithay::backend::renderer::vulkan::CustomUniform<'static>; BLEND_UNIFORM_COUNT] {
    vulkan_params_custom_uniforms(FrameBlendState::vulkan_params_for_content(frame, content))
}

/// The `niri_blend` values for content already rendered in the frame blend space, as custom
/// shader uniforms; the Vulkan counterpart of [`FrameBlendState::uniforms_for_blend_space`].
pub fn vulkan_blend_space_custom_uniforms(
    frame: &VulkanFrame,
) -> [smithay::backend::renderer::vulkan::CustomUniform<'static>; BLEND_UNIFORM_COUNT] {
    let p = FrameBlendState::vulkan_params_for_content(frame, ContentColor::default());
    let p = ColorBlendParams {
        linear_target: p.linear_target,
        ref_lum_scale: p.ref_lum_scale,
        ..Default::default()
    };
    vulkan_params_custom_uniforms(p)
}

fn vulkan_params_custom_uniforms(
    p: ColorBlendParams,
) -> [smithay::backend::renderer::vulkan::CustomUniform<'static>; BLEND_UNIFORM_COUNT] {
    use smithay::backend::renderer::vulkan::{CustomUniform, CustomUniformValue};

    [
        CustomUniform {
            name: "niri_hdr_pq",
            value: CustomUniformValue::Float(p.hdr_pq),
        },
        CustomUniform {
            name: "niri_linear_target",
            value: CustomUniformValue::Float(p.linear_target),
        },
        CustomUniform {
            name: "niri_encode_pq",
            value: CustomUniformValue::Float(p.encode_pq),
        },
        CustomUniform {
            name: "niri_ref_lum_scale",
            value: CustomUniformValue::Float(p.ref_lum_scale),
        },
        CustomUniform {
            name: "niri_hdr_ref_scale",
            value: CustomUniformValue::Float(p.hdr_ref_scale),
        },
        CustomUniform {
            name: "niri_hlg_scale",
            value: CustomUniformValue::Float(p.hlg_scale),
        },
        CustomUniform {
            name: "niri_linear",
            value: CustomUniformValue::Float(p.linear),
        },
        CustomUniform {
            name: "niri_linear_scale",
            value: CustomUniformValue::Float(p.linear_scale),
        },
        CustomUniform {
            name: "niri_linear_to_ref",
            value: CustomUniformValue::Float(p.linear_to_ref),
        },
        CustomUniform {
            name: "niri_hdr_to_sdr",
            value: CustomUniformValue::Float(p.hdr_to_sdr),
        },
        CustomUniform {
            name: "niri_pq_gamut",
            value: CustomUniformValue::Float(p.pq_gamut),
        },
        CustomUniform {
            name: "niri_use_gamut",
            value: CustomUniformValue::Float(p.use_gamut),
        },
        CustomUniform {
            name: "niri_gamut",
            value: CustomUniformValue::Mat3(p.gamut),
        },
        CustomUniform {
            name: "niri_tonemap",
            value: CustomUniformValue::Float(p.tonemap),
        },
        CustomUniform {
            name: "niri_tm_v",
            value: CustomUniformValue::Float(p.tm_v),
        },
        CustomUniform {
            name: "niri_tm_ref_scale",
            value: CustomUniformValue::Float(p.tm_ref_scale),
        },
        CustomUniform {
            name: "niri_tm_out_scale",
            value: CustomUniformValue::Float(p.tm_out_scale),
        },
    ]
}

/// Returns false if the required HDR conversion shader was unavailable.
pub(super) fn set_color(renderer: &mut impl NiriRenderer, color: FrameColor) -> bool {
    if let Some(gles) = renderer.as_gles_renderer() {
        return set_gles_color(gles, color);
    }
    if let Some(vk) = renderer.as_vulkan_renderer() {
        set_vulkan_color(vk, color);
        return true;
    }
    false
}

pub fn set_frame_blend_vulkan(renderer: &mut VulkanRenderer, blend: Option<(f64, f64)>) {
    set_vulkan_color(renderer, FrameColor::output(blend, false));
}

fn set_vulkan_color(renderer: &mut VulkanRenderer, color: FrameColor) {
    FrameBlendState::set(renderer.user_data(), color);
    renderer.set_default_color_params(
        color
            .hdr()
            .then(|| FrameBlendState::params(color, ContentColor::default())),
    );
    renderer.set_solid_color_transform(solid_transform(color));
}

/// Configures the renderer for rendering into an SDR capture buffer, while preserving the
/// reference luminance needed to convert HDR content back to SDR.
pub fn set_sdr_capture_blend<R: CaptureBlend + ?Sized>(renderer: &mut R, reference_luminance: f64) {
    renderer.set_sdr_capture_blend(reference_luminance);
}

/// Configuring a renderer for rendering into SDR capture buffers.
pub trait CaptureBlend {
    /// See [`set_sdr_capture_blend`].
    fn set_sdr_capture_blend(&mut self, reference_luminance: f64);
}

impl CaptureBlend for GlesRenderer {
    fn set_sdr_capture_blend(&mut self, reference_luminance: f64) {
        set_gles_color(self, FrameColor::sdr(reference_luminance));
    }
}

impl CaptureBlend for VulkanRenderer {
    fn set_sdr_capture_blend(&mut self, reference_luminance: f64) {
        set_vulkan_color(self, FrameColor::sdr(reference_luminance));
    }
}

impl CaptureBlend for TtyRenderer<'_> {
    fn set_sdr_capture_blend(&mut self, reference_luminance: f64) {
        set_color(self, FrameColor::sdr(reference_luminance));
    }
}

/// The ST 2084 PQ inverse EOTF over clamped linear light.
fn pq_encode(lin: f32) -> f32 {
    const M1: f32 = 0.1593017578125;
    const M2: f32 = 78.84375;
    const C1: f32 = 0.8359375;
    const C2: f32 = 18.8515625;
    const C3: f32 = 18.6875;
    let y = lin.clamp(0., 1.).powf(M1);
    ((C1 + C2 * y) / (1. + C3 * y)).powf(M2)
}

/// BT.709 -> BT.2020, linear light, D65.
fn bt709_to_bt2020(r: f32, g: f32, b: f32) -> (f32, f32, f32) {
    (
        0.627404 * r + 0.329283 * g + 0.043313 * b,
        0.069097 * r + 0.919540 * g + 0.011362 * b,
        0.016391 * r + 0.088013 * g + 0.895595 * b,
    )
}

/// CPU counterpart of the shaders' `niri_blend`: encodes an electrical sRGB premultiplied
/// color into PQ/BT.2020 for the given SDR reference luminance scale (reference / 10000).
pub fn srgb_to_pq(color: Color32F, ref_lum_scale: f32) -> Color32F {
    transform_srgb(color, |c| pq_encode(c * ref_lum_scale))
}

impl FrameColor {
    pub(super) fn transform_solid(self, color: Color32F) -> Color32F {
        match self.encoding {
            Encoding::Sdr => color,
            Encoding::Pq => srgb_to_pq(color, self.ref_lum_scale),
            Encoding::Linear => transform_srgb(color, |c| c * self.ref_lum_scale * 100.),
        }
    }
}

fn transform_srgb(color: Color32F, encode: impl Fn(f32) -> f32) -> Color32F {
    let a = color.a();
    let unpremul = |c: f32| if a > 0. { c / a } else { c };

    let r = unpremul(color.r()).max(0.).powf(2.2);
    let g = unpremul(color.g()).max(0.).powf(2.2);
    let b = unpremul(color.b()).max(0.).powf(2.2);

    let (r2020, g2020, b2020) = bt709_to_bt2020(r, g, b);

    Color32F::new(encode(r2020) * a, encode(g2020) * a, encode(b2020) * a, a)
}

/// LUT-accelerated CPU encode of a premultiplied ARGB8888 buffer (little-endian, so B,G,R,A
/// bytes) from electrical sRGB into PQ/BT.2020, for the cursor plane on HDR outputs: its
/// contents bypass the renderer, so the conversion the blend shaders would do runs here
/// instead.
///
/// [`Self::new_linear`] builds the variant for frames offloading the PQ encode to the CRTC
/// gamma LUT ([`hdr_post_blend_encode`]): it outputs BT.2020 linear light scaled so that 1.0 is
/// the output's peak luminance, matching the plane of the scanned out surface. 8 bits of linear
/// light are coarse, but enough for cursor images.
///
/// This runs inside `render_frame` every time the cursor *image* changes, which an animated
/// cursor does many times per second; the per-pixel `powf` version of this encode took
/// 12-46 ms per change on a 256x256 cursor plane and dropped frames whenever the pointer
/// showed an animated or frequently-changing cursor.
pub struct SrgbToPqEncoder {
    ref_lum_scale: f32,
    /// sRGB EOTF sampled at every 8-bit electrical value (exact for opaque pixels,
    /// interpolated after unpremultiplication otherwise).
    eotf: [f32; 256],
    /// `pq_encode` with the reference-luminance scale folded in, sampled on a quartic
    /// domain so the near-black region (where PQ is steepest) gets most of the samples:
    /// `pq[i] = pq_encode((i / (N - 1))^4 * ref_lum_scale)`.
    pq: Box<[f32; Self::PQ_SAMPLES]>,
    /// Output linear light instead of PQ.
    linear: bool,
}

impl SrgbToPqEncoder {
    const PQ_SAMPLES: usize = 4096;

    pub fn new(ref_lum_scale: f32) -> Self {
        let mut eotf = [0f32; 256];
        for (i, v) in eotf.iter_mut().enumerate() {
            *v = (i as f32 / 255.).powf(2.2);
        }

        let mut pq = Box::new([0f32; Self::PQ_SAMPLES]);
        for (i, v) in pq.iter_mut().enumerate() {
            let t = i as f32 / (Self::PQ_SAMPLES - 1) as f32;
            let lin = (t * t) * (t * t);
            *v = pq_encode(lin * ref_lum_scale);
        }

        Self {
            ref_lum_scale,
            eotf,
            pq,
            linear: false,
        }
    }

    /// The variant outputting linear light for the post-blend encode offload, where `scale`
    /// maps sRGB white to the normalized plane output (reference / peak luminance).
    pub fn new_linear(scale: f32) -> Self {
        let mut encoder = Self::new(scale);
        for (i, v) in encoder.pq.iter_mut().enumerate() {
            let t = i as f32 / (Self::PQ_SAMPLES - 1) as f32;
            *v = (t * t) * (t * t) * scale;
        }
        encoder.linear = true;
        encoder
    }

    /// sRGB EOTF for an unpremultiplied electrical value in [0, 1] (or above, for buffers
    /// violating the premultiplication invariant).
    fn eotf_lookup(&self, x: f32) -> f32 {
        if x >= 1. {
            return x.powf(2.2);
        }
        let pos = x.max(0.) * 255.;
        let i = pos as usize;
        let frac = pos - i as f32;
        self.eotf[i] + (self.eotf[i + 1] - self.eotf[i]) * frac
    }

    /// PQ encode of a linear-light value in [0, 1], pre-scaled by the reference luminance.
    fn pq_lookup(&self, lin: f32) -> f32 {
        if lin >= 1. {
            // Out-of-range linear light from invalid premultiplied input; match the exact
            // path, whose clamp only applies after the reference-luminance scale.
            if self.linear {
                return lin * self.ref_lum_scale;
            }
            return pq_encode(lin * self.ref_lum_scale);
        }
        let t = lin.max(0.).sqrt().sqrt();
        let pos = t * (Self::PQ_SAMPLES - 1) as f32;
        let i = pos as usize;
        let frac = pos - i as f32;
        self.pq[i] + (self.pq[i + 1] - self.pq[i]) * frac
    }

    pub fn apply(&self, data: &mut [u8], stride: u32, size: (u32, u32)) {
        let _span = tracy_client::span!("SrgbToPqEncoder::apply");

        let (width, height) = size;
        let row_len = width as usize * 4;
        // The data is typically a mapping of the cursor buffer object, which may be
        // uncached; do the per-byte work in a regular allocation and copy back.
        let mut row_buf = vec![0u8; row_len];
        for row in 0..height as usize {
            let start = row * stride as usize;
            let row_data = &mut data[start..start + row_len];
            row_buf.copy_from_slice(row_data);
            for px in row_buf.chunks_exact_mut(4) {
                let a = px[3];
                if a == 0 {
                    // Premultiplied: fully transparent pixels encode to zero.
                    px[0] = 0;
                    px[1] = 0;
                    px[2] = 0;
                    continue;
                }

                let (r, g, b) = if a == 255 {
                    (
                        self.eotf[px[2] as usize],
                        self.eotf[px[1] as usize],
                        self.eotf[px[0] as usize],
                    )
                } else {
                    let a_f = f32::from(a);
                    (
                        self.eotf_lookup(f32::from(px[2]) / a_f),
                        self.eotf_lookup(f32::from(px[1]) / a_f),
                        self.eotf_lookup(f32::from(px[0]) / a_f),
                    )
                };

                let (r2020, g2020, b2020) = bt709_to_bt2020(r, g, b);

                let a_scale = f32::from(a);
                px[2] = (self.pq_lookup(r2020) * a_scale).round().clamp(0., 255.) as u8;
                px[1] = (self.pq_lookup(g2020) * a_scale).round().clamp(0., 255.) as u8;
                px[0] = (self.pq_lookup(b2020) * a_scale).round().clamp(0., 255.) as u8;
            }
            row_data.copy_from_slice(&row_buf);
        }
    }
}

/// A surface-tree render element that knows how its content relates to the output blend space
/// (from its committed image description).
///
/// Live and frozen surface buffers share the same per-draw color handling. The
/// original element still performs the draw so its buffer read fence is published.
#[derive(Debug)]
pub struct BlendSurfaceRenderElement<R: Renderer> {
    inner: WaylandSurfaceRenderElement<R>,
    content: ContentColor,
}

impl<R: Renderer> BlendSurfaceRenderElement<R> {
    pub fn new(inner: WaylandSurfaceRenderElement<R>, content: ContentColor) -> Self {
        Self { inner, content }
    }

    pub fn inner(&self) -> &WaylandSurfaceRenderElement<R> {
        &self.inner
    }

    pub fn into_inner(self) -> WaylandSurfaceRenderElement<R> {
        self.inner
    }

    pub fn content(&self) -> ContentColor {
        self.content
    }
}

impl<R: Renderer + ImportAll> Element for BlendSurfaceRenderElement<R>
where
    R::TextureId: Clone + 'static,
{
    fn id(&self) -> &Id {
        self.inner.id()
    }

    fn current_commit(&self) -> CommitCounter {
        self.inner.current_commit()
    }

    fn geometry(&self, scale: Scale<f64>) -> Rectangle<i32, Physical> {
        self.inner.geometry(scale)
    }

    fn location(&self, scale: Scale<f64>) -> Point<i32, Physical> {
        self.inner.location(scale)
    }

    fn src(&self) -> Rectangle<f64, Buffer> {
        self.inner.src()
    }

    fn transform(&self) -> Transform {
        self.inner.transform()
    }

    fn damage_since(
        &self,
        scale: Scale<f64>,
        commit: Option<CommitCounter>,
    ) -> DamageSet<i32, Physical> {
        self.inner.damage_since(scale, commit)
    }

    fn opaque_regions(&self, scale: Scale<f64>) -> OpaqueRegions<i32, Physical> {
        self.inner.opaque_regions(scale)
    }

    fn alpha(&self) -> f32 {
        self.inner.alpha()
    }

    fn kind(&self) -> Kind {
        self.inner.kind()
    }
}

impl<R: NiriRenderer> RenderElement<R> for BlendSurfaceRenderElement<R> {
    fn draw(
        &self,
        frame: &mut R::Frame<'_, '_>,
        src: Rectangle<f64, Buffer>,
        dst: Rectangle<i32, Physical>,
        damage: &[Rectangle<i32, Physical>],
        opaque_regions: &[Rectangle<i32, Physical>],
        cache: Option<&UserDataMap>,
    ) -> Result<(), R::Error> {
        with_texture_color::<R, _>(frame, Some(self.content), |frame| {
            RenderElement::draw(&self.inner, frame, src, dst, damage, opaque_regions, cache)
        })
    }

    fn underlying_storage(&self, renderer: &mut R) -> Option<UnderlyingStorage<'_>> {
        // Also cover surfaces outside the window scanout map (e.g. SDR overlays).
        if matches!(self.content, ContentColor::Hlg { .. }) {
            return None;
        }
        // DRM can turn a fullscreen single pixel into a clear color. That would
        // bypass the texture shader and treat its contents as ordinary SDR.
        if self.content != ContentColor::default()
            && smithay::wayland::single_pixel_buffer::get_single_pixel_buffer(self.inner.buffer())
                .is_ok()
        {
            return None;
        }
        self.inner.underlying_storage(renderer)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn post_blend_linear_transform_drops_encode_and_normalizes() {
        let encode = hdr_post_blend_encode(1000.);
        let sdr = scanout_color_transform(
            ContentColor::Sdr {
                gamut: ContentGamut::Srgb,
            },
            true,
            203.,
            1000.,
        )
        .unwrap();
        let linear = post_blend_linear_transform(sdr, encode).unwrap();
        assert_eq!(linear.encode, None);
        assert_eq!(linear.decode, sdr.decode);
        assert_eq!(linear.ctm, sdr.ctm);
        // Reference white lands at 203 / 1000 of the normalized range, and the gamma LUT
        // encodes u × 1000 cd/m² back to the same PQ value the plane encode would produce.
        assert!((linear.multiplier - 0.203).abs() < 1e-9);
        let offloaded = encode.encode.eval(linear.multiplier * encode.linear_max);
        let on_plane = Curve1DType::Pq125InvEotf.eval(203. / 80.);
        assert!((offloaded - on_plane).abs() < 1e-9);

        // Transforms without the PQ encode (SDR outputs) don't take part.
        let sdr_output = ScanoutColorTransform {
            encode: Some(Curve1DType::Gamma22Inv),
            ..sdr
        };
        assert_eq!(post_blend_linear_transform(sdr_output, encode), None);
    }

    #[test]
    fn post_blend_scrgb_matches_shader_with_sampled_gamma_lut() {
        let peak = 554.;
        let encode = hdr_post_blend_encode(peak);
        let transform = scanout_color_transform(
            ContentColor::from_description(Some(ImageDescription::WINDOWS_SCRGB)),
            true,
            200.,
            peak,
        )
        .unwrap();
        let linear = post_blend_linear_transform(transform, encode).unwrap();
        assert_eq!(linear.decode, None);
        assert_eq!(linear.encode, None);
        let ctm = linear.ctm.unwrap();

        // Model a 1024-entry UNORM16 CRTC LUT with linear interpolation.
        let lut: Vec<_> = (0..1024)
            .map(|i| {
                let pq = encode.encode.eval(f64::from(i) / 1023. * encode.linear_max);
                (pq * 65535.).round() / 65535.
            })
            .collect();
        let sample_lut = |u: f64| {
            let pos = u.clamp(0., 1.) * 1023.;
            let i = (pos as usize).min(1022);
            lut[i] + (lut[i + 1] - lut[i]) * (pos - i as f64)
        };

        for rgb in [
            [0., 0., 0.],
            [0.01, 0.01, 0.01],
            [1., 1., 1.],
            [2.5375, 2.5375, 2.5375],
            [6., 6., 6.],
            [1., 0., 0.],
            [0., 1., 0.],
            [0., 0., 1.],
            [4., 0.5, 0.1],
            // A negative scRGB channel can still map wholly inside BT.2020; do not
            // clamp it before converting the gamut.
            [-0.25, 1., 0.25],
        ] {
            let (r, g, b) = bt709_to_bt2020(rgb[0], rgb[1], rgb[2]);
            for (row, channel) in [r, g, b].into_iter().enumerate() {
                let u = (0..3)
                    .map(|col| ctm[row * 4 + col] * f64::from(rgb[col]) * linear.multiplier)
                    .sum::<f64>()
                    + ctm[row * 4 + 3];
                assert!((0. ..=1.).contains(&u), "sample must not clip: {rgb:?}");
                // scRGB 1.0 is 80 nits, with reference white adjusted from 203 to 200.
                let expected = f64::from(pq_encode(channel * (80. / 10000. * 200. / 203.)));
                let exact = encode.encode.eval(u * encode.linear_max);
                assert!((exact - expected).abs() < 0.00002, "{rgb:?}, channel {row}");
                // Allow 2.6 ten-bit PQ codes for the low-luminance samples; brighter
                // samples have much less error from the coarse linear-light LUT.
                assert!(
                    (sample_lut(u) - expected).abs() < 0.0025,
                    "{rgb:?}, channel {row}: LUT {}, shader {expected}",
                    sample_lut(u)
                );
            }
        }

        // The first interval spans about 0.54 nits. Interpolation here crushes shadows;
        // it cannot explain an overall lift of black or a washed-out image.
        assert_eq!(sample_lut(0.), 0.);
        for nits in [0.01, 0.05, 0.1, 0.25] {
            let expected = f64::from(pq_encode((nits / 10000.) as f32));
            assert!(sample_lut(nits / peak) < expected);
        }
    }

    #[test]
    fn content_color_classification() {
        use smithay::wayland::color::management::PrimariesOption;

        assert_eq!(
            ContentColor::from_description(None),
            ContentColor::default()
        );
        assert_eq!(
            ContentColor::from_description(Some(ImageDescription::SRGB)),
            ContentColor::Sdr {
                gamut: ContentGamut::Srgb
            }
        );

        // Windows scRGB: 1.0 = 80 cd/m² with a 203 cd/m² reference white.
        assert_eq!(
            ContentColor::from_description(Some(ImageDescription::WINDOWS_SCRGB)),
            ContentColor::Linear {
                gamut: ContentGamut::Srgb,
                max_lum: 80,
                ref_lum: 203,
            }
        );

        // A parametric ext_linear + sRGB description (Mesa's WSI mapping for
        // VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT) with default luminances.
        let mesa_scrgb = ImageDescription {
            transfer: CmTransferFunction::ExtLinear,
            ..ImageDescription::SRGB
        };
        assert_eq!(
            ContentColor::from_description(Some(mesa_scrgb)),
            ContentColor::Linear {
                gamut: ContentGamut::Srgb,
                max_lum: 80,
                ref_lum: 80,
            }
        );

        // BT.2020 linear content skips the 709 -> 2020 conversion.
        let bt2020_linear = ImageDescription {
            transfer: CmTransferFunction::ExtLinear,
            primaries: PrimariesOption {
                named: Some(CmPrimaries::Bt2020),
                values: None,
            },
            ..ImageDescription::SRGB
        };
        assert!(matches!(
            ContentColor::from_description(Some(bt2020_linear)),
            ContentColor::Linear {
                gamut: ContentGamut::Bt2020,
                ..
            }
        ));

        // Parametric PQ without a declared content peak uses the PQ ceiling on SDR outputs.
        let pq = ImageDescription {
            transfer: CmTransferFunction::St2084Pq,
            primaries: PrimariesOption {
                named: Some(CmPrimaries::Bt2020),
                values: None,
            },
            ..ImageDescription::SRGB
        };
        assert_eq!(
            ContentColor::from_description(Some(pq)),
            ContentColor::HdrPq {
                gamut: ContentGamut::Bt2020,
                peak: HdrPeak::Unspecified(10_000),
                ref_lum: 203,
            }
        );
        // Windows-BT.2100 content is display-referred and exempt from tone mapping.
        assert_eq!(
            ContentColor::from_description(Some(ImageDescription::WINDOWS_BT2100)),
            ContentColor::HdrPq {
                gamut: ContentGamut::Bt2020,
                peak: HdrPeak::DisplayReferred,
                ref_lum: 203,
            }
        );

        // Explicit content light level information tightens the tone mapping bound.
        let pq_mastered = ImageDescription {
            max_cll: Some(1_000),
            mastering_luminance: Some((0, 4_000)),
            ..pq
        };
        assert_eq!(
            ContentColor::from_description(Some(pq_mastered)),
            ContentColor::HdrPq {
                gamut: ContentGamut::Bt2020,
                peak: HdrPeak::Known(1_000),
                ref_lum: 203,
            }
        );
        let pq_mastered_no_cll = ImageDescription {
            mastering_luminance: Some((0, 4_000)),
            ..pq
        };
        assert_eq!(
            ContentColor::from_description(Some(pq_mastered_no_cll)),
            ContentColor::HdrPq {
                gamut: ContentGamut::Bt2020,
                peak: HdrPeak::Known(4_000),
                ref_lum: 203,
            }
        );

        // PQ in a Display-P3 container keeps its custom gamut for conversion.
        let p3_chroma = Chromaticities::from_named(CmPrimaries::DisplayP3);
        let pq_p3 = ImageDescription {
            transfer: CmTransferFunction::St2084Pq,
            primaries: PrimariesOption {
                named: Some(CmPrimaries::DisplayP3),
                values: None,
            },
            ..ImageDescription::SRGB
        };
        assert_eq!(
            ContentColor::from_description(Some(pq_p3)),
            ContentColor::HdrPq {
                gamut: ContentGamut::Custom(p3_chroma),
                peak: HdrPeak::Unspecified(10_000),
                ref_lum: 203,
            }
        );

        // Raw chromaticities equal to a known named set normalize to the named gamut.
        let raw_srgb = ImageDescription {
            primaries: PrimariesOption {
                named: None,
                values: Some(Chromaticities::from_named(CmPrimaries::Srgb)),
            },
            ..ImageDescription::SRGB
        };
        assert_eq!(
            ContentColor::from_description(Some(raw_srgb)),
            ContentColor::Sdr {
                gamut: ContentGamut::Srgb
            }
        );

        // An SDR transfer in a BT.2020 container is wide-gamut SDR, not HDR.
        let wide_sdr = ImageDescription {
            primaries: PrimariesOption {
                named: Some(CmPrimaries::Bt2020),
                values: None,
            },
            ..ImageDescription::SRGB
        };
        assert_eq!(
            ContentColor::from_description(Some(wide_sdr)),
            ContentColor::Sdr {
                gamut: ContentGamut::Bt2020
            }
        );
    }

    #[test]
    fn scanout_transforms_mirror_the_shaders() {
        use smithay::backend::drm::Curve1DType;

        let srgb = ContentGamut::Srgb;
        let bt2020 = ContentGamut::Bt2020;

        // An output without EDID luminance information: the PQ ceiling, no tone mapping.
        let peak = 10_000.;

        // SDR on an HDR output: gamma 2.2 decode, reference white at 203 cd/m² = a gain of
        // 203/80 on the PQ-125 linear scale, 709 -> 2020, PQ encode.
        let sdr =
            scanout_color_transform(ContentColor::Sdr { gamut: srgb }, true, 203., peak).unwrap();
        assert_eq!(sdr.decode, Some(Curve1DType::Gamma22));
        assert!((sdr.multiplier - 2.5375).abs() < 1e-9);
        assert_eq!(sdr.ctm, Some(mat3_to_ctm(BT709_TO_BT2020)));
        assert_eq!(sdr.encode, Some(Curve1DType::Pq125InvEotf));

        // BT.2020-container PQ on an HDR output passes through numerically, like the shaders.
        let pq_2020 = ContentColor::HdrPq {
            gamut: bt2020,
            peak: HdrPeak::Known(10_000),
            ref_lum: 203,
        };
        assert!(scanout_color_transform(pq_2020, true, 203., peak)
            .unwrap()
            .is_identity());

        // Changing SDR/reference brightness scales HDR PQ content in linear light.
        let pq_203 = ContentColor::HdrPq {
            gamut: bt2020,
            peak: HdrPeak::Known(10_000),
            ref_lum: 203,
        };
        let dimmed = scanout_color_transform(pq_203, true, 100., peak).unwrap();
        assert_eq!(dimmed.decode, Some(Curve1DType::Pq125Eotf));
        assert!((dimmed.multiplier - 100. / 203.).abs() < 1e-9);
        assert_eq!(dimmed.ctm, None);
        assert_eq!(dimmed.encode, Some(Curve1DType::Pq125InvEotf));
        // ... and anything on an SDR output that is already SDR needs no transform.
        assert!(
            scanout_color_transform(ContentColor::Sdr { gamut: srgb }, false, 203., 203.)
                .unwrap()
                .is_identity()
        );

        // PQ in a Display-P3 container on an HDR output: decode, convert, re-encode.
        let p3 = ContentGamut::Custom(Chromaticities::from_named(CmPrimaries::DisplayP3));
        let pq_p3 = scanout_color_transform(
            ContentColor::HdrPq {
                gamut: p3,
                peak: HdrPeak::Known(10_000),
                ref_lum: 203,
            },
            true,
            203.,
            peak,
        )
        .unwrap();
        assert_eq!(pq_p3.decode, Some(Curve1DType::Pq125Eotf));
        assert_eq!(pq_p3.multiplier, 1.0);
        assert_eq!(pq_p3.encode, Some(Curve1DType::Pq125InvEotf));
        let ctm = pq_p3.ctm.unwrap();
        // Display-P3 and BT.2020 share the D65 white point: rows sum to 1.
        for row in 0..3 {
            let sum: f64 = ctm[row * 4..row * 4 + 3].iter().sum();
            assert!((sum - 1.0).abs() < 1e-6, "row {row} sums to {sum}");
            assert_eq!(ctm[row * 4 + 3], 0.0);
        }

        // Windows scRGB on an HDR output: already linear at 1.0 = 80 cd/m², which is
        // exactly the PQ-125 scale, so only the gamut conversion and the PQ encode remain.
        let scrgb = scanout_color_transform(
            ContentColor::Linear {
                gamut: srgb,
                max_lum: 80,
                ref_lum: 203,
            },
            true,
            203.,
            peak,
        )
        .unwrap();
        assert_eq!(scrgb.decode, None);
        assert_eq!(scrgb.multiplier, 1.0);
        assert_eq!(scrgb.ctm, Some(mat3_to_ctm(BT709_TO_BT2020)));
        assert_eq!(scrgb.encode, Some(Curve1DType::Pq125InvEotf));

        // BT.2020 extended-linear content skips the gamut conversion.
        let linear_2020 = scanout_color_transform(
            ContentColor::Linear {
                gamut: bt2020,
                max_lum: 80,
                ref_lum: 203,
            },
            true,
            203.,
            peak,
        )
        .unwrap();
        assert_eq!(linear_2020.ctm, None);

        // Display-referred PQ content on an SDR output (exempt from tone mapping): decode,
        // anchor 203 cd/m² to display white, 2020 -> 709, gamma encode (clamping the
        // headroom away).
        let pq_on_sdr = scanout_color_transform(
            ContentColor::HdrPq {
                gamut: bt2020,
                peak: HdrPeak::DisplayReferred,
                ref_lum: 203,
            },
            false,
            203.,
            203.,
        )
        .unwrap();
        assert_eq!(pq_on_sdr.decode, Some(Curve1DType::Pq125Eotf));
        assert!((pq_on_sdr.multiplier - 80. / 203.).abs() < 1e-9);
        assert_eq!(pq_on_sdr.ctm, Some(mat3_to_ctm(BT2020_TO_BT709)));
        assert_eq!(pq_on_sdr.encode, Some(Curve1DType::Gamma22Inv));

        // scRGB on an SDR output: reference white (203) anchored to display white.
        let scrgb_on_sdr = scanout_color_transform(
            ContentColor::Linear {
                gamut: srgb,
                max_lum: 80,
                ref_lum: 203,
            },
            false,
            203.,
            203.,
        )
        .unwrap();
        assert_eq!(scrgb_on_sdr.decode, None);
        assert!((scrgb_on_sdr.multiplier - 80. / 203.).abs() < 1e-9);
        assert_eq!(scrgb_on_sdr.ctm, None);
        assert_eq!(scrgb_on_sdr.encode, Some(Curve1DType::Gamma22Inv));

        // Rows of the built-in matrices sum to ~1 (white maps to white).
        for row in 0..3 {
            let sum: f64 = BT709_TO_BT2020[row * 3..row * 3 + 3].iter().sum();
            assert!((sum - 1.0).abs() < 1e-4, "row {row} sums to {sum}");
            let sum: f64 = BT2020_TO_BT709[row * 3..row * 3 + 3].iter().sum();
            assert!((sum - 1.0).abs() < 1e-4, "row {row} sums to {sum}");
        }
    }

    #[test]
    fn hlg_calibration_is_independent_of_content_light_level() {
        let desc = ImageDescription {
            transfer: CmTransferFunction::Hlg,
            ..ImageDescription::SRGB
        };
        for (max_cll, peak) in [(None, 1000), (Some(0), 1000), (Some(400), 400)] {
            let color = ContentColor::from_description(Some(ImageDescription { max_cll, ..desc }));
            assert_eq!(
                color,
                ContentColor::Hlg {
                    gamut: ContentGamut::Srgb,
                    max_lum: 1000,
                    ref_lum: 203,
                    peak: HdrPeak::Known(peak),
                }
            );
            let p = FrameBlendState::values_for_content(true, 406. / 10000., 1000., color);
            assert_eq!(p.hlg_scale, 0.1);
            assert!((p.hdr_ref_scale - 2.).abs() < 1e-5);
            assert_eq!(p.tonemap, f32::from(peak == 1000));
            assert_eq!(p.pq_gamut, 0.);
        }
        let color = ContentColor::from_description(Some(ImageDescription {
            luminances: Some((0, 2000, 406)),
            ..desc
        }));
        let p = FrameBlendState::values_for_content(true, 203. / 10000., 1000., color);
        assert_eq!(p.hlg_scale, 0.2);
        assert!((p.hdr_ref_scale - 0.5).abs() < 1e-5);
        assert_eq!(p.tonemap, 0.);
    }

    #[test]
    fn pq_passthrough_follows_reference_luminance() {
        let pq = |ref_lum| ContentColor::HdrPq {
            gamut: ContentGamut::Bt2020,
            peak: HdrPeak::Known(1_000),
            ref_lum,
        };

        // BT.2020 PQ content within the output peak and at its reference white keeps passing
        // through numerically: nothing to convert, tone map or rescale.
        assert!(!hdr_ref_scale_needed(203. / 10000., 203));
        let same = FrameBlendState::values_for_content(true, 203. / 10000., 1_000., pq(203));
        assert!((same.hdr_ref_scale - 1.).abs() < 0.00001);
        assert_eq!(same.pq_gamut, 0.0);
        assert_eq!(same.use_gamut, 0.0);
        assert_eq!(same.tonemap, 0.0);

        // Dimming the output's reference luminance scales that otherwise-untransformed
        // content in linear light, like the scanout transform's multiplier does.
        assert!(hdr_ref_scale_needed(100. / 10000., 203));
        let dimmed = FrameBlendState::values_for_content(true, 100. / 10000., 1_000., pq(203));
        assert!((dimmed.hdr_ref_scale - 100. / 203.).abs() < 0.0001);
        assert_eq!(dimmed.pq_gamut, 0.0);
        assert_eq!(dimmed.tonemap, 0.0);
        let scanout = scanout_color_transform(pq(203), true, 100., 1_000.).unwrap();
        assert!((scanout.multiplier - f64::from(dimmed.hdr_ref_scale)).abs() < 0.0001);

        // SDR capture frames get the same rescale, so a screencast matches the screen.
        let sdr = FrameBlendState::values_for_content(false, 100. / 10000., 100., pq(203));
        assert_eq!(sdr.hdr_to_sdr, 1.0);
        assert!((sdr.hdr_ref_scale - 100. / 203.).abs() < 0.0001);
    }

    #[test]
    fn pq_without_content_peak_skips_hdr_tone_mapping() {
        let pq = ImageDescription {
            transfer: CmTransferFunction::St2084Pq,
            primaries: PrimariesOption {
                named: Some(CmPrimaries::Bt2020),
                values: None,
            },
            ..ImageDescription::SRGB
        };

        for max_cll in [None, Some(0)] {
            let color = ContentColor::from_description(Some(ImageDescription { max_cll, ..pq }));
            let hdr = FrameBlendState::values_for_content(true, 200. / 10000., 554., color);
            assert_eq!(hdr.tonemap, 0.0);
            assert!((hdr.hdr_ref_scale - 200. / 203.).abs() < 0.0001);
            let scanout = scanout_color_transform(color, true, 200., 554.).unwrap();
            assert!((scanout.multiplier - 200. / 203.).abs() < 0.0001);

            let sdr = FrameBlendState::values_for_content(false, 203. / 10000., 203., color);
            assert_eq!(sdr.hdr_to_sdr, 1.0);
            assert_eq!(sdr.tonemap, 1.0);
            assert_eq!(scanout_color_transform(color, false, 203., 203.), None);
        }

        let mastered = ContentColor::from_description(Some(ImageDescription {
            max_cll: Some(0),
            mastering_luminance: Some((50, 1_000)),
            ..pq
        }));
        let hdr = FrameBlendState::values_for_content(true, 200. / 10000., 554., mastered);
        assert_eq!(hdr.tonemap, 1.0);
        assert_eq!(scanout_color_transform(mastered, true, 200., 554.), None);
    }

    #[test]
    fn tone_mapping_follows_the_scaled_peak() {
        let pq = |max_lum| ContentColor::HdrPq {
            gamut: ContentGamut::Bt2020,
            peak: HdrPeak::Known(max_lum),
            ref_lum: 203,
        };

        // 1000-nit content on an 800-nit output tone maps at the content's own reference
        // white, both composited and (by denial) on the scanout path.
        let plain = FrameBlendState::values_for_content(true, 203. / 10000., 800., pq(1_000));
        assert_eq!(plain.tonemap, 1.0);
        assert_eq!(scanout_color_transform(pq(1_000), true, 203., 800.), None);

        // Dimming the output reference luminance to 100 scales that peak to ~493 cd/m²,
        // which fits in the output: no tone mapping, and scanout is allowed again.
        let dimmed = FrameBlendState::values_for_content(true, 100. / 10000., 800., pq(1_000));
        assert_eq!(dimmed.tonemap, 0.0);
        assert!(scanout_color_transform(pq(1_000), true, 100., 800.).is_some());

        // Raising it tone maps content that fits at the default reference: 500 cd/m² scaled
        // by 406/203 peaks at 1000, above the output.
        let raised = FrameBlendState::values_for_content(true, 406. / 10000., 800., pq(500));
        assert_eq!(raised.tonemap, 1.0);
        assert_eq!(scanout_color_transform(pq(500), true, 406., 800.), None);
        // ... and the curve is derived from that scaled peak, not the declared 500.
        let expected = tonemap_curve_v(1_000. / 406., 800. / 406.);
        assert!((f64::from(raised.tm_v) - expected).abs() < 1e-4);
    }

    #[test]
    fn tone_mapped_content_is_denied_scanout() {
        let bt2020 = ContentGamut::Bt2020;
        let pq = |peak| ContentColor::HdrPq {
            gamut: bt2020,
            peak,
            ref_lum: 203,
        };

        // PQ content brighter than the sink's EDID peak is tone mapped during composition;
        // no parametric plane pipeline can express the curve, so scanout must be denied.
        assert_eq!(
            scanout_color_transform(pq(HdrPeak::Known(10_000)), true, 203., 800.),
            None
        );
        assert_eq!(
            scanout_color_transform(pq(HdrPeak::Known(1_000)), true, 203., 800.),
            None
        );
        // Content within the peak scans out.
        assert!(
            scanout_color_transform(pq(HdrPeak::Known(750)), true, 203., 800.)
                .unwrap()
                .is_identity()
        );
        // A tiny overshoot is clipping territory, not tone mapping (the eta slack).
        assert!(
            scanout_color_transform(pq(HdrPeak::Known(800)), true, 203., 800.)
                .unwrap()
                .is_identity()
        );
        // Display-referred (Windows-BT.2100) content is exempt.
        assert!(
            scanout_color_transform(pq(HdrPeak::DisplayReferred), true, 203., 800.)
                .unwrap()
                .is_identity()
        );

        // On SDR outputs the peak is the reference white, so regular PQ content is always
        // tone mapped (and composited).
        assert_eq!(
            scanout_color_transform(pq(HdrPeak::Known(10_000)), false, 203., 203.),
            None
        );

        // SDR and extended-linear content is never tone mapped.
        assert!(
            scanout_color_transform(ContentColor::Sdr { gamut: bt2020 }, true, 203., 800.)
                .is_some()
        );
        assert!(scanout_color_transform(
            ContentColor::Linear {
                gamut: bt2020,
                max_lum: 1_000,
                ref_lum: 203,
            },
            true,
            203.,
            800.,
        )
        .is_some());
    }

    #[test]
    fn tonemap_curve_hits_the_output_range() {
        // f(l) = l * (1 + l*v) / (1 + l) with v solved for f(input_range) = output_range.
        let f = |l: f64, v: f64| l * (1. + l * v) / (1. + l);

        for (max_in, ref_lum, max_out) in [
            (10_000., 203., 203.),  // HDR -> SDR
            (10_000., 203., 800.),  // PQ ceiling -> 800-nit sink
            (4_000., 203., 1_000.), // mastered content -> capable sink
            (1_000., 100., 400.),   // dim reference white
        ] {
            let input_range = max_in / ref_lum;
            let output_range = max_out / ref_lum;
            let v = tonemap_curve_v(input_range, output_range);

            // The peak maps exactly onto the output peak.
            assert!((f(input_range, v) - output_range).abs() < 1e-9);
            // Black stays black and the curve never brightens.
            assert_eq!(f(0., v), 0.);
            for i in 1..=100 {
                let l = input_range * f64::from(i) / 100.;
                assert!(f(l, v) <= l * (1. + 1e-9), "f({l}) = {} > {l}", f(l, v));
            }
            // Reference white dims by at most half.
            assert!(f(1., v) >= 0.5 - 1e-9);
        }
    }

    #[test]
    fn srgb_to_pq_reference_values() {
        let scale = (203. / 10000.) as f32;

        // Opaque white at reference luminance 203 cd/m²: PQ(0.0203) ≈ 0.5806.
        let white = srgb_to_pq(Color32F::new(1., 1., 1., 1.), scale);
        assert!((white.r() - 0.5806).abs() < 0.002, "got {}", white.r());
        // BT.709 white maps to BT.2020 white (rows sum to 1) => neutral stays neutral.
        assert!((white.r() - white.g()).abs() < 0.0005);
        assert!((white.g() - white.b()).abs() < 0.0005);

        // Black stays (essentially) black — PQ(0) is ~4e-7 — and alpha is preserved.
        let black = srgb_to_pq(Color32F::new(0., 0., 0., 0.5), scale);
        assert!(black.r() < 1e-6, "got {}", black.r());
        assert_eq!(black.a(), 0.5);

        // Premultiplied 50% white: unpremultiplied value is 1.0, so the encoded result is
        // the white point rescaled by alpha.
        let half = srgb_to_pq(Color32F::new(0.5, 0.5, 0.5, 0.5), scale);
        assert!((half.r() - white.r() * 0.5).abs() < 0.0005);
    }

    #[test]
    fn srgb_to_linear_encoder_matches_exact_conversion() {
        let scale = (203. / 1000.) as f32;
        let encoder = SrgbToPqEncoder::new_linear(scale);

        let alphas = [1u8, 17, 128, 254, 255];
        let mut pixels = Vec::new();
        for a in alphas {
            for v in (0u16..=255).step_by(15).map(|v| v as u8) {
                pixels.push([v.min(a), (v / 2).min(a), (255 - v).min(a), a]);
            }
        }
        let mut buf = pixels.iter().flatten().copied().collect::<Vec<u8>>();
        encoder.apply(
            &mut buf,
            (pixels.len() * 4) as u32,
            (pixels.len() as u32, 1),
        );

        for (px, out) in pixels.iter().zip(buf.chunks_exact(4)) {
            let a = f32::from(px[3]) / 255.;
            let lin = |c: u8| (f32::from(c) / 255. / a).powf(2.2);
            let (r, g, b) = bt709_to_bt2020(lin(px[2]), lin(px[1]), lin(px[0]));
            let expected = |c: f32| (c * scale * a * 255.).round().clamp(0., 255.) as u8;
            let expected = [expected(b), expected(g), expected(r), px[3]];
            for (o, e) in out.iter().zip(expected) {
                assert!(
                    o.abs_diff(e) <= 1,
                    "{px:?}: got {out:?}, expected {expected:?}"
                );
            }
        }

        // sRGB white lands at reference / peak luminance of the normalized range.
        let mut white = [255u8, 255, 255, 255];
        encoder.apply(&mut white, 4, (1, 1));
        assert_eq!(white[0], (0.203f32 * 255.).round() as u8);
    }

    #[test]
    fn srgb_to_pq_encoder_matches_exact_encode() {
        // The exact per-pixel encode the LUTs replace.
        fn reference(px: [u8; 4], scale: f32) -> [u8; 4] {
            let color = Color32F::new(
                f32::from(px[2]) / 255.,
                f32::from(px[1]) / 255.,
                f32::from(px[0]) / 255.,
                f32::from(px[3]) / 255.,
            );
            let color = srgb_to_pq(color, scale);
            [
                (color.b() * 255.).round().clamp(0., 255.) as u8,
                (color.g() * 255.).round().clamp(0., 255.) as u8,
                (color.r() * 255.).round().clamp(0., 255.) as u8,
                px[3],
            ]
        }

        for scale in [(203. / 10000.) as f32, (600. / 10000.) as f32, 1.] {
            let encoder = SrgbToPqEncoder::new(scale);

            // A sweep of channel values and alphas, including invalid premultiplied pixels
            // (channel > alpha) and a stride larger than the row.
            let alphas = [0u8, 1, 3, 17, 64, 128, 200, 254, 255];
            let values = (0u16..=255).step_by(5).map(|v| v as u8);
            let mut pixels = Vec::new();
            for a in alphas {
                for v in values.clone() {
                    pixels.push([v, v.wrapping_mul(3), v / 2, a]);
                    pixels.push([v, 255 - v, v.wrapping_add(97), a]);
                }
            }

            let width = 16;
            let stride = width * 4 + 12;
            let height = pixels.len().div_ceil(width);
            pixels.resize(height * width, [0; 4]);
            let mut buf = vec![0u8; height * stride];
            for (i, px) in pixels.iter().enumerate() {
                let off = (i / width) * stride + (i % width) * 4;
                buf[off..off + 4].copy_from_slice(px);
            }

            let mut encoded = buf.clone();
            encoder.apply(&mut encoded, stride as u32, (width as u32, height as u32));

            for (i, px) in pixels.iter().enumerate() {
                let off = (i / width) * stride + (i % width) * 4;
                let got: [u8; 4] = encoded[off..off + 4].try_into().unwrap();
                let want = reference(*px, scale);
                for c in 0..4 {
                    assert!(
                        got[c].abs_diff(want[c]) <= 1,
                        "scale {scale}: pixel {px:?} channel {c}: got {}, want {}",
                        got[c],
                        want[c],
                    );
                }
            }

            // Padding between rows is untouched.
            for row in 0..height {
                let pad = &encoded[row * stride + width * 4..(row + 1) * stride];
                assert!(pad.iter().all(|&b| b == 0));
            }
        }
    }
}
