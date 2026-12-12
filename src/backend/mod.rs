use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use niri_config::output::HdrSignal;
use niri_config::{Config, ModKey};
use smithay::backend::allocator::dmabuf::Dmabuf;
use smithay::backend::drm::DrmNode;
use smithay::backend::renderer::gles::GlesRenderer;
use smithay::output::Output;
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface;
use smithay::wayland::color::management::ImageDescription;

use crate::niri::Niri;
use crate::utils::id::IdCounter;

pub mod tty;
pub use tty::Tty;

pub mod tty_renderer;

pub mod winit;
pub use winit::Winit;

pub mod headless;
pub use headless::Headless;

#[allow(clippy::large_enum_variant)]
pub enum Backend {
    Tty(Tty),
    Winit(Winit),
    Headless(Headless),
}

/// The primary renderer of a backend.
#[allow(clippy::large_enum_variant)]
pub enum PrimaryRenderer<'render> {
    Tty(crate::backend::tty_renderer::TtyRenderer<'render>),
    Gles(&'render mut GlesRenderer),
}

/// Runs a closure-like body with the backend's primary renderer, monomorphizing it over
/// the possible renderer types (all implementing `NiriRenderer`).
#[macro_export]
macro_rules! with_primary_renderer_any {
    ($backend:expr, |$renderer:ident| $body:expr) => {
        match $backend.primary_renderer() {
            Some($crate::backend::PrimaryRenderer::Tty(mut renderer)) => {
                let $renderer = &mut renderer;
                Some($body)
            }
            Some($crate::backend::PrimaryRenderer::Gles(renderer)) => {
                let $renderer = renderer;
                Some($body)
            }
            None => None,
        }
    };
}

/// Runs a body with the renderer used to composite an output. With no output,
/// uses the primary renderer (for example, for windows on a disconnected output).
#[macro_export]
macro_rules! with_output_renderer_any {
    ($backend:expr, $output:expr, |$renderer:ident| $body:expr) => {
        match $backend.renderer_for_output($output) {
            Some($crate::backend::PrimaryRenderer::Tty(mut renderer)) => {
                let $renderer = &mut renderer;
                Some($body)
            }
            Some($crate::backend::PrimaryRenderer::Gles(renderer)) => {
                let $renderer = renderer;
                Some($body)
            }
            None => None,
        }
    };
}

/// Updates resources on every GPU used for compositing, including outputs that
/// were initialized with a different GPU from the primary renderer.
#[macro_export]
macro_rules! with_all_renderers_any {
    ($backend:expr, |$renderer:ident| $body:expr) => {
        match &mut $backend {
            $crate::backend::Backend::Tty(tty) => {
                tty.for_each_renderer(|$renderer| $body);
            }
            backend => {
                $crate::with_primary_renderer_any!(backend, |$renderer| $body);
            }
        }
    };
}

/// HDR capabilities of an output, inserted into the [`Output`]'s user data by the backend.
///
/// `supported` requires the DRM connector to expose the `Colorspace` (with BT2020_RGB) and
/// `HDR_OUTPUT_METADATA` properties, and the sink's EDID to advertise the PQ EOTF. On backends
/// without HDR support (winit, headless) the user data entry is absent, which reads as
/// unsupported.
#[derive(Debug, Clone, Copy, Default)]
pub struct OutputHdrCaps {
    pub supported: bool,
    /// Desired content max luminance from the EDID, in cd/m² (0 = not provided).
    pub max_luminance: u16,
    /// Desired content min luminance from the EDID, in 0.0001 cd/m² units (0 = not provided).
    pub min_luminance: u16,
    /// Desired content max frame-average luminance from the EDID, in cd/m² (0 = not provided).
    pub max_frame_avg_luminance: u16,
}

impl OutputHdrCaps {
    pub(crate) fn get(output: &Output) -> Option<Self> {
        output
            .user_data()
            .get::<Mutex<Self>>()
            .map(|caps| *caps.lock().unwrap())
            .or_else(|| output.user_data().get::<Self>().copied())
    }

    /// Refresh the sink's capabilities without replacing the Wayland output or changing
    /// the image description of the last submitted frame.
    pub(crate) fn set(self, output: &Output) {
        output
            .user_data()
            .insert_if_missing_threadsafe(|| Mutex::new(self));
        *output
            .user_data()
            .get::<Mutex<Self>>()
            .unwrap()
            .lock()
            .unwrap() = self;
    }

    /// Applies the `peak-luminance` override from the output's HDR config, if any.
    pub fn with_peak_luminance(self, peak_luminance: Option<f64>) -> Self {
        let Some(peak) = peak_luminance else {
            return self;
        };
        let (max_luminance, max_frame_avg_luminance) =
            override_peak_luminance(peak, self.max_frame_avg_luminance);
        Self {
            max_luminance,
            max_frame_avg_luminance,
            ..self
        }
    }
}

/// Carry the staged signal and peak setting with the pixels. Two frames can have
/// identical PQ descriptions even when those settings changed between submissions.
#[derive(Debug, Clone, Copy)]
pub(crate) struct FrameColor {
    pub description: ImageDescription,
    pub signal: Option<HdrSignal>,
    pub peak_override: Option<f64>,
    /// Actual blend space after probing the render target, before PQ encoding.
    pub linear_blending: bool,
}

/// The color state of the last frame successfully committed by the backend.
///
/// Unlike HDR capabilities and preferences, this describes accepted output state. Backends
/// with an asynchronous or fallible commit must keep the previous value until the new frame
/// is accepted. Backends without this entry use niri's configured blend-space model.
#[derive(Debug)]
pub struct OutputColorState(Mutex<FrameColor>);

impl OutputColorState {
    pub fn committed(output: &Output) -> Option<ImageDescription> {
        Self::committed_frame(output).map(|frame| frame.description)
    }

    pub(crate) fn committed_frame(output: &Output) -> Option<FrameColor> {
        output
            .user_data()
            .get::<Self>()
            .map(|state| *state.0.lock().unwrap())
    }

    /// Initialize or publish a description without a known HDR target.
    pub fn set_committed(output: &Output, description: ImageDescription) {
        Self::set_committed_frame(
            output,
            FrameColor {
                description,
                signal: None,
                peak_override: None,
                linear_blending: false,
            },
        );
    }

    /// Do not call this for a staged state or a successful TEST_ONLY request.
    pub(crate) fn set_committed_frame(output: &Output, mut frame: FrameColor) {
        // A player can use the display target even when the compositor blends in PQ.
        if frame.signal != Some(HdrSignal::LowLatencyDolbyVision) {
            frame.description.mastering_primaries = None;
        }
        output
            .user_data()
            .insert_if_missing_threadsafe(|| Self(Mutex::new(frame)));
        *output.user_data().get::<Self>().unwrap().0.lock().unwrap() = frame;
    }
}

/// The (max, max frame-average) luminance pair for a configured peak luminance: the peak
/// replaces the max luminance, and caps the frame-average luminance, which can't exceed it.
pub fn override_peak_luminance(peak: f64, max_frame_avg_luminance: u16) -> (u16, u16) {
    let peak = peak.round().clamp(1., f64::from(u16::MAX)) as u16;
    let frame_avg = if max_frame_avg_luminance > 0 {
        max_frame_avg_luminance.min(peak)
    } else {
        0
    };
    (peak, frame_avg)
}

#[derive(PartialEq, Eq)]
pub enum RenderResult {
    /// The frame was submitted to the backend for presentation.
    Submitted,
    /// Rendering succeeded, but there was no damage.
    NoDamage,
    /// No frame was submitted, but the backend scheduled a retry.
    Retry,
    /// The frame was not rendered and submitted, due to an error or otherwise.
    Skipped,
}

pub type IpcOutputMap = HashMap<OutputId, niri_ipc::Output>;

static OUTPUT_ID_COUNTER: IdCounter = IdCounter::new();

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct OutputId(u64);

impl OutputId {
    fn next() -> OutputId {
        OutputId(OUTPUT_ID_COUNTER.next())
    }

    pub fn get(self) -> u64 {
        self.0
    }
}

impl Backend {
    pub fn init(&mut self, niri: &mut Niri) {
        let _span = tracy_client::span!("Backend::init");
        match self {
            Backend::Tty(tty) => tty.init(niri),
            Backend::Winit(winit) => winit.init(niri),
            Backend::Headless(headless) => headless.init(niri),
        }
    }

    pub fn seat_name(&self) -> String {
        match self {
            Backend::Tty(tty) => tty.seat_name(),
            Backend::Winit(winit) => winit.seat_name(),
            Backend::Headless(headless) => headless.seat_name(),
        }
    }

    pub fn with_primary_renderer<T>(
        &mut self,
        f: impl FnOnce(&mut GlesRenderer) -> T,
    ) -> Option<T> {
        match self {
            Backend::Tty(tty) => tty.with_primary_renderer(f),
            Backend::Winit(winit) => winit.with_primary_renderer(f),
            Backend::Headless(headless) => headless.with_primary_renderer(f),
        }
    }

    /// DRM render node of the primary renderer, if it has one.
    ///
    /// This is the node clients should allocate dma-bufs on for the primary renderer to import
    /// and render into them directly.
    pub fn primary_render_node(&mut self) -> Option<DrmNode> {
        match self {
            Backend::Tty(tty) => tty.primary_render_node(),
            Backend::Winit(winit) => winit.primary_render_node(),
            Backend::Headless(headless) => headless.primary_render_node(),
        }
    }

    /// Returns the primary renderer, GLES or Vulkan.
    ///
    /// Use through [`with_primary_renderer_any!`](crate::with_primary_renderer_any), which
    /// monomorphizes a closure body over both renderer types.
    pub fn primary_renderer(&mut self) -> Option<PrimaryRenderer<'_>> {
        match self {
            Backend::Tty(tty) => tty.primary_renderer(),
            Backend::Winit(winit) => Some(PrimaryRenderer::Gles(winit.renderer())),
            Backend::Headless(headless) => headless.renderer().map(PrimaryRenderer::Gles),
        }
    }

    pub fn renderer_for_output(&mut self, output: Option<&Output>) -> Option<PrimaryRenderer<'_>> {
        match (self, output) {
            (Backend::Tty(tty), Some(output)) => tty.renderer_for_output(output),
            (backend, _) => backend.primary_renderer(),
        }
    }

    pub fn render_node_for_output(&mut self, output: &Output) -> Option<DrmNode> {
        match self {
            Backend::Tty(tty) => Some(tty.render_node_for_output(output)),
            backend => backend.primary_render_node(),
        }
    }

    pub fn render_on_output_device(&self) -> bool {
        matches!(self, Backend::Tty(tty) if tty.render_on_output_device())
    }

    pub fn render_status(&self, niri: &Niri) -> Vec<niri_ipc::OutputRenderStatus> {
        let mut outputs: Vec<_> = niri
            .global_space
            .outputs()
            .map(|output| match self {
                Backend::Tty(tty) => tty.render_status(output),
                Backend::Winit(_) | Backend::Headless(_) => niri_ipc::OutputRenderStatus {
                    name: output.name(),
                    render_node: None,
                    scanout_node: None,
                    cross_gpu_composition: None,
                    vrr_enabled: None,
                    hdr_enabled: None,
                    hdr_signal: None,
                    hdr_details: None,
                    last_frame: None,
                },
            })
            .collect();
        outputs.sort_unstable_by(|a, b| a.name.cmp(&b.name));
        outputs
    }

    pub fn render(
        &mut self,
        niri: &mut Niri,
        output: &Output,
        target_presentation_time: Duration,
    ) -> RenderResult {
        match self {
            Backend::Tty(tty) => tty.render(niri, output, target_presentation_time),
            Backend::Winit(winit) => winit.render(niri, output),
            Backend::Headless(headless) => headless.render(niri, output),
        }
    }

    pub fn mod_key(&self, config: &Config) -> ModKey {
        match self {
            Backend::Winit(_) => config.input.mod_key_nested.unwrap_or({
                if let Some(ModKey::Alt) = config.input.mod_key {
                    ModKey::Super
                } else {
                    ModKey::Alt
                }
            }),
            Backend::Tty(_) | Backend::Headless(_) => config.input.mod_key.unwrap_or(ModKey::Super),
        }
    }

    pub fn change_vt(&mut self, vt: i32) {
        match self {
            Backend::Tty(tty) => tty.change_vt(vt),
            Backend::Winit(_) => (),
            Backend::Headless(_) => (),
        }
    }

    pub fn suspend(&mut self) {
        match self {
            Backend::Tty(tty) => tty.suspend(),
            Backend::Winit(_) => (),
            Backend::Headless(_) => (),
        }
    }

    pub fn toggle_debug_tint(&mut self) {
        match self {
            Backend::Tty(tty) => tty.toggle_debug_tint(),
            Backend::Winit(winit) => winit.toggle_debug_tint(),
            Backend::Headless(_) => (),
        }
    }

    pub fn import_dmabuf(&mut self, dmabuf: &Dmabuf) -> bool {
        match self {
            Backend::Tty(tty) => tty.import_dmabuf(dmabuf),
            Backend::Winit(winit) => winit.import_dmabuf(dmabuf),
            Backend::Headless(headless) => headless.import_dmabuf(dmabuf),
        }
    }

    pub fn early_import(&mut self, surface: &WlSurface) {
        match self {
            Backend::Tty(tty) => tty.early_import(surface),
            Backend::Winit(_) => (),
            Backend::Headless(_) => (),
        }
    }

    pub fn ipc_outputs(&self) -> Arc<Mutex<IpcOutputMap>> {
        match self {
            Backend::Tty(tty) => tty.ipc_outputs(),
            Backend::Winit(winit) => winit.ipc_outputs(),
            Backend::Headless(headless) => headless.ipc_outputs(),
        }
    }

    #[cfg(feature = "xdp-gnome-screencast")]
    pub fn gbm_device(
        &self,
    ) -> Option<smithay::backend::allocator::gbm::GbmDevice<smithay::utils::DeviceFd>> {
        match self {
            Backend::Tty(tty) => tty.primary_gbm_device(),
            Backend::Winit(winit) => winit.gbm_device(),
            Backend::Headless(_) => None,
        }
    }

    #[cfg(feature = "xdp-gnome-screencast")]
    pub fn gbm_device_for_output(
        &self,
        output: Option<&Output>,
    ) -> Option<smithay::backend::allocator::gbm::GbmDevice<smithay::utils::DeviceFd>> {
        match (self, output) {
            (Backend::Tty(tty), Some(output)) => tty.gbm_device_for_output(output),
            (backend, _) => backend.gbm_device(),
        }
    }

    pub fn set_monitors_active(&mut self, niri: &mut Niri, active: bool) {
        match self {
            Backend::Tty(tty) => tty.set_monitors_active(niri, active),
            Backend::Winit(_) => (),
            Backend::Headless(_) => (),
        }
    }

    pub fn set_output_on_demand_vrr(&mut self, niri: &mut Niri, output: &Output, enable_vrr: bool) {
        match self {
            Backend::Tty(tty) => tty.set_output_on_demand_vrr(niri, output, enable_vrr),
            Backend::Winit(_) => (),
            Backend::Headless(_) => (),
        }
    }

    pub fn update_ignored_nodes_config(&mut self, niri: &mut Niri) {
        match self {
            Backend::Tty(tty) => tty.update_ignored_nodes_config(niri),
            Backend::Winit(_) => (),
            Backend::Headless(_) => (),
        }
    }

    pub fn on_output_config_changed(&mut self, niri: &mut Niri) {
        match self {
            Backend::Tty(tty) => tty.on_output_config_changed(niri),
            Backend::Winit(_) => (),
            Backend::Headless(_) => (),
        }
    }

    pub fn tty_checked(&mut self) -> Option<&mut Tty> {
        if let Self::Tty(v) = self {
            Some(v)
        } else {
            None
        }
    }

    pub fn tty(&mut self) -> &mut Tty {
        if let Self::Tty(v) = self {
            v
        } else {
            panic!("backend is not Tty");
        }
    }

    pub fn winit(&mut self) -> &mut Winit {
        if let Self::Winit(v) = self {
            v
        } else {
            panic!("backend is not Winit")
        }
    }

    pub fn headless(&mut self) -> &mut Headless {
        if let Self::Headless(v) = self {
            v
        } else {
            panic!("backend is not Headless")
        }
    }
}
