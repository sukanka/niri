use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::fmt::Write;
use std::iter::zip;
use std::num::NonZeroU64;
use std::ops::RangeInclusive;
use std::os::fd::{AsFd, OwnedFd};
use std::path::Path;
use std::rc::Rc;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use std::{io, mem};

use anyhow::{anyhow, bail, ensure, Context};
use bytemuck::cast_slice_mut;
use drm_ffi::drm_mode_modeinfo;
use libc::dev_t;
use niri_config::output::{HdrMode, HdrSignal, Modeline};
use niri_config::{Config, OutputName};
use niri_ipc::{HSyncPolarity, VSyncPolarity};
use smithay::backend::allocator::dmabuf::{Dmabuf, WeakDmabuf};
use smithay::backend::allocator::format::FormatSet;
use smithay::backend::allocator::gbm::{GbmAllocator, GbmBufferFlags, GbmConvertError, GbmDevice};
use smithay::backend::allocator::Fourcc;
use smithay::backend::drm::compositor::{
    DrmCompositor, FrameError, FrameFlags, PrimaryPlaneElement, RenderFrameError,
};
use smithay::backend::drm::exporter::gbm::{Error as GbmExportError, GbmFramebufferExporter};
use smithay::backend::drm::gbm::Error as GbmError;
use smithay::backend::drm::{
    ColorOpKind, ColorPipeline, Colorspace, ConnectorColorState, CtaCoordinate, DrmDevice,
    DrmDeviceFd, DrmError, DrmEvent, DrmEventMetadata, DrmEventTime, DrmNode, Eotf,
    HdmiColorFormat, HdmiLink, HdmiVsifMetadata, HdrOutputMetadata, NodeType, VrrSupport,
};
use smithay::backend::egl::context::ContextPriority;
use smithay::backend::egl::{EGLDevice, EGLDisplay};
use smithay::backend::libinput::{LibinputInputBackend, LibinputSessionInterface};
use smithay::backend::renderer::element::solid::SolidColorRenderElement;
use smithay::backend::renderer::element::{
    Id, RenderElement, RenderElementPresentationState, RenderElementStates, RenderingReason,
    UnderlyingStorage,
};
use smithay::backend::renderer::gles::GlesRenderer;
use smithay::backend::renderer::multigpu::gbm::GbmGlesBackend;
use smithay::backend::renderer::multigpu::vulkan::VulkanBackend;
use smithay::backend::renderer::multigpu::GpuManager;
use smithay::backend::renderer::{
    Bind, DebugFlags, ImportDma, ImportEgl, PresentationMode, Renderer,
};
use smithay::backend::session::libseat::LibSeatSession;
use smithay::backend::session::{Event as SessionEvent, Session};
use smithay::backend::udev::{self, UdevBackend, UdevEvent};
use smithay::backend::SwapBuffersError;
use smithay::desktop::utils::OutputPresentationFeedback;
use smithay::output::{Mode, Output, OutputModeSource, PhysicalProperties};
use smithay::reexports::calloop::timer::{TimeoutAction, Timer};
use smithay::reexports::calloop::{Dispatcher, LoopHandle, RegistrationToken};
use smithay::reexports::drm::control::atomic::AtomicModeReq;
use smithay::reexports::drm::control::dumbbuffer::DumbBuffer;
use smithay::reexports::drm::control::{
    self, connector, crtc, plane, property, AtomicCommitFlags, Device, Mode as DrmMode, ModeFlags,
    ModeTypeFlags, PlaneType, ResourceHandle,
};
use smithay::reexports::gbm::Modifier;
use smithay::reexports::input::Libinput;
use smithay::reexports::rustix::fs::OFlags;
use smithay::reexports::wayland_protocols;
use smithay::reexports::wayland_server::backend::ObjectId;
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface;
use smithay::utils::{DeviceFd, Transform};
use smithay::wayland::color::management::{
    Chromaticities, ImageDescription, Primaries as CmPrimaries,
    PrimariesOption as CmPrimariesOption, TransferFunction as CmTransferFunction,
};
use smithay::wayland::dmabuf::{DmabufFeedback, DmabufFeedbackBuilder, DmabufGlobal};
use smithay::wayland::drm_lease::{
    DrmLease, DrmLeaseBuilder, DrmLeaseRequest, DrmLeaseState, LeaseRejected,
};
use smithay::wayland::presentation::Refresh;
use smithay_drm_extras::display_info::DolbyVisionCapabilities;
use smithay_drm_extras::drm_scanner::{DrmScanEvent, DrmScanner};
use wayland_protocols::wp::linux_dmabuf::zv1::server::zwp_linux_dmabuf_feedback_v1::TrancheFlags;
use wayland_protocols::wp::presentation_time::server::wp_presentation_feedback;

use super::tty_renderer::TtyGpuManager;
use super::{
    override_peak_luminance, FrameColor, IpcOutputMap, OutputColorState, OutputHdrCaps,
    RenderResult,
};
use crate::backend::OutputId;
use crate::frame_clock::FrameClock;
use crate::niri::{Niri, RedrawState, State};
use crate::render_helpers::blend::{self, DEFAULT_REFERENCE_LUMINANCE};
use crate::render_helpers::colorimetry::target_primaries;
use crate::render_helpers::debug::draw_damage;
use crate::render_helpers::linear::TtyComposition;
use crate::render_helpers::renderer::{AsGlesRenderer, AsVulkanRenderer};
use crate::render_helpers::{resources, shaders, RenderCtx, RenderTarget};
use crate::utils::{get_monotonic_time, is_laptop_panel, logical_output, PanelOrientation};

mod hdr_caps;
mod hdr_vsif_recovery;
use hdr_caps::ConnectorHdrCaps;
use hdr_vsif_recovery::HdrVsifRecovery;

/// Scanout formats offered on SDR outputs: 8-bit only. Requesting a 10-bit framebuffer is not
/// free — some drivers (notably nvidia) hang the initial modeset when asked to scan out a 2101010
/// buffer — so outputs that did not opt into HDR stay 8-bit.
///
/// Smithay should fall back to Xrgb/Xbgr automatically if needed.
const SDR_COLOR_FORMATS: [Fourcc; 2] = [Fourcc::Argb8888, Fourcc::Abgr8888];

/// 10-bit scanout formats probed individually on HDR outputs, in order of preference. Each one
/// that works is offered ahead of the 8-bit fallbacks, which are needed so the PQ signal isn't
/// crushed.
///
/// When copying from rendering Nvidia dGPU to target iGPU, it only understands X/Abgr and not
/// X/Argb, so those come first.
const HDR_TEN_BIT_COLOR_FORMATS: [Fourcc; 4] = [
    Fourcc::Abgr2101010,
    Fourcc::Xbgr2101010,
    Fourcc::Argb2101010,
    Fourcc::Xrgb2101010,
];

pub struct Tty {
    config: Rc<RefCell<Config>>,
    session: LibSeatSession,
    udev_dispatcher: Dispatcher<'static, UdevBackend, State>,
    libinput: Libinput,
    gpu_manager: TtyGpuManager,
    // DRM node corresponding to the primary GPU. May or may not be the same as
    // primary_render_node.
    primary_node: DrmNode,
    // DRM render node corresponding to the primary GPU.
    primary_render_node: DrmNode,
    // Fixed at startup: resources and buffer imports depend on this choice.
    render_on_output_device: bool,
    // Renderers with niri's shaders and compositor resources initialized.
    initialized_render_nodes: HashSet<DrmNode>,
    // Clear import hints when their GPU disappears, without keeping client buffers alive.
    imported_dmabufs: HashSet<WeakDmabuf>,
    // Ignored DRM nodes.
    ignored_nodes: HashSet<DrmNode>,
    // Devices indexed by DRM node (not necessarily the render node).
    devices: HashMap<DrmNode, OutputDevice>,
    // The dma-buf global corresponds to the output device (the primary GPU). It is only `Some()`
    // if we have a device corresponding to the primary GPU.
    dmabuf_global: Option<DmabufGlobal>,
    // Smithay validates buffer Fourcc values against the global's original format list.
    dmabuf_global_formats: HashSet<Fourcc>,
    // The output config had changed, but the session is paused, so we need to update it on resume.
    update_output_config_on_resume: bool,
    // Whether the debug tinting is enabled.
    debug_tint: bool,
    ipc_outputs: Arc<Mutex<IpcOutputMap>>,
}

pub use super::tty_renderer::{TtyFrame, TtyFramebuffer, TtyRenderer};

#[allow(dead_code)]
pub type TtyRendererError<'render> = super::tty_renderer::TtyRendererError;

type GbmDrmCompositor =
    DrmCompositor<GbmAllocator<DeviceFd>, GbmFramebufferExporter<DeviceFd>, FrameData, DeviceFd>;
type GbmFrameError = FrameError<io::Error, GbmConvertError, GbmExportError>;

struct FrameData {
    // The lock request that produced these pixels, if still awaiting confirmation.
    lock_id: Option<ObjectId>,
    presentation_feedbacks: OutputPresentationFeedback,
    target_presentation_time: Duration,
    color_description: FrameColor,
    color_key: ColorKey,
    requested_hdr10: Option<HdrOutputMetadata>,
    render_status: FrameRenderStatus,
}

pub struct OutputDevice {
    token: RegistrationToken,
    hdr_probe_timer: Option<RegistrationToken>,
    // Can be None for display-only devices such as DisplayLink.
    render_node: Option<DrmNode>,
    drm_scanner: DrmScanner,
    surfaces: HashMap<crtc::Handle, Surface>,
    known_crtcs: HashMap<crtc::Handle, CrtcInfo>,
    // SAFETY: drop after all the objects used with them are dropped.
    // See https://github.com/Smithay/smithay/issues/1102.
    drm: DrmDevice,
    gbm: GbmDevice<DeviceFd>,
    // For display-only devices this will be the allocator from the primary device.
    allocator: GbmAllocator<DeviceFd>,

    pub drm_lease_state: Option<DrmLeaseState>,
    non_desktop_connectors: HashSet<(connector::Handle, crtc::Handle)>,
    active_leases: Vec<DrmLease>,
}

// A connected, but not necessarily enabled, crtc.
#[derive(Debug, Clone)]
pub struct CrtcInfo {
    id: OutputId,
    name: OutputName,
    // Preserve the original identity even if a duplicate falls back to its connector name.
    reported_name: String,
    replacement_name: Option<OutputName>,
}

impl CrtcInfo {
    fn new(name: OutputName) -> Self {
        Self {
            id: OutputId::next(),
            reported_name: name.format_make_model_serial_or_connector(),
            name,
            replacement_name: None,
        }
    }
}

impl OutputDevice {
    pub fn lease_request(
        &self,
        request: DrmLeaseRequest,
    ) -> Result<DrmLeaseBuilder, LeaseRejected> {
        let mut builder = DrmLeaseBuilder::new(&self.drm);
        for connector in request.connectors {
            let (_, crtc) = self
                .non_desktop_connectors
                .iter()
                .find(|(conn, _)| connector == *conn)
                .ok_or_else(|| {
                    warn!("Attempted to lease connector that is not non-desktop");
                    LeaseRejected::default()
                })?;
            builder.add_connector(connector);
            builder.add_crtc(*crtc);
            let planes = self.drm.planes(crtc).map_err(LeaseRejected::with_cause)?;
            let (primary_plane, primary_plane_claim) = planes
                .primary
                .iter()
                .find_map(|plane| {
                    self.drm
                        .claim_plane(plane.handle, *crtc)
                        .map(|claim| (plane, claim))
                })
                .ok_or_else(LeaseRejected::default)?;
            builder.add_plane(primary_plane.handle, primary_plane_claim);
        }
        Ok(builder)
    }

    pub fn new_lease(&mut self, lease: DrmLease) {
        self.active_leases.push(lease);
    }

    pub fn remove_lease(&mut self, lease_id: u32) {
        self.active_leases.retain(|l| l.id() != lease_id);
    }

    pub fn known_crtc_name(
        &self,
        crtc: &crtc::Handle,
        conn: &connector::Info,
        disable_monitor_names: bool,
    ) -> OutputName {
        if disable_monitor_names {
            let conn_name = format_connector_name(conn);
            return OutputName {
                connector: conn_name,
                make: None,
                model: None,
                serial: None,
            };
        }

        let Some(info) = self.known_crtcs.get(crtc) else {
            let conn_name = format_connector_name(conn);
            error!("crtc for connector {conn_name} missing from known");
            return OutputName {
                connector: conn_name,
                make: None,
                model: None,
                serial: None,
            };
        };
        info.name.clone()
    }

    fn cleanup_mismatching_resources(
        &self,
        should_be_off: &dyn Fn(crtc::Handle, &connector::Info) -> bool,
    ) -> anyhow::Result<()> {
        let _span = tracy_client::span!("OutputDevice::cleanup_disconnected_resources");

        let res_handles = self
            .drm
            .resource_handles()
            .context("error getting plane handles")?;
        let plane_handles = self
            .drm
            .plane_handles()
            .context("error getting plane handles")?;

        let mut req = AtomicModeReq::new();

        // We want to disable all CRTCs that do not correspond to a connector we're using.
        let mut cleanup = HashSet::<crtc::Handle>::new();
        cleanup.extend(res_handles.crtcs());

        for (conn, info) in self.drm_scanner.connectors() {
            // We only keep the connector if it has a CRTC and the output isn't off in niri.
            if let Some(crtc) = self.drm_scanner.crtc_for_connector(conn) {
                // Verify that the connector's current CRTC matches the CRTC we expect. If not,
                // clear the CRTC and the connector so that all connectors can get the expected
                // CRTCs afterwards. (We do this because we do not handle CRTC rotations across TTY
                // switches.)
                let mut has_different_crtc = false;
                if let Some(enc) = info.current_encoder() {
                    match self.drm.get_encoder(enc) {
                        Ok(enc) => {
                            if let Some(current_crtc) = enc.crtc() {
                                if current_crtc != crtc {
                                    has_different_crtc = true;
                                }
                            }
                        }
                        Err(err) => {
                            debug!("couldn't get encoder: {err:?}");
                            // Err on the safe side.
                            has_different_crtc = true;
                        }
                    }
                }

                if !has_different_crtc && !should_be_off(crtc, info) {
                    // Keep the corresponding CRTC.
                    cleanup.remove(&crtc);
                    continue;
                }
            }

            // Clear the connector.
            let Some((crtc_id, _, _)) = find_drm_property(&self.drm, *conn, "CRTC_ID") else {
                debug!("couldn't find connector CRTC_ID property");
                continue;
            };

            req.add_property(*conn, crtc_id, property::Value::CRTC(None));
        }

        // Legacy fallback.
        if !self.drm.is_atomic() {
            for crtc in res_handles.crtcs() {
                #[allow(deprecated)]
                let _ = self.drm.set_cursor(*crtc, Option::<&DumbBuffer>::None);
            }
            for crtc in cleanup {
                let _ = self.drm.set_crtc(crtc, None, (0, 0), &[], None);
            }
            return Ok(());
        }

        // Disable non-primary planes, and planes belonging to disabled CRTCs.
        let is_primary = |plane: plane::Handle| {
            if let Some((_, info, value)) = find_drm_property(&self.drm, plane, "type") {
                match info.value_type().convert_value(value) {
                    property::Value::Enum(Some(val)) => val.value() == PlaneType::Primary as u64,
                    _ => false,
                }
            } else {
                debug!("couldn't find plane type property");
                false
            }
        };

        for plane in plane_handles {
            let info = match self.drm.get_plane(plane) {
                Ok(x) => x,
                Err(err) => {
                    debug!("error getting plane: {err:?}");
                    continue;
                }
            };

            let Some(crtc) = info.crtc() else {
                continue;
            };

            if !cleanup.contains(&crtc) && is_primary(plane) {
                continue;
            }

            let Some((crtc_id, _, _)) = find_drm_property(&self.drm, plane, "CRTC_ID") else {
                debug!("couldn't find plane CRTC_ID property");
                continue;
            };

            let Some((fb_id, _, _)) = find_drm_property(&self.drm, plane, "FB_ID") else {
                debug!("couldn't find plane FB_ID property");
                continue;
            };

            req.add_property(plane, crtc_id, property::Value::CRTC(None));
            req.add_property(plane, fb_id, property::Value::Framebuffer(None));
        }

        // Disable the CRTCs.
        for crtc in cleanup {
            let Some((mode_id, _, _)) = find_drm_property(&self.drm, crtc, "MODE_ID") else {
                debug!("couldn't find CRTC MODE_ID property");
                continue;
            };

            let Some((active, _, _)) = find_drm_property(&self.drm, crtc, "ACTIVE") else {
                debug!("couldn't find CRTC ACTIVE property");
                continue;
            };

            req.add_property(crtc, mode_id, property::Value::Unknown(0));
            req.add_property(crtc, active, property::Value::Boolean(false));
        }

        self.drm
            .atomic_commit(AtomicCommitFlags::ALLOW_MODESET, req)
            .context("error doing atomic commit")?;

        Ok(())
    }
}

#[derive(Debug, Clone, Copy)]
struct TtyOutputState {
    node: DrmNode,
    crtc: crtc::Handle,
}

struct Surface {
    name: OutputName,
    compositor: GbmDrmCompositor,
    connector: connector::Handle,
    caps: ConnectorHdrCaps,
    /// Validated D65 display target for LLDV, independent of the blend space.
    ll_dv_primaries: Option<Chromaticities>,
    /// Explicit RGB link depth for LLDV on this connector and compositor format.
    ll_dv_bpc: Option<u32>,
    color_retries: ColorRetries,
    /// Limit automatic redraws after consecutive render or submission failures.
    submission_retry: SubmissionRetry,
    /// VRR tests and submissions can fail independently for each requested link state.
    vrr_failure: Option<VrrFailure>,
    hdr_vsif_recovery: HdrVsifRecovery,
    /// A previously prepared frame must keep the colour state it was rendered for.
    color_update_deferred: bool,
    /// A real commit failed and restoring the last accepted state is temporarily busy.
    retry_color_restore: bool,
    /// Connector rescans also run output configuration reconciliation.
    color_config: (
        Option<niri_config::output::Hdr>,
        Option<niri_config::output::MaxBpc>,
    ),

    /// Whether the compositor was created offering 10-bit scanout formats (see
    /// [`wants_10bit_formats`]). The format list is fixed for the compositor's lifetime, so a
    /// config change that flips this recreates the output.
    wants_10bit_formats: bool,

    /// The blend space of the last rendered frame: `Some((reference luminance, peak
    /// luminance))` = HDR, `None` = SDR. Blend changes alter shader output without damaging
    /// anything, so a change forces a full redraw.
    last_blend: Option<Option<(f64, f64)>>,
    composition: TtyComposition,
    dmabuf_feedback: Option<SurfaceDmabufFeedback>,
    /// Whether the last rendered frame did direct scan-out on the primary plane. `None` until
    /// the first frame. Used to log scan-out transitions.
    was_direct_scanout: Option<bool>,
    /// Render state of the last frame successfully submitted to DRM, for on-demand diagnostics.
    last_frame_status: Option<FrameRenderStatus>,
    /// Re-check the policy after a reset even if the lock state didn't change.
    was_locked: Option<bool>,
    gamma_props: Option<GammaProps>,
    /// Gamma change to apply upon session resume.
    pending_gamma_change: Option<Option<Vec<u16>>>,
    /// Whether the unsupported post-blend encode offload was already logged.
    post_blend_unsupported_logged: bool,
    /// A CRTC can still deliver a flip from a previous surface or a discarded queue.
    flip_boundary: FlipBoundary,
    /// Tracy frame that goes from vblank to vblank.
    vblank_frame: Option<tracy_client::Frame>,
    /// Frame name for the VBlank frame.
    vblank_frame_name: tracy_client::FrameName,
    /// Plot name for the time since presentation plot.
    time_since_presentation_plot_name: tracy_client::PlotName,
    /// Plot name for the presentation misprediction plot.
    presentation_misprediction_plot_name: tracy_client::PlotName,
    sequence_delta_plot_name: tracy_client::PlotName,
}

struct FlipBoundary {
    since: Duration,
    cleared: bool,
    first: bool,
}

impl FlipBoundary {
    fn new(since: Duration, cleared: bool) -> Self {
        Self {
            since,
            cleared,
            first: true,
        }
    }

    fn ambiguous(&self, timestamp: Duration) -> bool {
        self.first && timestamp.is_zero()
    }

    fn accept(&mut self, pending: bool, timestamp: Duration) -> bool {
        // Some drivers have no monotonic timestamps. They still need a pending flip.
        if !pending || (!timestamp.is_zero() && timestamp < self.since) {
            return false;
        }
        self.cleared = false;
        self.first = false;
        true
    }
}

#[derive(Debug, Clone, Copy)]
struct VrrFailure {
    enabled: bool,
    color: ConnectorColorState,
    remaining: u8,
    /// Until this test succeeds Smithay still has a rejected VRR value staged.
    restore: Option<bool>,
    /// A later client update can recover even after automatic redraws stop.
    restore_on_damage: bool,
}

impl VrrFailure {
    const TEST_LIMIT: u8 = 4;

    fn next(
        previous: Option<Self>,
        enabled: bool,
        color: ConnectorColorState,
        temporary: bool,
    ) -> Self {
        let remaining = if temporary {
            previous
                .filter(|f| f.enabled == enabled && f.color == color)
                .map_or(Self::TEST_LIMIT - 1, |f| f.remaining.saturating_sub(1))
        } else {
            0
        };
        Self {
            enabled,
            color,
            remaining,
            restore: previous.and_then(|f| f.restore_for(color)),
            restore_on_damage: temporary && previous.and_then(|f| f.restore_for(color)).is_some(),
        }
    }

    fn rejected_submission(
        submitted: bool,
        staged: bool,
        color: ConnectorColorState,
        err: &GbmFrameError,
    ) -> Option<Self> {
        let source = match err {
            FrameError::DrmError(DrmError::Access(err)) => Some(&err.source),
            // The last atomic test on the modeset path drops permanent errnos.
            FrameError::DrmError(DrmError::TestFailed(_)) => None,
            _ => return None,
        };
        Self::rollback(submitted, staged, color, source)
    }

    fn rollback(
        submitted: bool,
        staged: bool,
        color: ConnectorColorState,
        source: Option<&io::Error>,
    ) -> Option<Self> {
        if source.is_some_and(|err| temporary_drm_access_error(err.kind())) {
            return None;
        }
        Some(Self {
            enabled: staged,
            color,
            remaining: Self::TEST_LIMIT,
            restore: Some(submitted),
            restore_on_damage: false,
        })
    }

    fn restore_for(self, color: ConnectorColorState) -> Option<bool> {
        self.restore.filter(|_| self.color == color)
    }

    fn can_retry(self, enabled: bool, color: ConnectorColorState) -> bool {
        self.enabled != enabled || self.color != color || self.remaining > 0
    }
}

/// A failed real submission needs a test of the last submitted setting. Keep the
/// rejected request cached after restoring it, unless the policy itself changed.
fn stage_vrr(
    failure: &mut Option<VrrFailure>,
    requested: bool,
    staged: bool,
    color: ConnectorColorState,
    test: impl FnOnce(bool) -> Result<(), GbmFrameError>,
) -> Result<Option<bool>, GbmFrameError> {
    let target = failure
        .and_then(|f| f.restore_for(color))
        .unwrap_or(requested);
    if target == staged {
        *failure = None;
        return Ok(None);
    }
    if failure.is_some_and(|f| !f.can_retry(requested, color) && !f.restore_on_damage) {
        return Ok(None);
    }
    if let Err(err) = test(target) {
        *failure = Some(VrrFailure::next(
            *failure,
            requested,
            color,
            temporary_color_state_error(&err),
        ));
        return Err(err);
    }
    *failure = (target != requested).then(|| VrrFailure::next(None, requested, color, false));
    Ok(Some(target))
}

impl Surface {
    /// Only after Smithay has confirmed the CRTC is disabled and discarded its queue.
    fn reset_after_clear(&mut self, niri: &mut Niri, node: DrmNode, crtc: crtc::Handle) {
        self.flip_boundary = FlipBoundary::new(get_monotonic_time(), true);
        drop(self.vblank_frame.take());
        if let Some((_, state)) = niri.output_state.iter_mut().find(|(output, _)| {
            output
                .user_data()
                .get::<TtyOutputState>()
                .is_some_and(|s| s.node == node && s.crtc == crtc)
        }) {
            state.reset_after_clear(&niri.event_loop);
        }
        self.hdr_vsif_recovery.device_reset();
        self.color_retries.reset();
        self.vrr_failure = None;
        self.was_locked = None;
        self.submission_retry.arm();
        self.last_frame_status = None;
        self.last_blend = None;
        self.color_update_deferred = false;
        self.retry_color_restore = false;
    }

    fn retry_vrr(&self) -> bool {
        self.vrr_failure.is_some_and(|failure| {
            failure.can_retry(failure.enabled, self.compositor.pending_color_state())
        })
    }

    /// Select the retry history through Smithay's effective VRR state. A failed request
    /// must leave the previous history active. A successful change needs a frame even
    /// on an idle desktop, since use_vrr() may only have staged a DRM property.
    fn update_vrr(&mut self, enabled: bool) -> bool {
        let target = match stage_vrr(
            &mut self.vrr_failure,
            enabled,
            self.compositor.vrr_enabled(),
            self.compositor.pending_color_state(),
            |target| self.compositor.use_vrr(target),
        ) {
            Ok(Some(target)) => target,
            Ok(None) => return false,
            Err(err) => {
                warn!(
                    connector = self.name.connector,
                    enabled,
                    restore = ?self.vrr_failure.and_then(|f| f.restore),
                    "error testing VRR: {err:?}"
                );
                return false;
            }
        };
        if target == enabled {
            self.submission_retry.arm();
        }
        self.hdr_vsif_recovery.config_changed();
        true
    }
}

#[derive(Debug, Clone, Copy)]
struct FrameRenderStatus {
    mode: Option<niri_ipc::Mode>,
    direct_scanout: bool,
    presentation_mode: Option<PresentationMode>,
    vrr_enabled: Option<bool>,
    // Keep the input selected for this frame across delayed DRM submissions.
    fullscreen_hdr_input: Option<blend::ContentColor>,
    content_hint: Option<niri_ipc::HdrContent>,
    hdr_requested: bool,
    dither_active: bool,
    // A fixed-size set avoids allocating diagnostic strings on the render path.
    scanout_failures: [bool; 5],
}

impl FrameRenderStatus {
    fn new(
        direct_scanout: bool,
        states: &RenderElementStates,
        fullscreen_hdr: Option<(Id, ImageDescription)>,
    ) -> Self {
        // An overlay or screenshot UI can hide the window used to select the HDR signal.
        let fullscreen_hdr_input = fullscreen_hdr.and_then(|(id, desc)| {
            states
                .element_was_presented(id)
                .then(|| blend::ContentColor::from_description(Some(desc)))
        });
        let mut scanout_failures = [false; 5];
        for state in states.states.values() {
            if let RenderElementPresentationState::Rendering {
                reason: Some(reason),
            } = state.presentation_state
            {
                let index = match reason {
                    RenderingReason::FormatUnsupported => 0,
                    RenderingReason::AsyncFormatUnsupported => 1,
                    RenderingReason::ScanoutFailed => 2,
                    RenderingReason::AsyncScanoutFailed => 3,
                    RenderingReason::ColorTransformUnsupported => 4,
                };
                scanout_failures[index] = true;
            }
        }
        Self {
            mode: None,
            direct_scanout,
            presentation_mode: None,
            vrr_enabled: None,
            fullscreen_hdr_input,
            content_hint: None,
            hdr_requested: false,
            dither_active: false,
            scanout_failures,
        }
    }

    fn to_ipc(self) -> niri_ipc::OutputFrameStatus {
        use niri_ipc::ScanoutFailureReason as Reason;

        niri_ipc::OutputFrameStatus {
            mode: self.mode,
            direct_scanout: self.direct_scanout,
            presentation_mode: self.presentation_mode.map(|mode| match mode {
                PresentationMode::VSync => niri_ipc::OutputPresentationMode::VSync,
                PresentationMode::Async => niri_ipc::OutputPresentationMode::Async,
            }),
            scanout_failures: self
                .scanout_failures
                .into_iter()
                .zip([
                    Reason::FormatUnsupported,
                    Reason::AsyncFormatUnsupported,
                    Reason::ScanoutFailed,
                    Reason::AsyncScanoutFailed,
                    Reason::ColorTransformUnsupported,
                ])
                .filter_map(|(present, reason)| present.then_some(reason))
                .collect(),
        }
    }
}

pub struct SurfaceDmabufFeedback {
    pub render: DmabufFeedback,
    pub scanout: DmabufFeedback,
    pub r#async: DmabufFeedback,
}

use crate::render_helpers::blend::DEFAULT_HDR_PEAK_LUMINANCE;

/// HDR capabilities of the connected sink, parsed from its EDID (CTA HDR static metadata and
/// colorimetry blocks).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct EdidHdrInfo {
    /// The sink accepts the SMPTE ST 2084 (PQ) EOTF.
    pq: bool,
    /// The sink supports BT.2020 RGB signal colorimetry.
    bt2020_rgb: bool,
    /// Desired content max luminance in cd/m² (0 = not provided).
    max_luminance: u16,
    /// Desired content min luminance in 0.0001 cd/m² units (0 = not provided).
    min_luminance: u16,
    /// Desired content max frame-average luminance in cd/m² (0 = not provided).
    max_frame_avg_luminance: u16,
}

impl EdidHdrInfo {
    fn from_edid(info: &libdisplay_info::info::Info) -> Self {
        let hdr = info.hdr_static_metadata();
        let colorimetry = info.supported_signal_colorimetry();
        let lum_u16 = |v: f32| v.clamp(0.0, u16::MAX as f32).round() as u16;
        Self {
            pq: hdr.pq,
            bt2020_rgb: colorimetry.bt2020_rgb,
            max_luminance: lum_u16(hdr.desired_content_max_luminance),
            // EDID reports cd/m²; the infoframe field is in 0.0001 cd/m² units.
            min_luminance: lum_u16(hdr.desired_content_min_luminance * 10000.),
            max_frame_avg_luminance: lum_u16(hdr.desired_content_max_frame_avg_luminance),
        }
    }

    /// Only a staged LLDV frame uses the DV target. Keep the static EDID intact for
    /// HDR10 metadata, including when a switch fails in either direction.
    fn for_frame(
        mut self,
        staged: ConnectorColorState,
        dolby_vision: Option<DolbyVisionCapabilities>,
        peak_luminance: Option<f64>,
    ) -> Self {
        if let Some(dv) = dolby_vision.filter(|_| is_ll_dv_state(staged)) {
            let max = dv.target_max_luminance;
            let min = dv.target_min_luminance * 10_000.;
            // Reject malformed targets before converting to CTA units. In particular a
            // saturating float cast could otherwise turn infinity into a plausible value.
            if (1.0..=10_000.0).contains(&max)
                && (0.0..=65_535.0).contains(&min)
                && dv.target_min_luminance < max
                && min.round() < max.round() * 10_000.
            {
                self.min_luminance = min.round() as u16;
                self.max_luminance = max.round() as u16;
            }
        }
        self.with_peak_luminance(peak_luminance)
    }

    /// Resolve the peak before capping the frame average so a user override can raise
    /// a DV target without losing the display's original frame-average capability.
    fn with_peak_luminance(self, peak_luminance: Option<f64>) -> Self {
        let peak = peak_luminance
            .filter(|peak| (1.0..=10_000.0).contains(peak))
            .unwrap_or_else(|| f64::from(self.peak_luminance()));
        let (max_luminance, max_frame_avg_luminance) =
            override_peak_luminance(peak, self.max_frame_avg_luminance);
        Self {
            min_luminance: valid_min_luminance(self.min_luminance, max_luminance),
            max_luminance,
            max_frame_avg_luminance,
            ..self
        }
    }

    fn peak_luminance(self) -> u16 {
        match self.max_luminance {
            0 => DEFAULT_HDR_PEAK_LUMINANCE,
            peak => peak.min(10000),
        }
    }
}

fn valid_min_luminance(min: u16, max: u16) -> u16 {
    if u32::from(min) < u32::from(max) * 10000 {
        min
    } else {
        0
    }
}

struct GammaProps {
    crtc: crtc::Handle,
    gamma_lut: property::Handle,
    gamma_lut_size: property::Handle,
    previous_blob: Option<NonZeroU64>,
}

/// Read-only snapshot of a connector's DRM properties.
struct ConnectorProperties {
    properties: Vec<(property::Info, property::RawValue)>,
}

impl Tty {
    pub fn new(
        config: Rc<RefCell<Config>>,
        event_loop: LoopHandle<'static, State>,
    ) -> anyhow::Result<Self> {
        let _span = tracy_client::span!("Tty::new");

        let (session, notifier) = LibSeatSession::new().context(
            "Error creating a session. This might mean that you're trying to run niri on a TTY \
             that is already busy, for example if you're running this inside tmux that had been \
             originally started on a different TTY",
        )?;
        let seat_name = session.seat();

        let udev_backend =
            UdevBackend::new(session.seat()).context("error creating a udev backend")?;
        let udev_dispatcher = Dispatcher::new(udev_backend, move |event, _, state: &mut State| {
            state.backend.tty().on_udev_event(&mut state.niri, event);
        });
        event_loop
            .register_dispatcher(udev_dispatcher.clone())
            .unwrap();

        let mut libinput = Libinput::new_with_udev(LibinputSessionInterface::from(session.clone()));
        unsafe { init_libinput_plugin_system(&libinput) };
        {
            let _span = tracy_client::span!("Libinput::udev_assign_seat");
            libinput.udev_assign_seat(&seat_name)
        }
        .map_err(|()| anyhow!("error assigning the seat to libinput"))?;

        // If the session is not active at startup (e.g. niri was launched from a different TTY),
        // suspend libinput now so that when ActivateSession fires, libinput.resume() performs a
        // full re-enumeration of input devices instead of being a no-op.
        if !session.is_active() {
            debug!("session is not active, starting libinput in paused state");
            libinput.suspend();
        }

        let input_backend = LibinputInputBackend::new(libinput.clone());
        event_loop
            .insert_source(input_backend, |mut event, _, state| {
                state.process_libinput_event(&mut event);
                state.process_input_event(event);
            })
            .unwrap();

        event_loop
            .insert_source(notifier, move |event, _, state| {
                state.backend.tty().on_session_event(&mut state.niri, event);
            })
            .unwrap();

        let gpu_manager = if config.borrow().debug.vulkan_renderer {
            let api = VulkanBackend::default();
            TtyGpuManager::Vulkan(GpuManager::new(api).context("error creating the GPU manager")?)
        } else {
            let api: GbmGlesBackend<GlesRenderer, DeviceFd> =
                GbmGlesBackend::with_context_priority(ContextPriority::High);
            TtyGpuManager::Gles(GpuManager::new(api).context("error creating the GPU manager")?)
        };

        let (primary_node, primary_render_node) = primary_node_from_config(&config.borrow())
            .ok_or(())
            .or_else(|()| {
                let primary_gpu_path = udev::primary_gpu(&seat_name)
                    .context("error getting the primary GPU")?
                    .context("couldn't find a GPU")?;
                let primary_node = DrmNode::from_path(primary_gpu_path)
                    .context("error opening the primary GPU DRM node")?;
                let primary_render_node = primary_node
                    .node_with_type(NodeType::Render)
                    .and_then(Result::ok)
                    .unwrap_or_else(|| {
                        warn!(
                            "error getting the render node for the primary GPU; proceeding anyway"
                        );
                        primary_node
                    });

                Ok::<_, anyhow::Error>((primary_node, primary_render_node))
            })?;

        let mut node_path = String::new();
        if let Some(path) = primary_render_node.dev_path() {
            write!(node_path, "{path:?}").unwrap();
        } else {
            write!(node_path, "{primary_render_node}").unwrap();
        }
        info!("using as the render node: {node_path}");
        let render_on_output_device = config.borrow().debug.render_on_output_device;
        if render_on_output_device {
            info!("compositing each output on its own GPU when available");
        }

        Ok(Self {
            config,
            session,
            udev_dispatcher,
            libinput,
            gpu_manager,
            primary_node,
            primary_render_node,
            render_on_output_device,
            initialized_render_nodes: HashSet::new(),
            imported_dmabufs: HashSet::new(),
            ignored_nodes: HashSet::new(),
            devices: HashMap::new(),
            dmabuf_global: None,
            dmabuf_global_formats: HashSet::new(),
            update_output_config_on_resume: false,
            debug_tint: false,
            ipc_outputs: Arc::new(Mutex::new(HashMap::new())),
        })
    }

    pub fn init(&mut self, niri: &mut Niri) {
        // If the session is inactive, skip initialization because we won't be able to do much with
        // the devices anyway. We'll get ActivateSession and add the devices there instead.
        //
        // This can happen when starting niri while having a different TTY active (e.g. via tmux).
        if !self.session.is_active() {
            return;
        }

        // Initialize the ignored nodes.
        self.ignored_nodes = self.compute_ignored_nodes();

        let udev = self.udev_dispatcher.clone();
        let udev = udev.as_source_ref();

        // Initialize the primary node first as later nodes might depend on the primary render node
        // being available.
        if let Some((primary_device_id, primary_device_path)) = udev
            .device_list()
            .find(|&(device_id, _)| device_id == self.primary_node.dev_id())
        {
            if let Err(err) = self.device_added(primary_device_id, primary_device_path, niri) {
                warn!(
                    "error adding primary node device, display-only devices may not work: {err:?}"
                );
            }
        } else {
            warn!("primary node is missing, display-only devices may not work");
        };

        for (device_id, path) in udev.device_list() {
            if device_id == self.primary_node.dev_id() {
                continue;
            }

            if let Err(err) = self.device_added(device_id, path, niri) {
                warn!("error adding device: {err:?}");
            }
        }
    }

    fn on_udev_event(&mut self, niri: &mut Niri, event: UdevEvent) {
        let _span = tracy_client::span!("Tty::on_udev_event");

        match event {
            UdevEvent::Added { device_id, path } => {
                if !self.session.is_active() {
                    debug!("skipping UdevEvent::Added as session is inactive");
                    return;
                }

                // Recompute ignored nodes to resolve symlinks (like /dev/dri/by-path/...) to their
                // new underlying device IDs.
                self.ignored_nodes = self.compute_ignored_nodes();

                if let Err(err) = self.device_added(device_id, &path, niri) {
                    warn!("error adding device: {err:?}");
                }
            }
            UdevEvent::Changed { device_id } => {
                if !self.session.is_active() {
                    debug!("skipping UdevEvent::Changed as session is inactive");
                    return;
                }

                self.device_changed(device_id, niri, false)
            }
            UdevEvent::Removed { device_id } => {
                if !self.session.is_active() {
                    debug!("skipping UdevEvent::Removed as session is inactive");
                    return;
                }

                self.device_removed(device_id, niri)
            }
        }
    }

    fn on_session_event(&mut self, niri: &mut Niri, event: SessionEvent) {
        let _span = tracy_client::span!("Tty::on_session_event");

        match event {
            SessionEvent::PauseSession => {
                debug!("pausing session");

                self.libinput.suspend();

                for device in self.devices.values_mut() {
                    device.drm.pause();

                    if let Some(lease_state) = &mut device.drm_lease_state {
                        lease_state.suspend();
                    }
                }
            }
            SessionEvent::ActivateSession => {
                debug!("resuming session");

                if self.libinput.resume().is_err() {
                    warn!("error resuming libinput");
                }

                // While the session was suspended, GPUs could have been added, so
                // /dev/dri/by-path/... symlinks need to be re-resolved.
                self.ignored_nodes = self.compute_ignored_nodes();

                let mut device_list = self
                    .udev_dispatcher
                    .as_source_ref()
                    .device_list()
                    .map(|(device_id, path)| (device_id, path.to_owned()))
                    .collect::<HashMap<_, _>>();

                let removed_devices = self
                    .devices
                    .keys()
                    .filter(|node| {
                        !device_list.contains_key(&node.dev_id())
                            || self.ignored_nodes.contains(node)
                    })
                    .copied()
                    .collect::<Vec<_>>();

                let remained_devices = self
                    .devices
                    .keys()
                    .filter(|node| {
                        device_list.contains_key(&node.dev_id())
                            && !self.ignored_nodes.contains(node)
                    })
                    .copied()
                    .collect::<Vec<_>>();

                // Remove removed devices.
                for node in removed_devices {
                    device_list.remove(&node.dev_id());
                    self.device_removed(node.dev_id(), niri);
                }

                // Update remained devices.
                for node in remained_devices {
                    device_list.remove(&node.dev_id());

                    // It hasn't been removed, update its state as usual.
                    let device = self.devices.get_mut(&node).unwrap();

                    // Someone on an old device hit what seems to be a driver bug without this:
                    // https://github.com/niri-wm/niri/issues/3048
                    let force_disable = self
                        .config
                        .borrow()
                        .debug
                        .force_disable_connectors_on_resume;

                    if let Err(err) = device.drm.activate(force_disable) {
                        warn!("error activating DRM device: {err:?}");
                    }
                    if let Some(lease_state) = &mut device.drm_lease_state {
                        lease_state.resume::<State>();
                    }

                    // Reset only surviving outputs. Newly discovered ones run their own
                    // initial tests during the scan. Smithay may still hold an older frame.
                    for surface in device.surfaces.values_mut() {
                        surface.color_retries.reset();
                        surface.vrr_failure = None;
                        surface.was_locked = None;
                        surface.submission_retry.arm();
                        surface.hdr_vsif_recovery.config_changed();
                    }
                    self.device_changed(node.dev_id(), niri, true);

                    // Apply pending gamma changes and restore our existing gamma.
                    let device = self.devices.get_mut(&node).unwrap();
                    for (crtc, surface) in device.surfaces.iter_mut() {
                        if let Some(ramp) = surface.pending_gamma_change.take() {
                            let ramp = ramp.as_deref();
                            let res = if let Some(gamma_props) = &mut surface.gamma_props {
                                gamma_props.set_gamma(&device.drm, ramp)
                            } else {
                                set_gamma_for_crtc(&device.drm, *crtc, ramp)
                            };
                            if let Err(err) = res {
                                warn!("error applying pending gamma change: {err:?}");
                            }
                        } else if let Some(gamma_props) = &surface.gamma_props {
                            if let Err(err) = gamma_props.restore_gamma(&device.drm) {
                                warn!("error restoring gamma: {err:?}");
                            }
                        }
                    }
                }

                // Add new devices.
                //
                // Add the primary node first as later nodes might depend on the primary render
                // node being available.
                let primary_device_id = self.primary_node.dev_id();
                let primary_device_path = device_list.remove(&primary_device_id);
                let primary = primary_device_path.map(|path| (primary_device_id, path));

                for (device_id, path) in primary.into_iter().chain(device_list) {
                    if let Err(err) = self.device_added(device_id, &path, niri) {
                        warn!("error adding device: {err:?}");
                    }
                }

                if self.update_output_config_on_resume {
                    self.on_output_config_changed(niri);
                }

                self.refresh_ipc_outputs(niri);

                niri.notify_activity();
                niri.monitors_active = true;
                self.set_monitors_active(niri, true);
                niri.queue_redraw_all();
            }
        }
    }

    fn device_added(
        &mut self,
        device_id: dev_t,
        path: &Path,
        niri: &mut Niri,
    ) -> anyhow::Result<()> {
        debug!("adding device: {device_id} {path:?}");

        let node = DrmNode::from_dev_id(device_id)?;

        if node == self.primary_node {
            debug!("this is the primary node");
        }

        // Only consider primary node on udev event
        // https://gitlab.freedesktop.org/wlroots/wlroots/-/commit/768fbaad54027f8dd027e7e015e8eeb93cb38c52
        if node.ty() != NodeType::Primary {
            debug!("not a primary node, skipping");
            return Ok(());
        }

        if self.ignored_nodes.contains(&node) {
            debug!("node is ignored, skipping");
            return Ok(());
        }

        let _span = tracy_client::span!("Tty::device_added");

        let open_flags = OFlags::RDWR | OFlags::CLOEXEC | OFlags::NOCTTY | OFlags::NONBLOCK;
        let fd = {
            let _span = tracy_client::span!("LibSeatSession::open");
            self.session.open(path, open_flags)
        }?;
        let device_fd = DrmDeviceFd::new(DeviceFd::from(fd));

        let (drm, drm_notifier) = {
            let _span = tracy_client::span!("DrmDevice::new");
            DrmDevice::new(device_fd.clone(), false)
        }?;
        let gbm = {
            let _span = tracy_client::span!("GbmDevice::new");
            GbmDevice::new(device_fd.device_fd())
        }?;

        let mut try_initialize_gpu = || {
            let display = unsafe { EGLDisplay::new(gbm.clone())? };
            let egl_device = EGLDevice::device_for_display(&display)?;

            // Software EGL devices (e.g., llvmpipe/softpipe) are rejected for now. They have some
            // problems (segfault on importing dmabufs from other renderers) and need to be
            // excluded from some places like DRM leasing.
            ensure!(
                !egl_device.is_software(),
                "software EGL renderers are skipped"
            );

            let render_node = egl_device
                .try_get_render_node()
                .ok()
                .flatten()
                .unwrap_or(node);
            self.gpu_manager
                .add_node(render_node, gbm.clone())
                .context("error adding render node to GPU manager")?;

            if self.render_on_output_device || render_node == self.primary_render_node {
                self.initialize_renderer(render_node)?;
            }

            Ok(render_node)
        };

        let render_node = match try_initialize_gpu() {
            Ok(render_node) => {
                debug!("got render node: {render_node}");
                Some(render_node)
            }
            Err(err) => {
                debug!("failed to initialize renderer, falling back to primary gpu: {err:?}");
                None
            }
        };

        if render_node == Some(self.primary_render_node) && self.dmabuf_global.is_none() {
            let render_node = self.primary_render_node;
            debug!("initializing the primary renderer");

            let mut renderer = self
                .gpu_manager
                .single_renderer(&render_node)
                .context("error creating renderer")?;

            if let Err(err) = renderer.bind_wl_display(&niri.display_handle) {
                // wl_drm is on its way out so this is expected on most modern distros.
                trace!("error binding legacy EGL to wl_display: {err}");
            } else {
                debug!("bound legacy EGL to wl_display");
            }

            niri.update_shaders();

            // Create the dmabuf global.
            let primary_formats = renderer.dmabuf_formats();
            self.dmabuf_global_formats = primary_formats.iter().map(|f| f.code).collect();
            let default_feedback =
                DmabufFeedbackBuilder::new(render_node.dev_id(), primary_formats.clone())
                    .build()
                    .context("error building default dmabuf feedback")?;
            let dmabuf_global = niri
                .dmabuf_state
                .create_global_with_default_feedback::<State>(
                    &niri.display_handle,
                    &default_feedback,
                );
            assert!(self.dmabuf_global.replace(dmabuf_global).is_none());

            niri.add_syncobj_state(drm.device_fd().clone());

            // Update the dmabuf feedbacks for all surfaces.
            for (node, device) in self.devices.iter_mut() {
                let render_node = composition_render_node(
                    self.render_on_output_device,
                    self.primary_render_node,
                    device.render_node,
                );
                let Ok(renderer) = self.gpu_manager.single_renderer(&render_node) else {
                    continue;
                };
                let render_formats =
                    feedback_formats(renderer.dmabuf_formats(), &self.dmabuf_global_formats);
                for surface in device.surfaces.values_mut() {
                    match surface_dmabuf_feedback(
                        &surface.compositor,
                        render_formats.clone(),
                        render_node,
                        device.render_node,
                        *node,
                    ) {
                        Ok(feedback) => {
                            surface.dmabuf_feedback = Some(feedback);
                        }
                        Err(err) => {
                            warn!("error building dmabuf feedback: {err:?}");
                        }
                    }
                }
            }
        }

        let allocator_gbm = if render_node.is_some() {
            gbm.clone()
        } else if let Some(primary_device) = self.devices.get(&self.primary_node) {
            primary_device.gbm.clone()
        } else {
            bail!("no allocator available for device");
        };
        let gbm_flags = GbmBufferFlags::RENDERING | GbmBufferFlags::SCANOUT;
        let allocator = GbmAllocator::new(allocator_gbm, gbm_flags);

        let token = niri
            .event_loop
            .insert_source(drm_notifier, move |event, meta, state| {
                let tty = state.backend.tty();
                match event {
                    DrmEvent::VBlank(crtc) => {
                        let meta = meta.expect("VBlank events must have metadata");
                        if let Some(output) = tty.on_vblank(&mut state.niri, node, crtc, meta) {
                            state.signal_fifo(&output);
                        }
                    }
                    DrmEvent::Error(error) => warn!("DRM error: {error}"),
                };
            })
            .unwrap();

        let drm_lease_state = DrmLeaseState::new::<State>(&niri.display_handle, &node)
            .map_err(|err| warn!("error initializing DRM leasing for {node}: {err:?}"))
            .ok();

        let device = OutputDevice {
            token,
            hdr_probe_timer: None,
            render_node,
            drm,
            gbm,
            allocator,
            drm_scanner: DrmScanner::new(),
            surfaces: HashMap::new(),
            known_crtcs: HashMap::new(),
            drm_lease_state,
            active_leases: Vec::new(),
            non_desktop_connectors: HashSet::new(),
        };
        assert!(self.devices.insert(node, device).is_none());

        self.device_changed(device_id, niri, true);

        Ok(())
    }

    fn device_changed(&mut self, device_id: dev_t, niri: &mut Niri, cleanup: bool) {
        debug!("device changed: {device_id}");

        let Ok(node) = DrmNode::from_dev_id(device_id) else {
            warn!("error creating DrmNode");
            return;
        };

        if node.ty() != NodeType::Primary {
            debug!("not a primary node, skipping");
            return;
        }

        if self.ignored_nodes.contains(&node) {
            debug!("node is ignored, skipping");
            return;
        }

        let Some(device) = self.devices.get_mut(&node) else {
            if let Some(path) = node.dev_path() {
                warn!("unknown device; trying to add");

                if let Err(err) = self.device_added(device_id, &path, niri) {
                    warn!("error adding device: {err:?}");
                }
            } else {
                warn!("unknown device");
            }

            return;
        };

        // DrmScanner will preserve any existing connector-CRTC mapping.
        let scan_result = match device.drm_scanner.scan_connectors(&device.drm) {
            Ok(x) => x,
            Err(err) => {
                warn!("error scanning connectors: {err:?}");
                return;
            }
        };

        let mut added = Vec::new();
        let mut removed = Vec::new();
        for event in scan_result {
            match event {
                DrmScanEvent::Connected {
                    connector,
                    crtc: Some(crtc),
                } => {
                    let connector_name = format_connector_name(&connector);
                    let name = make_output_name(&device.drm, connector.handle(), connector_name);
                    debug!(
                        "new connector: {} \"{}\"",
                        &name.connector,
                        name.format_make_model_serial(),
                    );

                    added.push((crtc, CrtcInfo::new(name)));
                }
                DrmScanEvent::Disconnected {
                    crtc: Some(crtc), ..
                } => {
                    removed.push(crtc);
                }
                // Emitted when the list of connector modes changes at runtime.
                //
                // Some devices, notably USB-C docks with DP-MST/alt-mode, report Connected before
                // the EDID has been read, with an empty mode list. Then, at a later point, the
                // modes will be populated, at which point we'll get this Changed event.
                DrmScanEvent::Changed {
                    connector,
                    crtc: Some(crtc),
                } => {
                    let connector_name = format_connector_name(&connector);
                    let name = make_output_name(&device.drm, connector.handle(), connector_name);
                    debug!(
                        "connector changed: {} \"{}\"",
                        &name.connector,
                        name.format_make_model_serial(),
                    );

                    if !device.known_crtcs.contains_key(&crtc) {
                        // I guess this can happen if the connector initially wasn't mapped to a
                        // CRTC but then got mapped before being changed.
                        warn!("changed connector missing from known crtcs");
                    }

                    // We don't actually need to do anything here; on_output_config_changed() will
                    // take care of picking a new mode if needed.
                }
                _ => (),
            }
        }

        for crtc in &removed {
            self.connector_disconnected(niri, node, *crtc);
        }

        let Some(device) = self.devices.get_mut(&node) else {
            error!("device disappeared");
            return;
        };

        for crtc in removed {
            if device.known_crtcs.remove(&crtc).is_none() {
                error!("output ID missing for disconnected crtc: {crtc:?}");
            }
        }

        for (crtc, info) in added {
            self.register_crtc(node, crtc, info);
        }

        // If the device was just added or resumed, we need to cleanup any disconnected connectors
        // and planes.
        if cleanup {
            let device = self.devices.get(&node).unwrap();

            // Follow the logic in on_output_config_changed().
            let disable_laptop_panels = self.should_disable_laptop_panels(niri.is_lid_closed);
            let should_disable = |conn: &str| disable_laptop_panels && is_laptop_panel(conn);

            let config = self.config.borrow();
            let disable_monitor_names = config.debug.disable_monitor_names;

            let should_be_off = |crtc, conn: &connector::Info| {
                let output_name = device.known_crtc_name(&crtc, conn, disable_monitor_names);

                let config = config
                    .outputs
                    .find(&output_name)
                    .cloned()
                    .unwrap_or_default();

                config.off || should_disable(&output_name.connector)
            };

            if let Err(err) = device.cleanup_mismatching_resources(&should_be_off) {
                warn!("error cleaning up connectors: {err:?}");
            }

            let device = self.devices.get_mut(&node).unwrap();
            for (&crtc, surface) in &mut device.surfaces {
                let previous = surface.compositor.current_color_state();
                let pending = surface.compositor.pending_frame().is_some();
                let reset = surface.compositor.reset_state();
                // A blob rebuild can fail after an independent hardware read has confirmed
                // the CRTC is disabled. A dropped flip no longer has an event to wait for.
                if pending && surface.compositor.pending_frame().is_none() {
                    surface.reset_after_clear(niri, node, crtc);
                } else if reset.is_ok() {
                    // A different session can light a previously blanked CRTC.
                    if surface.compositor.current_mode().size() != (0, 0) {
                        surface.flip_boundary.cleared = false;
                    }
                    if surface.compositor.current_color_state() != previous {
                        surface.last_frame_status = None;
                    }
                }
                if let Err(err) = reset {
                    warn!("error resetting DrmCompositor state: {err:?}");
                }
                surface.compositor.reset_buffers();
            }
        }

        // A display can change its HDR capabilities without changing its modes.
        self.devices
            .get_mut(&node)
            .unwrap()
            .refresh_hdr_caps(niri, node);

        // This will connect any new connectors if needed, and apply other changes, such as
        // connecting back the internal laptop monitor once it becomes the only monitor left.
        //
        // It will also call refresh_ipc_outputs(), which will catch the disconnected connectors
        // above.
        self.on_output_config_changed(niri);
        self.devices
            .get_mut(&node)
            .unwrap()
            .schedule_hdr_probe(niri, node);
    }

    fn register_crtc(&mut self, node: DrmNode, crtc: crtc::Handle, mut info: CrtcInfo) {
        // Layout requires unique names, even for two monitors with identical EDIDs.
        let name = &mut info.name;
        for other in self.devices.values().flat_map(|d| d.known_crtcs.values()) {
            if other.name.matches(&info.reported_name) {
                warn!(
                    connector = name.connector,
                    other = other.name.connector,
                    "duplicate make/model/serial, using connector name"
                );
                name.make = None;
                name.model = None;
                name.serial = None;
                break;
            }
        }
        self.devices
            .get_mut(&node)
            .unwrap()
            .known_crtcs
            .insert(crtc, info);
    }

    fn device_removed(&mut self, device_id: dev_t, niri: &mut Niri) {
        debug!("removing device: {device_id}");

        let Ok(node) = DrmNode::from_dev_id(device_id) else {
            warn!("error creating DrmNode");
            return;
        };

        if node.ty() != NodeType::Primary {
            debug!("not a primary node, skipping");
            return;
        }

        let Some(device) = self.devices.get_mut(&node) else {
            warn!("unknown device");
            return;
        };

        let crtcs: Vec<_> = device
            .drm_scanner
            .crtcs()
            .map(|(_info, crtc)| crtc)
            .collect();

        for crtc in crtcs {
            self.connector_disconnected(niri, node, crtc);
        }

        let mut device = self.devices.remove(&node).unwrap();
        if let Some(token) = device.hdr_probe_timer.take() {
            niri.event_loop.remove(token);
        }
        let device_fd = device.drm.device_fd().device_fd();

        if let Some(lease_state) = &mut device.drm_lease_state {
            lease_state.disable_global::<State>();
        }

        if let Some(render_node) = device.render_node {
            // Sometimes (Asahi DisplayLink), multiple primary nodes will correspond to the same
            // render node. In this case, we want to keep the render node active until the last
            // primary node that uses it is gone.
            let was_last = !self
                .devices
                .values()
                .any(|device| device.render_node == Some(render_node));

            if was_last && render_node == self.primary_render_node {
                debug!("destroying the primary renderer");

                match self.gpu_manager.single_renderer(&self.primary_render_node) {
                    Ok(mut renderer) => renderer.unbind_wl_display(),
                    Err(err) => {
                        warn!("error creating renderer during device removal: {err}");
                    }
                }

                // Disable and destroy the dmabuf global.
                if let Some(global) = self.dmabuf_global.take() {
                    self.dmabuf_global_formats.clear();
                    niri.remove_syncobj_state();
                    niri.dmabuf_state
                        .disable_global::<State>(&niri.display_handle, &global);
                    niri.event_loop
                        .insert_source(
                            Timer::from_duration(Duration::from_secs(10)),
                            move |_, _, state| {
                                state
                                    .niri
                                    .dmabuf_state
                                    .destroy_global::<State>(&state.niri.display_handle, global);
                                TimeoutAction::Drop
                            },
                        )
                        .unwrap();

                    // Clear the dmabuf feedbacks for all surfaces.
                    for device in self.devices.values_mut() {
                        for surface in device.surfaces.values_mut() {
                            surface.dmabuf_feedback = None;
                        }
                    }
                } else {
                    error!("dmabuf global was already missing");
                }
            }

            if was_last {
                self.imported_dmabufs.retain(|weak| {
                    let Some(dmabuf) = weak.upgrade() else {
                        return false;
                    };
                    if dmabuf.node() == Some(render_node) {
                        // MultiRenderer treats a known but removed source as a hard error.
                        // Let the next output renderer try importing the buffer directly.
                        dmabuf.set_node(None);
                    }
                    true
                });
                self.initialized_render_nodes.remove(&render_node);
                self.gpu_manager.remove_node(&render_node);
                // Trigger re-enumeration in order to remove the device from gpu_manager.
                self.gpu_manager.refresh_devices();
            }
        }

        niri.event_loop.remove(device.token);

        self.refresh_ipc_outputs(niri);

        drop(device);

        match TryInto::<OwnedFd>::try_into(device_fd) {
            Ok(fd) => {
                if let Err(err) = self.session.close(fd) {
                    warn!("error closing DRM device fd: {err:?}");
                }
            }
            Err(_) => {
                error!("unable to close DRM device cleanly: fd has unexpected references");
            }
        }
    }

    fn connector_connected(
        &mut self,
        niri: &mut Niri,
        node: DrmNode,
        connector: connector::Info,
        crtc: crtc::Handle,
        previous: Option<ConnectorHdrCaps>,
    ) -> anyhow::Result<()> {
        let connector_name = format_connector_name(&connector);
        debug!("connecting connector: {connector_name}");

        let device = self.devices.get_mut(&node).context("missing device")?;

        let disable_monitor_names = self.config.borrow().debug.disable_monitor_names;
        let output_name = device.known_crtc_name(&crtc, &connector, disable_monitor_names);

        let non_desktop = find_drm_property(&device.drm, connector.handle(), "non-desktop")
            .and_then(|(_, info, value)| info.value_type().convert_value(value).as_boolean())
            .unwrap_or(false);

        if non_desktop {
            debug!("output is non desktop");
            let description = output_name.format_description();
            if let Some(lease_state) = &mut device.drm_lease_state {
                lease_state.add_connector::<State>(connector.handle(), connector_name, description);
            }
            device
                .non_desktop_connectors
                .insert((connector.handle(), crtc));
            return Ok(());
        }

        let config = self
            .config
            .borrow()
            .outputs
            .find(&output_name)
            .cloned()
            .unwrap_or_default();

        for m in connector.modes() {
            trace!("{m:?}");
        }

        let mut mode = None;
        if let Some(modeline) = &config.modeline {
            match calculate_drm_mode_from_modeline(modeline) {
                Ok(x) => mode = Some(x),
                Err(err) => {
                    warn!("invalid custom modeline; falling back to advertised modes: {err:?}");
                }
            }
        }

        let (mode, fallback) = match mode {
            Some(x) => (x, false),
            None => pick_mode(&connector, config.mode).ok_or_else(|| anyhow!("no mode"))?,
        };

        if fallback {
            let target = config.mode.unwrap();
            warn!(
                "configured mode {}x{}{} could not be found, falling back to preferred",
                target.mode.width,
                target.mode.height,
                if let Some(refresh) = target.mode.refresh {
                    format!("@{refresh}")
                } else {
                    String::new()
                },
            );
        }

        debug!("picking mode: {mode:?}");

        let mut orientation = None;
        if let Ok(props) = ConnectorProperties::try_new(&device.drm, connector.handle()) {
            match props.get_panel_orientation() {
                Ok(x) => orientation = Some(x),
                Err(err) => {
                    trace!("couldn't get panel orientation: {err:?}");
                }
            }
        } else {
            warn!("failed to get connector properties");
        }

        let mut gamma_props = GammaProps::new(&device.drm, crtc)
            .map_err(|err| debug!("couldn't get gamma properties: {err:?}"))
            .ok();

        // Reset gamma in case it was set before.
        let res = if let Some(gamma_props) = &mut gamma_props {
            gamma_props.set_gamma(&device.drm, None)
        } else {
            set_gamma_for_crtc(&device.drm, crtc, None)
        };
        if let Err(err) = res {
            debug!("couldn't reset gamma: {err:?}");
        }

        // A probe must share this surface's lifetime. Dropping an independent
        // DrmSurface clears the live CRTC even when it only issued TEST_ONLY requests.
        let surface = Arc::new(
            device
                .drm
                .create_surface(crtc, mode, &[connector.handle()])?,
        );

        let caps = ConnectorHdrCaps::probe(&device.drm, &surface, &connector, previous.as_ref())
            .or(previous)
            .unwrap_or_default();
        let hdr_supported = caps.supported();
        let edid_hdr = caps.edid;
        let supports_bt2020 = caps.supports_bt2020;
        let supports_hdr_metadata = caps.supports_hdr_metadata;
        let dolby_vision = caps.dolby_vision;
        let hdr_signal = config
            .hdr
            .as_ref()
            .map(|hdr| hdr.signal)
            .unwrap_or_default();

        debug!(
            supports_bt2020,
            supports_hdr_metadata,
            edid_pq = edid_hdr.pq,
            edid_bt2020_rgb = edid_hdr.bt2020_rgb,
            max_bpc_range = ?caps.max_bpc_range,
            supports_vsif = caps.vsif,
            ?dolby_vision,
            "connector color capabilities"
        );
        if config.hdr.is_some() && !hdr_supported {
            warn!(
                "output {connector_name}: hdr is enabled in the config, but the driver or \
                 display does not support it (Colorspace BT2020_RGB: {supports_bt2020}, \
                 HDR_OUTPUT_METADATA: {supports_hdr_metadata}, EDID PQ: {})",
                edid_hdr.pq,
            );
        }

        // Log the color pipelines (kernel drm_colorop API, Linux 6.19+) the primary plane
        // offers. The DrmCompositor discovers them for every plane on its own and resolves the
        // per-element scanout color transforms against them (see use_color_transforms), so that
        // color-mismatched content (SDR or scRGB on a PQ output) can go direct scanout with the
        // conversion done in the display hardware; this is diagnostics only.
        match surface.plane_color_pipelines(surface.plane()) {
            Ok(pipelines) if pipelines.is_empty() => {
                debug!("primary plane offers no color pipelines");
            }
            Ok(pipelines) => {
                for pipeline in &pipelines {
                    debug!(
                        id = pipeline.id,
                        "primary plane color pipeline: {}",
                        describe_color_pipeline(pipeline),
                    );
                }
            }
            Err(err) => warn!("error querying plane color pipelines: {err:?}"),
        }

        // Try to enable VRR if requested. Retry a busy initial test once the
        // compositor and the actual scanout buffer are available.
        let mut retry_initial_vrr = false;
        match surface.vrr_supported(connector.handle()) {
            Ok(VrrSupport::Supported | VrrSupport::RequiresModeset) => {
                // Even if on-demand, we still disable it until later checks.
                let vrr = effective_vrr(&config, false, niri.is_locked());
                let word = if vrr { "enabling" } else { "disabling" };

                if let Err(err) = surface.use_vrr(vrr) {
                    retry_initial_vrr = temporary_drm_error(&err);
                    warn!("error {} VRR: {err:?}", word);
                }
            }
            Ok(VrrSupport::NotSupported) => {
                if !config.is_vrr_always_off() {
                    warn!("cannot enable VRR because connector does not support it");
                }

                // Try to disable it anyway to work around a bug where resetting DRM state causes
                // vrr_capable to be reset to 0, potentially leaving VRR_ENABLED at 1.
                let _ = surface.use_vrr(false);
            }
            Err(err) => {
                warn!("error querying for VRR support: {err:?}");
            }
        }

        // Update the output mode.
        let (physical_width, physical_height) = connector.size().unwrap_or((0, 0));

        let output = Output::new(
            connector_name.clone(),
            PhysicalProperties {
                size: (physical_width as i32, physical_height as i32).into(),
                subpixel: connector.subpixel().into(),
                model: output_name.model.as_deref().unwrap_or("Unknown").to_owned(),
                make: output_name.make.as_deref().unwrap_or("Unknown").to_owned(),
                serial_number: output_name
                    .serial
                    .as_deref()
                    .unwrap_or("Unknown")
                    .to_owned(),
            },
        );

        let wl_mode = Mode::from(mode);
        output.change_current_state(Some(wl_mode), None, None, None);
        output.set_preferred(wl_mode);

        output
            .user_data()
            .insert_if_missing(|| TtyOutputState { node, crtc });
        output.user_data().insert_if_missing(|| output_name.clone());
        caps.output_caps().set(&output);
        // A requested or successfully tested HDR state is not yet a displayed frame.
        OutputColorState::set_committed(&output, ImageDescription::SRGB);
        if let Some(x) = orientation {
            output.user_data().insert_if_missing(|| PanelOrientation(x));
        }

        let render_node = device.render_node.unwrap_or(self.primary_render_node);
        let composition_node = composition_render_node(
            self.render_on_output_device,
            self.primary_render_node,
            device.render_node,
        );
        if self.render_on_output_device {
            info!(
                connector = connector_name,
                render_node = %composition_node,
                scanout_node = %node,
                primary_fallback = device.render_node.is_none(),
                "selected composition GPU for output"
            );
        }
        let renderer = self.gpu_manager.single_renderer(&render_node)?;
        let render_formats = Bind::<Dmabuf>::supported_formats(&renderer).unwrap_or_default();
        let render_formats = &render_formats;

        // Filter out the CCS modifiers as they have increased bandwidth, causing some monitor
        // configurations to stop working.
        //
        // For display only devices, restrict to linear buffers for best compatibility.
        //
        // The invalid modifier attempt below should make this unnecessary in some cases, but it
        // would still be a bad idea to remove this until Smithay has some kind of full-device
        // modesetting test that is able to "downgrade" existing connector modifiers to get enough
        // bandwidth for a newly connected one.
        let render_formats = render_formats
            .iter()
            .copied()
            .filter(|format| {
                if device.render_node.is_none() {
                    return format.modifier == Modifier::Linear;
                }

                let is_ccs = matches!(
                    format.modifier,
                    Modifier::I915_y_tiled_ccs
                    // I915_FORMAT_MOD_Yf_TILED_CCS
                    | Modifier::Unrecognized(0x100000000000005)
                    | Modifier::I915_y_tiled_gen12_rc_ccs
                    | Modifier::I915_y_tiled_gen12_mc_ccs
                    // I915_FORMAT_MOD_Y_TILED_GEN12_RC_CCS_CC
                    | Modifier::Unrecognized(0x100000000000008)
                    // I915_FORMAT_MOD_4_TILED_DG2_RC_CCS
                    | Modifier::Unrecognized(0x10000000000000a)
                    // I915_FORMAT_MOD_4_TILED_DG2_MC_CCS
                    | Modifier::Unrecognized(0x10000000000000b)
                    // I915_FORMAT_MOD_4_TILED_DG2_RC_CCS_CC
                    | Modifier::Unrecognized(0x10000000000000c)
                );

                !is_ccs
            })
            .collect::<FormatSet>();

        let disable_10bit_output = self.config.borrow().debug.disable_10bit_output;
        let force_8bit = hdr_force_8bit(disable_10bit_output);
        let wants_10bit_formats = wants_10bit_formats(&config, hdr_supported, disable_10bit_output);
        let mut using_10bit_formats = wants_10bit_formats;
        let mut hdr_color_formats = Vec::new();

        if using_10bit_formats {
            // Do a throwaway compositor + render_frame probe for each 10-bit format separately.
            // Some drivers can render into AR30/AB30 but not XR30/XB30; treating 10-bit as a
            // boolean capability would either pick a broken format or fall back too far to 8-bit.
            for format in HDR_TEN_BIT_COLOR_FORMATS {
                let mut compositor: GbmDrmCompositor = match DrmCompositor::new(
                    OutputModeSource::Auto(output.downgrade()),
                    surface.clone(),
                    None,
                    device.allocator.clone(),
                    GbmFramebufferExporter::new(device.gbm.clone(), device.render_node.into()),
                    std::iter::once(format),
                    render_formats.clone(),
                    device.drm.cursor_size(),
                    Some(device.gbm.clone()),
                ) {
                    Ok(compositor) => compositor,
                    Err(err) => {
                        warn!(
                            connector = connector_name,
                            ?format,
                            "10-bit format is not usable for DRM compositor creation: {err:?}"
                        );
                        continue;
                    }
                };

                let render_ok = match self.gpu_manager.renderer(
                    &composition_node,
                    &render_node,
                    compositor.format(),
                ) {
                    Ok(mut renderer) => {
                        let no_elements: [SolidColorRenderElement; 0] = [];
                        match compositor.render_frame(
                            &mut renderer,
                            &no_elements,
                            [0.; 4],
                            FrameFlags::empty(),
                            PresentationMode::VSync,
                        ) {
                            Ok(_) => true,
                            Err(err) => {
                                warn!(
                                    connector = connector_name,
                                    ?format,
                                    "10-bit format is not renderable: {err:?}"
                                );
                                false
                            }
                        }
                    }
                    // Couldn't build a renderer to probe with; don't block startup — keep the
                    // format and let the real render path try, as the previous probe did.
                    Err(err) => {
                        warn!(
                            connector = connector_name,
                            ?format,
                            "could not probe 10-bit format renderability: {err:?}"
                        );
                        true
                    }
                };

                compositor.reset_buffers();

                if render_ok {
                    debug!(
                        connector = connector_name,
                        ?format,
                        "keeping renderable 10-bit format"
                    );
                    hdr_color_formats.push(format);
                }
            }

            if hdr_color_formats.is_empty() {
                warn!(
                    connector = connector_name,
                    "GPU can scan out but not render into any 10-bit format; using an 8-bit HDR framebuffer"
                );
                using_10bit_formats = false;
            } else {
                hdr_color_formats.extend(SDR_COLOR_FORMATS);
            }
        }

        let mut color_formats: &[Fourcc] = if using_10bit_formats {
            &hdr_color_formats
        } else {
            &SDR_COLOR_FORMATS
        };

        // Create the compositor.
        debug!(
            ?color_formats,
            force_8bit,
            hdr = config.hdr.is_some(),
            "creating DRM compositor"
        );
        let mut res = DrmCompositor::new(
            OutputModeSource::Auto(output.downgrade()),
            surface.clone(),
            None,
            device.allocator.clone(),
            GbmFramebufferExporter::new(device.gbm.clone(), device.render_node.into()),
            color_formats.iter().copied(),
            // This is only used to pick a good internal format, so it can use the surface's render
            // formats, even though we only ever render on the primary GPU.
            render_formats.clone(),
            device.drm.cursor_size(),
            Some(device.gbm.clone()),
        );

        // If 10-bit formats didn't work out, fall back to plain 8-bit before trying anything
        // else. HDR signalling still works on an 8-bit framebuffer, just with banding.
        if res.is_err() && using_10bit_formats {
            let err = res.as_ref().err().unwrap();
            warn!("error creating DRM compositor with 10-bit formats, retrying 8-bit: {err:?}");
            color_formats = &SDR_COLOR_FORMATS;
            using_10bit_formats = false;

            // Keep the same surface alive across failed format attempts.
            res = DrmCompositor::new(
                OutputModeSource::Auto(output.downgrade()),
                surface.clone(),
                None,
                device.allocator.clone(),
                GbmFramebufferExporter::new(device.gbm.clone(), device.render_node.into()),
                color_formats.iter().copied(),
                render_formats.clone(),
                device.drm.cursor_size(),
                Some(device.gbm.clone()),
            );
        }

        let mut compositor = match res {
            Ok(x) => x,
            Err(err) => {
                warn!("error creating DRM compositor, will try with invalid modifier: {err:?}");

                let render_formats = render_formats
                    .iter()
                    .copied()
                    .filter(|format| format.modifier == Modifier::Invalid)
                    .collect::<FormatSet>();

                // Keep the same surface alive across failed format attempts.
                DrmCompositor::new(
                    OutputModeSource::Auto(output.downgrade()),
                    surface.clone(),
                    None,
                    device.allocator.clone(),
                    GbmFramebufferExporter::new(device.gbm.clone(), device.render_node.into()),
                    color_formats.iter().copied(),
                    render_formats,
                    device.drm.cursor_size(),
                    Some(device.gbm.clone()),
                )
                .context("error creating DRM compositor")?
            }
        };
        debug!("DRM compositor created");

        // Do one throwaway `render_frame` — the exact path that would fail — and, if it errors,
        // recreate the compositor with 8-bit formats. HDR signalling still works on an 8-bit
        // framebuffer, just with banding. Only runs for 10-bit HDR outputs, once per connector at
        // setup.
        if using_10bit_formats {
            let trial_ok = match self.gpu_manager.renderer(
                &composition_node,
                &render_node,
                compositor.format(),
            ) {
                Ok(mut renderer) => {
                    let no_elements: [SolidColorRenderElement; 0] = [];
                    match compositor.render_frame(
                        &mut renderer,
                        &no_elements,
                        [0.; 4],
                        FrameFlags::empty(),
                        PresentationMode::VSync,
                    ) {
                        Ok(_) => true,
                        Err(err) => {
                            warn!(
                                connector = connector_name,
                                "GPU can scan out but not render into 10-bit ({err:?}); \
                                 using an 8-bit HDR framebuffer"
                            );
                            false
                        }
                    }
                }
                // Couldn't build a renderer to probe with; don't block startup — let the real
                // render path try, and its own error handling take over.
                Err(err) => {
                    warn!("could not probe 10-bit renderability: {err:?}");
                    true
                }
            };
            // Discard whatever the trial left in the swapchain so the first real frame is clean.
            compositor.reset_buffers();

            if !trial_ok {
                color_formats = &SDR_COLOR_FORMATS;
                // Discard probe buffers while the shared surface keeps the current
                // CRTC state intact. No real commit has been queued by this probe.
                drop(compositor);
                compositor = DrmCompositor::new(
                    OutputModeSource::Auto(output.downgrade()),
                    surface.clone(),
                    None,
                    device.allocator.clone(),
                    GbmFramebufferExporter::new(device.gbm.clone(), device.render_node.into()),
                    color_formats.iter().copied(),
                    render_formats.clone(),
                    device.drm.cursor_size(),
                    Some(device.gbm.clone()),
                )
                .context("error creating 8-bit DRM compositor after 10-bit render probe failed")?;
            }
        }

        // Check LLDV eligibility against the compositor's actual format, including any
        // fallback to an 8-bit framebuffer after the render probe.
        let ll_dv_bpc = caps.ll_dv_bpc(compositor.format());
        if hdr_signal == HdrSignal::LowLatencyDolbyVision && ll_dv_bpc.is_none() {
            warn!(connector = connector_name, format = ?compositor.format(),
                "LLDV requires PQ, HDMI VSIF, DV V2 HDMI low-latency RGB 10/12-bit support and a 10-bit framebuffer, falling back to HDR10");
        }
        let initial = initial_connector_color_state(
            &config,
            hdr_supported,
            edid_hdr,
            &caps.max_bpc_range,
            ll_dv_bpc,
        );
        let fallback = if is_ll_dv_state(initial) {
            initial_connector_color_state(
                &config,
                hdr_supported,
                edid_hdr,
                &caps.max_bpc_range,
                None,
            )
        } else {
            initial
        };

        if self.debug_tint {
            compositor.set_debug_flags(DebugFlags::TINT);
        }

        let mut dmabuf_feedback = None;
        if let Ok(renderer) = self.gpu_manager.single_renderer(&composition_node) {
            let render_formats =
                feedback_formats(renderer.dmabuf_formats(), &self.dmabuf_global_formats);

            match surface_dmabuf_feedback(
                &compositor,
                render_formats,
                composition_node,
                device.render_node,
                node,
            ) {
                Ok(feedback) => {
                    dmabuf_feedback = Some(feedback);
                }
                Err(err) => {
                    warn!("error building dmabuf feedback: {err:?}");
                }
            }
        }

        // Some buggy monitors replug upon powering off, so powering on here would prevent such
        // monitors from powering off. Therefore, we avoid unconditionally powering on.
        let mut cleared = false;
        if !niri.monitors_active {
            if let Err(err) = compositor.clear() {
                warn!("error clearing drm surface: {err:?}");
            } else {
                cleared = true;
            }
        }

        let vblank_frame_name =
            tracy_client::FrameName::new_leak(format!("vblank on {connector_name}"));
        let time_since_presentation_plot_name = tracy_client::PlotName::new_leak(format!(
            "{connector_name} time since presentation, ms"
        ));
        let presentation_misprediction_plot_name = tracy_client::PlotName::new_leak(format!(
            "{connector_name} presentation misprediction, ms"
        ));
        let sequence_delta_plot_name =
            tracy_client::PlotName::new_leak(format!("{connector_name} sequence delta"));

        let mut surface = Surface {
            name: output_name,
            connector: connector.handle(),
            caps,
            ll_dv_primaries: dolby_vision.and_then(|dv| target_primaries(dv.primaries)),
            ll_dv_bpc,
            color_retries: ColorRetries::default(),
            submission_retry: SubmissionRetry::armed(),
            vrr_failure: None,
            hdr_vsif_recovery: HdrVsifRecovery::default(),
            color_update_deferred: false,
            retry_color_restore: false,
            color_config: (config.hdr, config.max_bpc),
            wants_10bit_formats,
            last_blend: None,
            composition: TtyComposition::default(),
            compositor,
            dmabuf_feedback,
            was_direct_scanout: None,
            last_frame_status: None,
            was_locked: (!retry_initial_vrr).then(|| niri.is_locked()),
            gamma_props,
            pending_gamma_change: None,
            post_blend_unsupported_logged: false,
            flip_boundary: FlipBoundary::new(get_monotonic_time(), cleared),
            vblank_frame: None,
            vblank_frame_name,
            time_since_presentation_plot_name,
            presentation_misprediction_plot_name,
            sequence_delta_plot_name,
        };

        // Run the same TEST_ONLY sequence as a runtime signal change, using the real
        // composition framebuffer. The first redraw retries deferred work before submission.
        if niri.monitors_active {
            reconcile_connector_color_state(&mut surface, initial, fallback);
        }

        let res = device.surfaces.insert(crtc, surface);
        assert!(res.is_none(), "crtc must not have already existed");

        // The initial VRR request has only passed TEST_ONLY so far.
        niri.add_output(output.clone(), Some(refresh_interval(mode)), false);

        if niri.monitors_active {
            // Redraw the new monitor.
            niri.event_loop.insert_idle(move |state| {
                // Guard against output disconnecting before the idle has a chance to run.
                if state.niri.output_state.contains_key(&output) {
                    state.niri.queue_redraw(&output);
                }
            });
        }

        Ok(())
    }

    fn connector_disconnected(&mut self, niri: &mut Niri, node: DrmNode, crtc: crtc::Handle) {
        let Some(device) = self.devices.get_mut(&node) else {
            debug!("disconnecting connector for crtc: {crtc:?}");
            error!("missing device");
            return;
        };

        let Some(surface) = device.surfaces.remove(&crtc) else {
            debug!("disconnecting connector for crtc: {crtc:?}");

            if let Some((conn, _)) = device
                .non_desktop_connectors
                .iter()
                .find(|(_, crtc_)| *crtc_ == crtc)
            {
                debug!("withdrawing non-desktop connector from DRM leasing");

                let conn = *conn;
                device.non_desktop_connectors.remove(&(conn, crtc));

                if let Some(lease_state) = &mut device.drm_lease_state {
                    lease_state.withdraw_connector(conn);
                }
            } else {
                debug!("crtc wasn't enabled");
            }

            return;
        };

        debug!("disconnecting connector: {:?}", surface.name.connector);

        let output = niri
            .global_space
            .outputs()
            .find(|output| {
                let tty_state: &TtyOutputState = output.user_data().get().unwrap();
                tty_state.node == node && tty_state.crtc == crtc
            })
            .cloned();
        if let Some(output) = output {
            niri.remove_output(&output);
        } else {
            error!("missing output for crtc {crtc:?}");
        };
    }

    fn on_vblank(
        &mut self,
        niri: &mut Niri,
        node: DrmNode,
        crtc: crtc::Handle,
        meta: DrmEventMetadata,
    ) -> Option<Output> {
        let span = tracy_client::span!("Tty::on_vblank");

        let now = get_monotonic_time();

        let Some(device) = self.devices.get_mut(&node) else {
            // I've seen it happen.
            error!("missing device in vblank callback for crtc {crtc:?}");
            return None;
        };

        let Some(surface) = device.surfaces.get_mut(&crtc) else {
            error!("missing surface in vblank callback for crtc {crtc:?}");
            return None;
        };

        let name = &surface.name.connector;
        trace!("vblank on {name} {meta:?}");
        span.emit_text(name);

        let presentation_time = match meta.time {
            DrmEventTime::Monotonic(time) => time,
            DrmEventTime::Realtime(_) => {
                // Not supported.

                // This value will be ignored in the frame clock code.
                Duration::ZERO
            }
        };
        // Check the raw event before applying the zero-time debug override or updating
        // the redraw and lock states of a replacement output on the same CRTC.
        let ambiguous = surface.flip_boundary.ambiguous(presentation_time);
        if !surface.flip_boundary.accept(
            surface.compositor.pending_frame().is_some(),
            presentation_time,
        ) {
            return None;
        }

        // Finish the Tracy frame, if any.
        drop(surface.vblank_frame.take());

        let presentation_time = if niri.config.borrow().debug.emulate_zero_presentation_time {
            Duration::ZERO
        } else {
            presentation_time
        };

        let message = if presentation_time.is_zero() {
            format!("vblank on {name}, presentation time unknown")
        } else if presentation_time > now {
            let diff = presentation_time - now;
            tracy_client::Client::running().unwrap().plot(
                surface.time_since_presentation_plot_name,
                -diff.as_secs_f64() * 1000.,
            );
            format!("vblank on {name}, presentation is {diff:?} later")
        } else {
            let diff = now - presentation_time;
            tracy_client::Client::running().unwrap().plot(
                surface.time_since_presentation_plot_name,
                diff.as_secs_f64() * 1000.,
            );
            format!("vblank on {name}, presentation was {diff:?} ago")
        };
        tracy_client::Client::running()
            .unwrap()
            .message(&message, 0);

        let Some(output) = niri
            .global_space
            .outputs()
            .find(|output| {
                let tty_state: &TtyOutputState = output.user_data().get().unwrap();
                tty_state.node == node && tty_state.crtc == crtc
            })
            .cloned()
        else {
            error!("missing output in global space for {name}");
            return None;
        };

        // With no monotonic timestamp the first event could belong to a CRTC's
        // discarded queue. A synchronous blank is valid lock evidence even then.
        // Already secured outputs must not repeat this while waiting on other heads.
        if ambiguous
            && niri.output_state.get(&output).is_some_and(|state| {
                state.lock_render_state == crate::niri::LockRenderState::Unlocked
            })
        {
            if let Some(id) = surface
                .compositor
                .pending_frame()
                .and_then(|frame| frame.user_data.lock_id.clone())
                .filter(|id| niri.pending_lock_id().as_ref() == Some(id))
            {
                match surface.compositor.clear() {
                    Ok(()) => {
                        surface.reset_after_clear(niri, node, crtc);
                        niri.finish_lock_frame(&output, id, true);
                        niri.queue_redraw(&output);
                        return None;
                    }
                    Err(err) => {
                        warn!("could not verify a timestamp-less lock flip: {err:?}");
                        niri.finish_lock_frame(&output, id, false);
                    }
                }
            }
        }

        let Some(output_state) = niri.output_state.get_mut(&output) else {
            error!("missing output state for {name}");
            return None;
        };

        let refresh_interval = output_state.frame_clock.refresh_interval();

        let time = if presentation_time.is_zero() {
            now
        } else {
            presentation_time
        };

        let presentation_mode = surface
            .compositor
            .pending_frame()
            .map(|frame| frame.presentation_mode);

        if presentation_mode != Some(PresentationMode::Async)
            && output_state
                .vblank_throttle
                .throttle(refresh_interval, time, move |state| {
                    let meta = DrmEventMetadata {
                        sequence: meta.sequence,
                        time: DrmEventTime::Monotonic(Duration::ZERO),
                    };

                    if let Some(output) =
                        state
                            .backend
                            .tty()
                            .on_vblank(&mut state.niri, node, crtc, meta)
                    {
                        state.signal_fifo(&output);
                    }
                })
        {
            // Throttled.
            return None;
        }

        let mut redraw_needed =
            match mem::replace(&mut output_state.redraw_state, RedrawState::Idle) {
                RedrawState::WaitingForVBlank { redraw_needed } => redraw_needed,
                state @ (RedrawState::Idle
                | RedrawState::Queued
                | RedrawState::WaitingForEstimatedVBlank(_)
                | RedrawState::WaitingForEstimatedVBlankAndQueued(_)) => {
                    // This is an error!() because it shouldn't happen, but on some systems it
                    // somehow does. Kernel sending rogue vblank events?
                    //
                    // https://github.com/niri-wm/niri/issues/556
                    // https://github.com/niri-wm/niri/issues/615
                    error!(
                        "unexpected redraw state for output {name} (should be WaitingForVBlank); \
                     can happen when resuming from sleep or powering on monitors: {state:?}"
                    );
                    true
                }
            };

        // Only the queued frame can be newly committed here. The frame whose vblank
        // we're processing has already been accepted. Snapshot before Smithay dequeues it.
        let queued = surface.compositor.queued_frame().map(|frame| {
            (
                surface.compositor.pending_color_state(),
                frame.user_data.color_key,
                frame.user_data.lock_id.clone(),
            )
        });
        // A failure submitting the queued frame cannot undo the flip we just observed.
        let (presented, submission) = surface.compositor.frame_submitted_with_result()?;
        let FrameData {
            lock_id: presented_lock,
            presentation_feedbacks: mut feedback,
            target_presentation_time,
            ..
        } = presented;
        let mut failed_lock = None;
        let refresh = match refresh_interval {
            Some(refresh) => {
                if output_state.frame_clock.vrr() {
                    Refresh::Variable(refresh)
                } else {
                    Refresh::Fixed(refresh)
                }
            }
            None => Refresh::Unknown,
        };

        // FIXME: ideally should be monotonically increasing for a surface.
        let seq = meta.sequence as u64;
        let mut flags = wp_presentation_feedback::Kind::HwCompletion;

        if presentation_mode != Some(PresentationMode::Async) {
            flags.insert(wp_presentation_feedback::Kind::Vsync);
        }

        if !presentation_time.is_zero() {
            flags.insert(wp_presentation_feedback::Kind::HwClock);
        }

        feedback.presented::<_, smithay::utils::Monotonic>(time, refresh, seq, flags);

        if !presentation_time.is_zero() {
            let misprediction_s =
                presentation_time.as_secs_f64() - target_presentation_time.as_secs_f64();
            tracy_client::Client::running().unwrap().plot(
                surface.presentation_misprediction_plot_name,
                misprediction_s * 1000.,
            );
        }
        if let Err(err) = submission {
            if let Some((attempted, key, lock_id)) = queued {
                // A queued frame can predate a VRR change, config reload or VT switch.
                // Do not spend the new link's retry budget on its failure.
                if key != surface.color_retries.key(surface.compositor.vrr_enabled()) {
                    // Re-stage any outstanding neutral/clear step on the current link.
                    // The obsolete failure must not block cleanup or reject the new target.
                    surface.color_update_deferred = true;
                    surface.last_blend = None;
                    restore_accepted_color_state(surface);
                } else {
                    recover_after_submission_error(
                        surface,
                        attempted,
                        output_state.frame_clock.vrr(),
                        &err,
                    );
                }
                if !surface.color_update_deferred && !surface.retry_vrr() {
                    failed_lock = lock_id;
                }
            }
            let err: SwapBuffersError = err.into();
            warn!("error submitting queued frame: {err:?}");
        }

        // This timestamp belongs to the old frame. Submitting the queued frame can
        // change VRR and reset the clock for the next presentation.
        output_state.frame_clock.presented(presentation_time);
        let vrr_changed = publish_committed_frame(&output, surface, &mut output_state.frame_clock);
        redraw_needed |= advance_vsif_recovery(surface);
        redraw_needed |= surface.color_update_deferred || surface.retry_vrr();

        // A gamma change deferred by the post-blend encode offload can go through once the
        // compositor has committed a frame resetting the gamma LUT.
        let gamma_deferred = surface.pending_gamma_change.is_some();
        if gamma_deferred && !surface.compositor.post_blend_encode_owns_gamma() {
            let ramp = surface.pending_gamma_change.take().unwrap();
            let ramp = ramp.as_deref();
            let res = if let Some(gamma_props) = &mut surface.gamma_props {
                gamma_props.set_gamma(&device.drm, ramp)
            } else {
                set_gamma_for_crtc(&device.drm, crtc, ramp)
            };
            if let Err(err) = res {
                warn!("error applying deferred gamma change: {err:?}");
            }
        }

        if let Some(last_sequence) = output_state.last_drm_sequence {
            let delta = meta.sequence as f64 - last_sequence as f64;
            tracy_client::Client::running()
                .unwrap()
                .plot(surface.sequence_delta_plot_name, delta);
        }
        output_state.last_drm_sequence = Some(meta.sequence);

        if surface.compositor.pending_frame().is_some() {
            // A queued frame submitted behind this flip needs its own vblank.
            output_state.redraw_state = RedrawState::WaitingForVBlank { redraw_needed };
        } else if redraw_needed || output_state.unfinished_animations_remain {
            let vblank_frame = tracy_client::Client::running()
                .unwrap()
                .non_continuous_frame(surface.vblank_frame_name);
            surface.vblank_frame = Some(vblank_frame);

            niri.queue_redraw(&output);
        } else {
            niri.send_frame_callbacks(&output);
        }

        if vrr_changed {
            self.refresh_ipc_outputs(niri);
        }
        if let Some(id) = presented_lock {
            niri.finish_lock_frame(&output, id, true);
        }
        if let Some(id) = failed_lock {
            niri.finish_lock_frame(&output, id, false);
        }
        Some(output)
    }

    fn on_estimated_vblank_timer(&self, niri: &mut Niri, output: Output) -> Option<Output> {
        let span = tracy_client::span!("Tty::on_estimated_vblank_timer");

        let name = output.name();
        span.emit_text(&name);

        let output_state = niri.output_state.get_mut(&output)?;
        output_state.redraw_state.take_estimated_vblank()?;

        // We waited for the timer, now we can send frame callbacks again.
        output_state.frame_callback_sequence = output_state.frame_callback_sequence.wrapping_add(1);

        // The timer fired just in front of a redraw.
        if matches!(output_state.redraw_state, RedrawState::Queued) {
            return Some(output);
        }

        // A failed render clears a queued redraw in Niri::redraw. Keep transition
        // retries here so cleanup also progresses on a static desktop.
        let color_redraw = output
            .user_data()
            .get::<TtyOutputState>()
            .and_then(|state| {
                let device = self.devices.get(&state.node)?;
                device
                    .drm
                    .is_active()
                    .then_some(device)?
                    .surfaces
                    .get(&state.crtc)
            })
            .is_some_and(|surface| surface.color_update_deferred || surface.retry_vrr());
        if output_state.unfinished_animations_remain || color_redraw {
            niri.queue_redraw(&output);
        } else {
            niri.send_frame_callbacks(&output);
        }

        Some(output)
    }

    pub fn seat_name(&self) -> String {
        self.session.seat()
    }

    pub fn primary_renderer(&mut self) -> Option<super::PrimaryRenderer<'_>> {
        let renderer = self
            .gpu_manager
            .single_renderer(&self.primary_render_node)
            .ok()?;
        Some(super::PrimaryRenderer::Tty(renderer))
    }

    pub fn render_on_output_device(&self) -> bool {
        self.render_on_output_device
    }

    pub fn render_node_for_output(&self, output: &Output) -> DrmNode {
        let output_node = output
            .user_data()
            .get::<TtyOutputState>()
            .and_then(|state| self.devices.get(&state.node))
            .and_then(|device| device.render_node);
        composition_render_node(
            self.render_on_output_device,
            self.primary_render_node,
            output_node,
        )
    }

    pub fn render_status(&self, output: &Output) -> niri_ipc::OutputRenderStatus {
        let state = output.user_data().get::<TtyOutputState>().unwrap();
        let device = self.devices.get(&state.node);
        let surface = device.and_then(|device| device.surfaces.get(&state.crtc));
        let render_node = self.render_node_for_output(output);
        let node_name = |node: DrmNode| {
            node.dev_path().map_or_else(
                || node.to_string(),
                |path| path.to_string_lossy().into_owned(),
            )
        };
        let last_frame = surface.and_then(|surface| surface.last_frame_status);
        // A newly created surface can inherit connector properties from a previous session.
        // Only report them once we have submitted a frame on this surface.
        let current_color_state = surface
            .zip(last_frame)
            .map(|(surface, _)| surface.compositor.current_color_state());

        niri_ipc::OutputRenderStatus {
            name: output.name(),
            render_node: Some(node_name(render_node)),
            scanout_node: Some(node_name(state.node)),
            cross_gpu_composition: device
                .and_then(|device| device.render_node)
                .map(|output_node| render_node != output_node),
            vrr_enabled: last_frame.and_then(|frame| frame.vrr_enabled),
            hdr_enabled: current_color_state.map(is_hdr_color_state),
            hdr_signal: current_color_state.and_then(connector_hdr_signal),
            hdr_details: surface.map(|surface| {
                let config = self.config.borrow();
                let requested = config
                    .outputs
                    .find(&surface.name)
                    .and_then(|o| o.hdr.as_ref());
                let vrr = surface.compositor.vrr_enabled();
                let retry = surface.color_retries.current(vrr);
                HdrRenderStatus {
                    current: current_color_state,
                    fullscreen_hdr_input: last_frame.and_then(|frame| frame.fullscreen_hdr_input),
                    content_hint: last_frame.and_then(|frame| frame.content_hint),
                    hdr_requested: last_frame.is_some_and(|frame| frame.hdr_requested),
                    dither_active: last_frame.is_some_and(|frame| frame.dither_active),
                    transition_pending: surface.compositor.queued_frame().is_some()
                        || last_frame.and_then(|frame| frame.vrr_enabled) != Some(vrr)
                        || surface.color_update_deferred
                        || surface.retry_color_restore
                        || surface.hdr_vsif_recovery.in_progress()
                        || Some(surface.compositor.pending_color_state()) != current_color_state,
                    format: surface.compositor.format(),
                    edid: surface.caps.edid,
                    dolby_vision: surface.caps.dolby_vision,
                    hdr_supported: surface.caps.supported(),
                    hdr10_rejected: retry.failed_color_state.and_then(connector_hdr_signal)
                        == Some(niri_ipc::OutputHdrSignal::Hdr10),
                    ll_dv_rejected: retry.ll_dv_attempt == LldvAttempt::Hdr10,
                    ll_dv_link_failure: retry.ll_dv_link_failure.as_deref(),
                    vsif_supported: surface.caps.vsif,
                    ll_dv_bpc: surface.ll_dv_bpc,
                }
                .to_ipc(requested, OutputColorState::committed_frame(output))
            }),
            last_frame: last_frame.map(FrameRenderStatus::to_ipc),
        }
    }

    /// Uses the same GPU as composition, without copying to the output's scanout GPU.
    pub fn renderer_for_output(&mut self, output: &Output) -> Option<super::PrimaryRenderer<'_>> {
        let node = self.render_node_for_output(output);
        let renderer = self.gpu_manager.single_renderer(&node).ok()?;
        Some(super::PrimaryRenderer::Tty(renderer))
    }

    /// Apply changes such as custom shaders to every GPU used for composition.
    pub fn for_each_renderer(&mut self, mut f: impl FnMut(&mut TtyRenderer<'_>)) {
        for node in &self.initialized_render_nodes {
            match self.gpu_manager.single_renderer(node) {
                Ok(mut renderer) => f(&mut renderer),
                Err(err) => warn!(%node, "error accessing renderer: {err:?}"),
            }
        }
    }

    fn initialize_renderer(&mut self, node: DrmNode) -> anyhow::Result<()> {
        if self.initialized_render_nodes.contains(&node) {
            return Ok(());
        }

        let mut renderer = self.gpu_manager.single_renderer(&node)?;
        if let Some(gles) = renderer.as_gles_renderer() {
            resources::init(gles);
            shaders::init(gles);
            blend::FrameBlendState::init(gles);
        } else if let Some(vulkan) = renderer.as_vulkan_renderer() {
            shaders::init_vulkan(vulkan);
            info!(%node, "running on the vulkan renderer");
        }
        crate::render_helpers::texture::set_texture_portability(
            &mut renderer,
            self.render_on_output_device,
        );

        let config = self.config.borrow();
        if let Some(src) = config.animations.window_resize.custom_shader.as_deref() {
            shaders::set_custom_resize_program(&mut renderer, Some(src));
        }
        if let Some(src) = config.animations.window_close.custom_shader.as_deref() {
            shaders::set_custom_close_program(&mut renderer, Some(src));
        }
        if let Some(src) = config.animations.window_open.custom_shader.as_deref() {
            shaders::set_custom_open_program(&mut renderer, Some(src));
        }

        self.initialized_render_nodes.insert(node);
        Ok(())
    }

    pub fn with_primary_renderer<T>(
        &mut self,
        f: impl FnOnce(&mut GlesRenderer) -> T,
    ) -> Option<T> {
        let mut renderer = self
            .gpu_manager
            .single_renderer(&self.primary_render_node)
            .ok()?;
        let gles_renderer = renderer.as_gles_renderer()?;
        Some(f(gles_renderer))
    }

    pub fn primary_render_node(&mut self) -> Option<DrmNode> {
        // Only meaningful while the primary renderer exists.
        self.gpu_manager
            .single_renderer(&self.primary_render_node)
            .ok()
            .map(|_| self.primary_render_node)
    }

    pub fn render(
        &mut self,
        niri: &mut Niri,
        output: &Output,
        target_presentation_time: Duration,
    ) -> RenderResult {
        let span = tracy_client::span!("Tty::render");

        let mut rv = RenderResult::Skipped;
        self.refresh_vrr(niri, output);
        let render_node = self.render_node_for_output(output);

        let tty_state: &TtyOutputState = output.user_data().get().unwrap();
        let Some(device) = self.devices.get_mut(&tty_state.node) else {
            error!("missing output device");
            return rv;
        };

        let Some(surface) = device.surfaces.get_mut(&tty_state.crtc) else {
            error!("missing surface");
            return rv;
        };

        span.emit_text(&surface.name.connector);

        if !device.drm.is_active() {
            // This branch hits any time we try to render while the user had switched to a
            // different VT, so don't print anything here.
            return rv;
        }

        // Reconcile the output's blend space and HDR signalling with the config and content.
        //
        // With hdr mode="on", the connector stays in HDR (BT.2020 + PQ) and the desktop is
        // composited into that blend space. In auto mode, HDR engages only while a fullscreen
        // surface carries an HDR image description (passthrough), so the output is SDR
        // otherwise.
        //
        // The connector state is only *staged* here; smithay applies it inside its own commit
        // as a single atomic modeset together with mode, CRTC and plane state (committing
        // connector color properties standalone hangs some drivers, notably nvidia).
        let (
            blend_hdr,
            blend_ll_dv,
            reference_luminance,
            edid_hdr,
            peak_override,
            linear_requested,
            dither,
            fullscreen_hdr,
            content_hint,
            hdr_requested,
            requested_hdr10,
        ) = {
            let config = self.config.borrow();
            let output_config = config.outputs.find(&surface.name);
            let hdr_config = output_config.and_then(|o| o.hdr.clone());
            let ll_dv_bpc = surface.ll_dv_bpc;
            let peak = hdr_config
                .as_ref()
                .and_then(|h| h.peak_luminance)
                .map(|v| v.0);
            let hdr10_edid = surface.caps.edid.with_peak_luminance(peak);
            let hdr_allowed = hdr_config.is_some() && surface.caps.supported();
            let max_bpc = output_config
                .map(|o| effective_max_bpc(o, &surface.caps.max_bpc_range))
                .unwrap_or(None);
            let always_on = hdr_config.as_ref().is_some_and(|h| h.mode == HdrMode::On);
            let reference_luminance = hdr_config
                .as_ref()
                .and_then(|h| h.reference_luminance)
                .map(|v| v.0.round().clamp(1., 10000.))
                .unwrap_or(DEFAULT_REFERENCE_LUMINANCE);
            drop(config);

            let source = hdr_config
                .as_ref()
                .filter(|_| hdr_allowed)
                .map(|hdr| niri.output_hdr_source(output, hdr))
                .unwrap_or_default();
            let fullscreen_hdr = source.surface;
            let requested_signal = hdr_config
                .as_ref()
                .map(|h| h.signal)
                .unwrap_or_default()
                .for_content(source.hint.unwrap_or_default());
            let blend_hdr = hdr_allowed && (always_on || fullscreen_hdr.is_some());

            let hdr_metadata = if blend_hdr {
                // The HDR metadata stays fixed for as long as the output stays in HDR. Any change
                // of the infoframe is a full modeset on nvidia whenever the GPU has a non-HDMI
                // connector (NVKMS only synchronizes infoframes with flips on all-HDMI devices),
                // which blanks the screen through the fullscreen animation. Niri maps content to
                // the display's own peak luminance anyway, so the content's metadata tells the
                // sink little.
                //
                // With mode="on" it always comes from the sink's EDID. In auto mode, entering HDR
                // is a modeset regardless, so it is taken from the content that engages HDR and
                // then kept until HDR is left.
                let pending = surface.compositor.pending_color_state();
                let hdr_metadata = match surface.color_retries.reusable_hdr10(pending) {
                    Some(metadata) if !always_on => metadata,
                    _ if always_on => display_hdr_metadata(&hdr10_edid),
                    _ => fullscreen_hdr
                        .as_ref()
                        .map(|(_, desc)| build_hdr_metadata(desc, &hdr10_edid))
                        .unwrap_or_else(|| display_hdr_metadata(&hdr10_edid)),
                };
                Some(hdr_metadata)
            } else {
                None
            };
            let desired =
                hdr_connector_color_state(hdr_metadata, requested_signal, max_bpc, ll_dv_bpc);

            let fallback = hdr_connector_color_state(hdr_metadata, HdrSignal::Hdr10, max_bpc, None);
            if !reconcile_connector_color_state(surface, desired, fallback) {
                // Never submit pixels under a rejected pending state. Transient failures
                // need a timer even when the desktop has no other damage.
                if surface.color_update_deferred {
                    queue_estimated_vblank_timer(niri, output.clone(), target_presentation_time);
                    return RenderResult::Retry;
                }
                return rv;
            }

            // A failed state change must not leave PQ pixels paired with SDR signalling,
            // or vice versa. Render for the state Smithay actually has staged.
            let staged = surface.compositor.pending_color_state();
            // A failed rollback test leaves the rejected property staged. A new
            // signal can still make the request viable, just like a new mode.
            if surface
                .vrr_failure
                .and_then(|f| f.restore_for(staged))
                .is_some()
            {
                if surface.retry_vrr() {
                    queue_estimated_vblank_timer(niri, output.clone(), target_presentation_time);
                    return RenderResult::Retry;
                }
                return rv;
            }
            (
                is_hdr_color_state(staged),
                is_ll_dv_state(staged),
                reference_luminance,
                surface
                    .caps
                    .edid
                    .for_frame(staged, surface.caps.dolby_vision, peak),
                peak,
                hdr_config.as_ref().is_some_and(|h| h.linear_blending),
                hdr_config.is_some_and(|h| h.dither),
                fullscreen_hdr,
                source.hint,
                blend_hdr,
                hdr_metadata,
            )
        };

        // Per-element scanout color transforms: reproduce the blend shaders' conversions in
        // the plane color pipeline (kernel 6.19+ drm_colorop) so color-mismatched fullscreen
        // content can still be scanned out directly. On HDR outputs, unlisted elements are
        // denied scanout entirely so raw values can never bypass the blend space. On SDR
        // outputs the shaders assume the default reference white regardless of config.
        // Content the shaders would tone map is denied scanout too (the parametric pipeline
        // cannot express the curve), so composition and scanout never disagree.
        let scanout_ref_lum = if blend_hdr {
            reference_luminance
        } else {
            DEFAULT_REFERENCE_LUMINANCE
        };
        let peak_luminance =
            blend::output_peak_luminance(blend_hdr, scanout_ref_lum, edid_hdr.max_luminance);

        // A blend-space change alters what every shader outputs without any element damage;
        // force a full redraw. The cursor plane's contents bypass the renderer entirely, so
        // they get the equivalent sRGB-to-PQ encode on the CPU instead.
        let blend = blend_hdr.then_some((reference_luminance, peak_luminance));
        let mut renderer = match self.gpu_manager.renderer(
            &render_node,
            &device.render_node.unwrap_or(self.primary_render_node),
            surface.compositor.format(),
        ) {
            Ok(renderer) => renderer,
            Err(err) => {
                warn!(%render_node, "error creating renderer for output GPU: {err:?}");
                if surface.submission_retry.retry_render() {
                    surface.color_update_deferred = true;
                    queue_estimated_vblank_timer(niri, output.clone(), target_presentation_time);
                    return RenderResult::Retry;
                }
                return rv;
            }
        };

        // Prepare before building snapshots. Only the staged HDR signal may use
        // linear composition, and a failed FP16 probe must leave the fast path intact.
        let display_primaries = surface.ll_dv_primaries.filter(|_| blend_ll_dv);
        let dither_10bit =
            dither && HDR_TEN_BIT_COLOR_FORMATS.contains(&surface.compositor.format());
        surface.composition.set_dither_10bit(dither_10bit);
        let changed = surface.composition.prepare(
            &mut renderer,
            output.current_mode().unwrap().size,
            blend,
            linear_requested,
            display_primaries,
        );
        let linear = surface.composition.linear();
        if surface.last_blend != Some(blend) || changed {
            surface.last_blend = Some(blend);
            surface.compositor.reset_buffers();
            surface
                .compositor
                .set_cursor_buffer_transform(blend.map(|(ref_lum, _)| {
                    let encoder = blend::SrgbToPqEncoder::new((ref_lum / 10000.) as f32);
                    Box::new(move |data: &mut [u8], stride: u32, size: (u32, u32)| {
                        encoder.apply(data, stride, size);
                    }) as Box<_>
                }));
            // Frames offloading the PQ encode to the gamma LUT (see use_post_blend_encode below)
            // need the cursor in the same normalized linear light as the scanned out surface.
            surface
                .compositor
                .set_cursor_buffer_transform_post_blend(blend.map(|(ref_lum, peak_lum)| {
                    let encoder = blend::SrgbToPqEncoder::new_linear((ref_lum / peak_lum) as f32);
                    Box::new(move |data: &mut [u8], stride: u32, size: (u32, u32)| {
                        encoder.apply(data, stride, size);
                    }) as Box<_>
                }));
        }

        let ctx = RenderCtx {
            renderer: &mut renderer,
            target: RenderTarget::Output,
            xray: None,
        };
        let mut elements = niri.render_to_vec(ctx, output, true);

        // Visualize the damage, if enabled.
        if niri.debug_draw_damage {
            let output_state = niri.output_state.get_mut(output).unwrap();
            draw_damage(&mut output_state.debug_damage_tracker, &mut elements);
        }

        // Forced composition cannot use any plane transforms. Clear Smithay's previous
        // map but skip the element scan and the second walk over all window surfaces.
        let force_composition = linear || blend_ll_dv || surface.hdr_vsif_recovery.in_progress();
        #[allow(clippy::mutable_key_type)] // Id's Eq/Hash are stable.
        let transforms = if force_composition {
            HashMap::new()
        } else {
            let candidates = wayland_scanout_candidates(&mut renderer, &elements);
            niri.scanout_color_transforms(
                output,
                &candidates,
                blend_hdr,
                scanout_ref_lum,
                peak_luminance,
            )
        };

        // Planes whose color pipelines can't apply the PQ encode (nvidia's always end in linear
        // light) can still scan out a single fullscreen surface by moving the encode behind
        // blending, onto the CRTC gamma LUT. The compositor owns the gamma LUT while this is
        // enabled, so gamma-control ramps keep it disabled (see Tty::set_gamma).
        let gamma_in_use = surface.pending_gamma_change.is_some()
            || surface
                .gamma_props
                .as_ref()
                .is_some_and(|props| props.previous_blob.is_some());
        let post_blend = (blend_hdr
            && !force_composition
            && !gamma_in_use
            && self.config.borrow().debug.scanout_post_blend_encode)
            .then(|| blend::hdr_post_blend_encode(peak_luminance));
        #[allow(clippy::mutable_key_type)] // Id's Eq/Hash are stable.
        let linear_transforms = match post_blend {
            Some(encode) => transforms
                .iter()
                .filter_map(|(id, transform)| {
                    let linear = blend::post_blend_linear_transform((*transform)?, encode)?;
                    Some((id.clone(), linear))
                })
                .collect(),
            None => HashMap::new(),
        };

        surface
            .compositor
            .use_color_transforms(transforms, blend_hdr);
        let post_blend_enabled = surface
            .compositor
            .use_post_blend_encode(post_blend, linear_transforms);
        if post_blend.is_some() && !post_blend_enabled && !surface.post_blend_unsupported_logged {
            surface.post_blend_unsupported_logged = true;
            debug!(
                connector = surface.name.connector,
                "post-blend encode offload unsupported (no GAMMA_LUT or primary plane color pipelines)"
            );
        }

        // Overlay planes are disabled by default as they cause weird performance issues on my
        // system.
        let cursor_update_deadline = niri.output_state[output]
            .frame_clock
            .cursor_update_deadline(get_monotonic_time());
        let (flags, presentation_mode) = {
            let debug = &self.config.borrow().debug;

            let primary_scanout_flag = if debug.restrict_primary_scanout_to_matching_format {
                FrameFlags::ALLOW_PRIMARY_PLANE_SCANOUT
            } else {
                FrameFlags::ALLOW_PRIMARY_PLANE_SCANOUT_ANY
            };
            let mut flags = primary_scanout_flag | FrameFlags::ALLOW_CURSOR_PLANE_SCANOUT;

            let presentation_mode = presentation_mode(
                niri.is_locked(),
                debug.force_tearing,
                niri.output_allows_tearing(output),
            );

            if debug.enable_overlay_planes {
                flags.insert(FrameFlags::ALLOW_OVERLAY_PLANE_SCANOUT);
            }
            if debug.disable_direct_scanout {
                flags.remove(primary_scanout_flag);
                flags.remove(FrameFlags::ALLOW_OVERLAY_PLANE_SCANOUT);
            }
            if debug.disable_cursor_plane {
                flags.remove(FrameFlags::ALLOW_CURSOR_PLANE_SCANOUT);
            }
            if force_composition {
                // Linear composition must include all planes, even the cursor,
                // so all alpha blending happens before the one PQ encode.
                // Keep experimental LLDV and VSIF recovery on a compositor buffer
                // encoded for the staged signal.
                // Direct scanout and cursor/overlay planes can select other formats or
                // color pipelines that have not been validated for this transport.
                flags.remove(primary_scanout_flag);
                flags.remove(FrameFlags::ALLOW_OVERLAY_PLANE_SCANOUT);
                flags.remove(FrameFlags::ALLOW_CURSOR_PLANE_SCANOUT);
            }
            if debug.skip_cursor_only_updates_during_vrr && cursor_update_deadline.is_some() {
                flags.insert(FrameFlags::SKIP_CURSOR_ONLY_UPDATES);
            }

            if blend_hdr && !force_composition {
                // The cursor plane is filled without going through GLES; its contents get a
                // CPU blend-space encode on every cursor image change instead (see
                // set_cursor_buffer_transform above). A composited cursor is an extra
                // element on top of fullscreen content, blocking primary-plane direct
                // scan-out whenever it's visible, so the plane stays on by default (the
                // LUT-accelerated encode is cheap) with a debug opt-out.
                if debug.disable_cursor_plane_on_hdr {
                    flags.remove(FrameFlags::ALLOW_CURSOR_PLANE_SCANOUT);
                } else if !niri.cursor_content_is_plain_sdr() {
                    // The CPU encode assumes plain sRGB content; the rare non-SDR client
                    // cursor falls back to primary-plane composition.
                    flags.remove(FrameFlags::ALLOW_CURSOR_PLANE_SCANOUT);
                }
                // Primary- and overlay-plane scanout stay allowed: every candidate window has a
                // scanout color transform (see use_color_transforms above), so mismatched
                // content is converted by the plane's color pipeline, composited when the
                // hardware can't express the conversion, and unlisted elements are denied
                // scanout.
            }

            (flags, presentation_mode)
        };

        // Hand them over to the DRM.
        let attempted = surface.compositor.pending_color_state();
        let drm_compositor = &mut surface.compositor;
        let render_frame_result = drm_compositor.render_frame_with_composition(
            &mut renderer,
            &elements,
            [0.; 4],
            flags,
            presentation_mode,
            |tracker, renderer, target, age, elements, clear| {
                surface
                    .composition
                    .render(tracker, renderer, target, age, elements, clear)
            },
        );
        surface.composition.finish(&mut renderer);
        match render_frame_result {
            Ok(res) => {
                // Log primary-plane scan-out transitions with the per-element denial
                // reasons: on Nvidia the plane color pipelines reject most transforms
                // (ColorTransformUnsupported), and this makes the fallback visible in logs.
                let is_direct_scanout =
                    !matches!(res.primary_element, PrimaryPlaneElement::Swapchain(_));
                if surface.was_direct_scanout != Some(is_direct_scanout) {
                    if is_direct_scanout {
                        debug!(
                            connector = surface.name.connector,
                            "direct scan-out engaged on primary plane"
                        );
                    } else {
                        let denied: Vec<_> = res
                            .states
                            .states
                            .values()
                            .filter_map(|state| match state.presentation_state {
                                RenderElementPresentationState::Rendering {
                                    reason: Some(reason),
                                } => Some(reason),
                                _ => None,
                            })
                            .collect();
                        debug!(
                            connector = surface.name.connector,
                            ?denied,
                            "compositing on primary plane"
                        );
                    }
                    surface.was_direct_scanout = Some(is_direct_scanout);
                }

                let needs_sync = res.needs_sync()
                    || self
                        .config
                        .borrow()
                        .debug
                        .wait_for_frame_completion_before_queueing;
                if needs_sync {
                    if let PrimaryPlaneElement::Swapchain(element) = &res.primary_element {
                        let _span = tracy_client::span!("wait for completion");
                        if let Err(err) = element.sync.wait() {
                            warn!("error waiting for frame completion: {err:?}");
                        }
                    }
                }

                // GLES/Vulkan publish the dependencies of each actual submission,
                // including earlier offscreen and capture reads, before releasing buffers.
                niri.update_primary_scanout_output(output, &res.states);
                if let Some(dmabuf_feedback) = surface.dmabuf_feedback.as_ref() {
                    niri.send_dmabuf_feedbacks(output, dmabuf_feedback, &res.states);
                }

                if !res.is_empty {
                    let presentation_feedbacks =
                        niri.take_presentation_feedbacks(output, &res.states);
                    let mut description = niri.output_description_for_frame(
                        output,
                        blend_hdr,
                        Some((
                            edid_hdr.min_luminance,
                            edid_hdr.max_luminance,
                            edid_hdr.max_frame_avg_luminance,
                        )),
                    );
                    // Clients can target the display even when PQ blending skips the gamut clamp.
                    description.mastering_primaries = display_primaries;
                    let data = FrameData {
                        lock_id: niri.pending_lock_id(),
                        presentation_feedbacks,
                        target_presentation_time,
                        color_key: surface.color_retries.key(drm_compositor.vrr_enabled()),
                        requested_hdr10,
                        render_status: FrameRenderStatus {
                            content_hint,
                            hdr_requested,
                            dither_active: linear && dither_10bit,
                            ..FrameRenderStatus::new(
                                is_direct_scanout,
                                &res.states,
                                fullscreen_hdr.filter(|_| blend_hdr && !niri.is_locked()),
                            )
                        },
                        color_description: FrameColor {
                            description,
                            signal: blend_hdr.then_some(if blend_ll_dv {
                                HdrSignal::LowLatencyDolbyVision
                            } else {
                                HdrSignal::Hdr10
                            }),
                            peak_override,
                            linear_blending: linear,
                        },
                    };

                    match drm_compositor.queue_frame(data) {
                        Ok(()) => {
                            let output_state = niri.output_state.get_mut(output).unwrap();
                            let vrr_changed = publish_committed_frame(
                                output,
                                surface,
                                &mut output_state.frame_clock,
                            );
                            if let Some(token) = output_state.cursor_update_timer.take() {
                                niri.event_loop.remove(token);
                            }
                            let new_state = RedrawState::WaitingForVBlank {
                                redraw_needed: advance_vsif_recovery(surface)
                                    || surface.color_update_deferred,
                            };
                            match mem::replace(&mut output_state.redraw_state, new_state) {
                                RedrawState::Idle => unreachable!(),
                                RedrawState::Queued => (),
                                RedrawState::WaitingForVBlank { .. } => unreachable!(),
                                RedrawState::WaitingForEstimatedVBlank(_) => unreachable!(),
                                RedrawState::WaitingForEstimatedVBlankAndQueued(token) => {
                                    niri.event_loop.remove(token);
                                }
                            };

                            // We queued this frame successfully, so the current client buffers were
                            // latched. We can send frame callbacks now, since a new client commit
                            // will no longer overwrite this frame and will wait for a VBlank.
                            output_state.frame_callback_sequence =
                                output_state.frame_callback_sequence.wrapping_add(1);

                            if vrr_changed {
                                self.refresh_ipc_outputs(niri);
                            }
                            return RenderResult::Submitted;
                        }
                        Err(err) => {
                            recover_after_submission_error(
                                surface,
                                attempted,
                                niri.output_state[output].frame_clock.vrr(),
                                &err,
                            );
                            warn!("error queueing frame: {err:?}");
                        }
                    }
                } else {
                    rv = RenderResult::NoDamage;
                    if flags.contains(FrameFlags::SKIP_CURSOR_ONLY_UPDATES) {
                        if let Some(deadline) = cursor_update_deadline {
                            queue_cursor_update_timer(niri, output, deadline);
                        }
                    }
                }
            }
            Err(err) => {
                if let RenderFrameError::PrepareFrame(err) = &err {
                    recover_after_frame_error(surface, attempted, err);
                } else if surface.submission_retry.retry_render() {
                    surface.color_update_deferred = true;
                }
                // Can fail if we switched to a different TTY.
                warn!("error rendering frame: {err}");
            }
        }

        // We're not expecting a vblank right after this.
        drop(surface.vblank_frame.take());

        // The timer also drives deferred color transitions. An immediate redraw here can
        // spin on a busy swapchain when no pixels changed.
        // The outer redraw clears a queued redraw when a render was skipped. Let the
        // timer drive the one-shot PQ fallback even if no client damages another frame.
        surface.color_update_deferred |= linear && !surface.composition.linear();
        queue_estimated_vblank_timer(niri, output.clone(), target_presentation_time);

        // The timer alone only guarantees frame callbacks, not another submission.
        if surface.color_update_deferred || surface.retry_vrr() {
            return RenderResult::Retry;
        }
        rv
    }

    pub fn change_vt(&mut self, vt: i32) {
        if let Err(err) = self.session.change_vt(vt) {
            warn!("error changing VT: {err}");
        }
    }

    pub fn suspend(&self) {
        #[cfg(feature = "dbus")]
        if let Err(err) = suspend() {
            warn!("error suspending: {err:?}");
        }
    }

    pub fn toggle_debug_tint(&mut self) {
        self.debug_tint = !self.debug_tint;

        for device in self.devices.values_mut() {
            for surface in device.surfaces.values_mut() {
                let compositor = &mut surface.compositor;

                let mut flags = compositor.debug_flags();
                flags.set(DebugFlags::TINT, self.debug_tint);
                compositor.set_debug_flags(flags);
            }
        }
    }

    pub fn import_dmabuf(&mut self, dmabuf: &Dmabuf) -> bool {
        if self.render_on_output_device {
            if !self.gpu_manager.validate_dmabuf_import(dmabuf) {
                return false;
            }
            self.imported_dmabufs.retain(|weak| !weak.is_gone());
            self.imported_dmabufs.insert(dmabuf.weak());
            return true;
        }

        let mut renderer = match self.gpu_manager.single_renderer(&self.primary_render_node) {
            Ok(renderer) => renderer,
            Err(err) => {
                debug!("error creating renderer for primary GPU: {err:?}");
                return false;
            }
        };

        match renderer.import_dmabuf(dmabuf, None) {
            Ok(_texture) => {
                if dmabuf.node().is_none() {
                    dmabuf.set_node(Some(self.primary_render_node));
                }
                true
            }
            Err(err) => {
                debug!("error importing dmabuf: {err:?}");
                false
            }
        }
    }

    pub fn early_import(&mut self, surface: &WlSurface) {
        if self.render_on_output_device {
            // A commit need not belong to a mapped window yet. Import when generating the
            // output's elements instead, so we don't copy buffers to an unrelated GPU or
            // cache it as their source before the destination output is known.
            return;
        }
        if let Err(err) = self.gpu_manager.early_import(
            // We always render on the primary GPU.
            self.primary_render_node,
            surface,
        ) {
            warn!("error doing early import: {err:?}");
        }
    }

    pub fn get_gamma_size(&self, output: &Output) -> anyhow::Result<u32> {
        let tty_state = output.user_data().get::<TtyOutputState>().unwrap();
        let crtc = tty_state.crtc;

        let device = self
            .devices
            .get(&tty_state.node)
            .context("missing device")?;

        let surface = device.surfaces.get(&crtc).context("missing surface")?;
        if let Some(gamma_props) = &surface.gamma_props {
            gamma_props.gamma_size(&device.drm)
        } else {
            let info = device
                .drm
                .get_crtc(crtc)
                .context("error getting crtc info")?;
            Ok(info.gamma_length())
        }
    }

    /// Whether a gamma change is waiting to be applied, e.g. for the post-blend encode offload
    /// to release the gamma LUT, which takes a redraw.
    pub fn has_pending_gamma_change(&self, output: &Output) -> bool {
        let tty_state = output.user_data().get::<TtyOutputState>().unwrap();
        self.devices
            .get(&tty_state.node)
            .and_then(|device| device.surfaces.get(&tty_state.crtc))
            .is_some_and(|surface| surface.pending_gamma_change.is_some())
    }

    pub fn set_gamma(&mut self, output: &Output, ramp: Option<Vec<u16>>) -> anyhow::Result<()> {
        let tty_state = output.user_data().get::<TtyOutputState>().unwrap();
        let crtc = tty_state.crtc;

        let device = self
            .devices
            .get_mut(&tty_state.node)
            .context("missing device")?;
        let surface = device.surfaces.get_mut(&crtc).context("missing surface")?;

        // Cannot change properties while the device is inactive, nor while the compositor
        // owns the gamma LUT for the post-blend encode offload. In the latter case the pending
        // change disables the offload on the next frame, and is applied on the vblank after the
        // gamma LUT was reset (see on_vblank).
        if !self.session.is_active() || surface.compositor.post_blend_encode_owns_gamma() {
            surface.pending_gamma_change = Some(ramp);
            return Ok(());
        }

        let ramp = ramp.as_deref();
        if let Some(gamma_props) = &mut surface.gamma_props {
            gamma_props.set_gamma(&device.drm, ramp)
        } else {
            set_gamma_for_crtc(&device.drm, crtc, ramp)
        }
    }

    fn refresh_ipc_outputs(&self, niri: &mut Niri) {
        let _span = tracy_client::span!("Tty::refresh_ipc_outputs");

        let mut ipc_outputs = HashMap::new();
        let disable_monitor_names = self.config.borrow().debug.disable_monitor_names;

        for (node, device) in &self.devices {
            for (connector, crtc) in device.drm_scanner.crtcs() {
                let connector_name = format_connector_name(connector);
                let physical_size = connector.size();
                let output_name = device.known_crtc_name(&crtc, connector, disable_monitor_names);

                let surface = device.surfaces.get(&crtc);
                let current_crtc_mode = surface.map(|surface| surface.compositor.pending_mode());
                let mut current_mode = None;
                let mut is_custom_mode = false;

                let mut modes: Vec<niri_ipc::Mode> = connector
                    .modes()
                    .iter()
                    .filter(|m| !m.flags().contains(ModeFlags::INTERLACE))
                    .enumerate()
                    .map(|(idx, m)| {
                        if Some(*m) == current_crtc_mode {
                            current_mode = Some(idx);
                        }

                        ipc_mode(*m)
                    })
                    .collect();

                if let Some(crtc_mode) = current_crtc_mode {
                    // Custom mode
                    if crtc_mode.mode_type().contains(ModeTypeFlags::USERDEF) {
                        modes.insert(
                            0,
                            niri_ipc::Mode {
                                is_preferred: false,
                                ..ipc_mode(crtc_mode)
                            },
                        );
                        current_mode = Some(0);
                        is_custom_mode = true;
                    }

                    if current_mode.is_none() {
                        if crtc_mode.flags().contains(ModeFlags::INTERLACE) {
                            warn!("connector mode list missing current mode (interlaced)");
                        } else {
                            error!("connector mode list missing current mode");
                        }
                    }
                }

                let vrr_supported = surface
                    .map(|surface| {
                        matches!(
                            surface.compositor.vrr_supported(connector.handle()),
                            Ok(VrrSupport::Supported | VrrSupport::RequiresModeset)
                        )
                    })
                    .unwrap_or_else(|| {
                        is_vrr_capable(&device.drm, connector.handle()) == Some(true)
                    });
                let output = niri.global_space.outputs().find(|output| {
                    let tty_state: &TtyOutputState = output.user_data().get().unwrap();
                    tty_state.node == *node && tty_state.crtc == crtc
                });
                let logical = output.map(logical_output);
                let vrr_enabled = output
                    .and_then(|output| niri.output_state.get(output))
                    .is_some_and(|state| state.frame_clock.vrr());

                let id = device.known_crtcs.get(&crtc).map(|info| info.id);
                let id = id.unwrap_or_else(|| {
                    error!("crtc for connector {connector_name} missing from known");
                    OutputId::next()
                });

                let props = ConnectorProperties::try_new(&device.drm, connector.handle()).ok();
                let max_bpc = props.as_ref().and_then(|p| p.find(c"max bpc").ok());
                let max_bpc = max_bpc.and_then(|(info, value)| {
                    info.value_type()
                        .convert_value(*value)
                        .as_unsigned_range()
                        .map(|v| v as u8)
                });

                let ipc_output = niri_ipc::Output {
                    name: connector_name,
                    make: output_name.make.unwrap_or_else(|| "Unknown".into()),
                    model: output_name.model.unwrap_or_else(|| "Unknown".into()),
                    serial: output_name.serial,
                    physical_size,
                    modes,
                    current_mode,
                    is_custom_mode,
                    vrr_supported,
                    vrr_enabled,
                    logical,
                    max_bpc,
                };

                ipc_outputs.insert(id, ipc_output);
            }
        }

        let mut guard = self.ipc_outputs.lock().unwrap();
        *guard = ipc_outputs;
        niri.ipc_outputs_changed = true;
    }

    pub fn ipc_outputs(&self) -> Arc<Mutex<IpcOutputMap>> {
        self.ipc_outputs.clone()
    }

    #[cfg(feature = "xdp-gnome-screencast")]
    pub fn primary_gbm_device(&self) -> Option<GbmDevice<DeviceFd>> {
        // Try to find a device corresponding to the primary render node.
        let device = self
            .devices
            .values()
            .find(|d| d.render_node == Some(self.primary_render_node));
        // Otherwise, try to get the device corresponding to the primary node.
        let device = device.or_else(|| self.devices.get(&self.primary_node));

        Some(device?.gbm.clone())
    }

    #[cfg(feature = "xdp-gnome-screencast")]
    pub fn gbm_device_for_output(&self, output: &Output) -> Option<GbmDevice<DeviceFd>> {
        let node = self.render_node_for_output(output);
        if node == self.primary_render_node {
            return self.primary_gbm_device();
        }
        self.devices
            .values()
            .find(|device| device.render_node == Some(node))
            .map(|device| device.gbm.clone())
    }

    pub(crate) fn output_is_cleared(&self, output: &Output) -> bool {
        output
            .user_data()
            .get::<TtyOutputState>()
            .and_then(|s| self.devices.get(&s.node)?.surfaces.get(&s.crtc))
            .is_some_and(|surface| {
                // A second power-off can race the first page flip after wake.
                surface.flip_boundary.cleared && surface.compositor.pending_frame().is_none()
            })
    }

    pub fn set_monitors_active(&mut self, niri: &mut Niri, active: bool) {
        // We only disable the CRTC here, this will also reset the
        // surface state so that the next call to `render_frame` will
        // always produce a new frame and `queue_frame` will change
        // the CRTC to active. This makes sure we always enable a CRTC
        // within an atomic operation.
        if active {
            let mut reconfigure = false;
            for (&node, device) in &mut self.devices {
                reconfigure |= device.refresh_hdr_caps(niri, node);
                device.schedule_hdr_probe(niri, node);
            }
            if reconfigure {
                self.on_output_config_changed(niri);
            }
            return;
        }

        for (&node, device) in &mut self.devices {
            for (&crtc, surface) in &mut device.surfaces {
                if let Err(err) = surface.compositor.clear() {
                    warn!("error clearing drm surface: {err:?}");
                } else {
                    surface.reset_after_clear(niri, node, crtc);
                }
            }
        }
    }

    pub fn set_output_on_demand_vrr(&mut self, niri: &mut Niri, output: &Output, enable_vrr: bool) {
        let _span = tracy_client::span!("Tty::set_output_on_demand_vrr");

        let locked = niri.is_locked();
        let output_state = niri.output_state.get_mut(output).unwrap();
        let demand_changed = output_state.on_demand_vrr_enabled != enable_vrr;
        output_state.on_demand_vrr_enabled = enable_vrr;
        let enable_vrr = enable_vrr && !locked;
        let state: &TtyOutputState = output.user_data().get().unwrap();
        let Some(surface) = self
            .devices
            .get_mut(&state.node)
            .and_then(|device| device.surfaces.get_mut(&state.crtc))
        else {
            return;
        };
        // Cancelling a request ends its retry budget. A rejected setting must
        // still be removed from Smithay before another frame can use this link.
        if demand_changed {
            surface.vrr_failure = surface.vrr_failure.filter(|f| f.restore.is_some());
        } else if surface.compositor.vrr_enabled() == enable_vrr
            || surface.vrr_failure.is_some_and(|f| f.enabled == enable_vrr)
        {
            // Retry an identical failure only at the start of a later frame.
            return;
        }
        if surface.update_vrr(enable_vrr) || surface.retry_vrr() {
            niri.queue_redraw(output);
        }
    }

    fn refresh_vrr(&mut self, niri: &mut Niri, output: &Output) {
        let locked = niri.is_locked();
        let tty_state: &TtyOutputState = output.user_data().get().unwrap();
        let Some(device) = self.devices.get_mut(&tty_state.node) else {
            return;
        };
        if !device.drm.is_active() {
            return;
        }
        let Some(surface) = device.surfaces.get_mut(&tty_state.crtc) else {
            return;
        };
        if surface.was_locked == Some(locked)
            && !surface.retry_vrr()
            && !surface.vrr_failure.is_some_and(|f| f.restore_on_damage)
        {
            return;
        }
        surface.was_locked = Some(locked);

        let output_state = niri.output_state.get_mut(output).unwrap();
        let config = self.config.borrow();
        let enabled = config.outputs.find(&surface.name).is_some_and(|config| {
            effective_vrr(config, output_state.on_demand_vrr_enabled, locked)
        });
        drop(config);

        // Lock surfaces often update very infrequently. Keep them at fixed refresh to
        // avoid VRR brightness flicker, then restore the configured policy on unlock.
        // Stage this before rendering so even the first lock frame uses the new policy.
        if !surface.update_vrr(enabled) {
            return;
        }
        debug!(
            connector = surface.name.connector,
            locked,
            enabled = surface.compositor.vrr_enabled(),
            "staged VRR policy"
        );
    }

    fn compute_ignored_nodes(&self) -> HashSet<DrmNode> {
        let mut ignored_nodes = ignored_nodes_from_config(&self.config.borrow());
        if ignored_nodes.remove(&self.primary_node)
            || ignored_nodes.remove(&self.primary_render_node)
        {
            warn!("ignoring the primary node or render node is not allowed");
        }
        ignored_nodes
    }

    pub fn update_ignored_nodes_config(&mut self, niri: &mut Niri) {
        let _span = tracy_client::span!("Tty::update_ignored_nodes_config");

        // If we're inactive, we can't do anything, but we'll recompute in ActivateSession.
        if !self.session.is_active() {
            return;
        }

        let ignored_nodes = self.compute_ignored_nodes();
        if ignored_nodes == self.ignored_nodes {
            return;
        }
        self.ignored_nodes = ignored_nodes;

        let mut device_list = self
            .udev_dispatcher
            .as_source_ref()
            .device_list()
            .map(|(device_id, path)| (device_id, path.to_owned()))
            .collect::<HashMap<_, _>>();

        let removed_devices = self
            .devices
            .keys()
            .filter(|node| {
                self.ignored_nodes.contains(node) || !device_list.contains_key(&node.dev_id())
            })
            .copied()
            .collect::<Vec<_>>();

        for node in removed_devices {
            device_list.remove(&node.dev_id());
            self.device_removed(node.dev_id(), niri);
        }

        for node in self.devices.keys() {
            device_list.remove(&node.dev_id());
        }

        for (device_id, path) in device_list {
            if let Err(err) = self.device_added(device_id, &path, niri) {
                warn!("error adding device {path:?}: {err:?}");
            }
        }
    }

    fn should_disable_laptop_panels(&self, is_lid_closed: bool) -> bool {
        if !is_lid_closed {
            return false;
        }

        let config = self.config.borrow();
        if !config.debug.keep_laptop_panel_on_when_lid_is_closed {
            // Check if any external monitor is connected.
            for device in self.devices.values() {
                for (connector, _crtc) in device.drm_scanner.crtcs() {
                    if !is_laptop_panel(&format_connector_name(connector)) {
                        return true;
                    }
                }
            }
        }

        false
    }

    /// A logical removal can complete a pending session lock. The monitor is still
    /// attached, so its old pixels must have been cleared before remove_output().
    fn disconnect_for_config(
        &mut self,
        niri: &mut Niri,
        node: DrmNode,
        crtc: crtc::Handle,
    ) -> bool {
        use crate::niri::LockState;
        if matches!(
            niri.lock_state,
            LockState::WaitingForSurfaces { .. } | LockState::Locking { .. }
        ) {
            let surface = self
                .devices
                .get_mut(&node)
                .unwrap()
                .surfaces
                .get_mut(&crtc)
                .unwrap();
            if let Err(err) = surface.compositor.clear() {
                warn!("keeping output attached while locking after a failed clear: {err:?}");
                return false;
            }
        }
        self.connector_disconnected(niri, node, crtc);
        true
    }

    pub fn on_output_config_changed(&mut self, niri: &mut Niri) {
        let _span = tracy_client::span!("Tty::on_output_config_changed");

        // If we're inactive, we can't do anything, so just set a flag for later.
        if !self.session.is_active() {
            self.update_output_config_on_resume = true;
            return;
        }
        self.update_output_config_on_resume = false;

        // An HDMI switch can replace the physical sink without a disconnect event.
        // Recreate only those outputs whose identity actually changed, so the new
        // monitor gets its own output name, rules and Wayland physical properties.
        let mut replacements = Vec::new();
        for (&node, device) in &self.devices {
            for (&crtc, known) in &device.known_crtcs {
                if let Some(name) = &known.replacement_name {
                    replacements.push((node, crtc, name.clone()));
                }
            }
        }
        for (node, crtc, name) in replacements {
            if !self.devices[&node].surfaces.contains_key(&crtc)
                || self.disconnect_for_config(niri, node, crtc)
            {
                self.devices
                    .get_mut(&node)
                    .unwrap()
                    .known_crtcs
                    .remove(&crtc);
                self.register_crtc(node, crtc, CrtcInfo::new(name));
            }
        }
        let locked = niri.is_locked();

        // Figure out if we should disable laptop panels.
        let disable_laptop_panels = self.should_disable_laptop_panels(niri.is_lid_closed);
        let should_disable = |connector: &str| disable_laptop_panels && is_laptop_panel(connector);

        let mut to_disconnect = vec![];
        let mut to_connect = vec![];

        for (&node, device) in &mut self.devices {
            for (&crtc, surface) in device.surfaces.iter_mut() {
                if device
                    .known_crtcs
                    .get(&crtc)
                    .is_some_and(|info| info.replacement_name.is_some())
                {
                    continue;
                }
                let config = self
                    .config
                    .borrow()
                    .outputs
                    .find(&surface.name)
                    .cloned()
                    .unwrap_or_default();
                if config.off || should_disable(&surface.name.connector) {
                    to_disconnect.push((node, crtc));
                    continue;
                }

                // Check if we need to change the mode.
                let Some(connector) = device.drm_scanner.connectors().get(&surface.connector)
                else {
                    error!("missing enabled connector in drm_scanner");
                    continue;
                };

                // The scanout format list (8-bit vs 10-bit) is fixed when the compositor is
                // created, so toggling HDR would otherwise leave an output that was set up as SDR
                // rendering PQ into an 8-bit framebuffer. Recreate the output instead; entering or
                // leaving HDR is a full modeset anyway. HDR10 and LLDV use the same
                // framebuffer formats: changing only the signal must preserve wl_output
                // and layer surfaces, rather than simulate unplugging the monitor.
                let disable_10bit_output = self.config.borrow().debug.disable_10bit_output;
                if output_format_change_requires_recreation(
                    surface.wants_10bit_formats,
                    &config,
                    surface.caps.supported(),
                    disable_10bit_output,
                ) {
                    debug!(
                        "output {:?}: hdr changed, recreating to switch scanout formats",
                        surface.name.connector
                    );
                    to_disconnect.push((node, crtc));
                    // A format-only rebuild keeps this physical sink. A legacy EDID
                    // prefix must not erase a previously confirmed extension block.
                    to_connect.push((
                        node,
                        connector.clone(),
                        crtc,
                        surface.name.clone(),
                        Some(surface.caps.clone()),
                    ));
                    continue;
                }

                let mut mode = None;
                if let Some(modeline) = &config.modeline {
                    match calculate_drm_mode_from_modeline(modeline) {
                        Ok(x) => mode = Some(x),
                        Err(err) => {
                            warn!(
                                "output {:?}: invalid custom modeline; \
                                 falling back to advertised modes: {err:?}",
                                surface.name.connector
                            );
                        }
                    }
                }

                let (mode, fallback) = match mode {
                    Some(x) => (x, false),
                    None => match pick_mode(connector, config.mode) {
                        Some(result) => result,
                        None => {
                            warn!("couldn't pick mode for enabled connector");
                            continue;
                        }
                    },
                };

                // A DRM hotplug notification can follow a commit. Only reopen the retry
                // budget when the configuration for this output actually changed.
                let change_mode = surface.compositor.pending_mode() != mode;
                let color_config = (config.hdr.clone(), config.max_bpc);
                let color_changed = surface.color_config != color_config;
                if color_changed {
                    surface.color_config = color_config;
                    surface.vrr_failure = None;
                    surface.color_retries.reset();
                    // Dither and blend-only changes need a flip even without a modeset.
                    surface.submission_retry.arm();
                    surface.hdr_vsif_recovery.config_changed();
                }

                let output = niri
                    .global_space
                    .outputs()
                    .find(|output| {
                        let tty_state: &TtyOutputState = output.user_data().get().unwrap();
                        tty_state.node == node && tty_state.crtc == crtc
                    })
                    .cloned();
                let Some(output) = output else {
                    error!("missing output for crtc: {crtc:?}");
                    continue;
                };
                let Some(output_state) = niri.output_state.get_mut(&output) else {
                    error!("missing state for output {:?}", surface.name.connector);
                    continue;
                };

                let vrr = effective_vrr(&config, output_state.on_demand_vrr_enabled, locked);
                // A rescan can see the requested value still staged after a rejected
                // flip. Let update_vrr distinguish that from an unchanged policy.
                let vrr_changed = surface.update_vrr(vrr);

                if change_mode {
                    if fallback {
                        let target = config.mode.unwrap();
                        warn!(
                            "output {:?}: configured mode {}x{}{} could not be found, \
                             falling back to preferred",
                            surface.name.connector,
                            target.mode.width,
                            target.mode.height,
                            if let Some(refresh) = target.mode.refresh {
                                format!("@{refresh}")
                            } else {
                                String::new()
                            },
                        );
                    }

                    debug!(
                        "output {:?}: picking mode: {mode:?}",
                        surface.name.connector
                    );
                    if let Err(err) = surface.compositor.use_mode(mode) {
                        warn!("error changing mode: {err:?}");
                        if vrr_changed || color_changed || surface.retry_vrr() {
                            niri.queue_redraw(&output);
                        }
                        continue;
                    }
                    // Only a successfully staged mode makes the old failure cache obsolete.
                    if !color_changed {
                        surface.color_retries.reset();
                        surface.hdr_vsif_recovery.config_changed();
                    }
                    surface.submission_retry.arm();
                    // The first test was against the previous mode. An accepted mode
                    // change provides a new opportunity for the requested VRR policy.
                    if surface.vrr_failure.take().is_some() {
                        surface.update_vrr(vrr);
                    }

                    let wl_mode = Mode::from(mode);
                    output.change_current_state(Some(wl_mode), None, None, None);
                    output.set_preferred(wl_mode);
                    output_state.frame_clock = FrameClock::new(
                        Some(refresh_interval(mode)),
                        output_state.frame_clock.vrr(),
                    );
                    niri.output_resized(&output);
                } else if vrr_changed || color_changed || surface.retry_vrr() {
                    niri.queue_redraw(&output);
                }
            }

            let config = self.config.borrow();
            let disable_monitor_names = config.debug.disable_monitor_names;

            for (connector, crtc) in device.drm_scanner.crtcs() {
                // Check if connected.
                if connector.state() != connector::State::Connected {
                    continue;
                }

                // Check if already enabled.
                if device.surfaces.contains_key(&crtc)
                    || device
                        .non_desktop_connectors
                        .contains(&(connector.handle(), crtc))
                {
                    continue;
                }

                let output_name = device.known_crtc_name(&crtc, connector, disable_monitor_names);

                let config = config
                    .outputs
                    .find(&output_name)
                    .cloned()
                    .unwrap_or_default();

                if !(config.off || should_disable(&output_name.connector)) {
                    to_connect.push((node, connector.clone(), crtc, output_name, None));
                }
            }
        }

        for (node, crtc) in to_disconnect {
            if !self.disconnect_for_config(niri, node, crtc) {
                to_connect.retain(|(n, _, c, _, _)| (*n, *c) != (node, crtc));
            }
        }

        // Sort by output name to get more predictable first focused output at initial compositor
        // startup, when multiple connectors appear at once.
        to_connect.sort_unstable_by(|a, b| a.3.compare(&b.3));

        for (node, connector, crtc, _name, previous) in to_connect {
            if let Err(err) = self.connector_connected(niri, node, connector, crtc, previous) {
                warn!("error connecting connector: {err:?}");
            }
        }

        self.refresh_ipc_outputs(niri);
    }

    pub fn get_device_from_node(&mut self, node: DrmNode) -> Option<&mut OutputDevice> {
        self.devices.get_mut(&node)
    }

    pub fn disconnected_connector_name_by_name_match(&self, target: &str) -> Option<OutputName> {
        let disable_monitor_names = self.config.borrow().debug.disable_monitor_names;
        for device in self.devices.values() {
            for (connector, crtc) in device.drm_scanner.crtcs() {
                // Check if connected.
                if connector.state() != connector::State::Connected {
                    continue;
                }

                // Check if already enabled.
                if device.surfaces.contains_key(&crtc)
                    || device
                        .non_desktop_connectors
                        .contains(&(connector.handle(), crtc))
                {
                    continue;
                }

                let output_name = device.known_crtc_name(&crtc, connector, disable_monitor_names);
                if output_name.matches(target) {
                    return Some(output_name);
                }
            }
        }

        None
    }
}

impl GammaProps {
    fn new(device: &DrmDevice, crtc: crtc::Handle) -> anyhow::Result<Self> {
        let mut gamma_lut = None;
        let mut gamma_lut_size = None;

        let props = device
            .get_properties(crtc)
            .context("error getting properties")?;
        for (prop, _) in props {
            let Ok(info) = device.get_property(prop) else {
                continue;
            };

            let Ok(name) = info.name().to_str() else {
                continue;
            };

            match name {
                "GAMMA_LUT" => {
                    ensure!(
                        matches!(info.value_type(), property::ValueType::Blob),
                        "wrong GAMMA_LUT value type"
                    );
                    gamma_lut = Some(prop);
                }
                "GAMMA_LUT_SIZE" => {
                    ensure!(
                        matches!(info.value_type(), property::ValueType::UnsignedRange(_, _)),
                        "wrong GAMMA_LUT_SIZE value type"
                    );
                    gamma_lut_size = Some(prop);
                }
                _ => (),
            }
        }

        let gamma_lut = gamma_lut.context("missing GAMMA_LUT property")?;
        let gamma_lut_size = gamma_lut_size.context("missing GAMMA_LUT_SIZE property")?;

        Ok(Self {
            crtc,
            gamma_lut,
            gamma_lut_size,
            previous_blob: None,
        })
    }

    fn gamma_size(&self, device: &DrmDevice) -> anyhow::Result<u32> {
        let value = get_drm_property(device, self.crtc, self.gamma_lut_size)
            .context("missing GAMMA_LUT_SIZE property")?;
        Ok(value as u32)
    }

    fn set_gamma(&mut self, device: &DrmDevice, gamma: Option<&[u16]>) -> anyhow::Result<()> {
        let _span = tracy_client::span!("GammaProps::set_gamma");

        let blob = if let Some(gamma) = gamma {
            let gamma_size = self
                .gamma_size(device)
                .context("error getting gamma size")? as usize;

            ensure!(gamma.len() == gamma_size * 3, "wrong gamma length");

            #[allow(non_camel_case_types)]
            #[repr(C)]
            #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
            pub struct drm_color_lut {
                pub red: u16,
                pub green: u16,
                pub blue: u16,
                pub reserved: u16,
            }

            let (red, rest) = gamma.split_at(gamma_size);
            let (blue, green) = rest.split_at(gamma_size);
            let mut data = zip(zip(red, blue), green)
                .map(|((&red, &green), &blue)| drm_color_lut {
                    red,
                    green,
                    blue,
                    reserved: 0,
                })
                .collect::<Vec<_>>();
            let data = cast_slice_mut(&mut data);

            let blob = drm_ffi::mode::create_property_blob(device.as_fd(), data)
                .context("error creating property blob")?;
            NonZeroU64::new(u64::from(blob.blob_id))
        } else {
            None
        };

        {
            let _span = tracy_client::span!("set_property");

            let blob = blob.map(NonZeroU64::get).unwrap_or(0);
            device
                .set_property(
                    self.crtc,
                    self.gamma_lut,
                    property::Value::Blob(blob).into(),
                )
                .context("error setting GAMMA_LUT")
                .inspect_err(|_| {
                    if blob != 0 {
                        // Destroy the blob we just allocated.
                        if let Err(err) = device.destroy_property_blob(blob) {
                            warn!("error destroying GAMMA_LUT property blob: {err:?}");
                        }
                    }
                })?;
        }

        if let Some(blob) = mem::replace(&mut self.previous_blob, blob) {
            if let Err(err) = device.destroy_property_blob(blob.get()) {
                warn!("error destroying previous GAMMA_LUT blob: {err:?}");
            }
        }

        Ok(())
    }

    fn restore_gamma(&self, device: &DrmDevice) -> anyhow::Result<()> {
        let _span = tracy_client::span!("GammaProps::restore_gamma");

        let blob = self.previous_blob.map(NonZeroU64::get).unwrap_or(0);
        device
            .set_property(
                self.crtc,
                self.gamma_lut,
                property::Value::Blob(blob).into(),
            )
            .context("error setting GAMMA_LUT")?;

        Ok(())
    }
}

fn primary_node_from_render_node(path: &Path) -> Option<(DrmNode, DrmNode)> {
    match DrmNode::from_path(path) {
        Ok(node) => {
            if node.ty() == NodeType::Render {
                match node.node_with_type(NodeType::Primary) {
                    Some(Ok(primary_node)) => {
                        return Some((primary_node, node));
                    }
                    Some(Err(err)) => {
                        warn!("error opening primary node for render node {path:?}: {err:?}");
                    }
                    None => {
                        warn!("error opening primary node for render node {path:?}");
                    }
                }
            } else {
                warn!("DRM node {path:?} is not a render node");

                // Gracefully handle misconfiguration on regular desktop systems.
                if let Some(Ok(render_node)) = node.node_with_type(NodeType::Render) {
                    return Some((node, render_node));
                }

                warn!("could not get render node for DRM node {path:?}; proceeding anyway");
                return Some((node, node));
            }
        }
        Err(err) => {
            warn!("error opening {path:?} as DRM node: {err:?}");
        }
    }

    None
}

fn primary_node_from_config(config: &Config) -> Option<(DrmNode, DrmNode)> {
    let path = config.debug.render_drm_device.as_ref()?;
    debug!("attempting to use render node from config: {path:?}");

    primary_node_from_render_node(path)
}

fn effective_vrr(config: &niri_config::Output, on_demand: bool, locked: bool) -> bool {
    !locked && (config.is_vrr_always_on() || (config.is_vrr_on_demand() && on_demand))
}

fn presentation_mode(locked: bool, force_tearing: bool, allows_tearing: bool) -> PresentationMode {
    if !locked && (force_tearing || allows_tearing) {
        PresentationMode::Async
    } else {
        PresentationMode::VSync
    }
}

fn composition_render_node<Node>(
    render_on_output_device: bool,
    primary_render_node: Node,
    output_render_node: Option<Node>,
) -> Node {
    if render_on_output_device {
        output_render_node.unwrap_or(primary_render_node)
    } else {
        primary_render_node
    }
}

/// Surface IDs eligible for plane assignment, before DRM performs its final visibility checks.
/// Shader-clipped surfaces and offscreens cannot scan out, even when they reuse a surface ID.
#[allow(clippy::mutable_key_type)] // Id's Eq/Hash are stable.
pub(crate) fn wayland_scanout_candidates<R: Renderer, E: RenderElement<R>>(
    renderer: &mut R,
    elements: &[E],
) -> HashSet<Id> {
    elements
        .iter()
        .filter_map(|element| {
            matches!(
                element.underlying_storage(renderer),
                Some(UnderlyingStorage::Wayland(_))
            )
            .then(|| element.id().clone())
        })
        .collect()
}

fn ignored_nodes_from_config(config: &Config) -> HashSet<DrmNode> {
    let mut disabled_nodes = HashSet::new();

    for path in &config.debug.ignored_drm_devices {
        if let Some((primary_node, render_node)) = primary_node_from_render_node(path) {
            disabled_nodes.insert(primary_node);
            disabled_nodes.insert(render_node);
        }
    }

    disabled_nodes
}

fn feedback_formats(formats: FormatSet, global_formats: &HashSet<Fourcc>) -> FormatSet {
    // Smithay validates the Fourcc against the global when a wl_buffer is created,
    // including for clients using per-surface feedback. Local modifiers need not
    // match the primary GPU: they only need to be readable by the output GPU.
    formats
        .iter()
        .filter(|format| global_formats.contains(&format.code))
        .copied()
        .collect()
}

fn surface_dmabuf_feedback(
    compositor: &GbmDrmCompositor,
    render_formats: FormatSet,
    render_node: DrmNode,
    surface_render_node: Option<DrmNode>,
    surface_scanout_node: DrmNode,
) -> Result<SurfaceDmabufFeedback, io::Error> {
    if render_formats.iter().next().is_none() {
        return Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "output renderer has no dma-buf formats supported by the global",
        ));
    }
    let surface = compositor.surface();
    let planes = surface.planes();

    let primary_plane_formats = surface.plane_info().formats.clone();
    let primary_or_overlay_plane_formats = primary_plane_formats
        .iter()
        .chain(planes.overlay.iter().flat_map(|p| p.formats.iter()))
        .copied()
        .collect::<FormatSet>();
    let primary_async_formats = surface
        .plane_info()
        .formats_async
        .clone()
        .unwrap_or_else(|| primary_plane_formats.clone());
    let primary_or_overlay_async_formats = primary_async_formats
        .iter()
        .chain(
            planes
                .overlay
                .iter()
                .flat_map(|p| p.formats_async.as_ref().unwrap_or(&p.formats).iter()),
        )
        .copied()
        .collect::<FormatSet>();

    // We limit the scan-out trache to formats we can also render from so that there is always a
    // fallback render path available in case the supplied buffer can not be scanned out directly.
    let mut primary_scanout_formats = primary_plane_formats
        .intersection(&render_formats)
        .copied()
        .collect::<Vec<_>>();
    let mut primary_or_overlay_scanout_formats = primary_or_overlay_plane_formats
        .intersection(&render_formats)
        .copied()
        .collect::<Vec<_>>();
    let mut primary_scanout_async_formats = primary_async_formats
        .intersection(&render_formats)
        .copied()
        .collect::<Vec<_>>();
    let mut primary_or_overlay_scanout_async_formats = primary_or_overlay_async_formats
        .intersection(&render_formats)
        .copied()
        .collect::<Vec<_>>();

    // HACK: AMD iGPU + dGPU systems share some modifiers between the two, and yet cross-device
    // buffers produce a glitched scanout if the modifier is not Linear...
    //
    // Also limit scan-out formats to Linear if we have a device without a render node (i.e.
    // we're rendering on a different device).
    if surface_render_node != Some(render_node) {
        primary_scanout_formats.retain(|f| f.modifier == Modifier::Linear);
        primary_or_overlay_scanout_formats.retain(|f| f.modifier == Modifier::Linear);
        primary_scanout_async_formats.retain(|f| f.modifier == Modifier::Linear);
        primary_or_overlay_scanout_async_formats.retain(|f| f.modifier == Modifier::Linear);
    }

    // Surface feedback may change its main device as a window moves between GPUs.
    // v4/v5 permit this; v6 instead receives the builder's sampling tranche. Older
    // clients keep using the primary GPU's default feedback and are imported through
    // the multi-GPU fallback when necessary.
    let builder = DmabufFeedbackBuilder::new(render_node.dev_id(), render_formats);

    trace!(
        "primary scanout formats: {}, overlay adds: {}",
        primary_scanout_formats.len(),
        primary_or_overlay_scanout_formats.len() - primary_scanout_formats.len(),
    );

    // Prefer the primary-plane-only formats, then primary-or-overlay-plane formats. This will
    // increase the chance of scanning out a client even with our disabled-by-default overlay
    // planes.
    let scanout = builder
        .clone()
        .add_preference_tranche(
            surface_scanout_node.dev_id(),
            TrancheFlags::Scanout,
            primary_scanout_formats,
            4..=6,
        )
        .add_preference_tranche(
            surface_scanout_node.dev_id(),
            TrancheFlags::Scanout,
            primary_or_overlay_scanout_formats,
            4..=6,
        )
        .build()?;
    let r#async = builder
        .clone()
        .add_preference_tranche(
            surface_scanout_node.dev_id(),
            TrancheFlags::Scanout,
            primary_scanout_async_formats,
            4..=6,
        )
        .add_preference_tranche(
            surface_scanout_node.dev_id(),
            TrancheFlags::Scanout,
            primary_or_overlay_scanout_async_formats,
            4..=6,
        )
        .build()?;

    // If rendering and scanout use the same GPU, include scanout formats in both tranches to avoid
    // duplication.
    let render = if surface_render_node == Some(render_node) {
        scanout.clone()
    } else {
        builder.build()?
    };

    Ok(SurfaceDmabufFeedback {
        render,
        scanout,
        r#async,
    })
}

fn find_drm_property(
    drm: &DrmDevice,
    resource: impl ResourceHandle,
    name: &str,
) -> Option<(property::Handle, property::Info, property::RawValue)> {
    let props = match drm.get_properties(resource) {
        Ok(props) => props,
        Err(err) => {
            warn!("error getting properties: {err:?}");
            return None;
        }
    };

    props.into_iter().find_map(|(handle, value)| {
        let info = drm.get_property(handle).ok()?;
        let n = info.name().to_str().ok()?;

        (n == name).then_some((handle, info, value))
    })
}

fn get_drm_property(
    drm: &DrmDevice,
    resource: impl ResourceHandle,
    prop: property::Handle,
) -> Option<property::RawValue> {
    let props = match drm.get_properties(resource) {
        Ok(props) => props,
        Err(err) => {
            warn!("error getting properties: {err:?}");
            return None;
        }
    };

    props
        .into_iter()
        .find_map(|(handle, value)| (handle == prop).then_some(value))
}

fn ipc_mode(mode: DrmMode) -> niri_ipc::Mode {
    let (width, height) = mode.size();
    niri_ipc::Mode {
        width,
        height,
        refresh_rate: Mode::from(mode).refresh as u32,
        is_preferred: mode.mode_type().contains(ModeTypeFlags::PREFERRED),
    }
}

fn refresh_interval(mode: DrmMode) -> Duration {
    let clock = mode.clock() as u64;
    let htotal = mode.hsync().2 as u64;
    let vtotal = mode.vsync().2 as u64;

    let mut numerator = htotal * vtotal * 1_000_000;
    let mut denominator = clock;

    if mode.flags().contains(ModeFlags::INTERLACE) {
        denominator *= 2;
    }

    if mode.flags().contains(ModeFlags::DBLSCAN) {
        numerator *= 2;
    }

    if mode.vscan() > 1 {
        numerator *= mode.vscan() as u64;
    }

    let refresh_interval = (numerator + denominator / 2) / denominator;
    Duration::from_nanos(refresh_interval)
}

#[cfg(feature = "dbus")]
fn suspend() -> anyhow::Result<()> {
    let conn = zbus::blocking::Connection::system().context("error connecting to system bus")?;

    conn.call_method(
        Some("org.freedesktop.login1"),
        "/org/freedesktop/login1",
        Some("org.freedesktop.login1.Manager"),
        "Suspend",
        &(true),
    )
    .context("error suspending")?;

    Ok(())
}

fn queue_cursor_update_timer(niri: &mut Niri, output: &Output, deadline: Duration) {
    let state = niri.output_state.get_mut(output).unwrap();
    if state.cursor_update_timer.is_some() {
        return;
    }
    let weak = output.downgrade();
    let token = niri
        .event_loop
        .insert_source(
            Timer::from_duration(deadline.saturating_sub(get_monotonic_time())),
            move |_, _, state| {
                if let Some(output) = weak.upgrade() {
                    if let Some(output_state) = state.niri.output_state.get_mut(&output) {
                        if output_state.cursor_update_timer.take().is_some() {
                            state.niri.queue_redraw(&output);
                        }
                    }
                }
                TimeoutAction::Drop
            },
        )
        .unwrap();
    state.cursor_update_timer = Some(token);
}

fn queue_estimated_vblank_timer(
    niri: &mut Niri,
    output: Output,
    target_presentation_time: Duration,
) {
    let output_state = niri.output_state.get_mut(&output).unwrap();
    match mem::take(&mut output_state.redraw_state) {
        RedrawState::Idle => unreachable!(),
        RedrawState::Queued => (),
        RedrawState::WaitingForVBlank { .. } => unreachable!(),
        RedrawState::WaitingForEstimatedVBlank(token)
        | RedrawState::WaitingForEstimatedVBlankAndQueued(token) => {
            output_state.redraw_state = RedrawState::WaitingForEstimatedVBlank(token);
            return;
        }
    }

    let now = get_monotonic_time();
    let mut duration = target_presentation_time.saturating_sub(now);

    // No use setting a zero timer, since we'll send frame callbacks anyway right after the call to
    // render(). This can happen for example with unknown presentation time from DRM.
    if duration.is_zero() {
        duration += output_state
            .frame_clock
            .refresh_interval()
            // Unknown refresh interval, i.e. winit backend. Would be good to estimate it somehow
            // but it's not that important for this code path.
            .unwrap_or(Duration::from_micros(16_667));
    }

    trace!("queueing estimated vblank timer to fire in {duration:?}");

    let timer = Timer::from_duration(duration);
    let token = niri
        .event_loop
        .insert_source(timer, move |_, _, data| {
            if let Some(output) = data
                .backend
                .tty()
                .on_estimated_vblank_timer(&mut data.niri, output.clone())
            {
                data.signal_fifo(&output);
            }
            TimeoutAction::Drop
        })
        .unwrap();
    output_state.redraw_state = RedrawState::WaitingForEstimatedVBlank(token);
}

pub fn calculate_drm_mode_from_modeline(modeline: &Modeline) -> anyhow::Result<DrmMode> {
    ensure!(
        modeline.hdisplay < modeline.hsync_start,
        "hdisplay {} must be < hsync_start {}",
        modeline.hdisplay,
        modeline.hsync_start
    );
    ensure!(
        modeline.hsync_start < modeline.hsync_end,
        "hsync_start {} must be < hsync_end {}",
        modeline.hsync_start,
        modeline.hsync_end
    );
    ensure!(
        modeline.hsync_end < modeline.htotal,
        "hsync_end {} must be < htotal {}",
        modeline.hsync_end,
        modeline.htotal
    );
    ensure!(
        modeline.vdisplay < modeline.vsync_start,
        "vdisplay {} must be < vsync_start {}",
        modeline.vdisplay,
        modeline.vsync_start
    );
    ensure!(
        modeline.vsync_start < modeline.vsync_end,
        "vsync_start {} must be < vsync_end {}",
        modeline.vsync_start,
        modeline.vsync_end
    );
    ensure!(
        modeline.vsync_end < modeline.vtotal,
        "vsync_end {} must be < vtotal {}",
        modeline.vsync_end,
        modeline.vtotal
    );

    let pixel_clock_kilo_hertz = modeline.clock * 1000.0;
    // Calculated as documented in the CVT 1.2 standard:
    // https://app.box.com/s/vcocw3z73ta09txiskj7cnk6289j356b/file/93518784646
    let vrefresh_hertz = (pixel_clock_kilo_hertz * 1000.0)
        / (modeline.htotal as u64 * modeline.vtotal as u64) as f64;
    ensure!(
        vrefresh_hertz.is_finite(),
        "calculated refresh rate is not finite"
    );
    let vrefresh_rounded = vrefresh_hertz.round() as u32;

    let flags = match modeline.hsync_polarity {
        HSyncPolarity::PHSync => ModeFlags::PHSYNC,
        HSyncPolarity::NHSync => ModeFlags::NHSYNC,
    } | match modeline.vsync_polarity {
        VSyncPolarity::PVSync => ModeFlags::PVSYNC,
        VSyncPolarity::NVSync => ModeFlags::NVSYNC,
    };

    let mode_name = format!(
        "{}x{}@{:.2}",
        modeline.hdisplay, modeline.vdisplay, vrefresh_hertz
    );
    let name = modeinfo_name_slice_from_string(&mode_name);

    // https://www.kernel.org/doc/html/v6.17/gpu/drm-uapi.html#c.drm_mode_modeinfo
    Ok(DrmMode::from(drm_mode_modeinfo {
        clock: pixel_clock_kilo_hertz.round() as u32,
        hdisplay: modeline.hdisplay,
        hsync_start: modeline.hsync_start,
        hsync_end: modeline.hsync_end,
        htotal: modeline.htotal,
        vdisplay: modeline.vdisplay,
        vsync_start: modeline.vsync_start,
        vsync_end: modeline.vsync_end,
        vtotal: modeline.vtotal,
        vrefresh: vrefresh_rounded,
        flags: flags.bits(),
        name,
        // Defaults
        type_: drm_ffi::DRM_MODE_TYPE_USERDEF,
        hskew: 0,
        vscan: 0,
    }))
}

pub fn calculate_mode_cvt(width: u16, height: u16, refresh: f64) -> DrmMode {
    // Cross-checked with sway's implementation:
    // https://gitlab.freedesktop.org/wlroots/wlroots/-/blob/22528542970687720556035790212df8d9bb30bb/backend/drm/util.c#L251

    let options = libdisplay_info::cvt::Options {
        red_blank_ver: libdisplay_info::cvt::ReducedBlankingVersion::None,
        h_pixels: width as i32,
        v_lines: height as i32,
        ip_freq_rqd: refresh,

        // Defaults
        video_opt: false,
        vblank: 0f64,
        additional_hblank: 0,
        early_vsync_rqd: false,
        int_rqd: false,
        margins_rqd: false,
    };
    let cvt_timing = libdisplay_info::cvt::Timing::compute(options);

    let hsync_start = width.saturating_add(cvt_timing.h_front_porch as u16);
    let vsync_start = (cvt_timing.v_lines_rnd + cvt_timing.v_front_porch) as u16;
    let hsync_end = hsync_start.saturating_add(cvt_timing.h_sync as u16);
    let vsync_end = vsync_start.saturating_add(cvt_timing.v_sync as u16);

    let htotal = hsync_end.saturating_add(cvt_timing.h_back_porch as u16);
    let vtotal = vsync_end.saturating_add(cvt_timing.v_back_porch as u16);

    let clock = f64::round(cvt_timing.act_pixel_freq * 1000f64) as u32;
    let vrefresh = f64::round(cvt_timing.act_frame_rate) as u32;

    let flags = drm_ffi::DRM_MODE_FLAG_NHSYNC | drm_ffi::DRM_MODE_FLAG_PVSYNC;

    let mode_name = format!("{width}x{height}@{:.2}", cvt_timing.act_frame_rate);
    let name = modeinfo_name_slice_from_string(&mode_name);

    let drm_ffi_mode = drm_ffi::drm_sys::drm_mode_modeinfo {
        clock,

        hdisplay: width,
        hsync_start,
        hsync_end,
        htotal,

        vdisplay: height,
        vsync_start,
        vsync_end,
        vtotal,

        vrefresh,

        flags,
        type_: drm_ffi::DRM_MODE_TYPE_USERDEF,
        name,

        // Defaults
        hskew: 0,
        vscan: 0,
    };

    DrmMode::from(drm_ffi_mode)
}

// Returns a c-string of maximally 31 Rust string chars + null terminator. Excess characters are
// dropped.
fn modeinfo_name_slice_from_string(mode_name: &str) -> [core::ffi::c_char; 32] {
    let mut name: [core::ffi::c_char; 32] = [0; 32];

    for (a, b) in zip(&mut name[..31], mode_name.as_bytes()) {
        // Can be u8 on aarch64 and i8 on x86_64.
        *a = *b as _;
    }

    name
}

fn pick_mode(
    connector: &connector::Info,
    target: Option<niri_config::output::Mode>,
) -> Option<(control::Mode, bool)> {
    let mut mode = None;
    let mut fallback = false;

    if let Some(target) = target {
        let target_mode = target.mode;

        if target.custom {
            if let Some(refresh) = target_mode.refresh {
                let custom_mode =
                    calculate_mode_cvt(target_mode.width, target_mode.height, refresh);
                return Some((custom_mode, false));
            } else {
                warn!("ignoring custom mode without refresh rate");
            }
        }

        let refresh = target_mode.refresh.map(|r| (r * 1000.).round() as i32);
        for m in connector.modes() {
            if m.size() != (target.mode.width, target.mode.height) {
                continue;
            }

            // Interlaced modes don't appear to work.
            if m.flags().contains(ModeFlags::INTERLACE) {
                continue;
            }

            if let Some(refresh) = refresh {
                // If refresh is set, only pick modes with matching refresh.
                let wl_mode = Mode::from(*m);
                if wl_mode.refresh == refresh {
                    mode = Some(m);
                }
            } else if let Some(curr) = mode {
                // If refresh isn't set, pick the mode with the highest refresh.
                if curr.vrefresh() < m.vrefresh() {
                    mode = Some(m);
                }
            } else {
                mode = Some(m);
            }
        }

        if mode.is_none() {
            fallback = true;
        }
    }

    if mode.is_none() {
        // Pick a preferred mode.
        for m in connector.modes() {
            if !m.mode_type().contains(ModeTypeFlags::PREFERRED) {
                continue;
            }

            if let Some(curr) = mode {
                if curr.vrefresh() < m.vrefresh() {
                    mode = Some(m);
                }
            } else {
                mode = Some(m);
            }
        }
    }

    if mode.is_none() {
        // Last attempt.
        mode = connector.modes().first();
    }

    mode.map(|m| (*m, fallback))
}

fn get_edid_data(device: &DrmDevice, connector: connector::Handle) -> anyhow::Result<Vec<u8>> {
    let (_, info, value) =
        find_drm_property(device, connector, "EDID").context("no EDID property")?;
    let blob = info
        .value_type()
        .convert_value(value)
        .as_blob()
        .context("EDID was not blob type")?;
    device
        .get_property_blob(blob)
        .context("error getting EDID blob value")
}

/// Formats a plane color pipeline as a compact one-line summary for logging, e.g.
/// `1D Curve[sRGB EOTF, PQ 125 EOTF] → Multiplier → 3x4 Matrix → 3D LUT[17³]`.
fn describe_color_pipeline(pipeline: &ColorPipeline) -> String {
    let ops: Vec<String> = pipeline
        .ops
        .iter()
        .map(|op| {
            let mut s = match &op.kind {
                ColorOpKind::Curve1D { supported } => {
                    let curves: Vec<_> = supported.iter().map(|(c, _)| c.kernel_name()).collect();
                    format!("1D Curve[{}]", curves.join(", "))
                }
                ColorOpKind::Lut1D { size, .. } => format!("1D LUT[{size}]"),
                ColorOpKind::Ctm3x4 => "3x4 Matrix".to_owned(),
                ColorOpKind::Multiplier => "Multiplier".to_owned(),
                ColorOpKind::Lut3D { size, .. } => format!("3D LUT[{size}³]"),
                ColorOpKind::Unknown { type_name } => format!("Unknown({type_name})"),
            };
            if !op.bypassable {
                s.push_str(" (fixed)");
            }
            s
        })
        .collect();
    ops.join(" → ")
}

/// The stable HDR metadata for an always-on output, used during setup and rendering.
fn display_hdr_metadata(edid: &EdidHdrInfo) -> HdrOutputMetadata {
    let desc = ImageDescription {
        transfer: CmTransferFunction::St2084Pq,
        primaries: CmPrimariesOption {
            named: Some(CmPrimaries::Bt2020),
            values: None,
        },
        max_cll: None,
        max_fall: None,
        mastering_luminance: None,
        mastering_primaries: None,
        luminances: None,
        windows_scrgb: false,
        windows_bt2100: false,
    };
    build_hdr_metadata(&desc, edid)
}

fn initial_connector_color_state(
    config: &niri_config::Output,
    hdr_supported: bool,
    edid: EdidHdrInfo,
    max_bpc_range: &Option<RangeInclusive<u32>>,
    ll_dv_bpc: Option<u32>,
) -> ConnectorColorState {
    let hdr_config = config.hdr.as_ref();
    let hdr_metadata = (hdr_supported && hdr_config.is_some_and(|hdr| hdr.mode == HdrMode::On))
        .then(|| {
            let peak_luminance = hdr_config.and_then(|hdr| hdr.peak_luminance).map(|v| v.0);
            display_hdr_metadata(&edid.with_peak_luminance(peak_luminance))
        });
    hdr_connector_color_state(
        hdr_metadata,
        hdr_config.map(|hdr| hdr.signal).unwrap_or_default(),
        effective_max_bpc(config, max_bpc_range),
        ll_dv_bpc,
    )
}

/// Prefer the lowest advertised RGB depth that can carry our ten-bit buffer. Standard
/// `max bpc` is only a ceiling. Smithay must also validate the explicit HDMI link request.
fn ll_dv_output_bpc(
    connector_supported: bool,
    format: Fourcc,
    capabilities: Option<DolbyVisionCapabilities>,
    range: &Option<RangeInclusive<u32>>,
) -> Option<u32> {
    let caps = capabilities?;
    if !connector_supported
        || !HDR_TEN_BIT_COLOR_FORMATS.contains(&format)
        || caps.version != 2
        || !caps.supports_low_latency
        || !caps.supports_low_latency_hdmi
    {
        return None;
    }
    let bpc = if caps.supports_444_10bit {
        10
    } else if caps.supports_444_12bit {
        12
    } else {
        return None;
    };
    if range.as_ref().is_some_and(|range| *range.end() < bpc) {
        return None;
    }
    Some(bpc)
}

/// Select exactly one HDR transport. Clearing HDR or switching back to HDR10
/// explicitly clears VSIF, so a monitor cannot remain latched in Dolby Vision.
fn hdr_connector_color_state(
    hdr_metadata: Option<HdrOutputMetadata>,
    signal: HdrSignal,
    max_bpc: Option<u32>,
    ll_dv_bpc: Option<u32>,
) -> ConnectorColorState {
    let Some(metadata) = hdr_metadata else {
        return ConnectorColorState {
            max_bpc,
            ..Default::default()
        };
    };
    if signal == HdrSignal::LowLatencyDolbyVision {
        if let Some(required_bpc @ (10 | 12)) = ll_dv_bpc {
            return ConnectorColorState {
                colorspace: Colorspace::Bt2020Rgb,
                hdr_metadata: None,
                hdmi_vsif: Some(HdmiVsifMetadata::low_latency_dolby_vision()),
                hdmi_link: Some(HdmiLink {
                    format: HdmiColorFormat::Rgb,
                    bpc: required_bpc,
                }),
                max_bpc: max_bpc.map(|bpc| bpc.max(required_bpc)),
            };
        }
    }
    ConnectorColorState {
        colorspace: Colorspace::Bt2020Rgb,
        hdr_metadata: Some(metadata),
        hdmi_vsif: None,
        hdmi_link: None,
        max_bpc,
    }
}

const MAX_AUTOMATIC_RETRIES: u8 = 4;

/// Only controls whether to schedule another redraw. New damage can always submit.
#[derive(Debug)]
struct SubmissionRetry(u8);

impl SubmissionRetry {
    fn armed() -> Self {
        Self(MAX_AUTOMATIC_RETRIES)
    }

    fn arm(&mut self) {
        *self = Self::armed();
    }

    fn retry(&mut self, err: &GbmFrameError) -> bool {
        (temporary_color_state_error(err)
            || matches!(
                err,
                FrameError::Allocator(_)
                    | FrameError::FramebufferExport(_)
                    | FrameError::AsDmabufError(_)
            ))
            && self.retry_render()
    }

    fn retry_render(&mut self) -> bool {
        let Some(remaining) = self.0.checked_sub(1) else {
            return false;
        };
        self.0 = remaining;
        true
    }
}

/// On-demand and lock-screen VRR can flip often. Test each link configuration once
/// per mode and device lifetime, without reusing failures from the other VRR state.
#[derive(Debug, Default)]
struct ColorRetries {
    by_vrr: [ColorFailures; 2],
    generation: u64,
    accepted_hdr10: Option<HdrOutputMetadata>,
}

#[derive(Debug, Default)]
struct ColorFailures {
    ll_dv_attempt: LldvAttempt,
    ll_dv_link_failure: Option<String>,
    failed_color_state: Option<ConnectorColorState>,
    /// A permanent rollback failure only blocks this exact pending/accepted pair.
    blocked_restore: Option<(ConnectorColorState, ConnectorColorState)>,
    test_failures: u8,
}

impl ColorFailures {
    /// A flip using the old signal can succeed while the test keeps failing.
    /// Only a successful test or reset replenishes this separate retry budget.
    fn deferred_test(&mut self, err: &GbmFrameError) -> Option<bool> {
        if drm_rejected_color_state(err) {
            return None;
        }
        self.test_failures = self.test_failures.saturating_add(1);
        Some(self.test_failures <= MAX_AUTOMATIC_RETRIES)
    }

    fn accepted(&mut self) {
        self.test_failures = 0;
        self.blocked_restore = None;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ColorKey {
    generation: u64,
    vrr: bool,
}

impl ColorRetries {
    fn key(&self, vrr: bool) -> ColorKey {
        ColorKey {
            generation: self.generation,
            vrr,
        }
    }

    fn current(&self, vrr: bool) -> &ColorFailures {
        &self.by_vrr[usize::from(vrr)]
    }

    fn current_mut(&mut self, vrr: bool) -> &mut ColorFailures {
        &mut self.by_vrr[usize::from(vrr)]
    }

    fn reusable_hdr10(&self, pending: ConnectorColorState) -> Option<HdrOutputMetadata> {
        self.accepted_hdr10.filter(|metadata| {
            pending.colorspace == Colorspace::Bt2020Rgb && pending.hdr_metadata == Some(*metadata)
        })
    }

    fn submitted_hdr10(
        &mut self,
        key: ColorKey,
        requested: Option<HdrOutputMetadata>,
        actual: ConnectorColorState,
    ) {
        // A successful flip under the old signal can follow a failed test of a new EDID target.
        self.accepted_hdr10 = requested.filter(|metadata| {
            key.generation == self.generation && actual.hdr_metadata == Some(*metadata)
        });
    }

    fn reset(&mut self) {
        self.accepted_hdr10 = None;
        self.by_vrr = Default::default();
        self.generation = self.generation.wrapping_add(1);
    }
}

/// The first two attempts use the same PQ pixels and Dolby VSIF. Only an explicit
/// request overrides the connector's original HDMI format and depth in Smithay.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum LldvAttempt {
    #[default]
    Explicit,
    Automatic,
    Hdr10,
}

impl LldvAttempt {
    fn target(
        self,
        requested: ConnectorColorState,
        hdr10: ConnectorColorState,
    ) -> ConnectorColorState {
        match self {
            Self::Explicit => requested,
            Self::Automatic => ConnectorColorState {
                hdmi_link: None,
                ..requested
            },
            Self::Hdr10 => hdr10,
        }
    }

    fn matches(self, state: ConnectorColorState) -> bool {
        matches!(
            (self, state.hdmi_link),
            (Self::Explicit, Some(_)) | (Self::Automatic, None)
        )
    }

    fn reject(&mut self, state: ConnectorColorState) {
        debug_assert!(is_ll_dv_state(state));
        // A failed rollback or a queued frame from before a config change can
        // still refer to an older request. Only advance the matching attempt.
        if self.matches(state) {
            *self = if state.hdmi_link.is_some() {
                Self::Automatic
            } else {
                Self::Hdr10
            };
        }
    }
}

fn is_ll_dv_state(state: ConnectorColorState) -> bool {
    if state.colorspace != Colorspace::Bt2020Rgb
        || state.hdr_metadata.is_some()
        || !matches!(
            state.hdmi_link,
            None | Some(HdmiLink {
                format: HdmiColorFormat::Rgb,
                bpc: 10 | 12
            })
        )
    {
        return false;
    }
    state.hdmi_vsif.is_some_and(|vsif| {
        let bytes = vsif.as_bytes();
        // NVIDIA provides the payload without the HDMI header or checksum. Require
        // the full form emitted by this backend, including the Dolby and LL bits.
        bytes.len() == 27 && bytes[..3] == [0x46, 0xd0, 0] && bytes[3] & 3 == 3
    })
}

fn is_hdr_color_state(state: ConnectorColorState) -> bool {
    state.hdr_metadata.is_some() || is_ll_dv_state(state)
}

/// Return whether the submitted VRR state changed and needs publishing over IPC.
fn publish_committed_frame(output: &Output, surface: &mut Surface, clock: &mut FrameClock) -> bool {
    // While a frame is queued the pending frame still belongs to the previous
    // submission. Its VRR setting can differ from Smithay's staged state.
    if surface.compositor.queued_frame().is_some() {
        return false;
    }
    let Some(frame) = surface.compositor.pending_frame() else {
        return false;
    };
    OutputColorState::set_committed_frame(output, frame.user_data.color_description);
    surface.color_retries.submitted_hdr10(
        frame.user_data.color_key,
        frame.user_data.requested_hdr10,
        surface.compositor.current_color_state(),
    );
    let mut status = frame.user_data.render_status;
    // The Wayland output and pending_mode() can already reflect a future modeset.
    status.mode = Some(ipc_mode(surface.compositor.current_mode()));
    status.presentation_mode = Some(frame.presentation_mode);
    // Smithay can apply a VRR change to an already queued frame at submission.
    let vrr = surface.compositor.vrr_enabled();
    status.vrr_enabled = Some(vrr);
    // Even the next ordinary frame can be the last update on an idle desktop.
    surface.submission_retry.arm();
    surface.last_frame_status = Some(status);
    let changed = clock.vrr() != vrr;
    clock.set_vrr(vrr);
    changed
}

fn connector_hdr_signal(state: ConnectorColorState) -> Option<niri_ipc::OutputHdrSignal> {
    if is_ll_dv_state(state) {
        Some(niri_ipc::OutputHdrSignal::LowLatencyDolbyVision)
    } else if state.hdmi_vsif.is_none()
        && state
            .hdr_metadata
            .is_some_and(|metadata| metadata.eotf == Eotf::SmpteSt2084)
    {
        Some(niri_ipc::OutputHdrSignal::Hdr10)
    } else {
        None
    }
}

/// Inputs to render-status that can be inspected without a DRM device.
struct HdrRenderStatus<'a> {
    current: Option<ConnectorColorState>,
    fullscreen_hdr_input: Option<blend::ContentColor>,
    content_hint: Option<niri_ipc::HdrContent>,
    hdr_requested: bool,
    dither_active: bool,
    transition_pending: bool,
    format: Fourcc,
    edid: EdidHdrInfo,
    dolby_vision: Option<DolbyVisionCapabilities>,
    hdr_supported: bool,
    hdr10_rejected: bool,
    ll_dv_rejected: bool,
    ll_dv_link_failure: Option<&'a str>,
    vsif_supported: bool,
    ll_dv_bpc: Option<u32>,
}

impl HdrRenderStatus<'_> {
    fn to_ipc(
        &self,
        requested: Option<&niri_config::output::Hdr>,
        committed: Option<FrameColor>,
    ) -> niri_ipc::OutputHdrDetails {
        let pq_frame = self
            .current
            .and(committed)
            .filter(|f| f.description.transfer == CmTransferFunction::St2084Pq);
        let description = pq_frame.map(|f| f.description);
        // A queued retry may have a different link from the frame DRM accepted.
        let ll_dv = self.current.filter(|state| is_ll_dv_state(*state));
        let link = ll_dv.and_then(|state| state.hdmi_link);
        niri_ipc::OutputHdrDetails {
            requested_signal: requested.map(|hdr| {
                match hdr
                    .signal
                    .for_content(self.content_hint.unwrap_or_default())
                {
                    HdrSignal::LowLatencyDolbyVision => {
                        niri_ipc::OutputHdrSignal::LowLatencyDolbyVision
                    }
                    _ => niri_ipc::OutputHdrSignal::Hdr10,
                }
            }),
            content_hint: self.content_hint,
            linear_blending_requested: requested.map(|hdr| hdr.linear_blending),
            linear_blending_active: pq_frame.map(|f| f.linear_blending),
            dither_requested: requested.map(|hdr| hdr.dither),
            dither_active: pq_frame.map(|_| self.dither_active),
            framebuffer_format: self.format.to_string(),
            reference_luminance: description.and_then(|d| d.luminances.map(|(_, _, r)| r)),
            target_peak_luminance: description.and_then(|d| d.mastering_luminance.map(|(_, p)| p)),
            edid_peak_luminance: Some(u32::from(self.edid.max_luminance)).filter(|p| *p > 0),
            dolby_vision_peak_luminance: self
                .dolby_vision
                .map(|dv| dv.target_max_luminance)
                .filter(|p| (1.0..=10_000.0).contains(p))
                .map(|p| p.round() as u32),
            dolby_vision_gamut_advertised: ll_dv
                .and(description)
                .map(|d| d.mastering_primaries.is_some()),
            fullscreen_hdr_input: description.and_then(|d| self.fullscreen_input(d)),
            hdmi_link_mode: ll_dv.map(|state| match state.hdmi_link {
                Some(_) => niri_ipc::OutputHdmiLinkMode::Explicit,
                None => niri_ipc::OutputHdmiLinkMode::Automatic,
            }),
            hdmi_link_fallback_reason: self
                .ll_dv_link_failure
                .filter(|_| {
                    ll_dv.is_some()
                        && link.is_none()
                        && !self.transition_pending
                        && !self.ll_dv_rejected
                })
                .map(str::to_owned),
            hdmi_requested_bpc: link.map(|link| link.bpc),
            hdmi_requested_format: link.map(|link| match link.format {
                HdmiColorFormat::Rgb => "RGB 4:4:4".to_owned(),
            }),
            fallback_reason: requested
                .and_then(|hdr| self.fallback_reason(hdr))
                .map(str::to_owned),
        }
    }

    fn fullscreen_input(&self, output: ImageDescription) -> Option<niri_ipc::FullscreenHdrInput> {
        use blend::{ContentColor, ContentGamut, HdrPeak};

        let input = self.fullscreen_hdr_input?;
        let (transfer, gamut, reference_luminance, peak) = match input {
            ContentColor::HdrPq {
                gamut,
                ref_lum,
                peak,
            } => ("PQ", gamut, ref_lum, Some(peak)),
            ContentColor::Hlg {
                gamut,
                ref_lum,
                peak,
                ..
            } => ("HLG", gamut, ref_lum, Some(peak)),
            ContentColor::Linear { gamut, ref_lum, .. } => {
                ("extended linear", gamut, ref_lum, None)
            }
            ContentColor::Sdr { .. } => return None,
        };
        let primaries = match gamut {
            ContentGamut::Bt2020 => "BT.2020",
            ContentGamut::Srgb => "sRGB",
            ContentGamut::Custom(_) => "custom",
        };
        Some(niri_ipc::FullscreenHdrInput {
            transfer: transfer.to_owned(),
            primaries: primaries.to_owned(),
            reference_luminance,
            peak_luminance: match peak {
                Some(HdrPeak::Known(value)) => Some(value),
                _ => None,
            },
            tone_mapping: input
                .needs_hdr_tone_mapping(output.luminances?.2, output.mastering_luminance?.1),
        })
    }

    fn fallback_reason(&self, requested: &niri_config::output::Hdr) -> Option<&'static str> {
        use niri_ipc::OutputHdrSignal;

        // Queued changes and VSIF recovery can temporarily leave a different signal active.
        if self.transition_pending {
            return None;
        }
        let signal = requested
            .signal
            .for_content(self.content_hint.unwrap_or_default());
        match (signal, connector_hdr_signal(self.current?)) {
            // SDR is the normal idle state in auto mode.
            (_, None) if requested.mode == HdrMode::Auto && !self.hdr_requested => None,
            (_, None) if !self.hdr_supported => Some("PQ or DRM HDR properties unavailable"),
            (_, None) | (HdrSignal::Hdr10, Some(OutputHdrSignal::LowLatencyDolbyVision))
                if self.hdr10_rejected =>
            {
                Some("DRM rejected HDR10")
            }
            (HdrSignal::LowLatencyDolbyVision, Some(OutputHdrSignal::Hdr10)) => {
                if self.ll_dv_rejected {
                    Some("DRM rejected LLDV with both explicit and automatic HDMI settings")
                } else if !self.vsif_supported {
                    Some("HDMI VSIF property unavailable")
                } else if !HDR_TEN_BIT_COLOR_FORMATS.contains(&self.format) {
                    Some("LLDV requires a 10-bit framebuffer")
                } else if self.ll_dv_bpc.is_none() {
                    Some("No compatible Dolby Vision low-latency HDMI 4:4:4 depth")
                } else {
                    None
                }
            }
            _ => None,
        }
    }
}

fn temporary_drm_access_error(kind: io::ErrorKind) -> bool {
    matches!(
        kind,
        io::ErrorKind::PermissionDenied
            | io::ErrorKind::WouldBlock
            | io::ErrorKind::Interrupted
            | io::ErrorKind::ResourceBusy
    )
}

fn temporary_drm_error(err: &DrmError) -> bool {
    match err {
        DrmError::DeviceInactive | DrmError::DrmMasterFailed => true,
        DrmError::Access(err) => temporary_drm_access_error(err.source.kind()),
        _ => false,
    }
}

/// A color test may need a free composition buffer while previously queued frames are still
/// in flight. Retry after presentation rather than caching that as an unsupported HDR signal.
fn temporary_color_state_error(err: &GbmFrameError) -> bool {
    match err {
        FrameError::NoFreeSlotsError => true,
        FrameError::DrmError(err) => temporary_drm_error(err),
        FrameError::Allocator(err)
        | FrameError::FramebufferExport(GbmExportError::Gbm(GbmError::Import(err))) => {
            temporary_drm_access_error(err.kind())
        }
        FrameError::FramebufferExport(GbmExportError::Gbm(GbmError::Drm(err))) => {
            temporary_drm_access_error(err.source.kind())
        }
        _ => false,
    }
}

// Buffer allocation and export can fail before DRM sees the request, including
// during the final VSIF clear. Only a permanent DRM error can reject a step.
fn drm_rejected_color_state(err: &GbmFrameError) -> bool {
    matches!(err, FrameError::DrmError(err) if !temporary_drm_error(err))
}

fn invalid_color_state_error(err: &GbmFrameError) -> bool {
    matches!(err, FrameError::DrmError(DrmError::Access(access))
        if access.source.kind() == io::ErrorKind::InvalidInput)
}

fn advance_vsif_recovery(surface: &mut Surface) -> bool {
    let current = surface.compositor.current_color_state();
    let pending = surface.compositor.pending_color_state();
    let advanced = surface.hdr_vsif_recovery.applied(current, pending);
    if advanced && !surface.hdr_vsif_recovery.in_progress() {
        debug!(
            connector = surface.name.connector,
            hdr = is_hdr_color_state(current),
            "finished HDMI VSIF recovery sequence"
        );
    }
    advanced
}

// Before our first commit, the hardware can still carry a previous session's
// read-only colorspace. Smithay initializes a new surface with a known SDR state.
fn rollback_color_state(surface: &Surface) -> ConnectorColorState {
    if surface.last_frame_status.is_some() {
        surface.compositor.current_color_state()
    } else {
        ConnectorColorState::default()
    }
}

/// `reset_buffers` invalidates the rendered pixels but leaves the connector's pending
/// state intact. Cancel it explicitly before the next frame can reuse it.
fn restore_accepted_color_state(surface: &mut Surface) -> bool {
    surface.retry_color_restore = false;
    let current = rollback_color_state(surface);
    let pending = surface.compositor.pending_color_state();
    let retry = surface
        .color_retries
        .current_mut(surface.compositor.vrr_enabled());
    if pending == current {
        retry.accepted();
        return true;
    }
    if retry.blocked_restore == Some((pending, current)) {
        return false;
    }
    if surface.compositor.queued_frame().is_some() {
        surface.retry_color_restore = true;
    } else if let Err(err) = surface.compositor.use_color_state(current) {
        if let Some(deferred) = retry.deferred_test(&err) {
            surface.retry_color_restore = deferred;
        } else {
            retry.blocked_restore = Some((pending, current));
        }
        warn!(
            connector = surface.name.connector,
            ?current,
            "could not restore the accepted connector color state: {err:?}"
        );
    } else {
        retry.accepted();
        return true;
    }
    surface.color_update_deferred |= surface.retry_color_restore;
    false
}

fn link_failure_reason(link: HdmiLink, stage: &str, err: &GbmFrameError) -> String {
    let request = format!("RGB 4:4:4 {} bpc", link.bpc);
    match err {
        FrameError::DrmError(DrmError::UnknownProperty { name, .. }) => {
            format!("{request} unavailable ({name} property or value missing)")
        }
        // The frame submission path also performs a final atomic test before the flip.
        FrameError::DrmError(DrmError::Access(access)) => format!("{request} failed ({access})"),
        FrameError::DrmError(DrmError::TestFailed(_)) => {
            format!("{request} failed DRM atomic test")
        }
        _ => format!("{request} failed during {stage}"),
    }
}

/// Both the compositor's TEST_ONLY and the subsequent frame commit can reject a
/// transition. Consume exactly one step, even for LLDV selected during a VSIF retry.
fn reject_color_state(
    surface: &mut Surface,
    target: ConnectorColorState,
    err: &GbmFrameError,
    stage: &str,
) {
    let current = surface.compositor.current_color_state();
    let vrr = surface.compositor.vrr_enabled();
    let retry = surface.color_retries.current_mut(vrr);
    if is_ll_dv_state(target) {
        if let (LldvAttempt::Explicit, Some(link)) = (retry.ll_dv_attempt, target.hdmi_link) {
            retry.ll_dv_link_failure = Some(link_failure_reason(link, stage, err));
        }
        retry.ll_dv_attempt.reject(target);
        warn!(
            connector = surface.name.connector,
            vrr,
            next = ?retry.ll_dv_attempt,
            "LLDV request rejected, trying the next HDMI setting"
        );
    } else if surface.hdr_vsif_recovery.in_progress() {
        if let Some(failed) = surface.hdr_vsif_recovery.failed(target, current) {
            retry.failed_color_state = Some(failed);
            warn!(
                connector = surface.name.connector,
                "HDMI VSIF recovery failed, clearing the temporary signal with SDR"
            );
        } else {
            warn!(
                connector = surface.name.connector,
                "HDMI VSIF cleanup rejected, holding the last accepted frame"
            );
        }
    } else if invalid_color_state_error(err)
        && surface
            .hdr_vsif_recovery
            .begin(surface.caps.vsif, current, target)
    {
        retry.failed_color_state = None;
        warn!(connector = surface.name.connector,
            "HDR10 rejected with VSIF cleared, trying one neutral SDR frame to refresh the NVIDIA cache");
    } else {
        retry.failed_color_state = Some(target);
    }
    surface.compositor.reset_buffers();
    surface.last_blend = None;
}

/// Stage one color transition per frame. A neutral HDMI VSIF must be committed
/// before the following request clears it: repeating VSIF=None alone cannot
/// refresh NVIDIA's stale per-CRTC cache after a detached connector cleared it.
fn reconcile_connector_color_state(
    surface: &mut Surface,
    requested: ConnectorColorState,
    hdr10_fallback: ConnectorColorState,
) -> bool {
    surface.color_update_deferred = false;
    if surface.retry_color_restore {
        restore_accepted_color_state(surface);
        if surface.color_update_deferred {
            return false;
        }
    }
    // At most two LLDV tests, HDR10, then a neutral VSIF and its cleanup. Real
    // commits always remain in the frame path.
    let vrr = surface.compositor.vrr_enabled();
    for _ in 0..5 {
        advance_vsif_recovery(surface);
        let retry = surface.color_retries.current(vrr);
        let desired = retry.ll_dv_attempt.target(requested, hdr10_fallback);
        let Some(target) = surface.hdr_vsif_recovery.target(desired) else {
            return false;
        };
        let pending = surface.compositor.pending_color_state();
        if let Some(frame) = surface.compositor.queued_frame() {
            let key = frame.user_data.color_key;
            if pending != target || key != surface.color_retries.key(vrr) {
                // Wait for frame_submitted(). A replacement would relabel the old pixels.
                surface.color_update_deferred = true;
                return false;
            }
        }
        if !surface.hdr_vsif_recovery.in_progress() && retry.failed_color_state == Some(target) {
            // Another VRR state may have staged this rejected target before a busy flip.
            return restore_accepted_color_state(surface);
        }
        if pending == target {
            surface.hdr_vsif_recovery.staged(target);
            advance_vsif_recovery(surface);
            return true;
        }
        match surface.compositor.use_color_state(target) {
            Ok(()) => {
                let retry = surface.color_retries.current_mut(vrr);
                retry.accepted();
                if !surface.hdr_vsif_recovery.clearing() {
                    retry.failed_color_state = None;
                }
                surface.hdr_vsif_recovery.staged(target);
                surface.submission_retry.arm();
                // A signal-only change can have identical blend luminances and no damage.
                surface.last_blend = None;
                info!(
                    connector = surface.name.connector,
                    hdr = is_hdr_color_state(target),
                    ll_dv = is_ll_dv_state(target),
                    hdmi_link = ?target.hdmi_link,
                    "staged HDR signalling to match content"
                );
                return true;
            }
            Err(err) => {
                warn!(
                    connector = surface.name.connector,
                    format = ?surface.compositor.format(),
                    ?target,
                    "failed to update HDR signalling: {err:?}"
                );
                if let Some(deferred) = surface.color_retries.current_mut(vrr).deferred_test(&err) {
                    // Pending can still contain a previous failed commit if rollback failed.
                    surface.color_update_deferred = deferred;
                    return pending == surface.compositor.current_color_state();
                }
                reject_color_state(surface, target, &err, "DRM color test");
                if !is_ll_dv_state(target) && !surface.hdr_vsif_recovery.in_progress() {
                    return restore_accepted_color_state(surface)
                        && !surface.hdr_vsif_recovery.clearing();
                }
            }
        }
    }
    false
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ColorFrameFailure {
    Ignore,
    Defer,
    Reject,
}

/// A pending frame has passed the real commit. A queued frame still owns its
/// uncommitted color state, which cannot be changed until Smithay dequeues it.
fn color_frame_failure(
    current: ConnectorColorState,
    attempted: ConnectorColorState,
    commit_pending: bool,
    queued: bool,
    recovering: bool,
    ll_dv_attempt: LldvAttempt,
    err: &GbmFrameError,
) -> ColorFrameFailure {
    // Ordinary flips don't submit connector properties. A failed modeset leaves
    // the commit pending in Smithay, even when only the display mode changed.
    if !commit_pending || matches!(err, FrameError::EmptyFrame) {
        return ColorFrameFailure::Ignore;
    }
    // Don't reject an unchanged HDR10 signal or retry a rejected LLDV request.
    if !recovering
        && current == attempted
        && (!is_ll_dv_state(attempted) || !ll_dv_attempt.matches(attempted))
    {
        return ColorFrameFailure::Ignore;
    }
    if queued || !drm_rejected_color_state(err) {
        ColorFrameFailure::Defer
    } else {
        ColorFrameFailure::Reject
    }
}

/// A non-modesetting VRR test updates both Smithay states, so commit_pending()
/// alone cannot distinguish a rejected VRR change from an ordinary flip.
fn vrr_only_change(
    submitted: bool,
    staged: bool,
    current: (DrmMode, ConnectorColorState),
    pending: (DrmMode, ConnectorColorState),
    frame_in_flight: bool,
    recovering: bool,
) -> bool {
    staged != submitted && current == pending && !frame_in_flight && !recovering
}

fn retry_wake_without_vrr(cleared: bool, staged: bool, in_flight: bool, recovering: bool) -> bool {
    cleared && staged && !in_flight && !recovering
}

/// Only queue_frame and the dequeue inside frame_submitted attempt a real flip.
fn recover_after_submission_error(
    surface: &mut Surface,
    attempted: ConnectorColorState,
    submitted_vrr: bool,
    err: &GbmFrameError,
) {
    let compositor = &surface.compositor;
    let staged = compositor.vrr_enabled();
    let in_flight = compositor.queued_frame().is_some() || compositor.pending_frame().is_some();
    let recovering = surface.hdr_vsif_recovery.in_progress();
    // A cleared CRTC has no live mode or VRR value. Give the same pending mode and
    // signal one chance at fixed refresh before rejecting their color transport.
    let wake = retry_wake_without_vrr(surface.flip_boundary.cleared, staged, in_flight, recovering);
    if wake
        || vrr_only_change(
            submitted_vrr,
            staged,
            (compositor.current_mode(), compositor.current_color_state()),
            (compositor.pending_mode(), attempted),
            in_flight,
            recovering,
        )
    {
        let restore = !wake && submitted_vrr;
        // This includes unchanged LLDV. Do not advance its link fallback on a
        // VRR-only failure, even if the driver requires a modeset for VRR.
        if let Some(failure) = VrrFailure::rejected_submission(restore, staged, attempted, err) {
            warn!(
                connector = surface.name.connector,
                staged, restore, "VRR submission failed, testing fallback: {err:?}"
            );
            // The next redraw tests the rollback before rendering, even when idle.
            surface.vrr_failure = Some(failure);
        } else if surface.submission_retry.retry(err) {
            surface.color_update_deferred = true;
        }
        return;
    }
    recover_after_frame_error(surface, attempted, err);
}

fn recover_after_frame_error(
    surface: &mut Surface,
    attempted: ConnectorColorState,
    err: &GbmFrameError,
) {
    let queued = surface.compositor.queued_frame().is_some();
    match color_frame_failure(
        surface.compositor.current_color_state(),
        attempted,
        surface.compositor.surface().commit_pending(),
        queued,
        surface.hdr_vsif_recovery.in_progress(),
        surface
            .color_retries
            .current(surface.compositor.vrr_enabled())
            .ll_dv_attempt,
        err,
    ) {
        ColorFrameFailure::Ignore => {
            if surface.submission_retry.retry(err) {
                surface.color_update_deferred = true;
            }
        }
        ColorFrameFailure::Defer => {
            surface.color_update_deferred |= surface.submission_retry.retry_render();
            if !queued {
                surface.last_blend = None;
            }
        }
        ColorFrameFailure::Reject => {
            reject_color_state(surface, attempted, err, "DRM frame commit");
            surface.color_update_deferred = surface.hdr_vsif_recovery.target(attempted).is_some();
            restore_accepted_color_state(surface);
        }
    }
}

/// Builds the HDR static metadata to signal on the connector for a client's image description:
/// a PQ infoframe with the description's mastering display primaries (target color volume),
/// falling back to its container primaries when the client didn't provide any.
///
/// Luminance priority: what the client provided (clamped to the sink's EDID capabilities) >
/// the sink's EDID desired-content values > conservative ~500 nit placeholders.
fn build_hdr_metadata(desc: &ImageDescription, edid: &EdidHdrInfo) -> HdrOutputMetadata {
    let to_u16 = |v: u32| v.min(u16::MAX as u32) as u16;
    // Clamps a client-provided value to the sink's EDID capability, when the EDID has one.
    let clamp_to = |v: u16, edid_cap: u16| if edid_cap > 0 { v.min(edid_cap) } else { v };

    // CTA-861.3 defines 0 as "unknown" for the luminance fields, and clients do send explicit
    // zeros. Treat them as absent so they fall back to the EDID values: forwarding a 0 tells
    // the sink nothing, but the resulting metadata change forces a connector commit (a
    // seconds-long blank resync on some driver/sink combinations) every time fullscreen HDR
    // content appears or disappears.
    let peak = edid.peak_luminance();
    let max_luminance = desc
        .mastering_luminance
        .filter(|(_, max)| *max > 0)
        .map(|(_, max)| to_u16(max).min(peak))
        .unwrap_or(peak);
    let min_luminance = desc
        .mastering_luminance
        .filter(|(_, max)| *max > 0)
        .map(|(min, _)| to_u16(min).max(edid.min_luminance))
        .or((edid.min_luminance > 0).then_some(edid.min_luminance))
        .unwrap_or(50);
    let max_cll = desc
        .max_cll
        .filter(|v| *v > 0)
        .map(|v| to_u16(v).min(peak))
        .unwrap_or(peak);
    let max_fall = desc
        .max_fall
        .filter(|v| *v > 0)
        .map(|v| clamp_to(to_u16(v), edid.max_frame_avg_luminance))
        .or((edid.max_frame_avg_luminance > 0).then_some(edid.max_frame_avg_luminance))
        .unwrap_or(DEFAULT_HDR_PEAK_LUMINANCE)
        .min(max_cll);

    // ST 2086 mastering primaries: the client's target color volume, which may exceed the
    // container primaries (extended target volume). Without one, the target defaults to the
    // container primaries per the color-management protocol.
    let chroma = desc.mastering_primaries.unwrap_or_else(|| {
        Chromaticities::from_option(desc.primaries)
            .unwrap_or(Chromaticities::from_named(CmPrimaries::Srgb))
    });
    // Protocol wire units (xy * 1e6) -> CTA-861.3 units (xy * 50000).
    let coord = |(x, y): (i32, i32)| CtaCoordinate::from_xy(f64::from(x) / 1e6, f64::from(y) / 1e6);

    HdrOutputMetadata {
        eotf: Eotf::SmpteSt2084,
        display_primaries: [coord(chroma.red), coord(chroma.green), coord(chroma.blue)],
        white_point: coord(chroma.white),
        max_display_mastering_luminance: max_luminance,
        min_display_mastering_luminance: valid_min_luminance(min_luminance, max_luminance),
        max_cll,
        max_fall,
    }
}

impl ConnectorProperties {
    fn try_new(device: &DrmDevice, connector: connector::Handle) -> anyhow::Result<Self> {
        let prop_vals = device
            .get_properties(connector)
            .context("error getting properties")?;

        let mut properties = Vec::new();

        for (prop, value) in prop_vals {
            let info = device
                .get_property(prop)
                .context("error getting property")?;

            properties.push((info, value));
        }

        Ok(Self { properties })
    }

    fn find(&self, name: &std::ffi::CStr) -> anyhow::Result<&(property::Info, property::RawValue)> {
        for prop in &self.properties {
            if prop.0.name() == name {
                return Ok(prop);
            }
        }

        Err(anyhow!("couldn't find property: {name:?}"))
    }

    fn get_panel_orientation(&self) -> anyhow::Result<Transform> {
        let (info, value) = self.find(c"panel orientation")?;
        match info.value_type().convert_value(*value) {
            property::Value::Enum(Some(val)) => match val.value() {
                // "Normal"
                0 => Ok(Transform::Normal),
                // "Upside Down"
                1 => Ok(Transform::_180),
                // "Left Side Up"
                2 => Ok(Transform::_90),
                // "Right Side Up"
                3 => Ok(Transform::_270),
                _ => bail!("panel orientation has invalid value: {:?}", val),
            },
            _ => bail!("panel orientation has wrong value type"),
        }
    }
}

/// Diagnostic escape hatch: NIRI_HDR_FORCE_8BIT (or the disable-10bit-output debug flag) keeps an
/// 8-bit framebuffer even on HDR outputs, while still emitting the HDR colorspace/metadata
/// signalling. This isolates a driver that hangs on 10-bit scanout (set the var -> boots fine)
/// from one that hangs on the HDR infoframe commit itself (still hangs). Remove once HDR on nvidia
/// is understood.
fn hdr_force_8bit(disable_10bit_output: bool) -> bool {
    disable_10bit_output || std::env::var_os("NIRI_HDR_FORCE_8BIT").is_some()
}

/// Whether to offer 10-bit scanout formats for an output: only on outputs that opted into HDR
/// (and can do it). Requesting a 10-bit framebuffer unconditionally hangs the initial modeset on
/// some drivers (notably nvidia), so SDR outputs stay 8-bit exactly as upstream.
fn wants_10bit_formats(
    output: &niri_config::Output,
    hdr_supported: bool,
    disable_10bit_output: bool,
) -> bool {
    output.hdr.is_some() && hdr_supported && !hdr_force_8bit(disable_10bit_output)
}

/// The format list is fixed for a compositor's lifetime. Signal-only changes are
/// staged in the render loop and must not destroy the output's Wayland identity.
fn output_format_change_requires_recreation(
    previously_wanted_10bit: bool,
    output: &niri_config::Output,
    hdr_supported: bool,
    disable_10bit_output: bool,
) -> bool {
    wants_10bit_formats(output, hdr_supported, disable_10bit_output) != previously_wanted_10bit
}

/// The `max bpc` to request for an output. When HDR is enabled this is at least 10 (HDR needs at
/// least 10 bits per channel so the PQ signal isn't crushed; `max bpc` is only a cap, so the
/// driver still drops lower if the link can't carry it). Otherwise the configured value, if any.
/// Clamped to the connector's supported range; `None` when the connector has no `max bpc`
/// property at all.
fn effective_max_bpc(
    output: &niri_config::Output,
    range: &Option<RangeInclusive<u32>>,
) -> Option<u32> {
    let range = range.as_ref()?;
    let configured = output.max_bpc.map(|max_bpc| max_bpc.0 as u32);
    let requested = if output.hdr.is_some() {
        configured.map_or(10, |bpc| bpc.max(10))
    } else {
        configured?
    };
    Some(requested.clamp(*range.start(), *range.end()))
}

fn is_vrr_capable(device: &DrmDevice, connector: connector::Handle) -> Option<bool> {
    let (_, info, value) = find_drm_property(device, connector, "vrr_capable")?;
    info.value_type().convert_value(value).as_boolean()
}

pub fn set_gamma_for_crtc(
    device: &DrmDevice,
    crtc: crtc::Handle,
    ramp: Option<&[u16]>,
) -> anyhow::Result<()> {
    let _span = tracy_client::span!("set_gamma_for_crtc");

    let info = device.get_crtc(crtc).context("error getting crtc info")?;
    let gamma_length = info.gamma_length() as usize;

    ensure!(gamma_length != 0, "setting gamma is not supported");

    let mut temp;
    let ramp = if let Some(ramp) = ramp {
        ensure!(ramp.len() == gamma_length * 3, "wrong gamma length");
        ramp
    } else {
        let _span = tracy_client::span!("generate linear gamma");

        // The legacy API provides no way to reset the gamma, so set a linear one manually.
        temp = vec![0u16; gamma_length * 3];

        let (red, rest) = temp.split_at_mut(gamma_length);
        let (green, blue) = rest.split_at_mut(gamma_length);
        let denom = gamma_length as u64 - 1;
        for (i, ((r, g), b)) in zip(zip(red, green), blue).enumerate() {
            let value = (0xFFFFu64 * i as u64 / denom) as u16;
            *r = value;
            *g = value;
            *b = value;
        }

        &temp
    };

    let (red, ramp) = ramp.split_at(gamma_length);
    let (green, blue) = ramp.split_at(gamma_length);

    device
        .set_gamma(crtc, red, green, blue)
        .context("error setting gamma")?;

    Ok(())
}

fn format_connector_name(connector: &connector::Info) -> String {
    format!(
        "{}-{}",
        connector.interface().as_str(),
        connector.interface_id(),
    )
}

fn make_output_name(
    device: &DrmDevice,
    connector: connector::Handle,
    connector_name: String,
) -> OutputName {
    let info = get_edid_data(device, connector)
        .and_then(|data| {
            libdisplay_info::info::Info::parse_edid(&data).context("error parsing EDID")
        })
        .map_err(|err| warn!("error getting EDID info for {connector_name}: {err:?}"))
        .ok();
    OutputName {
        connector: connector_name,
        make: info.as_ref().and_then(|info| info.make()),
        model: info.as_ref().and_then(|info| info.model()),
        serial: info.as_ref().and_then(|info| info.serial()),
    }
}

/// Initializes the libinput plugin system.
///
/// # Safety
///
/// This function must be called before libinput iterates through the devices, i.e. before
/// libinput_udev_assign_seat() or the first call to libinput_path_add_device().
unsafe fn init_libinput_plugin_system(libinput: &Libinput) {
    #[cfg(have_libinput_plugin_system)]
    unsafe {
        use std::ffi::{c_char, c_int, CString};
        use std::os::unix::ffi::OsStringExt;

        use directories::BaseDirs;
        use input::ffi::libinput;
        use input::AsRaw as _;

        extern "C" {
            fn libinput_plugin_system_append_path(libinput: *const libinput, path: *const c_char);
            fn libinput_plugin_system_append_default_paths(libinput: *const libinput);
            fn libinput_plugin_system_load_plugins(
                libinput: *const libinput,
                flags: c_int,
            ) -> c_int;
        }
        const LIBINPUT_PLUGIN_SYSTEM_FLAG_NONE: c_int = 0;
        let libinput = libinput.as_raw();

        // Also load plugins from $XDG_CONFIG_HOME/libinput/plugins.
        if let Some(dirs) = BaseDirs::new() {
            let mut plugins_dir = dirs.config_dir().to_path_buf();
            plugins_dir.push("libinput");
            plugins_dir.push("plugins");
            if let Ok(plugins_dir) = CString::new(plugins_dir.into_os_string().into_vec()) {
                libinput_plugin_system_append_path(libinput, plugins_dir.as_ptr());
            }
        }

        libinput_plugin_system_append_default_paths(libinput);
        libinput_plugin_system_load_plugins(libinput, LIBINPUT_PLUGIN_SYSTEM_FLAG_NONE);
    }
    #[cfg(not(have_libinput_plugin_system))]
    let _ = libinput;
}

#[cfg(test)]
mod tests {
    use insta::assert_debug_snapshot;
    use niri_config::output::Modeline;
    use niri_ipc::{HSyncPolarity, VSyncPolarity};
    use smithay::wayland::color::management::ImageDescription;

    use crate::backend::tty::{
        build_hdr_metadata, calculate_drm_mode_from_modeline, calculate_mode_cvt,
        color_frame_failure, composition_render_node, connector_hdr_signal, display_hdr_metadata,
        effective_vrr, feedback_formats, hdr_connector_color_state, initial_connector_color_state,
        is_hdr_color_state, is_ll_dv_state, ll_dv_output_bpc,
        output_format_change_requires_recreation, presentation_mode, temporary_color_state_error,
        temporary_drm_access_error, wants_10bit_formats, ColorFrameFailure, EdidHdrInfo,
        FrameRenderStatus, LldvAttempt,
    };

    #[test]
    fn old_flips_cannot_complete_a_reused_crtc_or_clear_the_blanking_marker() {
        use std::time::Duration;

        let since = Duration::from_secs(20);
        for cleared in [false, true] {
            let mut boundary = super::FlipBoundary::new(since, cleared);
            assert!(boundary.ambiguous(Duration::ZERO));
            assert!(!boundary.ambiguous(since));
            assert!(!boundary.accept(false, Duration::ZERO));
            assert!(!boundary.accept(false, since));
            assert!(!boundary.accept(true, since - Duration::from_micros(1)));
            assert_eq!(boundary.cleared, cleared);
            assert!(boundary.ambiguous(Duration::ZERO));
            assert!(boundary.accept(true, since));
            assert!(!boundary.ambiguous(Duration::ZERO));
            assert!(!boundary.cleared);
            assert!(!boundary.accept(true, since - Duration::from_millis(1)));
            assert!(boundary.accept(true, Duration::ZERO));
        }
    }

    #[test]
    fn cleared_output_can_wake_without_another_page_flip() {
        use crate::niri::{LockRenderState, RedrawState};
        use crate::tests::Fixture;

        let mut f = Fixture::new();
        f.add_output(1, (100, 100));
        f.add_output(2, (100, 100));
        let cleared = f.niri_output(1);
        let other = f.niri_output(2);
        let state = f.niri_state();
        let niri = &mut state.niri;
        for redraw_needed in [false, true] {
            for output in [&cleared, &other] {
                niri.output_state.get_mut(output).unwrap().redraw_state =
                    RedrawState::WaitingForVBlank { redraw_needed };
            }
            niri.deactivate_monitors(&mut state.backend);
            let output = niri.output_state.get_mut(&cleared).unwrap();
            output.reset_after_clear(&niri.event_loop);
            assert!(output.lock_render_state == LockRenderState::Unlocked);
            assert_eq!(niri.is_queued(&cleared), redraw_needed);

            niri.activate_monitors(&mut state.backend);
            assert!(niri.is_queued(&cleared));
            assert!(!niri.is_queued(&other));
        }
    }

    #[test]
    fn clear_cancels_estimated_vblank_and_cursor_retry() {
        use std::time::Duration;

        use crate::frame_clock::FrameClock;
        use crate::niri::RedrawState;
        use crate::tests::Fixture;

        let mut f = Fixture::new();
        f.add_output(1, (100, 100));
        let output = f.niri_output(1);
        let niri = f.niri();
        let refresh = Some(Duration::from_millis(10));
        let now = Duration::from_secs(1);
        for queued in [false, true] {
            let state = niri.output_state.get_mut(&output).unwrap();
            state.redraw_state = RedrawState::Queued;
            state.frame_clock = FrameClock::new(refresh, true);
            state.frame_clock.presented(now);
            state.last_drm_sequence = Some(42);
            state.vblank_throttle.throttle(refresh, now, |_| {});
            super::queue_estimated_vblank_timer(niri, output.clone(), now);
            super::queue_cursor_update_timer(niri, &output, now);
            if queued {
                niri.queue_redraw(&output);
            }

            let state = niri.output_state.get_mut(&output).unwrap();
            state.reset_after_clear(&niri.event_loop);
            assert!(state.cursor_update_timer.is_none());
            assert!(state.redraw_state.take_estimated_vblank().is_none());
            assert_eq!(state.last_drm_sequence, None);
            assert!(!state.vblank_throttle.throttle(refresh, now, |_| {}));
            assert_eq!(state.frame_clock.cursor_update_deadline(now), None);
            assert_eq!(state.frame_clock.refresh_interval(), refresh);
            assert!(state.frame_clock.vrr());
            assert_eq!(niri.is_queued(&output), queued);
        }
    }

    #[test]
    fn switching_hdr_signal_preserves_output_while_updating_connector_state() {
        use niri_config::output::{Hdr, HdrMode, HdrSignal};

        let mut config = niri_config::Output {
            hdr: Some(Hdr {
                mode: HdrMode::On,
                ..Default::default()
            }),
            ..Default::default()
        };
        let previous_formats = wants_10bit_formats(&config, true, false);
        let edid = EdidHdrInfo::default();
        for signal in [
            HdrSignal::Hdr10,
            HdrSignal::LowLatencyDolbyVision,
            HdrSignal::Hdr10,
        ] {
            config.hdr.as_mut().unwrap().signal = signal;
            assert!(!output_format_change_requires_recreation(
                previous_formats,
                &config,
                true,
                false
            ));
            let state = initial_connector_color_state(&config, true, edid, &None, Some(12));
            assert!(is_hdr_color_state(state));
            assert_eq!(
                is_ll_dv_state(state),
                signal == HdrSignal::LowLatencyDolbyVision
            );
            assert_eq!(state.hdr_metadata.is_some(), signal == HdrSignal::Hdr10);
        }

        // Changing the actual format requirement still recreates a 10-bit output.
        config.hdr = None;
        assert!(output_format_change_requires_recreation(
            true, &config, true, false
        ));
        config.hdr = Some(Hdr::default());
        assert!(output_format_change_requires_recreation(
            true, &config, true, true
        ));
        assert_eq!(
            output_format_change_requires_recreation(false, &config, true, false),
            previous_formats
        );
    }

    #[test]
    fn ll_dv_commit_failures_try_automatic_before_hdr10_without_repeating_rejections() {
        use std::num::NonZeroU32;

        use niri_config::output::HdrSignal;
        use smithay::backend::drm::{ConnectorColorState, DrmError};
        use smithay::reexports::drm::control::crtc;

        use super::ColorFrameFailure::{Defer, Ignore, Reject};

        let metadata = display_hdr_metadata(&EdidHdrInfo::default());
        let pending = hdr_connector_color_state(
            Some(metadata),
            HdrSignal::LowLatencyDolbyVision,
            Some(10),
            Some(12),
        );
        let error = super::GbmFrameError::DrmError(DrmError::TestFailed(crtc::Handle::from(
            NonZeroU32::new(1).unwrap(),
        )));
        let sdr = ConnectorColorState::default();
        let failure = |current, attempted, queued, attempt| {
            color_frame_failure(current, attempted, true, queued, false, attempt, &error)
        };
        let hdr10 = hdr_connector_color_state(Some(metadata), HdrSignal::Hdr10, Some(10), None);
        let mut attempt = LldvAttempt::Explicit;
        assert_eq!(attempt.target(pending, hdr10), pending);
        assert_eq!(failure(sdr, pending, true, attempt), Defer);
        assert_eq!(failure(sdr, pending, false, attempt), Reject);
        assert_eq!(failure(pending, pending, false, attempt), Reject);
        assert_eq!(
            color_frame_failure(pending, pending, false, false, false, attempt, &error),
            Ignore
        );
        attempt.reject(pending);
        assert_eq!(failure(pending, pending, false, attempt), Ignore);

        let automatic = attempt.target(pending, hdr10);
        assert_eq!(
            automatic,
            ConnectorColorState {
                hdmi_link: None,
                ..pending
            }
        );
        assert!(is_hdr_color_state(automatic));
        assert!(is_ll_dv_state(automatic));
        assert_eq!(automatic.max_bpc, Some(12));
        assert_eq!(failure(pending, automatic, true, attempt), Defer);
        assert_eq!(failure(pending, automatic, false, attempt), Reject);
        assert_eq!(failure(automatic, automatic, false, attempt), Reject);
        assert_eq!(
            color_frame_failure(automatic, automatic, false, false, false, attempt, &error),
            Ignore
        );
        // An old rejected link must not consume the automatic attempt.
        attempt.reject(pending);
        assert_eq!(attempt.target(pending, hdr10), automatic);
        attempt.reject(automatic);
        assert_eq!(failure(automatic, automatic, false, attempt), Ignore);

        let fallback = attempt.target(pending, hdr10);
        assert_eq!(fallback, hdr10);
        assert_eq!(fallback.hdmi_vsif, None);
        assert_eq!(fallback.hdr_metadata, Some(metadata));
        assert_eq!(fallback.max_bpc, Some(10));
        assert_eq!(fallback.hdmi_link, None);
        // A failed switch back to HDR10 also requires rollback. Once the old
        // state is restored, unrelated failures cannot reopen the fallback loop.
        assert_eq!(failure(sdr, fallback, false, attempt), Reject);
        assert_eq!(failure(automatic, fallback, false, attempt), Reject);
        assert_eq!(failure(fallback, fallback, false, attempt), Ignore);
        assert_eq!(failure(sdr, sdr, false, attempt), Ignore);
        assert_eq!(
            color_frame_failure(
                sdr,
                pending,
                true,
                false,
                false,
                LldvAttempt::Explicit,
                &super::GbmFrameError::EmptyFrame
            ),
            Ignore
        );
    }

    #[test]
    fn resource_exhaustion_does_not_reject_a_color_test_or_rollback() {
        use super::{ColorFailures, DrmError, GbmFrameError};
        let mut failed = ColorFailures::default();
        let oom = GbmFrameError::Allocator(std::io::Error::from_raw_os_error(libc::ENOMEM));
        for _ in 0..4 {
            assert_eq!(failed.deferred_test(&oom), Some(true));
        }
        assert_eq!(failed.deferred_test(&oom), Some(false));
        assert_eq!(failed.blocked_restore, None);
        assert_eq!(failed.ll_dv_attempt, LldvAttempt::Explicit);
        failed.accepted();
        assert_eq!(failed.deferred_test(&oom), Some(true));
        assert_eq!(
            failed.deferred_test(&GbmFrameError::DrmError(DrmError::DeviceInactive)),
            Some(true)
        );
        assert_eq!(
            failed.deferred_test(&GbmFrameError::DrmError(DrmError::NoPlane)),
            None
        );
    }

    #[test]
    fn stale_or_fallback_flips_do_not_pin_the_previous_hdr10_target() {
        let mut retries = super::ColorRetries::default();
        let first = retries.key(false);
        let target = |peak| {
            hdr_connector_color_state(
                Some(display_hdr_metadata(&EdidHdrInfo {
                    max_luminance: peak,
                    ..Default::default()
                })),
                super::HdrSignal::Hdr10,
                None,
                None,
            )
        };
        let old = target(800);
        let new = target(500);
        retries.submitted_hdr10(first, old.hdr_metadata, old);
        assert_eq!(retries.reusable_hdr10(old), old.hdr_metadata);
        retries.reset();
        retries.submitted_hdr10(first, old.hdr_metadata, old);
        assert!(retries.reusable_hdr10(old).is_none());
        let current = retries.key(true);
        retries.submitted_hdr10(current, new.hdr_metadata, old);
        assert!(retries.reusable_hdr10(old).is_none());
        retries.submitted_hdr10(current, new.hdr_metadata, new);
        assert_eq!(retries.reusable_hdr10(new), new.hdr_metadata);
        assert!(retries.reusable_hdr10(old).is_none());
    }

    #[test]
    fn busy_color_tests_stop_redrawing_without_rejecting_the_target() {
        use super::{ColorRetries, DrmError, GbmFrameError};

        let mut history = ColorRetries::default();
        let errors = [
            GbmFrameError::NoFreeSlotsError,
            GbmFrameError::DrmError(DrmError::DrmMasterFailed),
            GbmFrameError::Allocator(std::io::Error::from_raw_os_error(libc::EBUSY)),
        ];
        let failed = history.current_mut(false);
        for i in 0..300 {
            assert_eq!(failed.deferred_test(&errors[i % errors.len()]), Some(i < 4));
        }
        assert_eq!(failed.failed_color_state, None);
        assert_eq!(failed.blocked_restore, None);
        // A later test driven by client damage still gets to succeed.
        failed.accepted();
        assert_eq!(failed.deferred_test(&errors[0]), Some(true));
        history.reset();
        for _ in 0..4 {
            assert_eq!(
                history.current_mut(false).deferred_test(&errors[1]),
                Some(true)
            );
        }
    }

    #[test]
    fn vsif_cleanup_survives_failed_frame_preparation_and_submission() {
        use super::{DrmError, GbmFrameError, HdrSignal, HdrVsifRecovery, SubmissionRetry};

        let sdr = Default::default();
        let hdr = hdr_connector_color_state(
            Some(display_hdr_metadata(&EdidHdrInfo::default())),
            HdrSignal::Hdr10,
            None,
            None,
        );
        let mut recovery = HdrVsifRecovery::default();
        assert!(recovery.begin(true, sdr, hdr));
        let neutral = recovery.target(hdr).unwrap();
        assert!(recovery.applied(neutral, neutral));
        assert_eq!(recovery.failed(hdr, neutral), Some(hdr));
        let clear = recovery.target(hdr).unwrap();
        assert_eq!(clear, sdr);
        let mut retry = SubmissionRetry::armed();
        let errors = [
            GbmFrameError::Allocator(std::io::Error::from_raw_os_error(libc::ENOMEM)),
            GbmFrameError::FramebufferExport(
                super::GbmError::Import(std::io::Error::from_raw_os_error(libc::ENOMEM)).into(),
            ),
            GbmFrameError::DrmError(DrmError::DeviceInactive),
        ];
        for (i, err) in errors.iter().cycle().take(10).enumerate() {
            assert_eq!(
                color_frame_failure(
                    neutral,
                    clear,
                    true,
                    false,
                    recovery.in_progress(),
                    LldvAttempt::Explicit,
                    err,
                ),
                ColorFrameFailure::Defer
            );
            assert_eq!(retry.retry_render(), i < 4);
            assert!(!recovery.applied(neutral, clear));
            assert!(!recovery.applied(neutral, neutral));
        }
        // A new damage event can complete cleanup after automatic retries stop.
        assert_eq!(recovery.target(hdr), Some(clear));
        assert!(recovery.applied(clear, clear));
        assert!(!recovery.in_progress());
        assert!(!recovery.applied(clear, clear));
    }

    #[test]
    fn idle_submission_retries_resume_after_success_or_a_color_change() {
        use super::{DrmError, GbmFrameError, SubmissionRetry};

        let busy = GbmFrameError::Allocator(std::io::Error::from_raw_os_error(libc::EBUSY));
        let mut retry = SubmissionRetry::armed();
        for _ in 0..2 {
            assert!(!retry.retry(&GbmFrameError::EmptyFrame));
            assert!(!retry.retry(&GbmFrameError::DrmError(DrmError::NoPlane)));
            assert!(retry.retry(&busy));
            assert!(retry.retry(&GbmFrameError::NoFreeSlotsError));
            assert!(retry.retry_render());
            assert!(retry.retry(&busy));
            for _ in 0..10 {
                assert!(!retry.retry(&busy));
            }
            // A real flip from new damage or a changed config starts a fresh budget.
            retry.arm();
        }
    }

    #[test]
    fn ll_dv_retries_are_bounded_per_vrr_state_and_reset_together() {
        use niri_config::output::HdrSignal;

        let metadata = display_hdr_metadata(&EdidHdrInfo::default());
        let dv = hdr_connector_color_state(
            Some(metadata),
            HdrSignal::LowLatencyDolbyVision,
            None,
            Some(12),
        );
        let hdr10 = hdr_connector_color_state(Some(metadata), HdrSignal::Hdr10, None, None);
        let mut history = super::ColorRetries::default();
        let queued = history.key(true);
        let on = history.current_mut(true);
        on.ll_dv_attempt.reject(dv);
        on.ll_dv_link_failure = Some("link rejected".into());
        assert_ne!(history.key(false), queued);
        for _ in 0..100 {
            let off = history.current(false);
            assert_eq!(off.ll_dv_attempt.target(dv, hdr10), dv);
            assert!(off.ll_dv_link_failure.is_none());
            let on = history.current(true);
            assert_eq!(on.ll_dv_attempt.target(dv, hdr10).hdmi_link, None);
            assert_eq!(on.ll_dv_link_failure.as_deref(), Some("link rejected"));
        }
        let on = history.current_mut(true);
        on.ll_dv_attempt.reject(on.ll_dv_attempt.target(dv, hdr10));
        on.failed_color_state = Some(hdr10);
        assert_eq!(history.current(true).ll_dv_attempt.target(dv, hdr10), hdr10);
        assert_eq!(history.current(false).failed_color_state, None);
        history.current_mut(false).ll_dv_attempt.reject(dv);
        history.reset();
        assert_ne!(queued, history.key(true));
        for vrr in [false, true] {
            let retry = history.current(vrr);
            assert_eq!(retry.ll_dv_attempt.target(dv, hdr10), dv);
            assert_eq!(retry.failed_color_state, None);
            assert_eq!(retry.ll_dv_link_failure, None);
        }
    }

    #[test]
    fn ll_dv_commit_failure_excludes_session_switch_and_temporary_access_errors() {
        use std::io;

        use niri_config::output::HdrSignal;
        use smithay::backend::drm::DrmError;

        use super::GbmFrameError as Error;

        let pending = hdr_connector_color_state(
            Some(display_hdr_metadata(&EdidHdrInfo::default())),
            HdrSignal::LowLatencyDolbyVision,
            None,
            Some(12),
        );
        for error in [
            Error::DrmError(DrmError::DeviceInactive),
            Error::DrmError(DrmError::DrmMasterFailed),
            Error::NoFreeSlotsError,
            Error::Allocator(io::Error::from_raw_os_error(libc::EBUSY)),
            Error::FramebufferExport(
                super::GbmError::Import(io::Error::from_raw_os_error(libc::EAGAIN)).into(),
            ),
        ] {
            for attempt in [LldvAttempt::Explicit, LldvAttempt::Automatic] {
                let target = attempt.target(pending, Default::default());
                for recovering in [false, true] {
                    assert_eq!(
                        color_frame_failure(
                            Default::default(),
                            target,
                            true,
                            false,
                            recovering,
                            attempt,
                            &error
                        ),
                        ColorFrameFailure::Defer
                    );
                }
            }
        }
        // These are the actual errno classes returned during VT/master changes or a busy
        // atomic commit. Invalid formats and device I/O failures still permit fallback.
        for errno in [
            libc::EACCES,
            libc::EPERM,
            libc::EAGAIN,
            libc::EINTR,
            libc::EBUSY,
        ] {
            assert!(temporary_drm_access_error(
                io::Error::from_raw_os_error(errno).kind()
            ));
        }
        for errno in [libc::EINVAL, libc::EIO, libc::ENODEV, libc::ENOMEM] {
            assert!(!temporary_drm_access_error(
                io::Error::from_raw_os_error(errno).kind()
            ));
        }
    }

    #[test]
    fn color_state_test_retries_busy_buffers_without_rejecting_the_signal() {
        use std::io;

        use smithay::backend::drm::DrmError;

        use super::GbmFrameError as Error;
        // Color validation uses a real swapchain buffer. Exhaustion says nothing about
        // support for HDR10/LLDV and must allow a retry when an in-flight buffer is released.
        assert!(temporary_color_state_error(&Error::NoFreeSlotsError));
        assert!(temporary_color_state_error(&Error::DrmError(
            DrmError::DeviceInactive
        )));
        assert!(temporary_color_state_error(&Error::DrmError(
            DrmError::DrmMasterFailed
        )));
        assert!(!temporary_color_state_error(&Error::NoSupportedPlaneFormat));
        assert!(!temporary_color_state_error(&Error::FramebufferExport(
            super::GbmError::Import(io::Error::from_raw_os_error(libc::EINVAL)).into()
        )));
    }

    #[test]
    fn committed_hdr_signal_reports_hdr10_ll_dv_and_unknown_separately() {
        use niri_config::output::HdrSignal;
        use niri_ipc::OutputHdrSignal;
        use smithay::backend::drm::{ConnectorColorState, Eotf, HdmiVsifMetadata};

        let metadata = display_hdr_metadata(&EdidHdrInfo::default());
        let current = hdr_connector_color_state(Some(metadata), HdrSignal::Hdr10, Some(10), None);
        let pending = hdr_connector_color_state(
            Some(metadata),
            HdrSignal::LowLatencyDolbyVision,
            Some(10),
            Some(12),
        );
        // A staged transition cannot change the status derived from the committed state.
        assert_eq!(connector_hdr_signal(current), Some(OutputHdrSignal::Hdr10));
        assert_eq!(
            connector_hdr_signal(pending),
            Some(OutputHdrSignal::LowLatencyDolbyVision)
        );
        assert_eq!(connector_hdr_signal(ConnectorColorState::default()), None);
        let automatic = ConnectorColorState {
            hdmi_link: None,
            ..pending
        };
        assert_eq!(
            connector_hdr_signal(automatic),
            Some(OutputHdrSignal::LowLatencyDolbyVision)
        );
        assert_eq!(
            connector_hdr_signal(ConnectorColorState {
                colorspace: super::Colorspace::Default,
                ..automatic
            }),
            None
        );
        assert_eq!(
            connector_hdr_signal(ConnectorColorState {
                hdmi_link: Some(super::HdmiLink {
                    format: super::HdmiColorFormat::Rgb,
                    bpc: 8
                }),
                ..pending
            }),
            None
        );
        assert!(!is_ll_dv_state(ConnectorColorState {
            hdr_metadata: Some(metadata),
            ..automatic
        }));
        assert_eq!(
            connector_hdr_signal(ConnectorColorState {
                hdr_metadata: Some(smithay::backend::drm::HdrOutputMetadata {
                    eotf: Eotf::Hlg,
                    ..metadata
                }),
                ..Default::default()
            }),
            None
        );
        // A stale VSIF alongside static PQ metadata is an ambiguous transport.
        assert_eq!(
            connector_hdr_signal(ConnectorColorState {
                hdr_metadata: Some(metadata),
                ..automatic
            }),
            None
        );
        for state in [pending, automatic] {
            let payload = HdmiVsifMetadata::low_latency_dolby_vision();
            for len in 3..27 {
                assert_eq!(
                    connector_hdr_signal(ConnectorColorState {
                        hdmi_vsif: HdmiVsifMetadata::new(&payload.as_bytes()[..len]),
                        ..state
                    }),
                    None
                );
            }
            for (prefix, valid) in [
                ([0x01, 0x02, 0x03, 0x03], false),
                ([0x46, 0xd0, 0x00, 0x01], false),
                ([0x46, 0xd0, 0x00, 0x02], false),
                ([0x46, 0xd0, 0x00, 0x83], true),
            ] {
                let mut bytes = [0; 27];
                bytes[..4].copy_from_slice(&prefix);
                assert_eq!(
                    connector_hdr_signal(ConnectorColorState {
                        hdmi_vsif: HdmiVsifMetadata::new(&bytes),
                        ..state
                    }),
                    valid.then_some(OutputHdrSignal::LowLatencyDolbyVision)
                );
            }
        }
    }

    #[test]
    fn hdr_signal_transitions_clear_the_other_transport() {
        use niri_config::output::HdrSignal;
        use smithay::backend::drm::{Colorspace, HdmiColorFormat, HdmiLink, HdmiVsifMetadata};

        let metadata = display_hdr_metadata(&EdidHdrInfo::default());
        let ll_dv = hdr_connector_color_state(
            Some(metadata),
            HdrSignal::LowLatencyDolbyVision,
            Some(10),
            Some(12),
        );
        assert!(is_hdr_color_state(ll_dv));
        assert!(is_ll_dv_state(ll_dv));
        assert_eq!(ll_dv.colorspace, Colorspace::Bt2020Rgb);
        assert_eq!(ll_dv.hdr_metadata, None);
        assert_eq!(
            ll_dv.hdmi_vsif,
            Some(HdmiVsifMetadata::low_latency_dolby_vision())
        );
        assert_eq!(ll_dv.max_bpc, Some(12));
        assert_eq!(
            ll_dv.hdmi_link,
            Some(HdmiLink {
                format: HdmiColorFormat::Rgb,
                bpc: 12
            })
        );

        // Explicit HDR10 and unsupported/rejected LLDV must produce the same state.
        let hdr10 = hdr_connector_color_state(Some(metadata), HdrSignal::Hdr10, Some(10), Some(12));
        let fallback = hdr_connector_color_state(
            Some(metadata),
            HdrSignal::LowLatencyDolbyVision,
            Some(10),
            None,
        );
        assert_eq!(hdr10, fallback);
        assert_eq!(hdr10.hdr_metadata, Some(metadata));
        assert_eq!(hdr10.hdmi_vsif, None);
        assert_eq!(hdr10.hdmi_link, None);
        assert!(is_hdr_color_state(hdr10));
        assert!(!is_ll_dv_state(hdr10));

        // In auto mode, leaving fullscreen HDR disables both transports.
        for signal in [HdrSignal::Hdr10, HdrSignal::LowLatencyDolbyVision] {
            let sdr = hdr_connector_color_state(None, signal, Some(10), Some(12));
            assert_eq!(sdr.colorspace, Colorspace::Default);
            assert_eq!(sdr.hdr_metadata, None);
            assert_eq!(sdr.hdmi_vsif, None);
            assert_eq!(sdr.hdmi_link, None);
            assert!(!is_hdr_color_state(sdr));
        }
        // The standard cap may be absent or higher than the requested wire depth.
        for max_bpc in [None, Some(12)] {
            let state = hdr_connector_color_state(
                Some(metadata),
                HdrSignal::LowLatencyDolbyVision,
                max_bpc,
                Some(10),
            );
            assert_eq!(state.max_bpc, max_bpc);
            assert_eq!(
                state.hdmi_link,
                Some(HdmiLink {
                    format: HdmiColorFormat::Rgb,
                    bpc: 10
                })
            );
        }
        for invalid in [0, 8, 16] {
            assert_eq!(
                hdr_connector_color_state(
                    Some(metadata),
                    HdrSignal::LowLatencyDolbyVision,
                    Some(10),
                    Some(invalid),
                ),
                hdr10
            );
        }
    }

    fn dv_v2() -> super::DolbyVisionCapabilities {
        super::DolbyVisionCapabilities {
            version: 2,
            supports_low_latency: true,
            supports_standard: false,
            supports_low_latency_hdmi: true,
            supports_444_10bit: false,
            supports_444_12bit: true,
            ycbcr422_12bit: false,
            target_min_luminance: 0.0006,
            target_max_luminance: 578.3,
            primaries: [[0.6758, 0.3164], [0.2656, 0.6914], [0.1484, 0.0586]],
        }
    }

    #[test]
    fn ll_dv_gamut_requires_valid_primaries_and_d65_inside() {
        let rgb = dv_v2().primaries;
        let target = super::target_primaries(rgb).unwrap();
        assert_eq!(target.red, (675_800, 316_400));
        assert_eq!(target.white, (312_700, 329_000));
        for red in [
            [f64::NAN, 0.3],
            [0.6, f64::INFINITY],
            [-0.1, 0.3],
            [0.6, 0.],
            [0.8, 0.3],
            rgb[1],
            [0.25, 0.4],
        ] {
            assert_eq!(super::target_primaries([red, rgb[1], rgb[2]]), None);
        }
    }

    #[test]
    fn ll_dv_requires_connector_and_compatible_sink_capabilities() {
        use super::{DolbyVisionCapabilities, Fourcc};

        let caps = dv_v2();
        let format = Fourcc::Xrgb2101010;
        let depth = |caps, range| ll_dv_output_bpc(true, format, Some(caps), &range);
        assert_eq!(depth(caps, None), Some(12));
        assert_eq!(depth(caps, Some(8..=12)), Some(12));
        assert_eq!(depth(caps, Some(8..=10)), None);
        assert_eq!(ll_dv_output_bpc(false, format, Some(caps), &None), None);
        assert_eq!(ll_dv_output_bpc(true, format, None, &None), None);
        assert_eq!(
            ll_dv_output_bpc(true, Fourcc::Argb8888, Some(caps), &None),
            None
        );
        for unsupported in [
            DolbyVisionCapabilities { version: 1, ..caps },
            DolbyVisionCapabilities { version: 3, ..caps },
            DolbyVisionCapabilities {
                supports_low_latency: false,
                ..caps
            },
            DolbyVisionCapabilities {
                supports_low_latency_hdmi: false,
                ..caps
            },
            DolbyVisionCapabilities {
                supports_444_12bit: false,
                ycbcr422_12bit: true,
                ..caps
            },
        ] {
            assert_eq!(depth(unsupported, None), None);
        }
        for supports_444_12bit in [false, true] {
            let caps = DolbyVisionCapabilities {
                supports_444_10bit: true,
                supports_444_12bit,
                ..caps
            };
            assert_eq!(depth(caps, None), Some(10));
            assert_eq!(depth(caps, Some(8..=10)), Some(10));
            assert_eq!(depth(caps, Some(8..=8)), None);
        }
    }

    #[test]
    fn frame_luminance_follows_staged_transport_and_peak_override() {
        use niri_config::output::HdrSignal;

        let edid = EdidHdrInfo {
            max_luminance: 800,
            min_luminance: 100,
            max_frame_avg_luminance: 700,
            ..Default::default()
        };
        let metadata = display_hdr_metadata(&edid);
        let signal = HdrSignal::LowLatencyDolbyVision;
        let ll_dv = hdr_connector_color_state(Some(metadata), signal, None, Some(12));
        let fallback = hdr_connector_color_state(Some(metadata), signal, None, None);
        let target = |staged, dv, peak| {
            let info = edid.for_frame(staged, Some(dv), peak);
            (
                info.min_luminance,
                info.max_luminance,
                info.max_frame_avg_luminance,
            )
        };
        let dv = dv_v2();
        assert_eq!(target(ll_dv, dv, None), (6, 578, 578));
        let automatic = LldvAttempt::Automatic.target(ll_dv, fallback);
        assert_eq!(target(automatic, dv, None), (6, 578, 578));
        assert_eq!(target(ll_dv, dv, Some(400.4)), (6, 400, 400));
        assert_eq!(target(ll_dv, dv, Some(900.)), (6, 900, 700));
        // A rejected switch in either direction must immediately use the staged target.
        assert_eq!(target(fallback, dv, None), (100, 800, 700));
        assert_eq!(target(fallback, dv, Some(450.)), (100, 450, 450));
        assert_eq!(fallback.hdr_metadata, Some(metadata));
        assert_eq!(target(ll_dv, dv, None), (6, 578, 578));

        for (min, max) in [
            (0., 0.),
            (0., -1.),
            (0., 0.1),
            (0., 10_001.),
            (1., 1.),
            (2., 1.),
            (-0.01, 600.),
            (7., 600.),
            (0., f32::NAN.into()),
            (0., f32::INFINITY.into()),
        ] {
            let invalid = super::DolbyVisionCapabilities {
                target_min_luminance: min,
                target_max_luminance: max,
                ..dv
            };
            assert_eq!(target(ll_dv, invalid, None), (100, 800, 700));
        }
        let missing = EdidHdrInfo::default();
        assert_eq!(missing.for_frame(ll_dv, Some(dv), None).max_luminance, 578);
        assert_eq!(
            missing.for_frame(fallback, Some(dv), None).max_luminance,
            500
        );
        assert_eq!(missing.for_frame(ll_dv, None, None).max_luminance, 500);
    }

    #[test]
    fn ll_dv_initial_state_obeys_hdr_mode_and_capability_gate() {
        use niri_config::output::{Hdr, HdrMode, HdrSignal};

        let mut config = niri_config::Output {
            hdr: Some(Hdr {
                signal: HdrSignal::LowLatencyDolbyVision,
                ..Default::default()
            }),
            ..Default::default()
        };
        let edid = EdidHdrInfo::default();
        assert!(!is_hdr_color_state(initial_connector_color_state(
            &config,
            true,
            edid,
            &None,
            Some(12)
        )));
        config.hdr.as_mut().unwrap().mode = HdrMode::On;
        let initial = initial_connector_color_state(&config, true, edid, &None, Some(12));
        assert!(is_ll_dv_state(initial));
        assert!(!is_hdr_color_state(initial_connector_color_state(
            &config,
            false,
            edid,
            &None,
            Some(12)
        )));
        let fallback = initial_connector_color_state(&config, true, edid, &None, None);
        assert!(fallback.hdr_metadata.is_some());
        assert!(fallback.hdmi_vsif.is_none());

        // A 12-bit-only sink on a connector without a standard `max bpc` property.
        let mut attempt = LldvAttempt::Explicit;
        attempt.reject(initial);
        let automatic = attempt.target(initial, fallback);
        assert!(is_ll_dv_state(automatic));
        assert_eq!(automatic.hdmi_link, None);
        assert_eq!(automatic.max_bpc, None);
        assert_eq!(attempt.target(fallback, fallback), fallback);
        attempt.reject(automatic);
        assert_eq!(attempt.target(initial, fallback), fallback);

        // A late failure from a queued automatic frame cannot skip the new mode's
        // explicit request.
        attempt = LldvAttempt::Explicit;
        attempt.reject(automatic);
        assert_eq!(attempt.target(initial, fallback), initial);
    }

    #[test]
    fn initial_hdr_state_matches_runtime_metadata_and_peak_override() {
        use niri_config::output::{Hdr, HdrMode};
        use niri_config::FloatOrInt;
        use smithay::backend::drm::color::{Colorspace, ConnectorColorState};

        let config = niri_config::Output {
            hdr: Some(Hdr {
                mode: HdrMode::On,
                peak_luminance: Some(FloatOrInt(400.4)),
                ..Default::default()
            }),
            ..Default::default()
        };
        let edid = EdidHdrInfo {
            pq: true,
            bt2020_rgb: true,
            max_luminance: 800,
            min_luminance: 100,
            max_frame_avg_luminance: 600,
        };
        let initial = initial_connector_color_state(&config, true, edid, &Some(8..=16), None);
        let metadata = initial.hdr_metadata.unwrap();
        assert_eq!(metadata.max_display_mastering_luminance, 400);
        assert_eq!(metadata.max_cll, 400);
        assert_eq!(metadata.max_fall, 400);
        assert_eq!(
            initial,
            ConnectorColorState {
                colorspace: Colorspace::Bt2020Rgb,
                hdr_metadata: Some(display_hdr_metadata(&edid.with_peak_luminance(Some(400.4)))),
                hdmi_vsif: None,
                hdmi_link: None,
                max_bpc: Some(10),
            }
        );
    }

    #[test]
    fn initial_hdr_state_keeps_auto_and_unsupported_outputs_in_sdr() {
        use niri_config::output::{Hdr, HdrMode};
        use smithay::backend::drm::color::{Colorspace, ConnectorColorState};

        for (hdr, supported, max_bpc) in [
            (None, true, None),
            (Some(Hdr::default()), true, Some(10)),
            (
                Some(Hdr {
                    mode: HdrMode::On,
                    ..Default::default()
                }),
                false,
                Some(10),
            ),
        ] {
            let config = niri_config::Output {
                hdr,
                ..Default::default()
            };
            assert_eq!(
                initial_connector_color_state(
                    &config,
                    supported,
                    EdidHdrInfo::default(),
                    &Some(8..=16),
                    None,
                ),
                ConnectorColorState {
                    colorspace: Colorspace::Default,
                    hdr_metadata: None,
                    hdmi_vsif: None,
                    hdmi_link: None,
                    max_bpc
                }
            );
            assert_eq!(
                initial_connector_color_state(&config, false, EdidHdrInfo::default(), &None, None),
                ConnectorColorState::default()
            );
        }
    }

    fn hdr_render_status() -> super::HdrRenderStatus<'static> {
        super::HdrRenderStatus {
            current: None,
            fullscreen_hdr_input: None,
            content_hint: None,
            hdr_requested: false,
            dither_active: false,
            transition_pending: false,
            format: super::Fourcc::Xrgb2101010,
            edid: EdidHdrInfo {
                max_luminance: 800,
                ..Default::default()
            },
            dolby_vision: Some(dv_v2()),
            hdr_supported: true,
            hdr10_rejected: false,
            ll_dv_rejected: false,
            ll_dv_link_failure: None,
            vsif_supported: true,
            ll_dv_bpc: Some(12),
        }
    }

    #[test]
    fn render_status_hdr_before_first_submission_and_on_sdr() {
        use niri_config::output::{Hdr, HdrMode, HdrSignal};
        use niri_ipc::OutputHdrSignal;

        let mut status = hdr_render_status();
        status.ll_dv_rejected = true;
        let mut hdr = Hdr {
            mode: HdrMode::On,
            signal: HdrSignal::LowLatencyDolbyVision,
            linear_blending: true,
            ..Default::default()
        };
        let details = status.to_ipc(Some(&hdr), None);
        assert_eq!(
            details.requested_signal,
            Some(OutputHdrSignal::LowLatencyDolbyVision)
        );
        assert_eq!(details.linear_blending_requested, Some(true));
        assert_eq!(details.linear_blending_active, None);
        assert_eq!(details.reference_luminance, None);
        assert_eq!(details.target_peak_luminance, None);
        assert_eq!(details.edid_peak_luminance, Some(800));
        assert_eq!(details.dolby_vision_peak_luminance, Some(578));
        assert_eq!(details.hdmi_link_mode, None);
        assert_eq!(details.hdmi_requested_bpc, None);
        assert_eq!(details.hdmi_requested_format, None);
        assert_eq!(details.fallback_reason, None);

        hdr.mode = HdrMode::Auto;
        status.current = Some(Default::default());
        let sdr = super::FrameColor {
            description: ImageDescription::SRGB,
            signal: None,
            peak_override: None,
            linear_blending: false,
        };
        let details = status.to_ipc(Some(&hdr), Some(sdr));
        assert_eq!(details.hdmi_link_mode, None);
        assert_eq!(details.linear_blending_active, None);
        assert_eq!(details.reference_luminance, None);
        assert_eq!(details.target_peak_luminance, None);
        assert_eq!(details.fallback_reason, None);
    }

    #[test]
    fn auto_hdr_idle_is_distinct_from_a_rejected_active_request() {
        let mut status = hdr_render_status();
        let hdr = niri_config::output::Hdr::default();
        status.current = Some(Default::default());
        status.hdr10_rejected = true;
        assert_eq!(status.fallback_reason(&hdr), None);
        status.hdr_requested = true;
        assert_eq!(status.fallback_reason(&hdr), Some("DRM rejected HDR10"));
        status.transition_pending = true;
        assert_eq!(status.fallback_reason(&hdr), None);
    }

    #[test]
    fn render_status_keeps_committed_pq_blending_and_link_across_config_changes() {
        use niri_config::output::{Hdr, HdrSignal};

        let mut status = hdr_render_status();
        let mut frame = super::FrameColor {
            description: ImageDescription {
                transfer: super::CmTransferFunction::St2084Pq,
                luminances: Some((0, 10_000, 203)),
                mastering_luminance: Some((6, 1000)),
                ..ImageDescription::SRGB
            },
            signal: Some(HdrSignal::LowLatencyDolbyVision),
            peak_override: Some(1000.),
            linear_blending: true,
        };
        let mut hdr = Hdr::default();
        // A color snapshot alone cannot establish that this surface submitted a frame.
        let details = status.to_ipc(Some(&hdr), Some(frame));
        assert_eq!(details.linear_blending_active, None);
        assert_eq!(details.reference_luminance, None);
        assert_eq!(details.target_peak_luminance, None);

        status.current = Some(hdr_connector_color_state(
            Some(display_hdr_metadata(&status.edid)),
            HdrSignal::LowLatencyDolbyVision,
            Some(16),
            Some(12),
        ));
        status.transition_pending = true;
        let details = status.to_ipc(Some(&hdr), Some(frame));
        assert_eq!(details.linear_blending_requested, Some(false));
        assert_eq!(details.linear_blending_active, Some(true));
        assert_eq!(details.reference_luminance, Some(203));
        assert_eq!(details.target_peak_luminance, Some(1000));
        assert_eq!(
            details.hdmi_link_mode,
            Some(niri_ipc::OutputHdmiLinkMode::Explicit)
        );
        assert_eq!(details.hdmi_requested_bpc, Some(12));
        assert_eq!(details.hdmi_requested_format.as_deref(), Some("RGB 4:4:4"));
        assert_eq!(details.fallback_reason, None);

        let details = status.to_ipc(None, Some(frame));
        assert_eq!(details.linear_blending_requested, None);
        assert_eq!(details.linear_blending_active, Some(true));

        status.dither_active = true;
        let details = status.to_ipc(Some(&hdr), Some(frame));
        assert_eq!(details.dither_requested, Some(false));
        assert_eq!(details.dither_active, Some(true));
        hdr.linear_blending = true;
        hdr.dither = true;
        status.dither_active = false;
        frame.linear_blending = false;
        let details = status.to_ipc(Some(&hdr), Some(frame));
        assert_eq!(details.dither_requested, Some(true));
        assert_eq!(details.dither_active, Some(false));
        assert_eq!(details.linear_blending_requested, Some(true));
        assert_eq!(details.linear_blending_active, Some(false));
        assert_eq!(details.fallback_reason, None);
    }

    #[test]
    fn render_status_separates_fullscreen_input_from_the_ll_dv_target() {
        use niri_config::output::HdrSignal;

        use super::blend::{ContentColor, ContentGamut, HdrPeak};

        let mut status = hdr_render_status();
        let signal = HdrSignal::LowLatencyDolbyVision;
        let mut frame = super::FrameColor {
            description: ImageDescription {
                transfer: super::CmTransferFunction::St2084Pq,
                luminances: Some((0, 10_000, 300)),
                mastering_luminance: Some((6, 578)),
                mastering_primaries: Some(crate::render_helpers::linear::tests::dv_target()),
                ..ImageDescription::SRGB
            },
            signal: Some(signal),
            peak_override: None,
            linear_blending: false,
        };
        let pq = |peak| ContentColor::HdrPq {
            gamut: ContentGamut::Bt2020,
            ref_lum: 203,
            peak,
        };
        status.fullscreen_hdr_input = Some(pq(HdrPeak::Known(391)));
        assert_eq!(status.to_ipc(None, Some(frame)).fullscreen_hdr_input, None);
        status.current = Some(hdr_connector_color_state(
            Some(display_hdr_metadata(&status.edid)),
            signal,
            None,
            Some(12),
        ));
        let details = status.to_ipc(None, Some(frame));
        assert_eq!(details.dolby_vision_gamut_advertised, Some(true));
        assert_eq!(details.linear_blending_active, Some(false));
        assert_eq!(details.target_peak_luminance, Some(578));
        // mpv target mode expresses the 578-nit target at a 203-nit input white.
        let input = details.fullscreen_hdr_input.unwrap();
        assert_eq!(input.transfer, "PQ");
        assert_eq!(input.primaries, "BT.2020");
        assert_eq!(input.reference_luminance, 203);
        assert_eq!(input.peak_luminance, Some(391));
        assert!(!input.tone_mapping);

        status.fullscreen_hdr_input = Some(pq(HdrPeak::Known(1000)));
        let input = status
            .to_ipc(None, Some(frame))
            .fullscreen_hdr_input
            .unwrap();
        assert!(input.tone_mapping);
        status.fullscreen_hdr_input = Some(pq(HdrPeak::Unspecified(10_000)));
        let input = status
            .to_ipc(None, Some(frame))
            .fullscreen_hdr_input
            .unwrap();
        assert_eq!(input.peak_luminance, None);
        assert!(!input.tone_mapping);

        status.fullscreen_hdr_input = None;
        frame.description.mastering_primaries = None;
        let details = status.to_ipc(None, Some(frame));
        assert_eq!(details.dolby_vision_gamut_advertised, Some(false));
        assert_eq!(details.fullscreen_hdr_input, None);
        status.current = Some(hdr_connector_color_state(
            Some(display_hdr_metadata(&status.edid)),
            HdrSignal::Hdr10,
            None,
            None,
        ));
        assert_eq!(
            status
                .to_ipc(None, Some(frame))
                .dolby_vision_gamut_advertised,
            None
        );
    }

    #[test]
    fn render_status_resolves_the_submitted_content_hint_before_reporting_fallback() {
        use niri_config::output::{Hdr, HdrSignal};
        use niri_ipc::{HdrContent, OutputHdrSignal};

        let mut status = hdr_render_status();
        let hdr = Hdr {
            signal: HdrSignal::Auto,
            ..Default::default()
        };
        status.current = Some(hdr_connector_color_state(
            Some(display_hdr_metadata(&status.edid)),
            HdrSignal::Hdr10,
            None,
            None,
        ));
        status.ll_dv_rejected = true;
        for hint in [HdrContent::Auto, HdrContent::Hdr10, HdrContent::DolbyVision] {
            status.content_hint = Some(hint);
            let details = status.to_ipc(Some(&hdr), None);
            let dv = hint == HdrContent::DolbyVision;
            assert_eq!(details.content_hint, Some(hint));
            assert_eq!(
                details.requested_signal,
                Some(if dv {
                    OutputHdrSignal::LowLatencyDolbyVision
                } else {
                    OutputHdrSignal::Hdr10
                })
            );
            assert_eq!(details.fallback_reason.is_some(), dv);
        }
    }

    #[test]
    fn render_status_automatic_ll_dv_never_infers_format_or_depth() {
        use niri_config::output::{Hdr, HdrSignal};
        use niri_ipc::OutputHdmiLinkMode;

        let mut status = hdr_render_status();
        let hdr = Hdr {
            signal: HdrSignal::LowLatencyDolbyVision,
            ..Default::default()
        };
        let metadata = display_hdr_metadata(&status.edid);
        let explicit = hdr_connector_color_state(Some(metadata), hdr.signal, Some(10), Some(12));
        let hdr10 = hdr_connector_color_state(Some(metadata), HdrSignal::Hdr10, Some(10), None);
        let reason = "RGB 4:4:4 12 bpc failed during DRM color test";
        status.ll_dv_link_failure = Some(reason);
        for other in [None, Some(explicit), Some(hdr10), Some(Default::default())] {
            status.current = other;
            assert_eq!(
                status.to_ipc(Some(&hdr), None).hdmi_link_fallback_reason,
                None
            );
        }
        status.current = Some(LldvAttempt::Automatic.target(explicit, hdr10));
        for pending in [false, true] {
            status.transition_pending = pending;
            let details = status.to_ipc(Some(&hdr), None);
            assert_eq!(details.hdmi_link_mode, Some(OutputHdmiLinkMode::Automatic));
            assert_eq!(
                details.hdmi_link_fallback_reason.as_deref(),
                (!pending).then_some(reason)
            );
            assert_eq!(details.hdmi_requested_bpc, None);
            assert_eq!(details.hdmi_requested_format, None);
            assert_eq!(details.fallback_reason, None);
        }
    }

    #[test]
    fn explicit_link_failure_reports_the_rejected_request() {
        use smithay::backend::drm::{DrmError, HdmiColorFormat, HdmiLink};

        let link = HdmiLink {
            format: HdmiColorFormat::Rgb,
            bpc: 12,
        };
        let missing = super::GbmFrameError::DrmError(DrmError::UnknownProperty {
            name: "NV_CONNECTOR_OUTPUT_BPC",
            handle: std::num::NonZeroU32::new(1).unwrap(),
        });
        assert_eq!(
            super::link_failure_reason(link, "DRM color test", &missing),
            "RGB 4:4:4 12 bpc unavailable (NV_CONNECTOR_OUTPUT_BPC property or value missing)"
        );
        let crtc = smithay::reexports::drm::control::crtc::Handle::from(
            std::num::NonZeroU32::new(1).unwrap(),
        );
        let test = super::GbmFrameError::DrmError(DrmError::TestFailed(crtc));
        assert_eq!(
            super::link_failure_reason(link, "DRM frame commit", &test),
            "RGB 4:4:4 12 bpc failed DRM atomic test"
        );
        let error = super::GbmFrameError::DrmError(DrmError::NoPlane);
        assert_eq!(
            super::link_failure_reason(link, "DRM frame commit", &error),
            "RGB 4:4:4 12 bpc failed during DRM frame commit"
        );
    }

    #[test]
    fn render_status_hdr_fallback_requires_a_settled_signal_and_a_known_reason() {
        use niri_config::output::{Hdr, HdrMode, HdrSignal};

        let mut status = hdr_render_status();
        let mut hdr = Hdr {
            mode: HdrMode::On,
            signal: HdrSignal::LowLatencyDolbyVision,
            ..Default::default()
        };
        status.current = Some(hdr_connector_color_state(
            Some(display_hdr_metadata(&status.edid)),
            HdrSignal::Hdr10,
            Some(12),
            None,
        ));
        let details = status.to_ipc(Some(&hdr), None);
        // A max bpc ceiling and sink capabilities alone cannot establish a link request.
        assert_eq!(details.hdmi_link_mode, None);
        assert_eq!(details.hdmi_requested_bpc, None);
        assert_eq!(details.hdmi_requested_format, None);
        assert_eq!(details.fallback_reason, None);

        status.ll_dv_rejected = true;
        status.transition_pending = true;
        assert_eq!(status.fallback_reason(&hdr), None);
        status.transition_pending = false;
        assert_eq!(
            status.fallback_reason(&hdr),
            Some("DRM rejected LLDV with both explicit and automatic HDMI settings")
        );
        status.ll_dv_rejected = false;
        status.ll_dv_bpc = None;
        assert_eq!(
            status.fallback_reason(&hdr),
            Some("No compatible Dolby Vision low-latency HDMI 4:4:4 depth")
        );
        status.format = super::Fourcc::Xrgb8888;
        assert_eq!(
            status.fallback_reason(&hdr),
            Some("LLDV requires a 10-bit framebuffer")
        );
        status.vsif_supported = false;
        assert_eq!(
            status.fallback_reason(&hdr),
            Some("HDMI VSIF property unavailable")
        );

        hdr.signal = HdrSignal::Hdr10;
        status.hdr10_rejected = true;
        assert_eq!(status.fallback_reason(&hdr), None);
        status.current = Some(Default::default());
        status.transition_pending = true;
        assert_eq!(status.fallback_reason(&hdr), None);
        status.transition_pending = false;
        assert_eq!(status.fallback_reason(&hdr), Some("DRM rejected HDR10"));
        status.hdr_supported = false;
        assert_eq!(
            status.fallback_reason(&hdr),
            Some("PQ or DRM HDR properties unavailable")
        );
        assert_eq!(status.to_ipc(None, None).fallback_reason, None);
    }

    #[test]
    fn render_status_excludes_hidden_fullscreen_hdr_surfaces() {
        use smithay::backend::renderer::element::{
            Id, RenderElementPresentationState, RenderElementState, RenderElementStates,
        };

        let id = Id::new();
        let desc = ImageDescription {
            transfer: super::CmTransferFunction::St2084Pq,
            ..ImageDescription::SRGB
        };
        let input = |states: &RenderElementStates| {
            FrameRenderStatus::new(false, states, Some((id.clone(), desc))).fullscreen_hdr_input
        };
        let mut states = RenderElementStates::default();
        assert_eq!(input(&states), None);
        for (presentation_state, visible) in [
            (RenderElementPresentationState::Skipped, false),
            (
                RenderElementPresentationState::Rendering { reason: None },
                true,
            ),
            (RenderElementPresentationState::ZeroCopy, true),
        ] {
            states.states.insert(
                id.clone(),
                RenderElementState {
                    visible_area: if visible { 100 } else { 0 },
                    presentation_state,
                    needs_capture: false,
                },
            );
            assert_eq!(input(&states).is_some(), visible);
        }
    }

    #[test]
    fn render_status_preserves_submitted_mode_in_millihertz() {
        let mut status = FrameRenderStatus::new(false, &Default::default(), None);
        assert_eq!(status.to_ipc().mode, None);

        let mode = super::DrmMode::from(drm_ffi::drm_mode_modeinfo {
            hdisplay: 3840,
            vdisplay: 2160,
            clock: 1_186_812,
            htotal: 4400,
            vtotal: 2250,
            vrefresh: 120,
            type_: drm_ffi::DRM_MODE_TYPE_PREFERRED,
            ..Default::default()
        });
        status.mode = Some(super::ipc_mode(mode));
        assert_eq!(
            status.to_ipc().mode,
            Some(niri_ipc::Mode {
                width: 3840,
                height: 2160,
                refresh_rate: 119_880,
                is_preferred: true,
            })
        );
    }

    #[test]
    fn render_status_preserves_unknown_and_actual_presentation_modes() {
        use niri_ipc::OutputPresentationMode;
        use smithay::backend::renderer::element::RenderElementStates;
        use smithay::backend::renderer::PresentationMode;

        let mut status = FrameRenderStatus::new(true, &RenderElementStates::default(), None);
        assert!(status.to_ipc().direct_scanout);
        assert_eq!(status.to_ipc().presentation_mode, None);

        // Report the accepted mode, including a requested async flip that fell back to VSync.
        for (mode, expected) in [
            (PresentationMode::VSync, OutputPresentationMode::VSync),
            (PresentationMode::Async, OutputPresentationMode::Async),
        ] {
            status.presentation_mode = Some(mode);
            assert_eq!(status.to_ipc().presentation_mode, Some(expected));
        }
    }

    #[test]
    fn render_status_deduplicates_element_scanout_failures() {
        use niri_ipc::ScanoutFailureReason as Reason;
        use smithay::backend::renderer::element::{
            Id, RenderElementPresentationState, RenderElementState, RenderElementStates,
            RenderingReason,
        };

        let mut states = RenderElementStates::default();
        for reason in [
            None,
            Some(RenderingReason::ColorTransformUnsupported),
            Some(RenderingReason::FormatUnsupported),
            Some(RenderingReason::ColorTransformUnsupported),
            Some(RenderingReason::AsyncScanoutFailed),
        ] {
            states.states.insert(
                Id::new(),
                RenderElementState {
                    visible_area: 100,
                    presentation_state: RenderElementPresentationState::Rendering { reason },
                    needs_capture: false,
                },
            );
        }
        let status = FrameRenderStatus::new(false, &states, None).to_ipc();
        assert!(!status.direct_scanout);
        assert_eq!(
            status.scanout_failures,
            vec![
                Reason::FormatUnsupported,
                Reason::AsyncScanoutFailed,
                Reason::ColorTransformUnsupported,
            ]
        );
    }

    fn rejected_flip() -> super::GbmFrameError {
        use std::num::NonZeroU32;

        let crtc = super::crtc::Handle::from(NonZeroU32::new(1).unwrap());
        super::GbmFrameError::DrmError(super::DrmError::TestFailed(crtc))
    }

    #[test]
    fn vrr_rollback_requires_an_isolated_unsubmitted_change() {
        use super::vrr_only_change;

        let mode = calculate_mode_cvt(1920, 1080, 60.);
        let faster = calculate_mode_cvt(1920, 1080, 120.);
        let sdr = Default::default();
        let hdr = hdr_connector_color_state(
            Some(display_hdr_metadata(&EdidHdrInfo::default())),
            super::HdrSignal::LowLatencyDolbyVision,
            None,
            Some(10),
        );
        for submitted in [false, true] {
            for color in [sdr, hdr] {
                let current = (mode, color);
                let changed = |pending, in_flight, recovering| {
                    vrr_only_change(
                        submitted, !submitted, current, pending, in_flight, recovering,
                    )
                };
                assert!(changed(current, false, false));
                assert!(!changed(current, true, false));
                assert!(!changed(current, false, true));
                assert!(!changed((faster, color), false, false));
                assert!(!vrr_only_change(
                    submitted, submitted, current, current, false, false
                ));
            }
            for new_mode in [mode, faster] {
                assert!(!vrr_only_change(
                    submitted,
                    !submitted,
                    (mode, sdr),
                    (new_mode, hdr),
                    false,
                    false
                ));
            }
        }
    }

    #[test]
    fn vrr_test_success_then_rejected_flip_restores_once() {
        use super::{stage_vrr, FrameClock, VrrFailure};

        let color = Default::default();
        let enospc = std::io::Error::from_raw_os_error(libc::ENOSPC);
        for requested in [false, true] {
            let clock = FrameClock::new(None, !requested);
            let mut failure = None;
            let staged =
                stage_vrr(&mut failure, requested, clock.vrr(), color, |_| Ok(())).unwrap();
            assert_eq!(staged, Some(requested));
            failure = VrrFailure::rollback(clock.vrr(), requested, color, Some(&enospc));
            assert!(failure.unwrap().can_retry(requested, color));
            // A busy rollback leaves the rejected request staged for the next test.
            let busy = stage_vrr(&mut failure, requested, requested, color, |_| {
                Err(super::GbmFrameError::DrmError(
                    super::DrmError::DeviceInactive,
                ))
            });
            assert!(busy.is_err());
            assert_eq!(failure.unwrap().restore_for(color), Some(clock.vrr()));
            let restored = stage_vrr(&mut failure, requested, requested, color, |target| {
                assert_eq!(target, clock.vrr());
                Ok(())
            })
            .unwrap();
            assert_eq!(restored, Some(!requested));
            assert_eq!(failure.unwrap().restore_for(color), None);
            assert!(!failure.unwrap().can_retry(requested, color));
            // A rescan must not turn the fallback frame into a new toggle.
            for policy in [requested, !requested] {
                let result =
                    stage_vrr(&mut failure, policy, clock.vrr(), color, |_| unreachable!());
                assert_eq!(result.unwrap(), None);
            }
            assert!(failure.is_none());
        }
    }

    #[test]
    fn vrr_rollback_test_failure_blocks_bad_frames_and_bounds_retries() {
        use super::{stage_vrr, GbmFrameError, VrrFailure};

        let color = Default::default();
        let other = super::ConnectorColorState {
            max_bpc: Some(10),
            ..color
        };
        for temporary in [false, true] {
            let mut failure = VrrFailure::rejected_submission(false, true, color, &rejected_flip());
            for _ in 0..if temporary { 4 } else { 1 } {
                assert!(failure.unwrap().can_retry(true, color));
                let result = stage_vrr(&mut failure, true, true, color, |target| {
                    assert!(!target);
                    Err(if temporary {
                        GbmFrameError::NoFreeSlotsError
                    } else {
                        rejected_flip()
                    })
                });
                assert!(result.is_err());
                assert_eq!(failure.unwrap().restore_for(color), Some(false));
            }
            assert!(!failure.unwrap().can_retry(true, color));
            if temporary {
                // Running out of scheduled retries must not block a new client update.
                let mut redraw = failure;
                let restored = stage_vrr(&mut redraw, true, true, color, |value| {
                    assert!(!value);
                    Ok(())
                })
                .unwrap();
                assert_eq!(restored, Some(false));
                assert!(!redraw.unwrap().can_retry(true, color));
                assert!(!redraw.unwrap().restore_on_damage);
            } else {
                assert_eq!(
                    stage_vrr(&mut failure, true, true, color, |_| unreachable!()).unwrap(),
                    None
                );
            }
            assert_eq!(failure.unwrap().restore_for(color), Some(false));
            assert_eq!(failure.unwrap().restore_for(other), None);
            assert!(failure.unwrap().can_retry(true, other));
            // Cancelling a failed request still needs to remove it from Smithay.
            assert_eq!(
                stage_vrr(&mut failure, false, true, color, |_| Ok(())).unwrap(),
                Some(false)
            );
            assert!(failure.is_none());
        }
    }

    #[test]
    fn first_wake_flip_may_fall_back_to_fixed_refresh_once() {
        use super::retry_wake_without_vrr;
        assert!(retry_wake_without_vrr(true, true, false, false));
        assert!(!retry_wake_without_vrr(true, false, false, false));
        assert!(!retry_wake_without_vrr(false, true, false, false));
        assert!(!retry_wake_without_vrr(true, true, true, false));
        assert!(!retry_wake_without_vrr(true, true, false, true));
    }

    #[test]
    fn vrr_does_not_reject_busy_or_unsubmitted_frames() {
        use super::{DrmError, GbmFrameError, VrrFailure};

        let busy = std::io::Error::from_raw_os_error(libc::EBUSY);
        assert!(VrrFailure::rollback(false, true, Default::default(), Some(&busy)).is_none());
        for err in [
            GbmFrameError::EmptyFrame,
            GbmFrameError::NoFreeSlotsError,
            GbmFrameError::Allocator(std::io::Error::from_raw_os_error(libc::ENOSPC)),
            GbmFrameError::DrmError(DrmError::DeviceInactive),
            GbmFrameError::DrmError(DrmError::DrmMasterFailed),
            GbmFrameError::DrmError(DrmError::NoPlane),
        ] {
            assert!(
                VrrFailure::rejected_submission(false, true, Default::default(), &err).is_none()
            );
        }
    }

    #[test]
    fn vrr_test_failures_retry_only_when_useful() {
        use super::VrrFailure;
        let sdr = Default::default();
        let hdr = hdr_connector_color_state(
            Some(display_hdr_metadata(&EdidHdrInfo::default())),
            super::HdrSignal::Hdr10,
            None,
            None,
        );
        let mut failure = VrrFailure::next(None, true, sdr, true);
        for _ in 0..3 {
            assert!(failure.can_retry(true, sdr));
            failure = VrrFailure::next(Some(failure), true, sdr, true);
        }
        assert!(!failure.can_retry(true, sdr));
        assert!(failure.can_retry(false, sdr));
        assert!(failure.can_retry(true, hdr));
        let rejected = VrrFailure::next(None, true, hdr, false);
        assert!(!rejected.can_retry(true, hdr));
        assert!(rejected.can_retry(true, sdr));
    }

    #[test]
    fn lock_refresh_policy_restores_configured_vrr_on_unlock() {
        use niri_config::Vrr;

        for (setting, demand, expected_unlocked) in [
            (None, false, false),
            (None, true, false),
            (Some(Vrr { on_demand: false }), false, true),
            (Some(Vrr { on_demand: false }), true, true),
            (Some(Vrr { on_demand: true }), false, false),
            (Some(Vrr { on_demand: true }), true, true),
        ] {
            let config = niri_config::Output {
                variable_refresh_rate: setting,
                ..Default::default()
            };
            assert_eq!(effective_vrr(&config, demand, false), expected_unlocked);
            assert!(!effective_vrr(&config, demand, true));
            assert_eq!(effective_vrr(&config, demand, false), expected_unlocked);
        }
    }

    #[test]
    fn lock_presentation_ignores_tearing_requests_and_debug_override() {
        use smithay::backend::renderer::PresentationMode;

        for (forced, requested, expected_unlocked) in [
            (false, false, PresentationMode::VSync),
            (false, true, PresentationMode::Async),
            (true, false, PresentationMode::Async),
            (true, true, PresentationMode::Async),
        ] {
            assert_eq!(
                presentation_mode(false, forced, requested),
                expected_unlocked
            );
            assert_eq!(
                presentation_mode(true, forced, requested),
                PresentationMode::VSync
            );
        }
    }

    #[test]
    fn output_gpu_selection_preserves_primary_and_display_only_fallback() {
        // Use symbolic nodes so this exercises the routing policy without requiring
        // physical DRM devices in the test environment.
        let primary = "discrete";
        let outputs = [Some("integrated"), Some("discrete"), None];
        let select =
            |enabled| outputs.map(|output| composition_render_node(enabled, primary, output));

        assert_eq!(select(false), ["discrete", "discrete", "discrete"]);
        assert_eq!(select(true), ["integrated", "discrete", "discrete"]);
    }

    #[test]
    fn output_feedback_keeps_local_modifiers_for_global_fourccs() {
        use smithay::backend::allocator::{Format, Fourcc, Modifier};

        let local = [
            Format {
                code: Fourcc::Argb8888,
                modifier: Modifier::Linear,
            },
            Format {
                code: Fourcc::Argb8888,
                modifier: Modifier::Invalid,
            },
            Format {
                code: Fourcc::Nv12,
                modifier: Modifier::Linear,
            },
        ];
        let allowed = [Fourcc::Argb8888].into_iter().collect();
        let result = feedback_formats(local.into_iter().collect(), &allowed);

        assert_eq!(result.iter().count(), 2);
        assert!(result.contains(&local[0]));
        assert!(result.contains(&local[1]));
        assert!(!result.contains(&local[2]));
    }

    #[test]
    fn hdr_metadata_luminance_priorities() {
        let pq_desc = ImageDescription {
            transfer: smithay::wayland::color::management::TransferFunction::St2084Pq,
            primaries: smithay::wayland::color::management::PrimariesOption {
                named: Some(smithay::wayland::color::management::Primaries::Bt2020),
                values: None,
            },
            max_cll: None,
            max_fall: None,
            mastering_luminance: None,
            mastering_primaries: None,
            luminances: None,
            windows_scrgb: false,
            windows_bt2100: false,
        };
        let edid = EdidHdrInfo {
            pq: true,
            bt2020_rgb: true,
            max_luminance: 800,
            min_luminance: 100,
            max_frame_avg_luminance: 600,
        };

        // No client data, no EDID data: conservative placeholders.
        let meta = build_hdr_metadata(&pq_desc, &EdidHdrInfo::default());
        assert_eq!(meta.max_display_mastering_luminance, 500);
        assert_eq!(meta.min_display_mastering_luminance, 50);
        assert_eq!(meta.max_cll, 500);
        assert_eq!(meta.max_fall, 500);

        // No client data: EDID desired-content values win.
        let meta = build_hdr_metadata(&pq_desc, &edid);
        assert_eq!(meta.max_display_mastering_luminance, 800);
        assert_eq!(meta.min_display_mastering_luminance, 100);
        assert_eq!(meta.max_cll, 800);
        assert_eq!(meta.max_fall, 600);

        // A configured peak luminance replaces the EDID's (or the missing) max luminance, and
        // caps the frame-average luminance.
        let meta = build_hdr_metadata(
            &pq_desc,
            &EdidHdrInfo::default().with_peak_luminance(Some(350.)),
        );
        assert_eq!(meta.max_display_mastering_luminance, 350);
        assert_eq!(meta.max_cll, 350);
        assert_eq!(meta.max_fall, 350);
        let meta = build_hdr_metadata(&pq_desc, &edid.with_peak_luminance(Some(400.4)));
        assert_eq!(meta.max_display_mastering_luminance, 400);
        assert_eq!(meta.max_cll, 400);
        assert_eq!(meta.max_fall, 400);
        let meta = build_hdr_metadata(&pq_desc, &edid.with_peak_luminance(Some(1500.)));
        assert_eq!(meta.max_cll, 1500);
        assert_eq!(meta.max_fall, 600);

        // Client data within the sink's capabilities is used as-is.
        let desc = ImageDescription {
            mastering_luminance: Some((200, 700)),
            max_cll: Some(650),
            max_fall: Some(300),
            ..pq_desc
        };
        let meta = build_hdr_metadata(&desc, &edid);
        assert_eq!(meta.max_display_mastering_luminance, 700);
        assert_eq!(meta.min_display_mastering_luminance, 200);
        assert_eq!(meta.max_cll, 650);
        assert_eq!(meta.max_fall, 300);

        // Neither the EDID fallback nor an inconsistent client can make MaxFALL > MaxCLL.
        for max_fall in [None, Some(0), Some(600)] {
            let desc = ImageDescription {
                max_cll: Some(250),
                max_fall,
                ..pq_desc
            };
            assert_eq!(build_hdr_metadata(&desc, &edid).max_fall, 250);
        }
        let meta = build_hdr_metadata(&desc, &EdidHdrInfo::default());
        assert_eq!(meta.max_display_mastering_luminance, 500);
        assert_eq!(meta.max_cll, 500);
        let invalid = ImageDescription {
            mastering_luminance: Some((10000, 1)),
            ..pq_desc
        };
        assert_eq!(
            build_hdr_metadata(&invalid, &edid).min_display_mastering_luminance,
            0
        );

        // Client data beyond the sink's capabilities is clamped to the EDID.
        let desc = ImageDescription {
            mastering_luminance: Some((1, 4000)),
            max_cll: Some(4000),
            max_fall: Some(2000),
            ..pq_desc
        };
        let meta = build_hdr_metadata(&desc, &edid);
        assert_eq!(meta.max_display_mastering_luminance, 800);
        assert_eq!(meta.min_display_mastering_luminance, 100);
        assert_eq!(meta.max_cll, 800);
        assert_eq!(meta.max_fall, 600);
    }

    #[test]
    fn hdr_metadata_mastering_primaries() {
        use smithay::backend::drm::CtaCoordinate;
        use smithay::wayland::color::management::{Chromaticities, Primaries, PrimariesOption};

        let pq_desc = ImageDescription {
            transfer: smithay::wayland::color::management::TransferFunction::St2084Pq,
            primaries: PrimariesOption {
                named: Some(Primaries::Bt2020),
                values: None,
            },
            max_cll: None,
            max_fall: None,
            mastering_luminance: None,
            mastering_primaries: None,
            luminances: None,
            windows_scrgb: false,
            windows_bt2100: false,
        };

        // Without mastering primaries the infoframe carries the container primaries
        // (BT.2020, matching the previous hardcoded behavior).
        let meta = build_hdr_metadata(&pq_desc, &EdidHdrInfo::default());
        assert_eq!(meta.display_primaries[0], CtaCoordinate::BT2020_RED);
        assert_eq!(meta.display_primaries[1], CtaCoordinate::BT2020_GREEN);
        assert_eq!(meta.display_primaries[2], CtaCoordinate::BT2020_BLUE);
        assert_eq!(meta.white_point, CtaCoordinate::D65_WHITE);

        // Client-provided mastering primaries (e.g. a DCI-P3 mastered HDR10 stream) are
        // forwarded to the sink.
        let p3 = Chromaticities::from_named(Primaries::DisplayP3);
        let desc = ImageDescription {
            mastering_primaries: Some(p3),
            ..pq_desc
        };
        let meta = build_hdr_metadata(&desc, &EdidHdrInfo::default());
        // Display P3 red is (0.680, 0.320): x = 0.680 * 50000 = 34000.
        assert_eq!(
            meta.display_primaries[0],
            CtaCoordinate { x: 34000, y: 16000 }
        );
        assert_eq!(meta.white_point, CtaCoordinate::D65_WHITE);
    }

    #[test]
    fn test_calculate_drmmode_from_modeline() {
        let modeline1 = Modeline {
            clock: 173.0,
            hdisplay: 1920,
            vdisplay: 1080,
            hsync_start: 2048,
            hsync_end: 2248,
            htotal: 2576,
            vsync_start: 1083,
            vsync_end: 1088,
            vtotal: 1120,
            hsync_polarity: HSyncPolarity::NHSync,
            vsync_polarity: VSyncPolarity::PVSync,
        };
        assert_debug_snapshot!(calculate_drm_mode_from_modeline(&modeline1).unwrap(), @r#"
        Mode {
            name: "1920x1080@59.96",
            clock: 173000,
            size: (
                1920,
                1080,
            ),
            hsync: (
                2048,
                2248,
                2576,
            ),
            vsync: (
                1083,
                1088,
                1120,
            ),
            hskew: 0,
            vscan: 0,
            vrefresh: 60,
            mode_type: ModeTypeFlags(
                USERDEF,
            ),
        }
        "#);
        let modeline2 = Modeline {
            clock: 452.5,
            hdisplay: 1920,
            vdisplay: 1080,
            hsync_start: 2088,
            hsync_end: 2296,
            htotal: 2672,
            vsync_start: 1083,
            vsync_end: 1088,
            vtotal: 1177,
            hsync_polarity: HSyncPolarity::NHSync,
            vsync_polarity: VSyncPolarity::PVSync,
        };
        assert_debug_snapshot!(calculate_drm_mode_from_modeline(&modeline2).unwrap(), @r#"
        Mode {
            name: "1920x1080@143.88",
            clock: 452500,
            size: (
                1920,
                1080,
            ),
            hsync: (
                2088,
                2296,
                2672,
            ),
            vsync: (
                1083,
                1088,
                1177,
            ),
            hskew: 0,
            vscan: 0,
            vrefresh: 144,
            mode_type: ModeTypeFlags(
                USERDEF,
            ),
        }
        "#);
    }

    #[test]
    fn test_calc_cvt() {
        // Crosschecked with other calculators like the cvt commandline utility.
        assert_debug_snapshot!(calculate_mode_cvt(1920, 1080, 60.0), @r#"
        Mode {
            name: "1920x1080@59.96",
            clock: 173000,
            size: (
                1920,
                1080,
            ),
            hsync: (
                2048,
                2248,
                2576,
            ),
            vsync: (
                1083,
                1088,
                1120,
            ),
            hskew: 0,
            vscan: 0,
            vrefresh: 60,
            mode_type: ModeTypeFlags(
                USERDEF,
            ),
        }
        "#);
        assert_debug_snapshot!(calculate_mode_cvt(1920, 1080, 144.0), @r#"
        Mode {
            name: "1920x1080@143.88",
            clock: 452500,
            size: (
                1920,
                1080,
            ),
            hsync: (
                2088,
                2296,
                2672,
            ),
            vsync: (
                1083,
                1088,
                1177,
            ),
            hskew: 0,
            vscan: 0,
            vrefresh: 144,
            mode_type: ModeTypeFlags(
                USERDEF,
            ),
        }
        "#);
    }

    #[test]
    fn test_calc_cvt_extreme_size() {
        // Width and height come from the client through set_custom_mode, so the timing sums must
        // not overflow u16.
        for (width, height) in [(u16::MAX, u16::MAX), (u16::MAX, 1), (1, u16::MAX)] {
            calculate_mode_cvt(width, height, 60.0);
        }
    }
}
