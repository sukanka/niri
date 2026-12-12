use std::cell::OnceCell;
use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet};
use std::mem;
use std::time::Duration;

use anyhow::Context as _;
use calloop::LoopHandle;
use smithay::backend::allocator::dmabuf::Dmabuf;
use smithay::backend::drm::DrmNode;
use smithay::backend::renderer::element::utils::{Relocate, RelocateRenderElement};
use smithay::backend::renderer::element::RenderElement;
use smithay::backend::renderer::{Bind, ContextId, ErasedContextId, Renderer};
use smithay::desktop::Window;
use smithay::output::{Mode, Output, WeakOutput};
use smithay::reexports::gbm::Modifier;
use smithay::utils::{Physical, Point, Scale, Size, Transform};
use zbus::object_server::SignalEmitter;

use crate::dbus::mutter_screen_cast::{self, CursorMode, ScreenCastToNiri, StreamTargetId};
use crate::layout::tile::TileRenderElement;
use crate::niri::{CastTarget, Niri, OutputRenderElements, PointerRenderElements, State};
use crate::niri_render_elements;
use crate::render_helpers::linear::HdrCapture;
use crate::render_helpers::renderer::NiriCaptureRenderer;
use crate::render_helpers::{RenderCtx, RenderTarget};
use crate::utils::{get_monotonic_time, CastSessionId, CastStreamId};
use crate::window::mapped::{MappedId, WindowCastRenderElements};

mod pw_utils;
use pw_utils::{
    test_implicit_buffer, Cast, CastDevice, CastGbm, CastSizeChange, CursorData, PipeWire, PwToNiri,
};

use crate::layout::LayoutElementRenderElement;
use crate::render_helpers::texture::UniversalTextureRenderElement;
use crate::ui::minimized_strip::MinimizedStripRenderElement;
use crate::ui::mru::WindowMruUiRenderElement;

/// Valid only for the fixed monitor and renderer that passed the readback probe.
#[derive(Debug)]
struct HdrSource {
    output: WeakOutput,
    mode: Mode,
    transform: Transform,
    context: ErasedContextId,
    blend: HdrCapture,
}

impl HdrSource {
    fn refresh(&mut self, niri: &Niri, target: &CastTarget) -> bool {
        let Some(output) = self.output.upgrade() else {
            return false;
        };
        if !target.matches_output(&self.output)
            || output.current_mode() != Some(self.mode)
            || output.current_transform() != self.transform
        {
            return false;
        }
        let Some(blend) = niri.hdr_screencast_blend(&output) else {
            return false;
        };
        self.blend = blend;
        true
    }
}

pub struct Screencasting {
    pub casts: Vec<Cast>,

    /// Dynamic-target casts waiting for their first target to start.
    pub pending_dynamic_casts: Vec<PendingCast>,

    pub pw_to_niri: calloop::channel::Sender<PwToNiri>,

    /// Screencast output for each mapped window.
    pub mapped_cast_output: HashMap<Window, Output>,

    /// Window ID for the "dynamic cast" special window for the xdp-gnome picker.
    pub dynamic_cast_id_for_portal: MappedId,

    // Drop PipeWire last, and specifically after casts, to prevent a double-free (yay).
    pub pipewire: Option<PipeWire>,
}

/// A screencast request that hasn't been started yet.
pub struct PendingCast {
    pub session_id: CastSessionId,
    pub stream_id: CastStreamId,
    pub cursor_mode: CursorMode,
    pub signal_ctx: SignalEmitter<'static>,
}

impl Screencasting {
    pub fn new(event_loop: &LoopHandle<'static, State>) -> Self {
        let pw_to_niri = {
            let (pw_to_niri, from_pipewire) = calloop::channel::channel();
            event_loop
                .insert_source(from_pipewire, move |event, _, state| match event {
                    calloop::channel::Event::Msg(msg) => state.on_pw_msg(msg),
                    calloop::channel::Event::Closed => (),
                })
                .unwrap();
            pw_to_niri
        };

        Self {
            casts: vec![],
            pending_dynamic_casts: vec![],
            pw_to_niri,
            mapped_cast_output: HashMap::new(),
            dynamic_cast_id_for_portal: MappedId::next(),
            pipewire: None,
        }
    }
}

impl State {
    fn prepare_hdr_source(
        &mut self,
        target: &CastTarget,
        cursor: CursorMode,
        device: &CastDevice,
    ) -> Option<HdrSource> {
        let CastTarget::Output { output, .. } = target else {
            return None;
        };
        // Cursor metadata is an independent, untagged BGRA bitmap. The fallback
        // primary renderer may also differ from the one probed for this output.
        if cursor == CursorMode::Metadata
            || device.gbm.as_ref().is_some_and(|gbm| gbm.render_on_primary)
        {
            return None;
        }
        let output = output.upgrade()?;
        let blend = self.niri.hdr_screencast_blend(&output)?;
        let mode = output.current_mode()?;
        let transform = output.current_transform();
        let size = transform.transform_size(mode.size);
        let context = crate::with_output_renderer_any!(self.backend, Some(&output), |renderer| {
            if let Err(err) = pw_utils::test_hdr_readback(renderer, size) {
                debug!("HDR screencast readback unavailable, offering SDR: {err:#}");
                return None;
            }
            ContextId::erased(&renderer.context_id())
        })?;
        Some(HdrSource {
            output: output.downgrade(),
            mode,
            transform,
            context,
            blend,
        })
    }

    fn prepare_pw_cast(
        &mut self,
        target: &CastTarget,
        dynamic_target: bool,
        size: Size<i32, Physical>,
    ) -> anyhow::Result<CastDevice> {
        // Ensure PipeWire is initialized.
        if self.niri.casting.pipewire.is_none() {
            let pw = PipeWire::new(
                self.niri.event_loop.clone(),
                self.niri.casting.pw_to_niri.clone(),
            )
            .context("error initializing PipeWire")?;
            self.niri.casting.pipewire = Some(pw);
        }

        let output = self.cast_target_output(target);
        let node = self.cast_target_node(output.as_ref());
        let shm = CastDevice { node, gbm: None };
        if self.niri.config.borrow().debug.disable_pipewire_dmabuf
            || matches!(target, CastTarget::Nothing)
        {
            return Ok(shm);
        }

        let Some(mut gbm) = self.backend.gbm_device_for_output(output.as_ref()) else {
            // We will offer shm only.
            return Ok(shm);
        };

        let mut render_formats =
            crate::with_output_renderer_any!(self.backend, output.as_ref(), |renderer| {
                Bind::<Dmabuf>::supported_formats(renderer).unwrap_or_default()
            })
            .unwrap_or_default();

        let mut render_on_primary = false;
        if self.backend.render_on_output_device() {
            if let Some(output) = output.as_ref() {
                let output_node = self.backend.render_node_for_output(output);
                let primary_node = self.backend.primary_render_node();
                if matches!((output_node, primary_node), (Some(output), Some(primary)) if output != primary)
                {
                    let implicit_test =
                        crate::with_output_renderer_any!(self.backend, Some(output), |renderer| {
                            test_implicit_buffer(renderer, &gbm, size)
                        })
                        .context("output screencast renderer is unavailable")?;

                    if let Err(err) = implicit_test {
                        if dynamic_target || matches!(target, CastTarget::Window { .. }) {
                            debug!(
                                output = output.name(),
                                "local screencast DMA unavailable, using SHM: {err:?}"
                            );
                            return Ok(shm);
                        }
                        warn!(
                            output = output.name(),
                            "output GPU cannot render to an implicit screencast buffer; trying primary GPU: {err:?}"
                        );
                        let primary_gbm = self
                            .backend
                            .gbm_device()
                            .context("primary screencast allocator is unavailable")?;
                        let (primary_formats, primary_test) =
                            crate::with_primary_renderer_any!(self.backend, |renderer| {
                                (
                                    Bind::<Dmabuf>::supported_formats(renderer).unwrap_or_default(),
                                    test_implicit_buffer(renderer, &primary_gbm, size),
                                )
                            })
                            .context("primary screencast renderer is unavailable")?;
                        primary_test.context(
                            "primary GPU cannot render to an implicit screencast buffer",
                        )?;
                        gbm = primary_gbm;
                        render_formats = primary_formats;
                        render_on_primary = true;
                        debug!(
                            output = output.name(),
                            "using primary GPU for screencast allocation and rendering"
                        );
                    }
                }
            }
        }

        {
            let config = self.niri.config.borrow();
            if config.debug.force_pipewire_invalid_modifier {
                render_formats = render_formats
                    .into_iter()
                    .filter(|f| f.modifier == Modifier::Invalid)
                    .collect();
            }
        }

        Ok(CastDevice {
            node,
            gbm: Some(CastGbm {
                device: gbm,
                formats: render_formats,
                render_on_primary,
            }),
        })
    }

    fn cast_target_output(&self, target: &CastTarget) -> Option<Output> {
        match target {
            CastTarget::Nothing => None,
            CastTarget::Output { output, .. } => output.upgrade(),
            CastTarget::Window { id } => self.niri.layout.windows().find_map(|(output, mapped)| {
                (mapped.id().get() == *id)
                    .then(|| {
                        output.map(|monitor| monitor.output().clone()).or_else(|| {
                            self.niri
                                .casting
                                .mapped_cast_output
                                .get(&mapped.window)
                                .cloned()
                        })
                    })
                    .flatten()
            }),
        }
    }

    fn cast_target_node(&mut self, output: Option<&Output>) -> Option<DrmNode> {
        match output {
            Some(output) => self.backend.render_node_for_output(output),
            None => self.backend.primary_render_node(),
        }
    }

    /// Run before refreshing cast rates or rendering screencasts on their current GPUs.
    pub fn refresh_cast_devices(&mut self) {
        let mut casts = mem::take(&mut self.niri.casting.casts);
        let mut to_stop = HashSet::new();
        for cast in &mut casts {
            let output = self.cast_target_output(&cast.target);
            let node = self.cast_target_node(output.as_ref());
            let res = if node != cast.device_node {
                match self.prepare_pw_cast(&cast.target, cast.dynamic_target, cast.size()) {
                    Ok(device) => cast.set_device(device),
                    Err(err) => {
                        warn!("error preparing new screencast GPU, using SHM: {err:?}");
                        cast.set_device(CastDevice { node, gbm: None })
                    }
                }
            } else {
                cast.progress_device_change()
                    .and_then(|()| cast.refresh_hdr(&self.niri))
            };
            if let Err(err) = res {
                warn!("error changing screencast GPU: {err:?}");
                to_stop.insert(cast.session_id);
            }
        }
        self.niri.casting.casts = casts;
        for session_id in to_stop {
            self.niri.stop_cast(session_id);
        }
    }

    pub fn on_pw_msg(&mut self, msg: PwToNiri) {
        match msg {
            PwToNiri::StopCast { session_id } => self.niri.stop_cast(session_id),
            PwToNiri::Redraw { stream_id } => self.redraw_cast(stream_id),
            PwToNiri::FallbackToShm {
                stream_id,
                retry_dma,
            } => {
                let mut to_stop = None;
                if let Some(cast) = self
                    .niri
                    .casting
                    .casts
                    .iter_mut()
                    .find(|cast| cast.stream_id == stream_id)
                {
                    if let Err(err) = cast.fallback_to_shm(retry_dma) {
                        warn!("error falling back to SHM screencast: {err:?}");
                        to_stop = Some(cast.session_id);
                    }
                }
                if let Some(session_id) = to_stop {
                    self.niri.stop_cast(session_id);
                }
            }
            PwToNiri::FatalError => {
                warn!("stopping PipeWire due to fatal error");
                let casting = &mut self.niri.casting;
                if let Some(pw) = casting.pipewire.take() {
                    let mut ids = HashSet::new();
                    for cast in &casting.pending_dynamic_casts {
                        ids.insert(cast.session_id);
                    }
                    for cast in &casting.casts {
                        ids.insert(cast.session_id);
                    }
                    for id in ids {
                        self.niri.stop_cast(id);
                    }
                    self.niri.event_loop.remove(pw.token);
                }
            }
        }
    }

    fn redraw_cast(&mut self, stream_id: CastStreamId) {
        let _span = tracy_client::span!("State::redraw_cast");
        self.refresh_cast_devices();

        let casts = &mut self.niri.casting.casts;
        let Some(idx) = casts.iter().position(|cast| cast.stream_id == stream_id) else {
            warn!("cast to redraw is missing");
            return;
        };
        let cast = &mut casts[idx];
        if !cast.is_active() {
            return;
        }

        let id = match &cast.target {
            CastTarget::Nothing => {
                crate::with_primary_renderer_any!(self.backend, |renderer| {
                    if cast.dequeue_buffer_and_clear(renderer) {
                        cast.record_frame_time(get_monotonic_time());
                    }
                });
                return;
            }
            CastTarget::Output { output, .. } => {
                if let Some(output) = output.upgrade() {
                    self.niri.queue_redraw(&output);
                }
                return;
            }
            CastTarget::Window { id } => *id,
        };

        // Lack of partial borrowing strikes again...
        let mut casts = mem::take(&mut self.niri.casting.casts);
        let cast = &mut casts[idx];
        let mut stop = false;
        // Use a loop {} so we can break instead of early-return.
        #[allow(clippy::never_loop)]
        loop {
            let mut windows = self.niri.layout.windows();
            let Some((monitor, mapped)) = windows.find(|(_, mapped)| mapped.id().get() == id)
            else {
                break;
            };

            // Use the current output so the renderer matches the allocator, keeping the cached
            // output as a fallback for a window whose output was disconnected.
            let Some(output) = monitor
                .map(|monitor| monitor.output())
                .or_else(|| self.niri.casting.mapped_cast_output.get(&mapped.window))
            else {
                break;
            };

            let scale = Scale::from(output.current_scale().fractional_scale());
            let bbox = mapped
                .window
                .bbox_with_popups()
                .to_physical_precise_up(scale);

            match cast.ensure_size(bbox.size) {
                Ok(CastSizeChange::Ready) => (),
                Ok(CastSizeChange::Pending) => break,
                Err(err) => {
                    warn!("error updating stream size, stopping screencast: {err:?}");
                    stop = true;
                    break;
                }
            }

            crate::with_output_renderer_any!(self.backend, Some(output), |renderer| {
                let mut elements = Vec::new();
                let mut pointer_location = Point::default();

                if self.niri.pointer_visibility.is_visible() {
                    if let Some((pointer_pos, win_pos)) =
                        self.niri.pointer_pos_for_window_cast(mapped)
                    {
                        // Pointer location must be relative to the screencast buffer.
                        // - win_pos is the position of the main window surface in output-local
                        //   coordinates
                        // - bbox.loc moves us relative to the screencast buffer
                        let buf_pos = win_pos + bbox.loc.to_f64().to_logical(scale);
                        let output_pos =
                            self.niri.global_space.output_geometry(output).unwrap().loc;
                        pointer_location = pointer_pos - output_pos.to_f64() - buf_pos;

                        let pos = buf_pos.to_physical_precise_round(scale).upscale(-1);
                        self.niri.render_pointer(renderer, output, &mut |elem| {
                            let elem =
                                RelocateRenderElement::from_element(elem, pos, Relocate::Relative);
                            elements.push(CastRenderElement::from(elem));
                        });
                    }
                }

                let main_start = elements.len();
                mapped.render_for_screen_cast(renderer, scale, &mut |elem| {
                    elements.push(CastRenderElement::from(elem))
                });

                let cursor_data =
                    CursorData::compute(&elements, main_start, pointer_location, scale);

                let reference_luminance = self.niri.output_capture_reference_luminance(output);
                if cast.dequeue_buffer_and_render(
                    renderer,
                    &elements,
                    &cursor_data,
                    bbox.size,
                    scale,
                    reference_luminance,
                    None,
                ) {
                    cast.record_frame_time(get_monotonic_time());
                }
            });

            break;
        }
        let session_id = cast.session_id;
        self.niri.casting.casts = casts;

        if stop {
            self.niri.stop_cast(session_id);
        }
    }

    pub fn set_dynamic_cast_target(&mut self, target: CastTarget) {
        let _span = tracy_client::span!("State::set_dynamic_cast_target");

        let mut refresh = None;
        match &target {
            // Leave refresh as is when clearing. Chances are, the next refresh will match it,
            // then we'll avoid reconfiguring.
            CastTarget::Nothing => (),
            CastTarget::Output { output, .. } => {
                if let Some(output) = output.upgrade() {
                    refresh = Some(output.current_mode().unwrap().refresh as u32);
                }
            }
            CastTarget::Window { id } => {
                let mut windows = self.niri.layout.windows();
                if let Some((_, mapped)) = windows.find(|(_, mapped)| mapped.id().get() == *id) {
                    if let Some(output) = self.niri.casting.mapped_cast_output.get(&mapped.window) {
                        refresh = Some(output.current_mode().unwrap().refresh as u32);
                    }
                }
            }
        }

        for cast in &mut self.niri.casting.casts {
            if cast.dynamic_target {
                cast.target = target.clone();
            }
        }
        // Detect the GPU change before set_refresh() can renegotiate buffers on the old GPU.
        self.refresh_cast_devices();

        let mut to_redraw = Vec::new();
        let mut to_stop = Vec::new();
        for cast in &mut self.niri.casting.casts {
            if !cast.dynamic_target {
                continue;
            }

            if let Some(refresh) = refresh {
                if let Err(err) = cast.set_refresh(refresh) {
                    warn!("error changing cast FPS: {err:?}");
                    to_stop.push(cast.session_id);
                    continue;
                }
            }

            to_redraw.push(cast.stream_id);
        }

        for session_id in to_stop {
            self.niri.stop_cast(session_id);
        }
        for id in to_redraw {
            self.redraw_cast(id);
        }

        // Start any pending dynamic casts if we have a real target.
        if !matches!(target, CastTarget::Nothing) {
            self.start_pending_dynamic_casts(&target);
        }
    }

    fn start_pending_dynamic_casts(&mut self, target: &CastTarget) {
        let pending = &self.niri.casting.pending_dynamic_casts;
        if pending.is_empty() {
            return;
        }
        debug!("starting {} pending dynamic cast(s)", pending.len());

        let _span = tracy_client::span!("State::start_pending_dynamic_casts");

        // We don't stop dynamic casts on missing output/window.
        let (size, refresh) = match target {
            CastTarget::Nothing => panic!("dynamic cast starting target must not be Nothing"),
            CastTarget::Output { output, .. } => {
                let Some(output) = output.upgrade() else {
                    return;
                };
                let Some(params) = cast_params_for_output(&output) else {
                    return;
                };
                params
            }
            CastTarget::Window { id } => {
                let Some((size, refresh)) = self.niri.cast_params_for_window(*id) else {
                    return;
                };
                (size, refresh)
            }
        };

        let gbm = match self.prepare_pw_cast(target, true, size) {
            Ok(x) => x,
            Err(err) => {
                warn!("error starting pending screencasts: {err:?}");
                let mut ids = HashSet::new();
                for pending in self.niri.casting.pending_dynamic_casts.drain(..) {
                    ids.insert(pending.session_id);
                }
                for id in ids {
                    self.niri.stop_cast(id);
                }
                return;
            }
        };
        let pw = self.niri.casting.pipewire.as_ref().unwrap();

        // Alpha is always true since the dynamic target can change between window & output.
        let alpha = true;

        // Start each pending cast.
        let mut to_stop = HashSet::new();
        for pending in self.niri.casting.pending_dynamic_casts.drain(..) {
            let res = pw.start_cast(
                gbm.clone(),
                pending.session_id,
                pending.stream_id,
                target.clone(),
                size,
                refresh,
                alpha,
                None,
                pending.cursor_mode,
                pending.signal_ctx,
            );
            match res {
                Ok(mut cast) => {
                    cast.dynamic_target = true;
                    self.niri.casting.casts.push(cast);
                }
                Err(err) => {
                    warn!("error starting pending screencast: {err:?}");
                    to_stop.insert(pending.session_id);
                }
            }
        }

        for session_id in to_stop {
            self.niri.stop_cast(session_id);
        }
    }

    pub fn on_screen_cast_msg(&mut self, msg: ScreenCastToNiri) {
        match msg {
            ScreenCastToNiri::StartCast {
                session_id,
                stream_id,
                target,
                cursor_mode,
                signal_ctx,
            } => {
                let _span = tracy_client::span!("StartCast");
                let _span = debug_span!("StartCast", %session_id, %stream_id).entered();

                let (target, size, refresh, alpha) = match target {
                    StreamTargetId::Output { name } => {
                        let global_space = &self.niri.global_space;
                        let output = global_space.outputs().find(|out| out.name() == name);
                        let Some(output) = output else {
                            warn!("error starting screencast: requested output is missing");
                            self.niri.stop_cast(session_id);
                            return;
                        };

                        let Some((size, refresh)) = cast_params_for_output(output) else {
                            warn!("error starting screencast: requested output has no active mode");
                            self.niri.stop_cast(session_id);
                            return;
                        };
                        (CastTarget::output(output), size, refresh, false)
                    }
                    StreamTargetId::Window { id }
                        if id == self.niri.casting.dynamic_cast_id_for_portal.get() =>
                    {
                        debug!("delaying dynamic cast until target is set");
                        self.niri.casting.pending_dynamic_casts.push(PendingCast {
                            session_id,
                            stream_id,
                            cursor_mode,
                            signal_ctx,
                        });
                        return;
                    }
                    StreamTargetId::Window { id } => {
                        let Some((size, refresh)) = self.niri.cast_params_for_window(id) else {
                            warn!("error starting screencast: requested window is missing");
                            self.niri.stop_cast(session_id);
                            return;
                        };
                        (CastTarget::Window { id }, size, refresh, true)
                    }
                };

                let gbm = match self.prepare_pw_cast(&target, false, size) {
                    Ok(x) => x,
                    Err(err) => {
                        warn!("error starting screencast: {err:?}");
                        self.niri.stop_cast(session_id);
                        return;
                    }
                };
                let hdr = self.prepare_hdr_source(&target, cursor_mode, &gbm);
                let pw = self.niri.casting.pipewire.as_ref().unwrap();

                let res = pw.start_cast(
                    gbm,
                    session_id,
                    stream_id,
                    target,
                    size,
                    refresh,
                    alpha,
                    hdr,
                    cursor_mode,
                    signal_ctx,
                );
                match res {
                    Ok(cast) => {
                        self.niri.casting.casts.push(cast);
                    }
                    Err(err) => {
                        warn!("error starting screencast: {err:?}");
                        self.niri.stop_cast(session_id);
                    }
                }
            }
            ScreenCastToNiri::StopCast { session_id } => self.niri.stop_cast(session_id),
        }
    }
}

impl Niri {
    pub fn refresh_mapped_cast_window_rules(&mut self) {
        // O(N^2) but should be fine since there aren't many casts usually.
        self.layout.with_windows_mut(|mapped, _| {
            let id = mapped.id().get();
            // Find regardless of cast.is_active.
            let value = self
                .casting
                .casts
                .iter()
                .any(|cast| cast.target == (CastTarget::Window { id }));
            mapped.set_is_window_cast_target(value);
        });
    }

    pub fn refresh_mapped_cast_outputs(&mut self) {
        let mut seen = HashSet::new();
        let mut output_changed = vec![];

        self.layout.with_windows(|mapped, output, _, _| {
            seen.insert(mapped.window.clone());

            let Some(output) = output else {
                return;
            };

            match self.casting.mapped_cast_output.entry(mapped.window.clone()) {
                Entry::Occupied(mut entry) => {
                    if entry.get() != output {
                        entry.insert(output.clone());
                        output_changed.push((mapped.id(), output.clone()));
                    }
                }
                Entry::Vacant(entry) => {
                    entry.insert(output.clone());
                }
            }
        });

        self.casting
            .mapped_cast_output
            .retain(|win, _| seen.contains(win));

        let mut to_stop = vec![];
        for (id, out) in output_changed {
            let refresh = out.current_mode().unwrap().refresh as u32;
            let target = CastTarget::Window { id: id.get() };
            for cast in self
                .casting
                .casts
                .iter_mut()
                .filter(|cast| cast.target == target)
            {
                if let Err(err) = cast.set_refresh(refresh) {
                    warn!("error changing cast FPS: {err:?}");
                    to_stop.push(cast.session_id);
                };
            }
        }

        for session_id in to_stop {
            self.stop_cast(session_id);
        }
    }

    fn append_cast_output<R: NiriCaptureRenderer>(
        &self,
        renderer: &mut R,
        output: &Output,
        elements: &mut Vec<CastRenderElement<R>>,
    ) where
        UniversalTextureRenderElement: RenderElement<R>,
        LayoutElementRenderElement<R>: RenderElement<R>,
        WindowMruUiRenderElement<R>: RenderElement<R>,
        MinimizedStripRenderElement<R>: RenderElement<R>,
        TileRenderElement<R>: RenderElement<R>,
    {
        let ctx = RenderCtx {
            renderer,
            target: RenderTarget::Screencast,
            xray: None,
        };
        self.render(ctx, output, false, &mut |elem| elements.push(elem.into()));
    }

    pub fn render_for_screen_cast<R: NiriCaptureRenderer>(
        &mut self,
        renderer: &mut R,
        output: &Output,
        target_presentation_time: Duration,
        render_on_primary: bool,
    ) where
        UniversalTextureRenderElement: RenderElement<R>,
        LayoutElementRenderElement<R>: RenderElement<R>,
        R::Error: Send + Sync + 'static,
        CastRenderElement<R>: RenderElement<R>,
        OutputRenderElements<R>: RenderElement<R>,
        WindowMruUiRenderElement<R>: RenderElement<R>,
        MinimizedStripRenderElement<R>: RenderElement<R>,
        TileRenderElement<R>: RenderElement<R>,
    {
        let _span = tracy_client::span!("Niri::render_for_screen_cast");

        let weak = output.downgrade();
        let Some(mode) = output.current_mode() else {
            return;
        };
        let size = output.current_transform().transform_size(mode.size);

        let scale = Scale::from(output.current_scale().fractional_scale());

        let sdr_scene = OnceCell::new();
        let mut casts_to_stop = vec![];

        let mut casts = mem::take(&mut self.casting.casts);
        for cast in &mut casts {
            if cast.render_on_primary != render_on_primary {
                continue;
            }
            if !cast.is_active() {
                continue;
            }

            if !cast.target.matches_output(&weak) {
                continue;
            }

            match cast.refresh_hdr(self).and_then(|()| cast.ensure_size(size)) {
                Ok(CastSizeChange::Ready) => (),
                Ok(CastSizeChange::Pending) => continue,
                Err(err) => {
                    warn!("error updating stream format, stopping screencast: {err:?}");
                    casts_to_stop.push(cast.session_id);
                    continue;
                }
            }

            if cast.check_time_and_schedule(output, target_presentation_time) {
                continue;
            }

            let reference_luminance = self.output_capture_reference_luminance(output);
            // Keep the shared SDR scene independent of HDR snapshots and FP16 fallback.
            let build_scene = |renderer: &mut R| {
                let mut elements = Vec::new();
                let mut pointer_pos = Point::default();
                if self.pointer_visibility.is_visible() {
                    let output_geo = self.global_space.output_geometry(output).unwrap().to_f64();
                    let pointer_loc = self
                        .tablet_cursor_location
                        .unwrap_or_else(|| self.seat.get_pointer().unwrap().current_location());
                    // Only render when the pointer is within the output. Otherwise, it will
                    // happily appear anywhere outside the output video source in OBS.
                    if output_geo.contains(pointer_loc) {
                        pointer_pos = pointer_loc - output_geo.loc;
                        self.render_pointer(renderer, output, &mut |elem| {
                            elements.push(elem.into())
                        });
                    }
                }

                let main_start = elements.len();
                self.append_cast_output(renderer, output, &mut elements);

                (elements, main_start, pointer_pos)
            };
            if cast.render_output(
                renderer,
                size,
                scale,
                reference_luminance,
                &sdr_scene,
                build_scene,
            ) {
                cast.record_frame_time(target_presentation_time);
            }
        }
        self.casting.casts = casts;

        for id in casts_to_stop {
            self.stop_cast(id);
        }
    }

    pub fn render_windows_for_screen_cast<R: NiriCaptureRenderer>(
        &mut self,
        renderer: &mut R,
        output: &Output,
        target_presentation_time: Duration,
    ) where
        R::Error: Send + Sync + 'static,
        CastRenderElement<R>: RenderElement<R>,
    {
        let _span = tracy_client::span!("Niri::render_windows_for_screen_cast");

        let scale = Scale::from(output.current_scale().fractional_scale());

        let mut casts_to_stop = vec![];

        let mut casts = mem::take(&mut self.casting.casts);
        for cast in &mut casts {
            if !cast.is_active() {
                continue;
            }

            let CastTarget::Window { id } = cast.target else {
                continue;
            };

            let mut windows = self.layout.windows_for_output(output);
            let Some(mapped) = windows.find(|win| win.id().get() == id) else {
                continue;
            };

            let bbox = mapped
                .window
                .bbox_with_popups()
                .to_physical_precise_up(scale);

            match cast.ensure_size(bbox.size) {
                Ok(CastSizeChange::Ready) => (),
                Ok(CastSizeChange::Pending) => continue,
                Err(err) => {
                    warn!("error updating stream size, stopping screencast: {err:?}");
                    casts_to_stop.push(cast.session_id);
                }
            }

            if cast.check_time_and_schedule(output, target_presentation_time) {
                continue;
            }

            let mut elements = Vec::new();
            let mut pointer_location = Point::default();

            if self.pointer_visibility.is_visible() {
                if let Some((pointer_pos, win_pos)) = self.pointer_pos_for_window_cast(mapped) {
                    // Pointer location must be relative to the screencast buffer.
                    // - win_pos is the position of the main window surface in output-local
                    //   coordinates
                    // - bbox.loc moves us relative to the screencast buffer
                    let buf_pos = win_pos + bbox.loc.to_f64().to_logical(scale);
                    let output_pos = self.global_space.output_geometry(output).unwrap().loc;
                    pointer_location = pointer_pos - output_pos.to_f64() - buf_pos;

                    let pos = buf_pos.to_physical_precise_round(scale).upscale(-1);
                    self.render_pointer(renderer, output, &mut |elem| {
                        let elem =
                            RelocateRenderElement::from_element(elem, pos, Relocate::Relative);
                        elements.push(CastRenderElement::from(elem));
                    });
                }
            }

            let main_start = elements.len();
            mapped.render_for_screen_cast(renderer, scale, &mut |elem| {
                elements.push(CastRenderElement::from(elem))
            });

            let cursor_data = CursorData::compute(&elements, main_start, pointer_location, scale);

            let reference_luminance = self.output_capture_reference_luminance(output);
            if cast.dequeue_buffer_and_render(
                renderer,
                &elements,
                &cursor_data,
                bbox.size,
                scale,
                reference_luminance,
                None,
            ) {
                cast.record_frame_time(target_presentation_time);
            }
        }
        self.casting.casts = casts;

        for id in casts_to_stop {
            self.stop_cast(id);
        }
    }

    pub fn stop_cast(&mut self, session_id: CastSessionId) {
        let _span = tracy_client::span!("Niri::stop_cast");
        let _span = debug_span!("stop_cast", %session_id).entered();

        self.casting
            .pending_dynamic_casts
            .retain(|p| p.session_id != session_id);

        for i in (0..self.casting.casts.len()).rev() {
            let cast = &self.casting.casts[i];
            if cast.session_id != session_id {
                continue;
            }

            let cast = self.casting.casts.swap_remove(i);
            if let Err(err) = cast.stream.disconnect() {
                warn!("error disconnecting stream: {err:?}");
            }
        }

        let dbus = &self.dbus.as_ref().unwrap();
        let server = dbus.conn_screen_cast.as_ref().unwrap().object_server();
        let path = format!("/org/gnome/Mutter/ScreenCast/Session/u{}", session_id.get());
        if let Ok(iface) = server.interface::<_, mutter_screen_cast::Session>(path) {
            let _span = tracy_client::span!("invoking Session::stop");

            async_io::block_on(async move {
                iface
                    .get()
                    .stop(server.inner(), iface.signal_emitter().clone())
                    .await
            });
        }
    }

    pub fn stop_casts_for_target(&mut self, target: CastTarget) {
        let _span = tracy_client::span!("Niri::stop_casts_for_target");

        // This is O(N^2) but it shouldn't be a problem I think.
        let mut saw_dynamic = false;
        let mut ids = Vec::new();
        for cast in &self.casting.casts {
            if cast.target != target {
                continue;
            }

            if cast.dynamic_target {
                saw_dynamic = true;
                continue;
            }

            ids.push(cast.session_id);
        }

        for id in ids {
            self.stop_cast(id);
        }

        // We don't stop dynamic casts, instead we switch them to Nothing.
        if saw_dynamic {
            self.event_loop
                .insert_idle(|state| state.set_dynamic_cast_target(CastTarget::Nothing));
        }
    }

    fn cast_params_for_window(&self, window_id: u64) -> Option<(Size<i32, Physical>, u32)> {
        let (_, mapped) = self
            .layout
            .windows()
            .find(|(_, m)| m.id().get() == window_id)?;
        let output = self.casting.mapped_cast_output.get(&mapped.window)?;
        let scale = Scale::from(output.current_scale().fractional_scale());
        let bbox = mapped
            .window
            .bbox_with_popups()
            .to_physical_precise_up(scale);
        let refresh = output.current_mode().unwrap().refresh as u32;
        Some((bbox.size, refresh))
    }
}

fn cast_params_for_output(output: &Output) -> Option<(Size<i32, Physical>, u32)> {
    let mode = output.current_mode()?;
    let size = output.current_transform().transform_size(mode.size);
    Some((size, mode.refresh as u32))
}

#[cfg(test)]
mod tests {
    use niri_config::{Config, Output as OutputConfig};
    use smithay::wayland::color::management::ImageDescription;

    use super::*;
    use crate::backend::{OutputColorState, OutputHdrCaps};
    use crate::tests::{gpu, Fixture};

    #[test]
    fn hdr_requires_enabled_capable_committed_output() {
        let mut config = Config::default();
        config.outputs.0.push(OutputConfig {
            name: "headless-1".to_owned(),
            hdr: Some(niri_config::output::Hdr {
                linear_blending: true,
                ..Default::default()
            }),
            ..Default::default()
        });
        let mut f = Fixture::with_config(config);
        f.add_output(1, (160, 120));
        f.add_output(2, (160, 120));
        let output = f.niri_output(1);
        let other = f.niri_output(2);
        let niri = f.niri();
        let desc = niri.output_description_for_blend(&output, true);
        OutputColorState::set_committed(&output, desc);
        niri.config.borrow_mut().debug.hdr_screencast = true;
        assert_eq!(niri.hdr_screencast_blend(&output), None);
        for out in [&output, &other] {
            out.user_data().insert_if_missing(|| OutputHdrCaps {
                supported: true,
                ..Default::default()
            });
        }
        OutputColorState::set_committed(&other, desc);
        assert_eq!(niri.hdr_screencast_blend(&other), None);
        niri.config.borrow_mut().debug.hdr_screencast = false;
        assert_eq!(niri.hdr_screencast_blend(&output), None);
        niri.config.borrow_mut().debug.hdr_screencast = true;
        assert_eq!(
            niri.hdr_screencast_blend(&output),
            Some(HdrCapture {
                reference_luminance: 203.,
                peak_luminance: 500.,
                linear_blending: false,
                target_primaries: None,
            })
        );
        OutputColorState::set_committed(&output, ImageDescription::SRGB);
        assert_eq!(niri.hdr_screencast_blend(&output), None);
    }

    #[test]
    fn hdr_source_is_bound_to_the_original_monitor_and_mode() {
        let mut config = Config::default();
        config.debug.hdr_screencast = true;
        config.outputs.0.push(OutputConfig {
            name: "headless-1".to_owned(),
            hdr: Some(Default::default()),
            ..Default::default()
        });
        let mut f = Fixture::with_config(config);
        if let Err(err) = f.niri_state().backend.headless().add_renderer() {
            gpu::skip("the headless backend's renderer", &err);
            return;
        }
        f.add_output(1, (160, 120));
        f.add_output(2, (160, 120));
        let output = f.niri_output(1);
        let other = f.niri_output(2);
        output.user_data().insert_if_missing(|| OutputHdrCaps {
            supported: true,
            ..Default::default()
        });
        let state = f.niri_state();
        let target = CastTarget::output(&output);
        let device = CastDevice {
            node: None,
            gbm: None,
        };
        assert!(state
            .prepare_hdr_source(&target, CursorMode::Hidden, &device)
            .is_none());
        let mut desc = state.niri.output_description_for_blend(&output, true);
        OutputColorState::set_committed(&output, desc);
        assert!(state
            .prepare_hdr_source(&target, CursorMode::Metadata, &device)
            .is_none());
        assert!(state
            .prepare_hdr_source(&CastTarget::Window { id: 1 }, CursorMode::Hidden, &device)
            .is_none());
        let mut source = state
            .prepare_hdr_source(&target, CursorMode::Embedded, &device)
            .unwrap();
        assert!(!source.refresh(&state.niri, &CastTarget::output(&other)));
        assert!(!source.refresh(&state.niri, &CastTarget::Nothing));
        desc.mastering_luminance = Some((0, 800));
        OutputColorState::set_committed(&output, desc);
        assert!(source.refresh(&state.niri, &target));
        assert_eq!(source.blend.peak_luminance, 800.);
        assert!(!source.blend.linear_blending);
        let mut frame = OutputColorState::committed_frame(&output).unwrap();
        frame.linear_blending = true;
        frame.signal = Some(niri_config::output::HdrSignal::LowLatencyDolbyVision);
        frame.description.mastering_primaries =
            Some(crate::render_helpers::linear::tests::dv_target());
        OutputColorState::set_committed_frame(&output, frame);
        assert!(source.refresh(&state.niri, &target));
        assert!(source.blend.linear_blending);
        assert_eq!(
            source.blend.target_primaries,
            frame.description.mastering_primaries
        );
        frame.linear_blending = false;
        OutputColorState::set_committed_frame(&output, frame);
        assert!(source.refresh(&state.niri, &target));
        assert!(!source.blend.linear_blending);
        assert_eq!(source.blend.target_primaries, None);

        frame.linear_blending = true;
        frame.signal = Some(niri_config::output::HdrSignal::Hdr10);
        OutputColorState::set_committed_frame(&output, frame);
        assert!(source.refresh(&state.niri, &target));
        assert_eq!(source.blend.target_primaries, None);
        OutputColorState::set_committed(&output, ImageDescription::SRGB);
        assert!(!source.refresh(&state.niri, &target));
        OutputColorState::set_committed(&output, desc);
        output.change_current_state(
            Some(Mode {
                refresh: 120_000,
                ..source.mode
            }),
            None,
            None,
            None,
        );
        assert!(!source.refresh(&state.niri, &target));
    }
}

niri_render_elements! {
    CastRenderElement<R> => {
        Output = OutputRenderElements<R>,
        Window = WindowCastRenderElements<R>,
        Pointer = PointerRenderElements<R>,
        RelocatedPointer = RelocateRenderElement<PointerRenderElements<R>>,
    }
}
