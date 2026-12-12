use std::io::{BufRead as _, ErrorKind};
use std::iter::Peekable;
use std::path::Path;
use std::{env, slice};

use anyhow::{anyhow, bail, Context};
use niri_config::OutputName;
use niri_ipc::socket::Socket;
use niri_ipc::{
    Action, Cast, CastKind, CastTarget, Event, KeyboardLayouts, LogicalOutput, Mode, Output,
    OutputConfigChanged, OutputPresentationMode, OutputRenderStatus, Overview, Request, Response,
    ScanoutFailureReason, Transform, Window, WindowLayout,
};
use serde_json::json;

use crate::cli::Msg;
use crate::utils::version;

pub fn handle_msg(mut msg: Msg, json: bool, print_request: bool) -> anyhow::Result<()> {
    // For actions taking paths, prepend the niri CLI's working directory.
    if let Msg::Action {
        action:
            Action::Screenshot { path, .. }
            | Action::ScreenshotScreen { path, .. }
            | Action::ScreenshotWindow { path, .. },
    } = &mut msg
    {
        if let Some(path) = path {
            ensure_absolute_path(path).context("error making the path absolute")?;
        }
    }

    let request = match &msg {
        Msg::Version => Request::Version,
        Msg::Outputs => Request::Outputs,
        Msg::RenderStatus => Request::RenderStatus,
        Msg::FocusedWindow => Request::FocusedWindow,
        Msg::FocusedOutput => Request::FocusedOutput,
        Msg::PickWindow => Request::PickWindow,
        Msg::PickColor => Request::PickColor,
        Msg::Action { action } => Request::Action(action.clone()),
        Msg::Output { output, action } => Request::Output {
            output: output.clone(),
            action: action.clone(),
        },
        Msg::Workspaces => Request::Workspaces,
        Msg::Windows => Request::Windows,
        Msg::Layers => Request::Layers,
        Msg::KeyboardLayouts => Request::KeyboardLayouts,
        Msg::EventStream => Request::EventStream,
        Msg::RequestError => Request::ReturnError,
        Msg::OverviewState => Request::OverviewState,
        Msg::Casts => Request::Casts,
        Msg::RawRequest => {
            let mut buf = Vec::new();
            let mut stdin = std::io::stdin().lock();
            stdin
                .read_until(b'\n', &mut buf)
                .context("error reading from stdin")?;
            serde_json::from_slice(&buf).context("error parsing request JSON from stdin")?
        }
    };

    if print_request {
        let json_str =
            serde_json::to_string(&request).context("error formatting request as JSON")?;
        println!("{json_str}");
        return Ok(());
    }

    let is_event_stream = matches!(request, Request::EventStream);
    let mut socket = Socket::connect().context("error connecting to the niri socket")?;

    let result = socket.send(request);

    // For errors that can be caused by a version mismatch between the running niri instance and
    // the niri msg CLI, we will try to fetch and compare the versions.
    let check_compositor_version = match &result {
        Err(err) => {
            // Response JSON parsing errors.
            matches!(
                err.kind(),
                ErrorKind::InvalidData | ErrorKind::UnexpectedEof
            )
        }
        // Error returned from niri.
        Ok(Err(_)) => true,
        _ => false,
    };

    let compositor_version = if check_compositor_version && !matches!(msg, Msg::Version) {
        // Reconnect to support older niri versions with one request per connection.
        Socket::connect()
            .and_then(|mut socket| socket.send(Request::Version))
            .ok()
    } else {
        None
    };

    // Default SIGPIPE so that our prints don't panic on stdout closing.
    unsafe {
        libc::signal(libc::SIGPIPE, libc::SIG_DFL);
    }

    // Check for CLI-server version mismatch to add helpful context.
    match compositor_version {
        Some(Ok(Response::Version(compositor_version))) => {
            let cli_version = version();
            if cli_version != compositor_version {
                eprintln!("Running niri compositor has a different version from the niri CLI:");
                eprintln!("Compositor version: {compositor_version}");
                eprintln!("CLI version:        {cli_version}");
                eprintln!("Did you forget to restart niri after an update?");
                eprintln!();
            }
        }
        Some(_) => {
            eprintln!("Unable to get the running niri compositor version.");
            eprintln!("Did you forget to restart niri after an update?");
            eprintln!();
        }
        None => {
            // Communication error, or the original request was already a version request, or the
            // original request had succeeded. Don't add irrelevant context.
        }
    }

    let reply = result.context("error communicating with niri")?;
    let response = reply.map_err(|err_msg| anyhow!(err_msg).context("niri returned an error"))?;

    match msg {
        Msg::RequestError => {
            bail!("unexpected response: expected an error, got {response:?}");
        }
        Msg::Version => {
            let Response::Version(compositor_version) = response else {
                bail!("unexpected response: expected Version, got {response:?}");
            };

            let cli_version = version();

            if json {
                println!(
                    "{}",
                    json!({
                        "compositor": compositor_version,
                        "cli": cli_version,
                    })
                );
                return Ok(());
            }

            if cli_version != compositor_version {
                eprintln!("Running niri compositor has a different version from the niri CLI.");
                eprintln!("Did you forget to restart niri after an update?");
                eprintln!();
            }

            println!("Compositor version: {compositor_version}");
            println!("CLI version:        {cli_version}");
        }
        Msg::Outputs => {
            let Response::Outputs(outputs) = response else {
                bail!("unexpected response: expected Outputs, got {response:?}");
            };

            if json {
                let output =
                    serde_json::to_string(&outputs).context("error formatting response")?;
                println!("{output}");
                return Ok(());
            }

            let mut outputs = outputs
                .into_values()
                .map(|out| (OutputName::from_ipc_output(&out), out))
                .collect::<Vec<_>>();
            outputs.sort_unstable_by(|a, b| a.0.compare(&b.0));

            for (_name, output) in outputs.into_iter() {
                print_output(output)?;
                println!();
            }
        }
        Msg::RenderStatus => {
            let Response::RenderStatus(mut outputs) = response else {
                bail!("unexpected response: expected RenderStatus, got {response:?}");
            };

            outputs.sort_unstable_by(|a, b| a.name.cmp(&b.name));
            if json {
                let status =
                    serde_json::to_string(&outputs).context("error formatting response")?;
                println!("{status}");
                return Ok(());
            }

            if outputs.is_empty() {
                println!("No output rendering status is available.");
            }
            for output in outputs {
                println!("{}", format_render_status(&output));
            }
        }
        Msg::FocusedWindow => {
            let Response::FocusedWindow(window) = response else {
                bail!("unexpected response: expected FocusedWindow, got {response:?}");
            };

            if json {
                let window = serde_json::to_string(&window).context("error formatting response")?;
                println!("{window}");
                return Ok(());
            }

            if let Some(window) = window {
                print_window(&window);
            } else {
                println!("No window is focused.");
            }
        }
        Msg::Windows => {
            let Response::Windows(mut windows) = response else {
                bail!("unexpected response: expected Windows, got {response:?}");
            };

            if json {
                let windows =
                    serde_json::to_string(&windows).context("error formatting response")?;
                println!("{windows}");
                return Ok(());
            }

            windows.sort_unstable_by_key(|a| a.id);

            for window in windows {
                print_window(&window);
                println!();
            }
        }
        Msg::Layers => {
            let Response::Layers(mut layers) = response else {
                bail!("unexpected response: expected Layers, got {response:?}");
            };

            if json {
                let layers = serde_json::to_string(&layers).context("error formatting response")?;
                println!("{layers}");
                return Ok(());
            }

            layers.sort_by(|a, b| {
                Ord::cmp(&a.output, &b.output)
                    .then_with(|| Ord::cmp(&a.layer, &b.layer))
                    .then_with(|| Ord::cmp(&a.namespace, &b.namespace))
            });
            let mut iter = layers.iter().peekable();

            let print = |surface: &niri_ipc::LayerSurface| {
                println!("    Surface:");
                println!("      Namespace: \"{}\"", surface.namespace);

                let interactivity = match surface.keyboard_interactivity {
                    niri_ipc::LayerSurfaceKeyboardInteractivity::None => "none",
                    niri_ipc::LayerSurfaceKeyboardInteractivity::Exclusive => "exclusive",
                    niri_ipc::LayerSurfaceKeyboardInteractivity::OnDemand => "on-demand",
                };
                println!("      Keyboard interactivity: {interactivity}");
            };

            let print_layer = |iter: &mut Peekable<slice::Iter<niri_ipc::LayerSurface>>,
                               output: &str,
                               layer| {
                let mut empty = true;
                while let Some(surface) = iter.next_if(|s| s.output == output && s.layer == layer) {
                    empty = false;
                    println!();
                    print(surface);
                }
                if empty {
                    println!(" (empty)\n");
                } else {
                    println!();
                }
            };

            while let Some(surface) = iter.peek() {
                let output = &surface.output;
                println!("Output \"{output}\":");

                print!("  Background layer:");
                print_layer(&mut iter, output, niri_ipc::Layer::Background);

                print!("  Bottom layer:");
                print_layer(&mut iter, output, niri_ipc::Layer::Bottom);

                print!("  Top layer:");
                print_layer(&mut iter, output, niri_ipc::Layer::Top);

                print!("  Overlay layer:");
                print_layer(&mut iter, output, niri_ipc::Layer::Overlay);
            }
        }
        Msg::FocusedOutput => {
            let Response::FocusedOutput(output) = response else {
                bail!("unexpected response: expected FocusedOutput, got {response:?}");
            };

            if json {
                let output = serde_json::to_string(&output).context("error formatting response")?;
                println!("{output}");
                return Ok(());
            }

            if let Some(output) = output {
                print_output(output)?;
            } else {
                println!("No output is focused.");
            }
        }
        Msg::PickWindow => {
            let Response::PickedWindow(window) = response else {
                bail!("unexpected response: expected PickedWindow, got {response:?}");
            };

            if json {
                let window = serde_json::to_string(&window).context("error formatting response")?;
                println!("{window}");
                return Ok(());
            }

            if let Some(window) = window {
                print_window(&window);
            } else {
                println!("No window selected.");
            }
        }
        Msg::PickColor => {
            let Response::PickedColor(color) = response else {
                bail!("unexpected response: expected PickedColor, got {response:?}");
            };

            if json {
                let color = serde_json::to_string(&color).context("error formatting response")?;
                println!("{color}");
                return Ok(());
            }

            if let Some(color) = color {
                let [r, g, b] = color.rgb.map(|v| (v.clamp(0., 1.) * 255.).round() as u8);

                println!("Picked color: rgb({r}, {g}, {b})",);
                println!("Hex: #{r:02x}{g:02x}{b:02x}");
            } else {
                println!("No color was picked.");
            }
        }
        Msg::Action { .. } => {
            let Response::Handled = response else {
                bail!("unexpected response: expected Handled, got {response:?}");
            };
        }
        Msg::Output { output, .. } => {
            let Response::OutputConfigChanged(response) = response else {
                bail!("unexpected response: expected OutputConfigChanged, got {response:?}");
            };

            if json {
                let response =
                    serde_json::to_string(&response).context("error formatting response")?;
                println!("{response}");
                return Ok(());
            }

            if response == OutputConfigChanged::OutputWasMissing {
                println!("Output \"{output}\" is not connected.");
                println!("The change will apply when it is connected.");
            }
        }
        Msg::Workspaces => {
            let Response::Workspaces(mut response) = response else {
                bail!("unexpected response: expected Workspaces, got {response:?}");
            };

            if json {
                let response =
                    serde_json::to_string(&response).context("error formatting response")?;
                println!("{response}");
                return Ok(());
            }

            if response.is_empty() {
                println!("No workspaces.");
                return Ok(());
            }

            response.sort_by_key(|ws| ws.idx);
            response.sort_by(|a, b| a.output.cmp(&b.output));

            let mut current_output = if let Some(output) = response[0].output.as_deref() {
                println!("Output \"{output}\":");
                Some(output)
            } else {
                println!("No output:");
                None
            };

            for ws in &response {
                if ws.output.as_deref() != current_output {
                    let output = ws.output.as_deref().context(
                        "invalid response: workspace with no output \
                         following a workspace with an output",
                    )?;
                    current_output = Some(output);
                    println!("\nOutput \"{output}\":");
                }

                let is_active = if ws.is_active { " * " } else { "   " };
                let idx = ws.idx;
                let name = if let Some(name) = ws.name.as_deref() {
                    format!(" \"{name}\"")
                } else {
                    String::new()
                };
                println!("{is_active}{idx}{name}");
            }
        }
        Msg::KeyboardLayouts => {
            let Response::KeyboardLayouts(response) = response else {
                bail!("unexpected response: expected KeyboardLayouts, got {response:?}");
            };

            if json {
                let response =
                    serde_json::to_string(&response).context("error formatting response")?;
                println!("{response}");
                return Ok(());
            }

            let KeyboardLayouts { names, current_idx } = response;
            let current_idx = usize::from(current_idx);

            println!("Keyboard layouts:");
            for (idx, name) in names.iter().enumerate() {
                let is_active = if idx == current_idx { " * " } else { "   " };
                println!("{is_active}{idx} {name}");
            }
        }
        Msg::EventStream => {
            let Response::Handled = response else {
                bail!("unexpected response: expected Handled, got {response:?}");
            };

            if !json {
                println!("Started reading events.");
            }

            let mut read_event = socket.read_events();
            loop {
                let event = read_event().context("error reading event from niri")?;

                if json {
                    let event = serde_json::to_string(&event).context("error formatting event")?;
                    println!("{event}");
                    continue;
                }

                match event {
                    Event::WorkspacesChanged { workspaces } => {
                        println!("Workspaces changed: {workspaces:?}");
                    }
                    Event::WorkspaceUrgencyChanged { id, urgent } => {
                        println!("Workspace {id}: urgency changed to {urgent}");
                    }
                    Event::WorkspaceActivated { id, focused } => {
                        let word = if focused { "focused" } else { "activated" };
                        println!("Workspace {word}: {id}");
                    }
                    Event::WorkspaceActiveWindowChanged {
                        workspace_id,
                        active_window_id,
                    } => {
                        println!(
                            "Workspace {workspace_id}: \
                             active window changed to {active_window_id:?}"
                        );
                    }
                    Event::WindowsChanged { windows } => {
                        println!("Windows changed: {windows:?}");
                    }
                    Event::WindowOpenedOrChanged { window } => {
                        println!("Window opened or changed: {window:?}");
                    }
                    Event::WindowClosed { id } => {
                        println!("Window closed: {id}");
                    }
                    Event::WindowFocusChanged { id } => {
                        println!("Window focus changed: {id:?}");
                    }
                    Event::WindowFocusTimestampChanged {
                        id,
                        focus_timestamp,
                    } => {
                        println!("Window {id}: focus timestamp changed to {focus_timestamp:?}");
                    }
                    Event::WindowUrgencyChanged { id, urgent } => {
                        println!("Window {id}: urgency changed to {urgent}");
                    }
                    Event::WindowLayoutsChanged { changes } => {
                        println!("Window layouts changed: {changes:?}");
                    }
                    Event::KeyboardLayoutsChanged { keyboard_layouts } => {
                        println!("Keyboard layouts changed: {keyboard_layouts:?}");
                    }
                    Event::KeyboardLayoutSwitched { idx } => {
                        println!("Keyboard layout switched: {idx}");
                    }
                    Event::OverviewOpenedOrClosed { is_open: opened } => {
                        println!("Overview toggled: {opened}");
                    }
                    Event::ConfigLoaded { failed } => {
                        let status = if failed {
                            "with an error"
                        } else {
                            "successfully"
                        };
                        println!("Config loaded {status}");
                    }
                    Event::ScreenshotCaptured { path } => {
                        let description = format_screenshot_destination(path.as_deref());
                        println!("Screenshot captured: {description}");
                    }
                    Event::CastsChanged { casts } => {
                        println!("Casts changed: {casts:?}");
                    }
                    Event::CastStartedOrChanged { cast } => {
                        println!("Cast started or changed: {cast:?}");
                    }
                    Event::CastStopped { stream_id } => {
                        println!("Cast stopped: stream id {stream_id}");
                    }
                }
            }
        }
        Msg::OverviewState => {
            let Response::OverviewState(response) = response else {
                bail!("unexpected response: expected Overview, got {response:?}");
            };

            if json {
                let response =
                    serde_json::to_string(&response).context("error formatting response")?;
                println!("{response}");
                return Ok(());
            }

            let Overview { is_open } = response;
            if is_open {
                println!("Overview is open.");
            } else {
                println!("Overview is closed.");
            }
        }
        Msg::Casts => {
            let Response::Casts(mut casts) = response else {
                bail!("unexpected response: expected Casts, got {response:?}");
            };

            if json {
                let casts = serde_json::to_string(&casts).context("error formatting response")?;
                println!("{casts}");
                return Ok(());
            }

            if casts.is_empty() {
                println!("No screencasts.");
                return Ok(());
            }

            casts.sort_by_key(|c| (c.session_id, c.stream_id));
            for cast in casts {
                print_cast(&cast);
                println!();
            }
        }
        Msg::RawRequest => {
            let output = serde_json::to_string(&response).context("error formatting response")?;
            println!("{output}");

            if is_event_stream {
                let mut read_event = socket.read_events();
                loop {
                    let event = read_event().context("error reading event from niri")?;
                    let event = serde_json::to_string(&event).context("error formatting event")?;
                    println!("{event}");
                }
            }
        }
    }

    Ok(())
}

fn format_render_status(output: &OutputRenderStatus) -> String {
    use std::fmt::Write as _;

    let yes_no_unknown = |value| match value {
        Some(true) => "yes",
        Some(false) => "no",
        None => "unknown",
    };
    let mut text = String::new();
    writeln!(text, "Output {:?}:", output.name).unwrap();
    writeln!(
        text,
        "  Render node: {}",
        output.render_node.as_deref().unwrap_or("unknown")
    )
    .unwrap();
    writeln!(
        text,
        "  Scanout node: {}",
        output.scanout_node.as_deref().unwrap_or("unknown")
    )
    .unwrap();
    writeln!(
        text,
        "  Cross-GPU composition topology: {}",
        yes_no_unknown(output.cross_gpu_composition)
    )
    .unwrap();
    writeln!(
        text,
        "  VRR on last submitted frame: {}",
        yes_no_unknown(output.vrr_enabled)
    )
    .unwrap();
    writeln!(
        text,
        "  HDR enabled: {}",
        yes_no_unknown(output.hdr_enabled)
    )
    .unwrap();
    let signal_name = |signal| match signal {
        niri_ipc::OutputHdrSignal::Hdr10 => "HDR10",
        niri_ipc::OutputHdrSignal::LowLatencyDolbyVision => "LLDV (experimental)",
    };
    if let Some(signal) = output.hdr_signal {
        writeln!(text, "  Committed HDR signal: {}", signal_name(signal)).unwrap();
    }
    if let Some(details) = &output.hdr_details {
        if let Some(signal) = details.requested_signal {
            writeln!(text, "  Requested HDR signal: {}", signal_name(signal)).unwrap();
        }
        if let Some(hint) = details.content_hint {
            let hint = match hint {
                niri_ipc::HdrContent::Auto => "no override",
                niri_ipc::HdrContent::Sdr => "SDR",
                niri_ipc::HdrContent::Hdr10 => "HDR10",
                niri_ipc::HdrContent::DolbyVision => "Dolby Vision",
            };
            writeln!(
                text,
                "  Fullscreen player hint on last submitted frame: {hint}"
            )
            .unwrap();
        }
        if let Some(reason) = &details.fallback_reason {
            writeln!(text, "  HDR fallback: {reason}").unwrap();
        }
        if details.linear_blending_requested.is_some() || details.linear_blending_active.is_some() {
            writeln!(
                text,
                "  GPU linear blending requested: {}",
                yes_no_unknown(details.linear_blending_requested)
            )
            .unwrap();
            writeln!(
                text,
                "  GPU linear blending active on last submitted frame: {}",
                yes_no_unknown(details.linear_blending_active)
            )
            .unwrap();
        }
        if details.dither_requested.is_some() || details.dither_active.is_some() {
            writeln!(
                text,
                "  PQ10 dithering requested: {}, active: {}",
                yes_no_unknown(details.dither_requested),
                yes_no_unknown(details.dither_active)
            )
            .unwrap();
        }
        writeln!(
            text,
            "  Composition framebuffer format: {}",
            details.framebuffer_format
        )
        .unwrap();
        for (label, value) in [
            ("Reference", details.reference_luminance),
            ("Target peak", details.target_peak_luminance),
            ("EDID peak", details.edid_peak_luminance),
            (
                "Dolby Vision EDID peak",
                details.dolby_vision_peak_luminance,
            ),
        ] {
            if let Some(value) = value {
                writeln!(text, "  {label} luminance: {value} cd/m²").unwrap();
            }
        }
        if let Some(advertised) = details.dolby_vision_gamut_advertised {
            writeln!(
                text,
                "  Dolby Vision target gamut advertised: {}",
                yes_no_unknown(Some(advertised))
            )
            .unwrap();
        }
        if let Some(input) = &details.fullscreen_hdr_input {
            write!(
                text,
                "  Fullscreen Wayland HDR input: {} {}, reference {} cd/m²",
                input.primaries, input.transfer, input.reference_luminance
            )
            .unwrap();
            if let Some(peak) = input.peak_luminance {
                write!(text, ", peak {peak} cd/m²").unwrap();
            }
            writeln!(text).unwrap();
            writeln!(
                text,
                "  Compositor tone mapping for this input: {}",
                yes_no_unknown(Some(input.tone_mapping))
            )
            .unwrap();
        }
        let automatic = details.hdmi_link_mode == Some(niri_ipc::OutputHdmiLinkMode::Automatic);
        if automatic
            || details.hdmi_requested_format.is_some()
            || details.hdmi_requested_bpc.is_some()
        {
            write!(text, "  Committed HDMI request:").unwrap();
            if automatic {
                write!(text, " automatic").unwrap();
            } else {
                if let Some(format) = &details.hdmi_requested_format {
                    write!(text, " {format}").unwrap();
                }
                if let Some(bpc) = details.hdmi_requested_bpc {
                    write!(text, " {bpc} bpc").unwrap();
                }
            }
            writeln!(text).unwrap();
            if let Some(reason) = &details.hdmi_link_fallback_reason {
                writeln!(text, "  HDMI link fallback: {reason}").unwrap();
            }
            writeln!(
                text,
                "  Physical HDMI signal, format and bit depth: unknown"
            )
            .unwrap();
        }
    }

    if let Some(frame) = &output.last_frame {
        writeln!(text, "  Last submitted DRM frame:").unwrap();
        if let Some(mode) = frame.mode {
            let refresh = mode.refresh_rate as f64 / 1000.;
            writeln!(
                text,
                "    Committed mode: {}x{} @ {refresh:.3} Hz",
                mode.width, mode.height
            )
            .unwrap();
        }
        writeln!(
            text,
            "    Direct scanout: {}",
            yes_no_unknown(Some(frame.direct_scanout))
        )
        .unwrap();
        let mode = match frame.presentation_mode {
            Some(OutputPresentationMode::VSync) => "VSync (synchronized)",
            Some(OutputPresentationMode::Async) => "Async (tearing allowed)",
            None => "unknown",
        };
        writeln!(text, "    Submitted presentation mode: {mode}").unwrap();
        if frame.scanout_failures.is_empty() {
            writeln!(text, "    Element scanout failures: none reported").unwrap();
        } else {
            writeln!(text, "    Element scanout failures (not exhaustive):").unwrap();
            for failure in &frame.scanout_failures {
                let reason = match failure {
                    ScanoutFailureReason::FormatUnsupported => "format or modifier unsupported",
                    ScanoutFailureReason::AsyncFormatUnsupported => {
                        "format or modifier unsupported for asynchronous scanout"
                    }
                    ScanoutFailureReason::ScanoutFailed => "scanout failed",
                    ScanoutFailureReason::AsyncScanoutFailed => "asynchronous scanout failed",
                    ScanoutFailureReason::ColorTransformUnsupported => {
                        "color transform unsupported"
                    }
                };
                writeln!(text, "      {reason}").unwrap();
            }
        }
    } else {
        writeln!(
            text,
            "  Last submitted DRM frame: unknown (no submission or unavailable on this backend)"
        )
        .unwrap();
    }

    text
}

fn print_output(output: Output) -> anyhow::Result<()> {
    let Output {
        name,
        make,
        model,
        serial,
        physical_size,
        modes,
        current_mode,
        is_custom_mode,
        vrr_supported,
        vrr_enabled,
        logical,
        max_bpc,
    } = output;

    let serial = serial.as_deref().unwrap_or("Unknown");
    println!(r#"Output "{make} {model} {serial}" ({name})"#);

    let print_qualifier = |is_preferred: bool, is_current: bool, is_custom_mode: bool| {
        let mut qualifier = Vec::new();
        if is_current {
            qualifier.push("current");
            if is_custom_mode {
                qualifier.push("custom");
            };
        };

        if is_preferred {
            qualifier.push("preferred");
        };

        if qualifier.is_empty() {
            String::new()
        } else {
            format!(" ({})", qualifier.join(", "))
        }
    };

    if let Some(current) = current_mode {
        let mode = *modes
            .get(current)
            .context("invalid response: current mode does not exist")?;
        let Mode {
            width,
            height,
            refresh_rate,
            is_preferred,
        } = mode;
        let refresh = refresh_rate as f64 / 1000.;

        // This is technically the current mode, but the println below already specifies that.
        let qualifier = print_qualifier(is_preferred, false, is_custom_mode);
        println!("  Current mode: {width}x{height} @ {refresh:.3} Hz{qualifier}");
    } else {
        println!("  Disabled");
    }

    if vrr_supported {
        let enabled = if vrr_enabled { "enabled" } else { "disabled" };
        println!("  Variable refresh rate: supported, {enabled}");
    } else {
        println!("  Variable refresh rate: not supported");
    }

    if let Some((width, height)) = physical_size {
        println!("  Physical size: {width}x{height} mm");
    } else {
        println!("  Physical size: unknown");
    }

    if let Some(logical) = logical {
        let LogicalOutput {
            x,
            y,
            width,
            height,
            scale,
            transform,
        } = logical;
        println!("  Logical position: {x}, {y}");
        println!("  Logical size: {width}x{height}");
        println!("  Scale: {scale}");

        let transform = match transform {
            Transform::Normal => "normal",
            Transform::_90 => "90° counter-clockwise",
            Transform::_180 => "180°",
            Transform::_270 => "270° counter-clockwise",
            Transform::Flipped => "flipped horizontally",
            Transform::Flipped90 => "90° counter-clockwise, flipped horizontally",
            Transform::Flipped180 => "flipped vertically",
            Transform::Flipped270 => "270° counter-clockwise, flipped horizontally",
        };
        println!("  Transform: {transform}");
    }

    if let Some(max_bpc) = max_bpc {
        println!("  Max bits per channel: {max_bpc}");
    }

    println!("  Available modes:");
    for (idx, mode) in modes.into_iter().enumerate() {
        let Mode {
            width,
            height,
            refresh_rate,
            is_preferred,
        } = mode;
        let refresh = refresh_rate as f64 / 1000.;

        let is_current = Some(idx) == current_mode;
        let qualifier = print_qualifier(is_preferred, is_current, is_custom_mode);

        println!("    {width}x{height}@{refresh:.3}{qualifier}");
    }
    Ok(())
}

fn print_window(window: &Window) {
    let focused = if window.is_focused { " (focused)" } else { "" };
    let urgent = if window.is_urgent { " (urgent)" } else { "" };
    println!("Window ID {}:{focused}{urgent}", window.id);

    if let Some(title) = &window.title {
        println!("  Title: \"{title}\"");
    } else {
        println!("  Title: (unset)");
    }

    if let Some(app_id) = &window.app_id {
        println!("  App ID: \"{app_id}\"");
    } else {
        println!("  App ID: (unset)");
    }

    println!(
        "  Is floating: {}",
        if window.is_floating { "yes" } else { "no" }
    );

    println!(
        "  Is fullscreen: {}",
        if window.is_fullscreen { "yes" } else { "no" }
    );

    if window.is_minimized {
        println!("  Is minimized: yes");
    }

    if let Some(pid) = window.pid {
        println!("  PID: {pid}");
    } else {
        println!("  PID: (unknown)");
    }

    if let Some(workspace_id) = window.workspace_id {
        println!("  Workspace ID: {workspace_id}");
    } else {
        println!("  Workspace ID: (none)");
    }

    let WindowLayout {
        pos_in_scrolling_layout,
        tile_size,
        window_size,
        tile_pos_in_workspace_view,
        window_offset_in_tile,
    } = window.layout;

    println!("  Layout:");
    println!(
        "    Tile size: {} x {}",
        fmt_rounded(tile_size.0),
        fmt_rounded(tile_size.1)
    );

    if let Some(pos) = pos_in_scrolling_layout {
        println!("    Scrolling position: column {}, tile {}", pos.0, pos.1);
    }

    if let Some(pos) = tile_pos_in_workspace_view {
        println!(
            "    Workspace-view position: {}, {}",
            fmt_rounded(pos.0),
            fmt_rounded(pos.1)
        );
    }

    println!("    Window size: {} x {}", window_size.0, window_size.1);
    println!(
        "    Window offset in tile: {} x {}",
        fmt_rounded(window_offset_in_tile.0),
        fmt_rounded(window_offset_in_tile.1)
    );
}

fn print_cast(cast: &Cast) {
    let active = if cast.is_active { "" } else { " (inactive)" };
    println!("Cast stream ID {}:{active}", cast.stream_id);
    println!("  Session ID: {}", cast.session_id);

    let kind = match cast.kind {
        CastKind::PipeWire => "PipeWire",
        CastKind::WlrScreencopy => "wlr-screencopy",
        CastKind::ExtImageCopyCapture => "ext-image-copy-capture",
    };
    println!("  Kind: {kind}");

    match &cast.target {
        CastTarget::Nothing {} => {
            println!("  Target: nothing (cleared)");
        }
        CastTarget::Output { name } => {
            println!("  Target: output \"{name}\"");
        }
        CastTarget::Window { id } => {
            println!("  Target: window {id}");
        }
    }

    if cast.is_dynamic_target {
        println!("  Dynamic cast target");
    }

    if let Some(pid) = cast.pid {
        println!("  PID: {pid}");
    }

    if let Some(node_id) = cast.pw_node_id {
        println!("  PipeWire node ID: {node_id}");
    }
}

fn format_screenshot_destination(path: Option<&str>) -> String {
    // A path can also come from an HDR screenshot, which leaves the clipboard untouched.
    match path {
        Some(path) => format!("saved to {path}"),
        None => String::from("copied to clipboard"),
    }
}

fn fmt_rounded(x: f64) -> String {
    let r = x.round();
    if (r - x).abs() <= 0.005 {
        format!("{r}")
    } else {
        format!("{x:.2}")
    }
}

fn ensure_absolute_path(path: &mut String) -> anyhow::Result<()> {
    let p = Path::new(path);
    if p.is_relative() {
        let mut cwd = env::current_dir().context("error getting current working directory")?;
        cwd.push(p);
        match cwd.into_os_string().into_string() {
            Ok(absolute) => *path = absolute,
            Err(cwd) => bail!("couldn't convert absolute path to string: {cwd:?}"),
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use insta::assert_snapshot;

    use super::*;

    #[test]
    fn saved_screenshot_does_not_imply_a_clipboard_copy() {
        assert_eq!(
            format_screenshot_destination(Some("/tmp/screen.png")),
            "saved to /tmp/screen.png"
        );
        assert_eq!(format_screenshot_destination(None), "copied to clipboard");
    }

    #[test]
    fn render_status_reports_committed_hdr_signal() {
        let mut status = OutputRenderStatus {
            name: "HDMI-A-1".to_owned(),
            render_node: None,
            scanout_node: None,
            cross_gpu_composition: None,
            vrr_enabled: None,
            hdr_enabled: Some(true),
            hdr_signal: Some(niri_ipc::OutputHdrSignal::LowLatencyDolbyVision),
            hdr_details: None,
            last_frame: None,
        };
        assert!(format_render_status(&status).contains("Committed HDR signal: LLDV (experimental)"));
        status.hdr_signal = Some(niri_ipc::OutputHdrSignal::Hdr10);
        assert!(format_render_status(&status).contains("Committed HDR signal: HDR10"));
        assert!(!format_render_status(&status).contains("LLDV"));
    }

    #[test]
    fn render_status_hdr_details_text() {
        let mut status = OutputRenderStatus {
            name: "HDMI-A-1".to_owned(),
            render_node: None,
            scanout_node: None,
            cross_gpu_composition: None,
            vrr_enabled: None,
            hdr_enabled: Some(true),
            hdr_signal: Some(niri_ipc::OutputHdrSignal::LowLatencyDolbyVision),
            hdr_details: Some(niri_ipc::OutputHdrDetails {
                requested_signal: Some(niri_ipc::OutputHdrSignal::LowLatencyDolbyVision),
                content_hint: Some(niri_ipc::HdrContent::DolbyVision),
                linear_blending_requested: Some(true),
                linear_blending_active: Some(false),
                dither_requested: Some(true),
                dither_active: Some(false),
                framebuffer_format: "Xrgb2101010".to_owned(),
                reference_luminance: Some(203),
                target_peak_luminance: Some(1000),
                edid_peak_luminance: Some(800),
                dolby_vision_peak_luminance: Some(1200),
                dolby_vision_gamut_advertised: Some(true),
                fullscreen_hdr_input: Some(niri_ipc::FullscreenHdrInput {
                    transfer: "PQ".to_owned(),
                    primaries: "BT.2020".to_owned(),
                    reference_luminance: 203,
                    peak_luminance: Some(1000),
                    tone_mapping: false,
                }),
                hdmi_link_mode: Some(niri_ipc::OutputHdmiLinkMode::Explicit),
                hdmi_link_fallback_reason: None,
                hdmi_requested_bpc: Some(12),
                hdmi_requested_format: Some("RGB 4:4:4".to_owned()),
                fallback_reason: None,
            }),
            last_frame: Some(niri_ipc::OutputFrameStatus {
                mode: None,
                direct_scanout: false,
                presentation_mode: Some(OutputPresentationMode::VSync),
                scanout_failures: vec![],
            }),
        };
        let explicit = format_render_status(&status);
        assert_snapshot!(explicit, @r#"
        Output "HDMI-A-1":
          Render node: unknown
          Scanout node: unknown
          Cross-GPU composition topology: unknown
          VRR on last submitted frame: unknown
          HDR enabled: yes
          Committed HDR signal: LLDV (experimental)
          Requested HDR signal: LLDV (experimental)
          Fullscreen player hint on last submitted frame: Dolby Vision
          GPU linear blending requested: yes
          GPU linear blending active on last submitted frame: no
          PQ10 dithering requested: yes, active: no
          Composition framebuffer format: Xrgb2101010
          Reference luminance: 203 cd/m²
          Target peak luminance: 1000 cd/m²
          EDID peak luminance: 800 cd/m²
          Dolby Vision EDID peak luminance: 1200 cd/m²
          Dolby Vision target gamut advertised: yes
          Fullscreen Wayland HDR input: BT.2020 PQ, reference 203 cd/m², peak 1000 cd/m²
          Compositor tone mapping for this input: no
          Committed HDMI request: RGB 4:4:4 12 bpc
          Physical HDMI signal, format and bit depth: unknown
          Last submitted DRM frame:
            Direct scanout: no
            Submitted presentation mode: VSync (synchronized)
            Element scanout failures: none reported
        "#);

        status.hdr_details.as_mut().unwrap().hdmi_link_mode = None;
        assert_eq!(format_render_status(&status), explicit);
    }

    #[test]
    fn render_status_automatic_hdmi_requires_reported_mode() {
        let mut status: OutputRenderStatus = serde_json::from_value(json!({
            "name": "HDMI-A-1",
            "hdr_signal": "ll-dv",
            "hdr_details": { "framebuffer_format": "Xrgb2101010" }
        }))
        .unwrap();
        assert!(!format_render_status(&status).contains("HDMI request"));

        status.hdr_details.as_mut().unwrap().hdmi_link_mode =
            Some(niri_ipc::OutputHdmiLinkMode::Automatic);
        let text = format_render_status(&status);
        assert!(text.contains("  Committed HDMI request: automatic\n"));
        assert!(text.contains("  Physical HDMI signal, format and bit depth: unknown\n"));
        assert!(!text.contains("HDMI link fallback"));
        status
            .hdr_details
            .as_mut()
            .unwrap()
            .hdmi_link_fallback_reason =
            Some("RGB 4:4:4 12 bpc failed during DRM color test".into());
        let text = format_render_status(&status);
        assert!(text.contains("HDMI link fallback: RGB 4:4:4 12 bpc failed during DRM color test"));
        assert!(!text.contains("HDR fallback"));
    }

    #[test]
    fn render_status_hdr_request_before_submission() {
        let status: OutputRenderStatus = serde_json::from_value(json!({
            "name": "HDMI-A-1",
            "hdr_details": {
                "requested_signal": "ll-dv",
                "linear_blending_requested": true,
                "framebuffer_format": "Xrgb2101010"
            }
        }))
        .unwrap();
        assert_snapshot!(format_render_status(&status), @r#"
        Output "HDMI-A-1":
          Render node: unknown
          Scanout node: unknown
          Cross-GPU composition topology: unknown
          VRR on last submitted frame: unknown
          HDR enabled: unknown
          Requested HDR signal: LLDV (experimental)
          GPU linear blending requested: yes
          GPU linear blending active on last submitted frame: unknown
          Composition framebuffer format: Xrgb2101010
          Last submitted DRM frame: unknown (no submission or unavailable on this backend)
        "#);
    }

    #[test]
    fn render_status_legacy_hdr_details_only_report_explicit_fallback() {
        let mut status: OutputRenderStatus = serde_json::from_value(json!({
            "name": "HDMI-A-1",
            "hdr_enabled": true,
            "hdr_signal": "hdr10",
            "hdr_details": {
                "requested_signal": "ll-dv",
                "framebuffer_format": "Xrgb2101010"
            }
        }))
        .unwrap();
        let text = format_render_status(&status);
        assert!(text.contains("Committed HDR signal: HDR10"));
        assert!(text.contains("Requested HDR signal: LLDV (experimental)"));
        assert!(!text.contains("HDR fallback"));
        assert!(!text.contains("linear blending"));
        assert!(!text.contains("HDMI request"));

        status.hdr_details.as_mut().unwrap().fallback_reason = Some("Driver rejected LLDV".into());
        assert!(format_render_status(&status).contains("HDR fallback: Driver rejected LLDV"));
    }

    #[test]
    fn render_status_unknown_text() {
        let status = OutputRenderStatus {
            name: "winit".to_owned(),
            render_node: None,
            scanout_node: None,
            cross_gpu_composition: None,
            vrr_enabled: None,
            hdr_enabled: None,
            hdr_signal: None,
            hdr_details: None,
            last_frame: None,
        };
        assert_snapshot!(format_render_status(&status), @r#"
        Output "winit":
          Render node: unknown
          Scanout node: unknown
          Cross-GPU composition topology: unknown
          VRR on last submitted frame: unknown
          HDR enabled: unknown
          Last submitted DRM frame: unknown (no submission or unavailable on this backend)
        "#);
    }

    #[test]
    fn render_status_legacy_frame_without_mode() {
        let status: OutputRenderStatus = serde_json::from_value(json!({
            "name": "DP-1",
            "last_frame": {
                "direct_scanout": true,
                "presentation_mode": "VSync",
                "scanout_failures": []
            }
        }))
        .unwrap();
        let text = format_render_status(&status);
        assert!(!text.contains("Committed mode:"));
        assert!(text.contains("Submitted presentation mode: VSync (synchronized)"));
    }

    #[test]
    fn render_status_submitted_frame_text() {
        let status = OutputRenderStatus {
            name: "DP-1".to_owned(),
            render_node: Some("/dev/dri/renderD128".to_owned()),
            scanout_node: Some("/dev/dri/card1".to_owned()),
            cross_gpu_composition: Some(true),
            vrr_enabled: Some(true),
            hdr_enabled: Some(false),
            hdr_signal: None,
            hdr_details: None,
            last_frame: Some(niri_ipc::OutputFrameStatus {
                mode: Some(Mode {
                    width: 3840,
                    height: 2160,
                    refresh_rate: 119_880,
                    is_preferred: false,
                }),
                direct_scanout: false,
                presentation_mode: Some(OutputPresentationMode::Async),
                scanout_failures: vec![ScanoutFailureReason::ColorTransformUnsupported],
            }),
        };
        assert_snapshot!(format_render_status(&status), @r#"
        Output "DP-1":
          Render node: /dev/dri/renderD128
          Scanout node: /dev/dri/card1
          Cross-GPU composition topology: yes
          VRR on last submitted frame: yes
          HDR enabled: no
          Last submitted DRM frame:
            Committed mode: 3840x2160 @ 119.880 Hz
            Direct scanout: no
            Submitted presentation mode: Async (tearing allowed)
            Element scanout failures (not exhaustive):
              color transform unsupported
        "#);
    }

    #[test]
    fn test_fmt_rounded() {
        assert_snapshot!(fmt_rounded(1.9), @"1.90");
        assert_snapshot!(fmt_rounded(1.994), @"1.99");
        assert_snapshot!(fmt_rounded(1.996), @"2");
        assert_snapshot!(fmt_rounded(2.0), @"2");
        assert_snapshot!(fmt_rounded(2.004), @"2");
        assert_snapshot!(fmt_rounded(2.006), @"2.01");
        assert_snapshot!(fmt_rounded(2.1), @"2.10");
    }
}
