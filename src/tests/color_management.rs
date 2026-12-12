//! Reproduction/regression tests for the color-management protocol handlers. These drive the same
//! requests that real clients (wayland-info, mpv gpu-next) send. Because niri builds smithay with
//! `use_system_lib`, a panic in a server dispatch handler unwinds across the C libwayland frame and
//! aborts the process — so any handler panic shows up here as a failing test.

use niri_config::output::{Hdr, HdrMode, HdrSignal};
use niri_config::{Config, FloatOrInt, Output};
use smithay::reexports::wayland_protocols::wp::color_management::v1::client::wp_color_manager_v1::{
    Primaries, RenderIntent, TransferFunction,
};
use smithay::reexports::wayland_protocols_wlr::layer_shell::v1::client::zwlr_layer_shell_v1::Layer;
use smithay::wayland::color::management::ImageDescription;
use wayland_client::protocol::wl_surface::WlSurface;

use super::client::ClientId;
use super::*;
use crate::backend::{FrameColor, OutputColorState, OutputHdrCaps};

/// A fixture whose config opts an output into HDR. The `wp_color_manager_v1` global is always
/// advertised regardless; the `hdr` node only affects the descriptions niri hands out.
fn fixture_with_hdr() -> Fixture {
    let mut config = Config::default();
    config.outputs.0.push(Output {
        name: "headless-1".to_owned(),
        hdr: Some(Hdr::default()),
        ..Default::default()
    });
    Fixture::with_config(config)
}

#[test]
fn global_is_advertised_and_bound() {
    let mut f = fixture_with_hdr();
    f.add_output(1, (1920, 1080));

    let id = f.add_client();
    f.double_roundtrip(id);

    assert!(
        f.client(id).state.color_manager.is_some(),
        "wp_color_manager_v1 was not advertised/bound"
    );
    let supported = &f.client(id).state.supported_tf;
    assert!(supported.contains(&TransferFunction::St2084Pq));
    assert!(supported.contains(&TransferFunction::ExtLinear));
    assert!(supported.contains(&TransferFunction::Hlg));
}

#[test]
fn global_advertised_without_hdr_config() {
    // The global is advertised even with a default config (no `hdr` on any output): clients that
    // probe color management once at startup must be able to bind it so they can react when HDR
    // is enabled on an output later at runtime.
    let mut f = Fixture::new();
    f.add_output(1, (1920, 1080));

    let id = f.add_client();
    f.double_roundtrip(id);

    assert!(
        f.client(id).state.color_manager.is_some(),
        "wp_color_manager_v1 must be advertised even without an HDR-enabled output"
    );
}

#[test]
fn probe_output_image_description_like_wayland_info() {
    let mut f = fixture_with_hdr();
    f.add_output(1, (1920, 1080));

    let id = f.add_client();
    f.double_roundtrip(id);

    // get_output -> get_image_description -> get_information, as wayland-info does.
    f.client(id).probe_output_color_management();
    f.double_roundtrip(id);
}

#[test]
fn create_parametric_hdr_description_like_mpv() {
    let mut f = fixture_with_hdr();
    f.add_output(1, (1920, 1080));

    let id = f.add_client();
    let window = f.client(id).create_window();
    let surface = window.surface.clone();
    window.commit();
    f.roundtrip(id);

    // create_parametric_creator -> set BT.2020 + PQ + mastering metadata -> create -> attach to the
    // surface, as mpv --vo=gpu-next does for HDR content.
    f.client(id).create_and_attach_hdr_description(
        &surface,
        TransferFunction::St2084Pq,
        Primaries::Bt2020,
        RenderIntent::Perceptual,
    );
    f.double_roundtrip(id);
}

fn fixture_with_hdr_mode_on() -> Fixture {
    fixture_with_hdr_mode(HdrMode::On)
}

/// Simulate an HDR-capable monitor on the TTY backend.
fn fixture_with_hdr_mode(mode: HdrMode) -> Fixture {
    let mut f = fixture_with_hdr();
    f.niri().config.borrow_mut().outputs.0[0]
        .hdr
        .as_mut()
        .unwrap()
        .mode = mode;
    f.add_output(1, (1920, 1080));

    // The headless backend doesn't probe HDR capabilities; inject them like the TTY backend would.
    f.niri_output(1)
        .user_data()
        .insert_if_missing(|| OutputHdrCaps {
            supported: true,
            max_luminance: 800,
            min_luminance: 100,
            max_frame_avg_luminance: 600,
        });
    f
}

#[test]
fn feedback_preferred_defaults_to_srgb() {
    let mut f = fixture_with_hdr();
    f.add_output(1, (1920, 1080));

    let id = f.add_client();
    let window = f.client(id).create_window();
    let surface = window.surface.clone();
    window.commit();
    f.roundtrip(id);

    f.client(id).probe_surface_preferred(&surface);
    f.double_roundtrip(id);

    let client = f.client(id);
    assert_eq!(client.state.info_tf, Some(TransferFunction::Srgb));
    assert_eq!(client.state.info_primaries, Some(Primaries::Srgb));
}

#[test]
fn feedback_preferred_is_pq_with_mode_on() {
    for signal in [HdrSignal::Hdr10, HdrSignal::LowLatencyDolbyVision] {
        let mut f = fixture_with_hdr_mode_on();
        f.niri().config.borrow_mut().outputs.0[0]
            .hdr
            .as_mut()
            .unwrap()
            .signal = signal;

        let id = f.add_client();
        let window = f.client(id).create_window();
        let surface = window.surface.clone();
        window.commit();
        f.double_roundtrip(id);
        assert!(!f.client(id).window(&surface).configures_received.is_empty());

        // SDL may choose the swapchain format before it attaches its first buffer.
        f.client(id).probe_surface_preferred(&surface);
        f.double_roundtrip(id);
        assert_eq!(f.client(id).state.info_tf, Some(TransferFunction::St2084Pq));
        assert_eq!(f.client(id).state.info_primaries, Some(Primaries::Bt2020));

        let window = f.client(id).window(&surface);
        window.attach_new_buffer();
        window.ack_last_and_commit();
        f.double_roundtrip(id);
        f.client(id).requery_preferred();
        f.double_roundtrip(id);
        let client = f.client(id);
        assert_eq!(client.state.info_tf, Some(TransferFunction::St2084Pq));
        assert_eq!(client.state.info_primaries, Some(Primaries::Bt2020));
    }
}

#[test]
fn initial_preference_uses_the_configured_output() {
    let mut f = fixture_with_hdr_mode_on();
    f.add_output(2, (1280, 720));
    let id = f.add_client();
    f.double_roundtrip(id);

    for (target, other, tf) in [
        ("headless-1", 2, TransferFunction::St2084Pq),
        ("headless-2", 1, TransferFunction::Srgb),
    ] {
        f.niri_focus_output(other);
        let output = f.client(id).output(target);
        let window = f.client(id).create_window();
        let surface = window.surface.clone();
        window.set_fullscreen(Some(&output));
        window.commit();
        f.double_roundtrip(id);

        f.client(id).probe_surface_preferred(&surface);
        f.double_roundtrip(id);
        assert_eq!(f.client(id).state.info_tf, Some(tf), "{target}");
    }
}

#[test]
fn initial_configure_notifies_dialog_on_parent_output() {
    let mut f = fixture_with_hdr_mode_on();
    f.add_output(2, (1280, 720));
    f.niri_focus_output(1);
    let id = f.add_client();
    let parent = fullscreen_window(&mut f, id);
    let parent = f.client(id).window(&parent).xdg_toplevel.clone();
    f.niri_focus_output(2);

    let dialog = f.client(id).create_window();
    dialog.set_parent(Some(&parent));
    let surface = dialog.surface.clone();
    f.client(id).probe_surface_preferred(&surface);
    f.double_roundtrip(id);
    assert_eq!(f.client(id).state.info_tf, Some(TransferFunction::Srgb));
    let before = f.client(id).state.preferred_changed.len();
    surface.commit();
    f.double_roundtrip(id);
    assert_eq!(f.client(id).state.preferred_changed.len(), before + 1);
    f.client(id).requery_preferred();
    f.double_roundtrip(id);
    assert_eq!(f.client(id).state.info_tf, Some(TransferFunction::St2084Pq));
}

#[test]
fn initial_preference_in_auto_waits_for_active_fullscreen() {
    let mut f = fixture_with_hdr_mode(HdrMode::Auto);
    let id = f.add_client();
    let previous = fullscreen_window(&mut f, id);
    let window = f.client(id).create_window();
    let surface = window.surface.clone();
    window.set_fullscreen(None);
    window.commit();
    f.double_roundtrip(id);

    // A different window already has the fullscreen preference on this output.
    f.client(id).probe_surface_preferred(&surface);
    f.double_roundtrip(id);
    assert_eq!(f.client(id).state.info_tf, Some(TransferFunction::Srgb));

    // Niri avoids stealing focus from a fullscreen window. Unmap it before mapping ours.
    previous.attach(None, 0, 0);
    previous.commit();
    f.double_roundtrip(id);
    let window = f.client(id).window(&surface);
    window.attach_new_buffer();
    window.ack_last_and_commit();
    f.double_roundtrip(id);
    f.client(id).requery_preferred();
    f.double_roundtrip(id);
    assert_eq!(f.client(id).state.info_tf, Some(TransferFunction::St2084Pq));
}

#[test]
fn output_description_tracks_committed_state_independently_of_hdr_preference() {
    for signal in [HdrSignal::Hdr10, HdrSignal::LowLatencyDolbyVision] {
        let mut f = fixture_with_hdr_mode_on();
        f.niri().config.borrow_mut().outputs.0[0]
            .hdr
            .as_mut()
            .unwrap()
            .signal = signal;
        let output = f.niri_output(1);
        OutputColorState::set_committed(&output, ImageDescription::SRGB);

        let id = f.add_client();
        let surface = fullscreen_window(&mut f, id);

        // Constructing an HDR frame description does not publish it. This models a
        // rejected/queued HDR transition while the last committed output remains SDR.
        let hdr_frame = f.niri().output_description_for_blend(&output, true);
        f.client(id).probe_output_color_management();
        f.double_roundtrip(id);
        assert_eq!(f.client(id).state.info_tf, Some(TransferFunction::Srgb));
        assert_eq!(f.client(id).state.info_primaries, Some(Primaries::Srgb));

        // Preference remains PQ so an HDR-capable client can request HDR content even
        // before a successful output commit. It must not follow the SDR fallback.
        f.client(id).probe_surface_preferred(&surface);
        f.double_roundtrip(id);
        assert_eq!(f.client(id).state.info_tf, Some(TransferFunction::St2084Pq));
        assert_eq!(f.client(id).state.info_primaries, Some(Primaries::Bt2020));

        // The backend publishes only after a real commit succeeds. HDR10 and LLDV
        // retain the same PQ/BT.2020 description on the color-management protocol.
        OutputColorState::set_committed(&output, hdr_frame);
        f.client(id).probe_output_color_management();
        f.double_roundtrip(id);
        assert_eq!(f.client(id).state.info_tf, Some(TransferFunction::St2084Pq));
        assert_eq!(f.client(id).state.info_primaries, Some(Primaries::Bt2020));
        assert_eq!(f.client(id).state.info_luminances, Some((0, 10_000, 203)));
        assert_eq!(f.client(id).state.info_target_luminance, Some((100, 800)));

        // Removing HDR from the config requests SDR, but a failed disabling commit
        // must keep reporting the previously accepted HDR description.
        f.niri().config.borrow_mut().outputs.0[0].hdr = None;
        let sdr_frame = f.niri().output_description_for_blend(&output, false);
        assert_eq!(sdr_frame, ImageDescription::SRGB);
        f.client(id).probe_output_color_management();
        f.double_roundtrip(id);
        assert_eq!(f.client(id).state.info_tf, Some(TransferFunction::St2084Pq));
        assert_eq!(f.client(id).state.info_luminances, Some((0, 10_000, 203)));
        assert_eq!(f.client(id).state.info_target_luminance, Some((100, 800)));
        f.client(id).requery_preferred();
        f.double_roundtrip(id);
        assert_eq!(f.client(id).state.info_tf, Some(TransferFunction::Srgb));

        OutputColorState::set_committed(&output, sdr_frame);
        f.client(id).probe_output_color_management();
        f.double_roundtrip(id);
        assert_eq!(f.client(id).state.info_tf, Some(TransferFunction::Srgb));
        assert_eq!(f.client(id).state.info_primaries, Some(Primaries::Srgb));
    }
}

#[test]
fn refreshed_sink_capabilities_do_not_relabel_a_committed_frame() {
    let mut f = fixture_with_hdr_mode_on();
    let output = f.niri_output(1);
    let original = f.niri().output_description_for_blend(&output, true);
    OutputColorState::set_committed(&output, original);
    let mut caps = OutputHdrCaps::get(&output).unwrap();
    assert_eq!(caps.max_luminance, 800);
    caps.max_luminance = 550;
    caps.set(&output);
    let updated = f.niri().output_description_for_blend(&output, true);
    assert_eq!(updated.mastering_luminance, Some((100, 550)));
    assert_eq!(f.niri().output_blend_description(&output), original);
    OutputColorState::set_committed(&output, updated);
    assert_eq!(f.niri().output_blend_description(&output), updated);
    OutputHdrCaps::default().set(&output);
    assert!(!OutputHdrCaps::get(&output).unwrap().supported);
    assert_eq!(f.niri().output_blend_description(&output), updated);
}

#[test]
fn auto_hdr_preference_can_engage_while_committed_output_is_sdr() {
    let mut f = fixture_with_hdr_mode(HdrMode::Auto);
    let output = f.niri_output(1);
    OutputColorState::set_committed(&output, ImageDescription::SRGB);

    let id = f.add_client();
    let surface = fullscreen_window(&mut f, id);
    f.client(id).probe_output_color_management();
    f.double_roundtrip(id);
    assert_eq!(f.client(id).state.info_tf, Some(TransferFunction::Srgb));

    f.client(id).probe_surface_preferred(&surface);
    f.double_roundtrip(id);
    assert_eq!(f.client(id).state.info_tf, Some(TransferFunction::St2084Pq));
    assert_eq!(f.client(id).state.info_primaries, Some(Primaries::Bt2020));
}

/// Model the TTY frame data before it is queued. The staged signal can be a
/// fallback, while the peak override comes from the config used to render it.
fn hdr_frame(f: &mut Fixture, signal: HdrSignal, target: (u16, u16, u16)) -> FrameColor {
    let output = f.niri_output(1);
    let niri = f.niri();
    let config = niri.config.borrow();
    let hdr = config.outputs.0[0].hdr.as_ref().unwrap();
    FrameColor {
        description: niri.output_description_for_frame(&output, true, Some(target)),
        signal: Some(signal),
        peak_override: hdr.peak_luminance.map(|v| v.0),
        linear_blending: false,
    }
}

#[test]
fn player_hint_needs_an_opted_in_fullscreen_pq_surface() {
    use niri_ipc::HdrContent;

    for mode in [HdrMode::Auto, HdrMode::On] {
        let mut f = fixture_with_hdr_mode(mode);
        let hdr = Hdr {
            mode,
            signal: HdrSignal::Auto,
            ..Default::default()
        };
        f.niri().config.borrow_mut().outputs.0[0].hdr = Some(hdr.clone());
        let output = f.niri_output(1);
        let id = f.add_client();
        let surface = fullscreen_window(&mut f, id);
        let window_id = f
            .niri()
            .layout
            .monitor_for_output(&output)
            .unwrap()
            .active_window()
            .unwrap()
            .id()
            .get();
        let hint = |f: &mut Fixture, content| {
            f.niri_state().do_action(
                niri_config::Action::SetWindowHdrContent {
                    id: window_id,
                    content,
                },
                false,
            );
        };
        hint(&mut f, HdrContent::DolbyVision);
        let source = f.niri().output_hdr_source(&output, &hdr);
        assert_eq!(source.hint, Some(HdrContent::Auto));
        assert!(source.surface.is_none());

        let child = f.client(id).create_committed_subsurface(&surface);
        f.roundtrip(id);
        f.client(id).create_and_attach_hdr_description(
            &child,
            TransferFunction::St2084Pq,
            Primaries::Bt2020,
            RenderIntent::Perceptual,
        );
        f.roundtrip(id);
        child.commit();
        surface.commit();
        f.double_roundtrip(id);
        let source = f.niri().output_hdr_source(&output, &hdr);
        assert_eq!(source.hint, Some(HdrContent::DolbyVision));
        assert!(source.surface.is_some());
        let mut dv = hdr_frame(&mut f, HdrSignal::LowLatencyDolbyVision, (6, 578, 315));
        let primaries = crate::render_helpers::linear::tests::dv_target();
        dv.description.mastering_primaries = Some(primaries);
        OutputColorState::set_committed_frame(&output, dv);
        f.client(id).probe_surface_preferred(&surface);
        f.double_roundtrip(id);
        assert_eq!(f.client(id).state.info_target_primaries, Some(primaries));
        assert_eq!(f.client(id).state.info_target_luminance, Some((6, 578)));

        for content in [HdrContent::Hdr10, HdrContent::Auto, HdrContent::Sdr] {
            hint(&mut f, content);
            let source = f.niri().output_hdr_source(&output, &hdr);
            assert_eq!(source.hint, Some(content));
            let stay_sdr = content == HdrContent::Sdr && mode == HdrMode::Auto;
            assert_eq!(source.surface.is_none(), stay_sdr);
            f.client(id).requery_preferred();
            f.double_roundtrip(id);
            assert_eq!(
                f.client(id).state.info_tf,
                Some(if stay_sdr {
                    TransferFunction::Srgb
                } else {
                    TransferFunction::St2084Pq
                })
            );
            assert_ne!(f.client(id).state.info_target_primaries, Some(primaries));
        }
        for signal in [HdrSignal::Hdr10, HdrSignal::LowLatencyDolbyVision] {
            let fixed = Hdr {
                signal,
                ..hdr.clone()
            };
            let source = f.niri().output_hdr_source(&output, &fixed);
            assert_eq!(source.hint, None);
            assert!(source.surface.is_some());
        }
        hint(&mut f, HdrContent::DolbyVision);
        let window = f.client(id).window(&surface);
        window.unset_fullscreen();
        window.commit();
        f.double_roundtrip(id);
        f.client(id).window(&surface).ack_last_and_commit();
        f.double_roundtrip(id);
        let source = f.niri().output_hdr_source(&output, &hdr);
        assert!(source.surface.is_none());
        assert_eq!(source.hint, Some(HdrContent::Auto));
    }
}

#[test]
fn preferred_target_follows_committed_dolby_vision_and_hdr10_fallback() {
    for mode in [HdrMode::On, HdrMode::Auto] {
        let mut f = fixture_with_hdr_mode(mode);
        f.niri().config.borrow_mut().outputs.0[0]
            .hdr
            .as_mut()
            .unwrap()
            .signal = HdrSignal::LowLatencyDolbyVision;
        let output = f.niri_output(1);
        OutputColorState::set_committed(&output, ImageDescription::SRGB);
        let id = f.add_client();
        let root = fullscreen_window(&mut f, id);
        let child = f.client(id).create_committed_subsurface(&root);
        let dv = hdr_frame(&mut f, HdrSignal::LowLatencyDolbyVision, (25, 1200, 700));
        f.client(id).probe_surface_preferred(&child);
        f.double_roundtrip(id);
        assert_eq!(f.client(id).state.info_target_luminance, Some((100, 800)));

        let before = f.client(id).state.preferred_changed.len();
        OutputColorState::set_committed_frame(&output, dv);
        f.double_roundtrip(id);
        assert_eq!(f.client(id).state.preferred_changed.len(), before + 1);
        f.client(id).requery_preferred();
        f.double_roundtrip(id);
        let state = &f.client(id).state;
        assert_eq!(state.info_luminances, Some((0, 10_000, 203)));
        assert_eq!(state.info_target_luminance, Some((25, 1200)));
        assert_eq!(state.info_target_max_cll, Some(1200));
        assert_eq!(state.info_target_max_fall, Some(700));

        // A staged fallback must not leak into the preferred or output description.
        let hdr10 = hdr_frame(&mut f, HdrSignal::Hdr10, (100, 800, 600));
        f.client(id).requery_preferred();
        f.double_roundtrip(id);
        assert_eq!(f.client(id).state.info_target_luminance, Some((25, 1200)));
        f.client(id).probe_output_color_management();
        f.double_roundtrip(id);
        assert_eq!(f.client(id).state.info_target_luminance, Some((25, 1200)));
        OutputColorState::set_committed_frame(&output, hdr10);
        f.client(id).probe_output_color_management();
        f.double_roundtrip(id);
        assert_eq!(f.client(id).state.info_target_luminance, Some((100, 800)));
        assert_eq!(f.client(id).state.preferred_changed.len(), before + 2);
        f.client(id).requery_preferred();
        f.double_roundtrip(id);
        assert_eq!(f.client(id).state.info_target_luminance, Some((100, 800)));
    }
}

#[test]
fn ll_dv_gamut_follows_committed_frames_at_the_same_peak() {
    use smithay::wayland::color::management::{Chromaticities, Primaries as ServerPrimaries};

    let mut f = fixture_with_hdr_mode_on();
    let signal = HdrSignal::LowLatencyDolbyVision;
    f.niri().config.borrow_mut().outputs.0[0].hdr = Some(Hdr {
        mode: HdrMode::On,
        signal,
        linear_blending: false,
        ..Default::default()
    });
    let output = f.niri_output(1);
    let id = f.add_client();
    let surface = fullscreen_window(&mut f, id);
    let bt2020 = Chromaticities::from_named(ServerPrimaries::Bt2020);
    let target = crate::render_helpers::linear::tests::dv_target();
    let no_target = hdr_frame(&mut f, signal, (100, 800, 600));
    let mut fast = no_target;
    fast.description.mastering_primaries = Some(target);
    let linear = FrameColor {
        linear_blending: true,
        ..fast
    };
    // Keep a stale DV target on the HDR10 fallback to exercise the publication gate.
    let fallback = FrameColor {
        signal: Some(HdrSignal::Hdr10),
        ..linear
    };
    OutputColorState::set_committed(&output, ImageDescription::SRGB);
    f.client(id).probe_surface_preferred(&surface);
    f.double_roundtrip(id);
    assert_eq!(f.client(id).state.info_target_primaries, Some(bt2020));
    // Switching blend space alone changes neither the display target nor the preference.
    for (frame, expected, changes) in [
        (fast, target, 1),
        (linear, target, 0),
        (fallback, bt2020, 1),
        (linear, target, 1),
        (fast, target, 0),
        (no_target, bt2020, 1),
    ] {
        let before = f.client(id).state.preferred_changed.len();
        OutputColorState::set_committed_frame(&output, frame);
        f.client(id).probe_output_color_management();
        f.double_roundtrip(id);
        assert_eq!(f.client(id).state.info_tf, Some(TransferFunction::St2084Pq));
        assert_eq!(f.client(id).state.info_primaries, Some(Primaries::Bt2020));
        assert_eq!(f.client(id).state.info_target_primaries, Some(expected));
        assert_eq!(f.client(id).state.preferred_changed.len(), before + changes);
        f.client(id).requery_preferred();
        f.double_roundtrip(id);
        assert_eq!(f.client(id).state.info_tf, Some(TransferFunction::St2084Pq));
        assert_eq!(f.client(id).state.info_primaries, Some(Primaries::Bt2020));
        assert_eq!(f.client(id).state.info_target_primaries, Some(expected));
    }
}

#[test]
fn stale_commit_does_not_mask_preference_changes() {
    let mut f = fixture_with_hdr_mode_on();
    let output = f.niri_output(1);
    let mut hdr = Hdr {
        mode: HdrMode::On,
        signal: HdrSignal::LowLatencyDolbyVision,
        ..Default::default()
    };
    f.niri().config.borrow_mut().outputs.0[0].hdr = Some(hdr.clone());
    let dv = hdr_frame(&mut f, hdr.signal, (25, 1200, 700));
    OutputColorState::set_committed_frame(&output, dv);
    let id = f.add_client();
    let surface = fullscreen_window(&mut f, id);
    f.client(id).probe_surface_preferred(&surface);
    f.double_roundtrip(id);
    assert_eq!(f.client(id).state.info_target_luminance, Some((25, 1200)));

    hdr.reference_luminance = Some(FloatOrInt(240.));
    f.niri().config.borrow_mut().outputs.0[0].hdr = Some(hdr.clone());
    f.client(id).requery_preferred();
    f.double_roundtrip(id);
    assert_eq!(f.client(id).state.info_luminances, Some((0, 10_000, 240)));
    assert_eq!(f.client(id).state.info_target_luminance, Some((25, 1200)));

    // The next frame was prepared before the peak change but only commits afterwards.
    let queued = hdr_frame(&mut f, hdr.signal, (25, 1200, 700));
    hdr.peak_luminance = Some(FloatOrInt(450.));
    f.niri().config.borrow_mut().outputs.0[0].hdr = Some(hdr.clone());
    f.client(id).requery_preferred();
    f.double_roundtrip(id);
    assert_eq!(f.client(id).state.info_target_luminance, Some((100, 450)));
    assert_eq!(f.client(id).state.info_target_max_fall, Some(450));
    OutputColorState::set_committed_frame(&output, queued);
    f.double_roundtrip(id);
    f.client(id).requery_preferred();
    f.double_roundtrip(id);
    assert_eq!(f.client(id).state.info_target_luminance, Some((100, 450)));

    hdr.peak_luminance = None;
    hdr.signal = HdrSignal::Hdr10;
    f.niri().config.borrow_mut().outputs.0[0].hdr = Some(hdr);
    f.client(id).requery_preferred();
    f.double_roundtrip(id);
    assert_eq!(f.client(id).state.info_target_luminance, Some((100, 800)));
    assert_eq!(
        f.niri().output_blend_description(&output),
        queued.description
    );
}

#[test]
fn delayed_commit_keeps_its_target_settings_across_a_new_frame() {
    use smithay::wayland::color::management::{Chromaticities, Primaries as ServerPrimaries};

    let bt2020 = Chromaticities::from_named(ServerPrimaries::Bt2020);
    let dv_target = crate::render_helpers::linear::tests::dv_target();
    for signal in [
        HdrSignal::Hdr10,
        HdrSignal::Auto,
        HdrSignal::LowLatencyDolbyVision,
    ] {
        let mut f = fixture_with_hdr_mode_on();
        let output = f.niri_output(1);
        OutputColorState::set_committed(&output, ImageDescription::SRGB);
        let mut hdr = Hdr {
            mode: HdrMode::On,
            signal: HdrSignal::LowLatencyDolbyVision,
            ..Default::default()
        };
        f.niri().config.borrow_mut().outputs.0[0].hdr = Some(hdr.clone());
        let id = f.add_client();
        let surface = fullscreen_window(&mut f, id);
        let mut queued = hdr_frame(&mut f, hdr.signal, (25, 1200, 600));
        queued.description.mastering_primaries = Some(dv_target);

        // Reload either the signal or the peak, then prepare another frame before
        // the queued DV frame passes its real commit.
        hdr.signal = signal;
        let (target, preferred) = match signal {
            HdrSignal::Hdr10 | HdrSignal::Auto => ((100, 800, 600), (100, 800)),
            HdrSignal::LowLatencyDolbyVision => {
                hdr.peak_luminance = Some(FloatOrInt(450.));
                ((25, 450, 450), (100, 450))
            }
        };
        f.niri().config.borrow_mut().outputs.0[0].hdr = Some(hdr);
        let next = hdr_frame(
            &mut f,
            signal.for_content(niri_ipc::HdrContent::Auto),
            target,
        );
        OutputColorState::set_committed_frame(&output, queued);
        f.client(id).probe_output_color_management();
        f.double_roundtrip(id);
        assert_eq!(f.client(id).state.info_target_luminance, Some((25, 1200)));
        assert_eq!(f.client(id).state.info_target_primaries, Some(dv_target));
        f.client(id).probe_surface_preferred(&surface);
        f.double_roundtrip(id);
        assert_eq!(f.client(id).state.info_target_primaries, Some(bt2020));
        assert_eq!(f.client(id).state.info_target_luminance, Some(preferred));
        assert_eq!(f.client(id).state.info_target_max_cll, Some(preferred.1));
        assert_eq!(
            f.client(id).state.info_target_max_fall,
            Some(preferred.1.min(600))
        );

        OutputColorState::set_committed_frame(&output, next);
        f.client(id).requery_preferred();
        f.double_roundtrip(id);
        assert_eq!(
            f.client(id).state.info_target_luminance,
            next.description.mastering_luminance
        );
    }
}

#[test]
fn identical_frame_description_only_updates_preference_on_commit() {
    let mut f = fixture_with_hdr_mode_on();
    let output = f.niri_output(1);
    let mut hdr = Hdr {
        mode: HdrMode::On,
        signal: HdrSignal::LowLatencyDolbyVision,
        ..Default::default()
    };
    f.niri().config.borrow_mut().outputs.0[0].hdr = Some(hdr.clone());
    let target = (25, 450, 450);
    let dv = hdr_frame(&mut f, hdr.signal, target);
    OutputColorState::set_committed_frame(&output, dv);
    let id = f.add_client();
    let surface = fullscreen_window(&mut f, id);
    f.client(id).probe_surface_preferred(&surface);
    f.double_roundtrip(id);
    assert_eq!(f.client(id).state.info_target_luminance, Some((25, 450)));

    // The override happens to equal the native DV peak. A rejected frame must
    // not make the previously committed frame appear to use the new settings.
    hdr.peak_luminance = Some(FloatOrInt(450.));
    f.niri().config.borrow_mut().outputs.0[0].hdr = Some(hdr);
    f.double_roundtrip(id);
    let before = f.client(id).state.preferred_changed.len();
    let next = hdr_frame(&mut f, HdrSignal::LowLatencyDolbyVision, target);
    assert_eq!(dv.description, next.description);
    f.client(id).requery_preferred();
    f.double_roundtrip(id);
    assert_eq!(f.client(id).state.info_target_luminance, Some((100, 450)));
    assert_eq!(f.client(id).state.preferred_changed.len(), before);
    assert_eq!(f.niri().output_blend_description(&output), dv.description);

    OutputColorState::set_committed_frame(&output, next);
    f.double_roundtrip(id);
    assert_eq!(f.client(id).state.preferred_changed.len(), before + 1);
    f.client(id).requery_preferred();
    f.double_roundtrip(id);
    assert_eq!(f.client(id).state.info_target_luminance, Some((25, 450)));
}

#[test]
fn preferred_rebroadcast_on_runtime_hdr_toggle() {
    let mut f = fixture_with_hdr_mode_on();
    let id = f.add_client();
    let window = f.client(id).create_window();
    let surface = window.surface.clone();
    window.commit();
    f.roundtrip(id);
    let window = f.client(id).window(&surface);
    window.attach_new_buffer();
    window.ack_last_and_commit();
    f.double_roundtrip(id);

    check_preferred_toggle(&mut f, id, &surface);
}

#[test]
fn subsurface_preferred_changed_on_window_and_layer() {
    for layer in [false, true] {
        let mut f = fixture_with_hdr_mode_on();
        let id = f.add_client();
        let root = if layer {
            let layer = f.client(id).create_layer(None, Layer::Top, "test");
            let root = layer.surface.clone();
            layer.layer_surface.set_size(100, 100);
            layer.commit();
            f.double_roundtrip(id);
            let layer = f.client(id).layer(&root);
            layer.attach_new_buffer();
            layer.set_size(100, 100);
            layer.ack_last_and_commit();
            root
        } else {
            fullscreen_window(&mut f, id)
        };
        let child = f.client(id).create_committed_subsurface(&root);
        let grandchild = f.client(id).create_committed_subsurface(&child);
        root.commit();
        f.double_roundtrip(id);
        // Only the grandchild has a feedback object.
        check_preferred_toggle(&mut f, id, &grandchild);
    }
}

fn check_preferred_toggle(f: &mut Fixture, id: ClientId, surface: &WlSurface) {
    f.niri().config.borrow_mut().outputs.0[0].hdr = None;
    f.double_roundtrip(id);
    f.client(id).probe_surface_preferred(surface);
    f.double_roundtrip(id);
    assert_eq!(f.client(id).state.info_tf, Some(TransferFunction::Srgb));

    // Enable HDR at runtime; the feedback surface must hear about it.
    let notified = f.client(id).state.preferred_changed.len();
    f.niri().config.borrow_mut().outputs.0[0].hdr = Some(Hdr {
        mode: HdrMode::On,
        ..Default::default()
    });
    f.double_roundtrip(id);
    assert_eq!(f.client(id).state.preferred_changed.len(), notified + 1);
    f.client(id).requery_preferred();
    f.double_roundtrip(id);
    assert_eq!(f.client(id).state.info_tf, Some(TransferFunction::St2084Pq));
    assert_eq!(f.client(id).state.info_primaries, Some(Primaries::Bt2020));

    // And disable it again.
    let notified = f.client(id).state.preferred_changed.len();
    f.niri().config.borrow_mut().outputs.0[0].hdr = None;
    f.double_roundtrip(id);
    assert_eq!(f.client(id).state.preferred_changed.len(), notified + 1);
    f.client(id).requery_preferred();
    f.double_roundtrip(id);
    assert_eq!(f.client(id).state.info_tf, Some(TransferFunction::Srgb));
    assert_eq!(f.client(id).state.info_primaries, Some(Primaries::Srgb));
}

#[test]
fn preferred_identities_are_stable() {
    let mut f = fixture_with_hdr_mode_on();

    let id = f.add_client();
    let window = f.client(id).create_window();
    let surface = window.surface.clone();
    window.commit();
    f.roundtrip(id);
    let window = f.client(id).window(&surface);
    window.attach_new_buffer();
    window.ack_last_and_commit();
    f.double_roundtrip(id);

    f.client(id).probe_surface_preferred(&surface);
    f.double_roundtrip(id);
    f.client(id).requery_preferred();
    f.double_roundtrip(id);

    let identities = &f.client(id).state.ready_identities;
    assert!(
        identities.len() >= 2,
        "expected two ready events, got {identities:?}"
    );
    let last_two = &identities[identities.len() - 2..];
    assert_eq!(
        last_two[0], last_two[1],
        "the same preferred description must keep the same identity"
    );
}

#[test]
fn hdr_description_on_subsurface_engages() {
    // winewayland (Proton) attaches the HDR image description to a Vulkan *subsurface* of the
    // toplevel, not the toplevel surface itself. Engagement must search the surface tree.
    let mut f = fixture_with_hdr_mode(HdrMode::Auto);
    let id = f.add_client();
    let surface = fullscreen_window(&mut f, id);

    // Vulkan-style subsurface carrying the HDR description.
    let subsurface = f.client(id).create_committed_subsurface(&surface);
    f.roundtrip(id);
    f.client(id).create_and_attach_hdr_description(
        &subsurface,
        TransferFunction::St2084Pq,
        Primaries::Bt2020,
        RenderIntent::Perceptual,
    );
    f.roundtrip(id);
    // The description is double-buffered; commit the subsurface and sync via the parent.
    subsurface.commit();
    surface.commit();
    f.double_roundtrip(id);

    let output = f.niri_output(1);
    assert!(f.niri().output_hdr_image_description(&output).is_some());
    assert_ne!(
        f.niri().output_blend_description(&output),
        ImageDescription::SRGB
    );

    // Detaching a buffer leaves the committed description in place.
    subsurface.attach(None, 0, 0);
    subsurface.commit();
    surface.commit();
    f.double_roundtrip(id);
    assert_eq!(f.niri().output_hdr_image_description(&output), None);
    assert_eq!(
        f.niri().output_blend_description(&output),
        ImageDescription::SRGB
    );
}

#[test]
fn topmost_mapped_hdr_description_supplies_metadata() {
    let mut f = fixture_with_hdr_mode(HdrMode::Auto);
    let id = f.add_client();
    let root = fullscreen_window(&mut f, id);
    f.client(id).create_and_attach_scrgb_description(&root);
    let child = f.client(id).create_committed_subsurface(&root);
    f.client(id).create_and_attach_bt2100_description(&child);
    child.commit();
    root.commit();
    f.double_roundtrip(id);
    let output = f.niri_output(1);
    assert!(
        f.niri()
            .output_hdr_image_description(&output)
            .unwrap()
            .windows_bt2100
    );

    child.attach(None, 0, 0);
    child.commit();
    root.commit();
    f.double_roundtrip(id);
    assert!(
        f.niri()
            .output_hdr_image_description(&output)
            .unwrap()
            .windows_scrgb
    );
}

#[test]
fn auto_ignores_hdr_descendants_of_an_unmapped_subsurface() {
    let mut f = fixture_with_hdr_mode(HdrMode::Auto);
    let id = f.add_client();
    let root = fullscreen_window(&mut f, id);
    let parent = f.client(id).create_committed_subsurface(&root);
    let child = f.client(id).create_committed_subsurface(&parent);
    f.client(id).create_and_attach_scrgb_description(&child);
    child.commit();
    parent.commit();
    root.commit();
    f.double_roundtrip(id);
    let output = f.niri_output(1);
    assert!(f.niri().output_hdr_image_description(&output).is_some());

    parent.attach(None, 0, 0);
    parent.commit();
    root.commit();
    f.double_roundtrip(id);
    assert_eq!(f.niri().output_hdr_image_description(&output), None);

    // The child keeps its buffer and becomes visible when its parent remaps.
    f.client(id).attach_subsurface_buffer(&parent);
    parent.commit();
    root.commit();
    f.double_roundtrip(id);
    assert!(f.niri().output_hdr_image_description(&output).is_some());
}

#[test]
fn auto_hdr_uses_transfer_function_instead_of_gamut() {
    for (tf, primaries, hdr) in [
        (TransferFunction::Gamma22, Primaries::Bt2020, false),
        (TransferFunction::ExtLinear, Primaries::Srgb, true),
        (TransferFunction::St2084Pq, Primaries::Srgb, true),
        (TransferFunction::Hlg, Primaries::Srgb, true),
    ] {
        let mut f = fixture_with_hdr_mode(HdrMode::Auto);
        let id = f.add_client();
        let surface = fullscreen_window(&mut f, id);
        f.client(id).create_and_attach_hdr_description(
            &surface,
            tf,
            primaries,
            RenderIntent::Perceptual,
        );
        surface.commit();
        f.double_roundtrip(id);
        let output = f.niri_output(1);
        assert_eq!(
            f.niri().output_hdr_image_description(&output).is_some(),
            hdr,
            "{tf:?}"
        );
        f.client(id).probe_output_color_management();
        f.double_roundtrip(id);
        let expected = if hdr {
            TransferFunction::St2084Pq
        } else {
            TransferFunction::Srgb
        };
        assert_eq!(f.client(id).state.info_tf, Some(expected), "{tf:?}");
    }
}

/// Sets up a fullscreen window with a committed buffer and returns its surface, the shared
/// preamble of the engagement tests.
fn fullscreen_window(f: &mut Fixture, id: ClientId) -> WlSurface {
    let window = f.client(id).create_window();
    let surface = window.surface.clone();
    window.commit();
    f.roundtrip(id);
    let window = f.client(id).window(&surface);
    window.attach_new_buffer();
    window.set_fullscreen(None);
    window.ack_last_and_commit();
    f.double_roundtrip(id);
    let window = f.client(id).window(&surface);
    window.ack_last_and_commit();
    f.double_roundtrip(id);
    surface
}

#[test]
fn hlg_engages_auto_hdr_with_pq_output() {
    for signal in [HdrSignal::Hdr10, HdrSignal::LowLatencyDolbyVision] {
        let mut f = fixture_with_hdr_mode(HdrMode::Auto);
        f.niri().config.borrow_mut().outputs.0[0]
            .hdr
            .as_mut()
            .unwrap()
            .signal = signal;
        let id = f.add_client();
        let surface = fullscreen_window(&mut f, id);
        let output = f.niri_output(1);
        let ready = f.client(id).state.ready_identities.len();
        // No mastering metadata or explicit luminances. The HLG reference display
        // still gives the compositor a known peak for tone mapping.
        f.client(id).create_and_attach_custom_primaries_description(
            &surface,
            TransferFunction::Hlg,
            [
                (708_000, 292_000),
                (170_000, 797_000),
                (131_000, 46_000),
                (312_700, 329_000),
            ],
            RenderIntent::Perceptual,
        );
        f.double_roundtrip(id);
        assert!(f.client(id).state.ready_identities.len() > ready);
        assert_eq!(f.niri().output_hdr_image_description(&output), None);
        surface.commit();
        f.double_roundtrip(id);
        let desc = f.niri().output_hdr_image_description(&output).unwrap();
        assert_eq!(
            desc.transfer,
            smithay::wayland::color::management::TransferFunction::Hlg
        );
        assert_eq!(desc.luminances_or_default(), (50, 1000, 203));
        f.client(id).probe_output_color_management();
        f.double_roundtrip(id);
        let state = &f.client(id).state;
        assert_eq!(state.info_tf, Some(TransferFunction::St2084Pq));
        assert_eq!(state.info_primaries, Some(Primaries::Bt2020));
        assert_eq!(state.info_luminances, Some((0, 10_000, 203)));
    }
}

#[test]
fn windows_scrgb_engages_hdr() {
    // winewayland in scRGB mode uses create_windows_scrgb rather than a parametric
    // description; it must become ready, attach, and engage HDR like PQ content.
    let mut f = fixture_with_hdr_mode_on();

    let id = f.add_client();
    let surface = fullscreen_window(&mut f, id);

    let ready_before = f.client(id).state.ready_identities.len();
    f.client(id).create_and_attach_scrgb_description(&surface);
    f.roundtrip(id);
    // The description is double-buffered surface state.
    f.client(id).window(&surface).surface.commit();
    f.double_roundtrip(id);

    let ready = &f.client(id).state.ready_identities;
    assert!(
        ready.len() > ready_before,
        "the scRGB image description must deliver ready, got {ready:?}"
    );

    let output = f.niri_output(1);
    let desc = f.niri().output_hdr_image_description(&output);
    assert!(
        desc.is_some_and(|d| d.windows_scrgb),
        "a fullscreen scRGB description must engage HDR with the flag intact, got {desc:?}"
    );
}

#[test]
fn windows_bt2100_engages_hdr() {
    // winewayland maps VK_COLOR_SPACE_HDR10_ST2084_EXT swapchains through the v3
    // create_windows_bt2100 request; the description must become ready, attach, and engage
    // HDR like other PQ content.
    let mut f = fixture_with_hdr_mode_on();

    let id = f.add_client();
    let surface = fullscreen_window(&mut f, id);

    let ready_before = f.client(id).state.ready_identities.len();
    f.client(id).create_and_attach_bt2100_description(&surface);
    f.roundtrip(id);
    f.client(id).window(&surface).surface.commit();
    f.double_roundtrip(id);

    let ready = &f.client(id).state.ready_identities;
    assert!(
        ready.len() > ready_before,
        "the BT.2100 image description must deliver ready, got {ready:?}"
    );

    let output = f.niri_output(1);
    let desc = f.niri().output_hdr_image_description(&output);
    assert!(
        desc.is_some_and(|d| d.windows_bt2100),
        "a fullscreen BT.2100 description must engage HDR with the flag intact, got {desc:?}"
    );
}

#[test]
fn output_description_luminances_satisfy_wine_hdr_check() {
    // winewayland only reports an HDR display to Windows when the output image description's
    // max target luminance exceeds its reference white — both read from the info events. Probe
    // the output like the wine driver does and evaluate its exact condition.
    let mut f = fixture_with_hdr_mode_on();

    let id = f.add_client();
    f.double_roundtrip(id);

    f.client(id).probe_output_color_management();
    f.double_roundtrip(id);

    let client = f.client(id);
    let (min_lum, max_lum, reference_lum) = client
        .state
        .info_luminances
        .expect("the luminances info event must be sent");
    let (min_target_lum, max_target_lum) = client
        .state
        .info_target_luminance
        .expect("the target_luminance info event must be sent");
    assert_eq!((min_lum, max_lum, reference_lum), (0, 10_000, 203));
    assert_eq!((min_target_lum, max_target_lum), (100, 800));
    assert_eq!(client.state.info_target_max_cll, Some(800));
    assert_eq!(client.state.info_target_max_fall, Some(600));
    assert!(
        max_target_lum > reference_lum,
        "wine's HDR display detection requires max target luminance > reference white"
    );
}

#[test]
fn pq_volume_with_missing_edid_or_overridden_peak() {
    let mut f = fixture_with_hdr();
    f.add_output(1, (1920, 1080));
    let output = f.niri_output(1);
    output.user_data().insert_if_missing(|| OutputHdrCaps {
        supported: true,
        ..Default::default()
    });
    f.niri().config.borrow_mut().outputs.0[0].hdr = Some(Hdr {
        mode: HdrMode::On,
        reference_luminance: Some(FloatOrInt(0.)),
        ..Default::default()
    });
    let id = f.add_client();
    f.double_roundtrip(id);
    f.client(id).probe_output_color_management();
    f.double_roundtrip(id);
    let (min, max, reference) = f.client(id).state.info_luminances.unwrap();
    assert_eq!((min, max), (0, 10_000));
    assert!((1..=max).contains(&reference));
    assert_eq!(f.client(id).state.info_target_luminance, Some((0, 500)));

    f.niri().config.borrow_mut().outputs.0[0].hdr = Some(Hdr {
        mode: HdrMode::On,
        reference_luminance: Some(FloatOrInt(240.)),
        peak_luminance: Some(FloatOrInt(650.)),
        ..Default::default()
    });
    f.client(id).probe_output_color_management();
    f.double_roundtrip(id);
    assert_eq!(f.client(id).state.info_luminances, Some((0, 10_000, 240)));
    assert_eq!(f.client(id).state.info_target_luminance, Some((0, 650)));
}

#[test]
fn frame_target_takes_precedence_over_peak_override() {
    let mut f = fixture_with_hdr_mode_on();
    let output = f.niri_output(1);
    f.niri().config.borrow_mut().outputs.0[0].hdr = Some(Hdr {
        mode: HdrMode::On,
        reference_luminance: Some(FloatOrInt(220.)),
        peak_luminance: Some(FloatOrInt(400.)),
        ..Default::default()
    });
    let niri = f.niri();
    let configured = niri.output_description_for_blend(&output, true);
    assert_eq!(configured.mastering_luminance, Some((100, 400)));
    assert_eq!(configured.max_fall, Some(400));
    let target = Some((32, 1200, 700));
    let frame = niri.output_description_for_frame(&output, true, target);
    assert_eq!(frame.luminances, Some((0, 10_000, 220)));
    assert_eq!(frame.mastering_luminance, Some((32, 1200)));
    assert_eq!(frame.max_cll, Some(1200));
    assert_eq!(frame.max_fall, Some(700));
    assert_eq!(
        niri.output_description_for_frame(&output, false, target),
        ImageDescription::SRGB
    );
    assert_eq!(niri.output_blend_description(&output), configured);

    // A description alone says nothing about which signal or peak setting
    // produced it. Publish it as-is without overriding the configured preference.
    OutputColorState::set_committed(&output, frame);
    assert_eq!(niri.output_blend_description(&output), frame);
    let id = f.add_client();
    let surface = fullscreen_window(&mut f, id);
    f.client(id).probe_surface_preferred(&surface);
    f.double_roundtrip(id);
    assert_eq!(f.client(id).state.info_target_luminance, Some((100, 400)));
    assert_eq!(f.client(id).state.info_target_max_cll, Some(400));
    assert_eq!(f.client(id).state.info_target_max_fall, Some(400));
}

#[test]
fn extended_target_volume_roundtrip() {
    use smithay::wayland::color::management::{Chromaticities, Primaries as ServerPrimaries};

    // A target color volume (BT.2020 mastering primaries) exceeding the container primaries
    // (sRGB) requires the advertised extended_target_volume feature; without it, smithay
    // fails the description gracefully and set_image_description would raise a protocol
    // error. The mastering primaries must round-trip into the engaged description, where the
    // TTY backend forwards them as ST 2086 metadata.
    let mut f = fixture_with_hdr_mode_on();

    let id = f.add_client();
    let surface = fullscreen_window(&mut f, id);

    f.client(id)
        .create_and_attach_hdr_description_with_target_volume(
            &surface,
            TransferFunction::St2084Pq,
            Primaries::Srgb,
            RenderIntent::Perceptual,
        );
    f.roundtrip(id);
    f.client(id).window(&surface).surface.commit();
    f.double_roundtrip(id);

    let output = f.niri_output(1);
    let desc = f
        .niri()
        .output_hdr_image_description(&output)
        .expect("PQ description must engage HDR");
    assert_eq!(
        desc.mastering_primaries,
        Some(Chromaticities::from_named(ServerPrimaries::Bt2020)),
        "client mastering display primaries must be preserved"
    );
    assert_eq!(desc.primaries.named, Some(ServerPrimaries::Srgb));
}

#[test]
fn custom_primaries_description() {
    use smithay::wayland::color::management::Chromaticities;

    // A set_primaries client provides raw chromaticity coordinates instead of a named set;
    // the description must be created (the feature is advertised) and the raw values must be
    // visible server-side, with no named primaries attached.
    let mut f = fixture_with_hdr_mode_on();

    let id = f.add_client();
    let surface = fullscreen_window(&mut f, id);

    // Display P3 coordinates, in protocol wire units (xy * 1e6).
    let p3 = [
        (680_000, 320_000),
        (265_000, 690_000),
        (150_000, 60_000),
        (312_700, 329_000),
    ];
    f.client(id).create_and_attach_custom_primaries_description(
        &surface,
        TransferFunction::St2084Pq,
        p3,
        RenderIntent::Perceptual,
    );
    f.roundtrip(id);
    f.client(id).window(&surface).surface.commit();
    f.double_roundtrip(id);

    let output = f.niri_output(1);
    let desc = f
        .niri()
        .output_hdr_image_description(&output)
        .expect("PQ description must engage HDR");
    assert_eq!(desc.primaries.named, None);
    assert_eq!(
        desc.primaries.values,
        Some(Chromaticities {
            red: p3[0],
            green: p3[1],
            blue: p3[2],
            white: p3[3],
        })
    );
}
