//! Connector and sink capabilities, separate from the last committed frame.

use std::ops::RangeInclusive;
use std::time::Duration;

use smithay::backend::allocator::Fourcc;
use smithay::backend::drm::{Colorspace, DrmDevice, DrmNode, DrmSurface};
use smithay::reexports::calloop::timer::{TimeoutAction, Timer};
use smithay::reexports::drm::control::connector;
use smithay_drm_extras::display_info::DolbyVisionCapabilities;

use super::{
    get_edid_data, ll_dv_output_bpc, target_primaries, EdidHdrInfo, Niri, OutputDevice,
    OutputHdrCaps, TtyOutputState,
};

#[derive(Clone, Default, PartialEq)]
struct SinkName {
    make: Option<String>,
    model: Option<String>,
    serial: Option<String>,
}

#[derive(Clone, Default, PartialEq)]
pub(super) struct ConnectorHdrCaps {
    name: SinkName,
    // Manufacturer, product and serial from a checksummed base block. Never log the serial.
    sink_id: Option<[u8; 8]>,
    /// An HF-EEODB reader may return only the base-advertised prefix after wake.
    legacy_prefix: Option<Box<[u8]>>,
    pub(super) edid: EdidHdrInfo,
    pub(super) dolby_vision: Option<DolbyVisionCapabilities>,
    pub(super) supports_bt2020: bool,
    pub(super) supports_hdr_metadata: bool,
    pub(super) vsif: bool,
    pub(super) max_bpc_range: Option<RangeInclusive<u32>>,
}

impl ConnectorHdrCaps {
    fn from_edid(data: &[u8], previous: Option<&Self>) -> Option<Self> {
        if let Some(old) = previous.filter(|old| old.legacy_prefix.as_deref() == Some(data)) {
            // Recheck the driver properties, but keep the targets from the complete EDID.
            return Some(Self {
                sink_id: old.sink_id,
                name: old.name.clone(),
                legacy_prefix: old.legacy_prefix.clone(),
                edid: old.edid,
                dolby_vision: old.dolby_vision,
                ..Self::default()
            });
        }
        let sink_id = data.get(..128).and_then(|base| {
            (base.starts_with(&[0, 255, 255, 255, 255, 255, 255, 0])
                && base.iter().fold(0u8, |sum, b| sum.wrapping_add(*b)) == 0)
                .then(|| base[8..16].try_into().unwrap())
        });
        let mut caps = Self {
            sink_id,
            ..Self::default()
        };
        let info = DolbyVisionCapabilities::is_valid_edid(data)
            .then(|| libdisplay_info::info::Info::parse_edid(data).ok())
            .flatten();
        if let Some(info) = info {
            if data.len() > 256 && data[126] == 1 {
                // The validator requires a complete, well-positioned override in this case.
                caps.legacy_prefix = Some(data[..256].into());
            }
            caps.name = SinkName {
                make: info.make(),
                model: info.model(),
                serial: info.serial(),
            };
            caps.edid = EdidHdrInfo::from_edid(&info);
            caps.dolby_vision = DolbyVisionCapabilities::from_edid(data);
        } else if previous.is_some_and(|old| sink_id.is_none() || old.sink_id == sink_id) {
            // A transient missing or truncated blob on wake isn't evidence of SDR.
            // A different known sink must never inherit the previous one's target.
            return None;
        }
        Some(caps)
    }

    pub(super) fn probe(
        device: &DrmDevice,
        surface: &DrmSurface,
        connector: &connector::Info,
        previous: Option<&Self>,
    ) -> Option<Self> {
        let handle = connector.handle();
        let data = get_edid_data(device, handle).unwrap_or_default();
        let mut caps = Self::from_edid(&data, previous)?;
        let spaces = surface.supported_colorspaces(handle);
        let metadata = surface.hdr_metadata_supported(handle);
        let vsif = surface.hdmi_vsif_supported(handle);
        let range = surface.max_bpc_range(handle);
        // Missing properties have valid negative results. An I/O error is inconclusive.
        if previous.is_some_and(|old| old.sink_id == caps.sink_id)
            && (spaces.is_err() || metadata.is_err() || vsif.is_err() || range.is_err())
        {
            return None;
        }
        caps.supports_bt2020 = spaces.is_ok_and(|cs| cs.contains(&Colorspace::Bt2020Rgb));
        caps.supports_hdr_metadata = metadata.unwrap_or(false);
        caps.vsif = vsif.unwrap_or(false) && connector.interface() == connector::Interface::HDMIA;
        caps.max_bpc_range = range.unwrap_or_default();
        Some(caps)
    }

    fn replacement_name(&self, old: &Self, connector: &str) -> Option<super::OutputName> {
        // Some displays only have a serial in a text descriptor. A new identity must
        // go through normal config matching even if modes and HDR properties agree.
        if self.sink_id.is_none() || (self.sink_id == old.sink_id && self.name == old.name) {
            return None;
        }
        Some(super::OutputName {
            connector: connector.into(),
            make: self.name.make.clone(),
            model: self.name.model.clone(),
            serial: self.name.serial.clone(),
        })
    }

    pub(super) fn supported(&self) -> bool {
        self.supports_bt2020 && self.supports_hdr_metadata && self.edid.pq
    }

    pub(super) fn output_caps(&self) -> OutputHdrCaps {
        OutputHdrCaps {
            supported: self.supported(),
            max_luminance: self.edid.max_luminance,
            min_luminance: self.edid.min_luminance,
            max_frame_avg_luminance: self.edid.max_frame_avg_luminance,
        }
    }

    pub(super) fn ll_dv_bpc(&self, format: Fourcc) -> Option<u32> {
        ll_dv_output_bpc(
            self.supported() && self.vsif,
            format,
            self.dolby_vision,
            &self.max_bpc_range,
        )
    }
}

fn disabled_replacement(data: &[u8], known: &super::CrtcInfo) -> Option<super::OutputName> {
    let caps = ConnectorHdrCaps::from_edid(data, None)?;
    if caps.name == SinkName::default() {
        return None;
    }
    let name = caps.replacement_name(&ConnectorHdrCaps::default(), &known.name.connector)?;
    (name.format_make_model_serial_or_connector() != known.reported_name).then_some(name)
}

impl OutputDevice {
    /// A mode-list change is not required for a sink to advertise a different HDR target.
    /// Read properties on the live surface, without creating a second owner of its CRTC.
    pub(super) fn refresh_hdr_caps(&mut self, niri: &mut Niri, node: DrmNode) -> bool {
        if !self.drm.is_active() || !niri.monitors_active {
            return false;
        }
        let mut reconfigure = false;
        // A monitor rule can leave a connected CRTC without a surface. Recheck its
        // identity too, or a replacement can inherit the previous monitor's off rule.
        for (connector, crtc) in self.drm_scanner.crtcs() {
            if connector.state() != connector::State::Connected
                || self.surfaces.contains_key(&crtc)
                || self
                    .non_desktop_connectors
                    .contains(&(connector.handle(), crtc))
            {
                continue;
            }
            let Some(known) = self.known_crtcs.get_mut(&crtc) else {
                continue;
            };
            let Ok(data) = get_edid_data(&self.drm, connector.handle()) else {
                continue;
            };
            if let Some(name) = disabled_replacement(&data, known) {
                known.replacement_name = Some(name);
                reconfigure = true;
            }
        }
        for (&crtc, surface) in &mut self.surfaces {
            let Some(known) = self.known_crtcs.get_mut(&crtc) else {
                continue;
            };
            reconfigure |= known.replacement_name.is_some();
            let Some(connector) = self.drm_scanner.connectors().get(&surface.connector) else {
                continue;
            };
            if connector.state() != connector::State::Connected {
                continue;
            }
            let Some(caps) = ConnectorHdrCaps::probe(
                &self.drm,
                surface.compositor.surface(),
                connector,
                Some(&surface.caps),
            ) else {
                continue;
            };
            if caps == surface.caps {
                continue;
            }
            let Some(output) = niri
                .output_state
                .keys()
                .find(|output| {
                    output
                        .user_data()
                        .get::<TtyOutputState>()
                        .is_some_and(|s| s.node == node && s.crtc == crtc)
                })
                .cloned()
            else {
                continue;
            };
            if let Some(name) = caps.replacement_name(&surface.caps, &surface.name.connector) {
                known.replacement_name = Some(name);
                reconfigure = true;
            }
            reconfigure |= caps.supported() != surface.caps.supported();
            caps.output_caps().set(&output);
            surface.ll_dv_bpc = caps.ll_dv_bpc(surface.compositor.format());
            surface.ll_dv_primaries = caps
                .dolby_vision
                .and_then(|dv| target_primaries(dv.primaries));
            surface.caps = caps;
            surface.color_retries.reset();
            surface.hdr_vsif_recovery.config_changed();
            surface.vrr_failure = None;
            surface.was_locked = None;
            surface.submission_retry.arm();
            surface.last_blend = None;
            // Don't reuse the previous sink's automatic HDR10 metadata or publish its
            // submitted frame as evidence for the new target. Keep queued pixels intact.
            surface.last_frame_status = None;
            debug!(connector = surface.name.connector, hdr = surface.caps.supported(), ll_dv_bpc = ?surface.ll_dv_bpc, "updated connector color capabilities");
            niri.queue_redraw(&output);
        }
        reconfigure
    }

    pub(super) fn schedule_hdr_probe(&mut self, niri: &Niri, node: DrmNode) {
        if let Some(token) = self.hdr_probe_timer.take() {
            niri.event_loop.remove(token);
        }
        if !niri.monitors_active || self.known_crtcs.is_empty() {
            return;
        }
        // Docks can return the old EDID or no EDID during link training. Coalesce
        // hotplug bursts and stop probing even if the sink never supplies an EDID.
        let mut delays = [250, 750, 2000].into_iter().map(Duration::from_millis);
        let timer = Timer::from_duration(delays.next().unwrap());
        self.hdr_probe_timer = Some(
            niri.event_loop
                .insert_source(timer, move |_, _, state| {
                    let tty = state.backend.tty();
                    let Some(device) = tty.devices.get_mut(&node) else {
                        return TimeoutAction::Drop;
                    };
                    let next = if device.drm.is_active() && state.niri.monitors_active {
                        delays.next()
                    } else {
                        None
                    };
                    if next.is_none() {
                        device.hdr_probe_timer = None;
                    }
                    if device.refresh_hdr_caps(&mut state.niri, node) {
                        // Re-evaluate config on sink replacement or changed PQ eligibility.
                        tty.on_output_config_changed(&mut state.niri);
                    }
                    next.map_or(TimeoutAction::Drop, TimeoutAction::ToDuration)
                })
                .unwrap(),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn checksum(block: &mut [u8]) {
        block[127] = 0u8.wrapping_sub(
            block[..127]
                .iter()
                .fold(0u8, |sum, byte| sum.wrapping_add(*byte)),
        );
    }

    fn display() -> Vec<u8> {
        let mut data = vec![0u8; 256];
        data[..8].copy_from_slice(&[0, 255, 255, 255, 255, 255, 255, 0]);
        data[8..10].copy_from_slice(&[0x04, 0x43]);
        data[18..21].copy_from_slice(&[1, 4, 0x80]);
        data[126] = 1;
        checksum(&mut data[..128]);
        // HF-EEODB, static PQ metadata and a DV v2 block in the first extension.
        let cta = &mut data[128..];
        cta[..24].copy_from_slice(&[
            2, 3, 24, 0, 0xe2, 0x78, 2, 0xe4, 6, 5, 1, 128, 0xeb, 1, 0x46, 0xd0, 0, 0x4c, 0x0a,
            0x65, 0x89, 0x62, 0x6e, 0x8f,
        ]);
        checksum(cta);
        data
    }

    #[test]
    fn same_targets_from_legacy_and_complete_edid() {
        let mut data = display();
        let caps = ConnectorHdrCaps::from_edid(&data, None).unwrap();
        assert!(caps.edid.pq);
        assert_eq!(caps.edid.max_luminance, 800);
        assert_eq!(
            caps.dolby_vision.unwrap().target_max_luminance.round(),
            578.
        );
        data.resize(384, 0);
        data[256..259].copy_from_slice(&[2, 3, 4]);
        checksum(&mut data[256..]);
        let full = ConnectorHdrCaps::from_edid(&data, Some(&caps)).unwrap();
        assert_eq!(full.edid, caps.edid);
        assert_eq!(full.dolby_vision, caps.dolby_vision);
        // Move the DV block into the extension a legacy reader omits.
        data.copy_within(140..152, 260);
        data[258] = 16;
        data[130] = 12;
        data[140..152].fill(0);
        checksum(&mut data[128..256]);
        checksum(&mut data[256..]);
        let full = ConnectorHdrCaps::from_edid(&data, None).unwrap();
        assert!(full.dolby_vision.is_some());
        assert!(ConnectorHdrCaps::from_edid(&data[..256], None)
            .unwrap()
            .dolby_vision
            .is_none());
        let legacy = ConnectorHdrCaps::from_edid(&data[..256], Some(&full)).unwrap();
        assert!(legacy == full);
        data[139] = 96;
        checksum(&mut data[128..256]);
        let changed = ConnectorHdrCaps::from_edid(&data[..256], Some(&full)).unwrap();
        assert!(changed.dolby_vision.is_none());
        assert_ne!(changed.edid.max_luminance, full.edid.max_luminance);
    }

    #[test]
    fn bad_edid_keeps_known_target_only_until_a_different_sink_is_identified() {
        let mut data = display();
        let caps = ConnectorHdrCaps::from_edid(&data, None).unwrap();
        assert!(ConnectorHdrCaps::from_edid(&[], Some(&caps)).is_none());
        assert!(ConnectorHdrCaps::from_edid(&data[..128], Some(&caps)).is_none());
        data[255] ^= 1;
        assert!(ConnectorHdrCaps::from_edid(&data, Some(&caps)).is_none());
        data[12] ^= 1;
        checksum(&mut data[..128]);
        let other = ConnectorHdrCaps::from_edid(&data, Some(&caps)).unwrap();
        assert!(other.dolby_vision.is_none());
        assert!(!other.edid.pq);
        data[255] ^= 1;
        let recovered = ConnectorHdrCaps::from_edid(&data, Some(&other)).unwrap();
        assert!(recovered.dolby_vision.is_some());
    }

    #[test]
    fn disabled_output_can_leave_an_old_monitor_specific_off_rule() {
        let mut known = super::super::CrtcInfo::new(super::super::OutputName {
            connector: "HDMI-A-1".to_owned(),
            make: Some("Old".into()),
            model: None,
            serial: None,
        });
        let data = display();
        assert!(disabled_replacement(&[], &known).is_none());
        assert!(disabled_replacement(&data[..128], &known).is_none());
        let name = disabled_replacement(&data, &known).unwrap();
        assert_eq!(name.connector, known.name.connector);
        known = super::super::CrtcInfo::new(name);
        assert!(disabled_replacement(&data, &known).is_none());
        known.name.make = None;
        assert!(disabled_replacement(&data, &known).is_none());
    }

    #[test]
    fn identity_changes_reselect_monitor_rules_but_hdr_edits_do_not() {
        let data = display();
        let old = ConnectorHdrCaps::from_edid(&data, None).unwrap();
        let mut caps = ConnectorHdrCaps::from_edid(&data, Some(&old)).unwrap();
        caps.edid.max_luminance = 600;
        caps.dolby_vision = None;
        assert!(caps.replacement_name(&old, "HDMI-A-1").is_none());
        caps.name.serial = Some("other".into());
        let replacement = caps.replacement_name(&old, "HDMI-A-1").unwrap();
        assert_eq!(replacement.connector, "HDMI-A-1");
        assert_eq!(replacement.serial.as_deref(), Some("other"));
        assert!(ConnectorHdrCaps::default()
            .replacement_name(&old, "HDMI-A-1")
            .is_none());
    }

    #[test]
    fn refresh_can_remove_only_dv_or_change_driver_eligibility() {
        let mut data = display();
        let mut caps = ConnectorHdrCaps::from_edid(&data, None).unwrap();
        let format = Fourcc::Abgr2101010;
        assert!(!caps.output_caps().supported);
        caps.supports_bt2020 = true;
        caps.supports_hdr_metadata = true;
        assert!(caps.output_caps().supported);
        assert_eq!(caps.ll_dv_bpc(format), None);
        caps.vsif = true;
        assert_eq!(caps.ll_dv_bpc(format), Some(12));
        assert_eq!(caps.ll_dv_bpc(Fourcc::Abgr8888), None);
        caps.max_bpc_range = Some(8..=10);
        assert_eq!(caps.ll_dv_bpc(format), None);
        data[130] = 12;
        data[140..152].fill(0);
        checksum(&mut data[128..]);
        let updated = ConnectorHdrCaps::from_edid(&data, Some(&caps)).unwrap();
        assert!(updated.dolby_vision.is_none());
        assert_eq!(updated.edid, caps.edid);
    }
}
