use anyhow::{bail, ensure, Context as _};
use pipewire::spa::param::video::VideoFormat;
use pipewire::spa::pod::deserialize::PodDeserializer;
use pipewire::spa::pod::{self, ChoiceValue, Pod, Property, PropertyFlags};
use pipewire::spa::sys::*;
use pipewire::spa::utils::{Choice, ChoiceEnum, Id};
use smithay::backend::allocator::Fourcc;

// The video is RGB, so BT.2020 describes its primaries, not a Y'CbCr matrix.
const HDR_COLOR: [(u32, u32); 4] = [
    (
        SPA_FORMAT_VIDEO_transferFunction,
        SPA_VIDEO_TRANSFER_SMPTE2084,
    ),
    (
        SPA_FORMAT_VIDEO_colorPrimaries,
        SPA_VIDEO_COLOR_PRIMARIES_BT2020,
    ),
    (SPA_FORMAT_VIDEO_colorRange, SPA_VIDEO_COLOR_RANGE_0_255),
    (SPA_FORMAT_VIDEO_colorMatrix, SPA_VIDEO_COLOR_MATRIX_RGB),
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum HdrFormat {
    Rgbx102,
    Bgrx102,
    Xbgr210,
    Xrgb210,
}

impl HdrFormat {
    pub(super) const ALL: [Self; 4] = [Self::Rgbx102, Self::Bgrx102, Self::Xbgr210, Self::Xrgb210];

    pub(super) fn spa(self) -> VideoFormat {
        VideoFormat::from_raw(match self {
            Self::Rgbx102 => SPA_VIDEO_FORMAT_RGBx_102LE,
            Self::Bgrx102 => SPA_VIDEO_FORMAT_BGRx_102LE,
            Self::Xbgr210 => SPA_VIDEO_FORMAT_xBGR_210LE,
            Self::Xrgb210 => SPA_VIDEO_FORMAT_xRGB_210LE,
        })
    }

    pub(super) fn add_color(properties: &mut Vec<Property>) {
        // Without MANDATORY, spa_pod_filter can copy our color properties into the
        // result even when the peer only requested an untagged 10-bit format.
        for property in properties.iter_mut() {
            if property.key == SPA_FORMAT_VIDEO_format {
                property.flags |= PropertyFlags::MANDATORY;
            }
        }
        properties.extend(HDR_COLOR.map(|(key, value)| Property {
            key,
            flags: PropertyFlags::MANDATORY,
            value: pod::Value::Id(Id(value)),
        }));
    }

    /// DRM ABGR2101010 has red in bits 0..9. SPA describes these LE words
    /// most significant component first. In the 102 formats x occupies bits 0..1.
    pub(super) fn pack(self, abgr: u32) -> u32 {
        let r = abgr & 1023;
        let g = (abgr >> 10) & 1023;
        let b = (abgr >> 20) & 1023;
        match self {
            Self::Rgbx102 => (r << 22) | (g << 12) | (b << 2) | 3,
            Self::Bgrx102 => (abgr << 2) | 3,
            Self::Xbgr210 => abgr | (3 << 30),
            Self::Xrgb210 => (3 << 30) | (r << 20) | (g << 10) | b,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CastFormat {
    Bgra,
    Bgrx,
    Hdr(HdrFormat),
}

impl CastFormat {
    pub(super) fn fourcc(self) -> Fourcc {
        match self {
            Self::Bgra => Fourcc::Argb8888,
            Self::Bgrx => Fourcc::Xrgb8888,
            Self::Hdr(_) => Fourcc::Abgr2101010,
        }
    }

    pub(super) fn parse(pod: &Pod, alpha: bool, hdr: bool) -> anyhow::Result<Self> {
        // Deserialize the enclosing object so the alignment padding after each Id
        // is available. VideoInfoRaw alone can report the default of an open choice.
        let (_, value) = PodDeserializer::deserialize_from::<pod::Value>(pod.as_bytes())
            .map_err(|err| anyhow::anyhow!("invalid video format: {err:?}"))?;
        let pod::Value::Object(object) = value else {
            bail!("expected video format object")
        };
        let fixed_id = |key| -> anyhow::Result<Option<u32>> {
            let mut props = object.properties.iter().filter(|prop| prop.key == key);
            let Some(prop) = props.next() else {
                return Ok(None);
            };
            ensure!(
                props.next().is_none() && !prop.flags.contains(PropertyFlags::DONT_FIXATE),
                "ambiguous video property {key}"
            );
            match &prop.value {
                pod::Value::Id(Id(id))
                | pod::Value::Choice(ChoiceValue::Id(Choice(_, ChoiceEnum::None(Id(id))))) => {
                    Ok(Some(*id))
                }
                _ => bail!("expected a fixed SPA Id for video property {key}"),
            }
        };
        let format = fixed_id(SPA_FORMAT_VIDEO_format)?.context("missing pixel format")?;
        if hdr {
            if let Some(format) = HdrFormat::ALL
                .into_iter()
                .find(|f| f.spa().as_raw() == format)
            {
                ensure!(
                    !object
                        .properties
                        .iter()
                        .any(|p| p.key == SPA_FORMAT_VIDEO_modifier),
                    "HDR requires SHM"
                );
                for (key, expected) in HDR_COLOR {
                    ensure!(
                        fixed_id(key)? == Some(expected),
                        "missing or incompatible HDR property {key}"
                    );
                }
                return Ok(Self::Hdr(format));
            }
        }

        // SDR peers usually leave the color properties unspecified. Never tag
        // the existing sRGB capture path as PQ or a different color volume.
        for (key, expected) in [
            (SPA_FORMAT_VIDEO_transferFunction, SPA_VIDEO_TRANSFER_SRGB),
            (
                SPA_FORMAT_VIDEO_colorPrimaries,
                SPA_VIDEO_COLOR_PRIMARIES_BT709,
            ),
            (SPA_FORMAT_VIDEO_colorRange, SPA_VIDEO_COLOR_RANGE_0_255),
            (SPA_FORMAT_VIDEO_colorMatrix, SPA_VIDEO_COLOR_MATRIX_RGB),
        ] {
            if let Some(id) = fixed_id(key)? {
                ensure!(id == 0 || id == expected, "incompatible SDR property {key}");
            }
        }
        if format == SPA_VIDEO_FORMAT_BGRA && alpha {
            Ok(Self::Bgra)
        } else if format == SPA_VIDEO_FORMAT_BGRx {
            Ok(Self::Bgrx)
        } else {
            bail!("unoffered video format {format}")
        }
    }
}

#[cfg(test)]
mod tests {
    use std::mem::MaybeUninit;
    use std::ptr;

    use super::*;
    use crate::screencasting::pw_utils::{
        make_initial_video_params, make_pod, make_video_params, parse_video_format,
    };

    // Exercise the native SPA intersection and fixation used in PipeWire negotiation.
    fn filter(offer: &Pod, peer: &Pod) -> Option<Vec<u8>> {
        let mut storage = [0_u64; 512];
        let mut builder = MaybeUninit::<spa_pod_builder>::uninit();
        let mut result = ptr::null_mut();
        // SAFETY: Both inputs are serialized SPA objects. The builder writes into
        // aligned storage that stays alive until the result has been copied out.
        unsafe {
            spa_pod_builder_init(
                builder.as_mut_ptr(),
                storage.as_mut_ptr().cast(),
                size_of_val(&storage) as u32,
            );
            let status = spa_pod_filter(
                builder.as_mut_ptr(),
                &mut result,
                offer.as_bytes().as_ptr().cast(),
                peer.as_bytes().as_ptr().cast(),
            );
            if status < 0 {
                return None;
            }
            assert!(!result.is_null());
            assert!(spa_pod_fixate(result) >= 0);
            let len = size_of::<spa_pod>() + (*result).size as usize;
            Some(std::slice::from_raw_parts(result.cast(), len).to_vec())
        }
    }

    #[test]
    fn native_hdr_roundtrip_requires_color_aware_peer() {
        let size = (1920, 1080).into();
        let offers = make_initial_video_params(&Default::default(), size, 60_000, false, true);
        assert_eq!(offers.len(), HdrFormat::ALL.len() + 1);
        for (object, format) in offers.into_iter().zip(HdrFormat::ALL) {
            let mut bytes = Vec::new();
            let offer = make_pod(&mut bytes, object);
            let mut peer = make_video_params(format.spa(), &[], size, 60_000);
            let mut raw = Vec::new();
            let bare = make_pod(&mut raw, peer.clone());
            assert!(filter(offer, bare).is_none());
            assert!(filter(bare, offer).is_none());
            assert!(parse_video_format(bare, false, true).is_err());
            for (key, value) in HDR_COLOR {
                peer.properties
                    .push(Property::new(key, pod::Value::Id(Id(value))));
            }
            let mut raw = Vec::new();
            let peer = make_pod(&mut raw, peer);
            let fixed = filter(offer, peer).expect("matching HDR peer");
            let fixed = Pod::from_bytes(&fixed).unwrap();
            let (video, selected) = parse_video_format(fixed, false, true).unwrap();
            assert_eq!(selected, CastFormat::Hdr(format));
            assert_eq!(video.format(), format.spa());
            assert_eq!((video.size().width, video.size().height), (1920, 1080));
            assert!(parse_video_format(fixed, false, false).is_err());
            // Also verify the color fields as decoded by the native raw-video parser.
            let mut info: spa_video_info_raw = unsafe { std::mem::zeroed() };
            assert!(
                unsafe { spa_format_video_raw_parse(fixed.as_bytes().as_ptr().cast(), &mut info) }
                    >= 0
            );
            assert_eq!(info.color_range, SPA_VIDEO_COLOR_RANGE_0_255);
            assert_eq!(info.color_matrix, SPA_VIDEO_COLOR_MATRIX_RGB);
            assert_eq!(info.color_primaries, SPA_VIDEO_COLOR_PRIMARIES_BT2020);
            assert_eq!(info.transfer_function, SPA_VIDEO_TRANSFER_SMPTE2084);
        }
    }

    #[test]
    fn incompatible_or_unconfirmed_formats_are_rejected() {
        let size = (640, 480).into();
        let offer =
            make_initial_video_params(&Default::default(), size, 60_000, false, true).remove(0);
        let reject = |object| {
            let mut bytes = Vec::new();
            assert!(parse_video_format(make_pod(&mut bytes, object), false, true).is_err());
        };
        for (key, _) in HDR_COLOR {
            let mut missing = offer.clone();
            missing.properties.retain(|prop| prop.key != key);
            reject(missing);
            let mut wrong = offer.clone();
            wrong
                .properties
                .iter_mut()
                .find(|prop| prop.key == key)
                .unwrap()
                .value = pod::Value::Id(Id(0));
            reject(wrong);
        }
        let mut dma = offer.clone();
        dma.properties.push(Property::new(
            SPA_FORMAT_VIDEO_modifier,
            pod::Value::Long(0),
        ));
        reject(dma);
        for id in [SPA_VIDEO_FORMAT_BGRx, SPA_VIDEO_FORMAT_RGBA_102LE] {
            let mut wrong = offer.clone();
            wrong
                .properties
                .iter_mut()
                .find(|p| p.key == SPA_FORMAT_VIDEO_format)
                .unwrap()
                .value = pod::Value::Id(Id(id));
            reject(wrong);
        }
        let mut unfixed = offer;
        unfixed
            .properties
            .iter_mut()
            .find(|p| p.key == SPA_FORMAT_VIDEO_transferFunction)
            .unwrap()
            .value = pod::Value::Choice(ChoiceValue::Id(Choice(
            pipewire::spa::utils::ChoiceFlags::empty(),
            ChoiceEnum::Enum {
                default: Id(SPA_VIDEO_TRANSFER_SMPTE2084),
                alternatives: vec![
                    Id(SPA_VIDEO_TRANSFER_SMPTE2084),
                    Id(SPA_VIDEO_TRANSFER_SRGB),
                ],
            },
        )));
        reject(unfixed);
    }

    #[test]
    fn hdr_preserves_ordinary_sdr_fallbacks() {
        let size = (1920, 1080).into();
        let sdr = make_initial_video_params(&Default::default(), size, 60_000, true, false);
        assert_eq!(sdr.len(), 2);
        for (object, expected) in sdr.into_iter().zip([CastFormat::Bgra, CastFormat::Bgrx]) {
            let mut bytes = Vec::new();
            let pod = make_pod(&mut bytes, object);
            for hdr in [false, true] {
                assert_eq!(parse_video_format(pod, true, hdr).unwrap().1, expected);
            }
            assert_eq!(
                parse_video_format(pod, false, true).is_ok(),
                expected == CastFormat::Bgrx
            );
        }
    }

    #[test]
    fn little_endian_bit_positions() {
        // Red, green and blue codes are deliberately distinct, including the low bits.
        let abgr = 1 | (512 << 10) | (1022 << 20);
        for (format, expected) in [
            (HdrFormat::Rgbx102, 0x0060_0ffb),
            (HdrFormat::Bgrx102, 0xffa0_0007),
            (HdrFormat::Xbgr210, 0xffe8_0001),
            (HdrFormat::Xrgb210, 0xc018_03fe),
        ] {
            assert_eq!(format.pack(abgr), expected);
            assert_eq!(format.pack(abgr | 0xc000_0000), expected);
        }
    }
}
