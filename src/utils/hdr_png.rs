//! PNG encoding for opaque, display-referred PQ/BT.2020 screen captures.

use std::io::Write as _;

use anyhow::{ensure, Context as _};
use png::chunk::ChunkType;

/// Encode DRM ABGR2101010 pixels. The renderer has already applied the PQ transfer function.
/// Screen composition includes the opaque backdrop, so the two alpha bits can be discarded.
pub(crate) fn encode(width: u32, height: u32, pixels: &[u8]) -> anyhow::Result<Vec<u8>> {
    let stride = (width as usize)
        .checked_mul(4)
        .context("HDR row too large")?;
    ensure!(
        width > 0 && height > 0 && stride.checked_mul(height as usize) == Some(pixels.len()),
        "invalid ABGR2101010 screenshot size"
    );

    let mut png = Vec::new();
    let mut encoder = png::Encoder::new(&mut png, width, height);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Sixteen);
    encoder.set_source_chromaticities(png::SourceChromaticities::new(
        (0.3127, 0.3290),
        (0.708, 0.292),
        (0.170, 0.797),
        (0.131, 0.046),
    ));
    let mut writer = encoder.write_header()?;
    // H.273: BT.2020 primaries, SMPTE ST 2084, identity matrix (RGB), full range.
    writer.write_chunk(ChunkType(*b"cICP"), &[9, 16, 0, 1])?;
    writer.write_chunk(ChunkType(*b"sBIT"), &[10, 10, 10])?;

    let mut stream = writer.stream_writer()?;
    let mut row = Vec::with_capacity(width as usize * 6);
    for src in pixels.chunks_exact(stride) {
        row.clear();
        for pixel in src.chunks_exact(4) {
            let abgr = u32::from_le_bytes(pixel.try_into().unwrap());
            for shift in [0, 10, 20] {
                let code = (abgr >> shift) & 1023;
                let sample = ((code * 65535 + 511) / 1023) as u16;
                row.extend_from_slice(&sample.to_be_bytes());
            }
        }
        stream.write_all(&row)?;
    }
    stream.finish()?;
    writer.finish()?;
    Ok(png)
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;

    #[test]
    fn hdr_png_rgb16_big_endian_and_metadata() {
        let pixels = [
            0xc0000000u32 | (1023 << 20) | (512 << 10) | 1,
            0xc0000000 | (17 << 20) | (511 << 10) | 1022,
            0xc0000000 | (682 << 20) | (341 << 10),
            0xc0000000 | (513 << 20) | (2 << 10) | 3,
        ]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect::<Vec<_>>();
        let png = encode(2, 2, &pixels).unwrap();
        let mut reader = png::Decoder::new(Cursor::new(&png)).read_info().unwrap();
        let mut rgb = [0; 24];
        let info = reader.next_frame(&mut rgb).unwrap();
        assert_eq!((info.width, info.height), (2, 2));
        assert_eq!(info.color_type, png::ColorType::Rgb);
        assert_eq!(info.bit_depth, png::BitDepth::Sixteen);
        assert_eq!(
            rgb,
            [
                0x00, 0x40, 0x80, 0x20, 0xff, 0xff, 0xff, 0xbf, 0x7f, 0xdf, 0x04, 0x41, 0x00, 0x00,
                0x55, 0x55, 0xaa, 0xaa, 0x00, 0xc0, 0x00, 0x80, 0x80, 0x60,
            ]
        );

        let mut chunks = &png[8..];
        let mut metadata = Vec::new();
        loop {
            let len = u32::from_be_bytes(chunks[..4].try_into().unwrap()) as usize;
            let name = &chunks[4..8];
            if name == b"IDAT" {
                break;
            }
            metadata.push((name, &chunks[8..8 + len]));
            chunks = &chunks[12 + len..];
        }
        assert!(metadata.contains(&(b"cICP", &[9, 16, 0, 1])));
        assert!(metadata.contains(&(b"sBIT", &[10, 10, 10])));
        let bt2020 =
            [31270u32, 32900, 70800, 29200, 17000, 79700, 13100, 4600].map(u32::to_be_bytes);
        assert!(metadata.contains(&(b"cHRM", bt2020.as_flattened())));
        assert!(!metadata
            .iter()
            .any(|(name, _)| *name == b"sRGB" || *name == b"gAMA"));
    }

    #[test]
    fn hdr_png_rejects_invalid_readback_lengths() {
        assert!(encode(0, 1, &[]).is_err());
        assert!(encode(2, 2, &[0; 15]).is_err());
        assert!(encode(2, 2, &[0; 17]).is_err());
        assert!(encode(u32::MAX, u32::MAX, &[]).is_err());
    }
}
