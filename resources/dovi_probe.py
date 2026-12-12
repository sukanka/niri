#!/usr/bin/env python3
"""Inspect Dolby Vision source metadata and an optional niri render-status snapshot."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def probe(path, limit):
    if not path.is_file():
        raise ValueError("expected a local regular media file")
    # Exclude network protocols, playlists and script demuxers.
    args = ["ffprobe", "-v", "error", "-of", "json", "-select_streams", "V"]
    args += [
        "-protocol_whitelist",
        "file",
        "-format_whitelist",
        "mov,matroska,mpegts,hevc",
    ]
    entries = (
        "stream=index,codec_type,codec_name,color_primaries,color_transfer"
        ":stream_side_data=side_data_type,dv_profile,dv_level,dv_bl_signal_compatibility_id,"
        "bl_present_flag,el_present_flag,rpu_present_flag"
    )
    if limit:
        # The interval counts packets. Cap the resulting frame sample separately.
        args += ["-read_intervals", f"%+#{limit}"]
        entries += ":frame=stream_index:frame_side_data=side_data_type"
    env = os.environ.copy()
    env.pop("FFREPORT", None)  # Never create an ffprobe report on disk.
    result = subprocess.run(
        args + ["-show_entries", entries, "-i", str(path.resolve())],
        stdin=subprocess.DEVNULL,
        check=False,
        capture_output=True,
        timeout=30,
        env=env,
    )
    if result.returncode:
        raise ValueError(
            f"ffprobe failed: {result.stderr[:500].decode(errors='replace')!r}"
        )
    if result.stderr:
        print("ffprobe reported errors. The sample may be incomplete.", file=sys.stderr)
    return json.loads(result.stdout)


def read_json(path):
    if path == "-":
        return json.load(sys.stdin)
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def objects(rows):
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise ValueError("expected a JSON array of objects")
    return rows


def field(data, key):
    value = data.get(key)
    if isinstance(value, (int, str)) and str(value).isprintable():
        return str(value) or "unknown"
    return "unknown"


def side_type(item):
    return field(item, "side_data_type").lower().replace("dolby vision", "dovi")


def profile_label(record):
    profile = field(record, "dv_profile")
    compat = field(record, "dv_bl_signal_compatibility_id")
    if profile == "5":
        return "Profile 5 (requires DV color processing, no HDR10 base)"
    if profile == "7":
        if record.get("el_present_flag") in (1, "1"):
            return "Profile 7 (EL declared, MEL/FEL unknown)"
        return "Profile 7 (EL unconfirmed)"
    if profile == "8" and compat in ("1", "4"):
        base = "HDR10" if compat == "1" else "HLG"
        return f"Profile 8.{compat} ({base}-compatible base declared)"
    return f"Profile {profile} (base compatibility undetermined)"


def sample_frames(frames, index, single_video, limit):
    total = rpu = metadata = 0
    for frame in frames:
        if total == limit:
            break
        if frame.get("media_type", "video") != "video":
            continue
        track = field(frame, "stream_index")
        if "unknown" in (index, track):
            if not single_video:
                continue
        elif index != track:
            continue
        types = {side_type(item) for item in objects(frame.get("side_data_list", []))}
        total += 1
        rpu += bool(types & {"dovi rpu data", "dovi rpu buffer", "dovi rpu"})
        metadata += "dovi metadata" in types
    return total, rpu, metadata


def report_source(data, limit):
    if not isinstance(data, dict) or "streams" not in data:
        raise ValueError("expected ffprobe JSON with streams")
    videos = [
        s for s in objects(data["streams"]) if s.get("codec_type", "video") == "video"
    ]
    if not videos:
        raise ValueError("no video streams found")
    frames = objects(data.get("frames", []))
    for stream in videos:
        index = field(stream, "index")
        codec = field(stream, "codec_name")
        print(f"Video #{index} ({codec})")
        records = [
            item
            for item in objects(stream.get("side_data_list", []))
            if side_type(item) == "dovi configuration record"
        ]
        total, rpu, metadata = sample_frames(frames, index, len(videos) == 1, limit)
        if not records:
            hint = "DV profile unknown" if rpu or metadata else "non-DV or unreported"
            print(f"  No DOVI configuration record ({hint})")
        for record in records:
            print(f"  DOVI configuration record: {profile_label(record)}")
            print(
                f"  level={field(record, 'dv_level')} "
                f"compatibility_id={field(record, 'dv_bl_signal_compatibility_id')} "
                f"flags BL={field(record, 'bl_present_flag')} "
                f"EL={field(record, 'el_present_flag')} RPU={field(record, 'rpu_present_flag')}"
            )
        transfer = field(stream, "color_transfer")
        eotf = {"smpte2084": " (PQ)", "arib-std-b67": " (HLG)"}.get(transfer, "")
        base = codec == "hevc" and not any(
            field(r, "bl_present_flag") == "0" for r in records
        )
        label = "HEVC base layer" if base else "Stream"
        primaries = field(stream, "color_primaries")
        print(f"  {label} tags: primaries={primaries} transfer={transfer}{eotf}")
        if total:
            print(
                f"  Sampled frames={total}, with RPU={rpu}, with DV metadata={metadata}"
            )
        else:
            print("  Frame RPU and DV metadata unknown (no frames sampled)")


def report_status(outputs):
    for output in objects(outputs):
        details = output.get("hdr_details")
        if details is None:
            details = {}
        if not isinstance(details, dict):
            raise TypeError("expected hdr_details to be an object or null")
        print(
            f"Output {field(output, 'name')} (HDR enabled={field(output, 'hdr_enabled')})"
        )
        print(f"  DRM committed signal={field(output, 'hdr_signal')}")
        print(f"  Config requested signal={field(details, 'requested_signal')}")
        print(
            f"  HDMI request: format={field(details, 'hdmi_requested_format')} "
            f"bpc={field(details, 'hdmi_requested_bpc')}"
        )
        if details.get("fallback_reason"):
            print(f"  Fallback: {field(details, 'fallback_reason')}")
    print("Physical HDMI signal, format and bit depth: unknown")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=(
            "Check player logs for actual RPU/EL processing and output color tags. "
            "Compare a known reference clip and measure the HDMI link separately."
        ),
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "media", nargs="?", type=Path, help="local MP4/MOV, MKV, TS or HEVC file"
    )
    source.add_argument(
        "--ffprobe-json",
        metavar="FILE",
        help="saved streams and optional frames, or - for stdin",
    )
    parser.add_argument(
        "--render-status",
        metavar="FILE",
        help="niri msg --json render-status snapshot, or - for stdin",
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=32,
        help="frame limit per stream, 0 to disable (default 32, max 256)",
    )
    args = parser.parse_args(argv)
    if not 0 <= args.frames <= 256:
        parser.error("--frames must be between 0 and 256")
    if args.ffprobe_json == args.render_status == "-":
        parser.error("only one JSON input can use stdin")
    try:
        data = (
            read_json(args.ffprobe_json)
            if args.ffprobe_json is not None
            else probe(args.media, args.frames)
        )
        report_source(data, args.frames)
        if args.render_status:
            report_status(read_json(args.render_status))
    except (OSError, TypeError, ValueError, subprocess.TimeoutExpired) as error:
        parser.error(str(error))
    print(
        "niri ll-dv is experimental output signalling. A sample can miss metadata.\n"
        "Metadata, player libraries and TV badges cannot confirm DV decoding or certification."
    )


if __name__ == "__main__":
    main()
