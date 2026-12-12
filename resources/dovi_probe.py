#!/usr/bin/env python3
"""Compare Dolby Vision source metadata, mpv color tags and niri render status."""

import argparse
import json
import os
import re
import socket
import subprocess
import sys
import time
from pathlib import Path

MPV_PROPERTIES = (
    "video-params",
    "video-target-params",
    "target-colorspace-hint-mode",
    "display-names",
    "video-out-params",
    "current-tracks/video/dolby-vision-profile",
    "current-tracks/video/dolby-vision-level",
)
MPV_TIMEOUT = 2.0
MPV_MAX_BYTES = 64 * 1024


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
        # ffprobe diagnostics can contain media paths and URLs.
        raise ValueError(f"ffprobe failed with exit status {result.returncode}")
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


def read_mpv(path):
    pending = dict(enumerate(MPV_PROPERTIES, 1))
    values = {}
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(MPV_TIMEOUT)
        sock.connect(path)
        for number, name in pending.items():
            request = {"command": ["get_property", name], "request_id": number}
            sock.sendall(json.dumps(request).encode() + b"\n")

        # Events and partial lines share the same byte budget and deadline as replies.
        deadline = time.monotonic() + MPV_TIMEOUT
        remaining = MPV_MAX_BYTES
        buffer = b""
        while pending:
            timeout = deadline - time.monotonic()
            if timeout <= 0:
                raise TimeoutError("mpv IPC timed out")
            if remaining <= 0:
                raise ValueError("mpv IPC response too large")
            sock.settimeout(timeout)
            chunk = sock.recv(min(8192, remaining))
            if not chunk:
                raise ValueError("mpv IPC closed before all replies arrived")
            remaining -= len(chunk)
            *lines, buffer = (buffer + chunk).split(b"\n")
            for line in lines:
                try:
                    reply = json.loads(line.decode())
                except (ValueError, RecursionError):
                    raise ValueError("invalid mpv IPC JSON") from None
                if not isinstance(reply, dict):
                    raise TypeError("expected an mpv IPC object")
                number = reply.get("request_id")
                if "event" in reply or type(number) is not int or number not in pending:
                    continue
                name = pending.pop(number)
                if reply.get("error") == "success":
                    values[name] = reply.get("data")
    return values


def mpv_tag(value):
    # Only show short color and output identifiers, not paths, URLs or raw IPC text.
    if (
        isinstance(value, str)
        and len(value) <= 64
        and re.fullmatch(r"[\w+ -]+(?:\.\d+(?:-[\w-]+)?)?", value, re.ASCII)
    ):
        return value
    return "unknown"


def mpv_colors(params):
    if not isinstance(params, dict):
        params = {}
    return (
        mpv_tag(params.get("colormatrix", params.get("matrix"))),
        mpv_tag(params.get("primaries")),
        mpv_tag(params.get("gamma")),
    )


def report_mpv(data):
    video = mpv_colors(data.get("video-params"))
    target = mpv_colors(data.get("video-target-params"))
    rows = [("Video (video-params)", video)]
    filtered = mpv_colors(data.get("video-out-params"))
    if isinstance(data.get("video-out-params"), dict) and filtered != video:
        rows.append(("After filters (video-out-params)", filtered))
    rows.append(("Display (video-target-params)", target))
    for label, (matrix, primaries, gamma) in rows:
        print(f"mpv {label}: matrix={matrix} primaries={primaries} gamma={gamma}")
    print(
        f"  target-colorspace-hint-mode={mpv_tag(data.get('target-colorspace-hint-mode'))}"
    )
    names = data.get("display-names")
    if isinstance(names, list) and names:
        print("  display-names=" + ", ".join(map(mpv_tag, names[:16])))
    profile = data.get("current-tracks/video/dolby-vision-profile")
    if type(profile) is int and profile > 0:
        level = data.get("current-tracks/video/dolby-vision-level")
        suffix = f", level {level}" if type(level) is int else ""
        print(f"mpv track declares Dolby Vision Profile {profile}{suffix}.")
    if video[0] == "dolbyvision":
        print("mpv identifies the video input as Dolby Vision.")
    elif video[0] != "unknown":
        print("The input matrix alone cannot establish Dolby Vision processing.")
    if video[2] == filtered[2] == "pq" and filtered[0] != video[0]:
        if filtered[0] == "dolbyvision":
            print(
                "The filtered frame carries a Dolby Vision matrix. "
                "This can happen when mpv pairs an enhancement track with a PQ base layer."
            )
        elif video[0] == "dolbyvision" and filtered[0] != "unknown":
            print(
                "The filtered PQ frame no longer reports the Dolby Vision matrix. "
                "Check the filter chain before relying on the track profile."
            )
    if target == ("rgb", "bt.2020", "pq"):
        print("An RGB + BT.2020 + PQ target is compatible with both LLDV and HDR10.")
    elif target[2] == "pq":
        print("mpv reports a PQ HDR target.")
    elif target[2] in ("srgb", "bt.1886", "gamma2.2", "gamma2.4"):
        print("mpv reports an SDR target. Check the player and Wayland color settings.")
    elif target[2] == "unknown":
        print("mpv display transfer function unavailable.")
    print("mpv Display describes the render target. HDMI signalling is separate.")


def report_status(outputs, mpv=None):
    outputs = objects(outputs)
    if mpv is not None:
        names = mpv.get("display-names")
        matches = []
        if isinstance(names, list) and len(names) == 1 and isinstance(names[0], str):
            matches = [o for o in outputs if o.get("name") == names[0]]
        if len(matches) == 1:
            print("Matched mpv to one niri output.")
            outputs = matches
        else:
            print("No unique mpv output match. Showing all niri outputs separately.")
    for output in outputs:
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
        if "content_hint" in details:
            print(f"  Fullscreen player hint={field(details, 'content_hint')}")
        if "dither_requested" in details or "dither_active" in details:
            print(
                f"  PQ10 dither requested={field(details, 'dither_requested')} "
                f"active={field(details, 'dither_active')}"
            )
        if "dolby_vision_gamut_advertised" in details:
            print(
                f"  DV target gamut advertised={field(details, 'dolby_vision_gamut_advertised')}"
            )
        if details.get("target_peak_luminance"):
            print(
                f"  Output reference={field(details, 'reference_luminance')} "
                f"peak={field(details, 'target_peak_luminance')} cd/m²"
            )
        hdr = details.get("fullscreen_hdr_input")
        if isinstance(hdr, dict):
            print(
                f"  Fullscreen Wayland input: {field(hdr, 'primaries')} {field(hdr, 'transfer')} "
                f"reference={field(hdr, 'reference_luminance')} "
                f"peak={field(hdr, 'peak_luminance')} cd/m² "
                f"compositor tone mapping={field(hdr, 'tone_mapping')}"
            )
        mode = details.get("hdmi_link_mode")
        if mode == "automatic":
            print("  HDMI request: automatic (driver chooses format and bit depth)")
        elif (
            mode == "explicit"
            or details.get("hdmi_requested_format")
            or details.get("hdmi_requested_bpc")
        ):
            prefix = "explicit " if mode == "explicit" else ""
            print(
                f"  HDMI request: {prefix}format={field(details, 'hdmi_requested_format')} "
                f"bpc={field(details, 'hdmi_requested_bpc')}"
            )
        reason = details.get("hdmi_link_fallback_reason")
        if isinstance(reason, str) and reason:
            print(
                f"  HDMI link fallback: {field(details, 'hdmi_link_fallback_reason')}"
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
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "media", nargs="?", type=Path, help="local MP4/MOV, MKV, TS or HEVC file"
    )
    source.add_argument(
        "--ffprobe-json",
        metavar="FILE",
        help="saved streams and optional frames, or - for stdin",
    )
    parser.add_argument(
        "--mpv-socket",
        metavar="PATH",
        help="read color tags from a running mpv's local IPC socket (no media required)",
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
    if not (args.media or args.ffprobe_json or args.mpv_socket):
        parser.error("provide media, --ffprobe-json or --mpv-socket")
    if not 0 <= args.frames <= 256:
        parser.error("--frames must be between 0 and 256")
    if args.ffprobe_json == args.render_status == "-":
        parser.error("only one JSON input can use stdin")
    try:
        if args.ffprobe_json is not None:
            report_source(read_json(args.ffprobe_json), args.frames)
        elif args.media is not None:
            report_source(probe(args.media, args.frames), args.frames)
        mpv = None
        if args.mpv_socket:
            try:
                mpv = read_mpv(args.mpv_socket)
            except (OSError, TypeError, ValueError) as error:
                if args.render_status:
                    report_status(read_json(args.render_status))
                parser.error(f"mpv IPC query failed ({error})")
            report_mpv(mpv)
        if args.render_status:
            report_status(read_json(args.render_status), mpv)
    except subprocess.TimeoutExpired:
        parser.error("ffprobe timed out")
    except OSError as error:
        parser.error(error.strerror or str(error))
    except (TypeError, ValueError) as error:
        parser.error(str(error))
    if args.media or args.ffprobe_json:
        print("A short sample can miss metadata.")
    print(
        "File metadata and color tags do not prove RPU/EL processing or DV on the wire."
    )


if __name__ == "__main__":
    main()
