#!/usr/bin/env python3
"""Read one niri HDMI output and compare its committed signal with DRM properties."""

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

if __package__:
    from .hdmi_crtc import parse_crtc
    from .hdmi_readback import physical_link
else:
    from hdmi_crtc import parse_crtc
    from hdmi_readback import physical_link

SYS_DRM = Path("/sys/class/drm")
VSIF = "NV_HDMI_VSIF_METADATA"
HDR = "HDR_OUTPUT_METADATA"
FORMAT = "NV_CONNECTOR_COLOR_FORMAT"
BPC = "NV_CONNECTOR_OUTPUT_BPC"
COLOR = "Colorspace"


def query(*args):
    try:
        result = subprocess.run(
            args,
            check=False,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=5,
            env={**os.environ, "LC_ALL": "C"},
        )
    except subprocess.TimeoutExpired:
        raise ValueError(f"{args[0]} timed out") from None
    if result.returncode:
        raise ValueError(f"{args[0]} exited with status {result.returncode}")
    return result.stdout.decode(errors="replace")


def niri_output(name):
    if not re.fullmatch(r"HDMI-[AB]-[0-9]+", name):
        raise ValueError("expected an HDMI connector name such as HDMI-A-1")
    outputs = json.loads(query("niri", "msg", "--json", "outputs"))
    output = outputs.get(name) if isinstance(outputs, dict) else None
    if not isinstance(output, dict) or output.get("name") != name:
        raise ValueError(f"{name} missing from niri outputs")
    index, modes = output.get("current_mode"), output.get("modes")
    if index is None:
        raise ValueError(f"{name} is disabled or has no current mode")
    if (
        type(index) is not int
        or not isinstance(modes, list)
        or not 0 <= index < len(modes)
    ):
        raise ValueError("invalid niri current mode")
    mode = modes[index]
    fields = ("width", "height", "refresh_rate")
    if not isinstance(mode, dict) or not all(type(mode.get(k)) is int for k in fields):
        raise ValueError("invalid niri mode details")

    rows = json.loads(query("niri", "msg", "--json", "render-status"))
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise ValueError("invalid niri render-status")
    matches = [row for row in rows if row.get("name") == name]
    if len(matches) != 1:
        raise ValueError(f"no unique render-status for {name}")
    row = matches[0]
    node = row.get("scanout_node")
    if not isinstance(node, str) or not re.fullmatch(r"/dev/dri/card[0-9]+", node):
        raise ValueError(f"no DRM scanout_node for {name}")
    frame = row.get("last_frame")
    submitted = frame.get("mode") if isinstance(frame, dict) else None
    if submitted is not None and (
        not isinstance(submitted, dict)
        or any(submitted.get(k) != mode[k] for k in fields)
    ):
        raise ValueError("niri output mode differs from last submitted frame")
    signal = row.get("hdr_signal")
    if signal is None and row.get("hdr_enabled") is False:
        signal = "sdr"
    details = row.get("hdr_details")
    if details is None:
        details = {}
    if not isinstance(details, dict):
        raise TypeError("invalid niri hdr_details")
    return {
        "scanout_node": node,
        "mode": {k: mode[k] for k in fields},
        "committed_signal": signal if isinstance(frame, dict) else None,
        "vrr_enabled": row.get("vrr_enabled"),
        "mode_submitted": submitted is not None,
        "requested_signal": details.get("requested_signal"),
        "hdmi_link_mode": details.get("hdmi_link_mode"),
        "hdmi_requested_bpc": details.get("hdmi_requested_bpc"),
        "hdmi_requested_format": details.get("hdmi_requested_format"),
        "framebuffer_format": details.get("framebuffer_format"),
        "max_bpc": output.get("max_bpc"),
    }


def decode_blob(name, data):
    blob = {"length": len(data), "hex": data.hex()}
    if name == VSIF and len(data) >= 3:
        blob["oui"] = data[2::-1].hex("-").upper()
        if data.startswith(b"\x46\xd0\x00") and len(data) >= 4:
            blob["low_latency"] = bool(data[3] & 1)
            blob["dv_signal"] = bool(data[3] & 2)
    if name == HDR and data:
        # Linux struct hdr_output_metadata includes a u32 type and two padding bytes.
        blob["pq_type1"] = len(data) == 32 and data.startswith(b"\0\0\0\0\x02\0")
    return blob


def parse_modetest(text, name, connector_id):
    # Bound each connector before looking at properties, including disconnected rows.
    rows = re.split(
        r"(?m)^[ \t]*(\d+\s+\d+\s+(?:connected|disconnected|unknown)\s+\S+).*$", text
    )
    matches = []
    for header, block in zip(rows[1::2], rows[2::2]):
        number, _, state, connector = header.split()
        if connector == name:
            matches.append((number, state, block))
    if len(matches) != 1 or matches[0][:2] != (connector_id, "connected"):
        raise ValueError(
            f"modetest could not verify connected {name} (id {connector_id})"
        )
    parts = re.split(r"(?m)^[ \t]*\d+[ \t]+([^:\n]+):[ \t]*$", matches[0][2])
    props = {}
    for key, body in zip(parts[1::2], parts[2::2]):
        header, sep, value = body.partition("value:")
        if not sep:
            continue
        if key in (VSIF, HDR):
            # An empty value is a cleared blob. Missing or undecodable values stay unknown.
            try:
                props[key] = decode_blob(key, bytes.fromhex(value))
            except ValueError:
                continue
        elif key in (COLOR, FORMAT, BPC):
            # Enum IDs are driver-specific. Even '12' in '12=4' is a label.
            enums = {
                number: label for label, number in re.findall(r"(\S+)=(\d+)", header)
            }
            props[key] = enums.get(value.strip())
    return props


def check_signal(signal, props):
    errors, unknown = [], []
    if signal not in ("ll-dv", "hdr10", "sdr"):
        unknown.append("niri committed signal")
    else:
        unknown.extend(key for key in (VSIF, HDR, COLOR) if props.get(key) is None)
        vsif, hdr, color = (props.get(key) for key in (VSIF, HDR, COLOR))
        expected = "Default" if signal == "sdr" else "BT2020_RGB"
        if color is not None and color != expected:
            errors.append(f"expected Colorspace={expected}")
        if vsif is not None:
            if signal == "ll-dv":
                if vsif["length"] != 27:
                    errors.append(f"expected 27-byte {VSIF}")
                if vsif.get("oui") != "00-D0-46":
                    errors.append("expected Dolby OUI 00-D0-46")
                elif not (vsif.get("low_latency") and vsif.get("dv_signal")):
                    errors.append("expected low-latency and DV signal bits")
            elif vsif["length"]:
                errors.append(f"{VSIF} not cleared")
        if hdr is not None:
            if signal == "hdr10" and not hdr.get("pq_type1"):
                errors.append(f"expected PQ type 1 {HDR}")
            elif signal != "hdr10" and hdr["length"]:
                errors.append(f"{HDR} not cleared")
    status = "mismatch" if errors else "unknown" if unknown else "ok"
    return {"status": status, "mismatches": errors, "unknown": unknown}


def _dv_v2(text):
    # Deep Color, ALLM and compressed transport belong to other CTA blocks.
    parts = re.split(r"(?m)^[ \t]*([^:\n]+):[ \t]*$", text)
    blocks = [
        body
        for title, body in zip(parts[1::2], parts[2::2])
        if title == "Vendor-Specific Video Data Block (Dolby), OUI 00-D0-46"
    ]
    if len(blocks) != 1:
        return {}

    def field(key):
        values = re.findall(rf"(?m)^[ \t]*{key}:(.*)$", blocks[0])
        return values[0].strip() if len(values) == 1 else None

    if field("Version") not in ("2", "2 (12 bytes)"):
        return {}
    interface = re.fullmatch(
        r"(?:Standard \+ )?Low-Latency( \+ Low-Latency-HDMI)?", field("Interface") or ""
    )
    depth = field("Supports 10b 12b 444")
    bpc = {"10 bit": 10, "12 bit": 12}.get(depth)
    return {
        "dv_version": 2,
        "dv_low_latency": True if interface else None,
        "dv_low_latency_hdmi": bool(interface[1]) if interface else None,
        "dv_444_supported": True
        if bpc
        else False
        if depth == "Not supported"
        else None,
        "dv_444_bpc": bpc,
    }


def parse_edid(text):
    def field(pattern):
        match = re.search(r"(?m)^[ \t]*" + pattern, text)
        return match[1] if match else None

    def frl(prefix):
        line = field(prefix + r"Max Fixed Rate Link: (.+)") or ""
        rates = re.findall(r"(\d+) Gbps(?: per lane)? on (\d+) lanes", line)
        return max((int(rate) * int(lanes) for rate, lanes in rates), default=None)

    return {
        "max_frl_gbps": frl(""),
        "dsc_version": field(r"Supports VESA DSC (\S+) compression"),
        "dsc_max_frl_gbps": frl("DSC "),
        "dsc_max_slices": int(field(r"DSC Max Slices: up to (\d+)") or 0) or None,
        "vrr_min_hz": int(field(r"VRRmin: (\d+) Hz") or 0) or None,
        "vrr_max_hz": int(field(r"VRRmax: (\d+) Hz") or 0) or None,
        **_dv_v2(text),
    }


def check_dv_444(signal, check, edid, physical):
    advertised = edid.get("dv_444_bpc")
    actual = physical.get("bpc")
    # A concrete link depth below or above the advertised one is a mismatch,
    # including 6 or 8 bpc. Only missing or invalid evidence stays unknown.
    if (
        signal != "ll-dv"
        or check["status"] != "ok"
        or edid.get("dv_low_latency_hdmi") is not True
        or advertised not in (10, 12)
        or physical.get("chroma") != "4:4:4"
        or type(actual) is not int
        or actual <= 0
    ):
        return {"status": "unknown"}
    return {
        "status": "match" if advertised == actual else "mismatch",
        "advertised_bpc": advertised,
        "actual_bpc": actual,
    }


def rgb_4k240():
    # Optimistic bounds: active pixels only, with only 16b/18b coding deducted.
    active = {str(b): 3840 * 2160 * 240 * 3 * b / 1e9 for b in (8, 10, 12)}
    ceiling = 48 * 16 / 18
    return {
        "active_gbps_by_bpc": active,
        "frl48_payload_ceiling_gbps": ceiling,
        "requires_dsc_at_frl48": min(active.values()) > ceiling,
    }


def probe(name):
    niri = niri_output(name)
    node = niri["scanout_node"]
    card = Path(node).name
    connector = SYS_DRM / f"{card}-{name}"
    driver = connector_id = None
    props = dict.fromkeys((COLOR, FORMAT, BPC, VSIF, HDR))
    warnings = []
    crtc = dict.fromkeys(("active", "vrr_enabled", "crtc_id"))
    try:
        driver = (SYS_DRM / card / "device/driver").readlink().name
        if driver == "nvidia":
            driver = "nvidia-drm"
        connector_id = (connector / "connector_id").read_text().strip()
        text = query("modetest", "-M", driver, "-D", node, "-a", "-c", "-p")
        props.update(parse_modetest(text.partition("\nCRTCs:")[0], name, connector_id))
        crtc = parse_crtc(text, name, connector_id)
    except (OSError, ValueError) as error:
        warnings.append(f"DRM query failed ({error})")
    try:
        edid = query("edid-decode", str(connector / "edid"))
    except (OSError, ValueError) as error:
        edid = ""
        warnings.append(f"EDID unavailable ({error})")
    active = crtc["active"] is True and niri["committed_signal"] is not None
    if not active:
        warnings.append("No confirmed active CRTC and submitted frame")
    if crtc["vrr_enabled"] is not None and niri["vrr_enabled"] != crtc["vrr_enabled"]:
        warnings.append("DRM VRR_ENABLED differs from niri's last submitted frame")
    signal = niri["committed_signal"] if active else None
    check = check_signal(signal, props)
    physical = (
        physical_link(driver, card, name, niri["mode"])
        if active
        else dict.fromkeys(("bpc", "format", "frl", "dsc"))
    )
    caps = parse_edid(edid)
    dv = check_dv_444(signal, check, caps, physical)
    if dv["status"] == "mismatch":
        warnings.append(
            "Warning — LLDV 4:4:4 bit depth mismatch. "
            f"Dolby Vision EDID advertises {dv['advertised_bpc']} bpc, "
            f"the active HDMI link reports {dv['actual_bpc']} bpc."
        )
    return {
        "output": name,
        "niri": niri,
        "driver": driver,
        "connector_id": connector_id,
        "drm": props,
        "crtc": crtc,
        "check": check,
        "physical": physical,
        "edid": caps,
        "dv_444_check": dv,
        "rgb_4k240": rgb_4k240(),
        "warnings": warnings,
    }


def show(report):
    def value(v):
        return "unknown" if v is None else v

    def fields(data, *keys):
        return " ".join(f"{key}={value(data.get(key))}" for key in keys or data)

    niri, drm, check = report["niri"], report["drm"], report["check"]
    mode = niri["mode"]
    print(
        f"{report['output']} on {niri['scanout_node']} ({value(report['driver'])}, "
        f"connector {value(report['connector_id'])})  {mode['width']}x{mode['height']} "
        f"@ {mode['refresh_rate'] / 1000:g} Hz"
    )
    print(
        "niri",
        fields(
            niri,
            "committed_signal",
            "requested_signal",
            "framebuffer_format",
            "max_bpc",
        ),
    )
    if niri["hdmi_link_mode"] == "automatic":
        print("HDMI request automatic (driver selects format and bit depth)")
    elif niri["committed_signal"] == "ll-dv":
        print(
            "HDMI request",
            fields(
                niri, "hdmi_link_mode", "hdmi_requested_format", "hdmi_requested_bpc"
            ),
        )
    print("DRM CRTC", fields(report["crtc"]))
    print("DRM committed", fields(drm, COLOR, FORMAT, BPC))
    for key in (VSIF, HDR):
        blob = drm.get(key)
        description = "unknown" if blob is None else "cleared"
        if blob and blob["length"]:
            description = fields(blob)
        print(f"  {key} {description}")
    print(f"DRM signalling check = {check['status']}")
    for message in check["mismatches"]:
        print(f"  mismatch — {message}")
    if check["unknown"]:
        print("  unverified — " + ", ".join(check["unknown"]))
    print("Physical HDMI (driver readback)", fields(report["physical"]))
    print("EDID advertised", fields(report["edid"]))
    dv = report["dv_444_check"]
    if dv["status"] == "match":
        print(f"LLDV 4:4:4 bit depth matches the EDID ({dv['actual_bpc']} bpc)")
    estimate = report["rgb_4k240"]
    rates = ", ".join(
        f"{b} bpc {g:.2f}" for b, g in estimate["active_gbps_by_bpc"].items()
    )
    print(f"3840x2160 @ 240 Hz RGB 4:4:4 (active pixels only) {rates} Gbps")
    print(
        f"  FRL48 carries at most {estimate['frl48_payload_ceiling_gbps']:.2f} Gbps "
        "after 16b/18b coding. These modes require DSC on FRL48."
    )
    for warning in report["warnings"]:
        print(f"  {warning}")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Exit 0 for consistent DRM signalling, 1 for a mismatch, 2 if unverified.",
    )
    parser.add_argument(
        "--output", required=True, help="niri HDMI connector, e.g. HDMI-A-1"
    )
    parser.add_argument(
        "--json", action="store_true", help="emit JSON (null means unknown)"
    )
    args = parser.parse_args(argv)
    try:
        report = probe(args.output)
    except (OSError, TypeError, ValueError) as error:
        if args.json:
            print(json.dumps({"output": args.output, "error": str(error)}))
        else:
            print(f"HDMI probe failed ({error})", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        show(report)
    return {"ok": 0, "mismatch": 1, "unknown": 2}[report["check"]["status"]]


if __name__ == "__main__":
    sys.exit(main())
