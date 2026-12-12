#!/usr/bin/env python3
"""Observe 3840x2160 mode, submitted VRR and committed HDR changes without switching outputs."""

import argparse
import json
import subprocess
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import groupby, pairwise, zip_longest
from pathlib import Path

RATES = {59940: "59.94", 119880: "119.88", 240000: "240"}
SIGNALS = ("sdr", "hdr10", "ll-dv")
MATRIX = [
    f"{rate}/{vrr}/{signal}"
    for rate in RATES.values()
    for vrr in ("off", "on")
    for signal in SIGNALS
]


def query(command):
    return json.loads(
        subprocess.check_output(
            ["niri", "msg", "--json", command], stdin=subprocess.DEVNULL, timeout=3
        )
    )


def sample(name, readback=False):
    outputs = query("outputs")
    statuses = query("render-status")
    if not isinstance(outputs, dict) or not isinstance(statuses, list):
        raise TypeError("unexpected niri IPC reply")
    output = outputs.get(name)
    matches = [s for s in statuses if isinstance(s, dict) and s.get("name") == name]
    if len(matches) > 1:
        raise ValueError(f"ambiguous render-status for {name}")
    # Keep enough IPC data to re-evaluate the sample without recording monitor serials.
    if output is not None:
        if not isinstance(output, dict) or output.get("name") != name:
            raise ValueError(f"invalid outputs entry for {name}")
        keys = ("name", "modes", "current_mode", "vrr_supported", "vrr_enabled")
        output = {key: output[key] for key in keys if key in output}
    item = {"output": output, "render_status": matches[0] if matches else None}
    if readback:
        if __package__:
            from .hdmi_probe import probe
        else:
            from hdmi_probe import probe

        item["readback"] = probe(name)
    item["time_ns"] = time.time_ns()
    return item


def capture(name, count, interval, readback=False):
    samples = []
    for i in range(count):
        if i:
            time.sleep(interval)
        samples.append(sample(name, readback))
    return {"output": name, "samples": samples}


def read_capture(path):
    if path == "-":
        return json.load(sys.stdin)
    return json.loads(Path(path).read_text(encoding="utf-8"))


@dataclass(frozen=True)
class Reading:
    state: str
    detail: str
    fallback_from: str = ""
    warning: str = ""
    evidence: str = ""


def as_dict(value):
    return value if isinstance(value, dict) else {}


def scanout_node(item):
    node = as_dict(item.get("render_status")).get("scanout_node")
    return node if isinstance(node, str) and node.strip() else None


def timing(mode):
    mode = as_dict(mode)
    values = mode.get("width"), mode.get("height"), mode.get("refresh_rate")
    return values if all(type(v) is int for v in values) else None


def readback_status(data, node, mode, vrr, signal, link):
    data = as_dict(data)
    niri = as_dict(data.get("niri"))
    crtc = as_dict(data.get("crtc"))
    check = as_dict(data.get("check")).get("status")
    physical = as_dict(data.get("physical"))

    # The probe samples niri again. A successful DRM check can belong to another state.
    issues = []
    if not node or niri.get("scanout_node") != node:
        issues.append("scanout_node")
    if timing(niri.get("mode")) != mode:
        issues.append("mode")
    if niri.get("committed_signal") != signal:
        issues.append("committed_signal")
    if niri.get("hdmi_link_mode") != link:
        issues.append("hdmi_link_mode")
    if crtc.get("active") is not True:
        issues.append("CRTC active")
    if crtc.get("vrr_enabled") is not vrr:
        issues.append("CRTC VRR")
    if check != "ok":
        issues.append("DRM check")

    def flag(value):
        return "yes" if value is True else "no" if value is False else "unknown"

    bpc = physical.get("bpc")
    fmt = physical.get("format")
    chroma = physical.get("chroma")
    bpc = bpc if type(bpc) is int and bpc > 0 else "unknown"
    fmt = fmt if isinstance(fmt, str) and fmt else "unknown"
    chroma = chroma if isinstance(chroma, str) and chroma else "unknown"
    frl = flag(physical.get("frl"))
    dsc = flag(physical.get("dsc"))
    if all(v == "unknown" for v in (bpc, fmt, chroma, frl, dsc)):
        issues.append("physical state")
    evidence = (
        f"HDMI readback DRM check={check or 'unknown'} "
        f"CRTC active={flag(crtc.get('active'))} VRR={flag(crtc.get('vrr_enabled'))} "
        f"physical bpc={bpc} format={fmt} chroma={chroma} FRL={frl} DSC active={dsc}"
    )
    return evidence, issues


def dv_444_status(item, reading):
    """Classify the DV EDID 4:4:4 depth without affecting the signalling verdict.

    Recordings from before the EDID fields existed, or without a physical link
    readback, stay unverified. A requested link such as "RGB 4:4:4 12 bpc" is
    never evidence of the actual depth.
    """
    status = as_dict(item.get("render_status"))
    if status.get("hdr_signal") != "ll-dv":
        return {"status": "n/a"}
    readback = item.get("readback")
    if not isinstance(readback, dict):
        return {"status": "unverified", "reason": "no HDMI readback"}
    check = as_dict(readback.get("check")).get("status")
    edid = as_dict(readback.get("edid"))
    physical = as_dict(readback.get("physical"))
    if as_dict(readback.get("niri")).get("committed_signal") != "ll-dv":
        return {"status": "unverified", "reason": "readback signal not LL-DV"}
    if not any(key.startswith("dv_") for key in edid):
        return {"status": "unverified", "reason": "DV EDID capability not recorded"}
    advertised = edid.get("dv_444_bpc")
    actual = physical.get("bpc")
    if check != "ok":
        return {"status": "unverified", "reason": "DRM signalling unconfirmed"}
    if edid.get("dv_low_latency_hdmi") is not True:
        return {"status": "unverified", "reason": "low-latency HDMI DV unconfirmed"}
    if advertised not in (10, 12):
        return {"status": "unverified", "reason": "DV EDID depth not declared"}
    if physical.get("chroma") != "4:4:4":
        return {"status": "unverified", "reason": "4:4:4 chroma unconfirmed"}
    if type(actual) is not int or actual <= 0:
        return {"status": "unverified", "reason": "link bit depth unconfirmed"}
    if reading.warning or reading.state not in MATRIX:
        return {
            "status": "unverified",
            "reason": "sample does not confirm the output state",
        }
    return {
        "status": "match" if advertised == actual else "mismatch",
        "advertised_bpc": advertised,
        "actual_bpc": actual,
    }


def observe(name, item, readback=False):
    output = item.get("output")
    status = item.get("render_status")
    for entry in (output, status):
        if entry is not None and (
            not isinstance(entry, dict) or entry.get("name") != name
        ):
            raise ValueError(f"sample does not match output {name}")
    if output is None:
        return Reading("unknown", "output absent")
    frame = status.get("last_frame") if status else None
    has_mode = isinstance(frame, dict) and "mode" in frame
    if not has_mode and "current_mode" in output and output["current_mode"] is None:
        return Reading("skipped", "output disabled")
    modes = output.get("modes")
    index = output.get("current_mode")
    if not (isinstance(modes, list) and type(index) is int and 0 <= index < len(modes)):
        return Reading("unknown", "invalid or missing current_mode")
    mode = timing(modes[index])
    if mode is None:
        return Reading("unknown", "incomplete mode")
    # outputs can already reflect a pending modeset. Older frames omit mode.
    if has_mode and timing(frame["mode"]) != mode:
        return Reading("unknown", "mode mismatch between outputs and submitted frame")
    width, height, rate = mode
    if (width, height) != (3840, 2160) or rate not in RATES:
        return Reading("skipped", f"{width}x{height} at {rate} mHz outside matrix")
    if not isinstance(frame, dict):
        return Reading("unknown", "no submitted frame for this output")
    vrr = status.get("vrr_enabled")
    if type(vrr) is not bool or type(output.get("vrr_enabled")) is not bool:
        return Reading("unknown", "missing VRR state")
    if output["vrr_enabled"] != vrr or (vrr and output.get("vrr_supported") is False):
        return Reading("unknown", "VRR mismatch between outputs and submitted frame")
    prefix = f"{RATES[rate]}/{'on' if vrr else 'off'}/"
    signal = status.get("hdr_signal")
    if status.get("hdr_enabled") is False and signal is None:
        signal = "sdr"
    elif status.get("hdr_enabled") is not True or signal not in ("hdr10", "ll-dv"):
        return Reading(
            "unknown", f"{prefix}missing or inconsistent committed HDR state"
        )

    hdr = as_dict(status.get("hdr_details"))
    requested = hdr.get("requested_signal")
    note = f"requested={requested or 'unknown'}"
    fallback_from = warning = ""
    if hdr.get("fallback_reason"):
        note += f" signal fallback={hdr['fallback_reason']}"
        if requested in ("hdr10", "ll-dv") and requested != signal:
            fallback_from = prefix + requested
        else:
            warning = "inconsistent signal fallback"
    elif signal != "sdr" and requested is not None and requested != signal:
        # SDR can be the normal idle state with HDR configured in auto mode.
        warning = "requested and committed signals differ, fallback unconfirmed"

    link = hdr.get("hdmi_link_mode")
    bpc = hdr.get("hdmi_requested_bpc")
    fmt = hdr.get("hdmi_requested_format")
    link_fallback = hdr.get("hdmi_link_fallback_reason")
    if signal == "ll-dv":
        if link == "automatic":
            note += " HDMI request=automatic"
            if bpc is not None or fmt is not None:
                warning = "automatic HDMI request has explicit fields"
        elif (
            link == "explicit"
            and type(bpc) is int
            and bpc > 0
            and isinstance(fmt, str)
            and fmt
        ):
            note += f" HDMI request=explicit {fmt} {bpc} bpc"
        else:
            note += " HDMI request=unknown"
            if link is not None:
                warning = "invalid HDMI request"
        if link_fallback:
            note += f" link fallback={link_fallback}"
            if link != "automatic":
                warning = "inconsistent HDMI link fallback"
    elif any(value is not None for value in (link, bpc, fmt, link_fallback)):
        warning = "LLDV link fields present on another signal"
    node = scanout_node(item)
    warnings = [warning] if warning else []
    matched = False
    if "readback" in item:
        evidence, issues = readback_status(
            item["readback"], node, mode, vrr, signal, link
        )
        matched = not issues
        if issues:
            warnings.append(
                "missing or mismatched readback fields: " + ", ".join(issues)
            )
    else:
        evidence = "IPC only, physical HDMI signal, format and bit depth=unknown  DSC active=unknown"
        if readback:
            warnings.append("missing HDMI readback")
        if not node:
            warnings.append("missing scanout_node")
    if not has_mode:
        if matched:
            note += " mode=output configuration confirmed by DRM readback"
        else:
            warnings.append("mode from output configuration only (not cross-checked)")
    return Reading(prefix + signal, note, fallback_from, ", ".join(warnings), evidence)


def report(name, captures, expected, readback=False):
    print(f"{name} 3840x2160  Hz/VRR/committed signal")
    print("Stable = at least two consecutive matching samples in one recording.")
    rows = defaultdict(Counter)
    observed = []
    switches = Counter()
    stable_switches = Counter()
    gaps = Counter()
    dv = Counter()
    dv_notes = Counter()
    link_fallbacks = 0
    node = None
    sources = set()
    previous_verified = False
    previous_time = -1
    verified = True
    for number, recording in enumerate(captures, 1):
        if not isinstance(recording, dict) or recording.get("output") != name:
            raise ValueError(f"recording {number} does not match output {name}")
        samples = recording.get("samples")
        if not isinstance(samples, list) or not samples:
            raise ValueError(f"recording {number} has no samples")
        # Partial recordings must not silently downgrade individual runs to IPC only.
        require_readback = readback or any(
            isinstance(item, dict) and "readback" in item for item in samples
        )
        readings = []
        for item in samples:
            if not isinstance(item, dict) or type(item.get("time_ns")) is not int:
                raise ValueError("missing sample timestamp")
            if item["time_ns"] <= previous_time:
                raise ValueError("samples must be in strictly increasing time order")
            previous_time = item["time_ns"]
            current = scanout_node(item)
            if current and node and current != node:
                raise ValueError(
                    f"{name} changed scanout_node from {node} to {current}"
                )
            node = current or node
            sources.add("readback" in item)
            reading = observe(name, item, require_readback)
            readings.append(reading)
            details = as_dict(as_dict(item.get("render_status")).get("hdr_details"))
            if details.get("hdmi_link_fallback_reason"):
                link_fallbacks += 1
            result = dv_444_status(item, reading)
            kind = result["status"]
            if kind != "n/a":
                dv[kind] += 1
            if kind == "mismatch":
                note = (
                    "LLDV 4:4:4 bit depth mismatch: EDID advertises "
                    f"{result['advertised_bpc']} bpc, link reports {result['actual_bpc']} bpc"
                )
                dv_notes["warning", note] += 1
            elif kind == "unverified":
                dv_notes[kind, result["reason"]] += 1

        first = True
        for reading, group in groupby(readings):
            count = sum(1 for _ in group)
            state = reading.state
            stable = state in MATRIX and count >= 2 and not reading.warning
            run_verified = stable and not reading.fallback_from
            verified = verified and run_verified
            result = "stable" if stable else "unverified"
            if state in MATRIX:
                rows[state]["committed"] += count
                rows[state][result] += 1
            if reading.fallback_from:
                rows[reading.fallback_from]["fallback"] += count
            print(f"#{number} x{count} {state} {result} {reading.detail}")
            if reading.evidence:
                print(f"  {reading.evidence}")
            if reading.warning:
                print(f"  warning: {reading.warning}")
            if not observed or observed[-1] != state:
                if observed and observed[-1] in MATRIX and state in MATRIX:
                    edge = (observed[-1], state)
                    if first:
                        gaps[edge] += 1
                    else:
                        switches[edge] += 1
                        if previous_verified and run_verified:
                            stable_switches[edge] += 1
                observed.append(state)
            first = False
            previous_verified = run_verified

    if len(sources) > 1:
        print("Warning: mixed IPC-only and HDMI readback samples")
        verified = False
    print(
        f"Matrix for {node or 'unknown GPU'} (committed/fallback samples, stable/unverified runs)"
    )
    for state in MATRIX:
        row = rows[state]
        summary = " ".join(f"{key}={value}" for key, value in row.items())
        print(f"  {state:<18} {summary or 'skipped (no sample)'}")
    if dv:
        print("DV EDID 4:4:4 bit depth (independent of the DRM signalling verdict)")
        print(
            f"  match={dv['match']} mismatch={dv['mismatch']} "
            f"unverified={dv['unverified']} samples"
        )
        for (kind, note), count in dv_notes.items():
            print(f"  {kind} x{count}: {note}")
    print(f"Observed switches={sum(switches.values())} within recordings")
    for (start, end), count in switches.items():
        confirmed = stable_switches[start, end]
        print(
            f"  {start} -> {end} x{count} stable={confirmed} unverified={count - confirmed}"
        )
    if gaps:
        print(
            "Between recordings, ordered endpoints only (transitions in gaps unobserved)"
        )
        for (start, end), count in gaps.items():
            print(f"  {start} -> {end} x{count}")
    if expected:
        for step, (want, got) in enumerate(zip_longest(expected, observed), 1):
            if want != got:
                print(f"FAIL step {step} expected {want or 'end'}, got {got or 'end'}")
                return 1
        if not verified:
            print("FAIL unverified run or signal fallback")
            return 1
        print(
            f"PASS {len(expected)} stable step{'s' if len(expected) != 1 else ''} "
            f"(mode, VRR and signal only). HDMI link fallback samples={link_fallbacks}. "
            f"DV 4:4:4 depth mismatch={dv['mismatch']} unverified={dv['unverified']} samples."
        )
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        allow_abbrev=False,
        epilog="With --sequence, each step needs two matching samples in one recording "
        "and a submitted mode or matching DRM readback. Only endpoint order is checked "
        "across recordings. Exit 1 on a mismatch, unverified run or signal fallback. "
        "Exit 2 on invalid input or sampling failure.",
    )
    parser.add_argument("--output", required=True, help="exact connector name")
    parser.add_argument(
        "--readback",
        action="store_true",
        help="sample HDMI driver state, or require saved readback for offline verification",
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--capture", action="store_true", help="write JSON to stdout")
    source.add_argument(
        "--evaluate",
        nargs="+",
        metavar="FILE",
        help="ordered recordings or - for stdin",
    )
    parser.add_argument(
        "--samples", type=int, help="live samples (default 3, max 1000)"
    )
    parser.add_argument(
        "--interval", type=float, help="seconds between samples (default 0.5)"
    )
    parser.add_argument(
        "--sequence",
        nargs="+",
        metavar="STATE",
        help="assert stable runs in order, e.g. 59.94/off/sdr 119.88/on/hdr10 240/on/ll-dv, "
        "or all for all 18 states in printed matrix order",
    )
    parser.add_argument(
        "--cycles", type=int, default=1, help="repeat the expected sequence"
    )
    args = parser.parse_args(argv)
    if not args.output.strip():
        parser.error("--output cannot be empty")
    if args.evaluate and (args.samples is not None or args.interval is not None):
        parser.error("--samples and --interval are for live sampling only")
    if args.samples is not None and not 1 <= args.samples <= 1000:
        parser.error("--samples must be between 1 and 1000")
    if args.interval is not None and not 0.01 <= args.interval <= 60:
        parser.error("--interval must be between 0.01 and 60 seconds")
    sequence = MATRIX if args.sequence == ["all"] else args.sequence or []
    if any(state not in MATRIX for state in sequence) or (args.capture and sequence):
        parser.error("use --sequence with valid matrix states in report mode")
    if any(a == b for a, b in pairwise(sequence)):
        parser.error("consecutive --sequence states must differ")
    if not 1 <= args.cycles <= 1000 or (args.cycles > 1 and len(sequence) < 2):
        parser.error(
            "--cycles requires 1..1000 and at least two states for repeated switching"
        )
    # A closed cycle A B A followed by A B A has only one observable A at the join.
    expected = [state for state, _ in groupby(sequence * args.cycles)]
    try:
        if args.evaluate:
            recordings = (read_capture(path) for path in args.evaluate)
        else:
            recording = capture(
                args.output, args.samples or 3, args.interval or 0.5, args.readback
            )
            if args.capture:
                print(json.dumps(recording))
                return 0
            recordings = [recording]
        return report(args.output, recordings, expected, args.readback)
    except (
        ImportError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
        subprocess.SubprocessError,
    ) as error:
        parser.error(str(error))


if __name__ == "__main__":
    sys.exit(main())
