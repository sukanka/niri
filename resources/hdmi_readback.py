"""Read current HDMI output state without querying or changing driver settings."""

import re
from decimal import Decimal
from pathlib import Path

SYS_DRM = Path("/sys/class/drm")
NV_MODESET = Path("/proc/driver/nvidia-modeset")
DEBUG_DRI = Path("/sys/kernel/debug/dri")


def _blocks(text, headers):
    # Keep each record bounded, including inactive heads and unrelated connectors.
    parts = re.split(rf"(?m)^[ \t]*({headers})[ \t]*:[ \t]*(.*)$", text)
    return zip(parts[1::3], parts[2::3], parts[3::3])


def _field(text, key, sep=":"):
    values = re.findall(rf"(?m)^[ \t]*{key}[ \t]*{sep}(.*)$", text)
    if len(values) > 1:
        raise ValueError("ambiguous readback field")
    return values[0].strip() if values else ""


def _nv_records(text, record):
    device = port = ""
    for key, value, body in _blocks(text, rf"deviceId|connector|{record}"):
        value = value.strip()
        if key == "deviceId":
            device, port = value, ""
        elif key == "connector":
            port = value
        elif device.isdecimal():
            yield (device, value), port, body


def _nv_target(edid, dpys):
    if (
        len(edid) < 128
        or len(edid) % 128
        or not edid.startswith(b"\x00\xff\xff\xff\xff\xff\xff\x00")
        or len(edid) < (1 + edid[126]) * 128
    ):
        return None

    matches = []
    for identity, port, body in _nv_records(dpys, "dpy"):
        label = identity[1]
        if not re.fullmatch(r"HDMI-[0-9]+", port):
            continue
        if label != port and not label.endswith(f" ({port})"):
            continue
        fields = re.split(r"(?m)^[ \t]*edid[ \t]*:", body)
        if len(fields) != 2:
            continue
        # NVKMS may include more extension blocks than DRM (e.g. 384 vs 256 bytes).
        data = bytes.fromhex(fields[1])
        if len(data) % 128 == 0 and data.startswith(edid):
            matches.append(identity)
    return matches[0] if len(matches) == 1 else None


def _same_mode(value, mode):
    match = re.fullmatch(r"(\d+)\s*x\s*(\d+)\s*@\s*(\d+(?:\.\d{1,4})?)\s*Hz", value)
    if not match:
        return False
    # NVKMS prints 0.1 mHz units, niri reports integer mHz. No relative tolerance.
    return (
        int(match[1]) == mode["width"]
        and int(match[2]) == mode["height"]
        and abs(Decimal(match[3]) * 1000 - mode["refresh_rate"]) <= 1
    )


def _nvidia(card, name, mode):
    edid = (SYS_DRM / f"{card}-{name}" / "edid").read_bytes()
    target = _nv_target(edid, (NV_MODESET / "dpys").read_text())
    if target is None:
        return {}
    path = NV_MODESET / "heads"
    heads = _nv_records(path.read_text(), r"head [0-9]+")
    matches = [body for identity, _, body in heads if identity == target]
    if len(matches) != 1 or not _same_mode(_field(matches[0], "mode"), mode):
        return {}

    body = matches[0]
    protocol = _field(body, "protocol")
    if protocol not in ("HDMI FRL", "HDMI FRL (DSC)", "TMDS"):
        return {}
    result = {
        "source": str(path),
        "frl": protocol != "TMDS",
        "dsc": protocol.endswith(" (DSC)"),
    }
    depth = re.fullmatch(
        r"(\d{2})bpp (4:4:4|4:2:2|4:2:0)(?: \((?:hw|sw)\))?", _field(body, "depth")
    )
    if depth:
        bpp, chroma = int(depth[1]), depth[2]
        # NVKMS represents 4:2:0 with the same pixel-depth enums as 4:4:4.
        depths = (
            {16: 8, 20: 10, 24: 12}
            if chroma == "4:2:2"
            else {18: 6, 24: 8, 30: 10, 36: 12}
        )
        if bpp in depths:
            result.update(bpc=depths[bpp], chroma=chroma)
            # 4:4:4 alone cannot distinguish RGB from YCbCr444.
            result["format"] = {"4:2:2": "YCbCr422", "4:2:0": "YCbCr420"}.get(chroma)
    return result


def _amdgpu(card, name):
    root = DEBUG_DRI / card[4:]
    records = list(_blocks((root / "state").read_text(), r"\w+\[[0-9]+\]"))
    bindings = [
        _field(body, "crtc", "=")
        for key, label, body in records
        if key.startswith("connector[") and label.strip() == name
    ]
    if len(bindings) != 1 or not re.fullmatch(r"crtc-[0-9]+", bindings[0]):
        return {}
    crtc = bindings[0]
    active = [
        _field(body, "active", "=")
        for key, label, body in records
        if key.startswith("crtc[") and label.strip() == crtc
    ]
    if active != ["1"]:
        return {}
    path = root / crtc / "amdgpu_current_bpc"
    current = _field(path.read_text(), "Current")
    if current in ("6", "8", "10", "12", "16"):
        return {"bpc": int(current), "source": str(path)}
    return {}


def physical_link(driver, card, name, mode) -> dict:
    """Read one HDMI output. Refresh is in mHz. Unverified fields stay None."""
    link = dict.fromkeys(("bpc", "format", "frl", "dsc"))
    if (
        not isinstance(card, str)
        or not re.fullmatch(r"card[0-9]+", card)
        or not isinstance(name, str)
        or not re.fullmatch(r"HDMI-[AB]-[0-9]+", name)
        or not isinstance(mode, dict)
        or not all(
            type(mode.get(k)) is int and mode[k] > 0
            for k in ("width", "height", "refresh_rate")
        )
    ):
        return link
    try:
        if driver == "nvidia-drm":
            link.update(_nvidia(card, name, mode))
        elif driver == "amdgpu":
            link.update(_amdgpu(card, name))
    except (OSError, ValueError):
        pass
    return link
