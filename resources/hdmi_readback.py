"""Read current HDMI output state without querying or changing driver settings."""

import re
from decimal import Decimal
from pathlib import Path

SYS_DRM = Path("/sys/class/drm")
NV_GPUS = Path("/proc/driver/nvidia/gpus")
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


def _sole_nvidia_gpu(card):
    # Neither the DRM index nor the NVIDIA device minor identifies an RM instance.
    pci = (SYS_DRM / card / "device").resolve(strict=True).name
    return (
        re.fullmatch(r"[0-9a-f]{4,8}:[0-9a-f]{2}:[01][0-9a-f]\.[0-7]", pci)
        and list(NV_GPUS.iterdir()) == [NV_GPUS / pci]
        and (NV_GPUS / pci).is_dir()
    )


def _nv_device(path):
    devices = list(_blocks(path.read_text(), "deviceId"))
    if len(devices) != 1 or not devices[0][1].strip().isdecimal():
        raise ValueError("expected one NVKMS device")
    _, device, body = devices[0]
    return device.strip(), body


def _nv_target(edid, dpys):
    if (
        len(edid) < 128
        or len(edid) % 128
        or not edid.startswith(b"\x00\xff\xff\xff\xff\xff\xff\x00")
        or len(edid) < (1 + edid[126]) * 128
    ):
        return None

    matches = []
    port = ""
    for key, label, body in _blocks(dpys, "connector|dpy"):
        label = label.strip()
        if key == "connector":
            port = label
            continue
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
            matches.append(label)
    return matches[0] if len(matches) == 1 else None


def _same_mode(value, mode, sections):
    match = re.fullmatch(r"(\d+)\s*x\s*(\d+)\s*@\s*(\d+(?:\.\d{1,4})?)\s*Hz", value)
    if not match:
        return False
    # NVKMS prints 0.1 mHz units, niri reports integer mHz. No relative tolerance.
    return (
        int(match[1]) * sections == mode["width"]
        and int(match[2]) == mode["height"]
        and abs(Decimal(match[3]) * 1000 - mode["refresh_rate"]) <= 1
    )


def _nvidia(card, name, mode):
    if not _sole_nvidia_gpu(card):
        return {}
    device, dpys = _nv_device(NV_MODESET / "dpys")
    edid = (SYS_DRM / f"{card}-{name}" / "edid").read_bytes()
    target = _nv_target(edid, dpys)
    if target is None:
        return {}
    path = NV_MODESET / "heads"
    head_device, heads = _nv_device(path)
    if head_device != device:
        return {}
    matches = [
        (key, body.strip())
        for key, label, body in _blocks(heads, r"head [0-9]+")
        if label.strip() == target
    ]
    if len(matches) not in (1, 2):
        return {}
    key, body = matches[0]
    if len(matches) == 2:
        # NVKMS 2Heads1OR splits width and pixel clock equally, preserving Hz.
        # GetFree2Heads1ORHeadsMask permits only these hardware pairs.
        other_key, other_body = matches[1]
        if {key, other_key} not in (
            {"head 0", "head 1"},
            {"head 2", "head 3"},
        ) or body != other_body:
            return {}
    if not _same_mode(_field(body, "mode"), mode, len(matches)):
        return {}
    protocol = _field(body, "protocol")
    if protocol not in ("HDMI FRL", "HDMI FRL (DSC)", "TMDS"):
        return {}
    result = {
        "source": str(path),
        "frl": protocol != "TMDS",
        "dsc": protocol.endswith(" (DSC)"),
    }
    # The NVKMS string (including "None") is independent of DRM VRR_ENABLED.
    if vrr := _field(body, "vrr mode"):
        result["vrr_mode"] = vrr
    depth_text = _field(body, "depth")
    depth = re.fullmatch(
        r"(\d{2})bpp (4:4:4|4:2:2|4:2:0)(?: \((?:hw|sw)\))?", depth_text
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
    # nvHdmiFrlQueryConfigOneColorFormatAndBpc requires DSC or hardware 4:2:0.
    if len(matches) == 2 and (
        not result["frl"]
        or "bpc" not in result
        or not (result["dsc"] or depth_text.endswith("4:2:0 (hw)"))
    ):
        return {}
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
