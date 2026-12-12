"""Read the atomic DRM state of the CRTC bound to one connector."""

import re


def _records(table):
    parts = re.split(r"(?m)^[ \t]*([0-9]+[ \t]+[0-9]+[ \t]+.*)$", table)
    for row, body in zip(parts[1::2], parts[2::2]):
        yield row.split(), body


def _property(body, name):
    # A missing value must not consume the next property's value.
    parts = re.split(r"(?m)^[ \t]*[0-9]+[ \t]+(.+):[ \t]*$", body)
    blocks = [b for key, b in zip(parts[1::2], parts[2::2]) if key == name]
    if len(blocks) != 1:
        return None
    values = re.findall(r"(?m)^[ \t]*value:(.*)$", blocks[0])
    return values[0].strip() if len(values) == 1 else None


def _binding(text, name, connector_id):
    tables = re.split(r"(?m)^[ \t]*(Connectors|CRTCs|Planes):[ \t]*$", text)
    if tables[1::2] not in (["Connectors", "CRTCs"], ["Connectors", "CRTCs", "Planes"]):
        return {}

    # Reject a reused ID or name as well as duplicate rows during hotplug.
    matches = [
        (row, props)
        for row, props in _records(tables[2])
        if row[0] == connector_id or row[3:4] == [name]
    ]
    if len(matches) != 1:
        return {}
    row, props = matches[0]
    if row[0] != connector_id or row[2:4] != ["connected", name]:
        return {}

    bound = _property(props, "CRTC_ID")
    if bound == "0":
        return {"active": False}
    if not bound or not re.fullmatch(r"[1-9][0-9]{0,9}", bound):
        return {}
    crtcs = [props for row, props in _records(tables[4]) if row[0] == bound]
    if len(crtcs) != 1:
        return {}
    flags = {"0": False, "1": True}
    active = flags.get(_property(crtcs[0], "ACTIVE"))
    vrr = flags.get(_property(crtcs[0], "VRR_ENABLED")) if active else None
    return {"crtc_id": int(bound), "active": active, "vrr_enabled": vrr}


def parse_crtc(text, name, connector_id):
    result = dict.fromkeys(("active", "vrr_enabled", "crtc_id"))
    result.update(_binding(text, name, str(connector_id)))
    return result
