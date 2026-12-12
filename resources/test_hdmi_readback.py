"""Offline checks for hdmi_readback. Run with python3 -B resources/test_hdmi_readback.py."""

import unittest
from pathlib import Path
from unittest.mock import patch

if __package__:
    from . import hdmi_readback as readback
else:
    import hdmi_readback as readback


MODE = {"width": 3840, "height": 2160, "refresh_rate": 119880}
UNKNOWN = {"bpc": None, "format": None, "frl": None, "dsc": None}
EDID_PATH = readback.SYS_DRM / "card7-HDMI-A-1" / "edid"
DPYS = readback.NV_MODESET / "dpys"
HEADS = readback.NV_MODESET / "heads"
DRI = readback.DEBUG_DRI / "7"
BPC = DRI / "crtc-2" / "amdgpu_current_bpc"


def block(data):
    return data.ljust(127, b"\0") + bytes([-sum(data) % 256])


BASE = block(bytes.fromhex("00 ff ff ff ff ff ff 00").ljust(126, b"\0") + b"\1")
EDID = BASE + block(b"\2\3")
OTHER = BASE + block(b"\2\4")


def display(port="HDMI-9", data=EDID):
    rows = "\n".join(
        "    " + data[i : i + 16].hex(" ") for i in range(0, len(data), 16)
    )
    return f""" connector                   : {port}
  dpy                        : Example Panel ({port})
   vrr capability            : AdaptiveSync
   edid                      :
{rows}
"""


def head(port="HDMI-9", protocol="HDMI FRL", depth="30bpp 4:4:4"):
    return f""" head 3                      : Example Panel ({port})
  protocol                   : {protocol}
  mode                       : 3840 x 2160 @ 119.8798 Hz
  depth                      : {depth}
  vrr mode                   : Gaming
"""


GPU = "deviceId                     : 02\n"
STATE = """crtc[11]: crtc-0
    active=1
crtc[48]: crtc-2
    active=1
connector[77]: HDMI-A-10
    crtc=crtc-0
connector[78]: HDMI-A-1
    crtc=crtc-2
    max_requested_bpc=12
    output_format=RGB
connector[79]: DP-1
    crtc=crtc-0
"""


class ReadbackTests(unittest.TestCase):
    def setUp(self):
        self.files = {
            EDID_PATH: EDID,
            DPYS: GPU + display(data=EDID + block(b"\x70")),
            HEADS: GPU + " head 0 : inactive\n" + head(),
            DRI / "state": STATE,
            BPC: "Current: 10\nMaximum: 12\n",
        }

        def read(path):
            value = self.files[path]
            if isinstance(value, OSError):
                raise value
            return value

        for method in ("read_text", "read_bytes"):
            patcher = patch.object(Path, method, read)
            patcher.start()
            self.addCleanup(patcher.stop)

    def link(self, driver="nvidia-drm", card="card7", name="HDMI-A-1", mode=MODE):
        return readback.physical_link(driver, card, name, mode)

    def test_extended_edid_and_no_rgb_assumption(self):
        self.assertEqual(
            self.link(),
            {
                "bpc": 10,
                "format": None,
                "chroma": "4:4:4",
                "frl": True,
                "dsc": False,
                "source": str(HEADS),
            },
        )

    def test_depth_is_not_always_three_times_bpc(self):
        for depth, bpc, chroma, fmt in (
            ("36bpp 4:4:4", 12, "4:4:4", None),
            ("16bpp 4:2:2", 8, "4:2:2", "YCbCr422"),
            ("20bpp 4:2:2", 10, "4:2:2", "YCbCr422"),
            ("24bpp 4:2:2", 12, "4:2:2", "YCbCr422"),
            ("30bpp 4:2:0 (hw)", 10, "4:2:0", "YCbCr420"),
            ("24bpp 4:2:0 (sw)", 8, "4:2:0", "YCbCr420"),
        ):
            with self.subTest(depth=depth):
                self.files[HEADS] = GPU + head(depth=depth, protocol="HDMI FRL (DSC)")
                link = self.link()
                self.assertEqual(
                    (link["bpc"], link["chroma"], link["format"]), (bpc, chroma, fmt)
                )
                self.assertIs(link["dsc"], True)
                self.assertIs(link["frl"], True)

    def test_same_label_on_two_devices_and_same_model_on_two_ports(self):
        self.files[DPYS] = (
            "deviceId: 00\n"
            + display(data=OTHER)
            + GPU
            + display("HDMI-0", OTHER)
            + display()
        )
        self.files[HEADS] = (
            "deviceId: 00\n"
            + head()
            + GPU
            + head("HDMI-0")
            + head(protocol="TMDS", depth="24bpp 4:4:4")
        )
        link = self.link()
        self.assertEqual(link["bpc"], 8)
        self.assertIs(link["frl"], False)
        self.assertIs(link["dsc"], False)

    def test_reject_ambiguous_or_incomplete_edid_before_selecting_head(self):
        for dpys in (
            display() + display("HDMI-0"),
            display() + "deviceId: 00\n" + display(),
            display(data=OTHER),
            display(data=BASE),
            display(data=EDID + b"\x00"),
            display("DP-1"),
            display().replace("edid", "native displayid"),
            display().replace("00 ff", "xx ff"),
        ):
            self.files[DPYS] = GPU + dpys
            self.assertEqual(self.link(), UNKNOWN)
        self.files[DPYS] = GPU + display()
        for data in (b"", BASE, EDID[:-1], bytes(128)):
            self.files[EDID_PATH] = data
            self.assertEqual(self.link(), UNKNOWN)

    def test_no_cross_head_data_or_mode_guess(self):
        for heads in (
            " head 3 : inactive\n",
            " (not yet initialized)\n",
            head("HDMI-90"),
            head() + head(),
            "deviceId: 00\n" + head(),
            head(protocol="DP (DSC)"),
            head().replace("3840", "1920"),
            head().replace("2160", "1080"),
            head().replace("119.8798", "120.0000"),
            head().replace("119.8798", "119.8789"),
            head().split("  mode")[0] + head("HDMI-0"),
        ):
            with self.subTest(heads=heads):
                self.files[HEADS] = GPU + heads
                self.assertEqual(self.link(), UNKNOWN)
        self.files[HEADS] = GPU + head().replace("119.8798", "119.8810")
        self.assertEqual(self.link()["bpc"], 10)

    def test_unknown_depth_keeps_valid_protocol(self):
        self.files[HEADS] = GPU + head(depth="30bpp 4:2:2")
        self.assertEqual(
            self.link(), {**UNKNOWN, "source": str(HEADS), "frl": True, "dsc": False}
        )

    def test_amd_only_selected_active_crtc_current(self):
        self.assertEqual(
            self.link("amdgpu"), {**UNKNOWN, "bpc": 10, "source": str(BPC)}
        )
        for value in ("Maximum: 12", "Current: 0", "Current: 10\nCurrent: 12"):
            self.files[BPC] = value
            self.assertEqual(self.link("amdgpu"), UNKNOWN)

    def test_amd_no_fallback_on_missing_or_ambiguous_binding(self):
        for state in (
            "",
            STATE * 2,
            STATE.replace("crtc=crtc-2", "crtc=(null)"),
            STATE.replace("active=1", "active=0"),
            STATE.replace("crtc=crtc-2", ""),
            STATE.replace("crtc=crtc-2", "crtc=../crtc-2"),
        ):
            self.files[DRI / "state"] = state
            self.assertEqual(self.link("amdgpu"), UNKNOWN)

    def test_unreadable_files(self):
        for path in list(self.files):
            driver = "amdgpu" if DRI in path.parents else "nvidia-drm"
            for error in (FileNotFoundError(), PermissionError()):
                with (
                    self.subTest(path=path, error=error),
                    patch.dict(self.files, {path: error}),
                ):
                    self.assertEqual(self.link(driver), UNKNOWN)

    def test_bad_inputs(self):
        for params in (
            {"driver": "other"},
            {"name": "DP-1"},
            {"card": "card0/.."},
            {"name": "HDMI-A-1/.."},
            {"mode": {}},
            {"mode": None},
            {"mode": {**MODE, "refresh_rate": True}},
        ):
            self.assertEqual(self.link(**params), UNKNOWN)


if __name__ == "__main__":
    unittest.main()
