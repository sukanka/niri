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
DEVICE = readback.SYS_DRM / "card7" / "device"
GPUS = readback.NV_GPUS
PCI = "0000:09:00.0"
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


def head(
    port="HDMI-9",
    protocol="HDMI FRL",
    depth="30bpp 4:4:4",
    *,
    index=3,
    mode="3840 x 2160 @ 119.8798 Hz",
    vrr="Gaming",
):
    return f""" head {index}                      : Example Panel ({port})
  protocol                   : {protocol}
  mode                       : {mode}
  depth                      : {depth}
  vrr mode                   : {vrr}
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
            DEVICE: Path("/sys/devices/pci0000:00") / PCI,
            GPUS: [GPUS / PCI],
            GPUS / PCI: True,
            EDID_PATH: EDID,
            DPYS: GPU + display(data=EDID + block(b"\x70")),
            HEADS: GPU + " head 0 : inactive\n" + head(),
            DRI / "state": STATE,
            BPC: "Current: 10\nMaximum: 12\n",
        }

        def read(path, **kwargs):
            value = self.files[path]
            if isinstance(value, OSError):
                raise value
            return value

        for method in ("read_text", "read_bytes", "resolve", "iterdir", "is_dir"):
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
                "vrr_mode": "Gaming",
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

    def test_require_sole_matching_pci_gpu_even_with_one_matching_edid(self):
        other = GPUS / "0000:01:00.0"
        for files in (
            {GPUS: []},
            {GPUS: [other]},
            {GPUS: [GPUS / PCI, other]},
            {GPUS / PCI: False},
            {DEVICE: Path("/sys/devices/platform/card7"), GPUS: [GPUS / "card7"]},
        ):
            with patch.dict(self.files, files):
                self.assertEqual(self.link(), UNKNOWN)

    def test_reject_multiple_or_inconsistent_rm_devices(self):
        other = "deviceId: 00\n"
        for files in (
            {DPYS: other + display(data=OTHER) + GPU + display()},
            {HEADS: GPU + head() + other + " head 0 : inactive\n"},
            {DPYS: GPU + display() + GPU + display(data=OTHER)},
            {HEADS: other + head()},
            {DPYS: display()},
        ):
            with patch.dict(self.files, files):
                self.assertEqual(self.link(), UNKNOWN)

    def test_same_model_on_two_ports(self):
        self.files[DPYS] = GPU + display("HDMI-0", OTHER) + display()
        self.files[HEADS] = (
            GPU + head("HDMI-0", index=1) + head(protocol="TMDS", depth="24bpp 4:4:4")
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

    def test_vrr_mode_is_raw_and_optional(self):
        for vrr in ("Gaming", "Media", "None", "Unknown"):
            self.files[HEADS] = GPU + head(vrr=vrr)
            self.assertEqual(self.link()["vrr_mode"], vrr)
            self.assertNotIn("vrr_enabled", self.link())
        self.files[HEADS] = GPU + head().split("  vrr mode")[0]
        self.assertIsNone(self.link().get("vrr_mode"))

    def test_4k240_split_requires_one_display_and_consistent_half_width_heads(self):
        mode = {**MODE, "refresh_rate": 240000}

        def half(index, **params):
            fields = {"mode": "1920 x 2160 @ 240.0000 Hz", "protocol": "HDMI FRL (DSC)"}
            return head(index=index, **(fields | params))

        self.files[HEADS] = GPU + half(2) + half(3)
        link = self.link(mode=mode)
        self.assertEqual(
            (link["bpc"], link["dsc"], link["vrr_mode"]), (10, True, "Gaming")
        )
        self.files[HEADS] = GPU + "".join(
            half(i, protocol="HDMI FRL", depth="30bpp 4:2:0 (hw)") for i in (0, 1)
        )
        self.assertIs(self.link(mode=mode)["dsc"], False)
        for rows in (
            half(2),
            half(2) * 2,
            half(1) + half(2),
            half(2) + half(3) + half(1),
            half(2) + half(3, port="HDMI-0"),
            half(2) + half(3, vrr="Media"),
            half(2) + half(3, depth="24bpp 4:4:4"),
            half(2) + half(3, protocol="HDMI FRL"),
            half(2) + half(3, mode="1920 x 2160 @ 239.9999 Hz"),
            (half(2) + half(3)).replace(" (DSC)", ""),
            (half(2) + half(3)).replace("1920", "3840"),
            (half(2) + half(3)).replace("2160", "1080"),
            (half(2) + half(3)).replace("240.0000", "120.0000"),
        ):
            with self.subTest(rows=rows):
                self.files[HEADS] = GPU + rows
                self.assertEqual(self.link(mode=mode), UNKNOWN)

    def test_unknown_depth_keeps_valid_protocol(self):
        self.files[HEADS] = GPU + head(depth="30bpp 4:2:2")
        self.assertEqual(
            self.link(),
            {
                **UNKNOWN,
                "source": str(HEADS),
                "frl": True,
                "dsc": False,
                "vrr_mode": "Gaming",
            },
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
