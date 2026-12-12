"""Run offline with python3 -B resources/test_hdmi_probe.py."""

import json
import subprocess
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

if __package__:
    from . import hdmi_probe as probe
else:
    import hdmi_probe as probe


LLDV = "46d00003" + "00" * 23
HDR10 = "000000000200" + "00" * 26
EDID = """
  Vendor-Specific Data Block (HDMI Forum), OUI C4-5D-D8:
    Version: 1
    Supports 12-bits/component Deep Color 4:2:0 Pixel Encoding
    Supports Auto Low-Latency Mode
    Supports 10 bpc Compressed Video Transport
    Supports 12 bpc Compressed Video Transport
    Max Fixed Rate Link: 3 and 6 Gbps per lane on 3 lanes, 6, 8, 10 and 12 Gbps on 4 lanes
    VRRmin: 48 Hz
    VRRmax: 240 Hz
    Supports VESA DSC 1.2a compression
    DSC Max Slices: up to 8 slices and up to (340 MHz/Ksliceadjust) pixel clock per slice
    DSC Max Fixed Rate Link: 3 and 6 Gbps per lane on 3 lanes, 6 and 8 Gbps on 4 lanes
"""
DV = """
  Vendor-Specific Video Data Block (Dolby), OUI 00-D0-46:
    Version: 2 (12 bytes)
    DM Version: 5.x
    Interface: Low-Latency + Low-Latency-HDMI
    Supports 10b 12b 444: 12 bit
"""


def connector(vsif=LLDV, hdr="", color=9, name="HDMI-A-1", number="72"):
    return f"""{number} 71 connected {name} 700x390 1 71
  props:
    1 EDID:
        flags: immutable blob
        value:
            {LLDV}
    21 Colorspace:
        enums: Default=0 BT2020_RGB=9 BT2020_YCC=10
        value: {color}
    8 HDR_OUTPUT_METADATA:
        flags: blob
        blobs:

        value:
            {hdr}
    61 NV_HDMI_VSIF_METADATA:
        flags: blob
        blobs:

        value:
            {vsif[:32]}
            {vsif[32:]}
    56 NV_CONNECTOR_COLOR_FORMAT:
        enums: auto=0 RGB=1 YCbCr422=2 YCbCr444=3
        value: 1
    57 NV_CONNECTOR_OUTPUT_BPC:
        enums: auto=0 6=1 8=2 10=3 12=4
        value: 4
"""


def check(signal="ll-dv", **params):
    props = probe.parse_modetest(connector(**params), "HDMI-A-1", "72")
    return probe.check_signal(signal, props)


class SignalTests(unittest.TestCase):
    def test_lldv_payload(self):
        self.assertEqual(check()["status"], "ok")
        self.assertEqual(check(vsif="46d00083" + "00" * 23)["status"], "ok")
        for params in (
            {"vsif": ""},
            {"vsif": "46d00003"},
            {"vsif": LLDV + "00"},
            {"vsif": "00d04603" + "00" * 23},
            {"vsif": "46d00001" + "00" * 23},
            {"vsif": "46d00002" + "00" * 23},
            {"hdr": HDR10},
            {"color": 10},
        ):
            with self.subTest(params=params):
                self.assertEqual(check(**params)["status"], "mismatch")

    def test_auto_enums_and_incomplete_blobs(self):
        text = (
            connector().replace("value: 1", "value: 0").replace("value: 4", "value: 0")
        )
        props = probe.parse_modetest(text, "HDMI-A-1", "72")
        self.assertEqual((props[probe.BPC], props[probe.FORMAT]), ("auto", "auto"))
        self.assertEqual(props[probe.HDR]["length"], 0)
        truncated = text.split(probe.VSIF)[0] + probe.VSIF + ":\n        flags: blob\n"
        props = probe.parse_modetest(truncated, "HDMI-A-1", "72")
        self.assertEqual(probe.check_signal("ll-dv", props)["unknown"], [probe.VSIF])

    def test_cleanup(self):
        self.assertEqual(check("hdr10", vsif="", hdr=HDR10)["status"], "ok")
        self.assertEqual(check("sdr", vsif="", color=0)["status"], "ok")
        for signal, params in (
            ("hdr10", {"hdr": HDR10}),
            ("hdr10", {"vsif": ""}),
            ("hdr10", {"vsif": "", "hdr": HDR10.replace("02", "03")}),
            ("sdr", {"vsif": "", "hdr": HDR10, "color": 0}),
            ("sdr", {"color": 0}),
            ("sdr", {"vsif": ""}),
        ):
            with self.subTest(signal=signal, params=params):
                self.assertEqual(check(signal, **params)["status"], "mismatch")

    def test_unknown_is_distinct_from_clear_and_mismatch(self):
        self.assertEqual(check(None)["status"], "unknown")
        self.assertEqual(check(vsif="invalid")["unknown"], [probe.VSIF])
        self.assertEqual(check(color=42)["status"], "unknown")
        result = check(vsif="invalid", hdr=HDR10)
        self.assertEqual(result["status"], "mismatch")
        self.assertEqual(result["unknown"], [probe.VSIF])
        text = connector().replace(probe.VSIF, "OTHER_BLOB")
        props = probe.parse_modetest(text, "HDMI-A-1", "72")
        self.assertEqual(probe.check_signal("ll-dv", props)["status"], "unknown")

    def test_reject_wrong_card_disconnected_or_duplicate(self):
        for text in (
            connector(number="32"),
            connector().replace("connected", "disconnected"),
            connector() * 2,
            connector(name="HDMI-A-10"),
        ):
            with self.assertRaises(ValueError):
                probe.parse_modetest(text, "HDMI-A-1", "72")


class DolbyEdidTests(unittest.TestCase):
    def test_only_the_dolby_video_block_supplies_444_depth(self):
        for text in (
            EDID,
            DV.replace("00-D0-46", "00-00-1A"),
            DV.replace("Video Data", "Audio Data"),
            DV.replace("Version: 2", "Version: 1"),
            DV + DV,
            DV + "    Supports 10b 12b 444: 10 bit\n",
            DV.replace("12 bit", "10 bit or 12 bit"),
            DV.replace("    Supports", "  Video Capability Data Block:\n    Supports"),
        ):
            with self.subTest(text=text):
                self.assertIsNone(probe.parse_edid(text).get("dv_444_bpc"))

    def test_interfaces_and_unavailable_depths(self):
        for prefix in ("", "Standard + "):
            for suffix in ("", " + Low-Latency-HDMI"):
                interface = prefix + "Low-Latency" + suffix
                text = DV.replace("Low-Latency + Low-Latency-HDMI", interface)
                caps = probe.parse_edid(text)
                self.assertEqual(caps["dv_version"], 2)
                self.assertIs(caps["dv_low_latency"], True)
                self.assertIs(caps["dv_low_latency_hdmi"], bool(suffix))
        for depth, supported in (("Not supported", False), ("Reserved", None)):
            caps = probe.parse_edid(DV.replace("12 bit", depth))
            self.assertIs(caps["dv_444_supported"], supported)
            self.assertIsNone(caps["dv_444_bpc"])


class ProbeTests(unittest.TestCase):
    def setUp(self):
        self.output = {
            "name": "HDMI-A-1",
            "current_mode": 1,
            "max_bpc": 12,
            "modes": [{}, {"width": 3840, "height": 2160, "refresh_rate": 119880}],
        }
        self.row = {
            "name": "HDMI-A-1",
            "scanout_node": "/dev/dri/card7",
            "render_node": "/dev/dri/renderD129",
            "hdr_signal": "ll-dv",
            "last_frame": {"direct_scanout": False},
            "vrr_enabled": True,
            "hdr_details": {
                "requested_signal": "ll-dv",
                "framebuffer_format": "AB30",
                "hdmi_link_mode": "explicit",
                "hdmi_requested_format": "RGB 4:4:4",
                "hdmi_requested_bpc": 12,
            },
        }

    def cli(self, drm, edid=EDID, rows=None, active=True):
        if isinstance(drm, str):
            drm = "Connectors:\n" + drm.replace(
                "72 71 connected HDMI-A-1 700x390 1 71\n",
                "72 71 connected HDMI-A-1 700x390 1 71\n  21 CRTC_ID:\n    value: 200\n",
            )
            drm += f"\nCRTCs:\n200 802 (0,0) (3840x2160)\n  23 ACTIVE:\n    value: {int(active)}\n  25 VRR_ENABLED:\n    value: 1\n"
        other = {"name": "HDMI-A-10", "scanout_node": "/dev/dri/card0"}
        replies = [
            json.dumps({"HDMI-A-10": other, "HDMI-A-1": self.output}),
            json.dumps([other, self.row] if rows is None else rows),
            drm,
            edid,
        ]
        commands = [
            subprocess.CompletedProcess([], 0, r.encode()) if isinstance(r, str) else r
            for r in replies
        ]
        output = StringIO()
        with (
            patch.object(Path, "readlink", return_value=Path("drivers/nvidia")),
            patch.object(Path, "read_bytes", side_effect=PermissionError),
            patch.object(Path, "read_text", return_value="72\n"),
            patch.object(subprocess, "run", side_effect=commands) as run,
            redirect_stdout(output),
        ):
            code = probe.main(["--output", "HDMI-A-1", "--json"])
        self.calls = [call.args[0] for call in run.call_args_list]
        return code, json.loads(output.getvalue())

    def test_matches_connector_and_never_promotes_requests_or_capabilities(self):
        wrong = connector(name="HDMI-A-10", number="44", hdr=HDR10)
        code, report = self.cli(
            wrong + connector() + connector(name="DP-1", number="73", color=0)
        )
        self.assertEqual(code, 0)
        self.assertEqual(
            self.calls,
            [
                ("niri", "msg", "--json", "outputs"),
                ("niri", "msg", "--json", "render-status"),
                (
                    "modetest",
                    "-M",
                    "nvidia-drm",
                    "-D",
                    "/dev/dri/card7",
                    "-a",
                    "-c",
                    "-p",
                ),
                ("edid-decode", "/sys/class/drm/card7-HDMI-A-1/edid"),
            ],
        )
        self.assertEqual(report["drm"][probe.BPC], "12")
        self.assertEqual(report["drm"][probe.FORMAT], "RGB")
        self.assertEqual(report["drm"][probe.VSIF]["hex"], LLDV)
        self.assertEqual(report["niri"]["mode"]["refresh_rate"], 119880)
        self.assertEqual(
            report["edid"],
            {
                "max_frl_gbps": 48,
                "dsc_version": "1.2a",
                "dsc_max_frl_gbps": 32,
                "dsc_max_slices": 8,
                "vrr_min_hz": 48,
                "vrr_max_hz": 240,
            },
        )
        self.assertEqual(
            report["physical"], {"bpc": None, "format": None, "frl": None, "dsc": None}
        )
        self.assertAlmostEqual(
            report["rgb_4k240"]["active_gbps_by_bpc"]["10"], 59.71968
        )
        self.assertTrue(report["rgb_4k240"]["requires_dsc_at_frl48"])

    def test_dv_depth_comparison_is_separate_from_signalling(self):
        for advertised, actual in ((12, 10), (10, 12), (12, 12), (10, 10)):
            edid = EDID + DV.replace("12 bit", f"{advertised} bit")
            link = {"chroma": "4:4:4", "bpc": actual, "dsc": True, "format": None}
            with patch.object(probe, "physical_link", return_value=link):
                code, report = self.cli(connector(), edid)
            self.assertEqual((code, report["check"]["status"]), (0, "ok"))
            self.assertEqual(
                report["dv_444_check"],
                {
                    "status": "match" if advertised == actual else "mismatch",
                    "advertised_bpc": advertised,
                    "actual_bpc": actual,
                },
            )
            output = StringIO()
            with redirect_stdout(output):
                probe.show(report)
            if advertised == actual:
                self.assertFalse(report["warnings"])
                self.assertIn("4:4:4 bit depth matches", output.getvalue())
            else:
                (warning,) = report["warnings"]
                self.assertIn("LLDV 4:4:4 bit depth mismatch", warning)
                self.assertIn(f"advertises {advertised} bpc", warning)
                self.assertIn(f"reports {actual} bpc", warning)
                self.assertIn(warning, output.getvalue())

    def test_actual_depths_outside_the_declaration_are_mismatches(self):
        for advertised in (10, 12):
            for actual in (6, 8, 16):
                edid = EDID + DV.replace("12 bit", f"{advertised} bit")
                link = {"chroma": "4:4:4", "bpc": actual}
                with patch.object(probe, "physical_link", return_value=link):
                    code, report = self.cli(connector(), edid)
                self.assertEqual((code, report["check"]["status"]), (0, "ok"))
                self.assertEqual(
                    report["dv_444_check"],
                    {
                        "status": "mismatch",
                        "advertised_bpc": advertised,
                        "actual_bpc": actual,
                    },
                )
                output = StringIO()
                with redirect_stdout(output):
                    probe.show(report)
                (warning,) = report["warnings"]
                self.assertIn(f"EDID advertises {advertised} bpc", warning)
                self.assertIn(f"reports {actual} bpc", warning)
                self.assertIn(warning, output.getvalue())
                self.assertNotIn("matches the EDID", output.getvalue())

    def test_requested_link_fields_are_not_depth_evidence(self):
        self.row["hdr_details"].update(
            hdmi_link_mode="explicit",
            hdmi_requested_format="RGB 4:4:4",
            hdmi_requested_bpc=12,
        )
        for actual, expected in ((None, "unknown"), (8, "mismatch"), (12, "match")):
            link = {"chroma": "4:4:4", "bpc": actual}
            with patch.object(probe, "physical_link", return_value=link):
                code, report = self.cli(connector(), EDID + DV)
            self.assertEqual((code, report["check"]["status"]), (0, "ok"))
            self.assertEqual(report["dv_444_check"]["status"], expected)
            output = StringIO()
            with redirect_stdout(output):
                probe.show(report)
            if expected == "match":
                self.assertIn("matches the EDID", output.getvalue())
            else:
                self.assertNotIn("matches the EDID", output.getvalue())

    def test_no_comparison_without_confirmed_lldv_and_444_depth(self):
        link = {"chroma": "4:4:4", "bpc": 10}
        for edid, physical in (
            (EDID, link),
            (DV.replace(" + Low-Latency-HDMI", ""), link),
            (DV.replace("Interface:", "Other:"), link),
            (DV.replace("12 bit", "Reserved"), link),
            (DV, {"bpc": 10}),
            (DV, dict(link, chroma="4:2:2")),
            (DV, dict(link, chroma="4:2:0")),
            (DV, dict(link, bpc=None)),
            (DV, dict(link, bpc=0)),
            (DV, dict(link, bpc=-1)),
            (DV, dict(link, bpc=True)),
            (DV, dict(link, bpc="12")),
        ):
            with patch.object(probe, "physical_link", return_value=physical):
                code, report = self.cli(connector(), edid)
            self.assertEqual(code, 0)
            self.assertEqual(report["dv_444_check"]["status"], "unknown")
            self.assertFalse(report["warnings"])

        with patch.object(probe, "physical_link", return_value=link):
            for drm, active, expected in (
                (connector(vsif=""), True, 1),
                (connector(), False, 2),
            ):
                code, report = self.cli(drm, DV, active=active)
                self.assertEqual(code, expected)
                self.assertEqual(report["dv_444_check"]["status"], "unknown")
            self.row["hdr_signal"] = "hdr10"
            code, report = self.cli(connector(vsif="", hdr=HDR10), DV)
            self.assertEqual(code, 0)
            self.assertEqual(report["dv_444_check"]["status"], "unknown")
            self.assertFalse(report["warnings"])

    def test_sdr_and_unknown_hdr_are_not_inferred_from_request(self):
        del self.row["hdr_signal"]
        self.assertEqual(self.cli(connector())[0], 2)
        self.row["hdr_enabled"] = False
        self.assertEqual(self.cli(connector())[0], 1)
        self.assertEqual(self.cli(connector(vsif="", color=0))[0], 0)
        self.row["hdr_signal"] = "hdr10"
        self.row["hdr_enabled"] = True
        self.assertEqual(self.cli(connector(vsif="", hdr=HDR10))[0], 0)

    def test_stale_outputs_do_not_prove_an_active_link(self):
        with patch.object(probe, "physical_link") as read:
            code, data = self.cli(connector(), active=False)
            self.assertEqual(code, 2)
            self.assertFalse(data["crtc"]["active"])
            self.row["last_frame"] = None
            self.assertEqual(self.cli(connector())[0], 2)
            self.row["last_frame"] = {
                "mode": dict(self.output["modes"][1], refresh_rate=240000)
            }
            self.assertEqual(self.cli(connector())[0], 2)
            read.assert_not_called()

    def test_missing_tools_and_timeout(self):
        code, report = self.cli(connector(), FileNotFoundError("edid-decode"))
        self.assertEqual(code, 0)
        self.assertTrue(report["warnings"])
        self.assertIsNone(report["edid"]["max_frl_gbps"])
        for error in (
            FileNotFoundError("modetest"),
            subprocess.TimeoutExpired("modetest", 5),
        ):
            code, report = self.cli(error)
            self.assertEqual(code, 2)
            self.assertEqual(report["check"]["status"], "unknown")
            self.assertIsNone(report["drm"][probe.HDR])
            self.assertEqual(report["edid"]["max_frl_gbps"], 48)

    def test_invalid_target_never_queries_drm(self):
        for rows in (
            [],
            [self.row] * 2,
            [dict(self.row, scanout_node=None)],
            [dict(self.row, scanout_node="/dev/dri/renderD129")],
        ):
            code, report = self.cli(None, rows=rows)
            self.assertEqual(code, 2)
            self.assertIn("error", report)
            self.assertEqual(len(self.calls), 2)
        self.output["current_mode"] = None
        self.assertEqual(self.cli(None)[0], 2)
        self.assertEqual(len(self.calls), 1)

    def test_readback_uses_the_selected_card_connector_and_mode(self):
        with patch.object(
            probe, "physical_link", return_value={"bpc": 10, "dsc": True}
        ) as read:
            code, report = self.cli(connector())
        self.assertEqual(code, 0)
        read.assert_called_once_with(
            "nvidia-drm", "card7", "HDMI-A-1", report["niri"]["mode"]
        )
        self.assertEqual(report["physical"]["bpc"], 10)
        self.assertTrue(report["physical"]["dsc"])


if __name__ == "__main__":
    unittest.main()
