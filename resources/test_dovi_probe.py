"""Run offline with python3 -B resources/test_dovi_probe.py."""

import json
import subprocess
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

if __package__:
    from . import dovi_probe
else:
    import dovi_probe


def video(**record):
    stream = {"index": 0, "codec_name": "hevc", "color_primaries": "bt2020"}
    if record:
        stream["side_data_list"] = [
            {"side_data_type": "DOVI configuration record", **record}
        ]
    return stream


def report(data, *options):
    output = StringIO()
    with patch("sys.stdin", StringIO(json.dumps(data))), redirect_stdout(output):
        dovi_probe.main(["--ffprobe-json", "-", *options])
    return output.getvalue()


class SourceTests(unittest.TestCase):
    def test_profiles_and_base_tags(self):
        for profile, compat, transfer, label, curve in [
            (5, 0, "unknown", "Profile 5 (requires DV color processing", "unknown"),
            (8, 1, "smpte2084", "Profile 8.1 (HDR10", "(PQ)"),
            ("8", "4", "arib-std-b67", "Profile 8.4 (HLG", "(HLG)"),
        ]:
            with self.subTest(label=label):
                stream = video(dv_profile=profile, dv_bl_signal_compatibility_id=compat)
                stream["color_transfer"] = transfer
                text = report({"streams": [stream]})
                self.assertIn(label, text)
                self.assertIn(
                    f"HEVC base layer tags: primaries=bt2020 transfer={transfer}", text
                )
                self.assertIn(curve, text)

    def test_el_and_rpu_flags_are_only_declarations(self):
        stream = video(
            dv_profile=7, el_present_flag=1, bl_present_flag=1, rpu_present_flag=1
        )
        text = report({"streams": [stream]})
        self.assertIn("Profile 7 (EL declared, MEL/FEL unknown)", text)
        self.assertIn("flags BL=1 EL=1 RPU=1", text)
        self.assertIn("no frames sampled", text)
        self.assertIn("EL unconfirmed", report({"streams": [video(dv_profile=7)]}))

    def test_pq_cannot_identify_profile(self):
        for stream in [
            video(),
            video(dv_profile=8),
            video(dv_profile=8, dv_bl_signal_compatibility_id=2),
        ]:
            stream["color_transfer"] = "smpte2084"
            self.assertNotIn("Profile 8.1", report({"streams": [stream]}))

    def test_sample_is_bounded_and_per_stream(self):
        rpu = {"side_data_type": "Dolby Vision RPU Data"}
        meta = {"side_data_type": "Dolby Vision Metadata"}
        data = {
            "streams": [
                video(),
                {"index": 1, "codec_type": "audio"},
                {"index": 2, "codec_type": "video"},
            ],
            "frames": [
                {"side_data_list": [meta]},
                {"stream_index": 1, "side_data_list": [rpu]},
                {"stream_index": 0, "side_data_list": [rpu, rpu]},
                {"stream_index": 2, "side_data_list": [meta]},
                {"stream_index": 0, "side_data_list": [meta]},
            ],
        }
        text = report(data, "--frames", "1")
        self.assertNotIn("Video #1", text)
        first, second = text.split("Video #2")
        self.assertIn("DV profile unknown", first)
        self.assertIn("Sampled frames=1, with RPU=1, with DV metadata=0", first)
        self.assertIn("Sampled frames=1, with RPU=0, with DV metadata=1", second)
        self.assertNotIn("Sampled frames=", report(data, "--frames", "0"))

    def test_hdr_metadata_is_not_dv(self):
        data = {
            "streams": [video()],
            "frames": [
                {"side_data_list": [{"side_data_type": "Mastering display metadata"}]}
            ],
        }
        text = report(data)
        self.assertIn("non-DV or unreported", text)
        self.assertIn("with RPU=0, with DV metadata=0", text)

    def test_render_status_fallback_and_unknown(self):
        status = [
            {
                "name": "HDMI-A-1",
                "hdr_signal": "hdr10",
                "hdr_details": {
                    "requested_signal": "ll-dv",
                    "hdmi_requested_format": "RGB 4:4:4",
                    "hdmi_requested_bpc": 12,
                    "fallback_reason": "Driver rejected LLDV",
                },
            },
            {"name": "winit", "hdr_details": None},
        ]
        with (
            patch("builtins.open", return_value=StringIO(json.dumps(status))),
            patch("subprocess.run") as run,
        ):
            text = report({"streams": [video()]}, "--render-status", "status.json")
            run.assert_not_called()
        hdmi, nested = text.split("Output winit")
        self.assertIn("committed signal=hdr10", hdmi)
        self.assertIn("requested signal=ll-dv", hdmi)
        self.assertIn("HDMI request: format=RGB 4:4:4 bpc=12", hdmi)
        self.assertIn("Driver rejected LLDV", hdmi)
        self.assertIn("committed signal=unknown", nested)
        self.assertIn("requested signal=unknown", nested)
        self.assertIn("Physical HDMI signal, format and bit depth: unknown", text)


class ProbeTests(unittest.TestCase):
    @patch("subprocess.run")
    def test_local_only_and_packet_limit(self, run):
        run.return_value = subprocess.CompletedProcess([], 0, b"{}", b"")
        with self.assertRaises(ValueError):
            dovi_probe.probe(Path("https://invalid.example/movie"), 2)
        run.assert_not_called()
        path = Path("-sample clip.mkv")
        with patch.object(Path, "is_file", return_value=True):
            dovi_probe.probe(path, 2)
            cmd = run.call_args.args[0]
            self.assertEqual(cmd[-2:], ["-i", str(path.resolve())])
            self.assertEqual(cmd[cmd.index("-protocol_whitelist") + 1], "file")
            self.assertEqual(cmd[cmd.index("-read_intervals") + 1], "%+#2")
            self.assertIn(
                "frame_side_data=side_data_type", cmd[cmd.index("-show_entries") + 1]
            )
            self.assertNotIn("FFREPORT", run.call_args.kwargs["env"])
            dovi_probe.probe(path, 0)
            self.assertNotIn("-read_intervals", run.call_args.args[0])
            self.assertNotIn(":frame=", " ".join(run.call_args.args[0]))

    def test_invalid_inputs(self):
        for data, options in [
            ({}, []),
            ({"streams": [None]}, []),
            ({"streams": [video()]}, ["--frames", "257"]),
        ]:
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as error:
                report(data, *options)
            self.assertEqual(error.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
