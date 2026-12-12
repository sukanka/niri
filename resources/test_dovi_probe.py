"""Run offline with python3 -B resources/test_dovi_probe.py."""

import json
import socket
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

    def test_hdmi_link_modes(self):
        link = {"hdmi_requested_format": "RGB 4:4:4", "hdmi_requested_bpc": 12}
        automatic = {
            **link,
            "hdmi_link_mode": "automatic",
            "hdmi_link_fallback_reason": "Explicit request rejected",
        }
        explicit = {**link, "hdmi_link_mode": "explicit"}
        output = StringIO()
        with redirect_stdout(output):
            dovi_probe.report_status(
                [
                    {"name": "HDMI-A-1", "hdr_details": automatic},
                    {"name": "HDMI-A-2", "hdr_details": explicit},
                ]
            )
        first, second = output.getvalue().split("Output HDMI-A-2")
        self.assertIn("HDMI request: automatic", first)
        self.assertNotIn("RGB", first)
        self.assertNotIn("bpc=", first)
        self.assertIn("HDMI link fallback: Explicit request rejected", first)
        self.assertIn("HDMI request: explicit format=RGB 4:4:4 bpc=12", second)


def mpv_reply(number, data=None, error="success"):
    reply = {"request_id": number, "error": error, "data": data}
    return json.dumps(reply).encode() + b"\n"


class MpvTests(unittest.TestCase):
    def setUp(self):
        patcher = patch("socket.socket")
        self.socket = patcher.start()
        self.addCleanup(patcher.stop)
        self.sock = self.socket.return_value.__enter__.return_value

    def test_mpv_with_render_status(self):
        target = {"colormatrix": "rgb", "primaries": "bt.2020", "gamma": "pq"}
        reply = mpv_reply(2, target)
        self.sock.recv.side_effect = [
            b'{"event":"file-loaded","path":"private.mkv"}\n' + reply[:12],
            reply[12:] + mpv_reply(99, "ignore") + mpv_reply(4, ["HDMI-A-1"]),
            mpv_reply(1, {**target, "colormatrix": "dolbyvision"})
            + mpv_reply(3, "source-dynamic")
            + mpv_reply(5, {**target, "colormatrix": "dolbyvision"})
            + mpv_reply(6, 8)
            + mpv_reply(7, 4),
        ]
        status = [
            {
                "name": "HDMI-A-1",
                "hdr_signal": "ll-dv",
                "hdr_details": {
                    "target_peak_luminance": 578,
                    "reference_luminance": 300,
                    "dither_requested": True,
                    "dither_active": False,
                    "content_hint": "dolby-vision",
                    "dolby_vision_gamut_advertised": True,
                    "fullscreen_hdr_input": {
                        "transfer": "PQ",
                        "primaries": "BT.2020",
                        "reference_luminance": 203,
                        "peak_luminance": 391,
                        "tone_mapping": False,
                    },
                },
            }
        ]
        status.append({"name": "eDP-1", "hdr_signal": "hdr10"})
        output = StringIO()
        with (
            patch("sys.stdin", StringIO(json.dumps(status))),
            patch("subprocess.run") as run,
            redirect_stdout(output),
        ):
            dovi_probe.main(["--mpv-socket", "mpv.sock", "--render-status", "-"])
            run.assert_not_called()
        self.socket.assert_called_once_with(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.connect.assert_called_once_with("mpv.sock")
        requests = b"".join(call.args[0] for call in self.sock.sendall.call_args_list)
        self.assertEqual(
            [json.loads(line)["command"] for line in requests.splitlines()],
            [
                ["get_property", "video-params"],
                ["get_property", "video-target-params"],
                ["get_property", "target-colorspace-hint-mode"],
                ["get_property", "display-names"],
                ["get_property", "video-out-params"],
                ["get_property", "current-tracks/video/dolby-vision-profile"],
                ["get_property", "current-tracks/video/dolby-vision-level"],
            ],
        )
        text = output.getvalue()
        self.assertNotIn("private.mkv", text)
        self.assertIn("mpv Video (video-params): matrix=dolbyvision", text)
        self.assertIn(
            "mpv Display (video-target-params): matrix=rgb primaries=bt.2020 gamma=pq",
            text,
        )
        self.assertIn("target-colorspace-hint-mode=source-dynamic", text)
        self.assertIn("display-names=HDMI-A-1", text)
        self.assertIn("track declares Dolby Vision Profile 8, level 4", text)
        self.assertIn("Matched mpv to one niri output", text)
        self.assertNotIn("eDP-1", text)
        self.assertIn("RGB + BT.2020 + PQ target is compatible", text)
        self.assertIn("do not prove RPU/EL processing or DV on the wire", text)
        self.assertIn("committed signal=ll-dv", text)
        self.assertIn("Fullscreen player hint=dolby-vision", text)
        self.assertIn("PQ10 dither requested=True active=False", text)
        self.assertIn("DV target gamut advertised=True", text)
        self.assertIn("Output reference=300 peak=578", text)
        self.assertIn(
            "Fullscreen Wayland input: BT.2020 PQ reference=203 peak=391", text
        )
        self.assertIn("compositor tone mapping=False", text)

    def test_socket_only_unavailable_and_malformed_properties(self):
        self.sock.recv.return_value = (
            mpv_reply(1, error="property unavailable")
            + mpv_reply(2, {"colormatrix": [], "gamma": "https://private.example/"})
            + mpv_reply(3, "private.mkv", error="property not found")
            + mpv_reply(4, ["private.mkv", None])
            + mpv_reply(5, error="property unavailable")
            + mpv_reply(6, error="property not found")
            + mpv_reply(7, error="property not found")
        )
        output = StringIO()
        with redirect_stdout(output):
            dovi_probe.main(["--mpv-socket", "mpv.sock"])
        text = output.getvalue()
        self.assertNotIn("private", text)
        self.assertEqual(
            text.count("matrix=unknown primaries=unknown gamma=unknown"), 2
        )
        self.assertIn("target-colorspace-hint-mode=unknown", text)
        self.assertIn("transfer function unavailable", text)
        self.assertNotIn("RGB + BT.2020 + PQ", text)

    def test_sdr_target_and_hdr10_base_are_not_reported_as_dolby_vision(self):
        output = StringIO()
        with redirect_stdout(output):
            dovi_probe.report_mpv(
                {
                    "video-params": {"colormatrix": "bt.2020-ncl", "gamma": "pq"},
                    "video-target-params": {"colormatrix": "rgb", "gamma": "srgb"},
                }
            )
        text = output.getvalue()
        self.assertIn("matrix alone cannot establish", text)
        self.assertIn("SDR target", text)
        self.assertNotIn("compatible with", text)

    def test_paired_or_filtered_dv_stays_separate_from_the_rgb_target(self):
        base = {"colormatrix": "bt.2020-ncl", "gamma": "pq"}
        dv = {"colormatrix": "dolbyvision", "gamma": "pq"}
        for video, filtered, phrase in (
            (base, dv, "pairs an enhancement track"),
            (dv, base, "no longer reports the Dolby Vision matrix"),
        ):
            output = StringIO()
            with redirect_stdout(output):
                dovi_probe.report_mpv(
                    {
                        "video-params": video,
                        "video-out-params": filtered,
                        "video-target-params": {
                            "colormatrix": "rgb",
                            "gamma": "pq",
                            "primaries": "bt.2020",
                        },
                    }
                )
            text = output.getvalue()
            self.assertIn(phrase, text)
            self.assertIn("compatible with both LLDV and HDR10", text)
            self.assertNotIn("declares Dolby Vision Profile", text)

    def test_track_declaration_and_filtered_pixels_are_separate(self):
        output = StringIO()
        with redirect_stdout(output):
            dovi_probe.report_mpv(
                {
                    "current-tracks/video/dolby-vision-profile": 7,
                    "video-params": {"colormatrix": "bt.2020-ncl", "gamma": "pq"},
                    "video-out-params": {"colormatrix": "rgb", "gamma": "pq"},
                }
            )
        text = output.getvalue()
        self.assertIn("track declares Dolby Vision Profile 7", text)
        self.assertIn("After filters (video-out-params): matrix=rgb", text)
        self.assertNotIn("identifies the video input as Dolby Vision", text)

    def test_ambiguous_display_names_do_not_select_an_output(self):
        status = [{"name": "eDP-1"}, {"name": "HDMI-A-1", "hdr_signal": "ll-dv"}]
        for names in (None, ["unknown"], ["eDP-1", "HDMI-A-1"]):
            output = StringIO()
            with redirect_stdout(output):
                dovi_probe.report_status(status, {"display-names": names})
            self.assertIn("No unique mpv output match", output.getvalue())
            self.assertIn("Output eDP-1", output.getvalue())
            self.assertIn("Output HDMI-A-1", output.getvalue())

    def test_socket_timeout_preserves_output_diagnostics(self):
        self.sock.connect.side_effect = TimeoutError("timed out")
        output, errors = StringIO(), StringIO()
        with (
            patch("sys.stdin", StringIO('[{"name":"HDMI-A-1"}]')),
            redirect_stdout(output),
            redirect_stderr(errors),
            self.assertRaises(SystemExit),
        ):
            dovi_probe.main(["--mpv-socket", "mpv.sock", "--render-status", "-"])
        self.assertIn("Output HDMI-A-1", output.getvalue())
        self.assertIn("mpv IPC query failed", errors.getvalue())

    def test_bad_ipc_is_bounded_and_does_not_echo_input(self):
        for response in (b"", b"[]\n", b"private.mkv\n", b"\xff\n", b"x" * 8192):
            self.sock.recv.return_value = response
            errors = StringIO()
            with redirect_stderr(errors), self.assertRaises(SystemExit) as error:
                dovi_probe.main(["--mpv-socket", "mpv.sock"])
            self.assertEqual(error.exception.code, 2)
            self.assertIn("mpv IPC", errors.getvalue())
            self.assertNotIn("private", errors.getvalue())

    def test_events_do_not_reset_deadline(self):
        self.sock.recv.return_value = b'{"event":"tick"}\n'
        with (
            patch("time.monotonic", side_effect=[0, 0, 10]),
            self.assertRaises(TimeoutError),
        ):
            dovi_probe.read_mpv("mpv.sock")
        self.sock.recv.assert_called_once()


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

    @patch("subprocess.run")
    def test_ffprobe_errors_do_not_print_media_paths(self, run):
        run.return_value = subprocess.CompletedProcess(
            [], 1, b"", b"private.mkv failed"
        )
        errors = StringIO()
        with (
            patch.object(Path, "is_file", return_value=True),
            redirect_stderr(errors),
            self.assertRaises(SystemExit),
        ):
            dovi_probe.main(["private.mkv"])
        self.assertIn("ffprobe failed", errors.getvalue())
        self.assertNotIn("private", errors.getvalue())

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
