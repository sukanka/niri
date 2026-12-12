"""Run offline with python3 -B resources/test_hdr_matrix.py."""

import json
import subprocess
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from unittest.mock import Mock, call, patch

if __package__:
    from . import hdr_matrix as matrix
else:
    import hdr_matrix as matrix


PROBE = f"{matrix.__package__}.hdmi_probe" if matrix.__package__ else "hdmi_probe"
NAME = "HDMI-A-1"
NODE = "/dev/dri/card1"
SDR = "59.94/off/sdr"
HDR = "119.88/on/hdr10"
DV = "240/on/ll-dv"


def sample(state=DV, timestamp=1):
    hz, vrr, signal = state.split("/")
    rates = {"59.94": 59940, "119.88": 119880, "240": 240000}
    output = {
        "name": NAME,
        "modes": [
            {"width": 3840, "height": 2160, "refresh_rate": rate}
            for rate in rates.values()
        ],
        "current_mode": list(rates).index(hz),
        "vrr_enabled": vrr == "on",
        "vrr_supported": True,
    }
    status = {
        "name": NAME,
        "scanout_node": NODE,
        "last_frame": {
            "direct_scanout": False,
            "mode": dict(output["modes"][output["current_mode"]], is_preferred=False),
        },
        "vrr_enabled": vrr == "on",
        "hdr_enabled": signal != "sdr",
        "hdr_details": {},
    }
    if signal != "sdr":
        status["hdr_signal"] = signal
        status["hdr_details"]["requested_signal"] = signal
    return {"time_ns": timestamp, "output": output, "render_status": status}


def recording(*states, start=1):
    return {
        "output": NAME,
        "samples": [sample(state, i) for i, state in enumerate(states, start)],
    }


def driver_recording(*states):
    data = recording(*states)
    for item in data["samples"]:
        status = item["render_status"]
        signal = status.get("hdr_signal", "sdr")
        if signal == "ll-dv":
            status["hdr_details"]["hdmi_link_mode"] = "automatic"
        output = item["output"]
        item["readback"] = {
            "niri": {
                "scanout_node": NODE,
                "mode": output["modes"][output["current_mode"]].copy(),
                "committed_signal": signal,
                "hdmi_link_mode": status["hdr_details"].get("hdmi_link_mode"),
            },
            "check": {"status": "ok"},
            "physical": {
                "bpc": 10,
                "format": None,
                "chroma": "4:4:4",
                "frl": True,
                "dsc": True,
            },
            "crtc": {"active": True, "vrr_enabled": status["vrr_enabled"]},
        }
    return data


def dv_recording(advertised, actual, *states):
    data = driver_recording(*states)
    for item in data["samples"]:
        item["readback"]["edid"] = {
            "dv_version": 2,
            "dv_low_latency": True,
            "dv_low_latency_hdmi": True,
            "dv_444_supported": True,
            "dv_444_bpc": advertised,
        }
        item["readback"]["physical"]["bpc"] = actual
    return data


def run(*args):
    out = StringIO()
    with redirect_stdout(out):
        code = matrix.main(["--output", NAME, *args])
    return code, out.getvalue()


def evaluate(data, *args):
    with patch("sys.stdin", StringIO(json.dumps(data))):
        return run("--evaluate", "-", *args)


class SamplingTests(unittest.TestCase):
    def test_only_selected_output_and_two_read_only_commands(self):
        item = sample()
        other = dict(sample(SDR)["render_status"], name="eDP-1")
        outputs = {"eDP-1": other, NAME: dict(item["output"], serial="private")}
        replies = [json.dumps(outputs), json.dumps([other, item["render_status"]])]
        with (
            patch.object(subprocess, "check_output", side_effect=replies * 2) as ipc,
            patch("time.sleep") as sleep,
            patch("time.time_ns", side_effect=[1, 2]),
        ):
            code, text = run("--capture", "--samples", "2", "--interval", "0.3")
        self.assertEqual(code, 0)
        sleep.assert_called_once_with(0.3)
        self.assertEqual(
            ipc.call_args_list,
            [
                call(
                    ["niri", "msg", "--json", command],
                    stdin=subprocess.DEVNULL,
                    timeout=3,
                )
                for command in ("outputs", "render-status")
            ]
            * 2,
        )
        self.assertEqual(json.loads(text), recording(DV, DV))

    def test_readback_capture_and_offline_replay(self):
        data = driver_recording(DV, DV)
        item = data["samples"][0]
        replies = [{NAME: item["output"]}, [item["render_status"]]]
        module = Mock()
        module.probe.return_value = item["readback"]
        with (
            patch.dict("sys.modules", {PROBE: module}),
            patch.object(matrix, "query", side_effect=replies * 2),
            patch("time.sleep"),
            patch("time.time_ns", side_effect=[1, 2]),
        ):
            code, text = run("--capture", "--readback", "--samples", "2")
        self.assertEqual(code, 0)
        self.assertEqual(module.probe.call_args_list, [call(NAME), call(NAME)])
        self.assertEqual(json.loads(text), data)
        with (
            patch.dict("sys.modules", {PROBE: None}),
            patch.object(matrix, "query") as ipc,
        ):
            code, text = evaluate(data, "--readback", "--sequence", DV)
            ipc.assert_not_called()
        self.assertEqual(code, 0)
        self.assertIn("HDMI readback DRM check=ok", text)
        self.assertIn(
            "physical bpc=10 format=unknown chroma=4:4:4 FRL=yes DSC active=yes", text
        )
        self.assertNotIn("DSC active=unknown", text)
        self.assertNotIn("IPC only", text)

    def test_missing_probe_does_not_silently_downgrade(self):
        item = sample()
        replies = [{NAME: item["output"]}, [item["render_status"]]]
        with (
            patch.dict("sys.modules", {PROBE: None}),
            patch.object(matrix, "query", side_effect=replies * 2),
            redirect_stderr(StringIO()),
        ):
            self.assertNotIn("readback", matrix.sample(NAME))
            with self.assertRaises(SystemExit) as error:
                run("--capture", "--readback", "--samples", "1")
        self.assertEqual(error.exception.code, 2)

    def test_no_default_or_unbounded_polling(self):
        with patch.object(matrix, "query") as ipc, redirect_stderr(StringIO()):
            for args in (
                [],
                ["--output", ""],
                ["--output", NAME, "--samples", "1001"],
                ["--output", NAME, "--interval", "nan"],
                ["--output", NAME, "--sequence", HDR, HDR],
                ["--output", NAME, "--sequence", SDR, "--cycles", "2"],
            ):
                with self.subTest(args=args), self.assertRaises(SystemExit):
                    matrix.main(args)
            ipc.assert_not_called()

    def test_no_substitution_for_missing_or_ambiguous_status(self):
        item = sample()
        outputs = {NAME: item["output"]}
        with patch.object(matrix, "query", side_effect=[outputs, [{"name": "DP-1"}]]):
            self.assertEqual(matrix.observe(NAME, matrix.sample(NAME)).state, "unknown")
        with (
            patch.object(
                matrix, "query", side_effect=[outputs, [item["render_status"]] * 2]
            ),
            self.assertRaisesRegex(ValueError, "ambiguous"),
        ):
            matrix.sample(NAME)


class ObservationTests(unittest.TestCase):
    def test_missing_or_conflicting_frame_state_is_unknown(self):
        for key, value in [
            ("hdr_enabled", None),
            ("hdr_enabled", False),
            ("hdr_signal", None),
            ("vrr_enabled", None),
            ("vrr_enabled", False),
            ("last_frame", None),
        ]:
            with self.subTest(key=key, value=value):
                item = sample()
                item["render_status"][key] = value
                self.assertEqual(matrix.observe(NAME, item).state, "unknown")
        item = sample(SDR)
        item["render_status"]["hdr_details"]["requested_signal"] = "ll-dv"
        reading = matrix.observe(NAME, item)
        self.assertEqual(reading.state, SDR)
        self.assertEqual(reading.detail, "requested=ll-dv")
        self.assertFalse(reading.warning)
        self.assertIn("IPC only", reading.evidence)
        del item["render_status"]["hdr_enabled"]
        self.assertEqual(matrix.observe(NAME, item).state, "unknown")

    def test_disabled_output_and_older_reply(self):
        item = sample()
        item["output"]["current_mode"] = None
        self.assertEqual(matrix.observe(NAME, item).state, "unknown")
        item["render_status"] = None
        self.assertEqual(matrix.observe(NAME, item).state, "skipped")
        item = sample()
        del item["render_status"]["last_frame"]["mode"]
        del item["render_status"]["hdr_details"]
        reading = matrix.observe(NAME, item)
        self.assertEqual(reading.state, DV)
        self.assertIn("HDMI request=unknown", reading.detail)

    def test_stale_link_after_returning_to_sdr(self):
        data = recording(DV, DV, SDR, SDR)
        for item in data["samples"][-2:]:
            item["render_status"]["hdr_details"]["hdmi_link_mode"] = "automatic"
        code, text = evaluate(data, "--sequence", DV, SDR)
        self.assertEqual(code, 1)
        self.assertIn("warning: LLDV link fields", text)

    def test_pending_240_hz_does_not_count_as_submitted(self):
        data = recording(DV, DV)
        for item in data["samples"]:
            item["render_status"]["last_frame"]["mode"]["refresh_rate"] = 119880
        code, text = evaluate(data, "--sequence", DV)
        self.assertEqual(code, 1)
        self.assertIn("x2 unknown unverified mode mismatch", text)
        self.assertNotIn("committed=", text)

    def test_submitted_mode_checks_dimensions_and_exact_millihertz(self):
        for changes in ({"width": 1920}, {"height": 1080}, {"refresh_rate": 240000.0}):
            item = sample()
            item["render_status"]["last_frame"]["mode"].update(changes)
            self.assertEqual(matrix.observe(NAME, item).state, "unknown")
        item = sample()
        item["output"]["modes"][2]["is_preferred"] = True
        self.assertEqual(matrix.observe(NAME, item).state, DV)

    def test_current_physical_mode_only(self):
        for index in (-1, 3, True, "1"):
            item = sample()
            item["output"]["current_mode"] = index
            self.assertEqual(matrix.observe(NAME, item).state, "unknown")
        for changes in (
            {"width": 1920, "height": 1080},
            {"refresh_rate": 119999},
            {"refresh_rate": 59997},
        ):
            data = recording(HDR, HDR)
            for item in data["samples"]:
                item["output"]["modes"][1].update(changes)
                item["render_status"]["last_frame"]["mode"].update(changes)
            code, text = evaluate(data, "--sequence", HDR)
            self.assertEqual(code, 1)
            self.assertIn("outside matrix", text)
            self.assertNotIn("committed=", text)

    def test_automatic_link_fallback_is_still_committed_lldv(self):
        data = recording(DV, DV)
        for item in data["samples"]:
            item["output"]["max_bpc"] = 12
            item["render_status"]["hdr_details"].update(
                hdmi_link_mode="automatic",
                hdmi_link_fallback_reason="explicit rejected",
                edid_dsc_supported=True,
                framebuffer_format="AB30",
            )
        code, text = evaluate(data, "--sequence", DV)
        self.assertEqual(code, 0)
        self.assertIn("HDMI request=automatic link fallback=explicit rejected", text)
        self.assertIn("(mode, VRR and signal only). HDMI link fallback samples=2", text)
        self.assertIn("bit depth=unknown  DSC active=unknown", text)
        self.assertNotIn("12 bpc", text)
        self.assertIn("committed=2 stable=1", text)

    def test_explicit_is_a_request_and_inconsistency_fails(self):
        data = recording(DV, DV)
        for item in data["samples"]:
            item["render_status"]["hdr_details"].update(
                hdmi_link_mode="explicit",
                hdmi_requested_format="RGB 4:4:4",
                hdmi_requested_bpc=12,
            )
        code, text = evaluate(data, "--sequence", DV)
        self.assertEqual(code, 0)
        self.assertIn("HDMI request=explicit RGB 4:4:4 12 bpc", text)
        self.assertIn("bit depth=unknown", text)
        for item in data["samples"]:
            item["render_status"]["hdr_details"]["hdmi_link_mode"] = "automatic"
        code, text = evaluate(data, "--sequence", DV)
        self.assertEqual(code, 1)
        self.assertIn("warning: automatic", text)
        self.assertNotIn("12 bpc", text)

    def test_signal_fallback_and_pending_change_are_distinct(self):
        data = recording(HDR, HDR)
        for item in data["samples"]:
            item["render_status"]["hdr_details"]["requested_signal"] = "ll-dv"
        code, text = evaluate(data, "--sequence", HDR)
        self.assertEqual(code, 1)
        self.assertIn("fallback unconfirmed", text)
        for item in data["samples"]:
            item["render_status"]["hdr_details"]["fallback_reason"] = "rejected"
        code, text = evaluate(data, "--sequence", HDR)
        self.assertEqual(code, 1)
        self.assertIn("signal fallback=rejected", text)
        self.assertRegex(text, r"119.88/on/ll-dv +fallback=2")
        self.assertRegex(text, r"119.88/on/hdr10 +committed=2")


class ReadbackTests(unittest.TestCase):
    def test_missing_or_mismatched_fields_cannot_verify(self):
        for section, key, value, reason in [
            ("niri", "scanout_node", "/dev/dri/card2", "scanout_node"),
            (
                "niri",
                "mode",
                sample(HDR)["render_status"]["last_frame"]["mode"],
                "mode",
            ),
            ("niri", "committed_signal", "hdr10", "committed_signal"),
            ("niri", "hdmi_link_mode", "explicit", "hdmi_link_mode"),
            ("check", "status", "unknown", "DRM check"),
            ("check", "status", "mismatch", "DRM check"),
            ("crtc", "active", False, "CRTC active"),
            ("crtc", "vrr_enabled", False, "CRTC VRR"),
            ("crtc", "vrr_enabled", 1, "CRTC VRR"),
        ]:
            for missing in (False, True):
                with self.subTest(key=key, value=value, missing=missing):
                    data = driver_recording(DV, DV)
                    for item in data["samples"]:
                        fields = item["readback"][section]
                        if missing:
                            del fields[key]
                        else:
                            fields[key] = value
                    self.assertIn(reason, matrix.observe(NAME, item).warning)
                    code, text = evaluate(data, "--sequence", DV)
                    self.assertEqual(code, 1)
                    self.assertIn("x2 240/on/ll-dv unverified", text)

    def test_no_readback_or_missing_physical_state(self):
        code, text = evaluate(recording(DV, DV), "--readback", "--sequence", DV)
        self.assertEqual(code, 1)
        self.assertIn("missing HDMI readback", text)
        data = driver_recording(DV, DV)
        for item in data["samples"]:
            item["readback"]["physical"] = None
        code, text = evaluate(data, "--sequence", DV)
        self.assertEqual(code, 1)
        self.assertIn("physical state", text)
        item["readback"] = None
        self.assertTrue(matrix.observe(NAME, item).warning)

    def test_legacy_mode_needs_matching_readback_for_strict_verification(self):
        for data in (recording(DV, DV), driver_recording(DV, DV)):
            for item in data["samples"]:
                del item["render_status"]["last_frame"]["mode"]
            code, text = evaluate(data, "--sequence", DV)
            if "readback" in item:
                self.assertEqual(code, 0)
                self.assertIn("confirmed by DRM readback", text)
            else:
                self.assertEqual(code, 1)
                self.assertIn("output configuration only (not cross-checked)", text)
                self.assertIn(DV, text)

    def test_physical_changes_break_stability_and_false_is_not_unknown(self):
        data = driver_recording(SDR, SDR)
        data["samples"][1]["readback"]["physical"].update(frl=False, dsc=False)
        code, text = evaluate(data, "--sequence", SDR)
        self.assertEqual(code, 1)
        self.assertIn("FRL=no DSC active=no", text)
        self.assertIn("CRTC active=yes VRR=no", text)
        self.assertIn("committed=2 unverified=2", text)

    def test_no_mixed_evidence_or_missing_scanout_identity(self):
        data = driver_recording(HDR, HDR, SDR, SDR)
        data["samples"][2:] = recording(SDR, SDR, start=3)["samples"]
        code, text = evaluate(data, "--sequence", HDR, SDR)
        self.assertEqual(code, 1)
        self.assertIn("mixed IPC-only and HDMI readback", text)
        self.assertIn("missing HDMI readback", text)
        self.assertIn(f"{HDR} -> {SDR} x1 stable=0 unverified=1", text)
        for item in data["samples"]:
            del item["render_status"]["scanout_node"]
            self.assertIn("scanout_node", matrix.observe(NAME, item).warning)

    def test_dv_edid_depth_mismatch_is_reported_without_changing_signalling(self):
        data = dv_recording(12, 8, DV, DV)
        code, text = evaluate(data, "--readback", "--sequence", DV)
        self.assertEqual(code, 0)
        self.assertIn("DV EDID 4:4:4 bit depth (independent", text)
        self.assertIn("match=0 mismatch=2 unverified=0 samples", text)
        self.assertIn(
            "warning x2: LLDV 4:4:4 bit depth mismatch: EDID advertises 12 bpc, "
            "link reports 8 bpc",
            text,
        )
        self.assertIn("PASS 1 stable step", text)
        self.assertIn("DV 4:4:4 depth mismatch=2 unverified=0 samples", text)

    def test_dv_edid_depth_match_differs_from_unverified_evidence(self):
        data = dv_recording(12, 12, DV, DV)
        code, text = evaluate(data, "--readback", "--sequence", DV)
        self.assertEqual(code, 0)
        self.assertIn("match=2 mismatch=0 unverified=0 samples", text)
        self.assertNotIn("LLDV 4:4:4 bit depth mismatch", text)
        for actual in (None, 0):
            data = dv_recording(12, actual, DV, DV)
            code, text = evaluate(data, "--readback", "--sequence", DV)
            self.assertEqual(code, 0)
            self.assertIn("match=0 mismatch=0 unverified=2 samples", text)
            self.assertIn("unverified x2: link bit depth unconfirmed", text)

    def test_legacy_or_explicit_request_records_are_not_dv_passes(self):
        data = driver_recording(DV, DV)
        code, text = evaluate(data, "--readback", "--sequence", DV)
        self.assertEqual(code, 0)
        self.assertIn("match=0 mismatch=0 unverified=2 samples", text)
        self.assertIn("unverified x2: DV EDID capability not recorded", text)
        for actual, phrase in (
            (None, "unverified x2: link bit depth unconfirmed"),
            (8, "warning x2: LLDV 4:4:4 bit depth mismatch"),
        ):
            data = dv_recording(12, actual, DV, DV)
            for item in data["samples"]:
                item["render_status"]["hdr_details"].update(
                    hdmi_link_mode="explicit",
                    hdmi_requested_format="RGB 4:4:4",
                    hdmi_requested_bpc=12,
                )
                item["readback"]["niri"]["hdmi_link_mode"] = "explicit"
            code, text = evaluate(data, "--readback", "--sequence", DV)
            self.assertEqual(code, 0)
            self.assertIn("HDMI request=explicit RGB 4:4:4 12 bpc", text)
            self.assertIn(phrase, text)
            self.assertNotIn("match=2 mismatch=0", text)

    def test_dv_depth_never_overrides_the_signalling_verdict(self):
        data = dv_recording(12, 12, DV, DV)
        for item in data["samples"]:
            item["readback"]["check"]["status"] = "mismatch"
        code, text = evaluate(data, "--readback", "--sequence", DV)
        self.assertEqual(code, 1)
        self.assertIn("DRM check", text)
        self.assertIn("match=0 mismatch=0 unverified=2 samples", text)
        self.assertIn("unverified x2: DRM signalling unconfirmed", text)

    def test_dv_depth_requires_matching_gpu_and_active_crtc(self):
        for field in ("node", "active", "mode"):
            data = dv_recording(12, 12, DV, DV)
            for item in data["samples"]:
                readback = item["readback"]
                if field == "node":
                    readback["niri"]["scanout_node"] = "/dev/dri/card2"
                elif field == "active":
                    readback["crtc"]["active"] = False
                else:
                    readback["niri"]["mode"]["refresh_rate"] = 59940
            code, text = evaluate(data, "--readback", "--sequence", DV)
            self.assertEqual(code, 1)
            self.assertIn("match=0 mismatch=0 unverified=2 samples", text)

    def test_dv_depth_ignores_readback_from_another_signal(self):
        data = dv_recording(12, 12, DV, DV)
        for item in data["samples"]:
            item["readback"]["niri"]["committed_signal"] = "hdr10"
        code, text = evaluate(data, "--readback", "--sequence", DV)
        self.assertEqual(code, 1)
        self.assertIn("committed_signal", text)
        self.assertIn("match=0 mismatch=0 unverified=2 samples", text)
        self.assertIn("unverified x2: readback signal not LL-DV", text)


class SequenceTests(unittest.TestCase):
    def test_all_18_cells_twice(self):
        states = [
            f"{hz}/{vrr}/{signal}"
            for hz in ("59.94", "119.88", "240")
            for vrr in ("off", "on")
            for signal in ("sdr", "hdr10", "ll-dv")
        ]
        data = recording(*(s for s in states * 2 for _ in range(2)))
        code, text = evaluate(data, "--sequence", "all", "--cycles", "2")
        self.assertEqual(code, 0)
        self.assertEqual(text.count("committed=4 stable=2"), 18)
        self.assertIn("Observed switches=35", text)
        self.assertIn("PASS 36 stable steps", text)

    def test_only_changes_inside_each_recording_count_as_switches(self):
        first = recording(SDR, SDR, HDR, HDR)
        second = recording(DV, DV, SDR, SDR, start=5)
        out = StringIO()
        with redirect_stdout(out):
            code = matrix.report(NAME, [first, second], [SDR, HDR, DV, SDR])
        self.assertEqual(code, 0)
        text = out.getvalue()
        self.assertIn("Observed switches=2 within recordings", text)
        self.assertIn(f"{SDR} -> {HDR} x1 stable=1", text)
        self.assertIn(f"{DV} -> {SDR} x1 stable=1", text)
        self.assertIn(f"{HDR} -> {DV} x1\n", text)

    def test_closed_cycles_across_independent_recordings(self):
        files = {
            str(i): recording(s, s, start=2 * i + 1)
            for i, s in enumerate([SDR, HDR, DV, SDR, HDR, DV, SDR])
        }
        plan = ["--sequence", SDR, HDR, DV, SDR, "--cycles", "2"]
        with (
            patch.object(matrix, "query") as ipc,
            patch.object(matrix, "read_capture", side_effect=files.get),
        ):
            code, text = run("--evaluate", *files, *plan)
            self.assertEqual(code, 0)
            self.assertIn("Observed switches=0 within recordings", text)
            self.assertIn("transitions in gaps unobserved", text)
            self.assertIn(f"{DV} -> {SDR} x2\n", text)
            self.assertIn("PASS 7 stable steps", text)
            code, text = run("--evaluate", *list(files)[:-1], *plan)
            self.assertEqual(code, 1)
            self.assertIn("FAIL step 7", text)
            ipc.assert_not_called()

    def test_a_singleton_or_gap_cannot_prove_stability_or_a_switch(self):
        code, text = evaluate(recording(SDR, HDR, HDR), "--sequence", SDR, HDR)
        self.assertEqual(code, 1)
        self.assertIn(f"{SDR} -> {HDR} x1 stable=0 unverified=1", text)
        data = recording(SDR, SDR, HDR, DV, DV)
        data["samples"][2]["render_status"] = None
        code, text = evaluate(data, "--sequence", SDR, DV)
        self.assertEqual(code, 1)
        self.assertIn("Observed switches=0", text)
        self.assertIn("got unknown", text)

    def test_separate_single_samples_do_not_establish_stability(self):
        recordings = [recording(SDR), recording(SDR, start=2)]
        with redirect_stdout(StringIO()):
            self.assertEqual(matrix.report(NAME, recordings, [SDR]), 1)

    def test_wrong_order_even_when_counts_match(self):
        code, text = evaluate(recording(DV, DV, HDR, HDR), "--sequence", HDR, DV)
        self.assertEqual(code, 1)
        self.assertIn(f"expected {HDR}, got {DV}", text)

    def test_same_connector_on_another_gpu_is_rejected(self):
        first = recording(SDR, SDR)
        second = recording(HDR, HDR, start=3)
        for item in second["samples"]:
            item["render_status"]["scanout_node"] = "/dev/dri/card2"
        for captures in (
            [first, second],
            [{"output": NAME, "samples": first["samples"] + second["samples"]}],
        ):
            with (
                self.assertRaisesRegex(ValueError, "changed scanout_node"),
                redirect_stdout(StringIO()),
            ):
                matrix.report(NAME, captures, [SDR, HDR])

    def test_mixed_outputs_and_replayed_evidence_rejected(self):
        data = recording(SDR, SDR)
        with (
            self.assertRaisesRegex(ValueError, "time order"),
            redirect_stdout(StringIO()),
        ):
            matrix.report(NAME, [data, data], [])
        data["samples"][0]["render_status"]["name"] = "DP-1"
        with (
            self.assertRaisesRegex(ValueError, "does not match"),
            redirect_stdout(StringIO()),
        ):
            matrix.report(NAME, [data], [])


if __name__ == "__main__":
    unittest.main()
