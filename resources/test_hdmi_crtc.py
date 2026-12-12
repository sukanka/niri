"""Offline tests for hdmi_crtc. Run with python3 -B resources/test_hdmi_crtc.py."""

import unittest

if __package__:
    from . import hdmi_crtc
else:
    import hdmi_crtc


UNKNOWN = {"active": None, "vrr_enabled": None, "crtc_id": None}
TARGET = "779 778 connected HDMI-A-1 700x390 36 778"
BINDING = "21 CRTC_ID:\n    flags: object\n    value: 200"
ACTIVE = "23 ACTIVE:\n    flags: range\n    values: 0 1\n    value: 1"
VRR = "25 VRR_ENABLED:\n    flags: range\n    values: 0 1\n    value: 1"
CRTC = "200 802 (0,0) (3840x2160)"
DUMP = f"""Connectors:
id encoder status name size (mm) modes encoders
777 200 connected HDMI-A-10 520x320 10 200
    21 CRTC_ID:
        value: 377
{TARGET}
  props:
    {BINDING}
    785 vrr_capable:
        value: 1
782 781 connected DP-1 600x300 10 781
    21 CRTC_ID:
        value: 554
CRTCs:
id fb pos size
377 900 (0,0) (2560x1440)
    23 ACTIVE:
        value: 1
    25 VRR_ENABLED:
        value: 0
{CRTC}
    {ACTIVE}
    {VRR}
554 901 (0,0) (1920x1080)
    23 ACTIVE:
        value: 1
    25 VRR_ENABLED:
        value: 1
Planes:
200 377 900 0 0 0 0
    25 VRR_ENABLED:
        value: 0
"""


class CrtcTests(unittest.TestCase):
    def read(self, text=DUMP, number="779"):
        return hdmi_crtc.parse_crtc(text, "HDMI-A-1", number)

    def test_exact_binding(self):
        result = self.read()
        self.assertEqual(result, {"active": True, "vrr_enabled": True, "crtc_id": 200})
        moved = DUMP.replace(BINDING, BINDING.replace("200", "377"))
        result = self.read(moved, number=779)
        self.assertIs(result["vrr_enabled"], False)
        self.assertEqual(result["crtc_id"], 377)

    def test_inactive_or_unbound_suppresses_stale_vrr(self):
        inactive = self.read(DUMP.replace(ACTIVE, "23 ACTIVE:\n    value: 0"))
        self.assertEqual(
            inactive, {"active": False, "vrr_enabled": None, "crtc_id": 200}
        )
        unbound = self.read(DUMP.replace(BINDING, "21 CRTC_ID:\n    value: 0"))
        self.assertEqual(unbound, {**UNKNOWN, "active": False})

    def test_missing_and_ambiguous_properties(self):
        for prop in (
            "",
            "23 ACTIVE:",
            "23 ACTIVE:\n    value: 2",
            ACTIVE + "\n" + ACTIVE,
        ):
            with self.subTest(active=prop):
                result = self.read(DUMP.replace(ACTIVE, prop))
                self.assertEqual(result, {**UNKNOWN, "crtc_id": 200})
        for prop in (
            "",
            "vrr mode : Gaming",
            "25 VRR_ENABLED:\n    value: 2",
            VRR + "\n    value: 0",
        ):
            with self.subTest(vrr=prop):
                result = self.read(DUMP.replace(VRR, prop))
                self.assertIs(result["active"], True)
                self.assertIsNone(result["vrr_enabled"])

    def test_hotplug_or_missing_binding(self):
        for old, new in (
            (TARGET, TARGET.replace("779", "780")),
            (TARGET, TARGET.replace("HDMI-A-1", "HDMI-A-2")),
            (TARGET, TARGET.replace("connected", "disconnected")),
            (TARGET, "780 778 connected HDMI-A-1\n" + TARGET),
            (BINDING, "21 CRTC_ID:"),
            (BINDING, BINDING + "\n" + BINDING),
            (CRTC, "201 802 (0,0) (3840x2160)"),
            (CRTC, CRTC + "\n" + CRTC),
        ):
            with self.subTest(replacement=new):
                self.assertEqual(self.read(DUMP.replace(old, new)), UNKNOWN)


if __name__ == "__main__":
    unittest.main()
