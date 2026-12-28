"""Setup must not pick a Python the engine has no prebuilt wheel for."""

import sys
import unittest
from pathlib import Path
from unittest import mock

TOOLS_DIR = Path(__file__).resolve().parent.parent / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import setup_core  # noqa: E402
import wheels  # noqa: E402


class PythonChoiceTest(unittest.TestCase):
    def test_supported_pythons_all_resolve_to_an_engine_wheel(self):
        minors = wheels.supported_pythons()
        self.assertEqual(minors[0], "3.14")
        self.assertNotIn("3.10", minors)
        for m in minors:
            tags = {"py": "cp" + m.replace(".", ""), "plat": "win_amd64"}
            torch = wheels.preferred_torch(tags, "cu128")
            self.assertTrue(wheels.engine_wheel_url(tags, torch, "cu128"), m)

    def _pick(self, installed):
        with mock.patch.object(setup_core.sys, "platform", "win32"), \
             mock.patch.object(setup_core.shutil, "which",
                               side_effect=lambda n: "py" if n == "py" else None), \
             mock.patch.object(setup_core, "_runnable",
                               side_effect=lambda c: c[-1] in installed):
            return setup_core._system_python()

    def test_a_python_with_a_wheel_beats_a_newer_one_without(self):
        self.assertEqual(self._pick({"-3", "-3.14"}), ["py", "-3.14"])

    def test_falls_back_to_whatever_python_there_is(self):
        self.assertEqual(self._pick({"-3"}), ["py", "-3"])


if __name__ == "__main__":
    unittest.main()
