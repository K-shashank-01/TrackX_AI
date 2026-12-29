"""Launcher checks use no real processes, ports or credentials."""
from unittest import TestCase
from unittest.mock import Mock, patch
from pathlib import Path

from tools import launch_trackx as launcher


class LauncherTests(TestCase):
    def setUp(self):
        self.enterContext(patch.object(launcher.sys, "argv", ["launcher"]))
        self.enterContext(patch.object(launcher.shutil, "which", return_value="node.exe"))
        self.enterContext(patch.object(launcher, "VITE", Path(__file__)))
        self.existing = self.enterContext(patch.object(launcher, "existing", return_value=False))
        self.ready = self.enterContext(patch.object(launcher, "ready", return_value=True))
        self.config = self.enterContext(patch.object(launcher, "live_config"))
        self.launch = self.enterContext(patch.object(launcher, "launch"))
        self.browser = self.enterContext(patch.object(launcher.os, "startfile", create=True))
        self.enterContext(patch.object(launcher.time, "sleep", side_effect=KeyboardInterrupt))
        self.launch.return_value = Mock()
        self.launch.return_value.poll.return_value = None

    def test_live_credentials_only_given_to_backend(self):
        self.config.return_value = ("relay", {"TRACKX_READ_PASSWORD":"test"}, "dummy")
        with patch.dict(launcher.os.environ, {"TRACKX_READ_PASSWORD":"old"}):
            launcher.main()
        calls = self.launch.call_args_list
        self.assertEqual([c.args[-1] for c in calls], ["MediaMTX", "backend", "dashboard"])
        self.assertEqual([c.args[2].get("TRACKX_READ_PASSWORD") for c in calls], [None,"test",None])
        self.browser.assert_called_once()

    def test_fallback(self):
        self.config.side_effect = RuntimeError("missing")
        self.ready.return_value = False
        launcher.main()
        self.assertEqual([c.args[-1] for c in self.launch.call_args_list], ["backend","dashboard"])

    def test_private_recording_folder_only_given_to_backend(self):
        folder = str(Path(__file__).resolve().parent)
        with patch.dict(launcher.os.environ, {"TRACKX_RECORDINGS_DIR":folder}), \
             patch.object(launcher.sys, "argv", ["launcher", "--recorded"]):
            launcher.main()
            self.config.assert_not_called()
            self.assertEqual([call.args[2].get("TRACKX_RECORDINGS_DIR")
                              for call in self.launch.call_args_list], [folder, None])
            self.existing.return_value = True
            with self.assertRaisesRegex(RuntimeError, "Stop the existing"):
                launcher.main()

    def test_reuse(self):
        self.existing.return_value = True
        launcher.main()
        self.launch.assert_not_called()
        self.config.assert_not_called()

    def test_diagnostics_only(self):
        self.config.return_value = ("relay", {}, "dummy")
        with patch.object(launcher.sys, "argv", ["launcher", "--check"]):
            launcher.main()
        self.launch.assert_not_called()
        self.browser.assert_not_called()
