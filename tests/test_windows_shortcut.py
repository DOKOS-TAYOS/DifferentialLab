"""Exercise the installer shortcut command without installing or launching the app."""

import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INSTALLER = ROOT / "install.bat"
ICON = "DifferentialLab_icon.ico"
START = 'set "SHORTCUT='


def shortcut_command() -> tuple[str, str, str]:
    """Return the real batch fragment, with path values supplied by the test."""
    lines = INSTALLER.read_text(encoding="utf-8").splitlines()
    commands = [i for i, line in enumerate(lines) if "CreateShortcut(" in line]
    if len(commands) != 1:
        raise AssertionError("Expected one shortcut creation command")
    start = next(i for i, line in enumerate(lines) if line.startswith(START))
    setup = next(line for line in lines if line.lower().startswith("setlocal"))
    return setup, "\n".join(lines[start : commands[0] + 1]), lines[commands[0]]


class WindowsShortcutTests(unittest.TestCase):
    def test_paths_are_environment_data(self) -> None:
        setup, _fragment, command = shortcut_command()
        self.assertIn("disabledelayedexpansion", setup.lower())
        self.assertNotIn("%", command)
        for name in ("SHORTCUT", "TARGET_PATH", "PROJECT_DIR", "ICON_PATH"):
            self.assertIn(f"$env:{name}", command)
        self.assertIn("-NoProfile", command)
        self.assertIn("$ErrorActionPreference = 'Stop'", command)
        self.assertIn("Test-Path -LiteralPath $env:ICON_PATH", command)

    @unittest.skipUnless(os.name == "nt", "Windows WScript.Shell is required")
    def test_shortcut_with_special_characters(self) -> None:
        powershell = shutil.which("powershell.exe")
        if powershell is None:
            self.fail("Windows PowerShell is required by the installer")
        setup, fragment, _command = shortcut_command()
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            for name in ("ordinary spaces", "O'Brien [lab] & ! 100%"):
                with self.subTest(path=name):
                    home = base / name / "home"
                    desktop = home / "Desktop"
                    project = base / name / "Project data"
                    desktop.mkdir(parents=True)
                    (project / "bin").mkdir(parents=True)
                    (project / "images").mkdir()
                    target = project / "bin" / "run.bat"
                    target.write_text("@echo off\n", encoding="ascii")
                    icon = project / "images" / ICON
                    shutil.copyfile(ROOT / "images" / ICON, icon)
                    shortcut = desktop / "DifferentialLab.lnk"
                    # Run the real shortcut block, not the installer, against a temporary desktop.
                    harness = project / "shortcut-test.bat"
                    harness.write_text(
                        "@echo off\n" + setup + "\n" + fragment + "\nexit /b %errorlevel%\n",
                        encoding="ascii",
                    )
                    environment = os.environ.copy()
                    environment.update(
                        {
                            "USERPROFILE": str(home),
                            "DESKTOP": str(desktop),
                            "TEST_SHORTCUT": str(shortcut),
                        }
                    )
                    result = subprocess.run(
                        [os.environ.get("COMSPEC", "cmd.exe"), "/d", "/v:on", "/c", harness.name],
                        cwd=project,
                        env=environment,
                        capture_output=True,
                        timeout=30,
                        check=False,
                    )
                    self.assertEqual(result.returncode, 0, (result.stdout, result.stderr))
                    self.assertTrue(shortcut.is_file())
                    # Read only; never execute the target or write to the real desktop.
                    inspected = subprocess.run(
                        [
                            powershell,
                            "-NoProfile",
                            "-NonInteractive",
                            "-Command",
                            "$ErrorActionPreference = 'Stop'; "
                            "$ws = New-Object -ComObject WScript.Shell; "
                            "$sc = $ws.CreateShortcut($env:TEST_SHORTCUT); "
                            "@{target=$sc.TargetPath; working=$sc.WorkingDirectory; "
                            "icon=$sc.IconLocation} | ConvertTo-Json -Compress",
                        ],
                        env=environment,
                        capture_output=True,
                        text=True,
                        timeout=30,
                        check=True,
                    )
                    info = json.loads(inspected.stdout)
                    self.assertEqual(Path(info["target"]).resolve(), target.resolve())
                    self.assertEqual(Path(info["working"]).resolve(), project.resolve())
                    self.assertEqual(Path(info["icon"].rsplit(",", 1)[0]).resolve(), icon.resolve())
