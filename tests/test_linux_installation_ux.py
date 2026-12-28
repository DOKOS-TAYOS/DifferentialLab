"""Focused coverage for Linux venv launch and desktop integration."""

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BASH = shutil.which("bash")
GIO = shutil.which("gio")
DESKTOP_FILE_VALIDATE = shutil.which("desktop-file-validate")
POSIX_ONLY = pytest.mark.skipif(BASH is None or os.name != "posix", reason="POSIX scripts only")


def _create_launchers(project: Path, environment: dict[str, str]) -> Path:
    subprocess.run(
        [
            BASH or "bash",
            "-c",
            'source "$1"; create_linux_launchers "$2"',
            "bash",
            str(ROOT / "bin/linux_desktop.sh"),
            str(project),
        ],
        check=True,
        capture_output=True,
        text=True,
        env=environment,
    )
    return Path(environment["XDG_DATA_HOME"]) / "applications/DifferentialLab.desktop"


def _launcher_environment(tmp_path: Path) -> dict[str, str]:
    home = tmp_path / "home"
    home.mkdir()
    environment = os.environ.copy()
    environment.update(
        {
            "HOME": str(home),
            "XDG_CONFIG_HOME": str(tmp_path / "config"),
            "XDG_DATA_HOME": str(tmp_path / "xdg data"),
        }
    )
    environment.pop("XDG_DESKTOP_DIR", None)
    return environment


def _mock_xdg_user_dir(tmp_path: Path, environment: dict[str, str], suffix: str) -> None:
    mock_bin = tmp_path / "mock bin"
    mock_bin.mkdir()
    command = mock_bin / "xdg-user-dir"
    command.write_text(f'#!/bin/bash\nprintf "%s\\n" "$HOME{suffix}"\n', encoding="utf-8")
    command.chmod(0o755)
    environment["PATH"] = str(mock_bin) + os.pathsep + environment["PATH"]


def test_run_script_uses_installed_venv_entry_point() -> None:
    """The launcher does not depend on shell activation or system Python."""
    script = (ROOT / "bin/run.sh").read_text(encoding="utf-8")

    assert 'ENTRY_POINT=".venv/bin/differential-lab"' in script
    assert 'VENV_PYTHON=".venv/bin/python"' in script
    assert '"$VENV_PYTHON" "$ENTRY_POINT"' in script
    assert "source .venv/bin/activate" not in script
    assert "python src/main_program.py" not in script


@POSIX_ONLY
def test_desktop_helper_keeps_menu_launcher_without_desktop(tmp_path: Path) -> None:
    """A missing Desktop directory does not prevent application-menu setup."""
    project = tmp_path / "Project With Spaces"
    project.mkdir()
    environment = _launcher_environment(tmp_path)
    launcher = _create_launchers(project, environment)
    contents = launcher.read_text(encoding="utf-8")
    assert f'Exec=/bin/bash "{project}/bin/run.sh" --dev' in contents
    assert f"Icon={project}/images/DifferentialLab_icon.png" in contents
    assert not (Path(environment["HOME"]) / "DifferentialLab.desktop").exists()


@POSIX_ONLY
def test_desktop_helper_uses_xdg_desktop_directory(tmp_path: Path) -> None:
    """An explicit XDG Desktop path receives a copy of the menu launcher."""
    desktop = tmp_path / "custom desktop"
    desktop.mkdir()
    environment = _launcher_environment(tmp_path)
    environment["XDG_DESKTOP_DIR"] = str(desktop)
    launcher = _create_launchers(tmp_path / "project", environment)
    assert (desktop / "DifferentialLab.desktop").read_bytes() == launcher.read_bytes()


@POSIX_ONLY
@pytest.mark.parametrize("via_command", [False, True])
def test_desktop_helper_respects_disabled_xdg_desktop(tmp_path: Path, via_command: bool) -> None:
    """HOME means disabled, even with an existing fallback Desktop directory."""
    environment = _launcher_environment(tmp_path)
    home = Path(environment["HOME"])
    (home / "Desktop").mkdir()
    if via_command:
        _mock_xdg_user_dir(tmp_path, environment, "")
    else:
        environment["XDG_DESKTOP_DIR"] = str(home) + "/"

    launcher = _create_launchers(tmp_path / "project", environment)
    assert launcher.is_file()
    assert not (home / "DifferentialLab.desktop").exists()
    assert not (home / "Desktop/DifferentialLab.desktop").exists()


@POSIX_ONLY
def test_desktop_helper_resolves_localized_directory_with_xdg_user_dir(tmp_path: Path) -> None:
    environment = _launcher_environment(tmp_path)
    desktop = Path(environment["HOME"]) / "Escritorio"
    desktop.mkdir()
    _mock_xdg_user_dir(tmp_path, environment, "/Escritorio")
    launcher = _create_launchers(tmp_path / "project", environment)
    assert (desktop / "DifferentialLab.desktop").read_bytes() == launcher.read_bytes()


SPECIAL_PATH = 'project = 50% done $dollar `quoted` "name" \\slash ñ '


def _install_entry_point_probe(project: Path) -> None:
    (project / "bin").mkdir(parents=True)
    shutil.copyfile(ROOT / "bin/run.sh", project / "bin/run.sh")
    entry_point = project / ".venv/bin/differential-lab"
    entry_point.parent.mkdir(parents=True)
    (entry_point.parent / "python").symlink_to(sys.executable)
    # Mimic pip's shell/Python launcher for a long or space-containing path.
    # The shell would expand special characters in this interpreter path.
    entry_point.write_text(
        "#!/bin/sh\n"
        f'\'\'\'exec\' "{entry_point.parent / "python"}" "$0" "$@"\n'
        "' '''\n"
        "import os\nfrom pathlib import Path\n"
        'marker = Path(os.environ["MARKER"])\n'
        'temporary = marker.with_suffix(".tmp")\n'
        'temporary.write_text(os.getcwd(), encoding="utf-8")\n'
        "temporary.replace(marker)\n",
        encoding="utf-8",
    )
    entry_point.chmod(0o755)


def _assert_entry_point_launched(marker: Path, project: Path) -> None:
    deadline = time.monotonic() + 5
    while not marker.exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert marker.read_text(encoding="utf-8") == str(project)


@POSIX_ONLY
@pytest.mark.parametrize("mode", ["--dev", "--background"])
def test_run_script_dispatches_entry_point_with_literal_interpreter_path(
    tmp_path: Path, mode: str
) -> None:
    project = tmp_path / SPECIAL_PATH
    _install_entry_point_probe(project)
    marker = tmp_path / "marker"
    environment = os.environ.copy()
    environment["MARKER"] = str(marker)
    subprocess.run(
        [BASH or "bash", str(project / "bin/run.sh"), mode],
        check=True,
        cwd=tmp_path,
        env=environment,
    )
    _assert_entry_point_launched(marker, project)


@POSIX_ONLY
def test_desktop_helper_escapes_literal_paths(tmp_path: Path) -> None:
    """Percent field codes and shell-like filename characters are literal data."""
    environment = _launcher_environment(tmp_path)
    project = tmp_path / SPECIAL_PATH
    project.mkdir()
    launcher = _create_launchers(project, environment)
    contents = launcher.read_text(encoding="utf-8")
    assert "50%% done" in contents
    assert r"\\$dollar" in contents
    assert r'\\"name\\"' in contents
    assert r"\\\\slash" in contents
    assert r"ñ\s" in contents
    if DESKTOP_FILE_VALIDATE:
        result = subprocess.run(
            [DESKTOP_FILE_VALIDATE, str(launcher)], capture_output=True, text=True, check=True
        )
        assert not result.stdout and not result.stderr


@POSIX_ONLY
@pytest.mark.skipif(GIO is None, reason="Requires the GIO desktop launcher")
def test_desktop_launcher_runs_venv_entry_point_with_literal_path(tmp_path: Path) -> None:
    """Exercise a real desktop-entry parser/dispatcher without launching the GUI."""
    environment = _launcher_environment(tmp_path)
    project = tmp_path / SPECIAL_PATH
    _install_entry_point_probe(project)
    marker = tmp_path / "marker"
    environment["MARKER"] = str(marker)
    launcher = _create_launchers(project, environment)
    subprocess.run([GIO or "gio", "launch", str(launcher)], check=True, env=environment)
    _assert_entry_point_launched(marker, project)


@POSIX_ONLY
@pytest.mark.parametrize("check_exit_code", [0, 1])
def test_setup_checks_dependencies_in_project_venv(tmp_path: Path, check_exit_code: int) -> None:
    """Setup checks the installed environment and fails closed on dependency conflicts."""
    project = tmp_path / "project"
    (project / "bin").mkdir(parents=True)
    shutil.copyfile(ROOT / "bin/setup.sh", project / "bin/setup.sh")
    (project / ".env.example").write_text("UI_FONT_SIZE=13\n", encoding="utf-8")
    mock_bin = tmp_path / "mock bin"
    mock_bin.mkdir()
    system_python = mock_bin / "python3"
    system_python.write_text("#!/bin/bash\nexit 0\n", encoding="utf-8")
    system_python.chmod(0o755)
    venv_python = project / ".venv/bin/python"
    venv_python.parent.mkdir(parents=True)
    venv_python.write_text(
        '#!/bin/bash\nprintf "%s\\n" "$*" >> "$PIP_CALLS"\n'
        'if [[ "$*" == "-m pip check" ]]; then exit "$CHECK_EXIT_CODE"; fi\n',
        encoding="utf-8",
    )
    venv_python.chmod(0o755)
    calls = tmp_path / "pip calls"
    environment = os.environ.copy()
    environment.update(
        {
            "PATH": str(mock_bin) + os.pathsep + environment["PATH"],
            "PIP_CALLS": str(calls),
            "CHECK_EXIT_CODE": str(check_exit_code),
        }
    )
    result = subprocess.run(
        [BASH or "bash", str(project / "bin/setup.sh")],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        env=environment,
    )
    assert calls.read_text(encoding="utf-8").splitlines() == [
        "-m pip install --upgrade pip",
        "-m pip install -e .",
        "-m pip check",
    ]
    assert result.returncode == check_exit_code
    assert (project / ".env").exists() == (check_exit_code == 0)
    assert ("Setup Complete!" in result.stdout) == (check_exit_code == 0)
