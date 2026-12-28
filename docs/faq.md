# FAQ and Troubleshooting

## The app does not start

- Confirm Python 3.12+ is installed.
- Run setup again:
  - Windows: `bin\setup.bat`
  - Linux/macOS: `./bin/setup.sh`
- Run in foreground/dev mode to see errors:
  - Windows: `bin\run.bat --dev`
  - Linux/macOS: `./bin/run.sh --dev`

## Linux/macOS dependency or import errors

From the project directory, check the exact environment used by the launcher:

```bash
.venv/bin/python --version
.venv/bin/python -m pip check
.venv/bin/python -m pip show numpy scipy matplotlib
```

If setup reports a conflict, review the conflicting distributions and resolve
them inside `.venv`, then rerun `./bin/setup.sh`. Avoid installing into system
Python to repair this environment. If `pip check` succeeds but an error persists,
run `./bin/run.sh --dev` and retain the actual traceback. Dependency metadata
checks do not guarantee runtime/API compatibility.

## Linux Desktop launcher missing or not starting (including XFCE)

The optional `install.sh` helper creates the menu launcher at
`$XDG_DATA_HOME/applications/DifferentialLab.desktop` (by default,
`~/.local/share/applications/DifferentialLab.desktop`). Look for DifferentialLab
in the Applications menu in XFCE. A separate Desktop launcher is copied only
when the configured XDG Desktop directory exists and is enabled. On systems
without an XDG Desktop location, an existing `~/Desktop` is used as a fallback.
The home directory itself means the Desktop location is disabled.

If you cloned and ran only `bin/setup.sh`, or need to regenerate the launchers
for an existing working installation, run the following from the project
directory in Bash:

```bash
source bin/linux_desktop.sh
create_linux_launchers "$(pwd)"
```

The script prints the actual launcher locations. If the desktop environment
requires you to confirm a launcher is trusted, first inspect the generated file
and follow its normal trust-confirmation interface. For startup errors, use
`./bin/run.sh --dev` to see the traceback in a terminal.

## Tkinter import errors

The GUI requires Tkinter support in your Python installation.

- Linux: install `python3-tk` or the equivalent package for your distribution.
- Windows/macOS: reinstall Python and ensure Tk support is included.

## `ModuleNotFoundError` when running manually

Run from the project root, the directory that contains `src/`.

Alternative:

```bash
pip install -e .
differential-lab
```

## The Windows production run gives no useful error

`bin\run.bat` defaults to production mode and starts with `pythonw`, which does
not keep a visible console.

Use this while debugging:

```bat
bin\run.bat --dev
```

## Linux/macOS background mode starts but no window appears

Run in foreground mode:

```bash
./bin/run.sh --dev
```

Or inspect:

```text
logs/run.log
```

## Complex problem runs too slowly

- Start from the module defaults or a lower resolution before scaling up.
- For 2D models, reduce `nx` and `ny`; for Aerodynamics 3D, reduce `nx`, `ny`, and `nz`.
- Shorten `t_max` and increase the saved-output interval where available; large volumetric histories consume memory quickly.
- Build the Aerodynamics 3D streamline cache only when needed: it traces every saved frame and remains cached for that Results window.
- Treat animation and MP4 export as additional work, especially for long histories or volumetric views.

## Numerical blow-up or NaNs

- Reduce `dt`.
- Use more stable model settings.
- Validate boundary-condition selection.
- Check drift/invariant metrics in result dialogs.
- Start from a low-resolution run before increasing grid size.

## Update checks fail

- Disable in `.env` with `CHECK_UPDATES=false` for offline or restricted environments.
- Verify `UPDATE_CHECK_URL` is reachable if checks are enabled.
- Run with `LOG_CONSOLE=true` to see update-check logging in the terminal.

## Logs are not written

- Check `LOG_FILE`, `LOG_MAX_BYTES`, and `LOG_BACKUP_COUNT` in `.env`.
- Relative `LOG_FILE` paths are resolved from the project root.
- Nested paths such as `logs/app.log` are supported.
- If file logging fails, the application falls back to console logging.

## Sphinx docs build errors

- Install docs extras: `pip install -e ".[docs]"`.
- Build from the repository root.
- Remove stale `docs/_build/` if needed and rebuild.

Windows:

```bat
python -m sphinx -W --keep-going -b html docs docs/_build/html
```

Linux/macOS:

```bash
python -m sphinx -W --keep-going -b html docs docs/_build/html
```
