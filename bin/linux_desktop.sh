#!/usr/bin/env bash
# Create Linux application-menu and optional Desktop launchers.

desktop_entry_value() {
    local value="$1"
    # Desktop Entry string escaping is distinct from Exec argument quoting.
    value="${value//\\/\\\\}"
    value="${value//$'\n'/\\n}"
    value="${value//$'\r'/\\r}"
    value="${value//$'\t'/\\t}"
    # Preserve trailing spaces in path values instead of letting parsers trim them.
    local suffix=""
    while [[ "$value" == *' ' ]]; do
        value="${value% }"
        suffix="\\s$suffix"
    done
    printf '%s%s' "$value" "$suffix"
}

desktop_entry_exec_arg() {
    local value="$1"
    # Quote a literal argument and prevent expansion of Desktop Entry field codes.
    value="${value//%/%%}"
    value="${value//\\/\\\\}"
    value="${value//\"/\\\"}"
    value="${value//\$/\\\$}"
    value="${value//\`/\\\`}"
    desktop_entry_value "\"$value\""
}

create_linux_launchers() {
    local project_dir="$1"
    local data_home="${XDG_DATA_HOME:-$HOME/.local/share}"
    local applications_dir="$data_home/applications"
    local app_launcher="$applications_dir/DifferentialLab.desktop"
    local desktop_dir=""
    local run_script="$project_dir/bin/run.sh"
    local icon_path="$project_dir/images/DifferentialLab_icon.png"
    # A fixed executable and literal script argument also support paths containing '='.
    # run.sh launches the project's installed .venv entry point in foreground mode.
    local exec_value="/bin/bash $(desktop_entry_exec_arg "$run_script") --dev"

    mkdir -p "$applications_dir"
    cat > "$app_launcher" << EOF
[Desktop Entry]
Version=1.0
Type=Application
Name=DifferentialLab
Comment=Launch DifferentialLab
Exec=$exec_value
Path=$(desktop_entry_value "$project_dir")
Icon=$(desktop_entry_value "$icon_path")
Terminal=false
EOF
    chmod +x "$app_launcher"
    echo "Application-menu launcher created: $app_launcher"

    if [ -n "${XDG_DESKTOP_DIR:-}" ]; then
        desktop_dir="$XDG_DESKTOP_DIR"
    elif command -v xdg-user-dir >/dev/null 2>&1; then
        desktop_dir="$(xdg-user-dir DESKTOP 2>/dev/null || true)"
    fi
    if [ -z "$desktop_dir" ] && [ -d "$HOME/Desktop" ]; then
        desktop_dir="$HOME/Desktop"
    fi

    # XDG uses the home directory itself to indicate a disabled user directory.
    if [ -n "$desktop_dir" ] && [ -d "$desktop_dir" ] && [ ! "$desktop_dir" -ef "$HOME" ]; then
        cp "$app_launcher" "$desktop_dir/DifferentialLab.desktop"
        chmod +x "$desktop_dir/DifferentialLab.desktop"
        echo "Desktop launcher created: $desktop_dir/DifferentialLab.desktop"
    else
        echo "No usable Desktop directory found; application-menu launcher is available."
    fi
}
