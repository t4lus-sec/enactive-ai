#!/usr/bin/env bash
set -euo pipefail

# Enactive AI setup & launcher:
# - Installs Kitty if not already installed (needed for crisp inline images and
#   modern keyboard protocol support).
# - Builds the release binary when missing or out of date.
# - Installs the `enactive-ai` command into ~/.local/bin (auto-launching in Kitty).
# - Starts Enactive AI in Kitty (unless --no-launch is passed).

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN_PATH="$REPO_DIR/target/release/s0ma"
LOCAL_BIN="$HOME/.local/bin"
LAUNCHER="$LOCAL_BIN/enactive-ai"

REBUILD=0
LAUNCH=1
HOST_MODE=0
APP_ARGS=()

usage() {
  cat <<'EOF'
Usage: ./setup.sh [options] [-- <enactive-ai args...>]

Options:
  --rebuild     Force a fresh `cargo build --release`
  --host        Configure host mode (run commands on this computer instead of a VM)
  --no-launch   Install Kitty, build, and install `enactive-ai` without launching
  -h, --help    Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --rebuild) REBUILD=1; shift ;;
    --host) HOST_MODE=1; shift ;;
    --no-launch) LAUNCH=0; shift ;;
    -h|--help) usage; exit 0 ;;
    --) shift; APP_ARGS+=("$@"); break ;;
    *) APP_ARGS+=("$1"); shift ;;
  esac
done

export PATH="$LOCAL_BIN:$HOME/.local/kitty.app/bin:$HOME/.cargo/bin:$PATH"

log() { printf '[setup] %s\n' "$*"; }
warn() { printf '[setup] warning: %s\n' "$*" >&2; }
die() { printf '[setup] error: %s\n' "$*" >&2; exit 1; }

find_kitty() {
  if command -v kitty >/dev/null 2>&1; then
    command -v kitty
  elif [[ -x "$HOME/.local/kitty.app/bin/kitty" ]]; then
    printf '%s\n' "$HOME/.local/kitty.app/bin/kitty"
  elif [[ -x "/Applications/kitty.app/Contents/MacOS/kitty" ]]; then
    printf '%s\n' "/Applications/kitty.app/Contents/MacOS/kitty"
  else
    return 1
  fi
}

install_kitty() {
  local kitty_path
  if kitty_path="$(find_kitty)"; then
    log "kitty found at $kitty_path"
    return 0
  fi

  log "kitty not found; installing..."
  mkdir -p "$LOCAL_BIN"

  # Prefer the official upstream binary installer (no sudo required, works on
  # Ubuntu/Debian/Fedora/Arch/macOS and gives the latest Kitty graphics support).
  if command -v curl >/dev/null 2>&1; then
    if curl -fsSL https://sw.kovidgoyal.net/kitty/installer.sh | sh /dev/stdin launch=n; then
      if [[ -x "$HOME/.local/kitty.app/bin/kitty" ]]; then
        ln -sf "$HOME/.local/kitty.app/bin/kitty" "$LOCAL_BIN/kitty"
      fi
      if [[ -x "$HOME/.local/kitty.app/bin/kitten" ]]; then
        ln -sf "$HOME/.local/kitty.app/bin/kitten" "$LOCAL_BIN/kitten"
      fi
      if kitty_path="$(find_kitty)"; then
        log "installed kitty at $kitty_path"
        return 0
      fi
    else
      warn "official kitty installer failed; falling back to system package manager"
    fi
  fi

  # Package-manager fallback.
  local sudo_cmd=()
  if [[ "${EUID:-$(id -u)}" -ne 0 ]] && command -v sudo >/dev/null 2>&1; then
    sudo_cmd=(sudo)
  fi

  if command -v apt-get >/dev/null 2>&1; then
    "${sudo_cmd[@]}" apt-get update && "${sudo_cmd[@]}" apt-get install -y kitty
  elif command -v dnf >/dev/null 2>&1; then
    "${sudo_cmd[@]}" dnf install -y kitty
  elif command -v pacman >/dev/null 2>&1; then
    "${sudo_cmd[@]}" pacman -S --noconfirm kitty
  elif command -v brew >/dev/null 2>&1; then
    brew install --cask kitty
  else
    warn "could not install kitty automatically; install it from https://sw.kovidgoyal.net/kitty/binary/"
    return 1
  fi

  if kitty_path="$(find_kitty)"; then
    log "installed kitty at $kitty_path"
    return 0
  fi
  return 1
}

configure_kitty_theme() {
  local kitty_dir="${XDG_CONFIG_HOME:-$HOME/.config}/kitty"
  local theme_file="$kitty_dir/breath.conf"
  local kitty_conf="$kitty_dir/kitty.conf"

  mkdir -p "$kitty_dir"
  cat > "$theme_file" <<'EOF'
# Ubuntu Ptyxis "Breath" (Dark) color palette
background            #080D14
foreground            #17A88B
cursor                #17A88B
cursor_text_color     #080D14
selection_background  #17A88B
selection_foreground  #080D14
url_color             #1D99F3

wayland_titlebar_color  background
active_tab_foreground   #FCFCFC
active_tab_background   #1E2229
inactive_tab_foreground #7F8C8D
inactive_tab_background #080D14

color0  #1E2229
color1  #ED1515
color2  #44853A
color3  #F67400
color4  #1D99F3
color5  #9B59B6
color6  #1ABC9C
color7  #FCFCFC
color8  #7F8C8D
color9  #C0392B
color10 #55A649
color11 #FDBC4B
color12 #3DAEE9
color13 #8E44AD
color14 #16A085
color15 #FFFFFF
EOF

  if [[ ! -f "$kitty_conf" ]]; then
    cat > "$kitty_conf" <<'EOF'
# Added by enactive-ai setup.sh
include breath.conf
EOF
    log "configured Kitty with Ubuntu Breath (Dark) theme ($kitty_conf)"
  elif ! grep -Eq '^[[:space:]]*(background|include)[[:space:]]' "$kitty_conf"; then
    printf '\n# Added by enactive-ai setup.sh\ninclude breath.conf\n' >> "$kitty_conf"
    log "added Ubuntu Breath (Dark) theme to $kitty_conf"
  else
    log "wrote $theme_file (kept existing colors in $kitty_conf)"
  fi
}

ensure_rust() {
  if command -v cargo >/dev/null 2>&1; then
    return 0
  fi
  if command -v curl >/dev/null 2>&1; then
    log "cargo not found; installing Rust via rustup..."
    curl --proto '=https' --tlsv1.2 -fsSL https://sh.rustup.rs | sh -s -- -y
    export PATH="$HOME/.cargo/bin:$PATH"
  fi
  command -v cargo >/dev/null 2>&1 || die "Rust/cargo is required (https://rustup.rs)"
}

needs_build() {
  [[ "$REBUILD" -eq 1 ]] && return 0
  [[ ! -x "$BIN_PATH" ]] && return 0
  [[ "$REPO_DIR/Cargo.toml" -nt "$BIN_PATH" ]] && return 0
  [[ "$REPO_DIR/Cargo.lock" -nt "$BIN_PATH" ]] && return 0
  if [[ -n "$(find "$REPO_DIR/src" -type f -newer "$BIN_PATH" -print -quit 2>/dev/null)" ]]; then
    return 0
  fi
  return 1
}

build_harness() {
  if needs_build; then
    ensure_rust
    log "building release binary..."
    cargo build --release --manifest-path "$REPO_DIR/Cargo.toml"
  else
    log "release binary is up to date ($BIN_PATH)"
  fi
}

ensure_runtime_files() {
  mkdir -p "$REPO_DIR/prompts" "$REPO_DIR/data"
  if [[ ! -f "$REPO_DIR/prompts/system.txt" ]]; then
    cat > "$REPO_DIR/prompts/system.txt" <<'EOF'
You are a capable, honest assistant working alongside the operator in this harness.
Be concise, verify claims directly with tools before asserting them, and ask when in doubt.
EOF
    log "created starter prompts/system.txt (edit it to customize the system prompt)"
  fi
  if [[ "$HOST_MODE" -eq 1 ]]; then
    if [[ -f "$REPO_DIR/data/machine.json" ]] && grep -Eq '"host"[[:space:]]*:[[:space:]]*true' "$REPO_DIR/data/machine.json"; then
      log "host mode already configured in data/machine.json"
    else
      printf '{\n  "host": true,\n  "approval_given": false\n}\n' > "$REPO_DIR/data/machine.json"
      log "configured host mode in data/machine.json"
    fi
  fi
  if ! command -v tmux >/dev/null 2>&1; then
    warn "tmux is not installed; install it (e.g. sudo apt install tmux) for shared shell tabs"
  fi
}

install_launcher() {
  mkdir -p "$LOCAL_BIN"
  cat > "$LAUNCHER" <<EOF
#!/usr/bin/env bash
set -euo pipefail

REPO_DIR=$(printf '%q' "$REPO_DIR")
BIN="\$REPO_DIR/target/release/s0ma"
export PATH="\$HOME/.local/bin:\$HOME/.local/kitty.app/bin:\$PATH"

if [[ ! -x "\$BIN" ]]; then
  exec "\$REPO_DIR/setup.sh" "\$@"
fi

# Non-interactive subcommands and remote SSH bridges run in place.
for arg in "\$@"; do
  case "\$arg" in
    -h|--help|--print-system-prompt*|--print-tools|--mistake-view|--skill-cutoff|--fact-calibration|--recall-eval|--bridge|--laptop|--with-mcp|--assume-vm-wake)
      exec "\$BIN" "\$@"
      ;;
  esac
done

if [[ "\${ENACTIVE_AI_NO_KITTY:-0}" == "1" ]] \\
   || [[ -n "\${KITTY_WINDOW_ID:-}" ]] \\
   || [[ "\${TERM:-}" == *kitty* ]] \\
   || [[ "\${TERM_PROGRAM:-}" == "ghostty" ]] \\
   || [[ -n "\${GHOSTTY_RESOURCES_DIR:-}" ]] \\
   || [[ -z "\${WAYLAND_DISPLAY:-}\${DISPLAY:-}" ]]; then
  exec "\$BIN" "\$@"
fi

KITTY_BIN="\$(command -v kitty 2>/dev/null || true)"
if [[ -z "\$KITTY_BIN" && -x "\$HOME/.local/kitty.app/bin/kitty" ]]; then
  KITTY_BIN="\$HOME/.local/kitty.app/bin/kitty"
elif [[ -z "\$KITTY_BIN" && -x "/Applications/kitty.app/Contents/MacOS/kitty" ]]; then
  KITTY_BIN="/Applications/kitty.app/Contents/MacOS/kitty"
fi

if [[ -n "\$KITTY_BIN" ]]; then
  exec "\$KITTY_BIN" --title "Enactive AI" --class enactive-ai "\$BIN" "\$@"
fi

exec "\$BIN" "\$@"
EOF
  chmod +x "$LAUNCHER"
  log "installed launcher at $LAUNCHER"

  # Add ~/.local/bin to shell rc files if not already present.
  local path_line='export PATH="$HOME/.local/bin:$HOME/.local/kitty.app/bin:$PATH"'
  for rc in "$HOME/.bashrc" "$HOME/.zshrc"; do
    if [[ -f "$rc" ]] && ! grep -Fq '.local/bin' "$rc"; then
      printf '\n# Added by enactive-ai setup.sh\n%s\n' "$path_line" >> "$rc"
      log "added ~/.local/bin to $rc"
    fi
  done

  # Optional Linux desktop launcher entry when running on a desktop session.
  if [[ -d "$HOME/.local/share/applications" || -n "${XDG_CURRENT_DESKTOP:-}" ]]; then
    mkdir -p "$HOME/.local/share/applications"
    cat > "$HOME/.local/share/applications/enactive-ai.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=Enactive AI
Comment=Enactive AI Harness (in Kitty)
Exec=$LAUNCHER
Icon=utilities-terminal
Terminal=false
Categories=Development;Utility;
EOF
  fi
}

install_kitty || true
configure_kitty_theme
build_harness
ensure_runtime_files
install_launcher

if [[ "$LAUNCH" -eq 0 ]]; then
  log "setup complete. Run 'enactive-ai' (or './setup.sh') to launch in Kitty."
  exit 0
fi

log "starting Enactive AI..."
if [[ ${#APP_ARGS[@]} -gt 0 ]]; then
  exec "$LAUNCHER" "${APP_ARGS[@]}"
else
  exec "$LAUNCHER"
fi
