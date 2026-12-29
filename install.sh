#!/bin/sh
# mist installer for macOS (Apple Silicon)
#
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/haseebeqx/mist/main/install.sh | sh
#
# Optional environment variables:
#   MIST_VERSION      Release tag to install (default: latest, e.g. v0.4.0)
#   MIST_INSTALL_DIR  Destination directory for the `mist` binary (default: ~/.local/bin)
#   MIST_FROM_SOURCE  Set to 1 to force building from source with cargo (default: 0)
#   MIST_REPO         GitHub repository in owner/name format (default: haseebeqx/mist)

set -eu

REPO="${MIST_REPO:-haseebeqx/mist}"
VERSION="${MIST_VERSION:-latest}"
INSTALL_DIR="${MIST_INSTALL_DIR:-$HOME/.local/bin}"
FROM_SOURCE="${MIST_FROM_SOURCE:-0}"
ASSET_TARGET="aarch64-apple-darwin"

info() {
  printf '[mist] %s\n' "$*"
}

warn() {
  printf '[mist] warning: %s\n' "$*" >&2
}

err() {
  printf '[mist] error: %s\n' "$*" >&2
  exit 1
}

need_cmd() {
  if ! command -v "$1" >/dev/null 2>&1; then
    err "required command '$1' was not found in PATH"
  fi
}

check_platform() {
  os=$(uname -s)
  arch=$(uname -m)

  if [ "$os" != "Darwin" ]; then
    err "unsupported OS '$os': mist currently targets macOS on Apple Silicon (Direct Metal 3/4 + UMA)"
  fi

  if [ "$arch" != "arm64" ]; then
    if [ "$arch" = "x86_64" ] && [ "$(sysctl -n sysctl.proc_translated 2>/dev/null || echo 0)" = "1" ]; then
      err "detected Rosetta 2 (x86_64) shell on Apple Silicon. Re-run natively with: arch -arm64 sh -c \"\$(curl -fsSL https://raw.githubusercontent.com/${REPO}/main/install.sh)\""
    fi
    err "unsupported architecture '$arch': mist requires Apple Silicon (arm64)"
  fi
}

resolve_latest_tag() {
  # Follow GitHub's /releases/latest redirect (avoids GitHub API rate limits)
  effective_url=$(curl -fsSLI -o /dev/null -w '%{url_effective}' "https://github.com/${REPO}/releases/latest" 2>/dev/null || true)
  tag=${effective_url##*/}
  case "$tag" in
    v*)
      printf '%s\n' "$tag"
      return 0
      ;;
    *)
      return 1
      ;;
  esac
}

verify_sha256() {
  file_path="$1"
  sha_file="$2"
  expected=$(awk '{print $1}' "$sha_file" | head -n 1)
  if [ -z "$expected" ]; then
    err "checksum file is empty or malformed"
  fi
  actual=$(shasum -a 256 "$file_path" | awk '{print $1}')
  if [ "$expected" != "$actual" ]; then
    err "SHA-256 mismatch for $(basename "$file_path") (expected $expected, got $actual)"
  fi
}

install_binary() {
  src_bin="$1"
  mkdir -p "$INSTALL_DIR"
  tmp_dest="${INSTALL_DIR}/.mist.tmp.$$"
  cp "$src_bin" "$tmp_dest"
  chmod 755 "$tmp_dest"
  # Remove macOS quarantine attribute if present
  xattr -d com.apple.quarantine "$tmp_dest" 2>/dev/null || true
  mv -f "$tmp_dest" "${INSTALL_DIR}/mist"
}

try_install_prebuilt() {
  tag="$1"
  archive="mist-${tag}-${ASSET_TARGET}.tar.gz"
  base_url="https://github.com/${REPO}/releases/download/${tag}"
  archive_path="${TMP_DIR}/${archive}"
  sha_path="${TMP_DIR}/${archive}.sha256"

  info "downloading prebuilt binary ${archive}..."
  if ! curl -fsSL "${base_url}/${archive}" -o "$archive_path" 2>/dev/null; then
    return 1
  fi

  if curl -fsSL "${base_url}/${archive}.sha256" -o "$sha_path" 2>/dev/null; then
    info "verifying SHA-256 checksum..."
    verify_sha256 "$archive_path" "$sha_path"
  else
    warn "no .sha256 checksum file found for ${archive}; skipping checksum verification"
  fi

  tar -xzf "$archive_path" -C "$TMP_DIR"
  bin_path=$(find "$TMP_DIR" -maxdepth 3 -type f -name mist | head -n 1)
  if [ -z "$bin_path" ] || [ ! -f "$bin_path" ]; then
    err "release archive did not contain a 'mist' binary"
  fi

  install_binary "$bin_path"
  return 0
}

install_from_source() {
  ref="$1"
  if ! command -v cargo >/dev/null 2>&1; then
    err "cargo is required to build from source. Install Rust via: curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh"
  fi
  if ! xcode-select -p >/dev/null 2>&1; then
    err "Xcode Command Line Tools are required to compile Metal shaders. Install via: xcode-select --install"
  fi

  if [ "$ref" = "latest" ] || [ "$ref" = "main" ]; then
    src_url="https://github.com/${REPO}/archive/refs/heads/main.tar.gz"
  else
    src_url="https://github.com/${REPO}/archive/refs/tags/${ref}.tar.gz"
  fi

  src_tar="${TMP_DIR}/mist-src.tar.gz"
  info "downloading source archive (${src_url})..."
  curl -fsSL "$src_url" -o "$src_tar"
  tar -xzf "$src_tar" -C "$TMP_DIR"

  src_dir=$(find "$TMP_DIR" -mindepth 1 -maxdepth 1 -type d | head -n 1)
  if [ -z "$src_dir" ] || [ ! -f "${src_dir}/Cargo.toml" ]; then
    err "failed to locate Cargo.toml in extracted source archive"
  fi

  info "building mist in release mode (this takes ~15-30s)..."
  (cd "$src_dir" && cargo build --release)

  if [ ! -x "${src_dir}/target/release/mist" ]; then
    err "cargo build succeeded but target/release/mist was not produced"
  fi

  install_binary "${src_dir}/target/release/mist"
}

main() {
  check_platform
  need_cmd curl
  need_cmd tar
  need_cmd shasum

  TMP_DIR=$(mktemp -d "${TMPDIR:-/tmp}/mist-install.XXXXXX")
  cleanup() {
    rm -rf "$TMP_DIR"
  }
  trap cleanup EXIT INT TERM

  installed=0
  if [ "$FROM_SOURCE" != "1" ]; then
    if [ "$VERSION" = "latest" ]; then
      if tag=$(resolve_latest_tag); then
        if try_install_prebuilt "$tag"; then
          installed=1
        else
          warn "prebuilt binary not available for ${tag}; falling back to source build"
        fi
      else
        info "no GitHub Release found yet for ${REPO}; building from source"
      fi
    else
      if try_install_prebuilt "$VERSION"; then
        installed=1
      else
        warn "prebuilt binary not found for ${VERSION}; falling back to source build"
      fi
    fi
  fi

  if [ "$installed" -ne 1 ]; then
    install_from_source "$VERSION"
  fi

  version_out=$("${INSTALL_DIR}/mist" --version 2>/dev/null || printf 'mist')
  info "installed ${version_out} to ${INSTALL_DIR}/mist"

  case ":${PATH}:" in
    *":${INSTALL_DIR}:"*) ;;
    *)
      printf '\n'
      warn "${INSTALL_DIR} is not in your PATH. Add it with:"
      printf '  echo '\''export PATH="%s:$PATH"'\'' >> ~/.zshrc && source ~/.zshrc\n' "$INSTALL_DIR"
      ;;
  esac

  printf '\nNext steps:\n'
  printf '  1. Download an official MXFP4 Mistral checkpoint (if not already cached):\n'
  printf '     hf download mistralai/NemoChonk-Nano-95B-A7B-Preview\n'
  printf '     # or for 128-256+ GiB Macs:\n'
  printf '     hf download mistralai/NemoChonk-Flash-422B-A24B-Preview\n'
  printf '  2. Start the OpenAI-compatible server or interactive chat:\n'
  printf '     mist serve\n'
  printf '     mist chat\n'
}

main "$@"
