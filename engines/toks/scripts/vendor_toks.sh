#!/usr/bin/env bash
#
# Fetch toks at a pinned commit and build its static library.
#
# toks is plain C17 plus hand-written arm64 (NEON) and x86-64 (AVX2, AVX-512)
# kernels, built by its own Makefile with clang. Only `libtoks.a` is built: no
# tests, no shared library, no libtoks_img.
#
# Usage:  bash engines/toks/scripts/vendor_toks.sh
# Result: engines/toks/vendor/lib/libtoks.a  (+ vendor/COMMIT, vendor/VERSION)

set -euo pipefail

# master after actual-computer/toks#120, past the v0.4.2 tag; toks.h still says 0.4.2.
TOKS_COMMIT="090878c7b17b59f1c360f63838d07506140671af"
TOKS_REPO="https://github.com/actual-computer/toks.git"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
VENDOR="$ROOT/vendor"
CHECKOUT="$VENDOR/toks"
BUILD="$VENDOR/build"
LIBDIR="$VENDOR/lib"

echo "==> vendoring toks @ ${TOKS_COMMIT:0:12}"

if [ -f "$VENDOR/COMMIT" ] && [ "$(cat "$VENDOR/COMMIT")" = "$TOKS_COMMIT" ] \
   && [ -f "$CHECKOUT/include/toks.h" ]; then
  echo "    checkout already at pinned commit, skipping fetch"
else
  rm -rf "$CHECKOUT"
  mkdir -p "$CHECKOUT"
  git init --quiet "$CHECKOUT"
  git -C "$CHECKOUT" remote add origin "$TOKS_REPO"
  git -C "$CHECKOUT" fetch --quiet --depth 1 origin "$TOKS_COMMIT"
  git -C "$CHECKOUT" checkout --quiet FETCH_HEAD
fi

# toks builds with clang 21 (its SPEC §11); older clang rejects its asm. On
# Linux without one, use toks's own pinned LLVM 21.1.8 release tarball
# (sha256-checked by tools/ci/llvm.sh), the compiler its CI and receipts use.
clang_major() {
  { "$1" --version 2>/dev/null || true; } | sed -n 's/.*clang version \([0-9][0-9]*\).*/\1/p' | head -1
}
CC_BIN="${CC:-clang}"
AR_BIN="${AR:-ar}"
major="$(clang_major "$CC_BIN")"
if [ -z "$major" ] || [ "$major" -lt 21 ]; then
  if [ "$(uname -s)" != Linux ]; then
    echo "!!  toks needs clang 21 or newer; $CC_BIN is ${major:-not clang}. Set CC." >&2
    exit 1
  fi
  echo "    $CC_BIN is ${major:-not clang}; fetching toks's pinned LLVM 21.1.8"
  sh "$CHECKOUT/tools/ci/llvm.sh"
  CC_BIN="$HOME/.cache/toks-llvm/21.1.8/bin/clang"
  AR_BIN="$HOME/.cache/toks-llvm/21.1.8/bin/llvm-ar"
fi

rm -rf "$BUILD" "$LIBDIR"
mkdir -p "$LIBDIR"
make -C "$CHECKOUT" -j "$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)" \
  CC="$CC_BIN" AR="$AR_BIN" BUILD_DIR="$BUILD" "$BUILD/libtoks.a"
cp "$BUILD/libtoks.a" "$LIBDIR/libtoks.a"
echo "$TOKS_COMMIT" > "$VENDOR/COMMIT"
sed -n 's/^#define TOKS_VERSION *"\(.*\)"/\1/p' "$CHECKOUT/include/toks.h" > "$VENDOR/VERSION"

echo "==> built $LIBDIR/libtoks.a ($(wc -c < "$LIBDIR/libtoks.a" | tr -d ' ') bytes)"
echo "    now: cargo build --release -p tokbench --features toks"
