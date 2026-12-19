#!/usr/bin/env bash
# Builds the Box3D WASM modules (SIMD and scalar) from the pinned submodule with the local patches in
# third_party/box3d-patches (applied to a copy; the submodule stays pristine) and native/rd_box3d.c, then
# writes wasm/SHA256SUMS. Requires Emscripten (emcc) at the pinned version on PATH, or EMSDK set to an
# emsdk checkout. Output is deterministic for a given emcc version and sources.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EMCC_VERSION="7.0.4"
if [ -n "${EMSDK:-}" ] && ! command -v emcc >/dev/null 2>&1; then
  # shellcheck disable=SC1091
  source "$EMSDK/emsdk_env.sh" >/dev/null 2>&1
fi
command -v emcc >/dev/null || { echo "emcc not found: install emsdk $EMCC_VERSION and set EMSDK" >&2; exit 1; }
FOUND="$(emcc --version | head -1 | sed -E 's/.* ([0-9]+\.[0-9]+\.[0-9]+) .*/\1/')"
[ "$FOUND" = "$EMCC_VERSION" ] || { echo "emcc $FOUND found; the pinned version is $EMCC_VERSION" >&2; exit 1; }
B3="$ROOT/third_party/box3d"
[ -f "$B3/include/box3d/box3d.h" ] || { echo "Box3D submodule missing: git submodule update --init" >&2; exit 1; }
OUT="$ROOT/wasm"
mkdir -p "$OUT"
TMP="$(mktemp -d)"
trap 'rm -r -- "$TMP"' EXIT
SRC="$TMP/box3d"
mkdir -p "$SRC"
cp -r "$B3/include" "$B3/src" "$SRC/"
for p in "$ROOT"/third_party/box3d-patches/*.patch; do
  patch -s -p1 -d "$SRC" --no-backup-if-mismatch < "$p" || { echo "patch failed: $p" >&2; exit 1; }
done
EXPORTS="_malloc,_free,_rd_world_create,_rd_world_destroy,_rd_add_static_box,_rd_add_capsule,_rd_destroy_body,_rd_body_mass,\
_rd_add_spherical,_rd_add_revolute,_rd_disable_collision,_rd_drive,_rd_set_kinematic,_rd_set_bodies,_rd_track,\
_rd_read,_rd_clamp_speeds,_rd_step,_rd_awake_body_count,_rd_grab,_rd_grab_move,_rd_grab_tune,_rd_grab_force,\
_rd_release,_rd_pin,_rd_pin_update,_rd_raycast,_rd_unpin,\
_rd_reserve_bodies,_rd_reserve_joints,_rd_add_body,_rd_add_shape,_rd_set_filter,_rd_set_sleep_enabled,_rd_set_enabled,_rd_set_awake,\
_rd_awake_states,_rd_set_mass,\
_rd_sphere_query,\
_rd_chains_create,_rd_chains_io,_rd_chains_destroy,_rd_chains_add_driver,_rd_chains_add_link,_rd_chains_add_pair,_rd_chains_ignore,_rd_chains_ignore_own,\
_rd_chains_tune,_rd_chains_track,_rd_chains_set,_rd_chains_read,_rd_chains_read_local,_rd_chains_masses,_rd_chains_project,_rd_chains_soft_own,_rd_world_profile,_rd_spherical_parent,_rd_revolute_parent"
# -ffp-contract=off: upstream's determinism flag. gnu17: Box3D uses nanosleep (CMake's default C extensions).
COMMON=(-O3 -std=gnu17 -ffp-contract=off -DNDEBUG -I"$SRC/include" -I"$SRC/src" -ffile-prefix-map="$SRC=./third_party/box3d" -ffile-prefix-map="$ROOT=."
  -sMODULARIZE=1 -sEXPORT_ES6=1 -sENVIRONMENT=web -sALLOW_MEMORY_GROWTH=1 -sINITIAL_MEMORY=16MB
  -sEXPORTED_FUNCTIONS="$EXPORTS" -sEXPORTED_RUNTIME_METHODS=HEAPF32 -sFILESYSTEM=0 -sASSERTIONS=0)
# One loader (box3d.mjs) serves both modules: they share imports and exports, and the loader is given the
# chosen module's bytes (instantiateWasm), so its default file name is never used. Checked below.
build() { # name, extra flags...
  local name="$1"; shift
  emcc "${COMMON[@]}" "$@" "$SRC"/src/*.c "$ROOT/native/rd_box3d.c" -o "$TMP/$name.mjs"
}
build box3d.simd -msimd128 -msse2
build box3d.scalar -DBOX3D_DISABLE_SIMD
cmp <(sed 's/box3d\.simd\.wasm/X.wasm/g' "$TMP/box3d.simd.mjs") <(sed 's/box3d\.scalar\.wasm/X.wasm/g' "$TMP/box3d.scalar.mjs") || { echo "SIMD and scalar loaders differ" >&2; exit 1; }
cp "$TMP/box3d.simd.mjs" "$OUT/box3d.mjs"
cp "$TMP/box3d.simd.wasm" "$OUT/box3d.simd.wasm"
cp "$TMP/box3d.scalar.wasm" "$OUT/box3d.scalar.wasm"
if [ "${DEBUG:-0}" = 1 ]; then
  # Assertion build (input checks on) for diagnosing invalid input; not committed.
  emcc -O1 -g -std=gnu17 -ffp-contract=off -DB3_ENABLE_ASSERT -I"$SRC/include" -I"$SRC/src" -msimd128 -msse2 "$SRC"/src/*.c "$ROOT/native/rd_box3d.c" \
    -o "$OUT/box3d.debug.mjs" -sMODULARIZE=1 -sEXPORT_ES6=1 -sENVIRONMENT=web,node -sALLOW_MEMORY_GROWTH=1 \
    -sEXPORTED_FUNCTIONS="$EXPORTS" -sEXPORTED_RUNTIME_METHODS=HEAPF32 -sFILESYSTEM=0 -sASSERTIONS=2
fi
(cd "$OUT" && sha256sum box3d.mjs box3d.simd.wasm box3d.scalar.wasm > SHA256SUMS)
ls -l "$OUT"
