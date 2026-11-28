#!/usr/bin/env bash
# build.sh -- compile the standalone SwiGLU activation operator into a torch-free
# shared object with one embedded target cubin (no runtime ptxas/JIT).
#
# Runtime dependency boundary (the point of the native-engine campaign): the
# produced .so links ONLY libcudart (+ libc / libstdc++ / libgcc_s) and the
# NVIDIA driver. Verify with
#   objdump -p  prebuilt/sm_100/libenginetailor_swiglu.so | grep NEEDED
#   nm -D -u    prebuilt/sm_100/libenginetailor_swiglu.so
# There must be NO libtorch* / libc10* / libtvm_ffi* / libflashinfer* / sgl* NEEDED.
#
# Build-time tools (nvcc / ptxas / CUDA headers) are allowed but NOT shipped: the
# cubin is embedded so the runtime never invokes the toolchain.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="$HERE/src/swiglu.cu"
INC="$HERE/include"
ARCH="${ENGINETAILOR_SWIGLU_ARCH:-sm_100}"   # SM100=sm_100; Jetson AGX Thor=sm_110.
if [[ ! "$ARCH" =~ ^sm_[0-9]+a?$ ]]; then
    echo "unsupported ENGINETAILOR_SWIGLU_ARCH=$ARCH (expected sm_<digits>[a])" >&2
    exit 2
fi
COMPUTE_ARCH="compute_${ARCH#sm_}"
OUTDIR="$HERE/prebuilt/$ARCH"
OUT="$OUTDIR/libenginetailor_swiglu.so"
PROV="$OUTDIR/provenance.txt"

NVCC="${NVCC:-nvcc}"
BUILD_LOG="$(mktemp "${TMPDIR:-/tmp}/enginetailor-swiglu-build.XXXXXX")"
trap 'rm -f "$BUILD_LOG"' EXIT

mkdir -p "$OUTDIR"

# -gencode ...code=$ARCH embeds a SASS cubin (no PTX) so the driver loads it
# directly on the selected architecture with no JIT.
# --cudart shared keeps libcudart as a DT_NEEDED shared dep (allowed) rather than
#   static-linking it.
# -Xcompiler -fPIC, -shared: a position-independent shared object.
FLAGS=(-shared -Xcompiler -fPIC --cudart shared
       -gencode "arch=${COMPUTE_ARCH},code=${ARCH}"
       -O3 -lineinfo --ptxas-options=-v -std=c++17 -I"$INC")

echo "== nvcc build =="
echo "src:   $SRC"
echo "out:   $OUT"
echo "flags: ${FLAGS[*]}"
# pipefail makes an nvcc failure terminal while tee preserves the exact ptxas
# resource report in provenance. Never hide a compile error and then accept a
# stale artifact.
"$NVCC" "${FLAGS[@]}" "$SRC" -o "$OUT" 2>&1 | tee "$BUILD_LOG"
test -s "$OUT"

# --- provenance record (committed alongside the .so) ---------------------------
{
    echo "# enginetailor_swiglu build provenance"
    echo "built_arch: ${ARCH}"
    echo "compute_arch: ${COMPUTE_ARCH}"
    echo "flags: ${FLAGS[*]}"
    echo "so_mtime: $(date -u -r "$OUT" +%Y-%m-%dT%H:%M:%SZ)"
    echo
    echo "## source/build sha256"
    sha256sum "$SRC" "$INC/enginetailor_swiglu.h" "$HERE/build.sh"
    echo
    echo "## nvcc/ptxas resource output"
    cat "$BUILD_LOG"
    echo
    echo "## nvcc --version"
    "$NVCC" --version
    echo
    echo "## ptxas --version"
    ptxas --version || true
    echo
    echo "## artifact sha256"
    sha256sum "$OUT"
    echo
    echo "## objdump -p (NEEDED)"
    objdump -p "$OUT" | grep NEEDED || true
    echo
    echo "## nm -D -u (undefined dynamic symbols)"
    nm -D -u "$OUT" || true
    echo
    echo "## embedded cubin arch (cuobjdump -lelf)"
    cuobjdump -lelf "$OUT" 2>/dev/null || true
    echo
    echo "## cuobjdump resource usage"
    cuobjdump -res-usage "$OUT" 2>/dev/null || true
    echo
    echo "## SASS memory ops (want vector LDG/STG, not scalar-only traffic)"
    cuobjdump -sass "$OUT" 2>/dev/null | grep -E "LDG|STG" | sort | uniq -c || true
} > "$PROV"

echo "== done =="
echo "artifact:   $OUT"
echo "provenance: $PROV"
grep -E "NEEDED" "$PROV" || true
