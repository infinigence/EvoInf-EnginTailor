#!/usr/bin/env bash
# build.sh -- compile the standalone fused add-RMSNorm operator into a torch-free
# shared object with an embedded sm_100 cubin (no runtime ptxas/JIT needed).
#
# Runtime dependency boundary (the point of candidate A): the produced .so links
# ONLY libcudart (+ libc / libstdc++ / libgcc_s) and the NVIDIA driver. Verify with
#   objdump -p  prebuilt/sm_100/libenginetailor_rmsnorm_a.so | grep NEEDED
#   nm -D -u    prebuilt/sm_100/libenginetailor_rmsnorm_a.so
# There must be NO libtorch* / libc10* / libtvm_ffi* / libflashinfer* / sgl* NEEDED.
#
# Build-time tools (nvcc / ptxas / CUDA headers) are allowed but NOT shipped: the
# cubin is embedded so the runtime never invokes the toolchain (which the campaign
# p1-build-only-removal step blocks at serve time).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="$HERE/src/rmsnorm_a.cu"
INC="$HERE/include"
OUTDIR="$HERE/prebuilt/sm_100"
OUT="$OUTDIR/libenginetailor_rmsnorm_a.so"
PROV="$OUTDIR/provenance.txt"

ARCH="${ENGINETAILOR_RMSNORM_A_ARCH:-sm_100}"      # SM100 == sm_100 (compute capability 10.0)
NVCC="${NVCC:-nvcc}"

mkdir -p "$OUTDIR"

# -gencode ...code=sm_100 embeds a SASS cubin (no PTX) so the driver loads it
#   directly on CC 10.0 with no JIT.
# --cudart shared keeps libcudart as a DT_NEEDED shared dep (allowed) rather than
#   static-linking it.
# -Xcompiler -fPIC, -shared: a position-independent shared object.
FLAGS=(-shared -Xcompiler -fPIC --cudart shared
       -gencode "arch=compute_100,code=${ARCH}"
       -O3 -std=c++17 -I"$INC")

echo "== nvcc build =="
echo "src:   $SRC"
echo "out:   $OUT"
echo "flags: ${FLAGS[*]}"
"$NVCC" "${FLAGS[@]}" "$SRC" -o "$OUT"

# --- provenance record (committed alongside the .so) ---------------------------
{
    echo "# enginetailor_rmsnorm_a build provenance"
    echo "built_arch: ${ARCH}"
    echo "flags: ${FLAGS[*]}"
    echo
    echo "## nvcc --version"
    "$NVCC" --version
    echo
    echo "## ptxas --version"
    ptxas --version || true
    echo
    echo "## sha256(.so)"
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
} > "$PROV"

echo "== done =="
echo "artifact:   $OUT"
echo "provenance: $PROV"
grep -E "NEEDED" "$PROV" || true
