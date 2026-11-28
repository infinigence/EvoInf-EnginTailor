#!/usr/bin/env bash
# Build the standalone, torch-free fused add-RMSNorm .so for SM100 sm_100.
#
# Build-time tools (nvcc / ptxas) ARE allowed; the produced runtime .so links
# only libcudart + system libs + the CUDA driver -- no torch / tvm-ffi /
# flashinfer / sglang / triton. Verify with:  objdump -p <so> | grep NEEDED
#
# Usage: native/rmsnorm_b/build.sh [output_so]
# Default output: native/rmsnorm_b/prebuilt/sm_100/librmsnorm_b.so
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="$HERE/src/rmsnorm_b.cu"
INC="$HERE/include"
OUT="${1:-$HERE/prebuilt/sm_100/librmsnorm_b.so}"
mkdir -p "$(dirname "$OUT")"

# sm_100 = NVIDIA SM100 (Blackwell datacenter). Bundle the sm_100 cubin (SASS)
# and keep compute_100 PTX for forward-compat JIT.
GENCODE="-gencode=arch=compute_100,code=sm_100 -gencode=arch=compute_100,code=compute_100"

echo "== nvcc / ptxas versions =="
nvcc --version | tail -n 2
ptxas --version | tail -n 1

echo "== compiling $SRC -> $OUT =="
nvcc -O3 -std=c++17 --shared -Xcompiler -fPIC -lineinfo \
  $GENCODE \
  -I"$INC" \
  "$SRC" -o "$OUT" -lcudart

echo "== built: $OUT =="
ls -la "$OUT"
echo "== NEEDED (must be only libcudart + system libs) =="
objdump -p "$OUT" | grep NEEDED || true
