"""native.rmsnorm_b -- standalone fused add-RMSNorm (candidate B).

The *runtime library* (`prebuilt/sm_100/librmsnorm_b.so`) is torch-free: it links
only libcudart + system libs + the CUDA driver (verify with `objdump -p`). This
Python package is the *test/dispatch adapter*: it uses ctypes to call the C ABI
and (in `adapter`) torch only to read device pointers + the CUDA stream. "Standalone"
is a property of what the .so links, not of what this adapter imports.
"""
