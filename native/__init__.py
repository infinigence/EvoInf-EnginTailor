"""native -- self-developed, torch-free operator surfaces (candidate B family).

Each subpackage ships its own CUDA/C++/PTX source, a stable C ABI, a build script
producing a torch-free ``.so`` (links only libcudart + system libs), and a thin
ctypes test/dispatch adapter. The runtime library depends on no ML framework.
"""
