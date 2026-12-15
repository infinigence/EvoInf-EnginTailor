# Vendored Inkling-2 Stage-A engine (oMLX 0.8.2, Apache-2.0)

Source: [oMLX 0.8.2](https://github.com/jundot/omlx/tree/v0.8.2), app build 261121130448.
The hashes below describe the initial import, not the optimized files.
EngineTailor later modified `model_impl.py` and `kernels.py` for native
generation and verification. `mtp_draft.py` adapts the DSpark model and
DFlash drafter. `kernels.py` and `prefill_attention.py` read shared Metal
sources and headers from the [pinned MetalInfer package](../../../../environments/requirements-metalinfer.txt).
Install it in the MLX environment before loading the native model. See the
[setup instructions](../../../../docs/TARGET-LIFECYCLE.md#check-an-operator-from-metalinfer).
The MLX portions retain the [MLX MIT license](../../../../licenses/MLX-MIT.txt).

| lane file | upstream file | upstream sha256 | lane sha256 | change |
|---|---|---|---|---|
| `vendor/model_impl.py` | `omlx/patches/inkling2/model.py` | `9e4c32b28d06ad2c4281be84202ea908da67e81dbb4a1a5568786a405cbf8dcc` | `9e4c32b28d06ad2c4281be84202ea908da67e81dbb4a1a5568786a405cbf8dcc` | none (renamed: lane owns model.py) |
| `vendor/kernels.py` | `omlx/patches/inkling2/kernels.py` | `c69d2a7d9b414a947b55d0cf9ca3e437204156a5fd01d7000d3948575bc9530a` | `c487179852815a94b52fff4375ca2ad8e8ac7f857a5982088e9ea20da7901c0d` | import path: `from .nax import is_nax_available` |
| `vendor/loader.py` | `omlx/patches/inkling2/loader.py` | `a50c77add1b1f0b2fd863e082c1ffc730f0e6403af263d0e4b6652c2929a9254` | `a50c77add1b1f0b2fd863e082c1ffc730f0e6403af263d0e4b6652c2929a9254` | none |
| `vendor/oq_layout.py` | `omlx/patches/inkling2/oq_layout.py` | `48ee8ce7c7c715694ed5902577843a51b36ce0fb6197299224a36900bfa4e746` | `041974edb4c66318710a9ef5673acc3a5cbd36d24a132dd9d4d00ac41770d527` | import path: `from .model_impl import _unit_rms` |
| `vendor/oq_virtual.py` | `omlx/patches/inkling2/oq_virtual.py` | `95f289e33cbb41dd0718dc5dd554a36e3016cc1bee0c44088b635889cbecce1e` | `95f289e33cbb41dd0718dc5dd554a36e3016cc1bee0c44088b635889cbecce1e` | none |
| `vendor/vision.py` | `omlx/patches/inkling2/vision.py` | `0865b280c65a957d5c9f1712e966f7551e55d6ff21d1ec7b24b379090a98c941` | `0865b280c65a957d5c9f1712e966f7551e55d6ff21d1ec7b24b379090a98c941` | none (imported at module level by model_impl) |
| `vendor/nax.py` | `omlx/custom_kernels/quant_matmul/fast.py` | `51aa169396c5e723f0ab58840ad08bfa0279834602ea8fc9562deb79b415d570` | `95e34314e7ab2a46a6ae9e67fad516ca1e40387ee8474a7fc8b9bc7b0c86dcb0` | excerpt: `_nax_available_fallback`, `_stock_mlx_has_nax` verbatim; no compiled extension |

`vendor/__init__.py` replaces upstream's registration shim: it defines only `INKLING2_MODEL_TYPES` and registers nothing into `mlx_lm`.
