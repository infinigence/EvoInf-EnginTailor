# Ecosystem review — minimax-h3-native-m5ultra-v1 (2026-11-24)

Discovery is seeded from `tasks/minimax-h3-m5ultra-scoping.md` §2. Every candidate revision, license and support claim
was re-read from GitHub on 2026-11-24.

| candidate | decision | why |
|---|---|---|
| `h3c` | admitted_for_trial | It is the **vendored lane engine and the baseline**: upstream `8974cc05` plus D1 (`enginetailor/models/minimax_h3/vendor/VENDOR.md`). Its C/ObjC/Metal sources are the optimization surface. Its own `--use-slower-*` fallbacks are the per-op A/B controls. |
| `stable-diffusion-cpp` | deferred | Its README claims Day-1 MiniMax-H3 support, but it has not been measured here. It is a different kernel stack (ggml Metal), so it would be a comparison arm, not an operator source. Revisit if an external speed reference is wanted. |
| `comfyui-minimax-h3-mlx-solattn` | deferred | Worth reading for mechanisms: Sol-Attn, Qwen staging, block streaming. Its quality profiles and Sol-Attn change numerics. Until the owner approves Layer N, only byte-identical candidates are admissible, so none of it can be adopted as-is. Revisit with Layer N. |

**Excluded from the snapshot:**
- `trytrylook888/minimax-h3-mlx`. The scoping note cited a snapshot `bef6d03c`, but on 2026-11-24 GitHub reports the
  repository as empty, so there is no revision to pin.
- Quantized MLX weight ports (`ddalcu/…`, `pipenetwork/…`). This workload is the original BF16 checkpoint with an
  exact gate.
