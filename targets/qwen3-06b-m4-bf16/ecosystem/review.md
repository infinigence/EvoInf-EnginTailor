# M4 BF16 ecosystem review

Reviewed 2026-10-02 before dispatch. Primary sources are the official
https://github.com/ml-explore/mlx and https://github.com/ml-explore/mlx-lm
READMEs and MIT licenses. Installed-version tag commits were resolved using
git ls-remote: MLX v0.31.2 68cf2fddd8de5edd8ab3d926391772b2e2cedad8;
MLX-LM v0.31.3 ed1fca4cef15a824c5f1702c80f70b4cffc8e4dd.

Admit reuse of the installed pinned MLX kernel/compiler and MLX-LM Qwen3/cache
mechanisms in bounded BF16 trials. Installed wheels stay immutable. Source
edits stay in declared candidate helpers or reviewed vendor closures.
Local applicability: runs/mac-qwen3-local/RESULT.md and
runs/mac-qwen3-harry-potter/RESULT.md. Admission grants no performance win.

Coverage is partial: this pass covers runtime, compiler, kernels, model and
memory mechanisms in the installed Apple stack. CUDA libraries cannot run on
Metal; distributed communication and serving schedulers are outside this B=1
single-device target; quantization/conversion changes BF16 scope. No candidate
in those lanes is admitted. Before new dependencies or bottleneck-specific
external mechanisms, the manager must add focused primary-source retrieval
and re-register a reviewed intake while no task is active. In-repo recipes
have their own campaign disposition and are not silently considered wins.
