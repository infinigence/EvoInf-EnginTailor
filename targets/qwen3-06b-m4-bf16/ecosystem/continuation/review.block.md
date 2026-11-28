# Decoder block focused review — 2026-10-03

Official MLX documentation explains pure input/output state and shape
specialization: https://ml-explore.github.io/mlx/build/html/usage/compile.html
The current page is 0.32.3 and advisory only. Installed 0.31.2 docstrings
support explicit arrays, slice_update and shape specialization. Installed
Qwen3/KVCache source was inspected. Fresh complete-consumer evidence is in
campaigns/qwen3-m4-bf16-continuation/bootstrap/state-discovery.json and RESULT.md.
All nine actual state probes have byte-exact full cache/hidden outputs and
positive isolated wall differences. This is neither E2E gain nor a roofline.

Admit unchanged installed mlx/mlx-lm pins for a bounded whole-block trial.
Preserve native buffer allocation/growth, current offset/table/mask and BF16
cast order. Shape-specialize stable capacity; never capture Python offset or
assume shapeless changing boolean masks work. Guard, independent gate/control,
full semantic review and the original all-positive >=1% paired rule decide
admission. No upgrade or unchanged near-threshold replay.
