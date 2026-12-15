# MiniCPM5 M4 broad intake review

2026-10-04: read official MiniCPM5-2B model card and downloaded config/template,
official MLX compilation documentation, official quantized MLX release page and
llama.cpp repository. Inspected the installed MLX-LM Llama implementation and
cache/generation APIs. git ls-remote confirmed mlx-lm v0.31.3 and llama.cpp HEAD.
The pinned GitHub Llama file web fetch returned429; installed source inspection
provided the implementation evidence. Coverage is partial, not exhaustive.

Admit installed MLX/MLX-LM for bounded BF16 model, graph, attention, cache,
projection and scheduling trials. Pin current dependencies; current web docs
describe a newer version and are discovery guidance, not proof an API exists in
the installed version. Every used API must be checked locally.

Defer quantization and llama.cpp: the present fixed precision is original BF16;
they require separate precision/conversion review and cannot replace its oracle.
CUDA libraries, tensor-parallel communication and distributed scheduling have
no direct fit on one Apple GPU; do not install them merely to check a box.
Speculative decoding needs an additional draft checkpoint and is deferred under
the no-extra-download budget. Stock profile and measured reachable headroom
must precede custom Metal kernels; refresh focused discovery after that profile.
Admission is permission to try, never evidence of a gain.
