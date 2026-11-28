"""Fixed-window denoiser capture and the lifetime of its static buffers."""

from __future__ import annotations


class _CapturedDenoiser:
    """CUDA-graph replay of one fixed-shape DiT forward.

    Standard capture discipline: warm up on a side stream (so cuBLAS/cuDNN
    workspace allocation and autocast's first-call casts happen outside the
    capture), capture into a private pool, then `copy_` inputs / replay / return
    the static output.  Callers must consume the returned tensor before the next
    replay overwrites it — `rollout` does (it folds `v` into `x_start`
    immediately).
    """

    def __init__(self, dit, x_curr, t, actions, warmup=3, keepalive=()):
        import torch

        self.dit = dit
        # The replayed kernels hold baked pointers into the constant tables that
        # were live at capture time; hold the shadows that own them so nothing
        # here can outlive its own inputs.
        self.keepalive = list(keepalive)
        self.static_x = x_curr.clone()
        self.static_t = t.clone()
        self.static_a = actions.clone()

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            with torch.no_grad():
                with torch.autocast("cuda", dtype=torch.half):
                    for _ in range(warmup):
                        dit(self.static_x, self.static_t, self.static_a)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()

        self.graph = torch.cuda.CUDAGraph()
        with torch.no_grad():
            with torch.autocast("cuda", dtype=torch.half):
                with torch.cuda.graph(self.graph):
                    self.static_v = dit(self.static_x, self.static_t, self.static_a)

    def __call__(self, x_curr, t, actions):
        self.static_x.copy_(x_curr)
        self.static_t.copy_(t)
        self.static_a.copy_(actions)
        self.graph.replay()
        return self.static_v
