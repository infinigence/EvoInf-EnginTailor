"""Compare Inkling-2 and MetalInfer operator wrappers, which may share shaders."""

import argparse
import json
import multiprocessing
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


def metalinfer_swiglu(values, indices, scales, factor, gate_cap, up_cap):
    import metalinfer

    width = values.shape[-1]
    if (scales is None) != (factor is None):
        raise ValueError("expert scales and post-scale must be supplied together")
    result = metalinfer.moe_swiglu_scaled(
        values.reshape(-1, width),
        gate_cap=gate_cap,
        up_cap=up_cap,
        expert_indices=indices.reshape(-1) if scales is not None else None,
        global_scales=scales,
        post_scale=factor if factor is not None else 1.0,
    )
    return result.reshape(*values.shape[:-1], width // 2)


def metalinfer_residual(blocks, partial, query, scale):
    import metalinfer

    batch, length, hidden = partial.shape
    streams = tuple(source.reshape(-1, hidden) for source in (*blocks, partial))
    if len(streams) == 3:
        result = metalinfer.attn_res(*streams, query, scale)
    else:
        result = metalinfer.attn_res_streams(streams, query, scale)
    return result.reshape(batch, length, query.shape[0], hidden)


def require_equal(name, actual, expected):
    import mlx.core as mx

    if (actual.shape != expected.shape or actual.dtype != expected.dtype
            or not mx.array_equal(actual, expected).item()):
        raise ValueError(f"{name} mismatch: expected {expected.shape}, {expected.dtype}")


def check_clips():
    import mlx.core as mx
    from metalinfer import l2_clip_fused

    from enginetailor.models.inkling2.vendor import kernels

    mx.random.seed(42)
    checked = 0
    compiled = mx.compile(l2_clip_fused)
    for dtype in (mx.bfloat16, mx.float16):
        for length in (1, 4, 64):
            for heads, width, scalar in ((24, 128, False), (8, 128, True), (24, 16, False)):
                values = mx.random.normal((1, length, heads, width + 16))
                values = (values * mx.where(mx.arange(heads) % 2, 4.0, 0.5)[:, None]).astype(dtype)[..., :width]
                scale = mx.array(1.0) if scalar else mx.random.uniform(0.5, 1.5, (heads, width))
                threshold = mx.array(2.0 * width**0.5)
                factors = (None,) if scalar else (None, mx.random.uniform(0.8, 1.2, (1, length, 1, 1)))
                for tau in factors:
                    expected = kernels.l2_clip_fused(values, scale, threshold, tau)
                    for candidate in (l2_clip_fused, compiled):
                        actual = candidate(values, scale, threshold, tau)
                        require_equal(f"clip tau={tau is not None}", actual, expected)
                        checked += 1
    return checked


def check_swiglu():
    import mlx.core as mx
    from enginetailor.models.inkling2.vendor import kernels

    mx.random.seed(43)
    checked = 0
    for dtype in (mx.bfloat16, mx.float16):
        for length in (1, 3, 32):
            values = (mx.random.normal((length, 8, 1, 2304)) * 5).astype(dtype)
            indices = (mx.arange(length * 8, dtype=mx.uint32) * 17 % 128).reshape(length, 8)
            for scaled in (False, True):
                scales = mx.random.uniform(512, 4096, (128,)) if scaled else None
                factor = mx.array([1.0 / 2688]) if scaled else None
                args = values, indices, scales, factor, mx.array(4.0), mx.array(25.0)
                expected = kernels.moe_swiglu_scaled(*args)
                require_equal("prefill SwiGLU", kernels.prefill_moe_swiglu_v4(*args), expected)
                for candidate in (metalinfer_swiglu, mx.compile(metalinfer_swiglu)):
                    require_equal("MetalInfer SwiGLU", candidate(*args), expected)
                    checked += 1
    return checked


def check_residual():
    import metalinfer
    import mlx.core as mx
    from enginetailor.models.inkling2.vendor import kernels

    mx.random.seed(44)
    checked = 0
    hidden = 2304
    block_counts = (1, 2, 3, 4) if hasattr(metalinfer, "attn_res_streams") else (2,)
    residual = getattr(metalinfer, "attn_res_mix", metalinfer_residual)
    compiled = mx.compile(residual)
    for batch, length in ((1, 1), (1, 3), (2, 32)):
        partial = mx.random.normal((batch, length, hidden))
        for count in block_counts:
            blocks = [mx.random.normal(partial.shape) for _ in range(count)]
            for queries in (1, 3, 4):
                query = mx.random.normal((queries, hidden))
                args = blocks, partial, query, hidden**-0.5
                expected = kernels.attn_res_mix(*args, regs=True)
                for candidate in (residual, compiled):
                    require_equal(f"attn_res blocks={count}", candidate(*args), expected)
                    checked += 1
    return checked


def check_direct(name):
    import metalinfer
    import mlx.core as mx
    from enginetailor.models.inkling2.vendor import kernels

    mx.random.seed(45)
    native = getattr(kernels, name)
    selected = getattr(metalinfer, name)
    checked = 0

    def compare(*args, **kwargs):
        nonlocal checked
        expected = native(*args, **kwargs)
        def dispatch(*inputs):
            return selected(*inputs, **kwargs)

        for candidate in (dispatch, mx.compile(dispatch)):
            actual = candidate(*args)
            if name == "route_topk":
                require_equal("expert indices", actual[0], expected[0])
                require_equal("expert weights", actual[1], expected[1])
            else:
                require_equal(name, actual, expected)
            checked += 1

    if name == "flash_banded_attention":
        for length, window in ((32, 0), (33, 16), (65, 32)):
            queries = mx.random.normal((2, length, 4, 128)).astype(mx.bfloat16).transpose(0, 2, 1, 3)
            keys = mx.random.normal((2, 2, length + 17, 128)).astype(mx.bfloat16)
            values = mx.random.normal(keys.shape).astype(mx.bfloat16)
            bias = mx.random.normal((2, length, 4, 16)).astype(mx.bfloat16)
            sinks = mx.random.normal((2, length, 4))
            compare(queries, keys, values, bias, sinks, scale=128**-0.5, window=window,
                    left_padding=mx.array([0, 3]) if window else None)
    elif name == "wide_gemv":
        for rows in (3, 9, 15):
            weights = mx.random.normal((257, 2304)).astype(mx.bfloat16)
            inputs = mx.random.normal((rows, 2312)).astype(mx.bfloat16)[:, :2304]
            compare(weights, inputs)
    elif name == "route_topk":
        for experts in (31, 32, 128):
            bias = mx.random.normal((experts,))
            compare(mx.random.normal((3, experts)), bias, 8, 1.5)
            if experts % 32 == 0:
                compare(mx.zeros((1, experts)), mx.zeros((experts,)), 8, 1.0)
    elif name == "rms_norm_fused":
        for width in (127, 128, 2304, 4100):
            inputs = mx.random.normal((3, width + 4)).astype(mx.bfloat16)[:, :width]
            compare(inputs, None, eps=1e-6, out_dtype=mx.bfloat16, compute_dtype=mx.float32)
            compare(inputs, mx.random.normal((width,)), eps=1e-6, out_dtype=mx.bfloat16)
    return checked


DIRECT = ("flash_banded_attention", "wide_gemv", "route_topk", "rms_norm_fused")
CHECKS = {"l2_clip_fused": check_clips, "moe_swiglu_scaled": check_swiglu, "attn_res": check_residual}


def install_operators(kernels, operators):
    calls = Counter()

    def counted(name, function):
        def call(*args, **kwargs):
            result = function(*args, **kwargs)
            calls[name] += 1
            return result
        return call

    for name in ("l2_clip_fused", *DIRECT):
        if name in operators:
            import metalinfer
            setattr(kernels, name, counted(name, getattr(metalinfer, name)))
    if "moe_swiglu_scaled" in operators:
        kernels.moe_swiglu_scaled = counted("moe_swiglu_scaled", metalinfer_swiglu)
        kernels.prefill_moe_swiglu_v4 = counted("moe_swiglu_scaled", metalinfer_swiglu)
    if "attn_res" in operators:
        import metalinfer

        multi = hasattr(metalinfer, "attn_res_streams")
        original = kernels._attn_res_mix_gpu
        residual = counted("attn_res", getattr(metalinfer, "attn_res_mix", metalinfer_residual))

        def mix(count, queries, blocks, partial_n, query, scale, regs=False):
            if count != 2 and not (multi and 1 <= count <= 4):
                calls["native_attn_res"] += 1
                return original(count, queries, blocks, partial_n, query, scale, regs)
            return residual(blocks, partial_n, query, scale)

        kernels._attn_res_mix_gpu = mix
    return calls


def select_mtp(model_dir, requested):
    from enginetailor.models.inkling2 import contracts

    digest = contracts.sha256_file(model_dir / "config.json")
    for arm, checkpoint in contracts.CHECKPOINTS.items():
        if digest == checkpoint.config_sha256:
            break
    else:
        raise ValueError("config.json does not match either pinned Inkling-2-Mini checkpoint")
    if requested is True and arm != "original":
        raise ValueError("exact MTP requires the original BF16 lm_head; use --no-mtp for oQ4e")
    enabled = arm == "original" if requested is None else requested
    return arm, enabled


def generate(model_dir, prompts, tokens, operators, mtp):
    from enginetailor.models.inkling2 import native
    from enginetailor.models.inkling2.vendor import kernels

    native.RUNTIME_MTP = mtp
    calls = install_operators(kernels, operators)
    model, tokenizer, _ = native.load(model_dir)
    outputs = []
    cycles = []
    for expected_length, messages in prompts:
        ids = native.prompt_ids(tokenizer, messages)
        if expected_length is not None and len(ids) != expected_length:
            raise ValueError(f"expected {expected_length} prompt tokens, got {len(ids)}")
        result = native.generate(model, tokenizer, ids, tokens, runtime={"mtp": mtp})
        if len(result.tokens) != tokens or not result.text.strip():
            raise ValueError("incomplete generation")
        count = result.mtp["cycles"] if result.mtp is not None else 0
        if mtp and not count:
            raise RuntimeError("no MTP verification cycles ran; increase --tokens")
        if not mtp and result.mtp is not None:
            raise RuntimeError("unexpected MTP execution")
        cycles.append(count)
        outputs.append((ids, result.tokens, result.text))
    missing = [name for name in operators if not calls[name]]
    if missing:
        raise RuntimeError(f"no Inkling-2 calls reached the selected operator APIs for {', '.join(missing)}")
    return outputs, calls, cycles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--operator", choices=(*CHECKS, *DIRECT, "all"), default="l2_clip_fused")
    parser.add_argument("--model-dir", type=Path)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--prompt", action="append")
    inputs.add_argument("--frozen", action="store_true", help="compare the three pinned gate prompts")
    parser.add_argument("--tokens", type=int)
    parser.add_argument("--mtp", action=argparse.BooleanOptionalAction, default=None,
                        help="default: on for the original checkpoint, off for oQ4e")
    args = parser.parse_args()
    if bool(args.model_dir) != bool(args.prompt or args.frozen):
        parser.error("supply --model-dir with --prompt or --frozen")
    if args.mtp is not None and not args.model_dir:
        parser.error("--mtp and --no-mtp require --model-dir")
    if args.tokens is not None and (not args.prompt or args.tokens <= 0):
        parser.error("--tokens requires --prompt and a positive token count")
    if args.model_dir:
        from enginetailor.models.inkling2 import contracts, native

        arm, mtp = select_mtp(args.model_dir, args.mtp)
        if args.frozen:
            try:
                prompts = [(int(row["tokens"]), messages) for row, messages in native.suite_messages()]
            except RuntimeError as error:
                parser.error(f"{error}. Run python -m scripts.prepare_inkling2_replay --inputs PRIVATE_DIR dist/inkling-replay "
                             "and retry from the new directory.")
            tokens = contracts.MAX_TOKENS
        else:
            prompts = [(None, [{"role": "user", "content": text}]) for text in args.prompt]
            tokens = args.tokens or 96

    import mlx.core as mx

    operators = (*CHECKS, *DIRECT) if args.operator == "all" else (args.operator,)
    checks = {name: check_direct(name) if name in DIRECT else CHECKS[name]() for name in operators}
    report = {"operator": args.operator, "device": mx.device_info()["device_name"],
              "mlx": mx.__version__, "checks": checks, "clips": checks.get("l2_clip_fused", 0)}
    if args.model_dir:
        def run(candidate):
            with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) as worker:
                return worker.submit(generate, args.model_dir, prompts, tokens, candidate, mtp).result()

        baseline, _, baseline_cycles = run(())
        selected, calls, candidate_cycles = run(operators)
        if selected != baseline:
            raise ValueError("prompt IDs, generated tokens or decoded text differ")
        report.update(arm=arm, mtp=mtp, prompts=len(selected), tokens_per_prompt=tokens,
                      prompt_lengths=[len(ids) for ids, _, _ in selected], clip_calls=calls["l2_clip_fused"],
                      operator_calls=dict(calls),
                      baseline_cycles=baseline_cycles, candidate_cycles=candidate_cycles)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
