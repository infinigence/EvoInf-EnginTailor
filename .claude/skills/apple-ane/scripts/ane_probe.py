"""One affine-Q4 GEMM on the Neural Engine through Core ML: placement, speed and accuracy, with an MLX GPU reference.

The weight is read from a safetensors file (`<prefix>weight`, `scales`, `biases`, affine Q4/group-64,
as MLX stores a QuantizedLinear) and dequantized exactly; K and N come from its shape. The ANE program
is a MIL 1x1 conv on [1, K, 1, T] (or a plain matmul on [T, K]), optionally with K split into
`--k-chunk`-wide convs that are summed, an exact power-of-two input prescale, and compressed weights.
It is loaded with CPU_AND_NE; MLComputePlan reports each op's device. Timing: WARMUPS then RUNS
predictions, Core ML time and Python wall time. Accuracy: relative RMSE and worst-row relative L2
against a float64 oracle; the budget is 1.05 x the worse of MLX per-call dequantize + BF16 matmul and
mx.quantized_matmul on the same inputs. Writes one JSON receipt. Run under the host's Metal lock.

    python ane_probe.py --weights FILE --prefix layers.0.mlp.gate_proj. --tokens 256 \
        --format fp16 --layout conv [--k-chunk 4096] [--prescale 4] [--input-rms 1.0] --output OUT.json
"""
import argparse, json, shutil, time
from pathlib import Path

import numpy as np
import coremltools as ct
import coremltools.optimize.coreml as cto
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
from coremltools.models.compute_plan import MLComputePlan
import mlx.core as mx

WARMUPS, RUNS = 5, 30
FORMATS = ('fp16', 'int8', 'int8b32', 'int8b64', 'int4b32', 'lut4', 'lut6')


def build(weight16, tokens, layout, k_chunk, prescale):
    n, k = weight16.shape
    if layout == 'matmul':
        @mb.program(input_specs=[mb.TensorSpec(shape=(tokens, k), dtype=types.fp16)], opset_version=ct.target.iOS18)
        def prog(x):
            if prescale != 1:
                x = mb.mul(x=x, y=np.float16(prescale))
            y = mb.matmul(x=x, y=weight16.T)
            return mb.mul(x=y, y=np.float16(1.0 / prescale), name='y') if prescale != 1 else mb.identity(x=y, name='y')
        return prog
    parts = k // k_chunk if k_chunk else 1

    @mb.program(input_specs=[mb.TensorSpec(shape=(1, k, 1, tokens), dtype=types.fp16)], opset_version=ct.target.iOS18)
    def prog(x):
        if prescale != 1:
            x = mb.mul(x=x, y=np.float16(prescale))
        xs = mb.split(x=x, num_splits=parts, axis=1) if parts > 1 else [x]
        width = k // parts
        ys = [mb.conv(x=xs[i], weight=weight16[:, width * i:width * (i + 1)].reshape(n, width, 1, 1)) for i in range(parts)]
        y = ys[0]
        for z in ys[1:]:
            y = mb.add(x=y, y=z)
        return mb.mul(x=y, y=np.float16(1.0 / prescale), name='y') if prescale != 1 else mb.identity(x=y, name='y')
    return prog


def compress(model, fmt):
    if fmt == 'fp16':
        return model
    if fmt == 'int8':
        cfg = cto.OpLinearQuantizerConfig(mode='linear_symmetric', dtype='int8', granularity='per_channel')
    elif fmt in ('int8b32', 'int8b64'):
        cfg = cto.OpLinearQuantizerConfig(mode='linear_symmetric', dtype='int8', granularity='per_block', block_size=int(fmt[-2:]))
    elif fmt == 'int4b32':
        cfg = cto.OpLinearQuantizerConfig(mode='linear', dtype='uint4', granularity='per_block', block_size=32)
    else:
        cfg = cto.OpPalettizerConfig(mode='kmeans', nbits=int(fmt[3:]), granularity='per_grouped_channel', group_size=16)
        return cto.palettize_weights(model, cto.OptimizationConfig(global_config=cfg))
    return cto.linear_quantize_weights(model, cto.OptimizationConfig(global_config=cfg))


def placement(compiled):
    plan = MLComputePlan.load_from_path(str(compiled), compute_units=ct.ComputeUnit.CPU_AND_NE)
    rows = []
    for op in plan.model_structure.program.functions['main'].block.operations:
        usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
        rows.append({'op': op.operator_name, 'device': type(usage.preferred_compute_device).__name__ if usage else None})
    compute = [r for r in rows if r['op'] != 'const' and not r['op'].split('.')[-1].startswith('constexpr_')]
    return rows, all(r['device'] == 'MLNeuralEngineComputeDevice' for r in compute)


def errors(actual, want):
    d = actual.astype(np.float64) - want
    return {'relative_rmse': float(np.sqrt((d ** 2).mean() / (want ** 2).mean())),
            'worst_row_relative_l2': float(np.max(np.linalg.norm(d, axis=1) / np.linalg.norm(want, axis=1)))}


def timed(fn):
    for _ in range(WARMUPS):
        fn()
    ts = []
    for _ in range(RUNS):
        t0 = time.perf_counter(); fn(); ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--weights', type=Path, required=True)
    p.add_argument('--prefix', required=True, help='key prefix of one QuantizedLinear, e.g. layers.0.mlp.gate_proj.')
    p.add_argument('--tokens', type=int, required=True)
    p.add_argument('--format', choices=FORMATS, default='fp16')
    p.add_argument('--layout', choices=['conv', 'matmul'], default='conv')
    p.add_argument('--k-chunk', type=int, default=0, help='split K into convs of this width (conv layout)')
    p.add_argument('--prescale', type=float, default=1.0, help='power of two multiplied into the input, divided out of the output')
    p.add_argument('--input-rms', type=float, default=1.0)
    p.add_argument('--cache', type=Path, default=Path('ane-cache'))
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    w = mx.load(str(a.weights))
    q = tuple(w[a.prefix + s] for s in ('weight', 'scales', 'biases'))
    w32 = np.asarray(mx.dequantize(*q, group_size=64, bits=4).astype(mx.float32))
    n, k = w32.shape
    x = (np.random.default_rng(20261016).standard_normal((a.tokens, k)) * a.input_rms).astype(np.float16)
    want = x.astype(np.float64) @ w32.T.astype(np.float64)
    flop = 2.0 * a.tokens * k * n

    xb = mx.array(x).astype(mx.bfloat16)
    gpu = {}
    for name, fn in (('dequant_matmul', lambda: xb @ mx.dequantize(*q, group_size=64, bits=4).T),
                     ('qmm', lambda: mx.quantized_matmul(xb, *q, transpose=True, group_size=64, bits=4))):
        err = errors(np.asarray(fn().astype(mx.float32)), want)
        med = timed(lambda: mx.eval(fn()))
        gpu[name] = {'median_ms': 1000 * med, 'tflops': flop / med / 1e12, **err}
    budget = {m: 1.05 * max(gpu['dequant_matmul'][m], gpu['qmm'][m]) for m in ('relative_rmse', 'worst_row_relative_l2')}

    t0 = time.perf_counter()
    model = ct.convert(build(w32.astype(np.float16), a.tokens, a.layout, a.k_chunk, a.prescale), convert_to='mlprogram',
                       compute_precision=ct.precision.FLOAT16, compute_units=ct.ComputeUnit.CPU_AND_NE,
                       minimum_deployment_target=ct.target.iOS18)
    model = compress(model, a.format)
    tag = f"{a.prefix.strip('.')}-T{a.tokens}-{a.format}-{a.layout}-k{a.k_chunk}-s{a.prescale:g}"
    path = a.cache / f'{tag}.mlpackage'
    if path.exists():
        shutil.rmtree(path)
    a.cache.mkdir(parents=True, exist_ok=True)
    model.save(str(path))
    loaded = ct.models.MLModel(str(path), compute_units=ct.ComputeUnit.CPU_AND_NE)
    build_s = time.perf_counter() - t0
    places, on_ane = placement(loaded.get_compiled_model_path())
    feed = {'x': x if a.layout == 'matmul' else x.T.reshape(1, k, 1, a.tokens)}
    out = loaded.predict(feed)['y']
    err = errors((out if a.layout == 'matmul' else out.reshape(n, a.tokens).T).astype(np.float32), want)
    wall, core = [], []
    for i in range(WARMUPS + RUNS):
        t0 = time.perf_counter(); loaded.predict(feed); dt = time.perf_counter() - t0
        if i >= WARMUPS:
            wall.append(dt); core.append(loaded.last_predict_duration_in_nano_seconds / 1e9)
    mw, mc = float(np.median(wall)), float(np.median(core))
    report = {'weights': str(a.weights), 'prefix': a.prefix, 'tokens': a.tokens, 'K': k, 'N': n, 'format': a.format,
              'layout': a.layout, 'k_chunk': a.k_chunk, 'prescale': a.prescale, 'input_rms': a.input_rms,
              'build_s': build_s, 'package': str(path), 'placement': places, 'all_on_neural_engine': on_ane,
              'ane': {'wall_median_ms': 1000 * mw, 'coreml_median_ms': 1000 * mc,
                      'tflops_wall': flop / mw / 1e12, 'tflops_coreml': flop / mc / 1e12, **err},
              'gpu': gpu, 'budget': budget, 'within_budget': all(err[m] <= budget[m] for m in budget),
              'ane_over_gpu': (flop / mc) / (gpu['dequant_matmul']['tflops'] * 1e12),
              'versions': {'coremltools': ct.__version__, 'mlx': mx.__version__}}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'tag': tag, 'on_ane': on_ane, 'within_budget': report['within_budget'],
                      'ane_tflops': round(flop / mc / 1e12, 2), 'ane_wall_tflops': round(flop / mw / 1e12, 2),
                      'gpu_tflops': round(gpu['dequant_matmul']['tflops'], 2), 'rmse': err['relative_rmse'],
                      'budget': budget['relative_rmse']}))


if __name__ == '__main__':
    main()
