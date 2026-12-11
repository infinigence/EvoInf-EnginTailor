"""GPU and ANE at the same time on one GEMM shape: combined throughput versus the GPU alone.

Two worker processes start at the same instant and run back to back for DURATION seconds: the GPU
worker runs MLX per-call dequantize + BF16 matmul of the affine-Q4 weight `<prefix>` at T tokens; the
ANE worker runs a compiled Core ML package (from ane_probe.py) of the same shape. Phases: GPU alone,
ANE alone, both. Combined = sum of the two rates while both run. Separate processes keep the Python
GIL from hiding overlap; an integration still pays handoff and synchronization, so this is an upper
bound. Run under the host's Metal lock.

    python gpu_ane_overlap.py --weights FILE --prefix layers.0.mlp.gate_proj. --tokens 512 \
        --package ane-cache/<tag>.mlpackage --output OUT.json
"""
import argparse, json, multiprocessing as mp, time
from pathlib import Path

import numpy as np

DURATION = 12.0


def gpu_worker(cfg, start_at, out):
    import mlx.core as mx
    w = mx.load(cfg['weights'])
    q = tuple(w[cfg['prefix'] + s] for s in ('weight', 'scales', 'biases'))
    n, k = q[0].shape[0], q[0].shape[1] * 8
    x = mx.array(np.random.default_rng(1).standard_normal((cfg['tokens'], k)).astype(np.float16)).astype(mx.bfloat16)
    fn = lambda: x @ mx.dequantize(*q, group_size=64, bits=4).T
    for _ in range(5):
        mx.eval(fn())
    while time.time() < start_at:
        time.sleep(0.001)
    calls, t0 = 0, time.perf_counter()
    while time.perf_counter() - t0 < DURATION:
        mx.eval(fn()); calls += 1
    el = time.perf_counter() - t0
    out.put(('gpu', calls, el, 2.0 * cfg['tokens'] * k * n * calls / el / 1e12))


def ane_worker(cfg, start_at, out):
    import coremltools as ct
    model = ct.models.MLModel(cfg['package'], compute_units=ct.ComputeUnit.CPU_AND_NE)
    spec = model.get_spec().description.input[0].type.multiArrayType.shape
    feed = {'x': np.random.default_rng(2).standard_normal(tuple(spec)).astype(np.float16)}
    k = int(np.prod(spec)) // cfg['tokens']
    for _ in range(5):
        model.predict(feed)
    while time.time() < start_at:
        time.sleep(0.001)
    calls, t0 = 0, time.perf_counter()
    while time.perf_counter() - t0 < DURATION:
        model.predict(feed); calls += 1
    el = time.perf_counter() - t0
    out.put(('ane', calls, el, 2.0 * cfg['tokens'] * k * cfg['n'] * calls / el / 1e12))


def phase(workers, cfg):
    out = mp.Queue()
    start_at = time.time() + 20.0   # both workers load and warm up before the common start
    procs = [mp.Process(target=w, args=(cfg, start_at, out)) for w in workers]
    for p in procs:
        p.start()
    rows = {}
    for _ in procs:
        name, calls, el, tf = out.get()
        rows[name] = {'calls': calls, 'seconds': el, 'tflops': tf}
    for p in procs:
        p.join()
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--weights', required=True)
    p.add_argument('--prefix', required=True)
    p.add_argument('--tokens', type=int, required=True)
    p.add_argument('--package', required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    import mlx.core as mx
    n = int(mx.load(a.weights)[a.prefix + 'weight'].shape[0])
    cfg = {'weights': a.weights, 'prefix': a.prefix, 'tokens': a.tokens, 'package': a.package, 'n': n}
    mp.set_start_method('spawn')
    report = {**cfg, 'duration_s': DURATION, 'gpu_alone': phase([gpu_worker], cfg),
              'ane_alone': phase([ane_worker], cfg), 'both': phase([gpu_worker, ane_worker], cfg)}
    g = report['gpu_alone']['gpu']['tflops']
    both = report['both']['gpu']['tflops'] + report['both']['ane']['tflops']
    report.update(combined_tflops=both, speedup_vs_gpu_alone=both / g,
                  gpu_kept=report['both']['gpu']['tflops'] / g,
                  ane_kept=report['both']['ane']['tflops'] / report['ane_alone']['ane']['tflops'])
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: round(report[k], 3) for k in ('combined_tflops', 'speedup_vs_gpu_alone', 'gpu_kept', 'ane_kept')}))


if __name__ == '__main__':
    main()
