"""d3-lite (vllm-sr/d3-lite, Qwen3.5-0.8B backbone, 255-code readout) on Apple GPUs in MLX: one forward per question.

`load(model_dir)` reads the checkpoint's `config.json` `text_config`, `decision_config.json`, the `language_model.*`
weights and the FP32 `readout.safetensors` once; `Arm(model, options)` builds one execution over those shared weights;
`arm.probabilities(ids, count)` is one forward from token ids to the FP32 probabilities of the first `count` codes.

The stock path follows mlx-lm 0.31.3 `models/qwen3_5.py` and `models/qwen3_next.py` op for op: the `1 + w` RMSNorm
weights, the depthwise conv over three zero rows, the vendored GDN kernel, the precise SwiGLU of the gated norm, the
q/gate split and non-causal SDPA of the attention layers, partial RoPE over 64 of 256 dims at base 1e7, and the FP32
readout at the last position. The GDN q/k l2norm follows the official model, not mlx-lm (see `_gdn`). The oracle
(`oracle=True`) is the same code in F32 with stock options only.

Options (absent means the first value): `gdn_core`, `conv1d`, `rope` select ApxInf kernels (`kernels.py`),
`gemm_dtype=f16` runs the projections on F16 weight copies, `compile` wraps a layer or the whole forward in
`mx.compile`, and `gdn_block=fused_prep` runs the GDN operand chain as one kernel. `PROMOTED` is the point Graft
promoted on the M1 Pro (2026-10-23): 0.791x stock, contended.
"""
import json
import math
import time
from pathlib import Path

OPTION_VALUES = {
    'gdn_core': ('stock', 'apxinf_four_values', 'apxinf_eight_lanes'),
    'conv1d': ('stock', 'apxinf'),
    'rope': ('stock', 'apxinf'),
    'gemm_dtype': ('bf16', 'f16'),
    'compile': ('none', 'layer', 'model'),
    'gdn_block': ('separate', 'fused_prep'),
}
PROMOTED = {'gdn_core': 'apxinf_eight_lanes', 'conv1d': 'apxinf', 'rope': 'apxinf', 'gemm_dtype': 'f16',
            'compile': 'model', 'gdn_block': 'fused_prep'}
OPTION_SHORT = {'gdn_core': 'gdn', 'conv1d': 'conv', 'rope': 'rope', 'gemm_dtype': 'gemm', 'compile': 'compile',
                'gdn_block': 'gb'}
CODES = 255
# Every model process runs under these: 8 GiB of MLX memory (a hard stop of the allocator) and a 1 GiB cache.
MEMORY_LIMIT = 8 << 30
CACHE_LIMIT = 1 << 30

# The only backbone this executor runs, from the d3-lite text_config.
EXPECTED = {
    'hidden_size': 1024, 'intermediate_size': 3584, 'num_hidden_layers': 24, 'num_attention_heads': 8,
    'num_key_value_heads': 2, 'head_dim': 256, 'full_attention_interval': 4, 'linear_num_key_heads': 16,
    'linear_num_value_heads': 16, 'linear_key_head_dim': 128, 'linear_value_head_dim': 128,
    'linear_conv_kernel_dim': 4, 'attention_bias': False, 'tie_word_embeddings': True, 'hidden_act': 'silu',
    'attn_output_gate': True,
}


def _mx():
    import mlx.core as mx

    return mx


def _nn():
    import mlx.nn as nn

    return nn


def resolve(options):
    """One arm's options with the defaults filled in; an unknown key or value is refused."""
    if options is None:
        options = {}
    if not isinstance(options, dict):
        raise ValueError(f'options is a JSON object of {sorted(OPTION_VALUES)}')
    unknown = sorted(set(options) - set(OPTION_VALUES))
    if unknown:
        raise ValueError(f'unknown option {unknown[0]!r} (have {sorted(OPTION_VALUES)})')
    resolved = {}
    for key, values in OPTION_VALUES.items():
        value = options.get(key, values[0])
        if value not in values:
            raise ValueError(f'{key}={value!r} is not one of {values}')
        resolved[key] = value
    # The fused block stands on ApxInf's tap-order convolution.
    if resolved['gdn_block'] != 'separate' and resolved['conv1d'] != 'apxinf':
        raise ValueError(f"gdn_block={resolved['gdn_block']} is offered only with conv1d=apxinf "
                         "(its convolution is ApxInf's tap-order F32 arithmetic)")
    return resolved


def arm_id(options):
    """Every non-default key, short and readable; the all-default point is `stock`."""
    resolved = resolve(options)
    parts = [f'+{OPTION_SHORT[key]}={resolved[key]}' for key, values in OPTION_VALUES.items() if resolved[key] != values[0]]
    return 'stock' if not parts else 'd3' + ''.join(parts)


def sha256_file(path):
    import hashlib

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def set_memory_limits(mx):
    """The memory policy of every model process: `MEMORY_LIMIT` on MLX, `CACHE_LIMIT` on its reuse cache.

    The memory limit is a stop, not a hint: MLX raises instead of taking the machine's swap. The cache limit changes
    buffer reuse only, never arithmetic.
    """
    mx.set_cache_limit(CACHE_LIMIT)
    mx.set_memory_limit(MEMORY_LIMIT)


def memory_reading():
    """The process's memory now: peak RSS, MLX's peak and current active bytes, and its cache bytes (all bytes)."""
    import resource
    import sys

    mx = _mx()
    rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return {'peak_rss_bytes': rss if sys.platform == 'darwin' else rss * 1024,   # macOS reports bytes, ELF KB
            'peak_mlx_bytes': int(mx.get_peak_memory()),
            'active_bytes': int(mx.get_active_memory()),
            'cache_bytes': int(mx.get_cache_memory())}


def memory_guard(where):
    """Stop the run when peak RSS or MLX active+cache is over `MEMORY_LIMIT`; else return the reading.

    Called after every request (`collect`, `profile`) and every arm visit (`bench`): the whole set runs in
    one process, so an arm whose memory grows per prompt length is stopped at the length that grows it, with the case
    named, instead of by the machine owner. `SystemExit` leaves no complete-looking receipt behind.
    """
    reading = memory_reading()
    mlx_bytes = reading['active_bytes'] + reading['cache_bytes']
    if reading['peak_rss_bytes'] > MEMORY_LIMIT or mlx_bytes > MEMORY_LIMIT:
        gigabyte = 1 << 30
        raise SystemExit(
            f'memory guard: {where}: peak RSS {reading["peak_rss_bytes"] / gigabyte:.2f} GiB, MLX active '
            f'{reading["active_bytes"] / gigabyte:.2f} GiB + cache {reading["cache_bytes"] / gigabyte:.2f} GiB, '
            f'limit {MEMORY_LIMIT / gigabyte:.0f} GiB (peak MLX {reading["peak_mlx_bytes"] / gigabyte:.2f} GiB)')
    return reading


def _norm_shifted(name):
    """The Qwen3.5 norms whose stored weight is `w` in `1 + w`: input/post-attention/final and the attention q/k."""
    return name == 'norm.weight' or name.endswith(
        ('.input_layernorm.weight', '.post_attention_layernorm.weight', '.q_norm.weight', '.k_norm.weight'))


def _projection_names(layer, kind):
    names = [f'layers.{layer}.mlp.{m}.weight' for m in ('gate_proj', 'up_proj', 'down_proj')]
    if kind == 'full_attention':
        names += [f'layers.{layer}.self_attn.{m}.weight' for m in ('q_proj', 'k_proj', 'v_proj', 'o_proj')]
    else:
        names += [f'layers.{layer}.linear_attn.{m}.weight' for m in ('in_proj_qkv', 'in_proj_z', 'in_proj_b', 'in_proj_a', 'out_proj')]
    return names


class Model:
    """The checkpoint's text weights and contract, loaded once per process (BF16, or F32 for the oracle)."""

    def __init__(self, folder, text, decision, weights, readout, oracle):
        self.folder = Path(folder)
        self.text = text
        self.decision = decision
        self.weights = weights
        self.readout = readout
        self.oracle = bool(oracle)
        self._f16 = None
        for key, want in EXPECTED.items():
            got = text.get(key)
            if got != want:
                raise ValueError(f'd3-mlx runs the d3-lite backbone only: text_config {key}={got!r}, expected {want!r}')
        self.num_layers = text['num_hidden_layers']
        self.hidden = text['hidden_size']
        self.head_dim = text['head_dim']
        self.q_heads = text['num_attention_heads']
        self.kv_heads = text['num_key_value_heads']
        self.k_heads = text['linear_num_key_heads']
        self.v_heads = text['linear_num_value_heads']
        self.k_dim = text['linear_key_head_dim']
        self.v_dim = text['linear_value_head_dim']
        self.key_dim = self.k_heads * self.k_dim
        self.value_dim = self.v_heads * self.v_dim
        self.conv_dim = 2 * self.key_dim + self.value_dim
        self.conv_kernel = text['linear_conv_kernel_dim']
        self.eps = text['rms_norm_eps']
        rope = text.get('rope_parameters') or {}
        self.rope_dims = int(self.head_dim * rope.get('partial_rotary_factor', text.get('partial_rotary_factor', 0.25)))
        self.rope_base = float(rope.get('rope_theta', text.get('rope_theta', 10000.0)))
        if rope.get('rope_type', 'default') != 'default' or int(self.head_dim * 0.25) != self.rope_dims:
            raise ValueError(f'd3-mlx runs the checkpoint plain partial RoPE, not {rope!r}')
        self.layer_types = list(text.get('layer_types') or [
            'full_attention' if (i + 1) % text['full_attention_interval'] == 0 else 'linear_attention'
            for i in range(self.num_layers)])
        if len(self.layer_types) != self.num_layers:
            raise ValueError(f'layer_types names {len(self.layer_types)} layers, the config has {self.num_layers}')
        if decision.get('format_id') != 'd3-code-readout-v1' or decision.get('prompt') != 'd3':
            raise ValueError(f'not a d3 code-readout decision config: {decision.get("format_id")!r}')
        if decision.get('attention_mode') != 'noncausal_full_attention' or decision.get('pooling') != 'last':
            raise ValueError(f'd3-mlx runs non-causal full attention at the last position, not {decision.get("attention_mode")!r}')
        if decision.get('readout_dtype') != 'float32' or float(decision.get('temperature', 1.0)) != 1.0:
            raise ValueError('d3-mlx runs the FP32 readout at temperature 1')
        if len(decision.get('token_ids') or []) != CODES or len(decision.get('codes') or []) != CODES:
            raise ValueError(f'the decision config names {len(decision.get("codes") or [])} codes, expected {CODES}')
        if tuple(readout.shape) != (CODES, self.hidden):
            raise ValueError(f'readout shape {readout.shape}, expected {(CODES, self.hidden)}')
        if str(readout.dtype) != 'mlx.core.float32':
            raise ValueError(f'readout dtype {readout.dtype}, expected float32')
        mx = _mx()
        exponents = mx.arange(0, self.rope_dims, 2, dtype=mx.float32) / self.rope_dims
        self.inv_freq = mx.exp(-exponents * mx.log(mx.array(self.rope_base, dtype=mx.float32)))
        mx.eval(self.inv_freq)

    @property
    def sha256(self):
        return {'config.json': sha256_file(self.folder / 'config.json'),
                'decision_config.json': sha256_file(self.folder / 'decision_config.json')}

    def f16_weights(self):
        """The F16 copies of every layer projection, built once per model and evaluated, with the conversion counts.

        An arm with `gemm_dtype=f16` uses these, so a session holding several such arms holds one copy. A weight
        that is not finite in F16 excludes every such arm at build, before any timing.
        """
        if self._f16 is not None:
            return self._f16
        mx = _mx()
        names = []
        for i, kind in enumerate(self.layer_types):
            names += _projection_names(i, kind)
        copies, nonfinite, changed, changed_values = {}, [], 0, 0
        for name in names:
            w = self.weights[name]
            w16 = w.astype(mx.float16)
            mx.eval(w16)
            if not bool(mx.all(mx.isfinite(w16))):
                nonfinite.append(name)
            else:
                diff = w16.astype(w.dtype) != w
                if bool(mx.any(diff)):
                    changed += 1
                    changed_values += int(mx.sum(diff))
            copies[name] = w16
        if nonfinite:
            raise ValueError(f'{len(nonfinite)} projection weights are not finite in F16, e.g. {nonfinite[:4]}')
        self._f16 = (copies, {'tensors': len(names), 'nonfinite_tensors': 0, 'changed_tensors': changed,
                              'changed_values': changed_values, 'dtype': 'f16'})
        return self._f16


def _read_safetensors(folder):
    mx = _mx()
    files = sorted(p for p in folder.glob('*.safetensors') if p.name != 'readout.safetensors')
    if not files:
        raise FileNotFoundError(f'no model safetensors in {folder}')
    merged = {}
    for path in files:
        merged.update(mx.load(str(path)))
    return merged


def load(model_dir, oracle=False):
    """Read the d3-lite text checkpoint once. `oracle=True` promotes every weight and the readout to F32.

    Every array returned is evaluated before it leaves this function (`mx.eval(weights, readout)`, and
    `mx.eval(inv_freq)` in `Model`): MLX has no public "is this array lazy" query, so the guarantee is those calls,
    and the memory probe of an arm over several prompt lengths is what checks their effect. Lazy weights are not
    harmless: `mx.compile` captures its inputs as graph nodes, so an unevaluated weight is re-executed and copied
    inside every retrace (one per prompt length).
    """
    mx = _mx()
    folder = Path(model_dir)
    config = json.loads((folder / 'config.json').read_text())
    text = config.get('text_config')
    if not isinstance(text, dict):
        raise ValueError(f'{folder / "config.json"} has no text_config')
    decision = json.loads((folder / 'decision_config.json').read_text())
    weights = {}
    for key, value in _read_safetensors(folder).items():
        if not key.startswith('language_model.'):
            continue                      # the vision tower is out of scope
        name = key[len('language_model.'):]
        if oracle:
            value = value.astype(mx.float32)
        if name.endswith('conv1d.weight'):
            if value.shape[-1] == 1:
                raise ValueError(f'{name} already in the [C, S, 1] layout: this is not the d3 checkpoint')
            value = value.moveaxis(2, 1)  # [C, 1, S] -> [C, S, 1], as qwen3_5.sanitize
        if _norm_shifted(name):
            value = value + 1.0           # the checkpoint stores w, the model scales by 1 + w
        weights[name] = value
    readout = mx.load(str(folder / 'readout.safetensors'))['weight']
    # Every returned array is materialized here: `mx.load` and the lazy `moveaxis`/`+ 1.0` above are unevaluated
    # graph nodes, and `mx.compile` captures its inputs as graph nodes it re-executes per shape.
    mx.eval(weights, readout)
    return Model(folder, text, decision, weights, readout, oracle)


class Trace:
    """Per node class wall time: `node(name, *outputs)` is called right after a node's ops are built; it evaluates
    their outputs (MLX is lazy: without the eval nothing would run until the forward's end) and synchronizes, and
    charges the time since the previous node to `name`. Every value is an attribution, not a summand."""

    def __init__(self):
        self._mx = _mx()
        self._t = time.perf_counter()
        self.nodes = {}

    def node(self, name, *outputs):
        if outputs:
            self._mx.eval(*outputs)
        self._mx.synchronize()
        now = time.perf_counter()
        self.nodes[name] = self.nodes.get(name, 0.0) + 1e3 * (now - self._t)
        self._t = now

    def close(self, name='readout'):
        """The work after the last node (the softmax over the codes) goes to the readout."""
        self._mx.synchronize()
        now = time.perf_counter()
        self.nodes[name] = self.nodes.get(name, 0.0) + 1e3 * (now - self._t)
        self._t = now


class Arm:
    """One execution over the shared weights: `probabilities(ids, count)` is one forward, synchronized by the caller."""

    def __init__(self, model, options=None, oracle=False):
        mx = _mx()
        self._mx = mx
        self._nn = _nn()
        self.model = model
        self.options = resolve(options or {})
        self.oracle = bool(oracle)
        if self.oracle != model.oracle:
            raise ValueError(f'the model was loaded with oracle={model.oracle}, the arm asks oracle={self.oracle}')
        if self.oracle:
            nondefault = [k for k, v in self.options.items() if v != OPTION_VALUES[k][0]]
            if nondefault:
                raise ValueError(f'the FP32 oracle runs the stock ops only; not {nondefault}')
        self.id = arm_id(self.options)
        self.w = model.weights
        self.f16 = None
        self.conversion = None
        self._oracle_gdn = None
        self._oracle_gdn_error = None
        self._vendored_module = None
        self._gdn_fn = self._conv_fn = self._rope_fn = None
        from . import kernels

        if self.options['gdn_core'] != 'stock':
            self._gdn_fn = kernels.gated_delta
        if self.options['conv1d'] == 'apxinf':
            self._conv_fn = kernels.causal_conv
        if self.options['rope'] == 'apxinf':
            self._rope_fn = kernels.half_split_rope
        self._gdn_prep_fn = kernels.fused_prep if self.options['gdn_block'] == 'fused_prep' else None
        if self.options['gemm_dtype'] == 'f16':
            self.f16, self.conversion = model.f16_weights()
        self._layer_fns = None
        self._model_fn = None
        if self.options['compile'] == 'layer':
            self._layer_fns = [mx.compile(lambda x, i=i: self._layer(x, i)) for i in range(model.num_layers)]
        elif self.options['compile'] == 'model':
            self._model_fn = mx.compile(lambda ids, count: self._forward(ids, count))

    # ---- weights ----
    def _linear(self, x, name):
        if self.f16 is not None:
            return (x.astype(self._mx.float16) @ self.f16[name].T).astype(self._mx.bfloat16)
        return x @ self.w[name].T

    # ---- stock ops ----
    def _vendored(self):
        if self._vendored_module is None:
            from .vendor import mlx_lm_gated_delta

            self._vendored_module = mlx_lm_gated_delta
        return self._vendored_module

    def _gdn_recurrence(self, q, k, v, a, b, state, layer):
        mx = self._mx
        p = f'layers.{layer}.linear_attn.'
        vendored = self._vendored()
        if self._gdn_fn is not None:
            g = vendored.compute_g(self.w[p + 'A_log'], a, self.w[p + 'dt_bias'])
            beta = mx.sigmoid(b)
            layout = 'four_values' if self.options['gdn_core'] == 'apxinf_four_values' else 'eight_lanes'
            return self._gdn_fn(q, k, v, g, beta, state, layout)
        if not self.oracle:
            return vendored.gated_delta_update(q, k, v, a, b, self.w[p + 'A_log'], self.w[p + 'dt_bias'], state,
                                               None, use_kernel=True)
        # The oracle tries the vendored kernel in F32 first; if it refuses, the ops path is the oracle and is recorded.
        if self._oracle_gdn is None:
            try:
                y, next_state = vendored.gated_delta_update(
                    q, k, v, a, b, self.w[p + 'A_log'], self.w[p + 'dt_bias'], state, None, use_kernel=True)
                mx.eval(y, next_state)
                self._oracle_gdn = 'kernel'
            except Exception as error:                    # the kernel is templated on the input type; F32 may refuse
                self._oracle_gdn = 'ops'
                self._oracle_gdn_error = f'{type(error).__name__}: {error}'
        return vendored.gated_delta_update(q, k, v, a, b, self.w[p + 'A_log'], self.w[p + 'dt_bias'], state, None,
                                           use_kernel=self._oracle_gdn == 'kernel')

    def _rope(self, x, positions):
        if self._rope_fn is not None:
            return self._rope_fn(x, positions, self.model.inv_freq, self.model.rope_dims)
        return self._mx.fast.rope(x, self.model.rope_dims, traditional=False, base=self.model.rope_base, scale=1.0,
                                  offset=0)

    @staticmethod
    def _mark(hooks, name, *outputs):
        if hooks is not None:
            hooks.node(name, *outputs)

    # ---- the layers ----
    def _attention(self, h, layer, positions, hooks=None):
        mx = self._mx
        m, p = self.model, f'layers.{layer}.self_attn.'
        batch, length = h.shape[0], h.shape[1]
        gate = self._linear(h, p + 'q_proj.weight')
        queries, gate = mx.split(gate.reshape(batch, length, m.q_heads, -1), 2, axis=-1)
        gate = gate.reshape(batch, length, -1)
        self._mark(hooks, 'q_proj', queries, gate)
        keys = self._linear(h, p + 'k_proj.weight')
        self._mark(hooks, 'k_proj', keys)
        values = self._linear(h, p + 'v_proj.weight')
        self._mark(hooks, 'v_proj', values)
        queries = mx.fast.rms_norm(queries, self.w[p + 'q_norm.weight'], m.eps)
        self._mark(hooks, 'q_norm', queries)
        keys = mx.fast.rms_norm(keys.reshape(batch, length, m.kv_heads, -1), self.w[p + 'k_norm.weight'], m.eps)
        self._mark(hooks, 'k_norm', keys)
        queries = queries.transpose(0, 2, 1, 3)
        keys = keys.transpose(0, 2, 1, 3)
        values = values.reshape(batch, length, m.kv_heads, -1).transpose(0, 2, 1, 3)
        queries, keys = self._rope(queries, positions), self._rope(keys, positions)
        self._mark(hooks, 'rope', queries, keys)
        out = mx.fast.scaled_dot_product_attention(queries, keys, values, scale=m.head_dim ** -0.5, mask=None)
        self._mark(hooks, 'attention', out)
        out = out.transpose(0, 2, 1, 3).reshape(batch, length, -1)
        out = out * mx.sigmoid(gate)
        self._mark(hooks, 'output_gate', out)
        out = self._linear(out, p + 'o_proj.weight')
        self._mark(hooks, 'o_proj', out)
        return out

    def _gdn(self, h, layer, hooks=None):
        mx = self._mx
        m, p = self.model, f'layers.{layer}.linear_attn.'
        batch, length = h.shape[0], h.shape[1]
        qkv = self._linear(h, p + 'in_proj_qkv.weight')
        z = self._linear(h, p + 'in_proj_z.weight').reshape(batch, length, m.v_heads, m.v_dim)
        b = self._linear(h, p + 'in_proj_b.weight')
        a = self._linear(h, p + 'in_proj_a.weight')
        self._mark(hooks, 'gdn_in_proj', qkv, z, b, a)
        state = mx.zeros((batch, m.v_heads, m.v_dim, m.k_dim), dtype=mx.float32)
        if self._gdn_prep_fn is not None:
            q, k, v = self._gdn_prep_fn(qkv, self.w[p + 'conv1d.weight'], m.k_heads, m.k_dim, m.v_heads,
                                        m.v_dim)
            self._mark(hooks, 'conv1d', q, k, v)
        else:
            if self._conv_fn is not None:
                conv_out = self._conv_fn(qkv, self.w[p + 'conv1d.weight'])   # the wrapper zero-pads its history
            else:
                history = mx.zeros((batch, m.conv_kernel - 1, m.conv_dim), dtype=qkv.dtype)
                conv_out = mx.conv1d(mx.concatenate([history, qkv], axis=1), self.w[p + 'conv1d.weight'],
                                     stride=1, padding=0, dilation=1, groups=m.conv_dim)
            conv_out = self._nn.silu(conv_out)
            self._mark(hooks, 'conv1d', conv_out)
            q, k, v = [t.reshape(batch, length, heads, dim) for t, heads, dim in zip(
                mx.split(conv_out, [m.key_dim, 2 * m.key_dim], -1), (m.k_heads, m.k_heads, m.v_heads),
                (m.k_dim, m.k_dim, m.v_dim))]
            # The official GDN q/k l2norm, `x * rsqrt(sum(x^2) + 1e-6)`, fused into one rms_norm: with the
            # epsilon on the mean `1e-6 / k_dim`, rms_norm is `sqrt(k_dim)` times the l2norm, so the scales below
            # are `k_dim ** -1` for q (l2norm then the official `k_dim ** -0.5`) and `k_dim ** -0.5` for k.
            # mlx-lm instead writes `rms_norm(x, None, 1e-6)`, an effective sum epsilon of `k_dim * 1e-6`; the
            # pre-norm vectors here are small (|k|^2 about 0.04 per head), so that differs by up to 1.3% in q/k
            # and 7e-4 in the probabilities, over the 1e-4 tolerance of the torch cross-check.
            inv_eps = 1e-6 / m.k_dim
            q = mx.fast.rms_norm(q, None, inv_eps) * (m.k_dim ** -1)
            k = mx.fast.rms_norm(k, None, inv_eps) * (m.k_dim ** -0.5)
            self._mark(hooks, 'qk_l2norm', q, k)
        y, _ = self._gdn_recurrence(q, k, v, a, b, state, layer)
        self._mark(hooks, 'gdn_core', y)
        normed = mx.fast.rms_norm(y, self.w[p + 'norm.weight'], m.eps)
        gate = self._nn.silu(z.astype(mx.float32))
        out = (gate * normed.astype(mx.float32)).astype(y.dtype)
        self._mark(hooks, 'gated_norm', out)
        out = self._linear(out.reshape(batch, length, -1), p + 'out_proj.weight')
        self._mark(hooks, 'gdn_out_proj', out)
        return out

    def _layer(self, x, layer, positions=None, hooks=None):
        mx = self._mx
        m, p = self.model, f'layers.{layer}.'
        if positions is None:
            positions = mx.arange(x.shape[1], dtype=mx.int32)[None]
        h = mx.fast.rms_norm(x, self.w[p + 'input_layernorm.weight'], m.eps)
        self._mark(hooks, 'attn_norm', h)
        if m.layer_types[layer] == 'full_attention':
            r = self._attention(h, layer, positions, hooks)
        else:
            r = self._gdn(h, layer, hooks)
        out = x + r
        self._mark(hooks, 'attn_residual', out)
        y = mx.fast.rms_norm(out, self.w[p + 'post_attention_layernorm.weight'], m.eps)
        self._mark(hooks, 'mlp_norm', y)
        gate = self._linear(y, p + 'mlp.gate_proj.weight')
        self._mark(hooks, 'gate_proj', gate)
        up = self._linear(y, p + 'mlp.up_proj.weight')
        self._mark(hooks, 'up_proj', up)
        act = self._nn.silu(gate) * up
        self._mark(hooks, 'act', act)
        down = self._linear(act, p + 'mlp.down_proj.weight')
        self._mark(hooks, 'down_proj', down)
        res = out + down
        self._mark(hooks, 'mlp_residual', res)
        return res

    # ---- the forward ----
    def _forward(self, ids, count, hooks=None):
        mx = self._mx
        m = self.model
        x = self.w['embed_tokens.weight'][ids]
        self._mark(hooks, 'embed', x)
        positions = mx.arange(ids.shape[1], dtype=mx.int32)[None]
        if self._layer_fns is not None and hooks is None:
            for i in range(m.num_layers):
                x = self._layer_fns[i](x)
        else:
            for i in range(m.num_layers):
                x = self._layer(x, i, positions, hooks)
        x = mx.fast.rms_norm(x, self.w['norm.weight'], m.eps)
        self._mark(hooks, 'final_norm', x)
        last = x[:, -1].astype(mx.float32)
        logits = last @ m.readout.T
        logits = mx.where(mx.arange(CODES) < count, logits, -mx.inf)
        self._mark(hooks, 'readout', logits)
        return mx.softmax(logits, axis=-1)

    def probabilities_array(self, ids, count, hooks=None):
        """The masked FP32 probabilities of all 255 codes, [1, 255] (callers slice to `count`)."""
        mx = self._mx
        count = int(count)
        if not 1 <= count <= CODES:
            raise ValueError(f'option count {count} is outside 1..{CODES}')
        ids_array = mx.array([list(ids)], dtype=mx.int32)
        if self._model_fn is not None and hooks is None:
            return self._model_fn(ids_array, mx.array([count], dtype=mx.int32))
        return self._forward(ids_array, mx.array([count], dtype=mx.int32), hooks)

    def probabilities(self, ids, count):
        """One forward's option probabilities, FP32 Python floats, cut to `count`."""
        p = self.probabilities_array(ids, count)
        self._mx.eval(p)
        return [float(v) for v in p[0, :int(count)].tolist()]

    def gdn_path(self):
        """Which GDN path the oracle took in F32 (`kernel` or `ops`), once it has run."""
        return {'path': self._oracle_gdn, 'error': self._oracle_gdn_error} if self.oracle else None
