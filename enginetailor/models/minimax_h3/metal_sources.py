"""Bind the pinned MetalInfer shader bodies to h3.c's native Metal argument buffers."""

import re


def _body(name: str) -> str:
    from metalinfer import read_gpu_source

    source = read_gpu_source(name + '.metal')
    if name in ('h3_quantize_bf16_int8_rows', 'h3_gate_adaln_quantize_int8'):
        _, guard, source = source.partition("if (row >= uint(ROWS)) return;")
        if not guard:
            raise ValueError(f"MetalInfer row guard changed in {name}")
        first = source.index('    float smax = simd_max(local_max);')
        last = source.index('    const float output_scale', first)
        clip = ' * args.clip' if name == 'h3_quantize_bf16_int8_rows' else ''
        source = (source[:first] + '    const float max_abs = h3_int8_reduce_max('
                  'local_max, max_scratch, simdgroup, lane)' + clip + ';\n' + source[last:])
    if name == 'h3_quantize_bf16_int8_rows':
        return source.replace('uint(WIDTH)', 'args.columns')
    if name == 'h3_qkv_rope_bf16_coop':
        source = source.replace('    const uint lane = thread_index_in_simdgroup;\n', '')
        source = source.replace('    const uint simdgroup = simdgroup_index_in_threadgroup;\n', '')
        source = source.replace('threadgroup_position_in_grid', 'group')
        bindings = {'HEADS': 'heads', 'SEQ': 'sequence', 'GROUPED': 'grouped', 'ROPE_HALF': 'rope_half'}
    elif name in ('h3_gate_adaln_bf16_exact_simd', 'h3_gate_adaln_quantize_int8'):
        source = source.replace('gated_values[WIDTH]', 'gated_values[5376]')
        source = source.replace('threadgroup_position_in_grid.x', 'group.x')
        source = source.replace('thread_position_in_threadgroup.x', 'thread_position.x')
        source = source.replace('threads_per_threadgroup.x', 'threadgroup_size.x')
        bindings = {'ROWS': 'rows', 'WIDTH': 'width', 'SLOTS': 'slots', 'GATE_SLOT': 'gate_slot',
                    'SHIFT_SLOT': 'shift_slot', 'SCALE_SLOT': 'scale_slot'}
    else:
        raise ValueError(f"No native H3 binding for {name}")
    for symbol, field in bindings.items():
        source = re.sub(rf'\b{symbol}\b', 'args.' + field, source)
    source = source.replace('eps[0]', 'args.epsilon')
    source = source.replace('static_cast<float>', 'h3_bf16_to_f32').replace('static_cast<bfloat>', 'h3_f32_to_bf16')
    return re.sub(r'\bbfloat\b', 'ushort', source)


def render(source: bytes) -> bytes:
    if b'#include "metalinfer/' not in source:
        return source
    result = re.sub(rb'^#include "metalinfer/(h3_[a-z0-9_]+)\.metal"$',
                    lambda match: _body(match[1].decode()).encode(), source, flags=re.M)
    if b'#include "metalinfer/' in result:
        raise ValueError('Unresolved MetalInfer shader include')
    return result
