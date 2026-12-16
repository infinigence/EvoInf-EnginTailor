"""Read-only host/evaluation attribution for the stock MiniCPM path.

Deliberately not named ``profile.py``: a script started by path puts its own
package directory on ``sys.path[0]``, so a sibling ``profile`` module shadows
the standard-library module that ``cProfile`` imports (issue #283).

Section synchronization changes execution, so these are diagnostic ceilings,
never end-to-end speedup claims. Run under orchestrate.lock_run.
"""
import argparse
import json
from pathlib import Path
import statistics
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', required=True)
    parser.add_argument('--suite', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    from transformers import AutoTokenizer
    from .engine import Engine
    from mlx_lm.models.cache import make_prompt_cache
    engine = Engine(args.snapshot, variant='public')
    mx = engine.mx
    tokenizer = AutoTokenizer.from_pretrained(args.snapshot, local_files_only=True,
                                             trust_remote_code=False)
    suite = json.loads(args.suite.read_text())
    report = {'kind':'enginetailor.minicpm.profile.v1',
              'scope':'stock public; instrumented diagnostics, not acceptance',
              'cases':[]}
    try:
        for case_id in ('tool-zh-search','retrieve-en-exception'):
            case = next(c for c in suite['cases'] if c['id']==case_id)
            ids = tokenizer.apply_chat_template(case['messages'], tools=case.get('tools'),
                    tokenize=True, return_dict=False, add_generation_prompt=True,
                    enable_thinking=False)
            session = engine.new_session()
            start = time.perf_counter()
            token = session.prefill_top1(ids)
            mx.synchronize()
            prefill_ms = 1000*(time.perf_counter()-start)
            samples = []
            for _ in range(20):
                mx.synchronize()
                start = time.perf_counter()
                logits = engine.model(mx.array([[token]], dtype=mx.int32),cache=session.cache)
                top = mx.argmax(logits[:,-1,:],axis=-1)
                built = time.perf_counter()
                mx.eval(top,[c.state for c in session.cache])
                token = int(top.item())
                mx.synchronize()
                done = time.perf_counter()
                samples.append({'construct_ms':1000*(built-start),
                                'evaluate_readback_ms':1000*(done-built),
                                'total_ms':1000*(done-start)})
            session = None
            cache = make_prompt_cache(engine.model)
            start = time.perf_counter()
            hidden = engine.model.model(mx.array([ids],dtype=mx.int32),cache=cache)
            mx.eval(hidden,[c.state for c in cache]); mx.synchronize()
            decoded = time.perf_counter()
            logits = engine.model.lm_head(hidden)
            mx.eval(logits); mx.synchronize()
            headed = time.perf_counter()
            row = {'id':case_id,'prompt_tokens':len(ids),'prefill_ms':prefill_ms,
                   'decode_samples':samples,
                   'median_decode_ms':statistics.median(r['total_ms'] for r in samples),
                   'median_host_construction_share':statistics.median(r['construct_ms']/r['total_ms'] for r in samples),
                   'instrumented_prefill_decoder_ms':1000*(decoded-start),
                   'instrumented_prefill_full_lm_head_ms':1000*(headed-decoded),
                   'peak_memory_bytes':mx.get_peak_memory()}
            report['cases'].append(row)
            print(json.dumps(row),flush=True)
            del cache, hidden, logits
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(report,indent=2)+'\n')
    finally:
        engine.close()


if __name__=='__main__':
    main()
