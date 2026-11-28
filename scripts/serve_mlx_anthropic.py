"""Experimental Claude Code example using EngineTailor's public MLX runner.

This is a diagnostic adapter, not a qualified serving release. No tools execute
here. Requests use fresh caches, the native checkpoint template and greedy
non-thinking sampling. Only text and client-side tool blocks are supported.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import sys
import time
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import urlsplit

REPO = Path(__file__).resolve().parents[1]
MODEL = 'enginetailor-qwen3-06b-local'


def text_content(content):
    if isinstance(content, str):
        return content
    parts = []
    for block in content or []:
        if block.get('type') != 'text':
            raise ValueError(f"unsupported content block: {block.get('type')}")
        parts.append(block['text'])
    return '\n'.join(parts)


def native_input(body):
    messages = []
    if body.get('system'):
        messages.append({'role': 'system', 'content': text_content(body['system'])})
    calls = {}
    for message in body['messages']:
        role = message['role']
        content = message['content']
        if isinstance(content, str):
            messages.append({'role': role, 'content': content})
            continue
        texts, pending = [], []
        for block in content:
            kind = block['type']
            if kind == 'text':
                texts.append(block['text'])
            elif kind == 'tool_use' and role == 'assistant':
                if not isinstance(block['input'], dict):
                    raise ValueError('tool_use input must be an object')
                calls[block['id']] = block['name']
                pending.append({'id': block['id'], 'type': 'function', 'function': {
                    'name': block['name'], 'arguments': block['input']}})
            elif kind == 'tool_result' and role == 'user':
                if block['tool_use_id'] not in calls:
                    raise ValueError('tool_result does not match a prior tool_use')
                if texts:
                    messages.append({'role': role, 'content': '\n'.join(texts)})
                    texts = []
                messages.append({'role': 'tool', 'tool_call_id': block['tool_use_id'],
                    'name': calls[block['tool_use_id']], 'content': text_content(block.get('content', ''))})
            else:
                raise ValueError(f'unsupported {role} content block: {kind}')
        if texts or pending:
            entry = {'role': role, 'content': '\n'.join(texts)}
            if pending:
                entry['tool_calls'] = pending
            messages.append(entry)
    tools = []
    for tool in body.get('tools', []):
        if tool.get('type', 'custom') != 'custom':
            raise ValueError('only client-side custom tools are supported')
        tools.append({'type': 'function', 'function': {'name': tool['name'],
            'description': tool.get('description', ''), 'parameters': tool['input_schema']}})
    choice = body.get('tool_choice', {'type': 'auto'})
    if choice.get('type') == 'none':
        tools = []
    elif choice.get('type') != 'auto':
        raise ValueError('diagnostic adapter supports auto/none tool_choice only')
    return messages, tools


class Blocks:
    """Convert native Qwen tool tags without guessing or executing a call."""
    start = '<tool_call>'
    stop = '</tool_call>'

    def __init__(self, tools, emit):
        self.allowed = {t['function']['name'] for t in tools}
        self.emit = emit
        self.buffer = ''
        self.content = []
        self.active = None

    def close_text(self):
        if self.active is not None:
            self.emit('content_block_stop', index=self.active)
            self.active = None

    def text(self, value):
        if not value:
            return
        if self.active is None:
            self.active = len(self.content)
            self.content.append({'type': 'text', 'text': ''})
            self.emit('content_block_start', index=self.active, content_block={'type': 'text', 'text': ''})
        self.content[self.active]['text'] += value
        self.emit('content_block_delta', index=self.active, delta={'type': 'text_delta', 'text': value})

    def feed(self, value, final=False):
        self.buffer += value
        while self.buffer:
            pos = self.buffer.find(self.start)
            if pos < 0:
                keep = 0
                if not final:
                    for n in range(1, len(self.start)):
                        if self.buffer.endswith(self.start[:n]):
                            keep = n
                self.text(self.buffer[:-keep] if keep else self.buffer)
                self.buffer = self.buffer[-keep:] if keep else ''
                break
            if pos:
                self.text(self.buffer[:pos])
                self.buffer = self.buffer[pos:]
            end = self.buffer.find(self.stop, len(self.start))
            if end < 0:
                if final:
                    raise ValueError('model produced an incomplete tool call')
                break
            call = json.loads(self.buffer[len(self.start):end])
            if call.get('name') not in self.allowed or not isinstance(call.get('arguments'), dict):
                raise ValueError('model produced an unknown tool or non-object arguments')
            self.close_text()
            index = len(self.content)
            block = {'type': 'tool_use', 'id': 'toolu_' + uuid.uuid4().hex[:24],
                'name': call['name'], 'input': call['arguments']}
            self.content.append(block)
            self.emit('content_block_start', index=index, content_block={**block, 'input': {}})
            self.emit('content_block_delta', index=index, delta={'type': 'input_json_delta',
                'partial_json': json.dumps(block['input'], ensure_ascii=False)})
            self.emit('content_block_stop', index=index)
            self.buffer = self.buffer[end + len(self.stop):]
        if final:
            self.close_text()


class Runtime:
    def __init__(self, snapshot_path, max_context, records=None):
        sys.path.insert(0, str(REPO))
        from enginetailor.models.mlx.snapshot import resolve_snapshot
        from enginetailor.models.mlx.runner import MlxRunner
        from transformers import AutoTokenizer
        import platform
        if platform.system() != 'Darwin' or platform.machine() != 'arm64':
            raise ValueError('this example requires an Apple Silicon Mac')
        snapshot_path = Path(snapshot_path).expanduser().resolve()
        if not snapshot_path.is_dir():
            raise ValueError('supply an existing local Qwen3-0.6B snapshot')
        os.environ['ENGINETAILOR_MODEL_DIR'] = str(snapshot_path)
        self.snapshot = resolve_snapshot('Qwen/Qwen3-0.6B')
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.snapshot.path), local_files_only=True)
        config = json.loads((self.snapshot.path / 'config.json').read_text())
        if not 1 <= max_context <= int(config['max_position_embeddings']):
            raise ValueError('max-context must fit the checkpoint position limit')
        self.runner = MlxRunner(self.snapshot, variant='public')
        self.max_context = max_context
        self.eos = {int(self.tokenizer.eos_token_id)}
        self.records = Path(records).expanduser().resolve() if records else None
        if self.records:
            self.records.mkdir(parents=True, exist_ok=True)
        print(json.dumps({'ready': True, 'model': MODEL, 'source': str(REPO),
            'variant': 'public', 'snapshot': str(self.snapshot.path),
            'manifest_sha256': self.snapshot.manifest_sha256,
            'mlx_load_seconds': self.runner.load_seconds, 'max_context': max_context}), flush=True)

    def prepare(self, body):
        if body.get('model') != MODEL:
            raise ValueError('unknown model ID')
        if body.get('stop_sequences'):
            raise ValueError('custom stop_sequences are not supported by this example')
        if body.get('thinking', {}).get('type', 'disabled') != 'disabled':
            raise ValueError('this example supports non-thinking generation only')
        messages, tools = native_input(body)
        ids = self.tokenizer.apply_chat_template(messages, tools=tools or None,
            add_generation_prompt=True, enable_thinking=False, tokenize=True, return_dict=False)
        limit = int(body.get('max_tokens', 128))
        if limit < 1 or limit > 512:
            raise ValueError('diagnostic adapter max_tokens range is 1..512')
        if len(ids) + limit > self.max_context:
            raise ValueError(f'context overflow: {len(ids)} input + {limit} output > {self.max_context}')
        return ids, tools, limit

    def generate(self, body, prepared, emit, record):
        ids, tools, limit = prepared
        request_id = record['id']
        start = time.perf_counter()
        session = self.runner.new_session()
        message = {'id': request_id, 'type': 'message', 'role': 'assistant',
            'model': MODEL, 'content': [], 'stop_reason': None, 'stop_sequence': None,
            'usage': {'input_tokens': len(ids), 'output_tokens': 0}}
        emit('message_start', message=message)
        parser = Blocks(tools, emit)
        tokens, previous = [], ''
        stopped = False
        try:
            pred = session.prefill_top1(ids)
            for step in range(limit):
                if pred in self.eos:
                    stopped = True
                    break
                tokens.append(pred)
                raw = self.tokenizer.decode(tokens, skip_special_tokens=False)
                if not raw.endswith('\ufffd'):
                    if not raw.startswith(previous):
                        raise ValueError('tokenizer decoded prefix changed')
                    parser.feed(raw[len(previous):])
                    previous = raw
                if step + 1 < limit:
                    pred = session.decode_top1(pred)
            raw = self.tokenizer.decode(tokens, skip_special_tokens=False)
            parser.feed(raw[len(previous):], final=True)
            tool_call = any(b['type'] == 'tool_use' for b in parser.content)
            reason = 'tool_use' if tool_call else ('end_turn' if stopped else 'max_tokens')
            message.update(content=parser.content, stop_reason=reason,
                usage={'input_tokens': len(ids), 'output_tokens': len(tokens)})
            emit('message_delta', delta={'stop_reason': reason, 'stop_sequence': None},
                usage={'output_tokens': len(tokens)})
            emit('message_stop')
            record.update(response=message, raw_output=raw, output_ids=tokens,
                seconds=time.perf_counter()-start)
            print(json.dumps({'id': request_id, 'input': len(ids), 'output': len(tokens),
                'tools': len(tools), 'reason': reason, 'seconds': record['seconds']}), flush=True)
            return message
        finally:
            del session
            self.runner.mx.clear_cache()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_args):
        pass

    def send_json(self, value, status=200):
        payload = json.dumps(value, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_HEAD(self):
        self.send_response(200)
        self.end_headers()

    def do_GET(self):
        if urlsplit(self.path).path == '/v1/models':
            self.send_json({'data': [{'id': MODEL, 'type': 'model', 'display_name': MODEL,
                'created_at': '2026-10-07T00:00:00Z'}], 'has_more': False})
        elif urlsplit(self.path).path == '/health':
            self.send_json({'ready': True, 'model': MODEL, 'variant': 'public',
                'max_context': self.server.runtime.max_context, 'max_output_tokens': 512})
        else:
            self.send_json({'error': 'not found'}, 404)

    def do_POST(self):
        path = urlsplit(self.path).path
        if path not in ('/v1/messages', '/v1/messages/count_tokens'):
            self.send_json({'type': 'error', 'error': {'type': 'not_found_error', 'message': path}}, 404)
            return
        from hmac import compare_digest
        if not compare_digest(self.headers.get('Authorization', ''), 'Bearer ' + self.server.token):
            self.send_json({'type': 'error', 'error': {'type': 'authentication_error', 'message': 'bearer token required'}}, 401)
            return
        record = {'id': 'msg_' + uuid.uuid4().hex, 'path': path, 'events': []}
        begun = False
        try:
            size = int(self.headers['Content-Length'])
            if size > 2_000_000:
                raise ValueError('request too large')
            body = json.loads(self.rfile.read(size))
            record['request'] = body
            prepared = self.server.runtime.prepare(body)
            if path.endswith('/count_tokens'):
                self.send_json({'input_tokens': len(prepared[0])})
                return
            streaming = bool(body.get('stream'))
            if streaming:
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.send_header('Cache-Control', 'no-cache')
                self.send_header('Connection', 'close')
                self.end_headers()
                begun = True
            def emit(kind, **fields):
                event = {'type': kind, **fields}
                record['events'].append(event)
                if streaming:
                    data = json.dumps(event, ensure_ascii=False)
                    self.wfile.write(f'event: {kind}\ndata: {data}\n\n'.encode())
                    self.wfile.flush()
            response = self.server.runtime.generate(body, prepared, emit, record)
            if not streaming:
                self.send_json(response)
        except (BrokenPipeError, ConnectionResetError):
            record['error'] = 'client_disconnected'
        except Exception as exc:
            record['error'] = f'{type(exc).__name__}: {exc}'
            error = {'type': 'error', 'error': {'type': 'invalid_request_error', 'message': str(exc)}}
            if begun:
                try:
                    self.wfile.write(('event: error\ndata: ' + json.dumps(error) + '\n\n').encode())
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass
            else:
                self.send_json(error, 400)
            print(json.dumps({'id': record['id'], 'error': record['error']}), flush=True)
        finally:
            if self.server.runtime.records:
                (self.server.runtime.records / (record['id'] + '.json')).write_text(
                    json.dumps(record, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, required=True, help='local BF16 Hugging Face cache snapshot at revision c1899de289a04d12100db370d81485cdf75e47ca')
    parser.add_argument('--port', type=int, default=18134)
    parser.add_argument('--max-context', type=int, default=4096)
    parser.add_argument('--records-dir', type=Path, help='opt in to saving complete requests, outputs and stream events')
    args = parser.parse_args()
    token = os.environ.get('ANTHROPIC_AUTH_TOKEN', '').strip()
    if not token:
        parser.error('set ANTHROPIC_AUTH_TOKEN for the local server and client')
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
    lock_path = Path(os.environ.get('ENGINETAILOR_ACCELERATOR_LOCK', '~/.cache/enginetailor/metal-measure.lock')).expanduser()
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        runtime = Runtime(args.snapshot, args.max_context, args.records_dir)
        try:
            server = HTTPServer(('127.0.0.1', args.port), Handler)
            server.runtime = runtime
            server.token = token
            print(f'Listening on http://127.0.0.1:{args.port}', flush=True)
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            if 'server' in locals():
                server.server_close()
            runtime.runner.close()


if __name__ == '__main__':
    main()
