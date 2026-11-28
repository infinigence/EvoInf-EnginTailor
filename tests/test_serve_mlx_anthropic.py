"""CPU protocol checks for the experimental local-Claude example."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import threading
import unittest
import urllib.error
import urllib.request


spec = importlib.util.spec_from_file_location(
    'local_claude', Path(__file__).resolve().parents[1] / 'scripts/serve_mlx_anthropic.py')
example = importlib.util.module_from_spec(spec)
spec.loader.exec_module(example)


class LocalClaudeProtocol(unittest.TestCase):
    def setUp(self):
        self.runtime = object.__new__(example.Runtime)
        self.output = 'Observed. <tool_call>{"name":"Read","arguments":{"file_path":"/tmp/fixture.txt"}}</tool_call>'
        self.inputs = None

        def template(messages, **options):
            self.inputs = (messages, options)
            return [1, 2, 3]

        def session():
            return SimpleNamespace(
                prefill_top1=lambda ids: ord(self.output[0]),
                decode_top1=lambda previous: advance(),
            )

        def advance():
            self.position += 1
            return ord(self.output[self.position]) if self.position < len(self.output) else 0

        self.position = 0
        self.runtime.tokenizer = SimpleNamespace(
            apply_chat_template=template,
            decode=lambda tokens, **kwargs: ''.join(chr(t) for t in tokens),
        )
        self.runtime.runner = SimpleNamespace(
            new_session=session, mx=SimpleNamespace(clear_cache=lambda: None))
        self.runtime.eos = {0}
        self.runtime.max_context = 4096
        self.runtime.records = None
        self.server = example.HTTPServer(('127.0.0.1', 0), example.Handler)
        self.server.runtime = self.runtime
        self.server.token = 'unit-test-token'
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = 'http://127.0.0.1:' + str(self.server.server_port)
        self.body = {'model': example.MODEL, 'max_tokens': 128,
            'messages': [{'role': 'user', 'content': 'Read /tmp/fixture.txt'}],
            'tools': [{'name': 'Read', 'description': 'Read an existing file.',
                'input_schema': {'type': 'object', 'properties': {'file_path': {'type': 'string'}}}}]}

    def tearDown(self):
        self.server.shutdown()
        self.thread.join()
        self.server.server_close()

    def request(self, path='/v1/messages?beta=true', body=None, token='unit-test-token'):
        req = urllib.request.Request(self.url + path,
            data=json.dumps(self.body if body is None else body).encode(),
            headers={'Authorization': 'Bearer ' + token, 'Content-Type': 'application/json'})
        return urllib.request.urlopen(req, timeout=5)

    def test_nonstream_response_contains_real_native_tool_arguments(self):
        with self.request() as response:
            message = json.load(response)
        self.assertEqual(message['stop_reason'], 'tool_use')
        self.assertEqual(message['content'][0], {'type': 'text', 'text': 'Observed. '})
        call = message['content'][1]
        self.assertEqual((call['type'], call['name'], call['input']),
            ('tool_use', 'Read', {'file_path': '/tmp/fixture.txt'}))

    def test_stream_blocks_reconstruct_the_same_tool_call(self):
        with self.request(body={**self.body, 'stream': True}) as response:
            self.assertEqual(response.headers['Content-Type'], 'text/event-stream')
            wire = response.read().decode()
        events = [json.loads(line[6:]) for line in wire.splitlines() if line.startswith('data: ')]
        self.assertEqual(events[0]['type'], 'message_start')
        self.assertEqual(events[-1]['type'], 'message_stop')
        calls = [e for e in events if e['type'] == 'content_block_start'
            and e['content_block']['type'] == 'tool_use']
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]['content_block']['name'], 'Read')
        fragments = [e['delta']['partial_json'] for e in events
            if e['type'] == 'content_block_delta' and e['delta']['type'] == 'input_json_delta']
        self.assertEqual(json.loads(''.join(fragments)), {'file_path': '/tmp/fixture.txt'})
        self.assertEqual(events[-2]['delta']['stop_reason'], 'tool_use')

    def test_tool_result_survives_the_http_to_native_template_boundary(self):
        body = {**self.body, 'messages': [
            {'role': 'assistant', 'content': [{'type': 'tool_use', 'id': 'call1',
                'name': 'Read', 'input': {'file_path': '/tmp/fixture.txt'}}]},
            {'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': 'call1',
                'content': [{'type': 'text', 'text': 'unique real result'}]}]},
        ]}
        with self.request(body=body):
            pass
        messages, _ = self.inputs
        self.assertEqual(messages[-1], {'role': 'tool', 'tool_call_id': 'call1',
            'name': 'Read', 'content': 'unique real result'})
        body['messages'][-1]['content'][0]['tool_use_id'] = 'unknown'
        with self.assertRaises(urllib.error.HTTPError) as error:
            self.request(body=body)
        self.assertEqual(error.exception.code, 400)

    def test_auth_limits_and_unsupported_content_fail_before_generation(self):
        for body, token, status in [
            (self.body, 'wrong', 401),
            ({**self.body, 'max_tokens': 513}, 'unit-test-token', 400),
            ({**self.body, 'thinking': {'type': 'enabled'}}, 'unit-test-token', 400),
            ({**self.body, 'messages': [{'role': 'user', 'content': [{'type': 'image'}]}]}, 'unit-test-token', 400),
        ]:
            with self.subTest(body=body, token=token):
                with self.assertRaises(urllib.error.HTTPError) as error:
                    self.request(body=body, token=token)
                self.assertEqual(error.exception.code, status)
        self.runtime.max_context = 4
        with self.assertRaises(urllib.error.HTTPError) as error:
            self.request()
        self.assertEqual(error.exception.code, 400)
        self.assertEqual(self.position, 0)

    def test_truncated_call_is_an_error_not_an_executable_tool(self):
        self.output = '<tool_call>{"name":"Read","arguments":{'
        with self.request(body={**self.body, 'stream': True}) as response:
            wire = response.read().decode()
        events = [json.loads(line[6:]) for line in wire.splitlines() if line.startswith('data: ')]
        self.assertEqual(events[-1]['type'], 'error')
        self.assertFalse(any(e.get('content_block', {}).get('type') == 'tool_use' for e in events))


if __name__ == '__main__':
    unittest.main()
