"""服务探活与已有服务复用测试：不启动真实 GPU 服务。"""
import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

from agent.vlm.runtime import VLMRuntime


class FakeProcess:
    def __init__(self, alive: bool = True):
        self.alive = alive

    def poll(self):
        return None if self.alive else 1


def _start_models_server(payload: dict) -> ThreadingHTTPServer:
    body = json.dumps(payload).encode('utf-8')

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            if self.path == '/v1/models':
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def log_message(self, format, *args):
            return None

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


class RuntimeReadyTests(unittest.TestCase):
    def runtime(self, alive: bool, answers: list[bool]) -> VLMRuntime:
        runtime = VLMRuntime('http://127.0.0.1:8000/v1', 'model')
        runtime.autostart, runtime.ready_timeout = True, 30
        runtime.process = FakeProcess(alive)
        runtime._ready = mock.Mock(side_effect=answers+[True]*10)
        return runtime

    def test_busy_service_is_waited_for(self):
        runtime = self.runtime(True, [False, False])
        with mock.patch('agent.vlm.runtime.time.sleep'):
            runtime.ensure_started()
        self.assertEqual(runtime._ready.call_count, 3)
        runtime.process = None  # 假进程，不让 close() 去终止

    def test_dead_service_fails_fast(self):
        runtime = self.runtime(False, [])
        with self.assertRaisesRegex(RuntimeError, '已退出或不可用'):
            runtime.ensure_started()
        runtime._ready.assert_not_called()
        runtime.process = None

    def test_unresponsive_service_gives_up_after_timeout(self):
        runtime = self.runtime(True, [False]*100)
        runtime.ready_timeout = 0
        with mock.patch('agent.vlm.runtime.time.sleep'), self.assertRaisesRegex(RuntimeError, '已退出或不可用'):
            runtime.ensure_started()
        runtime.process = None

    def test_reuses_compatible_running_exl3_server_without_spawning(self):
        srv = _start_models_server({
            'object': 'list',
            'data': [{'id': 'local-qwen', 'object': 'model', 'owned_by': 'local', 'max_model_len': 32768}],
        })
        port = srv.server_address[1]
        try:
            runtime = VLMRuntime(f'http://127.0.0.1:{port}/v1', 'local-qwen')
            with mock.patch('agent.vlm.runtime.subprocess.Popen') as popen:
                runtime.ensure_started()
                runtime.ensure_started()
            popen.assert_not_called()
            self.assertIsNone(runtime.process)
            self.assertTrue(runtime._reused)
            runtime.close()
            self.assertTrue(runtime._compatible_server_ready())
        finally:
            srv.shutdown()
            srv.server_close()

    def test_rejects_unrelated_service_occupying_port(self):
        srv = _start_models_server({'object': 'list', 'data': [{'id': 'other-model'}]})
        port = srv.server_address[1]
        try:
            runtime = VLMRuntime(f'http://127.0.0.1:{port}/v1', 'local-qwen')
            with self.assertRaisesRegex(RuntimeError, '无法确认已有服务为本项目 EXL3 服务'):
                runtime.ensure_started()
        finally:
            srv.shutdown()
            srv.server_close()

    def test_waits_and_reuses_when_lock_held_until_ready(self):
        runtime = VLMRuntime('http://127.0.0.1:8000/v1', 'local-qwen')
        runtime._compatible_server_ready = mock.Mock(side_effect=[False, False, True])
        with mock.patch('agent.vlm.runtime.fcntl.flock', side_effect=BlockingIOError), \
             mock.patch('agent.vlm.runtime.time.sleep'):
            runtime.ensure_started()
        self.assertTrue(runtime._reused)
        self.assertIsNone(runtime.process)
        runtime.close()


if __name__ == '__main__':
    unittest.main()
