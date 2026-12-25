"""Model-free checks for Wan requests, worker isolation and the console video queue."""
import base64
import http.client
import importlib.util
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

spec = importlib.util.spec_from_file_location('video_console', Path(__file__).resolve().parents[1] / 'scripts/local-console.py')
console = importlib.util.module_from_spec(spec)
spec.loader.exec_module(console)
from launcher.diffusion import COMPONENTS, VideoBackend, Worker, inspect_models, normalize_request, video_payload

PROMPT = {'prompt': 'a sailboat on the sea'}
WEBM = b'\x1aE\xdf\xa3webm'
IMAGE = 'data:image/png;base64,' + base64.b64encode(b'\x89PNG\r\n\x1a\n').decode()


class VideoRequestTests(unittest.TestCase):
    def test_parameters_and_image(self):
        options, image = normalize_request(dict(PROMPT, init_image=IMAGE, seed=0, num_frames=17, steps=5))
        self.assertNotIn('init_image', options)
        payload = video_payload(options, image)
        self.assertEqual(payload['init_image'], IMAGE)
        self.assertEqual(payload['seed'], 0)
        self.assertEqual(payload['video_frames'], 17)
        self.assertEqual(payload['sample_params']['sample_steps'], 5)
        self.assertEqual(payload['sample_params']['guidance']['txt_cfg'], 6)
        self.assertEqual(payload['output_format'], 'webm')
        self.assertTrue(payload['vae_tiling_params']['temporal_tiling'])
        self.assertIsNone(normalize_request(PROMPT)[1])

    def test_rejects_untrusted_options(self):
        for invalid in [dict(prompt='  '), dict(prompt='\ud800'), dict(width=720), dict(width=1280, height=1280),
                        dict(cfg_scale=float('nan')), dict(num_frames=16), dict(seed=True),
                        dict(fps=0), dict(steps=0), dict(max_ram=-1), dict(sampler='fake'),
                        dict(init_image='file:///x'), dict(init_image='data:image/png;base64,!'),
                        dict(init_image='data:image/png;base64,QUJD'), dict(exclusive=1),
                        dict(model='other'), dict(worker='/bin/false'), dict(offload='--help')]:
            with self.subTest(invalid), self.assertRaises(ValueError):
                normalize_request({**PROMPT, **invalid})

    def test_component_layout_and_architecture(self):
        small = {key: (name, 256, arch) for key, (name, _, arch) in COMPONENTS.items()}
        with patch.dict(COMPONENTS, small), tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for index, (group, (name, size, arch)) in enumerate(COMPONENTS.items()):
                target = root / name if index == 0 else root / group / name
                target.parent.mkdir(exist_ok=True)
                with target.open('wb') as stream:
                    stream.write(b'GGUFgeneral.architecture' + arch if arch else b'12345678{"data_offsets":')
                    stream.truncate(size)
            self.assertTrue(all(row['error'] is None for row in inspect_models(root).values()))
            target.write_bytes(b'partial')
            self.assertEqual(inspect_models(root)['vae']['error'], 'size')
            with (root / COMPONENTS['diffusion_models'][0]).open('r+b') as stream:
                stream.write(b'junk')
            self.assertEqual(inspect_models(root)['diffusion_models']['error'], 'architecture')

    def test_private_worker_command_and_budgets(self):
        backend = VideoBackend(Path('/bin/sd-server'), Path('/models'), 'ROCm0')
        state = {'ready': True, 'components': {key: {'path': val[0]} for key, val in COMPONENTS.items()}}
        with patch.object(VideoBackend, 'inspect', return_value=state):
            options, _ = normalize_request(dict(PROMPT, offload='cpu', max_vram=8, max_ram=20))
            args = backend.command(options, 5432, '/private/key')
        for key, value in [('--backend', 'ROCm0'), ('--params-backend', 'cpu'), ('--max-vram', '8'),
                           ('--listen-ip', '127.0.0.1'), ('--api-key-file', '/private/key'), ('--max-ram', '20')]:
            self.assertEqual(args[args.index(key) + 1], value)
        self.assertNotIn(PROMPT['prompt'], args)

    def test_worker_verifies_container_and_frame_count(self):
        worker = Worker(Mock(), 1, 'private')
        cancel = Mock()
        cancel.is_set.return_value = cancel.wait.return_value = False
        payload = video_payload(*normalize_request(PROMPT))
        for video, count in [(WEBM, 33), (WEBM, 32), (b'error', 33)]:
            worker.request = Mock(side_effect=[{'output_formats_by_mode': {'vid_gen': ['webm']}},
                {'id': 'example'}, {'status': 'completed', 'progress': {}, 'result': {
                    'b64_json': base64.b64encode(video).decode(), 'frame_count': count, 'fps': 16}}])
            if video == WEBM and count == 33:
                self.assertEqual(worker.generate(payload, Mock(), cancel), WEBM)
            else:
                with self.assertRaises(ValueError):
                    worker.generate(payload, Mock(), cancel)


class VideoQueueTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.backend = Mock()
        self.backend.inspect.return_value = {'ready': True}
        self.control = console.Controller(console.ROOT, tmp.name, 0, video_backend=self.backend)
        self.queue = self.control.video
        self.addCleanup(self.control.close)

    def test_exclusive_and_queued_cancellation(self):
        started = threading.Event()
        def generate(options, image):
            started.set()
            self.queue.cancelled.wait(4)
        self.queue._generate = generate
        one = self.queue.submit(dict(PROMPT, exclusive=True))
        self.assertTrue(started.wait(2))
        two = self.queue.submit(PROMPT)
        with self.assertRaises(ValueError):
            self.queue.ensure_llm_allowed()
        with self.assertRaises(ValueError):
            self.queue.delete(one['id'])
        self.assertEqual(self.queue.cancel(two['id'])['status'], 'cancelled')
        self.assertEqual(self.queue.cancel(one['id'])['status'], 'cancelling')
        self.queue.close()
        self.assertEqual(self.queue.snapshot(one['id'])['status'], 'cancelled')
        self.assertFalse(list(self.queue.directory.glob('*.webm')))
        self.queue.ensure_llm_allowed()

    def test_missing_component_and_running_language_service(self):
        self.backend.inspect.return_value = {'ready': False}
        with self.assertRaises(ValueError):
            self.queue.submit(PROMPT)
        self.backend.inspect.return_value = {'ready': True}
        with patch.object(self.control, 'status', return_value={'state': 'starting'}), self.assertRaises(ValueError):
            self.queue.submit(dict(PROMPT, exclusive=True))
        self.assertFalse(self.queue.snapshot()['data'])

    def test_prompt_failure_exposes_gpu_oom_without_leaking_log(self):
        def failed_worker(*_):
            with (self.queue.directory / 'video.log').open('ab') as log:
                log.write(b'private log line\n[E] ggml: cudaMalloc failed: out of memory\n')
            raise RuntimeError('prompt encoding failed')

        with patch('console_video.launch') as launch:
            launch.return_value.__enter__.return_value.generate.side_effect = failed_worker
            with self.queue.lock:
                job_id = self.queue.submit(PROMPT)['id']
                thread = self.queue.thread
            thread.join(3)
        record = self.queue.snapshot(job_id)
        self.assertEqual(record['status'], 'failed')
        self.assertEqual(record['error_code'], 'insufficient_vram')
        self.assertNotIn('private log line', str(record))

    def test_failure_does_not_block_following_job_or_persist_image(self):
        self.queue._generate = Mock(side_effect=[RuntimeError('worker failed'), WEBM])
        with self.queue.lock:
            first = self.queue.submit(PROMPT)['id']
            second = self.queue.submit(dict(PROMPT, init_image=IMAGE))['id']
            thread = self.queue.thread
        thread.join(3)
        self.assertEqual(self.queue.snapshot(first)['status'], 'failed')
        self.assertEqual(self.queue.snapshot(second)['mode'], 'i2v')
        self.assertNotIn(IMAGE, json.dumps(self.queue.snapshot()))
        restored = console.VideoQueue(self.control, console.private_log)
        self.assertEqual([row['id'] for row in restored.snapshot()['data']], [second])
        with restored.content(second) as video:
            self.assertEqual(video.read(), WEBM)
        restored.delete(second)
        self.assertIsNone(restored.content(second))
        self.assertFalse(list(self.queue.directory.glob('video_*')))

    def test_http_token_history_and_content(self):
        self.queue._generate = Mock(return_value=WEBM)
        server = console.Server(('127.0.0.1', 0), console.Handler)
        self.addCleanup(server.server_close)
        server.control = self.control
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        def request(method, path, token=True):
            conn = http.client.HTTPConnection('127.0.0.1', server.server_port, timeout=5)
            headers = {'Content-Type': 'application/json'}
            if token:
                headers['X-KVMem-Token'] = self.control.token
            try:
                conn.request(method, path, json.dumps(PROMPT) if method == 'POST' else None, headers)
                result = conn.getresponse()
                return result.status, result.read()
            finally:
                conn.close()
        self.assertEqual(request('POST', '/v1/videos', False)[0], 403)
        code, data = request('POST', '/v1/videos')
        self.assertEqual(code, 202)
        path = '/v1/videos/' + json.loads(data)['id']
        thread = self.queue.thread
        if thread:
            thread.join(2)
        self.assertEqual(request('GET', path + '/content'), (200, WEBM))
        self.assertEqual(request('GET', path + '/../content')[0], 404)
        self.assertEqual(request('POST', path + '/cancel', False)[0], 403)
        self.assertEqual(request('DELETE', path, False)[0], 403)
        self.assertEqual(request('DELETE', path)[0], 200)
        self.assertEqual(request('GET', path)[0], 404)
