"""Model-free checks for Wan requests, worker isolation and the console video queue."""
import base64
import http.client
import importlib.util
import json
from pathlib import Path
import sys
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
    def test_postprocessing_is_optional_and_never_forwarded_to_wan(self):
        options, _ = normalize_request(PROMPT)
        self.assertFalse(options['audio'] or options['interpolate'])
        self.assertEqual(options['audio_steps'], 25)
        for frames, fps in [(5, 60), (121, 1)]:
            data = dict(PROMPT, interpolate=True, num_frames=frames, fps=fps)
            normalize_request(data)
            with self.assertRaisesRegex(ValueError, 'MMAudio'):
                normalize_request(dict(data, audio=True))
        for invalid in [dict(audio=1), dict(interpolate='true'), dict(audio_steps=0),
                        dict(audio_steps=101), dict(audio_prompt='a\0b'), dict(audio_prompt=None)]:
            with self.subTest(invalid), self.assertRaises(ValueError):
                normalize_request({**PROMPT, **invalid})
        enhanced = dict(options, audio=True, audio_prompt='waves', interpolate=True)
        self.assertEqual(video_payload(options, None), video_payload(enhanced, None))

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
        self.backend.device = 'ROCm0'
        self.backend.inspect.return_value = {'ready': True}
        self.control = console.Controller(console.ROOT, tmp.name, 0, video_backend=self.backend,
                                          video_post_dir=Path(tmp.name) / 'post')
        self.queue = self.control.video
        self.addCleanup(self.control.close)

    def finish(self, options, source_id=None):
        with self.queue.lock:
            job = self.queue.submit(options, source_id)
            thread = self.queue.thread
        thread.join(4)
        self.assertFalse(thread.is_alive())
        return self.queue.snapshot(job['id'])

    @unittest.skipUnless(sys.platform == 'linux', 'Linux postprocessor')
    def test_optional_files_and_cache_preferences(self):
        self.assertEqual(self.queue.config()['post']['idle_seconds'], 120)
        with self.assertRaisesRegex(ValueError, 'component'):
            self.queue.submit(dict(PROMPT, audio=True))
        for data in [None, {}, {'idle_seconds': True}, {'idle_seconds': 1.5}, {'idle_seconds': -1},
                     {'idle_seconds': 86401}, {'release': 1}, {'release': True, 'command': 'bad'}]:
            with self.subTest(data), self.assertRaises(ValueError):
                self.queue.configure(data)
        self.queue.configure({'idle_seconds': 0})
        restored = console.VideoQueue(self.control, console.private_log, self.backend)
        self.assertEqual(restored.config()['post']['idle_seconds'], 0)
        self.queue._generate = Mock(return_value=WEBM)
        self.assertEqual(self.finish(PROMPT)['format'], 'webm')

    @unittest.skipUnless(sys.platform == 'linux', 'Linux postprocessor')
    def test_failed_post_preserves_original_and_retry_survives_source_deletion(self):
        from launcher.diffusion import VideoMemoryError
        self.queue._generate = Mock(return_value=WEBM)
        self.queue.post.check = Mock()
        self.queue.post.run = Mock(side_effect=VideoMemoryError('HIP OOM'))
        first = self.finish(dict(PROMPT, audio=True, init_image=IMAGE))
        self.assertEqual(first['error_code'], 'insufficient_vram')
        self.assertIsNone(self.queue.content(first['id']))
        with self.queue.content(first['id'], original=True) as stream:
            self.assertEqual(stream.read(), WEBM)
        for invalid in [{'prompt': 'other'}, {'source': '/tmp/test'}, {'audio': False}]:
            with self.assertRaises(ValueError):
                self.queue.submit(invalid, first['id'])

        def process(path, options, progress, cancelled):
            self.assertFalse(options['audio'])
            self.assertEqual(path.read_bytes(), WEBM)
            with self.assertRaisesRegex(ValueError, 'in use'):
                self.queue.delete(first['id'])
            path.with_suffix('.mp4').write_bytes(b'mp4')
            return dict(fps=32, frames=66, samples=0)

        self.backend.inspect.return_value = {'ready': False}
        self.queue.post.run.side_effect = process
        retry = self.finish({'interpolate': True}, first['id'])
        self.assertEqual(retry['mode'], 'i2v')
        self.queue._generate.assert_called_once()
        restored = console.VideoQueue(self.control, console.private_log, self.backend)
        restored.delete(first['id'])
        with restored.content(retry['id']) as stream:
            self.assertEqual(stream.read(), b'mp4')
        with restored.content(retry['id'], original=True) as stream:
            self.assertEqual(stream.read(), WEBM)
        restored.delete(retry['id'])
        self.assertFalse(list(restored.directory.glob('video_*')))

    @unittest.skipUnless(sys.platform == 'linux', 'Linux postprocessor')
    def test_cache_deadline_changes_do_not_interrupt_active_work(self):
        post = self.queue.post
        worker = Mock()
        worker.poll.return_value = None
        post.process = worker
        post.busy = True
        post.configure({'idle_seconds': 1})
        self.assertIsNone(post.timer)
        with self.assertRaisesRegex(ValueError, 'running'):
            post.configure({'release': True})
        worker.close.assert_not_called()
        post.busy = False
        with patch('launcher.video_post.time.monotonic', return_value=100):
            post.last_used = 98
            post.configure({'idle_seconds': 60})
            self.assertEqual(post.inspect()['remaining_seconds'], 58)
            post.configure({'idle_seconds': 1})
            self.assertEqual(post.inspect()['state'], 'stopped')
        worker.close.assert_called_once()

    @unittest.skipUnless(sys.platform == 'linux', 'Linux postprocessor')
    def test_automatic_reserve_only_applies_to_cached_automatic_placement(self):
        post = self.queue.post
        automatic, _ = normalize_request(PROMPT)
        self.assertEqual(post.wan_options(automatic)['max_vram'], 0)
        post.process = Mock()
        post.channel = Mock()
        post.channel.recv.return_value = json.dumps(dict(free=15 * 2**30)).encode()
        self.assertEqual(post.wan_options(automatic)['max_vram'], -3)
        self.assertEqual(automatic['max_vram'], 0)
        self.assertEqual(post.wan_options(dict(automatic, offload='cpu'))['max_vram'], 0)
        self.assertEqual(post.wan_options(dict(automatic, max_vram=12))['max_vram'], 12)
        post.channel.recv.return_value = json.dumps(dict(free=14 * 2**30)).encode()
        self.assertEqual(post.wan_options(automatic)['max_vram'], 0)
        self.assertIsNone(post.process)

    @unittest.skipUnless(sys.platform == 'linux', 'Linux postprocessor')
    def test_wan_oom_retries_once_only_when_reclaiming_a_cache(self):
        from launcher.diffusion import VideoMemoryError
        self.queue.post.wan_options = Mock(side_effect=lambda options: dict(options, max_vram=-3))
        self.queue.post.release_idle = Mock(return_value=True)
        self.queue._generate = Mock(side_effect=[VideoMemoryError('oom'), WEBM])
        result = self.finish(PROMPT)
        self.assertEqual(result['status'], 'completed')
        self.assertEqual(self.queue._generate.call_count, 2)
        self.queue.post.release_idle.assert_called_once()
        first, retry = self.queue._generate.call_args_list
        self.assertEqual(first.args[0]['max_vram'], -3)
        self.assertEqual(retry.args[0], result['options'])
        self.assertEqual(result['options']['max_vram'], 0)
        self.assertEqual(first.args[0]['seed'], retry.args[0]['seed'])

    @unittest.skipUnless(sys.platform == 'linux', 'Linux postprocessor')
    def test_cache_reuse_budget_and_shutdown_with_real_supervisor(self):
        post = self.queue.post
        self.queue.directory.mkdir()
        post.root.mkdir()
        post.python = Path(sys.executable)
        post.script = post.root / 'fake.py'
        post.script.write_text('''import json, socket
from pathlib import Path
channel = socket.socket(fileno=0)
while packet := channel.recv(131072):
    data = json.loads(packet)
    if data.get('memory'):
        reply = dict(free=10 * 2**30)
    else:
        Path(data['source']).with_suffix('.mp4').write_bytes(b'fake')
        reply = dict(result=dict(fps=32, frames=66, samples=0), audio_loaded=False, rife_loaded=True)
    channel.sendall(json.dumps(reply).encode())
''')
        post.check = Mock()
        self.queue._generate = Mock(return_value=WEBM)
        first = self.finish(dict(PROMPT, interpolate=True))
        self.assertFalse(first['post']['reused'])
        worker = post.process
        self.assertEqual(post.inspect()['loaded'], ['RIFE'])
        second = self.finish(dict(PROMPT, max_vram=8, interpolate=True))
        self.assertTrue(second['post']['reused'])
        self.assertIs(post.process, worker)
        self.finish(dict(PROMPT, max_vram=12))
        self.assertIsNotNone(worker.poll())
        self.assertEqual(post.inspect()['state'], 'stopped')
        self.finish({'interpolate': True}, first['id'])
        worker = post.process
        post.configure({'idle_seconds': 0})
        self.assertIsNotNone(worker.poll())
        self.assertEqual(post.inspect()['state'], 'stopped')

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
        def request(method, path, token=True, byte_range=None):
            conn = http.client.HTTPConnection('127.0.0.1', server.server_port, timeout=5)
            headers = {'Content-Type': 'application/json'}
            if token:
                headers['X-KVMem-Token'] = self.control.token
            if byte_range:
                headers['Range'] = byte_range
            try:
                conn.request(method, path, json.dumps(PROMPT) if method == 'POST' else None, headers)
                result = conn.getresponse()
                return result.status, result.read()
            finally:
                conn.close()
        self.assertEqual(request('POST', '/v1/videos', False)[0], 403)
        self.assertEqual(request('POST', '/api/video/config', False)[0], 403)
        code, data = request('POST', '/v1/videos')
        self.assertEqual(code, 202)
        path = '/v1/videos/' + json.loads(data)['id']
        thread = self.queue.thread
        if thread:
            thread.join(2)
        self.assertEqual(request('GET', path + '/content'), (200, WEBM))
        self.assertEqual(request('GET', path + '/original'), (200, WEBM))
        self.assertEqual(request('GET', path + '/content', byte_range='bytes=1-3'), (206, WEBM[1:4]))
        self.assertEqual(request('GET', path + '/original', byte_range='bytes=-2'), (206, WEBM[-2:]))
        self.assertEqual(request('GET', path + '/content', byte_range='bytes=100-'), (416, b''))
        self.assertEqual(request('POST', path + '/postprocess', False)[0], 403)
        self.assertEqual(request('GET', path + '/../content')[0], 404)
        self.assertEqual(request('POST', path + '/cancel', False)[0], 403)
        self.assertEqual(request('DELETE', path, False)[0], 403)
        self.assertEqual(request('DELETE', path)[0], 200)
        self.assertEqual(request('GET', path)[0], 404)
