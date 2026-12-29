import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend import diagnostics
from backend.identity.target_manager import TargetManager
from backend.main import app
from backend.metrics import Metrics
from backend.playback import PlaybackController


class MetricTests(unittest.TestCase):
    def setUp(self):
        self.t = 0
        self.m = Metrics(lambda: self.t)
        self.ids = ['CAM_01', 'CAM_02']
        self.m.begin('first', 'live', self.ids)

    def test_window_percentiles_rates_and_reconnect_gap(self):
        m = self.m
        m.frame('CAM_01', 500, 100, None)
        m.start({})
        for i in range(1, 21):
            self.t = i / 10
            m.input('CAM_01', 2)
            m.batch(1, i)
            m.frame('CAM_01', i, 1, 2 if i % 5 == 0 else None)
        self.t = 10
        m.drop('CAM_02')
        m.reconnect('CAM_01')
        m.input('CAM_01')
        m.hardware({'cpu_pct': 22., 'gpu_pct': None})
        m.hardware({'cpu_pct': 44.})
        m.stop()
        result = m.report['metrics']
        self.assertEqual(result['ai_fps'], 2)
        self.assertEqual(result['latency_ms'], dict(p50=10, p95=19, samples=20))
        c = result['cameras']['CAM_01']
        self.assertEqual((c['reconnects'], c['jitter_ms'], c['reid_ms']['samples']), (1, 0., 4))
        self.assertEqual(result['cameras']['CAM_02']['dropped'], 1)
        self.assertEqual(m.report['hardware'], {'cpu_pct':dict(peak=44., mean=33., samples=2)})
        session = m.snapshot('live', self.ids)
        self.assertEqual((session['frames'], session['ai_fps']), (21, 0))
        self.assertEqual(m.snapshot('recorded', self.ids)['frames'], 0)

    def test_auto_finish_and_reset(self):
        self.m.start({})
        self.m.batch(2, None)
        self.t += 2
        self.m.end()
        self.assertEqual(self.m.report['end_reason'], 'tracking_ended')
        self.m.begin('second', 'recorded', self.ids)
        self.assertEqual(self.m.status()['mode'], 'live')
        self.m.reset()
        self.assertIsNone(self.m.report)
        self.m.input('CAM_01', 2)
        self.m.frame('CAM_01', 3, 1, None)
        self.assertEqual(self.m.snapshot('recorded', self.ids)['frames'], 1)


class DiagnosticsHTTPTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app, base_url='http://127.0.0.1:8000', client=('127.0.0.1', 1234))
        self.engine = PlaybackController(TargetManager())
        self.enterContext(patch.object(diagnostics, 'playback', self.engine))
        self.url = '/api/diagnostics'

    def post(self, action):
        return self.client.post(self.url + '/' + action, json={}).status_code

    def test_control_and_export(self):
        self.assertEqual(self.post('start'), 409)
        self.engine.camera_ids = ('CAM_01',)
        self.engine.cameras = {'CAM_01': dict(width=640, height=480, image_base64='secret-frame')}
        self.engine.metrics.begin('secret-run-id', 'recorded', self.engine.camera_ids)
        self.engine.state = 'running'
        self.engine.pause_flag.set()
        self.assertEqual(self.post('start'), 409)
        self.engine.pause_flag.clear()
        self.assertEqual(self.post('start'), 200)
        self.assertEqual(self.post('start'), 409)
        self.assertEqual(self.post('reset'), 409)
        self.engine.metrics.frame('CAM_01', 12, 4, None)
        self.assertEqual(self.post('stop'), 200)
        result = self.client.get(self.url+'/report')
        self.assertIn('attachment', result.headers['content-disposition'])
        self.assertEqual(result.json()['metrics']['frames'], 1)
        self.assertNotIn('secret-', result.text)
        self.assertNotIn('floor_vertices', result.text)
        self.assertEqual(self.post('reset'), 200)
        self.assertEqual(self.engine.state, 'running')
        self.assertEqual(self.client.get(self.url+'/report').status_code, 404)

    def test_isolation_and_origin(self):
        self.assertEqual(self.client.post(self.url+'/reset', json={},
                         headers={'Origin':'https://outside.example'}).status_code, 403)
        self.assertEqual(self.client.get(self.url, headers={'Host':'other.local'}).status_code, 403)
        data = self.client.get(self.url+'?mode=live&count=3').json()
        self.assertFalse(data['calibration']['loaded'])
        self.assertEqual(len(data['calibration']['cameras']), 3)
        self.assertIsNone(data['metrics']['latency_ms']['p95'])
        self.assertEqual(self.client.get(self.url+'?count=0').status_code, 422)
