"""Synthetic local selections only. Never open a native file picker in tests."""
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend import playback_api as api


class RecordingChooserTests(unittest.TestCase):
    def setUp(self):
        app = FastAPI()
        app.include_router(api.router)
        self.client = TestClient(app, base_url='http://127.0.0.1:8000',
                                 client=('127.0.0.1', 5000),
                                 headers={'Origin':'http://127.0.0.1:5173'})
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.folder = self.root / 'configured'
        self.folder.mkdir()
        self.enterContext(patch.object(api, 'VIDEO_DIR', self.folder))
        self.enterContext(patch.dict(api._selections, clear=True))
        self.dialog = self.enterContext(patch.object(api.subprocess, 'run'))
        self.start = self.enterContext(patch.object(api.playback, 'start', return_value='run'))

    def choose(self, paths, multiple=True):
        self.dialog.return_value.stdout = json.dumps(list(map(str, paths))).encode()
        return self.client.post('/api/playback/choose', json={'multiple':multiple})

    def play(self, files, tokens):
        return self.client.post('/api/playback/start', json={'files':files, 'tokens':tokens})

    def test_mixed_manual_and_selected_files_in_camera_order(self):
        selected = [self.root/'test.DAV', self.root/'camera 2.mp4']
        manual = self.folder/'test.DAV'
        for path in [*selected, manual]:
            path.touch()
        response = self.choose(selected)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.headers['cache-control'], 'no-store')
        self.assertNotIn(str(self.root), str(response.json()))
        files = response.json()['files']
        self.assertEqual([item['name'] for item in files], [path.name for path in selected])
        tokens = [item['token'] for item in files]
        result = self.play([selected[0].name, manual.name, selected[1].name],
                           [tokens[0], None, tokens[1]])
        self.assertEqual(result.status_code, 200, result.text)
        self.assertEqual(self.start.call_args.args[0],
                         {'CAM_01':selected[0], 'CAM_02':manual, 'CAM_03':selected[1]})

    def test_reject_forged_mismatched_duplicate_and_stale_selections(self):
        path = self.root/'single.dav'
        path.touch()
        token = self.choose([path], multiple=False).json()['files'][0]['token']
        self.assertEqual(self.dialog.call_args.args[0][-1], 'one')
        for files, tokens in [([path.name], []), ([path.name], ['fake']),
                              (['other.mp4'], [token]), ([str(path)], [token]),
                              ([path.name]*2, [token]*2)]:
            self.assertEqual(self.play(files, tokens).status_code, 422)
        path.rename(self.root/'old.dav')
        path.touch()
        self.assertEqual(self.play([path.name], [token]).status_code, 422)
        self.start.assert_not_called()

    def test_cancel_timeout_busy_and_unsupported_selection(self):
        with api._dialog_lock:
            self.assertEqual(self.choose([]).status_code, 409)
        self.dialog.assert_not_called()
        self.dialog.side_effect = subprocess.TimeoutExpired('picker', 300)
        self.assertEqual(self.choose([]).status_code, 408)
        self.dialog.side_effect = None
        self.assertEqual(self.choose([]).json(), {'files':[]})
        path = self.root/'not-video.txt'
        path.touch()
        self.assertEqual(self.choose([path]).status_code, 422)
        self.assertFalse(api._selections)

    def test_block_foreign_origin_host_and_client(self):
        for headers in [{'Origin':'https://outside.example'}, {'Host':'outside.example:8000'}]:
            result = self.client.post('/api/playback/choose', json={}, headers=headers)
            self.assertEqual(result.status_code, 403)
        remote = TestClient(self.client.app, base_url='http://127.0.0.1:8000')
        self.assertEqual(remote.post('/api/playback/choose', json={}).status_code, 403)
        self.dialog.assert_not_called()
