import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import cv2
import numpy as np
from fastapi.testclient import TestClient
from backend.main import app
from backend.playback_api import playback
from backend.test_playback_pipeline import FakeTracker,FakeExtractor


class PlaybackHTTPTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec('av'),'PyAV is required')
    def test_start_select_clear_with_five_synthetic_videos(self):
        with tempfile.TemporaryDirectory() as directory:
            paths=[]
            for i in range(1,6):
                path=Path(directory)/f'{i}.mp4'; paths.append(path)
                writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),10,(160,200))
                self.assertTrue(writer.isOpened())
                rng=np.random.default_rng(i)
                for _ in range(3): writer.write(rng.integers(0,256,(200,160,3),dtype=np.uint8))
                writer.release()
            client=TestClient(app)
            with patch('backend.playback_api.VIDEO_DIR',Path(directory)), \
                 patch.object(playback,'tracker_factory',lambda *args:FakeTracker()), \
                 patch.object(playback,'extractor_factory',FakeExtractor):
                response=client.post('/api/playback/start',json={'files':[p.name for p in paths], 'device':'cpu'})
                self.assertEqual(response.status_code,200,response.text)
                playback.thread.join(20)
                state=client.get('/api/playback').json()
                self.assertEqual(state['state'],'finished',state['error'])
                self.assertEqual(len(state['cameras']),5)
                track=state['cameras']['CAM_01']['tracks'][0]
                self.assertTrue(track['reference_available'])
                selection=client.post('/api/target/select',json={key:track[key] for key in ('observation_id','frame_id','source_time_s')})
                self.assertEqual(selection.status_code,200,selection.text)
                self.assertTrue(selection.json()['global_track_id'].startswith('G'))
                self.assertFalse(selection.json()['cross_camera_auto_confirmation'])
                self.assertIsNone(client.get('/api/playback').json()['position'])
                self.assertIsNone(client.delete('/api/target').json()['global_track_id'])
