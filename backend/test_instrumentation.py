import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import cv2

from backend.identity.target_manager import TargetManager
from backend.live_source import LiveSource, _timed_decode
from backend.playback import PlaybackController
from backend.test_live_engine import Source, packet
from backend.test_playback_pipeline import FakeExtractor, FakeTracker, fake_frames


class Detector(FakeTracker):
    def detect(self, images):
        return images

    def update_detection(self, image, detection):
        return self.track(image)


class InstrumentationTests(unittest.TestCase):
    def setUp(self):
        self.engine = PlaybackController(TargetManager(), lambda *args: Detector(), FakeExtractor)
        self.engine.metrics = self.metrics = Mock()

    def finish(self, state='finished'):
        self.engine.thread.join(20)
        self.assertEqual(self.engine.state, state, self.engine.error)
        self.metrics.end.assert_called_once_with()

    def test_live_batch_count_and_per_frame_latency(self):
        class Simulated(LiveSource):
            def batches(self, stop):
                yield [packet('CAM_01', .1), packet('CAM_02', .2)]

        source = Simulated({'CAM_01': '', 'CAM_02': ''})
        source.now = lambda: .25
        run = self.engine.start_live(tuple(source.urls), source, 'cpu')
        self.finish()
        self.metrics.begin.assert_called_once_with(run, 'live', tuple(source.urls))
        self.metrics.batch.assert_called_once()
        size, detection = self.metrics.batch.call_args.args
        self.assertEqual(size, 2)
        self.assertGreaterEqual(detection, 0)
        self.assertEqual(self.metrics.frame.call_count, 2)
        for call, expected in zip(self.metrics.frame.call_args_list, [150, 50]):
            camera, latency, tracking, reid = call.args
            self.assertAlmostEqual(latency, expected)
            self.assertGreaterEqual(tracking, 0)
            self.assertGreaterEqual(reid, 0)

    def test_error_finalizes_metrics(self):
        run = self.engine.start_live(['CAM_01'], Source([[packet('unknown', .1)]]), 'cpu')
        self.finish('error')
        self.metrics.begin.assert_called_once_with(run, 'live', ('CAM_01',))
        self.metrics.frame.assert_not_called()

    def test_recorded_stride_is_not_dropped_input(self):
        def frames(path):
            image = next(fake_frames(path))[2]
            for i in range(3):
                yield i, i / 100, image
        self.engine.frame_factory = frames
        run = self.engine.start({'CAM_01': __file__}, frame_stride=2)
        self.finish()
        self.metrics.begin.assert_called_once_with(run, 'recorded', ('CAM_01',))
        self.assertEqual(self.metrics.input.call_count, 3)
        self.assertEqual(self.metrics.frame.call_count, 2)
        self.metrics.batch.assert_called_with(1, None)
        self.metrics.drop.assert_not_called()

    def test_input_drops_and_stream_epochs(self):
        source = LiveSource({'cam': ''})
        source.metrics = self.metrics
        image = next(fake_frames(None))[2]
        source._offer('cam', image, 0, True, 3.5)
        self.metrics.input.assert_called_once_with('cam', 3.5)
        source._offer('cam', image, .05, False)
        source._ready(source.now() + 1)
        source._offer('cam', image, 0, True)
        self.assertEqual(self.metrics.input.call_count, 3)
        self.assertEqual(self.metrics.drop.call_count, 2)
        self.metrics.reconnect.assert_called_once_with('cam')

    def test_decoder_flushes_frames_and_reports_nonnegative_times(self):
        import av
        with tempfile.TemporaryDirectory() as root:
            path = str(Path(root) / 'input.mp4')
            writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'), 10, (160, 200))
            for _ in range(5):
                writer.write(next(fake_frames(None))[2])
            writer.release()
            # nobuffer can consume the first packet while probing the input.
            with av.open(path, options={"rtsp_transport": "tcp", "fflags": "nobuffer"}) as stream:
                expected = [f.time for f in stream.decode(stream.streams.video[0])]
            decoded = list(_timed_decode(path))
            self.assertTrue(expected)
            self.assertEqual([pts for pts, _, _ in decoded], expected)
            self.assertTrue(all(ms >= 0 for _, _, ms in decoded))
