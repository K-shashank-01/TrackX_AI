import unittest
from types import SimpleNamespace

from backend.identity.target_manager import TargetManager
from backend.playback import PlaybackController
from backend.test_playback_pipeline import FakeExtractor, FakeTracker, fake_frames


def packet(camera, stamp, sequence=1, epoch=0):
    image = next(fake_frames(None))[2]
    return SimpleNamespace(camera=camera, timestamp=stamp, sequence=sequence,
                           epoch=epoch, image=image)


class Source:
    closed = False

    def __init__(self, batches):
        self.rows = batches

    def batches(self, stop):
        return iter(self.rows)

    def close(self):
        self.closed = True


class LiveEngineTests(unittest.TestCase):
    def setUp(self):
        self.batches = []
        self.resets = []
        batches, resets = self.batches, self.resets

        class Tracker(FakeTracker):
            def __init__(self, camera, *args):
                self.camera = camera

            def detect(self, images):
                batches.append(len(images))
                return images

            def update_detection(self, image, result):
                if result is not image:
                    raise ValueError('wrong detection assignment')
                return self.track(image)

            def reset(self):
                resets.append(self.camera)

        self.controller = PlaybackController(TargetManager(), Tracker, FakeExtractor)

    def run_batches(self, rows, expected='finished'):
        source = Source(rows)
        run = self.controller.start_live(['CAM_01', 'CAM_02', 'CAM_03'], source, 'cpu')
        self.controller.thread.join(20)
        state = self.controller.snapshot()
        self.assertEqual(state['state'], expected, state['error'])
        self.assertEqual(state['run_id'], run)
        self.assertTrue(source.closed)
        return state

    def test_unequal_arrivals_share_detector_without_faking_synchrony(self):
        times = {'CAM_01': 9.021, 'CAM_02': 9.004, 'CAM_03': 9.050}
        state = self.run_batches([[packet(c, t) for c, t in times.items()]])
        self.assertEqual(self.batches, [3])
        self.assertEqual(state['mode'], 'live')
        self.assertFalse(self.controller.time_verified)
        self.assertFalse(self.controller.live_calibration.snapshot()['loaded'])
        for camera, stamp in times.items():
            self.assertEqual(state['cameras'][camera]['tracks'][0]['source_time_s'], stamp)

    def test_epoch_retires_old_selection_without_losing_reference(self):
        target = self.controller.target
        old = []

        def rows():
            yield [packet('CAM_01', 0), packet('CAM_02', .02)]
            track = self.controller.snapshot()['cameras']['CAM_01']['tracks'][0]
            old.append(track['observation_id'])
            target.select(old[0], 1, 0)
            yield [packet('CAM_01', .1, epoch=1)]

        state = self.run_batches(rows())
        self.assertEqual(self.resets, ['CAM_01'])
        self.assertNotIn(old[0], target.observations)
        self.assertEqual(state['target']['memberships'], [])
        self.assertEqual(state['target']['reference_count'], 1)
        self.assertEqual(state['cameras']['CAM_01']['stream_epoch'], 1)

    def test_duplicate_camera_fails_and_closes(self):
        frame = packet('CAM_01', 0)
        state = self.run_batches([[frame, frame]], 'error')
        self.assertIn('one frame', state['error'])

    def test_stall_does_not_silently_reuse_an_id(self):
        target = self.controller.target

        def rows():
            yield [packet('CAM_01', 0)]
            track = self.controller.snapshot()['cameras']['CAM_01']['tracks'][0]
            target.select(track['observation_id'], 1, 0)
            yield [packet('CAM_01', 2, sequence=8)]

        state = self.run_batches(rows())
        self.assertEqual(state['target']['memberships'], [])
        self.assertEqual(state['target']['reference_count'], 1)

    def test_skipped_sequence_numbers_do_not_starve_reid(self):
        target = self.controller.target

        def rows():
            yield [packet('CAM_01', 0)]
            track = self.controller.snapshot()['cameras']['CAM_01']['tracks'][0]
            target.select(track['observation_id'], 1, 0)
            for index in range(1, 6):
                yield [packet('CAM_01', index / 10, sequence=5*index + 1)]

        state = self.run_batches(rows())
        track = state['cameras']['CAM_01']['tracks'][0]
        self.assertEqual(track['frame_id'], 26)
        self.assertTrue(track['reference_available'])
