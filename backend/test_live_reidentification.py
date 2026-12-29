import unittest

from ai_engine.local_tracker import Track
from backend.identity.association import Candidate, CandidateAssociator
from backend.identity.target_manager import TargetManager
from backend.playback import PlaybackController
from backend.test_calibration_export import export
from backend.test_live_engine import Source, packet
from backend.test_playback_pipeline import FakeExtractor
from backend.test_selected_target import evidence


def vector(score):
    return [score, (1-score**2)**.5] + [0.] * 510


class LiveReidentificationTests(unittest.TestCase):
    def setUp(self):
        self.target = TargetManager()
        self.target.record(evidence())
        self.target.select('1', 1, 1)
        self.target.record(evidence('side', 'C2', embedding=vector(.55)))

    def test_confirmed_angle_survives_without_training_other_cameras(self):
        target = self.target
        target.confirm_operator_match('side', 1, 1)
        target.record(evidence('again', 'C2', 2, 1.2, embedding=vector(.55)))
        self.assertIn('C2', target.members)
        self.assertEqual(len(target.original_references), 1)
        for other in [evidence(camera='C3'), evidence(camera='C2', stream='new')]:
            self.assertEqual(len(target.references_for(other.member)), 1)
        target.record(evidence('changed', 'C2', 3, 1.4, embedding=[0., 0., 1.] + [0.]*509))
        self.assertNotIn('C2', target.members)
        target.clear()
        self.assertFalse(target.operator_views)

    def test_stale_confirmation_after_id_switch(self):
        self.target.record(evidence('changed', 'C2', 2, 1.1, embedding=vector(1)))
        with self.assertRaisesRegex(ValueError, 'Appearance changed'):
            self.target.confirm_operator_match('side', 1, 1)

    def test_weaker_suggestion_must_repeat_and_never_confirms(self):
        matcher = CandidateAssociator()
        def check(t, scores):
            candidates = [Candidate((i,), vector(s), None, t, 1) for i, s in enumerate(scores)]
            return matcher.evaluate('C2', candidates, [vector(1)], live_search=True)
        for t in (0., .2, 2., 2.2):
            self.assertEqual(check(t, [.75])['status'], 'unresolved')
        result = check(2.4, [.75])
        self.assertEqual(result['status'], 'candidate')
        self.assertFalse(result['confirmed'])
        self.assertEqual(check(2.6, [.75, .74])['status'], 'unresolved')
        self.assertEqual(check(2.8, [.75])['status'], 'unresolved')

    def test_slow_feed_recovers_new_local_id_only_on_validated_camera(self):
        class Tracker:
            def __init__(self, *args):
                self.track_id = 3

            def track(self, frame):
                track = Track(self.track_id, (20, 20, 100, 180), .99)
                self.track_id = 8
                return [track]

        engine = PlaybackController(TargetManager(), Tracker, FakeExtractor)
        def rows():
            data = export()
            data['cameras'][0].update(
                frame_size=[160, 200], image_points=[[0,0],[160,0],[160,200],[0,200]],
                floor_points=[[0,0],[8,0],[8,10],[0,10]],
                H_image_to_meters=[[.05,0,0],[0,.05,0],[0,0,1]],
                validation_image_points=[[20,20],[50,50]],
                validation_floor_points=[[1,1],[2.5,2.5]])
            engine.live_calibration.load(data)
            yield [packet('CAM_01', 0)]
            track = engine.snapshot()['cameras']['CAM_01']['tracks'][0]
            engine.target.select(track['observation_id'], 1, 0)
            for i, t in enumerate((.55, .8, 1.05), 2):
                yield [packet(cam, t, i) for cam in ('CAM_01', 'CAM_02')]

        engine.start_live(('CAM_01', 'CAM_02'), Source(rows()), 'cpu')
        engine.thread.join(20)
        state = engine.snapshot()
        self.assertEqual(state['state'], 'finished', state['error'])
        self.assertEqual(engine.target.members.get('CAM_01', (None,)*4)[3], 8, state['cameras']['CAM_01']['shadow_match'])
        self.assertNotIn('CAM_02', engine.target.members)
        self.assertEqual(state['cameras']['CAM_02']['shadow_match']['status'], 'candidate')
