import unittest
from backend.identity.target_manager import TargetManager
from backend.test_selected_target import evidence


class RecoveryStateTests(unittest.TestCase):
    def test_last_reliable_evidence_survives_membership_invalidation(self):
        manager=TargetManager(); first=evidence()
        manager.record(first); target=manager.select('1',1,1)['global_track_id']
        manager.invalidate_camera('C1')
        self.assertEqual(manager.snapshot()['identity_status'],'LOST')
        self.assertEqual(manager.last_reliable_by_camera['C1'],first)
        self.assertEqual(manager.snapshot()['global_track_id'],target)
        manager.clear()
        self.assertEqual(manager.last_reliable_by_camera,{})
