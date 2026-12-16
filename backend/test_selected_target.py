import unittest
from backend.identity.fusion import Position, PositionFilter, fuse_positions
from backend.identity.gating import reachable
from backend.identity.scoring import normalize_embedding, select_candidate
from backend.identity.target_manager import Evidence, TargetManager


def evidence(obs='1', camera='C1', frame=1, time=1.0, segment=0, stream='s1', embedding=None, quality=.9):
    return Evidence(obs,'run',stream,camera,1,segment,frame,time,(10,10,20,30),
                    embedding if embedding is not None else [1.0]+[0.0]*511,quality)


class SelectedTargetTests(unittest.TestCase):
    def test_select_deduplicate_and_clear_gallery(self):
        m=TargetManager(); e=evidence(); self.assertTrue(m.record(e)); self.assertFalse(m.record(e))
        snapshot=m.select('1',1,1.0); self.assertEqual(snapshot['reference_count'],1)
        self.assertFalse(snapshot['automatic_gallery_updates']); self.assertFalse(snapshot['gallery_ready'])
        m.clear(); self.assertEqual(m.snapshot()['reference_count'],0)

    def test_reject_stale_bad_and_cross_run_references(self):
        m=TargetManager(); m.record(evidence()); m.record(evidence('2',frame=2,time=2))
        with self.assertRaises(ValueError): m.select('1',1,1)
        m.select('2',2,2)
        m.record(evidence('3',camera='C2',frame=2,time=2))
        with self.assertRaises(ValueError): m.add_verified_reference('3')
        self.assertFalse(m.candidate_score('3')['confirmed'])
        m.invalidate_camera('C1'); self.assertEqual(m.snapshot()['identity_status'],'LOST')

    def test_embedding_and_margin(self):
        for bad in ([0]*512, [float('nan')]*512, [1,2]):
            with self.assertRaises(ValueError): normalize_embedding(bad)
        self.assertIsNone(select_candidate({'a':.9,'b':.87}))
        self.assertEqual(select_candidate({'a':.9,'b':.7})[0],'a')
        self.assertIsNone(reachable(None,(1,1),1,1))
        self.assertFalse(reachable((0,0),(10,0),1,1))

    def test_appearance_discontinuity_invalidates_membership_without_gallery_update(self):
        m=TargetManager(); m.record(evidence()); m.select('1',1,1)
        wrong=[0.0,1.0]+[0.0]*510
        m.record(evidence('wrong',frame=2,time=2,embedding=wrong))
        self.assertEqual(m.snapshot()['identity_status'],'RE_IDENTIFYING')
        self.assertEqual(m.snapshot()['memberships'],[])
        self.assertEqual(m.snapshot()['reference_count'],1)

    def test_replay_seek_requires_new_stream_session(self):
        m=TargetManager(); m.record(evidence('later',frame=5,time=5))
        with self.assertRaises(ValueError): m.record(evidence('earlier',frame=1,time=1))
        self.assertTrue(m.record(evidence('new-stream',frame=1,time=1,stream='s2')))

    def test_fusion_and_gaps(self):
        data=[Position('C1',0,0,1,.1),Position('C2',.2,0,1.01,.1),Position('C3',10,0,1.01,.1)]
        result=fuse_positions(data); self.assertAlmostEqual(result['x'],.1)
        self.assertEqual(result['excluded_camera_ids'],['C3'])
        self.assertIsNone(fuse_positions([Position('C1',0,0,1,.1,False)]))
        filt=PositionFilter(max_gap_s=3); self.assertTrue(filt.update(0,0,1,.1)[1])
        self.assertFalse(filt.update(1,0,2,.1)[1]); self.assertTrue(filt.update(5,0,6,.1)[1])
        with self.assertRaises(ValueError): filt.update(5,0,5,.1)


if __name__=='__main__': unittest.main()
