import unittest
from fastapi.testclient import TestClient
from backend.main import app


class TargetAPITests(unittest.TestCase):
    def setUp(self):
        self.client=TestClient(app)
        self.client.delete('/api/target')

    def tearDown(self):
        self.client.delete('/api/target')

    def test_selection_and_unconfirmed_candidate(self):
        base={'run_id':'run1','stream_session_id':'stream1','local_track_id':1,
              'frame_id':4,'source_time_s':1.0,'bbox_xyxy':[1,2,10,20],
              'appearance_embedding':[1.0]+[0.0]*511,'crop_quality':.9}
        first={**base,'observation_id':'a','camera_id':'CAM_01'}
        self.assertEqual(self.client.post('/api/target/observations',json=first).status_code,200)
        result=self.client.post('/api/target/select',json={'observation_id':'a','frame_id':4,'source_time_s':1.0})
        self.assertEqual(result.status_code,200)
        self.assertTrue(result.json()['global_track_id'].startswith('G'))
        self.assertNotIn('appearance_embedding',str(result.json()))
        second={**base,'observation_id':'b','camera_id':'CAM_02'}
        self.client.post('/api/target/observations',json=second)
        self.assertFalse(self.client.get('/api/target/candidate/b').json()['confirmed'])
        self.assertEqual(len(self.client.get('/api/target').json()['memberships']),1)

    def test_invalid_embedding_rejected(self):
        value={'observation_id':'a','run_id':'r','stream_session_id':'s','camera_id':'c',
               'local_track_id':1,'frame_id':1,'source_time_s':1,'bbox_xyxy':[1,2,10,20],
               'appearance_embedding':[1,2],'crop_quality':.9}
        self.assertEqual(self.client.post('/api/target/observations',json=value).status_code,422)

    def test_websocket_reconnect_receives_current_target(self):
        with self.client.websocket_connect('/ws/events') as socket:
            snapshot=socket.receive_json()
            self.assertEqual(snapshot['event_type'],'target_state')
            self.assertIsNone(snapshot['global_track_id'])

    def test_run_scoped_observation_never_assigns_distractor_global_id(self):
        value={'event_type':'observation','observation_id':'id1','run_id':'r',
               'stream_session_id':'s','camera_id':'CAM_01','local_track_id':1,
               'frame_id':1,'source_time_s':1,'bbox_xyxy':[1,2,10,20],
               'detector_confidence':.9,'appearance_embedding':[1.0]+[0.0]*511,'crop_quality':.9}
        result=self.client.post('/api/observations',json=value)
        self.assertEqual(result.status_code,200)
        self.assertIsNone(result.json()['global_track_id'])
        selection=self.client.post('/api/target/select',json={'observation_id':'id1','frame_id':1,'source_time_s':1})
        self.assertEqual(selection.status_code,200)
        value.update(observation_id='id2',frame_id=2,source_time_s=2)
        self.assertEqual(self.client.post('/api/observations',json=value).json()['global_track_id'],selection.json()['global_track_id'])
        value.update(observation_id='id3',local_track_id=2)
        self.assertIsNone(self.client.post('/api/observations',json=value).json()['global_track_id'])


if __name__=='__main__': unittest.main()
