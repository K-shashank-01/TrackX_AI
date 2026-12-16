import unittest
from fastapi.testclient import TestClient
from backend.main import app
from backend.test_calibration_export import export


class CalibrationApiTests(unittest.TestCase):
    def test_import_empty_export_and_reject_missing_calibration(self):
        client=TestClient(app)
        response=client.post('/api/calibration/import',json=export())
        self.assertEqual(response.status_code,200)
        self.assertEqual(response.json()['cameras']['CAM_01'],'missing')
        response=client.post('/api/calibration/validate',json={'camera_id':'CAM_01','points':[], 'evidence':'measured'})
        self.assertEqual(response.status_code,422)

    def test_independent_measurements_are_required(self):
        client=TestClient(app); data=export(); camera=data['cameras'][0]
        camera.update(frame_size=[100,100],image_points=[[0,0],[10,0],[10,10],[0,10]],
                      floor_points=[[0,0],[10,0],[10,10],[0,10]],H_image_to_meters=[[1,0,0],[0,1,0],[0,0,1]])
        self.assertEqual(client.post('/api/calibration/import',json=data).status_code,200)
        bad={'camera_id':'CAM_01','evidence':'measured independently',
             'points':[{'image':[0,0],'ground_m':[0,0]},{'image':[5,5],'ground_m':[5,5]}]}
        self.assertEqual(client.post('/api/calibration/validate',json=bad).status_code,422)
        bad['points'][0]={'image':[2,2],'ground_m':[2,2]}
        result=client.post('/api/calibration/validate',json=bad)
        self.assertEqual(result.status_code,200)
        self.assertAlmostEqual(result.json()['p95'],0)
