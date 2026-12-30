import unittest
from backend.identity.calibration_export import import_export


def export():
    return {'units':'meters','axis':'x right, y down','floor_vertices':[[0,0],[10,0],[10,10],[0,10]],
            'pixels_per_meter':80,'pixel_origin_m':[0,0],
            'cameras':[{'id':f'cam{i}','frame_size':None,'image_points':[],
                        'floor_points':[],'H_image_to_meters':None} for i in range(1,6)]}


class CalibrationExportTests(unittest.TestCase):
    def test_incomplete_export_never_fabricates_calibrations(self):
        data=import_export(export())
        self.assertEqual(len(data.statuses),5)
        self.assertTrue(all(x=='missing' for x in data.statuses.values()))
        self.assertEqual(data.calibrations,{})

    def test_matrix_is_checked_and_does_not_become_verified(self):
        data=export(); c=data['cameras'][0]
        c.update(frame_size=[100,100],image_points=[[0,0],[10,0],[10,10],[0,10]],
                 floor_points=[[0,0],[10,0],[10,10],[0,10]],H_image_to_meters=[[1,0,0],[0,1,0],[0,0,1]])
        result=import_export(data)
        self.assertFalse(result.calibrations['CAM_01'].validated)
        c['H_image_to_meters'][0][2]=10
        data['cameras'][1]={**c,'id':'cam2'}
        with self.assertRaisesRegex(ValueError, r'CAM_01: #1 \(10\.0000 m\)') as caught:
            import_export(data)
        self.assertIn('CAM_02: #1', str(caught.exception))
        self.assertIn('#4 (10.0000 m)', str(caught.exception))

    def test_reject_collinear_points(self):
        data=export(); c=data['cameras'][0]
        c.update(frame_size=[100,100],image_points=[[0,0],[1,0],[2,0],[3,0]],
                 floor_points=[[0,0],[1,0],[2,0],[3,0]],H_image_to_meters=[[1,0,0],[0,1,0],[0,0,1]])
        with self.assertRaises(ValueError): import_export(data)
