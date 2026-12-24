import unittest
from unittest.mock import patch
from xml.etree import ElementTree as ET

from fastapi import HTTPException

from backend import live_api
from backend.identity import calibration_api
from backend.test_calibration_export import export
from backend.identity.target_manager import TargetManager
from backend.playback import PlaybackController


def drawing():
    data = export()
    data.update(floor_vertices=[[-1,2],[9,2],[9,12],[-1,12]], pixel_origin_m=[-1,2],
                rooms=[dict(x=0,y=3,w=4,h=3,name='A & B')])
    data['floor_svg'] = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 800">'
        '<polygon points="0,0 800,0 800,800 0,800"/>'
        '<rect x="80" y="80" width="320" height="240"/>'
        '<text x="85" y="95">A &amp; B</text></svg>')
    return data


class MapTests(unittest.TestCase):
    def test_replacement_resets_map_history_without_mixing_frame_geometry(self):
        registry = calibration_api.CalibrationRegistry()
        controller = PlaybackController(TargetManager())
        controller.live_calibration = registry
        registry.load(drawing())
        view = registry.read_view()
        controller.snapshot()
        controller.trajectory = [{'x_m': 1, 'y_m': 2}]
        registry.load(export())
        self.assertNotEqual(view.floor.floor_vertices, registry.floor.floor_vertices)
        self.assertEqual(controller.snapshot()['trajectory'], [])

    def test_independent_live_and_recorded_imports(self):
        recorded = calibration_api.CalibrationRegistry()
        live = calibration_api.CalibrationRegistry()
        with patch.object(calibration_api, 'registry', recorded), patch.object(live_api, 'registry', return_value=live):
            data = drawing()
            calibration_api.import_calibration(data)
            with self.assertRaises(HTTPException) as error:
                live_api.floor_image()
            self.assertEqual(error.exception.status_code,404)
            del data['floor_svg']
            data['rooms'][0]['name'] = '<script>test</script>'
            self.assertTrue(live_api.load(data)['floor_image_available'])
            self.assertEqual(ET.fromstring(calibration_api.floor_image().body)[2].text, 'A & B')
            image = live_api.floor_image()
            self.assertNotIn(b'<script>', image.body)
            root = ET.fromstring(image.body)
            self.assertEqual(root[2].text, data['rooms'][0]['name'])
            self.assertEqual(float(root[1].get('x')), 80)

    def test_bad_pair_or_malformed_camera_keeps_previous_map(self):
        registry = calibration_api.CalibrationRegistry()
        registry.load(export())
        previous = registry.snapshot()
        original = registry.floor_response().body
        for bad in ('<script/>', '<!DOCTYPE svg>', drawing()['floor_svg'].replace('320','321'),
                    drawing()['floor_svg'].replace('800,800','790,800')):
            with self.assertRaises(ValueError):
                registry.load(dict(drawing(), floor_svg=bad))
        bad = drawing()
        bad['cameras'][0]['validation_image_points'] = 5
        with self.assertRaises(ValueError):
            registry.load(bad)
        self.assertEqual(registry.snapshot(), previous)
        self.assertEqual(registry.floor_response().body, original)

    def test_validation_gate_from_export(self):
        registry = calibration_api.CalibrationRegistry()
        data = drawing()
        corners = [[0,0],[9,0],[9,9],[0,9]]
        camera = data['cameras'][0]
        camera.update(image_points=corners, floor_points=corners, frame_size=[10,10],
                      H_image_to_meters=[[1,0,0],[0,1,0],[0,0,1]])
        self.assertIn('unverified', registry.load(data)['cameras']['CAM_01'])
        camera.update(validation_image_points=[[2,4],[3,5]],validation_floor_points=[[2,4],[3,5]])
        self.assertIn('CAM_01', registry.load(data)['validation'])
