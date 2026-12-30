"""Import website exports and record independent, operator-supplied validation."""
from dataclasses import replace
from copy import copy
import json
from pathlib import Path
from threading import RLock
import cv2
import numpy as np
from fastapi import APIRouter, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel
from .calibration_export import import_export, normalize_camera_id, render_floor

router=APIRouter(prefix='/api/calibration',tags=['calibration'])


class CalibrationRegistry:
    def __init__(self):
        self.lock = RLock()
        self.floor = None
        self.error_m = {}
        self.training = {}
        self.validation_warnings = {}
        self.validation_checks = {}
        self.image = None

    def read_view(self):
        """Pin one import for an inference step, even if another replaces it."""
        with self.lock:
            return copy(self)

    def load(self, data):
        # A malformed replacement must leave the previous map and its gates intact.
        candidate = CalibrationRegistry()
        try:
            candidate._prepare(data)
        except (OverflowError, IndexError, cv2.error) as exc:
            raise ValueError('Invalid calibration values') from exc
        with self.lock:
            self.floor = candidate.floor
            self.image = candidate.image
            self.training = candidate.training
            self.error_m = candidate.error_m
            self.validation_warnings = candidate.validation_warnings
            self.validation_checks = candidate.validation_checks
            return self.snapshot()

    def _prepare(self, data):
        self.floor = import_export(data)
        self.image = render_floor(data, self.floor)
        for camera in data['cameras']:
            name = normalize_camera_id(camera['id'])
            self.training[name] = camera.get('image_points', [])
            image = camera.get('validation_image_points') or []
            ground = camera.get('validation_floor_points') or []
            if not image and not ground:
                continue
            if not isinstance(image, list) or not isinstance(ground, list):
                raise ValueError('Expected validation point arrays')
            self.validation_checks[name] = (min(len(image), len(ground)), None)
            if len(image) != len(ground):
                self.validation_warnings[name] = 'validation point counts differ'
                continue
            try:
                self.validate(name, [{'image':a, 'ground_m':b} for a,b in zip(image,ground)],
                              'Operator-provided validation points in calibration export', importing=True)
            except (ValueError, KeyError, TypeError) as error:
                self.validation_warnings[name] = str(error)

    def floor_response(self):
        with self.lock:
            if self.image is None:
                raise HTTPException(404, 'Floor plan unavailable')
            return Response(self.image, media_type='image/svg+xml', headers={
                'Cache-Control':'no-store',
                'Content-Security-Policy':"default-src 'none'; sandbox",
                'X-Content-Type-Options':'nosniff',
            })

    def validate(self,camera_id,points,evidence,max_error_m=.5, *, importing=False):
        if not evidence or len(points)<2 or max_error_m<=0:
            raise ValueError('at least two independent points, evidence and positive tolerance required')
        with self.lock:
            if self.floor is None or camera_id not in self.floor.calibrations:
                raise ValueError('import a complete camera calibration first')
            calibration=self.floor.calibrations[camera_id]
            image=np.asarray([p['image'] for p in points],dtype=float)
            ground=np.asarray([p['ground_m'] for p in points],dtype=float)
            if image.shape!=(len(points),2) or ground.shape!=image.shape or not np.isfinite(image).all() or not np.isfinite(ground).all():
                raise ValueError('validation points must contain finite image and ground coordinates')
            if len(np.unique(image,axis=0))<2 or len(np.unique(ground,axis=0))<2:
                raise ValueError('validation requires at least two distinct ground points')
            training=np.asarray(self.training[camera_id],dtype=float)
            inside=0
            for p in image:
                if np.any(np.linalg.norm(training-p,axis=1)<1e-6):
                    raise ValueError('validation points must differ from calibration points')
                if cv2.pointPolygonTest(np.asarray(calibration.ground_polygon,dtype=np.float32),tuple(p),False)>=0:
                    inside+=1
            if inside<2:
                raise ValueError('at least two validation points must lie inside the coverage polygon')
            projected=cv2.perspectiveTransform(image.reshape(-1,1,2),np.asarray(calibration.matrix,dtype=float)).reshape(-1,2)
            errors=np.linalg.norm(projected-ground,axis=1)
            p95=float(np.quantile(errors,.95)); median=float(np.median(errors))
            if importing and np.isfinite(p95):
                self.validation_checks[camera_id] = (len(points), p95)
            if not np.isfinite(errors).all() or p95>max_error_m:
                raise ValueError(f'validation p95 error {p95:.3f} m exceeds tolerance')
            self.floor.calibrations[camera_id]=replace(calibration,validated=True)
            self.floor.statuses[camera_id]='validated by supplied points'
            self.validation_warnings.pop(camera_id, None)
            self.error_m[camera_id]={'median':median,'p95':p95,'evidence':evidence,'points':len(points),'inside_coverage':inside}
            return self.error_m[camera_id]

    def snapshot(self):
        with self.lock:
            if self.floor is None: return {'loaded':False,'cameras':{}}
            return {'loaded':True,'floor_vertices':self.floor.floor_vertices,
                    'pixels_per_meter':self.floor.pixels_per_meter,'pixel_origin_m':self.floor.pixel_origin_m,
                    'cameras':dict(self.floor.statuses),'validation':dict(self.error_m),
                    'validation_warnings':dict(self.validation_warnings),'floor_image_available':self.image is not None}

    def project(self,camera_id,bbox,size,feet_visible):
        with self.lock:
            if self.floor is None: return None
            calibration=self.floor.calibrations.get(camera_id)
            if calibration is None: return None
            return calibration.project(bbox,size,feet_visible)

    def projection_reason(self, camera_id, bbox, size, feet_visible) -> str | None:
        """Explain a rejected observation without changing projection or validation."""
        with self.lock:
            prefix = f'{camera_id}: '
            if self.floor is None:
                return prefix + 'Import a floor calibration JSON to show locations.'
            calibration = self.floor.calibrations.get(camera_id)
            if calibration is None:
                return prefix + 'Add this camera to the calibration and check the camera order.'
            if not calibration.validated:
                if self.floor.statuses.get(camera_id) == 'revalidate after reconnect':
                    return prefix + 'Camera reconnected. Revalidate the current camera view.'
                _, error = self.validation_checks.get(camera_id, (0, None))
                if error is not None:
                    return prefix + f'Validation error {error:.3f} m. Recheck the independent landmarks.'
                return prefix + 'Validate with at least two independent points inside coverage.'
            if calibration.map_meters_per_unit is None:
                return prefix + 'Set the floor scale in metres and reimport the calibration.'
            try:
                # Match the provisional marker check. If even a visible foot cannot
                # project, clearing the occlusion alone will not restore the marker.
                point = calibration.project(bbox, size, True)
            except (TypeError, ValueError, OverflowError, cv2.error):
                return prefix + 'Invalid frame size or detection box. Wait for a new detection.'
            if point is not None:
                if not feet_visible:
                    return prefix + 'Feet obscured or clipped. Wait for a full-body view.'
                return None
            width, height = calibration.source_size
            x = (bbox[0]+bbox[2])/2 * width/size[0]
            y = bbox[3] * height/size[1]
            polygon = np.asarray(calibration.ground_polygon, dtype=np.float32)
            if cv2.pointPolygonTest(polygon, (x, y), False) < 0:
                if np.any(polygon < 0) or np.any(polygon > [width, height]):
                    action = 'Redraw the coverage polygon inside the camera frame.'
                elif abs(size[0]*height/(size[1]*width)-1) > .01:
                    action = 'Frame aspect ratio changed. Calibrate the current view.'
                else:
                    action = 'Check camera order and the measured floor area.'
                return prefix + f'Foot point ({x:.0f}, {y:.0f}) px outside calibrated coverage. {action}'
            return prefix + 'Projection undefined at the foot point. Recalculate the camera matrix.'


registry=CalibrationRegistry()
root=Path(__file__).resolve().parents[2]
sample_exports=list((root/'sample-videos').glob('calibration*.json'))
default_export=sample_exports[0] if len(sample_exports)==1 else root/'config'/'calibration-website.json'
if default_export.is_file():
    try:
        registry.load(json.loads(default_export.read_text(encoding='utf-8')))
    except (ValueError,TypeError,KeyError,OSError):
        # An invalid export remains unavailable rather than enabling projection.
        pass


class ValidationPoint(BaseModel):
    image: tuple[float,float]
    ground_m: tuple[float,float]


class ValidationRequest(BaseModel):
    camera_id: str
    points: list[ValidationPoint]
    evidence: str
    max_error_m: float = .5


@router.post('/import')
def import_calibration(data: dict):
    try: return registry.load(data)
    except (ValueError,TypeError,KeyError) as error: raise HTTPException(422,str(error)) from error


@router.post('/validate')
def validate_calibration(data: ValidationRequest):
    try: return registry.validate(data.camera_id,[p.model_dump() for p in data.points],data.evidence,data.max_error_m)
    except (ValueError,TypeError,KeyError) as error: raise HTTPException(422,str(error)) from error


@router.get('')
def calibration_status():
    return registry.snapshot()


@router.get('/floor-image')
def floor_image():
    return registry.floor_response()
