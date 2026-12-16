"""Import website exports and record independent, operator-supplied validation."""
from dataclasses import replace
import json
from pathlib import Path
from threading import RLock
import cv2
import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from .calibration_export import import_export

router=APIRouter(prefix='/api/calibration',tags=['calibration'])


class CalibrationRegistry:
    def __init__(self):
        self.lock=RLock(); self.floor=None; self.error_m={}; self.training={}

    def load(self,data):
        parsed=import_export(data)
        with self.lock:
            self.floor=parsed; self.error_m={}
            self.training={f"CAM_0{str(c['id'])[-1]}":c.get('image_points',[]) for c in data['cameras']}
        return self.snapshot()

    def validate(self,camera_id,points,evidence,max_error_m=.5):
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
            for p in image:
                if np.any(np.linalg.norm(training-p,axis=1)<1e-6):
                    raise ValueError('validation points must differ from calibration points')
                if cv2.pointPolygonTest(np.asarray(calibration.ground_polygon,dtype=np.float32),tuple(p),False)<0:
                    raise ValueError('validation points must lie inside calibrated ground polygon')
            projected=cv2.perspectiveTransform(image.reshape(-1,1,2),np.asarray(calibration.matrix,dtype=float)).reshape(-1,2)
            errors=np.linalg.norm(projected-ground,axis=1)
            p95=float(np.quantile(errors,.95)); median=float(np.median(errors))
            if not np.isfinite(errors).all() or p95>max_error_m:
                raise ValueError(f'validation p95 error {p95:.3f} m exceeds tolerance')
            self.floor.calibrations[camera_id]=replace(calibration,validated=True)
            self.floor.statuses[camera_id]='validated by supplied points'
            self.error_m[camera_id]={'median':median,'p95':p95,'evidence':evidence}
            return self.error_m[camera_id]

    def snapshot(self):
        with self.lock:
            if self.floor is None: return {'loaded':False,'cameras':{}}
            return {'loaded':True,'floor_vertices':self.floor.floor_vertices,
                    'pixels_per_meter':self.floor.pixels_per_meter,'pixel_origin_m':self.floor.pixel_origin_m,
                    'cameras':dict(self.floor.statuses),'validation':dict(self.error_m)}

    def project(self,camera_id,bbox,size,feet_visible):
        with self.lock:
            if self.floor is None: return None
            calibration=self.floor.calibrations.get(camera_id)
            if calibration is None: return None
            return calibration.project(bbox,size,feet_visible)


registry=CalibrationRegistry()
default_export=Path(__file__).resolve().parents[2]/'config'/'calibration-website.json'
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
