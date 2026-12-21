"""Import the calibration website's metre-coordinate export without inventing data."""
from dataclasses import dataclass
from math import isfinite
import re
import cv2
import numpy as np

from .calibration import Calibration


@dataclass(frozen=True)
class ImportedFloor:
    floor_vertices: tuple
    pixels_per_meter: float
    pixel_origin_m: tuple
    calibrations: dict
    statuses: dict


def _points(value, name, minimum):
    array=np.asarray(value,dtype=float)
    if array.ndim != 2 or array.shape[1] != 2 or len(array)<minimum or not np.isfinite(array).all():
        raise ValueError(f'{name} requires at least {minimum} finite x/y points')
    return array


def normalize_camera_id(value):
    """Normalize numbered camera IDs without limiting the camera count."""
    match=re.fullmatch(r'(?:cam|camera)_?0*(\d+)',str(value).strip(),re.IGNORECASE)
    if not match or int(match.group(1))<1:
        raise ValueError('camera ID must look like cam1, camera_1, or CAM_01')
    return f'CAM_{int(match.group(1)):02d}'


def import_export(data):
    """Return unvalidated cameras; export contains no independent error evidence."""
    if data.get('units') != 'meters' or data.get('axis') != 'x right, y down':
        raise ValueError('expected metres with x right and y down')
    floor=_points(data.get('floor_vertices'), 'floor_vertices', 3)
    if abs(cv2.contourArea(floor.astype(np.float32))) < 1e-9:
        raise ValueError('floor polygon must have nonzero area')
    ppm=float(data.get('pixels_per_meter',0))
    origin=np.asarray(data.get('pixel_origin_m'),dtype=float)
    if not isfinite(ppm) or ppm<=0 or origin.shape!=(2,) or not np.isfinite(origin).all():
        raise ValueError('valid pixels_per_meter and pixel_origin_m are required')
    cameras=data.get('cameras')
    if not isinstance(cameras,list): raise ValueError('cameras must be a list')
    calibrations={}; statuses={}
    for camera in cameras:
        name=normalize_camera_id(camera.get('id',''))
        if name in statuses: raise ValueError('duplicate camera ID')
        matrix=camera.get('H_image_to_meters')
        frame_size=camera.get('frame_size')
        image_points=camera.get('image_points',[])
        floor_points=camera.get('floor_points',[])
        if matrix is None and frame_size is None and not image_points and not floor_points:
            statuses[name]='missing'; continue
        if matrix is None or frame_size is None:
            raise ValueError(f'{name}: incomplete calibration')
        source=_points(image_points,f'{name} image_points',4)
        target=_points(floor_points,f'{name} floor_points',4)
        if len(source)!=len(target): raise ValueError(f'{name}: point counts differ')
        if abs(cv2.contourArea(cv2.convexHull(source.astype(np.float32))))<1e-6:
            raise ValueError(f'{name}: image points must be non-collinear')
        if abs(cv2.contourArea(cv2.convexHull(target.astype(np.float32))))<1e-6:
            raise ValueError(f'{name}: floor points must be non-collinear')
        if isinstance(frame_size,dict): frame_size=(frame_size.get('width'),frame_size.get('height'))
        coverage=camera.get('coverage_image_polygon')
        polygon=_points(coverage,f'{name} coverage_image_polygon',3) if coverage is not None else cv2.convexHull(source.astype(np.float32)).reshape(-1,2)
        if abs(cv2.contourArea(polygon.astype(np.float32)))<1e-6:
            raise ValueError(f'{name}: coverage polygon must have nonzero area')
        calibration=Calibration(name,'website-export',tuple(tuple(row) for row in matrix),
                                tuple(frame_size),tuple(map(tuple,polygon.tolist())),1.0,False)
        projected=cv2.perspectiveTransform(source.reshape(-1,1,2).astype(np.float64),
                                           np.asarray(matrix,dtype=np.float64)).reshape(-1,2)
        if not np.isfinite(projected).all() or np.max(np.linalg.norm(projected-target,axis=1))>.5:
            raise ValueError(f'{name}: matrix does not agree with provided points within 0.5 m')
        calibrations[name]=calibration
        statuses[name]='unverified: independent validation required'
    return ImportedFloor(tuple(map(tuple,floor.tolist())),ppm,tuple(origin.tolist()),calibrations,statuses)
