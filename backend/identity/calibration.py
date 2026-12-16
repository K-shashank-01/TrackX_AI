"""Camera-to-map projections with explicit calibration evidence and validity."""
from dataclasses import dataclass
from math import isfinite
import cv2
import numpy as np


@dataclass(frozen=True)
class Calibration:
    camera_id: str
    version: str
    matrix: tuple
    source_size: tuple[int,int]
    ground_polygon: tuple
    map_meters_per_unit: float | None = None
    validated: bool = False

    def __post_init__(self):
        matrix=np.asarray(self.matrix,dtype=float)
        polygon=np.asarray(self.ground_polygon,dtype=float)
        if not self.camera_id or not self.version or matrix.shape!=(3,3) or not np.isfinite(matrix).all() or abs(np.linalg.det(matrix))<1e-12:
            raise ValueError('a finite, invertible 3x3 calibration matrix is required')
        if len(self.source_size)!=2 or any(not isinstance(v,int) or v<=0 for v in self.source_size):
            raise ValueError('source width and height are required')
        if polygon.ndim!=2 or polygon.shape[1]!=2 or len(polygon)<3 or not np.isfinite(polygon).all():
            raise ValueError('valid ground polygon is required')
        if self.map_meters_per_unit is not None and (not isfinite(self.map_meters_per_unit) or self.map_meters_per_unit<=0):
            raise ValueError('map scale must be positive')

    def project(self, bbox, current_source_size, feet_visible=True):
        if not self.validated or not feet_visible or self.map_meters_per_unit is None:
            return None
        if len(bbox)!=4 or not all(isfinite(v) for v in bbox) or len(current_source_size)!=2 or min(current_source_size)<=0:
            raise ValueError('valid source size and bounding box required')
        x1,y1,x2,y2=bbox
        if x2<=x1 or y2<=y1:
            raise ValueError('bounding box must have positive area')
        # Inputs must already be unletterboxed; scale to calibration source size.
        x=(x1+x2)/2 * self.source_size[0]/current_source_size[0]
        y=y2 * self.source_size[1]/current_source_size[1]
        if cv2.pointPolygonTest(np.asarray(self.ground_polygon,dtype=np.float32),(x,y),False)<0:
            return None
        vec=np.asarray(self.matrix,dtype=float)@np.array([x,y,1.])
        if not np.isfinite(vec).all() or abs(vec[2])<1e-12:
            return None
        return (float(vec[0]/vec[2]*self.map_meters_per_unit),float(vec[1]/vec[2]*self.map_meters_per_unit))
