"""Import the calibration website's metre-coordinate export without inventing data."""
from dataclasses import dataclass
from math import isfinite
import re
from xml.etree import ElementTree as ET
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
    calibrations={}; statuses={}; mismatches=[]
    for camera in cameras:
        if not isinstance(camera,dict): raise ValueError('expected a camera object')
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
        if not np.isfinite(projected).all():
            raise ValueError(f'{name}: invalid projection. Recalculate the camera matrix.')
        errors=np.linalg.norm(projected-target,axis=1)
        failed=np.flatnonzero(errors>.5)
        if len(failed):
            pairs=', '.join(f'#{i+1} ({errors[i]:.4f} m)' for i in failed)
            mismatches.append(f'{name}: {pairs}')
        calibrations[name]=calibration
        statuses[name]='unverified: independent validation required'
    if mismatches:
        raise ValueError('Fit pairs over 0.5 m. Check the landmarks and recalculate.\n'+'\n'.join(mismatches))
    return ImportedFloor(tuple(map(tuple,floor.tolist())),ppm,tuple(origin.tolist()),calibrations,statuses)


def _check_svg(svg, view_box, polygon, rooms):
    """Accept only a matching v5 drawing. Uploaded markup is never returned."""
    if not isinstance(svg, str) or len(svg) > 1_000_000 or '<!' in svg:
        raise ValueError('Expected a v5 floorplan.svg under 1 MB without declarations')
    try:
        root = ET.fromstring(svg)
    except ET.ParseError as exc:
        raise ValueError('Cannot read floorplan.svg') from exc
    ns = '{http://www.w3.org/2000/svg}'
    expected = ['polygon'] + ['rect', 'text'] * len(rooms)
    if (root.tag != ns+'svg' or [el.tag for el in root] != [ns+t for t in expected]
            or any(len(el) or 'transform' in el.attrib for el in root)):
        raise ValueError('Use the floorplan.svg exported alongside this calibration')

    def check(numbers, expected):
        values = [float(v) for v in numbers]
        if len(values) != len(expected) or not np.allclose(values, expected, rtol=1e-8, atol=1e-6):
            raise ValueError('Floor plan geometry does not match calibration JSON')

    check(root.get('viewBox','').split(), view_box)
    check(root[0].get('points','').replace(',', ' ').split(), polygon.flatten())
    for index, (name, bounds) in enumerate(rooms):
        rect, label = root[2*index+1:2*index+3]
        check([rect.get(k,'') for k in ('x','y','width','height')], bounds)
        if (label.text or '') != name:
            raise ValueError('Floor plan room names do not match calibration JSON')


def render_floor(data, floor):
    """Rebuild the image from the same metre geometry used by the marker overlay."""
    vertices = np.asarray(floor.floor_vertices)
    pixels = (vertices - vertices.min(axis=0)) * floor.pixels_per_meter
    width, height = pixels.max(axis=0)
    if not np.isfinite(pixels).all() or min(width, height) <= 0:
        raise ValueError('Invalid floor dimensions')
    view_box = (0, 0, width, height)
    svg = ET.Element('svg', xmlns='http://www.w3.org/2000/svg', width=str(width),
                     height=str(height), viewBox=' '.join(map(str, view_box)))
    ET.SubElement(svg, 'polygon', points=' '.join(f'{x},{y}' for x,y in pixels),
                  fill='#29352d', stroke='#a9b793')
    raw = data.get('rooms', [])
    if not isinstance(raw, list) or len(raw) > 1000:
        raise ValueError('Expected a list of up to 1000 rooms')
    rooms = []
    left, top = vertices.min(axis=0)
    for room in raw:
        if not isinstance(room,dict):
            raise ValueError('Invalid room')
        name = room.get('name')
        if not isinstance(name, str) or len(name) > 256 or not name.isprintable():
            raise ValueError('Invalid room name')
        x,y,w,h = (float(room[k]) for k in ('x','y','w','h'))
        bounds = np.asarray([x-left,y-top,w,h]) * floor.pixels_per_meter
        if not np.isfinite(bounds).all() or min(w,h) <= 0:
            raise ValueError('Invalid room dimensions')
        rooms.append((name, bounds))
        x,y,w,h = bounds
        ET.SubElement(svg, 'rect', x=str(x), y=str(y), width=str(w), height=str(h),
                      fill='#9da977', stroke='#adb38c', **{'fill-opacity':'0.2'})
        ET.SubElement(svg, 'text', x=str(x+5), y=str(y+15), fill='#faf4de',
                      **{'font-family':'sans-serif'}).text = name
    if 'floor_svg' in data:
        _check_svg(data['floor_svg'], view_box, pixels, rooms)
    return ET.tostring(svg, encoding='utf-8')
