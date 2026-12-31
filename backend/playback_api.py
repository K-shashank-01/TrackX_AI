"""Recording controls for configured filenames and files explicitly picked locally."""
import json
import os
import secrets
import subprocess
import sys
import threading
from collections import OrderedDict
from pathlib import Path
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field
from backend.identity.api import target_manager
from backend.live_gateway import dashboard_only
from backend.playback import PlaybackController
from ai_engine.detectors import availability

router=APIRouter(prefix='/api/playback',tags=['multi-camera playback'])
playback=PlaybackController(target_manager)
VIDEO_DIR=Path(os.getenv('TRACKX_RECORDINGS_DIR') or Path(__file__).resolve().parent.parent/'sample-videos')
_dialog_lock = threading.Lock()
_selection_lock = threading.Lock()
_selections: OrderedDict[str, tuple[Path, os.stat_result]] = OrderedDict()
_selection_limit = 256

# Run Tk on its own main thread, isolated from ASGI workers. Only names selected
# by the desktop operator cross the pipe. No command text comes from the request.
_dialog_script = """
import json, sys, tkinter as tk
from tkinter import filedialog
root = tk.Tk()
root.withdraw()
root.attributes('-topmost', True)
try:
    pick = filedialog.askopenfilenames if sys.argv[1] == 'many' else filedialog.askopenfilename
    result = pick(parent=root, title='TrackX - Choose recordings',
                  filetypes=[('DAV and MP4 recordings', ('*.dav','*.mp4','*.DAV','*.MP4'))])
    print(json.dumps(([result] if isinstance(result, str) else result) if result else []))
finally:
    root.destroy()
"""


def _choose_paths(multiple: bool) -> list[Path]:
    try:
        result = subprocess.run(
            [sys.executable, '-I', '-c', _dialog_script, 'many' if multiple else 'one'],
            capture_output=True, check=True, timeout=300,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
        )
        return [Path(item) for item in json.loads(result.stdout)]
    except subprocess.TimeoutExpired:
        raise HTTPException(408, 'File selection timed out. Please choose again.') from None
    except (OSError, subprocess.CalledProcessError, ValueError):
        raise HTTPException(503, 'File picker unavailable. Enable Python Tk on the desktop or enter filenames manually.') from None


class ChooseRecordings(BaseModel):
    multiple: bool = True


@router.post('/choose', dependencies=[Depends(dashboard_only)])
def choose(data: ChooseRecordings, response: Response):
    response.headers['Cache-Control'] = 'no-store'
    if not _dialog_lock.acquire(blocking=False):
        raise HTTPException(409, 'A recording picker is already open on this desktop.')
    try:
        paths = _choose_paths(data.multiple)
        if len(paths) > _selection_limit:
            raise HTTPException(422, f'Choose at most {_selection_limit} recordings at once.')
        selected = {}
        for path in paths:
            if (not path.is_absolute() or path.suffix.lower() not in ('.dav', '.mp4')
                    or path.is_symlink() or not path.is_file()):
                raise HTTPException(422, 'Choose existing DAV or MP4 recordings.')
            selected[secrets.token_urlsafe(32)] = (path.resolve(strict=True), path.stat())
        with _selection_lock:
            _selections.update(selected)
            while len(_selections) > _selection_limit:
                _selections.popitem(last=False)
        return {'files': [{'name': path.name, 'token': token}
                          for token, (path, _) in selected.items()]}
    except (OSError, RuntimeError):
        raise HTTPException(422, 'Cannot access a selected recording. Please choose again.') from None
    finally:
        _dialog_lock.release()


def _selected_path(token: str, name: str, camera: str) -> Path:
    with _selection_lock:
        selection = _selections.get(token)
    if selection:
        path, original = selection
        try:
            if (path.name == name and not path.is_symlink() and path.is_file()
                    and os.path.samestat(original, path.stat())):
                return path
        except OSError:
            pass
    raise HTTPException(422, f'{camera}: recording unavailable or selection expired. Please choose again.')


class Timing(BaseModel):
    offset_s: float = Field(allow_inf_nan=False)
    drift_s: float = Field(allow_inf_nan=False)
    duration_s: float = Field(gt=0, allow_inf_nan=False)
    evidence: str = Field(min_length=1)
    skew_start_s: float | None = Field(default=None,ge=0,allow_inf_nan=False)
    skew_end_s: float | None = Field(default=None,ge=0,allow_inf_nan=False)


@router.get('/detectors')
def detectors():
    return availability()


class StartPlayback(BaseModel):
    files: list[str] = ['camera_1.mp4','camera_2.mp4','camera_3.mp4','camera_4.mp4']
    tokens: list[str | None] | None = None
    tracker: str = 'botsort'
    detector: str = 'yolo11n'
    inference: str = 'pytorch'
    device: str = 'cuda:0'
    timing: dict[str,Timing] | None = None
    frame_stride: int = Field(default=1,ge=1,le=30)
    start_offsets_s: list[float] | None = None
    start_time_s: float = Field(default=0,ge=0,allow_inf_nan=False)


class PausePlayback(BaseModel):
    paused: bool


@router.post('/start')
def start(data: StartPlayback, request: Request):
    if data.device not in ('cpu','cuda:0'):
        raise HTTPException(422,'Device must be cpu or cuda:0')
    if data.tokens is not None and len(data.tokens) != len(data.files):
        raise HTTPException(422, 'Supply one token or null per recording.')
    tokens = data.tokens if data.tokens is not None else [None] * len(data.files)
    if any(token is not None for token in tokens):
        dashboard_only(request)
    if not data.files:
        raise HTTPException(422,'At least one distinct recording per camera is required')
    paths={}
    root=VIDEO_DIR.resolve()
    for index,name in enumerate(data.files,1):
        camera=f'CAM_{index:02d}'
        if (Path(name).name!=name or any(c in name for c in '/\\:\x00')
                or Path(name).suffix.lower() not in ('.mp4','.dav')):
            raise HTTPException(422,f'{camera}: enter an MP4 or DAV filename without a folder path')
        token = tokens[index-1]
        if token is not None:
            path = _selected_path(token, name, camera)
        else:
            path=root/name
            if path.is_symlink() or path.resolve().parent!=root or not path.is_file():
                raise HTTPException(422,f'{camera}: recording not found in the configured folder')
        if path in paths.values():
            raise HTTPException(422,f'{camera}: use a distinct recording for each camera')
        paths[camera]=path
    try:
        run_id=playback.start(paths,data.tracker,data.device,
                              {key:value.model_dump() for key,value in data.timing.items()} if data.timing else None,
                              data.frame_stride,data.start_time_s,start_offsets_s=data.start_offsets_s,
                              detector=data.detector,inference=data.inference)
    except ValueError as error:
        raise HTTPException(422,str(error)) from error
    except RuntimeError as error:
        raise HTTPException(409,str(error)) from error
    return {'run_id':run_id,'status':'starting','time_quality':'unverified'}


@router.get('')
def state():
    return playback.snapshot()


@router.get('/frame/{camera}', dependencies=[Depends(dashboard_only)])
def recorded_frame(camera: str):
    """Encode a full-resolution calibration still only on explicit request."""
    import cv2
    with playback.lock:
        frame=playback.calibration_frames.get(camera)
    if frame is None:
        raise HTTPException(404, 'Start recorded playback for this camera first.')
    ok,jpeg=cv2.imencode('.jpg',frame,[cv2.IMWRITE_JPEG_QUALITY,95])
    if not ok:
        raise HTTPException(503,'Cannot encode calibration frame')
    return Response(jpeg.tobytes(),media_type='image/jpeg',headers={'Cache-Control':'no-store'})


@router.post('/pause')
def pause(data: PausePlayback):
    playback.pause(data.paused)
    return {'paused':data.paused}


@router.post('/stop')
def stop():
    playback.stop()
    return {'status':'stopping'}
