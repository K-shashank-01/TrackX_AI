"""Run-scoped recording controls; recordings are read from sample-videos only."""
from pathlib import Path
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from backend.identity.api import target_manager
from backend.playback import PlaybackController

router=APIRouter(prefix='/api/playback',tags=['multi-camera playback'])
playback=PlaybackController(target_manager)
VIDEO_DIR=Path(__file__).resolve().parent.parent/'sample-videos'


class Timing(BaseModel):
    offset_s: float = Field(allow_inf_nan=False)
    drift_s: float = Field(allow_inf_nan=False)
    duration_s: float = Field(gt=0, allow_inf_nan=False)
    evidence: str = Field(min_length=1)
    skew_start_s: float | None = Field(default=None,ge=0,allow_inf_nan=False)
    skew_end_s: float | None = Field(default=None,ge=0,allow_inf_nan=False)


class StartPlayback(BaseModel):
    files: list[str] = ['camera_1.mp4','camera_2.mp4','camera_3.mp4','camera_4.mp4']
    tracker: str = 'botsort'
    device: str = 'auto'
    timing: dict[str,Timing] | None = None
    frame_stride: int = Field(default=5,ge=1,le=30)
    start_time_s: float = Field(default=0,ge=0,allow_inf_nan=False)


class PausePlayback(BaseModel):
    paused: bool


@router.post('/start')
def start(data: StartPlayback):
    if data.device not in ('auto','cpu','cuda:0'):
        raise HTTPException(422,'Device must be auto, cpu or cuda:0')
    if not data.files or len(set(data.files))!=len(data.files):
        raise HTTPException(422,'At least one distinct recording per camera is required')
    paths={}
    for index,name in enumerate(data.files,1):
        if Path(name).name!=name or not name.lower().endswith('.mp4'):
            raise HTTPException(422,'Use MP4 filenames in sample-videos')
        paths[f'CAM_{index:02d}']=VIDEO_DIR/name
    try:
        run_id=playback.start(paths,data.tracker,data.device,
                              {key:value.model_dump() for key,value in data.timing.items()} if data.timing else None,
                              data.frame_stride,data.start_time_s)
    except ValueError as error:
        raise HTTPException(422,str(error)) from error
    except RuntimeError as error:
        raise HTTPException(409,str(error)) from error
    return {'run_id':run_id,'status':'starting','time_quality':'unverified'}


@router.get('')
def state():
    return playback.snapshot()


@router.post('/pause')
def pause(data: PausePlayback):
    playback.pause(data.paused)
    return {'paused':data.paused}


@router.post('/stop')
def stop():
    playback.stop()
    return {'status':'stopping'}
