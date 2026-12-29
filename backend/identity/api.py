"""Additive, isolated selected-target API; no automatic cross-camera confirmation."""
from fastapi import APIRouter, HTTPException
from starlette.concurrency import run_in_threadpool
from pydantic import BaseModel, Field
from backend.event_manager import event_manager
from .target_manager import Evidence, TargetManager

router=APIRouter(prefix='/api/target', tags=['selected target'])
target_manager=TargetManager()


class TargetEvidence(BaseModel):
    observation_id: str
    run_id: str
    stream_session_id: str
    camera_id: str
    local_track_id: int = Field(ge=0)
    segment_id: int = Field(default=0, ge=0)
    frame_id: int = Field(ge=0)
    source_time_s: float = Field(ge=0, allow_inf_nan=False)
    bbox_xyxy: tuple[float,float,float,float]
    appearance_embedding: list[float] | None = None
    crop_quality: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)


class Selection(BaseModel):
    observation_id: str
    frame_id: int = Field(ge=0)
    source_time_s: float = Field(ge=0, allow_inf_nan=False)


class Reference(BaseModel):
    observation_id: str


def _bad_request(error):
    raise HTTPException(status_code=422, detail=str(error)) from error


@router.post('/observations')
def submit_evidence(item: TargetEvidence):
    try:
        e=Evidence(observation_id=item.observation_id,run_id=item.run_id,
                   stream_session_id=item.stream_session_id,camera_id=item.camera_id,
                   local_track_id=item.local_track_id,segment_id=item.segment_id,frame_id=item.frame_id,
                   source_time_s=item.source_time_s,bbox=item.bbox_xyxy,
                   embedding=item.appearance_embedding,crop_quality=item.crop_quality)
        return {'accepted':target_manager.record(e)}
    except (ValueError, TypeError) as error:
        _bad_request(error)


@router.post('/select')
async def select_target(selection: Selection):
    try:
        await run_in_threadpool(target_manager.prepare_reference,selection.observation_id)
        snapshot=target_manager.select(selection.observation_id,selection.frame_id,selection.source_time_s,max_age_s=.75)
        await event_manager.publish({'event_type':'target_state',**snapshot})
        return snapshot
    except ValueError as error:
        _bad_request(error)


@router.post('/verified-references')
async def add_verified_reference(reference: Reference):
    try:
        await run_in_threadpool(target_manager.prepare_reference,reference.observation_id)
        count=target_manager.add_verified_reference(reference.observation_id)
        await event_manager.publish({'event_type':'target_state',**target_manager.snapshot()})
        return {'reference_count':count}
    except ValueError as error:
        _bad_request(error)


@router.post('/confirm-visible-match')
async def confirm_visible_match(selection: Selection):
    try:
        await run_in_threadpool(target_manager.prepare_reference,selection.observation_id)
        snapshot=target_manager.confirm_operator_match(selection.observation_id, selection.frame_id,
                                                       selection.source_time_s, max_age_s=.75)
        await event_manager.publish({'event_type':'target_state',**snapshot})
        return snapshot
    except ValueError as error:
        _bad_request(error)


@router.get('/candidate/{observation_id}')
def score_candidate(observation_id: str):
    try:
        return target_manager.candidate_score(observation_id)
    except ValueError as error:
        _bad_request(error)


@router.get('')
def current_target():
    return target_manager.snapshot()


@router.delete('')
async def clear_target():
    target_manager.clear()
    snapshot=target_manager.snapshot()
    await event_manager.publish({'event_type':'target_state',**snapshot})
    return snapshot
