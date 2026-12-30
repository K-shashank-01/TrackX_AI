"""Loopback-only monitoring. Hardware polls never block the inference loop."""
from contextlib import contextmanager
from threading import Event, Thread
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Response
from fastapi.responses import JSONResponse

from backend import live_api
from backend.calibration_health import health
from backend.identity import calibration_api
from backend.live_gateway import dashboard_only
from backend.playback_api import playback


def empty_readings():
    return dict(cpu_pct=None, ram_mb=None, ram_total_mb=None, gpu_pct=None,
                gpu_c=None, vram_mb=None, vram_total_mb=None)


readings = empty_readings()


def _poll(stop):
    global readings
    try:
        import psutil
        psutil.cpu_percent()  # Prime the thread-local interval.
    except (ImportError, OSError):
        psutil = None
    gpu = None
    initialized = False
    try:
        import pynvml as nv
        try:
            nv.nvmlInit()
            initialized = True
            gpu = nv.nvmlDeviceGetHandleByIndex(0)
        except nv.NVMLError:
            pass
    except (ImportError, OSError):
        pass

    def gpu_value(fn, *args):
        try:
            return fn(gpu, *args)
        except nv.NVMLError:
            return None

    first = True
    try:
        while not stop.is_set():
            sample = empty_readings()
            if psutil:
                try:
                    ram = psutil.virtual_memory()
                    sample.update(cpu_pct=None if first else psutil.cpu_percent(),
                                  ram_mb=round(ram.used / 2**20), ram_total_mb=round(ram.total / 2**20))
                except (OSError, psutil.Error):
                    pass
            if gpu is not None:
                memory = gpu_value(nv.nvmlDeviceGetMemoryInfo)
                utilization = gpu_value(nv.nvmlDeviceGetUtilizationRates)
                sample['gpu_c'] = gpu_value(nv.nvmlDeviceGetTemperature, nv.NVML_TEMPERATURE_GPU)
                if utilization is not None:
                    sample['gpu_pct'] = utilization.gpu
                if memory is not None:
                    sample.update(vram_mb=round(memory.used / 2**20),
                                  vram_total_mb=round(memory.total / 2**20))
            readings = sample
            playback.metrics.hardware(sample)
            first = False
            stop.wait(1)
    finally:
        if initialized:
            nv.nvmlShutdown()


@contextmanager
def monitoring():
    stop = Event()
    thread = Thread(target=_poll, args=(stop,), name='TrackX telemetry', daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=2)


router = APIRouter(prefix='/api/diagnostics', dependencies=[Depends(dashboard_only)])


def _calibration(mode, ids, current):
    live = mode == 'live'
    registry = playback.live_calibration if live else calibration_api.registry
    if live and (not current or playback.state not in ('running', 'starting')):
        registry = None
    sizes = {key: (v['width'], v['height']) for key, v in playback.cameras.items()} if current else {}
    return health(registry, ids, sizes)


@router.get('')
def diagnostics(response: Response, mode: Literal['recorded', 'live'] = 'recorded',
                count: int = Query(4, ge=1, le=64)):
    response.headers['Cache-Control'] = 'no-store'
    with playback.lock:
        current = (mode == 'live') == (playback.live_calibration is not None)
        active = current and playback.state == 'running' and not playback.stop_flag.is_set()
        ids = playback.camera_ids if active else tuple(f'CAM_{i:02d}' for i in range(1, count+1))
        stats = playback.metrics.snapshot(mode, ids)
        streams = live_api.status()['cameras'] if active and mode == 'live' else {}
        for key, camera in stats['cameras'].items():
            state = playback.state if current else 'idle'
            if active and mode == 'recorded':
                if playback.cameras.get(key, {}).get('ended'):
                    state = 'ended'
                elif playback.pause_flag.is_set():
                    state = 'paused'
            camera['state'] = streams.get(key, {}).get('state', state)
        return dict(mode=mode, active=active, hardware=readings, metrics=stats,
                    benchmark=playback.metrics.status(), calibration=_calibration(mode, ids, current))


@router.post('/start')
def start():
    with playback.lock:
        if playback.state != 'running' or playback.stop_flag.is_set() or playback.pause_flag.is_set():
            raise HTTPException(409, 'Start or resume tracking before benchmarking.')
        mode = 'live' if playback.live_calibration is not None else 'recorded'
        context = dict(tracker=playback.tracker_name, device=playback.device,
                       detector=getattr(playback,'detector','yolo11n'),
                       inference=getattr(playback,'inference','pytorch'),
                       frame_stride=getattr(playback, 'frame_stride', None) if mode == 'recorded' else None,
                       frame_sizes_at_start={k: [v['width'], v['height']]
                                             for k, v in playback.cameras.items()},
                       target_selected_at_start=bool(playback.target.global_id),
                       measurement_notes=[
                           'FPS uses elapsed wall time including pauses and outages.',
                           'Input, batch and completed-frame counts use independent event times.',
                           'Jitter is the standard deviation of decoded arrival intervals within connections.',
                           'Timing uses wall time in ms. Combined tracker calls may include detection and ReID.',
                           'Hardware is machine-wide, sampled about once a second. Memory values are MiB.',
                           'Coverage is the percentage of the camera image inside its calibrated polygon.',
                       ],
                       calibration_at_start=_calibration(mode, playback.camera_ids, True),
                       timing_verified=playback.time_verified,
                       latency_scope=('decoded arrival to prepared preview' if mode == 'live'
                                      else 'processing through preview, excluding recording playback delay'))
        try:
            playback.metrics.start(context)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        return playback.metrics.status()


@router.post('/stop')
def stop():
    try:
        playback.metrics.stop()
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    return playback.metrics.status()


@router.post('/reset')
def reset():
    try:
        playback.metrics.reset()
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    return playback.metrics.status()


@router.get('/report')
def report():
    # Completed reports are immutable. Read a single reference even if reset races a download.
    result = playback.metrics.report
    if result is None:
        raise HTTPException(404, 'Complete a benchmark before exporting.')
    stamp = result['started_utc'][:19].replace(':', '-')
    return JSONResponse(result, headers={'Cache-Control': 'no-store',
        'Content-Disposition': f'attachment; filename="TrackX-{result["mode"]}-{stamp}Z.json"'})
