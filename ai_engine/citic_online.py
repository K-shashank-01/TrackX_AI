"""Experimental causal CITIC local-tracking runner; no global identity or synchronization claims."""
import argparse
import json
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter
from ai_engine.async_video import iter_camera_frames
from ai_engine.camera_clock import CameraClock, SyncStatus
from ai_engine.local_tracker import LocalTracker

CAMERAS = ('HallSeg', 'HallWide', 'PC', 'PF', 'Showroom')


def run(session_dir, model_path, emit, max_frames=None, interval=1, tracker_factory=LocalTracker):
    if interval < 1 or (max_frames is not None and max_frames < 1):
        raise ValueError('interval and frame limit must be positive')
    session = Path(session_dir)
    paths = {name: session / f'{name}.mp4' for name in CAMERAS}
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f'missing camera recordings: {missing}')
    start = perf_counter()
    trackers = {name: tracker_factory(name, model_path=model_path, tracker_type='botsort') for name in CAMERAS}
    frames = {name: iter_camera_frames(paths[name], CameraClock(name, 'HallWide', SyncStatus.UNKNOWN)) for name in CAMERAS}
    counts = {name: 0 for name in CAMERAS}
    active = set(CAMERAS)
    try:
        while active:
            for name in CAMERAS:
                if name not in active:
                    continue
                try:
                    frame = next(frames[name])
                except StopIteration:
                    emit({'type':'end_of_stream','session':session.name,'camera_id':name})
                    active.remove(name)
                    continue
                counts[name] += 1
                if frame.frame_index % interval == 0 and not frame.duplicate:
                    tracks = trackers[name].track(frame.image)
                    emit({'type':'observations', 'session':session.name, 'camera_id':name,
                          'frame_id':frame.frame_index, 'camera_time_s':frame.camera_time_s,
                          'global_time_s':None, 'sync_status':'UNKNOWN',
                          'detections':[{'local_track_id':t.local_track_id,'bbox_xyxy':list(t.bbox_xyxy),'confidence':t.confidence} for t in tracks]})
                if max_frames is not None and counts[name] >= max_frames:
                    active.remove(name)
    finally:
        for stream in frames.values():
            stream.close()
    return {'decoded_frames':counts, 'elapsed_s':round(perf_counter()-start,3), 'sync_status':'UNKNOWN'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session-dir', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--max-frames', type=int)
    parser.add_argument('--interval', type=int, default=1)
    args = parser.parse_args()
    def emit(event):
        print(json.dumps(event), flush=True)
    report = run(args.session_dir, args.model, emit, args.max_frames, args.interval)
    print(json.dumps({'type':'summary', **report}), flush=True)


if __name__ == '__main__':
    main()
