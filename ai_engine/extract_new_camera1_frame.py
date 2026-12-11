"""Export a frame from the replacement Camera 1 recording for annotation."""
from pathlib import Path
import cv2

source = Path("sample-videos/cam1-new.mp4")
target = Path("sample-videos/cam1-new-calibration-frame.png")
if target.exists():
    raise FileExistsError(f"Will not overwrite existing frame: {target}")
capture = cv2.VideoCapture(str(source))
if not capture.isOpened():
    raise RuntimeError(f"Cannot open {source}")
ok, frame = capture.read()
capture.release()
if not ok or not cv2.imwrite(str(target), frame):
    raise RuntimeError(f"Cannot extract a frame from {source}")
print(f"Saved {target}, {frame.shape[1]} x {frame.shape[0]} pixels, frame 0")
