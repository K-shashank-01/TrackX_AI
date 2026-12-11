"""Export the first frame of each supplied camera recording for annotation."""
from pathlib import Path
import cv2

for camera in range(1, 4):
    source = Path(f"sample-videos/cam{camera}-new.mp4")
    target = Path(f"sample-videos/calibration-camera-{camera}.jpg")
    if target.exists():
        print(f"Preserved existing {target}")
        continue
    capture = cv2.VideoCapture(str(source))
    success, frame = capture.read()
    capture.release()
    if not success or not cv2.imwrite(str(target), frame):
        raise RuntimeError(f"Could not export frame from {source}")
    print(f"Saved {target}")
