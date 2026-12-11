from pathlib import Path
import cv2
import numpy as np

rows = []
for path in sorted(Path('sample-videos').glob('cam*-new.mp4')):
    capture = cv2.VideoCapture(str(path))
    row = []
    for second in (0, 5, 10, 15, 20):
        capture.set(cv2.CAP_PROP_POS_MSEC, second * 1000)
        ok, frame = capture.read()
        frame = cv2.resize(frame, (384, 216)) if ok else np.zeros((216, 384, 3), np.uint8)
        cv2.putText(frame, f'{path.stem} {second}s', (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 255, 255), 2)
        row.append(frame)
    rows.append(np.hstack(row))
    capture.release()
cv2.imwrite('sample-videos/calibration-contact-sheet.jpg', np.vstack(rows))
