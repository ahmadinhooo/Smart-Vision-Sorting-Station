from pathlib import Path
import cv2
from vision import roi, COLORS

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError('Camera unavailable')
keys = dict(zip(map(ord, 'rby'), COLORS))
try:
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        crop = roi(frame)
        cv2.imshow('Collect: r/b/y, q to quit', crop)
        key = cv2.waitKey(1) & 255
        if key == ord('q'):
            break
        if key in keys:
            folder = Path('dataset') / keys[key]
            folder.mkdir(parents=True, exist_ok=True)
            from time import time_ns
            cv2.imwrite(str(folder / f'{time_ns()}.jpg'), crop)
            print(keys[key], len(list(folder.glob('*.jpg'))))
finally:
    cap.release()
    cv2.destroyAllWindows()
