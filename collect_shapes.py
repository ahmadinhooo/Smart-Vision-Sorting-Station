"""Collect real camera samples: c=circle, s=square, t=triangle, q=quit."""
from pathlib import Path
from time import time_ns
import cv2
from vision import roi

KEYS = {ord("c"): "circle", ord("s"): "square", ord("t"): "triangle"}


def main():
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        raise RuntimeError("USB camera could not be opened")
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                break
            crop = roi(frame)
            cv2.imshow("Shapes: c / s / t to save, q to quit", crop)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key in KEYS:
                label = KEYS[key]
                folder = Path("shape_dataset") / label
                folder.mkdir(parents=True, exist_ok=True)
                path = folder / f"{time_ns()}.jpg"
                cv2.imwrite(str(path), crop)
                print("Saved", path)
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
