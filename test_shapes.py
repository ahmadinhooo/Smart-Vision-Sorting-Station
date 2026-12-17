"""Live camera shape prediction (requires train_shapes.py first)."""
import cv2
import joblib
from vision import roi
from shape_vision import camera_features


def main():
    model = joblib.load("shape_model.pkl")
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        raise RuntimeError("USB camera could not be opened")
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                break
            feat = camera_features(frame)
            label = "No clear object"
            if feat is not None:
                label = str(model.predict([feat])[0])
            cv2.putText(frame, label, (10, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            cv2.imshow("Live shape prediction: q to quit", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
