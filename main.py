from time import sleep, perf_counter
import cv2
import joblib
from gpiozero import Motor, DistanceSensor, Servo
from vision import roi, features

THRESHOLD_CM = 10  # provisional; calibrate before use
CLEAR_CM = 15
POSITIONS = {'red': -0.5, 'blue': 0.0, 'yellow': 0.5}

def main():
    model = joblib.load('sorting_model.pkl')
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError('Camera unavailable')
    try:
        with Motor(17, 27, pwm=False) as left, \
             Motor(22, 23, pwm=False) as right, \
             DistanceSensor(echo=25, trigger=24) as sensor, \
             Servo(18, initial_value=None) as servo:
            armed = True
            enabled = False  # press m to enable feed motors
            label = 'Waiting'
            try:
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    distance = sensor.distance * 100
                    if distance >= CLEAR_CM:
                        armed = True
                    if distance <= THRESHOLD_CM:
                        left.stop(); right.stop()
                        if armed:
                            start = perf_counter()
                            color = str(model.predict([features(roi(frame))])[0])
                            elapsed = (perf_counter()-start)*1000
                            label = f'{color}: {elapsed:.1f} ms'
                            print(label, 'distance:', round(distance, 1))
                            servo.value = POSITIONS[color]
                            sleep(0.5)
                            servo.mid(); sleep(0.3); servo.detach()
                            armed = False
                    elif enabled and distance >= CLEAR_CM:
                        left.forward(); right.forward()
                    else:
                        left.stop(); right.stop()
                    cv2.putText(frame, label, (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
                    cv2.imshow('Sorting station', frame)
                    key = cv2.waitKey(1) & 255
                    if key == ord('q'):
                        break
                    if key == ord('m'):
                        enabled = not enabled
                        if not enabled:
                            left.stop(); right.stop()
            finally:
                left.stop(); right.stop(); servo.detach()
    finally:
        cap.release(); cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
