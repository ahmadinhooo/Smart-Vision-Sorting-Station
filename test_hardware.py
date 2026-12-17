from gpiozero import Motor, DistanceSensor, Servo
from time import sleep
import argparse
import cv2

p = argparse.ArgumentParser()
p.add_argument('part', choices=['motors','distance','servo','camera'])
part = p.parse_args().part
if part == 'motors':
    with Motor(17,27,pwm=False) as a, Motor(22,23,pwm=False) as b:
        try:
            for x,y in [(1,1),(-1,-1),(1,-1),(-1,1)]:
                a.value=x; b.value=y; sleep(1)
                a.stop(); b.stop(); sleep(0.5)
        finally:
            a.stop(); b.stop()
elif part == 'distance':
    with DistanceSensor(echo=25,trigger=24) as sensor:
        for _ in range(20):
            print(round(sensor.distance*100,2), 'cm'); sleep(0.5)
elif part == 'servo':
    with Servo(18,initial_value=None) as servo:
        for v in [0,-0.5,0.5,0]:
            servo.value=v; sleep(1)
        servo.detach()
else:
    cap=cv2.VideoCapture(0)
    try:
        while True:
            ok,frame=cap.read()
            if not ok: break
            cv2.imshow('Camera test',frame)
            if cv2.waitKey(1)&255==ord('q'): break
    finally:
        cap.release(); cv2.destroyAllWindows()
