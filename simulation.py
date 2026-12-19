"""Deterministic landmark fixtures shared by the demo and regression tests."""
from gesture_recognition import Point3D

POSES = ('open_palm', 'peace_sign', 'thumbs_up', 'pointing', 'pinch', 'fist',
         'two_finger_scroll', 'three_finger_toggle')

def synthetic_hand(pose):
    points = [Point3D(.5, .85) for _ in range(21)]
    # Geometric fixtures, not camera samples or measured recognition benchmarks.
    for base, x in ((5,.38),(9,.49),(13,.60),(17,.70)):
        for offset, y in enumerate((.60,.49,.39,.28)):
            points[base+offset] = Point3D(x,y)
    points[1:5] = [Point3D(.42,.76), Point3D(.33,.70), Point3D(.25,.65), Point3D(.16,.60)]
    extended = {
        'open_palm': {5,9,13,17}, 'peace_sign': {5,9}, 'thumbs_up': set(),
        'pointing': {5}, 'pinch': {5,9}, 'fist': set(),
        'two_finger_scroll': {5,9}, 'three_finger_toggle': {5,9,13},
    }[pose]
    for base in (5,9,13,17):
        if base not in extended:
            x = points[base].x
            points[base+1:base+4] = [Point3D(x,.55),Point3D(x,.65),Point3D(x,.73)]
    if pose != 'open_palm':
        points[1:5] = [Point3D(.44,.76),Point3D(.44,.70),Point3D(.45,.65),Point3D(.46,.74)]
    if pose == 'thumbs_up':
        points[2:5] = [Point3D(.30,.65),Point3D(.30,.49),Point3D(.30,.32)]
    if pose == 'pinch':
        points[4] = Point3D(.385,.285)
    if pose == 'two_finger_scroll':
        points[8] = Point3D(.46,.28)
        points[12] = Point3D(.50,.28)
    return points


def render_demo(pose, width=800, height=600, draw_landmarks=True):
    import cv2
    import numpy as np
    from hand_tracking import HandTracker
    frame = np.full((height,width,3), (22,18,14), np.uint8)
    frame[::40] = (35,30,25)
    frame[:,::40] = (35,30,25)
    points = synthetic_hand(pose)
    if draw_landmarks:
        pixels = [(int(p.x*width), int(p.y*height), 0) for p in points]
        HandTracker._draw_futuristic_landmarks(None, frame, pixels, (100,120,width-130,height-65), 'Synthetic', 1.)
    cv2.putText(frame, 'SIMULATION / NO COMPUTER ACTIONS', (24,36), cv2.FONT_HERSHEY_SIMPLEX,.6,(170,215,235),1,cv2.LINE_AA)
    cv2.putText(frame, pose.replace('_',' ').upper(), (24,height-25), cv2.FONT_HERSHEY_SIMPLEX,.65,(212,182,6),2,cv2.LINE_AA)
    return frame, points
