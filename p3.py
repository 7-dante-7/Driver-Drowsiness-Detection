import cv2
import numpy as np
import dlib
from imutils import face_utils

cap = cv2.VideoCapture(0)
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")

sleep = 0
drowsy = 0
awake = 0
status = ""
color = (0, 0, 0)

def compute(ptA, ptB):
    dist = np.linalg.norm(ptA - ptB)
    return dist

def blinked(a, b, c, d, e, f):
    ver = compute(b, d) + compute(c, e)
    hori = compute(a, f)
    ear = ver / (2.0 * hori)
    
    if ear > 0.25:
        return 2
    elif ear > 0.19 and ear <= 0.25:
        return 1
    else:
        return 0

def check_lighting_condition(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    mean_intensity = np.mean(gray)
    return mean_intensity > 50  # Set threshold for poor lighting (value between 0-255)

while True:
    ret, frame = cap.read()
    
    if not ret:
        break
    
    if not check_lighting_condition(frame):
        cv2.putText(frame, "Poor Lighting Detected!", (100, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        cv2.imshow("Frame", frame)
        continue
    
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector(gray)

    if len(faces) == 0:
        cv2.putText(frame, "No Face Detected", (100, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        cv2.imshow("Frame", frame)
        continue

    for face in faces:
        x1 = face.left()
        y1 = face.top()
        x2 = face.right()
        y2 = face.bottom()
        
        face_frame = frame.copy()
        cv2.rectangle(face_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        
        landmarks = predictor(gray, face)
        landmarks = face_utils.shape_to_np(landmarks)

        if landmarks[36][0] == landmarks[39][0] or landmarks[42][0] == landmarks[45][0]:  # Check for partial visibility of eyes
            cv2.putText(frame, "Partial Face Visibility", (100, 200), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            cv2.imshow("Frame", frame)
            continue
        
        left_blink = blinked(landmarks[36], landmarks[37], landmarks[38], landmarks[41], landmarks[40], landmarks[39])
        right_blink = blinked(landmarks[42], landmarks[43], landmarks[44], landmarks[47], landmarks[46], landmarks[45])

        if left_blink == 0 or right_blink == 0:
            sleep += 1
            drowsy = 0
            awake = 0
            if sleep > 4:
                status = "Sleeping"
                color = (255, 0, 0)
        elif left_blink == 1 or right_blink == 1:
            sleep = 0
            drowsy += 1
            awake = 0
            if drowsy > 4:
                status = "Drowsy"
                color = (0, 0, 255)
        else:
            drowsy = 0
            sleep = 0
            awake += 1
            if awake > 4:
                status = "Awake"
                color = (0, 255, 0)

        cv2.putText(frame, status, (100, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)

        for n in range(0, 68):
            (x, y) = landmarks[n]
            cv2.circle(face_frame, (x, y), 1, (255, 255, 255), -1)
    
    cv2.imshow("Frame", frame)
    cv2.imshow("Result of detector", face_frame)

    key = cv2.waitKey(1)
    if key == 27:
        break

cap.release()
cv2.destroyAllWindows()
