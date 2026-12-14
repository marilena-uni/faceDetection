
import cv2
import numpy as np
import time

# --------------------------------------------------
# Configuration
# --------------------------------------------------

duration = 10 # seconds

# Load Haar Cascade classifier
base_path = "/home/arisadam/CESE/first_year/Q2/Reconfigurable_Computing_Design/Lab/FaceTron/repo/faceDetection"
file = "haarcascade_frontalface_default.xml"
cascade_path = base_path + "/" + file

face_cascade = cv2.CascadeClassifier(cascade_path)

if face_cascade.empty():
    raise RuntimeError("Could not load Haar Cascade XML file.")

capture = cv2.VideoCapture(0)

if not capture.isOpened():
    raise RuntimeError("Could not open webcam.")
    

# Performance counters
frame_count = 0
total_faces = 0

start = time.perf_counter()

# --------------------------------------------------
# Main processing loop
# --------------------------------------------------

while time.perf_counter() - start < duration:

    # 1. Capture frame from HDMI input
    ret, inframe = capture.read()

    if ret:    
        try:
            # 2. Convert input frame to grayscale
            grayscale = cv2.cvtColor(
                inframe,
                cv2.COLOR_BGR2GRAY
            )

            # 3. Detect faces
            faces = face_cascade.detectMultiScale(
                grayscale,
                scaleFactor=1.3,
                minNeighbors=5
            )

            total_faces += len(faces)

            # 4. Draw rectangles on the original frame
            result = inframe.copy()

            for (x, y, w, h) in faces:

                cv2.rectangle(
                    result,
                    (x, y),
                    (x + w, y + h),
                    (255, 255, 0),
                    2)
                
                result[y:y+h, x:x+h] = (0,0,0)

            # 5. Send processed frame to HDMI output
            cv2.imshow("result", result)
            cv2.waitKey(1)
            frame_count += 1
        finally:
            continue



# --------------------------------------------------
# Performance statistics
# --------------------------------------------------

elapsed = time.perf_counter() - start

fps = frame_count / elapsed

capture.release()
cv2.destroyAllWindows()

print("--------------------------------")
print(f"Frames processed: {frame_count}")
print(f"Execution time:   {elapsed:.2f} seconds")
print(f"Average FPS:      {fps:.2f}")
print(f"Total faces:      {total_faces}")
print("--------------------------------")
