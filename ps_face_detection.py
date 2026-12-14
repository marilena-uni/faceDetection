
import cv2
import numpy as np
import time

# --------------------------------------------------
# Configuration
# --------------------------------------------------

duration = 5  # seconds

# Load Haar Cascade classifier
cascade_path = "~/xilinx/haarcascade_frontalface_default.xml"
face_cascade = cv2.CascadeClassifier(cascade_path)

if face_cascade.empty():
    raise RuntimeError("Could not load Haar Cascade XML file.")

# Get HDMI resolution
height = hdmi_in.mode.height
width = hdmi_in.mode.width

print(f"HDMI resolution: {width}x{height}")

# Performance counters
frame_count = 0
total_faces = 0

start = time.perf_counter()

# --------------------------------------------------
# Main processing loop
# --------------------------------------------------

while time.perf_counter() - start < duration:

    # 1. Capture frame from HDMI input
    inframe = hdmi_in.readframe()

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
                -1
            )

        # 5. Send processed frame to HDMI output
        outframe = hdmi_out.newframe()

        np.copyto(outframe, result)

        hdmi_out.writeframe(outframe)

        frame_count += 1

    finally:
        # Release input frame buffer
        inframe.freebuffer()


# --------------------------------------------------
# Performance statistics
# --------------------------------------------------

elapsed = time.perf_counter() - start

fps = frame_count / elapsed

print("--------------------------------")
print(f"Frames processed: {frame_count}")
print(f"Execution time:   {elapsed:.2f} seconds")
print(f"Average FPS:      {fps:.2f}")
print(f"Total faces:      {total_faces}")
print("--------------------------------")
