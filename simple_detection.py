#!/usr/bin/env python3
"""
Simple Landing Zone Detection Script for Raspberry Pi
Minimal version - easy to understand and modify
"""

import cv2
from picamera2 import Picamera2
from ultralytics import YOLO
import time

# Configuration
MODEL_PATH = "best.pt"  # Change this to your model path
CONFIDENCE = 0.25       # Detection confidence threshold
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480

print("Loading model...")
model = YOLO(MODEL_PATH)

print("Starting camera...")
picam2 = Picamera2()
config = picam2.create_preview_configuration(
    main={"size": (CAMERA_WIDTH, CAMERA_HEIGHT), "format": "RGB888"}
)
picam2.configure(config)
picam2.start()
time.sleep(2)  # Camera warm-up

print("Starting detection... Press 'q' to quit")

frame_count = 0

try:
    while True:
        # Capture frame
        frame = picam2.capture_array()

        # Run detection
        results = model.predict(frame, conf=CONFIDENCE, verbose=False)

        # Draw results on frame
        annotated_frame = results[0].plot()

        # Convert RGB to BGR for OpenCV display
        display_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_RGB2BGR)

        # Add frame counter
        frame_count += 1
        cv2.putText(display_frame, f"Frame: {frame_count}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # Show the frame
        cv2.imshow('Landing Zone Detection', display_frame)

        # Print detection info
        num_detections = len(results[0].boxes) if results[0].boxes is not None else 0
        if num_detections > 0:
            print(f"Frame {frame_count}: {num_detections} landing zone(s) detected")

        # Check for quit key
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

except KeyboardInterrupt:
    print("\nStopped by user")

finally:
    print("Cleaning up...")
    cv2.destroyAllWindows()
    picam2.stop()
    print("Done!")
