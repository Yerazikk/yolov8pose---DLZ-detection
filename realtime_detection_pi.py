#!/usr/bin/env python3
"""
Real-time Landing Zone Pose Detection for Raspberry Pi
Uses trained YOLOv8 pose model to detect landing zones from Pi Camera
"""

import cv2
import numpy as np
from picamera2 import Picamera2
from ultralytics import YOLO
import time
import argparse

class LandingZoneDetector:
    def __init__(self, model_path, confidence=0.25, camera_resolution=(640, 480)):
        """
        Initialize the landing zone detector

        Args:
            model_path: Path to trained YOLOv8 pose model (.pt file)
            confidence: Confidence threshold for detections (0-1)
            camera_resolution: Camera resolution tuple (width, height)
        """
        print("Initializing Landing Zone Detector...")

        # Load the trained model
        print(f"Loading model from: {model_path}")
        self.model = YOLO(model_path)
        self.confidence = confidence

        # Initialize Pi Camera
        print("Initializing Pi Camera...")
        self.picam2 = Picamera2()

        # Configure camera
        camera_config = self.picam2.create_preview_configuration(
            main={"size": camera_resolution, "format": "RGB888"}
        )
        self.picam2.configure(camera_config)
        self.picam2.start()

        # Warm up camera
        time.sleep(2)

        print("Initialization complete!")

    def draw_keypoints(self, frame, results):
        """
        Draw bounding boxes and keypoints on frame

        Args:
            frame: Input frame
            results: YOLO detection results

        Returns:
            Annotated frame
        """
        annotated_frame = frame.copy()

        if results[0].boxes is not None and len(results[0].boxes) > 0:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            confidences = results[0].boxes.conf.cpu().numpy()

            # Draw keypoints if available
            if results[0].keypoints is not None:
                keypoints = results[0].keypoints.xy.cpu().numpy()

                for i, (box, conf, kpts) in enumerate(zip(boxes, confidences, keypoints)):
                    # Draw bounding box
                    x1, y1, x2, y2 = map(int, box)
                    cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                    # Draw confidence
                    label = f"Landing-Zone {conf:.2f}"
                    cv2.putText(annotated_frame, label, (x1, y1 - 10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

                    # Draw keypoints (4 corners of landing zone)
                    keypoint_colors = [
                        (255, 0, 0),    # Blue - Point 1
                        (0, 255, 0),    # Green - Point 2
                        (0, 0, 255),    # Red - Point 3
                        (255, 255, 0)   # Cyan - Point 4
                    ]

                    for j, (kpt, color) in enumerate(zip(kpts, keypoint_colors)):
                        kx, ky = int(kpt[0]), int(kpt[1])
                        if kx > 0 and ky > 0:  # Check if keypoint is visible
                            # Draw keypoint circle
                            cv2.circle(annotated_frame, (kx, ky), 5, color, -1)
                            # Draw keypoint label
                            cv2.putText(annotated_frame, f"P{j+1}", (kx + 10, ky),
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

                    # Draw lines connecting keypoints to form landing zone boundary
                    for j in range(len(kpts)):
                        kpt1 = kpts[j]
                        kpt2 = kpts[(j + 1) % len(kpts)]

                        x1, y1 = int(kpt1[0]), int(kpt1[1])
                        x2, y2 = int(kpt2[0]), int(kpt2[1])

                        if x1 > 0 and y1 > 0 and x2 > 0 and y2 > 0:
                            cv2.line(annotated_frame, (x1, y1), (x2, y2), (255, 255, 0), 2)

        return annotated_frame

    def get_landing_zone_info(self, results):
        """
        Extract landing zone information from detection results

        Args:
            results: YOLO detection results

        Returns:
            List of dictionaries containing detection info
        """
        detections = []

        if results[0].boxes is not None and len(results[0].boxes) > 0:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            confidences = results[0].boxes.conf.cpu().numpy()

            if results[0].keypoints is not None:
                keypoints = results[0].keypoints.xy.cpu().numpy()

                for box, conf, kpts in zip(boxes, confidences, keypoints):
                    detection = {
                        'bbox': box,
                        'confidence': float(conf),
                        'keypoints': kpts,
                        'center': ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
                    }
                    detections.append(detection)

        return detections

    def run(self, display=True, save_output=False, output_path='output.avi'):
        """
        Run real-time detection

        Args:
            display: Whether to display the video feed
            save_output: Whether to save output video
            output_path: Path to save output video
        """
        print("\nStarting real-time detection...")
        print("Press 'q' to quit")
        print("Press 's' to save current frame")
        print("Press 'p' to pause/resume")

        # Video writer setup
        video_writer = None
        if save_output:
            fourcc = cv2.VideoWriter_fourcc(*'XVID')
            video_writer = cv2.VideoWriter(output_path, fourcc, 20.0, (640, 480))

        frame_count = 0
        paused = False
        fps_time = time.time()
        fps = 0

        try:
            while True:
                if not paused:
                    # Capture frame from Pi Camera
                    frame = self.picam2.capture_array()

                    # Run detection
                    results = self.model.predict(
                        frame,
                        conf=self.confidence,
                        verbose=False
                    )

                    # Draw annotations
                    annotated_frame = self.draw_keypoints(frame, results)

                    # Get detection info
                    detections = self.get_landing_zone_info(results)

                    # Calculate FPS
                    frame_count += 1
                    if frame_count % 10 == 0:
                        fps = 10 / (time.time() - fps_time)
                        fps_time = time.time()

                    # Add FPS and detection count to frame
                    cv2.putText(annotated_frame, f"FPS: {fps:.1f}", (10, 30),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    cv2.putText(annotated_frame, f"Detections: {len(detections)}", (10, 60),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                    # Print detection info to console
                    if len(detections) > 0:
                        print(f"\rFrame {frame_count}: {len(detections)} landing zone(s) detected", end='')
                        for i, det in enumerate(detections):
                            print(f" | Zone {i+1}: conf={det['confidence']:.2f}", end='')

                    # Save to video file
                    if save_output and video_writer is not None:
                        video_writer.write(cv2.cvtColor(annotated_frame, cv2.COLOR_RGB2BGR))

                    # Display frame
                    if display:
                        cv2.imshow('Landing Zone Detection', cv2.cvtColor(annotated_frame, cv2.COLOR_RGB2BGR))

                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF

                if key == ord('q'):
                    print("\n\nQuitting...")
                    break
                elif key == ord('s'):
                    # Save current frame
                    timestamp = time.strftime("%Y%m%d_%H%M%S")
                    filename = f"landing_zone_{timestamp}.jpg"
                    cv2.imwrite(filename, cv2.cvtColor(annotated_frame, cv2.COLOR_RGB2BGR))
                    print(f"\nFrame saved as: {filename}")
                elif key == ord('p'):
                    paused = not paused
                    if paused:
                        print("\nPaused - Press 'p' to resume")
                    else:
                        print("\nResumed")

        except KeyboardInterrupt:
            print("\n\nInterrupted by user")

        finally:
            # Cleanup
            print("Cleaning up...")
            if video_writer is not None:
                video_writer.release()
            cv2.destroyAllWindows()
            self.picam2.stop()
            print("Done!")


def main():
    parser = argparse.ArgumentParser(description='Real-time Landing Zone Detection on Raspberry Pi')
    parser.add_argument('--model', type=str, required=True,
                       help='Path to trained YOLOv8 pose model (.pt file)')
    parser.add_argument('--conf', type=float, default=0.25,
                       help='Confidence threshold (default: 0.25)')
    parser.add_argument('--resolution', type=int, nargs=2, default=[640, 480],
                       help='Camera resolution (default: 640 480)')
    parser.add_argument('--no-display', action='store_true',
                       help='Run without display (headless mode)')
    parser.add_argument('--save', action='store_true',
                       help='Save output video')
    parser.add_argument('--output', type=str, default='output.avi',
                       help='Output video path (default: output.avi)')

    args = parser.parse_args()

    # Create detector
    detector = LandingZoneDetector(
        model_path=args.model,
        confidence=args.conf,
        camera_resolution=tuple(args.resolution)
    )

    # Run detection
    detector.run(
        display=not args.no_display,
        save_output=args.save,
        output_path=args.output
    )


if __name__ == "__main__":
    main()
