#!/usr/bin/env python3
"""
Reflective Vest Detection — MSFE-YOLOv8
Usage:
    python detect_vest.py                          # webcam
    python detect_vest.py --source test.mp4        # video file
    python detect_vest.py --source test.mp4 --output result.mp4 --conf 0.5
"""

import argparse
import cv2
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description="Reflective Vest Detection")
    parser.add_argument("--source", type=str, default="0",
                        help="Video source: 0 for webcam, or path to .mp4 file")
    parser.add_argument("--model", type=str,
                        default="runs/detect/rv_baseline_n/weights/best.pt",
                        help="Path to trained YOLO model")
    parser.add_argument("--conf", type=float, default=0.5,
                        help="Confidence threshold")
    parser.add_argument("--output", type=str, default="output.mp4",
                        help="Output video file path")
    parser.add_argument("--show", action="store_true", default=True,
                        help="Show real-time display")
    args = parser.parse_args()

    # Determine source type
    source = 0 if args.source == "0" else args.source

    # Load model
    print(f"[INFO] Loading model: {args.model}")
    model = YOLO(args.model)
    class_name = model.names[0]  # "reflective_vest"

    # Open video source
    print(f"[INFO] Opening source: {args.source}")
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open source: {args.source}")
        return

    # Get video properties for output writer
    fps_in = cap.get(cv2.CAP_PROP_FPS)
    if fps_in <= 0:
        fps_in = 30  # default for webcam
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Output writer
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(args.output, fourcc, fps_in, (width, height))

    print(f"[INFO] Processing... Press 'q' to quit, 's' to screenshot")
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[INFO] End of video stream.")
            break

        # YOLO inference
        results = model(frame, conf=args.conf, verbose=False)

        vest_detected = False

        for result in results:
            boxes = result.boxes
            if boxes is not None and len(boxes) > 0:
                for box in boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    conf = float(box.conf[0])
                    cls = int(box.cls[0])

                    # Draw bounding box (green)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    label = f"{class_name} {conf:.2f}"
                    # Draw label background
                    (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                    cv2.rectangle(frame, (x1, y1 - lh - 6), (x1 + lw + 4, y1), (0, 255, 0), -1)
                    cv2.putText(frame, label, (x1 + 2, y1 - 4),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
                    vest_detected = True

        # Status bar at top
        if vest_detected:
            bar_color = (0, 200, 0)  # dark green
            status_text = "VEST: ON"
        else:
            bar_color = (0, 0, 200)  # dark red
            status_text = "VEST: OFF"

        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (width, 35), bar_color, -1)
        frame = cv2.addWeighted(overlay, 0.7, frame, 0.3, 0)
        cv2.putText(frame, status_text, (10, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

        # Help text at bottom
        cv2.putText(frame, "Q:quit | S:screenshot", (10, height - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

        # Show and save
        out.write(frame)
        if args.show:
            cv2.imshow("Reflective Vest Detection - MSFE-YOLOv8", frame)

        frame_count += 1

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            print("[INFO] Quit by user.")
            break
        elif key == ord("s"):
            screenshot = f"screenshot_{frame_count:05d}.png"
            cv2.imwrite(screenshot, frame)
            print(f"[INFO] Screenshot saved: {screenshot}")

    # Cleanup
    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print(f"[INFO] Done. {frame_count} frames processed. Output: {args.output}")


if __name__ == "__main__":
    main()
