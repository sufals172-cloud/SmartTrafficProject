from ultralytics import YOLO
import cv2
import os

print("Starting Smart Traffic AI...")

# Load YOLO model
model = YOLO("yolov8n.pt")

# Create output folder
os.makedirs("output", exist_ok=True)

# Open video
video_files = [f for f in os.listdir("input") if f.endswith(".mp4")]

if len(video_files) == 0:
    print("No video found in input folder.")
    exit()

print("\nAvailable Videos:")
for i, video in enumerate(video_files):
    print(f"{i+1}. {video}")

choice = int(input("Select video number: "))

selected_video = video_files[choice - 1]
video_path = os.path.join("input", selected_video)

print("Processing:", selected_video)

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Error: Could not open video.")
    exit()

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

print("Original FPS:", fps)
print("Total Frames:", total_frames)

if fps <= 1:
    fps = 25

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter("output/processed_video.mp4", fourcc, fps, (width, height))

while True:
    ret, frame = cap.read()

    if not ret:
        print("Finished processing video.")
        break

    # Run YOLO detection
    results = model(frame, verbose=False)

    annotated_frame = frame.copy()

    # Draw detections
    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            cls = int(box.cls[0])

            label = model.names[cls]

            # Draw rectangle
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # Draw label
            text = f"{label} {conf:.2f}"
            cv2.putText(
                annotated_frame,
                text,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

    # Write frame to output video
    out.write(annotated_frame)

    # Optional: show live preview
    cv2.imshow("Smart Traffic AI", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
out.release()
cv2.destroyAllWindows()

print("Processing Complete. Check output folder.")