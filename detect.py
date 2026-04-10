from ultralytics import YOLO
import cv2

# Load pretrained model (COCO dataset)
model = YOLO("yolov8n.pt")

# Start webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Cannot access webcam")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Run detection
    results = model(frame)

    # Draw bounding boxes
    annotated_frame = results[0].plot()

    # Print detected objects
    detected_objects = []
    for box in results[0].boxes:
        cls = int(box.cls[0])
        detected_objects.append(model.names[cls])

    print("Detected:", detected_objects)

    # Show output
    cv2.imshow("YOLO Object Detection", annotated_frame)

    # Press ESC to exit
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()