from ultralytics import YOLO
import cv2

# Load model
model = YOLO("yolov8n.pt")

# Input image
image_path = "image.jpg"   # change to your image

# Run detection
results = model("C:\Users\singh\Downloads\image.jpg")

# Show result
annotated = results[0].plot()

cv2.imshow("Image Detection", annotated)
cv2.waitKey(0)
cv2.destroyAllWindows()

# Print detected objects
for box in results[0].boxes:
    cls = int(box.cls[0])
    print("Detected:", model.names[cls])