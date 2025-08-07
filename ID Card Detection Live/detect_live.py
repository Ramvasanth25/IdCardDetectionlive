import cv2
from ultralytics import YOLO

# Load your trained YOLOv8 model
model = YOLO("best.pt")  # Replace with your model path if needed

# Open default webcam (0), change to 1 if using external webcam
cap = cv2.VideoCapture(0)

# Set webcam resolution (optional)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1000)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 600)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Run inference
    results = model(frame, stream=True)

    # Draw results
    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])  # Bounding box coords
            conf = float(box.conf[0])              # Confidence
            cls = int(box.cls[0])                  # Class ID
            label = model.names[cls]               # Class name

            # Draw bounding box and label
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"{label} {conf:.2f}", 
                        (x1, y1 - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 
                        0.8, (0, 255, 0), 2)

    # Display the output frame
    cv2.imshow("Live ID Card Detection", frame)

    # Press 'q' to quit
    if cv2.waitKey(1) == ord('q'):
        break

# Release webcam and close window
cap.release()
cv2.destroyAllWindows()
