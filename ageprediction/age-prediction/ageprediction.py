import cv2
import numpy as np

# ---------------------------------------
# Model files
# ---------------------------------------
face_proto = "opencv_face_detector.pbtxt"
face_model = "opencv_face_detector_uint8.pb"
age_proto = "age_deploy.prototxt"
age_model = "age_net.caffemodel"
gender_proto = "gender_deploy.prototxt"
gender_model = "gender_net.caffemodel"

# Load the networks
face_net = cv2.dnn.readNet(face_model, face_proto)
age_net = cv2.dnn.readNetFromCaffe(age_proto, age_model)
gender_net = cv2.dnn.readNetFromCaffe(gender_proto, gender_model)

# ---------------------------------------
# Constants
# ---------------------------------------
MODEL_MEAN_VALUES = (78.4263377603, 87.7689143744, 114.895847746)
age_list = ['(0-2)', '(4-6)', '(8-12)', '(15-20)','(21-24)',
            '(25-30)','(31-37)', '(38-43)', '(48-53)', '(60-100)']
gender_list = ['Male', 'Female']


# ---------------------------------------
# Detect Faces using DNN
# ---------------------------------------
def detect_faces(net, frame, conf_threshold=0.7):
    frame_height, frame_width = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(frame, 1.0, (300, 300),
                                 [104, 117, 123], False, False)
    net.setInput(blob)
    detections = net.forward()
    face_boxes = []

    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence > conf_threshold:
            x1 = int(detections[0, 0, i, 3] * frame_width)
            y1 = int(detections[0, 0, i, 4] * frame_height)
            x2 = int(detections[0, 0, i, 5] * frame_width)
            y2 = int(detections[0, 0, i, 6] * frame_height)
            face_boxes.append([x1, y1, x2, y2])
    return face_boxes


# ---------------------------------------
# Predict Age and Gender
# ---------------------------------------
def predict_age_gender(face):
    blob = cv2.dnn.blobFromImage(face, 1.0, (227, 227),
                                 MODEL_MEAN_VALUES, swapRB=False)

    # Predict Gender
    gender_net.setInput(blob)
    gender_preds = gender_net.forward()
    gender = gender_list[gender_preds[0].argmax()]

    # Predict Age
    age_net.setInput(blob)
    age_preds = age_net.forward()
    age = age_list[age_preds[0].argmax()]

    return gender, age


# ---------------------------------------
# Process a Single Image
# ---------------------------------------
def process_image(image_path):
    frame = cv2.imread(image_path)
    if frame is None:
        print(f"Error: Image not found at {image_path}")
        return

    face_boxes = detect_faces(face_net, frame)
    print(f"Detected {len(face_boxes)} face(s)")

    for (x1, y1, x2, y2) in face_boxes:
        # Dynamic margin around face box
        margin_x = int((x2 - x1) * 0.3)
        margin_y = int((y2 - y1) * 0.3)
        x1 = max(0, x1 - margin_x)
        y1 = max(0, y1 - margin_y)
        x2 = min(frame.shape[1] - 1, x2 + margin_x)
        y2 = min(frame.shape[0] - 1, y2 + margin_y)

        # Crop and resize face for prediction
        face = frame[y1:y2, x1:x2]
        face = cv2.resize(face, (227, 227))

        # Predict
        gender, age = predict_age_gender(face)
        label = f"{gender}, {age}"

        # Draw the box and label
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, label, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (0, 255, 255), 2, cv2.LINE_AA)

    cv2.imshow("Age & Gender Detection (Fixed)", frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# ---------------------------------------
# Live Webcam Detection
# ---------------------------------------
def live_age_gender_detection():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    print("Press 'q' to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        face_boxes = detect_faces(face_net, frame)

        for (x1, y1, x2, y2) in face_boxes:
            # Dynamic margin
            margin_x = int((x2 - x1) * 0.3)
            margin_y = int((y2 - y1) * 0.3)
            x1 = max(0, x1 - margin_x)
            y1 = max(0, y1 - margin_y)
            x2 = min(frame.shape[1] - 1, x2 + margin_x)
            y2 = min(frame.shape[0] - 1, y2 + margin_y)

            face = frame[y1:y2, x1:x2]
            if face.size == 0:
                continue

            face = cv2.resize(face, (227, 227))
            gender, age = predict_age_gender(face)
            label = f"{gender}, {age}"

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (0, 255, 255), 2, cv2.LINE_AA)

        cv2.imshow("Live Age & Gender Detection (Fixed)", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


# ---------------------------------------
# MAIN
# ---------------------------------------
if __name__ == "__main__":
    # Option 1: Detect from image
    #process_image("noor.jpg")

    # Option 2: Live webcam
    live_age_gender_detection()
