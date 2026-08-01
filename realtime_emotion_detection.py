import json
import os
import cv2
import numpy as np
import torch
import torch.nn as nn

MODEL_PATH = "best_emotion_model.pth"
CLASS_INDICES_PATH = "class_indices.json"
IMG_SIZE = 48

EMOTION_COLORS = {
    "angry": (0, 0, 255),
    "disgust": (0, 128, 0),
    "fear": (255, 0, 255),
    "happy": (0, 255, 255),
    "neutral": (200, 200, 200),
    "sad": (255, 0, 0),
    "surprise": (0, 165, 255),
}


class EmotionCNN(nn.Module):

    def __init__(self, num_classes=7):
        super(EmotionCNN, self).__init__()

        self.block1 = nn.Sequential(
            nn.Conv2d(1, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout(0.25),
        )

        self.block2 = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout(0.3),
        )

        self.block3 = nn.Sequential(
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout(0.35),
        )

        self.block4 = nn.Sequential(
            nn.Conv2d(256, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout(0.4),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512 * 3 * 3, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.classifier(x)
        return x


def load_labels(path: str):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"'{path}' not found."
        )
    with open(path, "r", encoding="utf-8") as f:
        class_indices = json.load(f) 
    return {v: k for k, v in class_indices.items()}


def main():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"'{MODEL_PATH}' not found."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(device)

    labels_map = load_labels(CLASS_INDICES_PATH)
    print(labels_map)

    model = EmotionCNN(num_classes=len(labels_map)).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    cap = cv2.VideoCapture(0) 
    if not cap.isOpened():
        raise RuntimeError("camera can not be opened")


    while True:
        ret, frame = cap.read()
        if not ret:
            print("Frame could not be read, stopping.")
            break

        frame = cv2.flip(frame, 1)  # mirror effect
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(60, 60),
        )

        for (x, y, w, h) in faces:
            face_roi = gray[y : y + h, x : x + w]
            face_roi = cv2.resize(face_roi, (IMG_SIZE, IMG_SIZE))
            face_roi = face_roi.astype("float32") / 255.0
            face_roi = (face_roi - 0.5) / 0.5  
            tensor = torch.from_numpy(face_roi).unsqueeze(0).unsqueeze(0).to(device)  # (1,1,48,48)

            with torch.no_grad():
                outputs = model(tensor)
                probs = torch.softmax(outputs, dim=1)[0]
                class_idx = int(torch.argmax(probs).item())
                confidence = float(probs[class_idx].item()) * 100

            emotion = labels_map[class_idx]
            color = EMOTION_COLORS.get(emotion, (0, 255, 0))
            label_text = f"{emotion} {confidence:.1f}%"

            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

            (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            cv2.rectangle(frame, (x, y - th - 12), (x + tw + 4, y), color, -1)
            cv2.putText(
                frame,
                label_text,
                (x + 2, y - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 0),
                2,
            )

        cv2.imshow("Emotion Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
