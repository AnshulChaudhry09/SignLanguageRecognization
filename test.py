import cv2
from cvzone.HandTrackingModule import HandDetector
from cvzone.ClassificationModule import Classifier
import numpy as np
import os

#Configuration
imgSize = 300
offset = 20
confidence_threshold = 0.5
model_dir = r"C:\Users\Owner\PycharmProjects\SignLanguageDetection\MODEL"

#Initialize webcam and hand detector
capture = cv2.VideoCapture(0)
detector = HandDetector(maxHands=1)

#Load all models
models = []
for file in os.listdir(model_dir):
    if file.endswith(".h5"):
        model_path = os.path.join(model_dir, file)
        label_path = model_path.replace("_keras_model.h5", "_labels.txt")
        if os.path.exists(label_path):
            classifier = Classifier(model_path, label_path)
            with open(label_path, "r") as f:
                labels = [line.strip() for line in f.readlines()]
            model_name = os.path.basename(model_path)
            models.append((classifier, labels, model_name))
            print(f"[INFO] Loaded model: {model_name} with labels: {labels}")
        else:
            print(f"[WARNING] Label file missing for {model_path}")

if not models:
    print("[ERROR] No models loaded. Check model directory path and file names.")
    exit()

#Main loop
while True:
    success, img = capture.read()
    if not success:
        print("Failed to capture image. Exiting...")
        break

    imgOutput = img.copy()
    hands, img = detector.findHands(img)

    if hands:
        hand = hands[0]
        x, y, w, h = hand['bbox']
        y1, y2 = max(0, y - offset), min(img.shape[0], y + h + offset)
        x1, x2 = max(0, x - offset), min(img.shape[1], x + w + offset)
        imgCrop = img[y1:y2, x1:x2]

        imgWhite = np.ones((imgSize, imgSize, 3), np.uint8) * 255

        try:
            aspectRatio = h / w
            if aspectRatio > 1:
                k = imgSize / h
                newWidth = int(w * k)
                resizedCrop = cv2.resize(imgCrop, (newWidth, imgSize))
                widthGap = (imgSize - newWidth) // 2
                imgWhite[:, widthGap:widthGap + newWidth] = resizedCrop
            else:
                k = imgSize / w
                newHeight = int(h * k)
                resizedCrop = cv2.resize(imgCrop, (imgSize, newHeight))
                heightGap = (imgSize - newHeight) // 2
                imgWhite[heightGap:heightGap + newHeight, :] = resizedCrop

            # Run predictions across all models
            best_label = "?"
            best_confidence = -1

            for classifier, labels, model_name in models:
                predictions, index = classifier.getPrediction(imgWhite, draw=False)
                confidence = predictions[index]
                print(f"Model: {model_name} -> {labels[index]} ({confidence:.2f})")

                if confidence > best_confidence:
                    best_confidence = confidence
                    best_label = labels[index]

            print("Best Prediction:", best_label, "Confidence:", best_confidence)

            # Show label if confidence is high enough
            if best_confidence > confidence_threshold:
                textY = max(40, y - 20)
                cv2.putText(imgOutput, best_label, (x, textY),
                            cv2.FONT_HERSHEY_PLAIN, 4, (255, 0, 255), 3)

            # Draw bounding box
            cv2.rectangle(imgOutput, (x, y), (x + w, y + h), (0, 255, 0), 2)

            # Show cropped hand image
            cv2.imshow("Image White", imgWhite)

        except Exception as e:
            print(f"[ERROR] Prediction failed: {e}")

    # Show webcam image
    cv2.imshow("Image", imgOutput)

    key = cv2.waitKey(1)
    if key == ord("q"):
        break

capture.release()
cv2.destroyAllWindows()
