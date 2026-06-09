import cv2
from cvzone.HandTrackingModule import HandDetector
import numpy as np
import time




imgSize = 300

counter = 0
folder = "DATA/J"
offset = 8


capture = cv2.VideoCapture(0)
detector = HandDetector(maxHands=1)

while True:
    success, img = capture.read()

    if not success:
        print("Failed to capture image. Exiting...")
        break

    hands, img = detector.findHands(img)
    if hands:
        hand = hands[0]
        x, y, w, h = hand['bbox']  # Bounding box around the hand

   # for hand accordance bound box
        imgCrop = img[y-offset:y + h+offset, x-offset:x + w+offset]
   # for colored box
        imgWhite = np.ones((imgSize, imgSize, 3), np.uint8) * 255

        # Get dimensions of the cropped image
        imgCropShape = imgCrop.shape


        aspectRatio = h / w

        if aspectRatio > 1:
            # Height is greater, fit by height
            k = imgSize / h
            newWidth = int(w * k)
            resizedCrop = cv2.resize(imgCrop, (newWidth, imgSize))
            widthGap = (imgSize - newWidth) // 2
            imgWhite[:, widthGap:widthGap + newWidth] = resizedCrop
        else:
            # Width is greater, fit by width
            k = imgSize / w
            newHeight = int(h * k)
            resizedCrop = cv2.resize(imgCrop, (imgSize, newHeight))
            heightGap = (imgSize - newHeight) // 2
            imgWhite[heightGap:heightGap + newHeight, :] = resizedCrop


        cv2.imshow("Image White", imgWhite)
        #scv2.imshow("Image Crop", imgCrop)

    # Display original frame
    cv2.imshow("Image", img)


    key = cv2.waitKey(1)
    if key == ord("s"):
        counter += 1
        cv2.imwrite(f'{folder}/Image_{time.time()}.jpg', imgWhite)
        print(f"Image saved: {counter}")

    if key == ord("q"):
        break


capture.release()
cv2.destroyAllWindows()
