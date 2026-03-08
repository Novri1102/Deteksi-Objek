import cv2
import numpy as np

# buka kamera
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # resize supaya proses lebih stabil
    frame = cv2.resize(frame, (640,480))

    # ubah ke grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # blur untuk mengurangi noise
    blur = cv2.GaussianBlur(gray,(7,7),0)

    # threshold memisahkan objek dari background
    _, thresh = cv2.threshold(blur, 80,255,cv2.THRESH_BINARY_INV)

    # operasi morfologi agar objek lebih jelas
    kernel = np.ones((5,5),np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

    # mencari kontur
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    jumlah = 0

    for cnt in contours:

        area = cv2.contourArea(cnt)

        # ukuran area disesuaikan dengan kecambah sawit
        if 1000 < area < 12000:

            x,y,w,h = cv2.boundingRect(cnt)

            cv2.rectangle(frame,(x,y),(x+w,y+h),(0,255,0),2)

            jumlah += 1

    # tampilkan jumlah kecambah
    cv2.putText(frame,
                f"Jumlah Kecambah: {jumlah}",
                (20,40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0,0,255),
                3)

    cv2.imshow("Deteksi Kecambah Sawit",frame)
    cv2.imshow("Threshold",thresh)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()