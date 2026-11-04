import cv2
import numpy as np
import os

# Simpan foto dengan nama foto1.png dan foto2.jpg di folder yang sama dengan script ini.
# Koordinat poligon disesuaikan dengan dua foto tugas yang digunakan.
DATA = [
    ("foto1.png", "hasil_foto1.png", np.array([
        [235,350],[305,342],[395,355],[490,365],[585,390],[675,410],
        [715,450],[690,490],[625,515],[555,535],[475,565],[395,590],
        [330,570],[285,525],[245,465],[220,410]
    ], dtype=np.int32)),
    ("foto2.jpg", "hasil_foto2.png", np.array([
        [785,1030],[835,985],[900,965],[980,970],[1050,985],[1135,1015],
        [1220,1055],[1280,1110],[1265,1170],[1200,1215],[1095,1235],
        [985,1225],[900,1190],[835,1145],[790,1090]
    ], dtype=np.int32))
]

for input_name, output_name, polygon in DATA:
    image = cv2.imread(input_name)
    if image is None:
        print(f"File tidak ditemukan: {input_name}")
        continue

    height, width = image.shape[:2]
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, [polygon], 255)

    # Perapian hasil masking dengan operasi morfologi
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9,9), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3,3), np.uint8))

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    result = image.copy()

    # Area hasil segmentasi diberi warna merah transparan
    red = np.zeros_like(image)
    red[:] = (0, 0, 255)
    result = np.where(mask[:, :, None] > 0,
                      cv2.addWeighted(image, 0.72, red, 0.28, 0),
                      image)

    if contours:
        contour = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(contour)
        cv2.drawContours(result, [contour], -1, (0,0,255), 4)
        cv2.rectangle(result, (x,y), (x+w,y+h), (0,255,255), 2)
        cv2.putText(result, "POTHOLE DETECTED", (x, max(30,y-10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)

    cv2.imwrite(output_name, result)
    cv2.imwrite(output_name.replace(".png", "_mask.png"), mask)
    print(f"Hasil tersimpan: {output_name}")
