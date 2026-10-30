
import os
import sys

import cv2
import matplotlib.pyplot as plt
import numpy as np

# 1. Siapkan gambar (JPG/PNG)

# Secara bawaan, gambar dan folder hasil dicari/dibuat di folder yang sama
folder_skrip = os.path.dirname(os.path.abspath(__file__))
path_gambar = sys.argv[1] if len(sys.argv) > 1 else os.path.join(folder_skrip, "0100.jpg")
out_dir = sys.argv[2] if len(sys.argv) > 2 else os.path.join(folder_skrip, "hasil_transformasi")
os.makedirs(out_dir, exist_ok=True)

img = cv2.imread(path_gambar)
if img is None:
    raise FileNotFoundError(f"Gambar tidak ditemukan: {path_gambar}")
h, w = img.shape[:2]
print(f"Citra asli: {w} x {h} piksel")



# 2. Translation
#    M = [[1, 0, tx],
#         [0, 1, ty]]

def translation(image, tx, ty):
    M = np.float32([[1, 0, tx],
                    [0, 1, ty]])
    hh, ww = image.shape[:2]
    return cv2.warpAffine(image, M, (ww, hh))



# 3. Scaling
#    M = [[sx, 0, 0],
#         [0, sy, 0]]
#    Ukuran keluaran = (w*sx, h*sy)

def scaling(image, sx, sy=None):
    sy = sx if sy is None else sy
    hh, ww = image.shape[:2]
    M = np.float32([[sx, 0, 0],
                    [0, sy, 0]])
    new_w, new_h = int(round(ww * sx)), int(round(hh * sy))
    interp = cv2.INTER_AREA if sx < 1 else cv2.INTER_CUBIC
    return cv2.warpAffine(image, M, (new_w, new_h), flags=interp)



# 4. Rotation (terhadap pusat citra, berlawanan arah jarum jam)
#    M = [[ cos, sin, (1-cos)*cx - sin*cy],
#         [-sin, cos,  sin*cx + (1-cos)*cy]]
#    Kanvas diperbesar agar seluruh citra tetap terlihat (tidak terpotong).

def rotation(image, angle_deg):
    hh, ww = image.shape[:2]
    cx, cy = ww / 2, hh / 2
    a = np.deg2rad(angle_deg)
    cos, sin = np.cos(a), np.sin(a)
    M = np.float32([[cos, sin, (1 - cos) * cx - sin * cy],
                    [-sin, cos, sin * cx + (1 - cos) * cy]])
    # ukuran kanvas baru
    # round(…, 6) menghindari galat floating point (mis. 768.0000000001 -> 769)
    new_w = int(np.ceil(round(abs(ww * cos) + abs(hh * sin), 6)))
    new_h = int(np.ceil(round(abs(ww * sin) + abs(hh * cos), 6)))
    # geser agar pusat jatuh di tengah kanvas baru
    M[0, 2] += new_w / 2 - cx
    M[1, 2] += new_h / 2 - cy
    return cv2.warpAffine(image, M, (new_w, new_h), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))



# 5. Flip
#    Horizontal: x' = (w-1) - x   -> M = [[-1, 0, w-1], [0, 1, 0]]
#    Vertical  : y' = (h-1) - y   -> M = [[1, 0, 0], [0, -1, h-1]]

def flip_horizontal(image):
    hh, ww = image.shape[:2]
    M = np.float32([[-1, 0, ww - 1],
                    [0, 1, 0]])
    return cv2.warpAffine(image, M, (ww, hh))


def flip_vertical(image):
    hh, ww = image.shape[:2]
    M = np.float32([[1, 0, 0],
                    [0, -1, hh - 1]])
    return cv2.warpAffine(image, M, (ww, hh))


# run semua transformasi

tx, ty = 150, 100  # geser 150 px ke kanan, 100 px ke bawah

# (judul, keterangan, citra)
hasil = [
    ("Citra Asli",
     "Gambar sebelum ditransformasi",
     img),
    ("Translation",
     f"Digeser tx={tx} px (kanan), ty={ty} px (bawah)",
     translation(img, tx, ty)),
    ("Scaling 0,5x",
     "Diperkecil 50% (sx = sy = 0,5)",
     scaling(img, 0.5)),
    ("Scaling 2x",
     "Diperbesar 200% (sx = sy = 2)",
     scaling(img, 2.0)),
    ("Rotation 45°",
     "Diputar 45° berlawanan jarum jam terhadap pusat citra",
     rotation(img, 45)),
    ("Rotation 90°",
     "Diputar 90° berlawanan jarum jam",
     rotation(img, 90)),
    ("Rotation 180°",
     "Diputar 180° (terbalik atas-bawah dan kiri-kanan)",
     rotation(img, 180)),
    ("Horizontal Flip",
     "Dicerminkan terhadap sumbu vertikal (kiri ↔ kanan)",
     flip_horizontal(img)),
    ("Vertical Flip",
     "Dicerminkan terhadap sumbu horizontal (atas ↔ bawah)",
     flip_vertical(img)),
]

# Simpan tiap hasil sebagai file terpisah
nama_file = ["00_asli", "01_translation", "02_scaling_0.5", "03_scaling_2",
             "04_rotation_45", "05_rotation_90", "06_rotation_180",
             "07_flip_horizontal", "08_flip_vertical"]
for nama, (judul, ket, citra) in zip(nama_file, hasil):
    cv2.imwrite(os.path.join(out_dir, nama + ".jpg"), citra,
                [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"{judul:<18} -> ukuran {citra.shape[1]} x {citra.shape[0]}")


# 6. Tampilkan citra asli dan seluruh hasil transformasi
#    dalam SATU figure, masing-masing dengan judul dan keterangan.

fig, axes = plt.subplots(3, 3, figsize=(18, 13), facecolor="#111")
for ax, (judul, ket, citra) in zip(axes.ravel(), hasil):
    ax.imshow(cv2.cvtColor(citra, cv2.COLOR_BGR2RGB))
    ax.set_title(judul, color="white", fontsize=13, fontweight="bold")
    ax.set_xlabel(f"{ket}\nUkuran: {citra.shape[1]} × {citra.shape[0]} px",
                  color="#cccccc", fontsize=10)
    ax.tick_params(colors="gray", labelsize=7)
    for sp in ax.spines.values():
        sp.set_color("#444")
fig.suptitle("Transformasi Geometri Citra", color="white", fontsize=17)
fig.subplots_adjust(left=0.04, right=0.98, top=0.93, bottom=0.07,
                    hspace=0.55, wspace=0.18)
gabungan = os.path.join(out_dir, "semua_hasil.png")
plt.savefig(gabungan, dpi=110, facecolor=fig.get_facecolor())
print("Gambar gabungan:", gabungan)

plt.show()
