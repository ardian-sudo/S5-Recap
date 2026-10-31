"""
Tugas Sesi 4 - Pengolahan Citra Digital
Peningkatan Kualitas Citra: Ekualisasi Histogram + Penajaman (Unsharp Mask)
Library: imageio, numpy, scipy.ndimage (matplotlib untuk menampilkan hasil di figure)
"""
import sys
import numpy as np
import imageio.v3 as iio
from scipy import ndimage
import matplotlib.pyplot as plt


def to_grayscale(img):
    """Konversi RGB ke grayscale (rumus luminansi ITU-R BT.601)."""
    if img.ndim == 2:
        return img.astype(np.uint8)
    rgb = img[..., :3].astype(np.float64)
    gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    return np.clip(gray, 0, 255).astype(np.uint8)


def equalize_histogram(gray):
    """Ekualisasi histogram secara manual menggunakan numpy."""
    # 1. Hitung histogram (frekuensi tiap level 0-255)
    hist = np.bincount(gray.ravel(), minlength=256)
    # 2. Hitung PDF (probabilitas tiap level)
    pdf = hist / gray.size
    # 3. Hitung CDF (distribusi kumulatif)
    cdf = np.cumsum(pdf)
    # 4. Pemetaan level: s = round((L-1) * CDF)
    mapping = np.round(255 * cdf).astype(np.uint8)
    # 5. Terapkan pemetaan ke setiap piksel
    return mapping[gray], hist, cdf


def sharpen(gray, sigma=2.0, amount=1.0):
    """Penajaman citra (unsharp mask) dengan scipy.ndimage.gaussian_filter."""
    g = gray.astype(np.float64)
    blurred = ndimage.gaussian_filter(g, sigma=sigma)
    result = g + amount * (g - blurred)
    return np.clip(result, 0, 255).astype(np.uint8)


def stats(name, arr):
    print(f"{name:<22} mean={arr.mean():7.2f}  std={arr.std():7.2f}  "
          f"min={arr.min():3d}  max={arr.max():3d}")


def main(path_in, path_out_prefix="hasil"):
    # Baca citra
    img = iio.imread(path_in)
    print("Ukuran citra asli :", img.shape, "| tipe:", img.dtype)

    gray = to_grayscale(img)
    equalized, hist_before, _ = equalize_histogram(gray)
    enhanced = sharpen(equalized, sigma=2.0, amount=1.0)
    hist_after = np.bincount(equalized.ravel(), minlength=256)

    print("\nStatistik citra (kontras = standar deviasi):")
    stats("Grayscale (awal)", gray)
    stats("Ekualisasi histogram", equalized)
    stats("Ekualisasi + sharpen", enhanced)

    # Simpan hasil
    iio.imwrite(f"{path_out_prefix}_grayscale.png", gray)
    iio.imwrite(f"{path_out_prefix}_ekualisasi.png", equalized)
    iio.imwrite(f"{path_out_prefix}_enhanced.png", enhanced)

    # Tampilkan perbandingan citra dan histogram
    fig, ax = plt.subplots(2, 3, figsize=(15, 7))
    ax[0, 0].imshow(gray, cmap="gray", vmin=0, vmax=255)
    ax[0, 0].set_title("Citra Awal (Grayscale)")
    ax[0, 1].imshow(equalized, cmap="gray", vmin=0, vmax=255)
    ax[0, 1].set_title("Hasil Ekualisasi Histogram")
    ax[0, 2].imshow(enhanced, cmap="gray", vmin=0, vmax=255)
    ax[0, 2].set_title("Ekualisasi + Sharpening (ndimage)")
    ax[1, 0].bar(range(256), hist_before, color="gray", width=1.0)
    ax[1, 0].set_title("Histogram Citra Awal")
    ax[1, 1].bar(range(256), hist_after, color="gray", width=1.0)
    ax[1, 1].set_title("Histogram Setelah Ekualisasi")
    ax[1, 2].bar(range(256), np.bincount(enhanced.ravel(), minlength=256),
                 color="gray", width=1.0)
    ax[1, 2].set_title("Histogram Setelah Sharpening")
    for a in ax[0]:
        a.axis("off")
    for a in ax[1]:
        a.set_xlabel("Intensitas (0-255)")
        a.set_ylabel("Jumlah piksel")
    plt.tight_layout()
    plt.savefig(f"{path_out_prefix}_perbandingan.png", dpi=110)
    print("\nFile hasil tersimpan dengan awalan:", path_out_prefix)
    plt.show()  # tampilkan hasil di jendela figure


if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else "0111.jpg"
    main(src)
