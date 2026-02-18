# VisionGrade Pro: CIELAB Manual Engine

**VisionGrade Pro** adalah aplikasi pengolah citra digital (PCD) yang dirancang khusus untuk kebutuhan riset akademis. Aplikasi ini mengimplementasikan manipulasi warna pada ruang warna **CIELAB** dengan seluruh perhitungan transformasi matriks dan konvolusi dilakukan secara **manual** (Pure NumPy/Python), tanpa bergantung pada fungsi bawaan library pengolahan citra seperti OpenCV untuk pemrosesannya.

---

## ✨ Fitur Utama
- **Manual CIELAB Transformation:** Konversi RGB -> XYZ -> CIELAB secara manual untuk penyesuaian *Lightness* dan *Chroma* tanpa pergeseran warna (*color shift*).
- **Manual Point Processing:** Pengaturan *Exposure* dan *Contrast* dengan rumus matematis murni.
- **Manual Spatial Filter:** Fitur *Sharpening* menggunakan teknik konvolusi kernel 3x3 manual.
- **Modern Dark Glow UI:** Antarmuka gelap minimalis menggunakan CustomTkinter.
- **Live Histogram:** Visualisasi distribusi warna R, G, B secara real-time.

---

## 🚀 Panduan Instalasi

Pastikan Anda sudah menginstal **Python 3.10** atau versi yang lebih baru di sistem Anda.

### 1. Persiapan Folder
Buka terminal atau CMD, lalu masuk ke direktori proyek Anda:
```bash
cd VisionGradePro

pip install customtkinter opencv-python numpy Pillow matplotlib
python main.py
