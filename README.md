# 📸 Background Remover & Image Upscaler 🚀

Aplikasi desktop Python dengan Graphical User Interface (GUI) yang mempermudah Anda untuk menghapus background gambar dan meningkatkan resolusi (upscale) gambar hingga 2x. Dilengkapi dengan fitur batch processing, Anda dapat memproses banyak gambar sekaligus dengan mudah.

## ✨ Fitur Unggulan

- **Hapus Background**: Menggunakan model AI U-2-Net untuk akurasi yang sangat tinggi. Hasilkan gambar dengan background transparan secara profesional.
- **Upscale 2x**: Tingkatkan resolusi gambar hingga 2x lipat tanpa kehilangan kualitas, ideal untuk memperjelas detail atau mencetak gambar berukuran besar.
- **Batch Processing**: Hemat waktu dengan memproses banyak file sekaligus. Cukup tambahkan folder atau beberapa file, dan biarkan aplikasi bekerja.
- **Antarmuka Intuitif**:
    - **Drag & Drop**: Cukup seret file atau folder gambar ke dalam jendela aplikasi untuk memulai.
    - **Progress Bar**: Lacak kemajuan pemrosesan secara real-time untuk setiap file dan keseluruhan proses.
- **Opsi Output Fleksibel**:
    - Simpan sebagai **PNG** dengan background transparan.
    - Simpan sebagai **JPG** dengan background putih.
- **Logging**: Semua aktivitas pemrosesan tercatat secara otomatis ke dalam file log untuk referensi di kemudian hari.

---

## 🛠️ Instalasi

### Prasyarat

Pastikan Anda sudah menginstal **Python 3.x** di sistem Anda.

### Langkah-langkah

1.  **Unduh Aplikasi**:
    - Clone repository ini menggunakan Git:
      ```bash
      git clone <URL_REPOSITORY_ANDA>
      ```
    - Atau, unduh file `bg_remover_app.py` dan simpan di direktori lokal Anda.

2.  **Siapkan Environment**:
    - Sangat disarankan untuk membuat virtual environment untuk mengisolasi dependensi proyek:
      ```bash
      python -m venv venv
      ```
    - Aktifkan virtual environment:
      - **Windows**:
        ```bash
        venv\Scripts\activate
        ```
      - **Mac / Linux**:
        ```bash
        source venv/bin/activate
        ```

3.  **Instal Dependensi**:
    - Instal semua library Python yang dibutuhkan dengan satu perintah:
      ```bash
      pip install PySide6 Pillow numpy opencv-python rembg onnxruntime
      ```

---

## 🚀 Cara Penggunaan

1.  **Jalankan Aplikasi**:
    ```bash
    python bg_remover_app.py
    ```

2.  **Tambah Gambar**:
    - Klik tombol "Tambah File" untuk memilih gambar.
    - Atau, seret dan jatuhkan file gambar atau folder langsung ke jendela aplikasi.

3.  **Pilih Opsi**:
    - Pilih opsi "Hapus Background" atau "Upscale 2x" sesuai kebutuhan.
    - Atur folder output tempat Anda ingin menyimpan hasilnya.

4.  **Mulai Pemrosesan**:
    - Klik tombol "Mulai Proses" dan tunggu hingga selesai.
    - Anda dapat memantau kemajuan melalui progress bar yang tersedia.

---

## 🤝 Kontribusi

Proyek ini bersifat open-source. Kontribusi dalam bentuk *bug reports*, *feature requests*, atau *pull requests* sangat diapresiasi!