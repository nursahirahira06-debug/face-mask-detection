# Face Mask Detection System

Aplikasi Streamlit untuk tugas Pemrograman Visual II. OpenCV mendeteksi wajah menggunakan Haar Cascade; model image classification dari Hugging Face mengklasifikasikan crop wajah menjadi masker / tidak memakai masker.

## Jalankan lokal

1. Install Python 3.10 atau 3.11.
2. Buka terminal di folder proyek dan jalankan:

```bash
pip install -r requirements.txt
streamlit run app.py
```

3. Buka alamat lokal yang muncul (biasanya `http://localhost:8501`).
4. Upload foto atau gunakan kamera.

Model diunduh otomatis saat pertama kali dijalankan, jadi perlu internet dan proses pertama dapat lebih lama.

## Deploy Streamlit Cloud

1. Upload folder/file proyek ke repository GitHub.
2. Di Streamlit Community Cloud, pilih repository, branch, dan `app.py` sebagai Main file.
3. Deploy. Pastikan `requirements.txt` berada di root repository.

## Catatan model
Model yang digunakan: `prithivMLmods/Face-Mask-Detection` di Hugging Face. Model card melaporkan evaluasi accuracy 96.14% pada dataset evaluasi yang disebutkan oleh pembuat model; angka tersebut bukan jaminan hasil pada semua foto. Aplikasi ini untuk demonstrasi akademik, bukan penegakan aturan atau keputusan kesehatan.
