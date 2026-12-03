# Ulasan Fashion

Aplikasi Streamlit untuk analisis sentimen ulasan fashion. Kode di GitHub, aplikasi online di **Streamlit Community Cloud**. Tidak menggunakan Docker, Hugging Face Spaces, atau layanan inference eksternal. Model dijalankan langsung pada CPU server aplikasi.

## Model yang dipakai

- **Sentimen keseluruhan:** IndoBERTweet + Swin V2-Tiny + MCB, checkpoint S3, epoch terbaik 10 menurut output notebook yang dilampirkan. MCB dipilih oleh peneliti dengan pertimbangan stabilitas, bukan otomatis berdasarkan akurasi tertinggi.
- **Sentimen per aspek:** checkpoint IndoBERTweet ABSA yang sudah dilatih, label Negatif/Netral/Positif/Campuran. Aspek dideteksi dengan kamus yang sama dengan notebook.
- Preprocessing teks mengikuti dua tahap normalisasi notebook; gambar mengikuti RGB → autocontrast → resize 224×224 → float32/255 → normalisasi ImageNet.
- Aplikasi tidak melakukan training. Satu gambar diproses per permintaan. Model di-cache, inference tanpa gradient, dan permintaan dijalankan bergiliran untuk mengurangi puncak RAM.

## 1. Periksa checkpoint dulu — tidak perlu Run all

Buka notebook yang sudah ditambahkan fase DEPLOYMENT di bagian paling bawah. Jalankan cell pemeriksaan checkpoint. Path sumber tetap:

```text
/content/group03_lmf_manual/mcb/mcb_s3_best.pt
/content/drive/MyDrive/Dataset/best_indobertweet_aspek/
/content/drive/MyDrive/Dataset/colloquial-indonesian-lexicon.csv
/content/drive/MyDrive/Dataset/inforformal-formal-Indonesian-dictionary.tsv
```

Nama TSV mengikuti ejaan di notebook, termasuk `inforformal`. Jika nama file sebenarnya berbeda, sesuaikan sumber pada `preprocessing.py` dengan file yang memang kamu gunakan saat training; jangan mengganti kamus dengan kamus lain.

File `.ipynb` tidak membawa bobot `.pt`. `/content` Colab bersifat sementara. Jika runtime sudah diganti dan tidak ada salinan checkpoint di Drive/komputer, bobot tersebut tidak bisa dipulihkan dari tabel metrik. MCB harus dilatih ulang dari data/split yang benar jika bobot benar-benar hilang. Skrip ekspor tidak akan memulai training otomatis.

Jika salinan checkpoint ada di Drive, ubah **hanya** `DEPLOY_MCB_CHECKPOINT` pada cell deployment ke lokasi sebenarnya. Checkpoint S5 epoch 10 juga dapat digunakan bila memang itulah file yang tersedia, tetapi catat skenario sebenarnya di hasil ekspor. Jangan mengganti nama file LMF/FiLM menjadi MCB.

## 2. Ekspor bundle model sekali

Cell persiapan deployment menulis source aplikasi ke folder baru:

```text
/content/drive/MyDrive/Dataset/deployment_streamlit/
```

Folder baru ini hanya untuk hasil deployment; semua path preprocessing/training lama tetap. Cell ekspor mempunyai flag `JALANKAN_EKSPOR_DEPLOYMENT = False` agar Run all tidak mengekspor model secara tidak sengaja. Ubah menjadi True **hanya** setelah checkpoint ditemukan. Tidak perlu menjalankan ulang training ABSA/Model 1–3.

Ekspor akan membuat:

- `artifacts/`: konfigurasi, tokenizer, kamus, dan bobot model untuk inference.
- `model_bundle.zip`: file besar untuk GitHub Release.
- `model_bundle.sha256`: checksum untuk memastikan unduhan lengkap.

Folder `artifacts` yang sudah ada tidak ditimpa. Untuk versi ekspor baru, pilih direktori output baru. Checkpoint sumber tidak dihapus. Ekspor membutuhkan CPU/RAM sementara, tanpa GPU. Hanya konfigurasi/tokenizer IndoBERTweet diambil dari repositori pretrained asli sekali saat ekspor jika belum ada di cache; aplikasi online membaca seluruh model dari bundle di GitHub.

Alternatif ekspor lewat terminal pada mesin yang memiliki file sumber:

```bash
python export_bundle.py --dataset-dir "/path/ke/Dataset" --checkpoint "/path/ke/mcb_s3_best.pt" --output "/path/ke/deployment/artifacts"
```

Gunakan `.pt` hasil training sendiri. File pickle dari sumber tidak dikenal tidak boleh dipakai. Hasil ekspor MCB menggunakan safetensors; checkpoint ABSA dari screenshot juga menggunakan safetensors.

**Opsional:** `--absa-only` mengekspor ABSA tanpa checkpoint MCB. Aplikasi akan menyatakan bahwa sentimen keseluruhan belum tersedia, dan hanya memberikan hasil per aspek. Mode ini bukan pengganti hasil multimodal.

## 3. Upload kode ke GitHub

1. Buat repository GitHub untuk aplikasi, misalnya `ulasan-fashion`.
2. Upload **isi** folder aplikasi ini, sehingga `app.py`, `requirements.txt`, `deployment.json`, `assets/`, dan `.streamlit/` berada di root repository.
3. Jangan upload notebook, dataset ulasan, folder seluruh gambar, atau `Image_Array`. Aplikasi tidak membutuhkan semuanya.
4. Jangan upload bobot ke commit biasa: file model melewati batas ukuran file GitHub. Gunakan **Releases → Draft a new release**; buat tag misalnya `models-v1`, lalu lampirkan `model_bundle.zip` sebagai asset. Publikasikan release pada repository publik agar aplikasi dapat mengunduhnya tanpa token.
5. Salin URL asset ZIP yang sebenarnya dari release ke `deployment.json`, serta isi checksum dari `model_bundle.sha256`:

```json
{
  "model_bundle_url": "https://github.com/USERNAME/REPOSITORY/releases/download/models-v1/model_bundle.zip",
  "model_bundle_sha256": "ISI_64_KARAKTER_SHA256_HASIL_EKSPOR"
}
```

URL di atas adalah pola contoh, bukan tautan aplikasi yang sudah diterbitkan. `deployment.json` bawaan sengaja kosong; UI dapat dibuka tetapi prediksi dinonaktifkan sampai bundle dipasang. Model dalam release publik dapat diunduh oleh orang lain. Dataset mentah dan anotasi ulasan tidak disertakan dalam bundle.

Bundle diunduh ke disk sementara satu kali per versi checksum, diverifikasi, kemudian dipakai lokal. Setelah server restart, unduhan dapat terjadi lagi. Model tidak diunduh setiap klik Analisis.

## 4. Jalankan online dari GitHub

1. Buka https://share.streamlit.io/ dan hubungkan akun GitHub.
2. Pilih **Create app / Deploy an app**, lalu repository dan branch yang dipakai.
3. Main file path: `app.py`.
4. Pada Advanced settings pilih **Python 3.11**, sesuai dependensi yang disediakan.
5. Deploy dan tunggu instalasi serta persiapan model. Tautan publik berbentuk `https://NAMA-APLIKASI.streamlit.app` tersedia setelah deployment berhasil.
6. Uji satu ulasan dan satu foto; periksa hasil keseluruhan, delapan aspek, Reset, serta Unduh Hasil CSV.

GitHub menyimpan kode/artefak; GitHub Pages tidak menjalankan server Python Streamlit. Community Cloud menjalankan aplikasinya. Tidak perlu Colab aktif setelah model selesai diekspor.

Hosting tetap mempunyai batas resource. Paket ini menghindari training, dataset gambar besar, dan pemuatan semua skenario, tetapi kelayakan RAM pada akun hosting harus diuji dengan bobot asli. Jika terjadi kehabisan RAM, periksa log sebelum mengubah model; paket ini tidak mengubah model secara diam-diam atau menghasilkan prediksi simulasi.

## Uji lokal opsional

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Untuk artefak lokal, taruh isi bundle di `artifacts/` atau set `FASHION_BUNDLE_DIR` ke folder artefak. Tidak perlu memodifikasi path sumber training. Folder lokal diprioritaskan atas URL release.

## Batas interpretasi hasil

Skor softmax bukan jaminan akurasi maupun probabilitas yang sudah dikalibrasi. ABSA hanya memprediksi sentimen aspek yang dipilih kamus. “Tidak terdeteksi” tidak sama dengan “tidak disebut”. Anotasi otomatis perlu validasi manusia untuk evaluasi independen. Output training yang disimpan dalam notebook bukan bukti bahwa versi dataset/split dan checkpoint baru selalu identik.

## Berkas dan pengujian

- `app.py`: UI, validasi input, reset, ekspor CSV, cache.
- `inference.py`, `models.py`: pemuatan MCB/ABSA dan inference.
- `preprocessing.py`, `assets/notebook_rules.json`: preprocessing dan kamus aspek dari notebook.
- `export_bundle.py`: ekspor tanpa training, path sumber tetap.
- `bootstrap.py`: pengunduhan GitHub Release, checksum, dan ekstraksi bundle.
- `tests/`: pengujian preprocessing, UI, dan checkpoint sintetis. Bobot sintetis hanya untuk tes sementara, tidak disertakan sebagai model aplikasi.

Pengujian lokal dapat dijalankan dengan `pip install pytest` lalu `python -m pytest tests -q`. Pengujian dengan checkpoint produksi pengguna tetap diperlukan sebelum menyatakan prediksi akhir tervalidasi.

## Dokumentasi implementasi

- Streamlit deployment dari GitHub: https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy
- Streamlit model caching: https://docs.streamlit.io/develop/api-reference/caching-and-state/st.cache_resource
- GitHub file besar dan Releases: https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github

Dasar ilmiah MCB, Swin V2, IndoBERTweet dan ABSA tetap ada pada Markdown notebook penelitian.
