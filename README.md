# ciné. — Content-Based Movie Recommendation

Codelab Modul 6 Machine Learning (Web Model Deployment) — Universitas Muhammadiyah Malang  
Ahmad Hamdan Hamidiy — 202310370311194

Aplikasi rekomendasi film berbasis Content-Based Filtering menggunakan Streamlit, TF-IDF Vectorizer (judul dan genre), dan Nearest Neighbors (cosine similarity) dengan dataset serta model terlatih asli Modul 6 tanpa training ulang.

## Menjalankan Aplikasi (PDM)

```powershell
python -m pdm install
python -m pdm run test
python -m pdm run start
```

*(Jika `python` di terminal mengarah ke interpreter lain tanpa PDM, gunakan `py -3.12 -m pdm ...`.)*

Alternatif tanpa PDM (juga kompatibel dengan Streamlit Community Cloud dengan main file `src/app.py`):

```powershell
python -m pip install -r requirements.txt
python -m streamlit run src/app.py
```

## Struktur Project

```text
codelab-194/
├── .streamlit/
│   └── config.toml             # Tema dark monochrome (#101010 / #F5F5F5)
├── src/
│   ├── app.py                  # Aplikasi Streamlit (antarmuka & pengelolaan state)
│   ├── recommender.py          # Preprocessing, model loading, & cosine recommender
│   ├── styles.css              # Stylesheet monochrome minimalis (Geist)
│   ├── movies.csv
│   ├── ratings.csv
│   ├── titles_index.csv
│   ├── nn_model.pkl
│   ├── tfidf_genre.pkl
│   └── tfidf_title.pkl
├── assets/
│   └── icons/
│       └── favicon.svg         # Favicon monokrom minimal
├── tests/
│   └── test_recommender.py     # Unit test backend (5 skenario)
├── pyproject.toml
├── pdm.lock
├── requirements.txt
└── README.md
```

## Fitur Utama

- **Pencarian Rekomendasi:** input judul film berbasis teks, batas jumlah rekomendasi (`1–20`, default `5`), dan tombol `Cari Rekomendasi`.
- **Pengelolaan State:** inference hanya dijalankan saat form disubmit (`st.session_state`), sehingga membuka expander atau rerun tidak menjalankan ulang model dan hasil pencarian tetap tersimpan.
- **Daftar Film Tersedia:** menampilkan ringkasan `9.446` judul film dan tabel referensi di dalam expander.
- **Hasil Rekomendasi Editorial:** daftar bernomor dengan judul, metadata genre/tahun (hanya ditampilkan apabila pemetaannya tidak ambigu pada dataset), dan skor cosine similarity (3 angka desimal).
- **Deteksi Typo & Validasi:** memberikan saran judul mirip apabila terjadi kesalahan penulisan serta menangani judul tidak ditemukan dan input kosong.

## Hasil Pengujian

- `pdm run test`: 5/5 unit test backend lulus (`OK`).
- Uji fungsional UI (`AppTest`): pencarian `Toy Story`, `Paranormal Activity`, batas `1` dan `20`, saran typo (`Paranorml Activity`), judul tidak ditemukan (`zzzzqqq`), input kosong, serta persistensi hasil pada rerun seluruhnya lulus dan konsisten 100% dengan model asli.
