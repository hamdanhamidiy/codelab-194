# Codelab Modul 6 — Content-Based Movie Recommendation

Codelab Modul 6 Machine Learning (Web Model Deployment) — Universitas Muhammadiyah Malang  
Ahmad Hamdan Hamidiy — 202310370311194

Content-Based Movie Recommendation menggunakan Streamlit, TF-IDF (judul dan genre), dan Nearest Neighbors dengan cosine similarity. Seluruh dataset dan model menggunakan enam file asli materi Modul 6 tanpa training ulang.

## Menjalankan Aplikasi (PDM)

```powershell
python -m pdm install
python -m pdm run test
python -m pdm run start
```

*(Jika `python` di terminal mengarah ke versi lain tanpa PDM, gunakan `py -3.12 -m pdm ...`.)*

Alternatif tanpa PDM:

```powershell
python -m pip install -r requirements.txt
python -m streamlit run src/app.py
```

## Struktur Project

```text
Codelab_Modul_6/
├── src/
│   ├── app.py                  # Aplikasi Streamlit (3 section editorial)
│   ├── recommender.py          # Preprocessing, model loading, & cosine recommender
│   ├── movies.csv
│   ├── ratings.csv
│   ├── titles_index.csv
│   ├── nn_model.pkl
│   ├── tfidf_genre.pkl
│   └── tfidf_title.pkl
├── components/
│   └── cinematic/
│       └── hero.html           # Section 01: Three.js 3D Film Reel + Scroll Choreography
├── assets/
│   ├── images/                 # WebP analog cinema fallback & catalogue artwork
│   ├── textures/               # 35mm analog film grain texture
│   └── icons/                  # Minimal Swiss SVG favicon
├── tests/
│   └── test_recommender.py     # Unit test backend (5 skenario)
├── .streamlit/
│   └── config.toml             # Tema Warm Ivory & Cinema Red
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Fitur & Desain

- **Section 01 — Cinematic Hero:** Judul `Content-Based Movie Recommendation`, gulungan film 3D metalik prosedural berbasis Three.js (WebGL) dengan fallback WebP, *masked text reveal*, interaksi kursor halus, serta transisi scroll progresif dari Obsidian Black (`#101010`) ke Warm Ivory (`#F1EFE7`).
- **Section 02 — Movie Discovery:** Layout editorial asimetris dengan input judul film, batas jumlah rekomendasi (`1–20`), tombol `Find Movies`, daftar seluruh `9,446` film tersedia (`Title`, `Year`, `Genres`) dalam expander, dan visual *analog film strip* yang bergerak mengikuti scroll.
- **Section 03 — Recommendation Results:** Katalog editorial bergaya Swiss menampilkan ranking, judul, tahun rilis asli dari `movies.csv`, genre, dan skor cosine similarity (3 desimal) langsung dari model asli, beserta saran judul apabila terjadi typo.

## Hasil Pengujian

- **Unit Test Backend (`pdm run test`):** 5/5 lulus (`test_data_alignment`, `test_normalization_and_limit`, `test_recommendations`, `test_typo_suggestions`, `test_unknown_title`).
- **Verifikasi UI (`AppTest`):** `Toy Story` (`1995`), `Paranormal Activity` (10 rekomendasi, `Paranormal Activity 3` — `0.890`), saran typo (`Paranorml Activity`), dan judul tidak ditemukan (`zzzzqqq`) seluruhnya cocok 100% dengan output model asli.
