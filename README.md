# 🎵 Analisis Tren Genre Musik Indonesia di Twitter/X (2021–2025)

Peramalan pergeseran proporsi genre musik menggunakan **LSTM** dan pemodelan topik percakapan menggunakan **LDA**, berbasis ratusan ribu tweet berbahasa Indonesia.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange)
![scikit-learn](https://img.shields.io/badge/scikit--learn-TF--IDF%20%7C%20LDA-yellow)
![Platform](https://img.shields.io/badge/Platform-Google%20Colab-F9AB00)

---

## 📌 Ringkasan

Proyek ini menjawab dua pertanyaan:

1. **Bagaimana proporsi pembicaraan 4 genre musik (pop, rock, metal, hip-hop) bergeser dari waktu ke waktu, dan bisakah diprediksi?** → LSTM multivariate pada deret waktu harian.
2. **Apa saja topik yang dibicarakan netizen soal musik?** → LDA topic modeling pada tweet musik.

Seluruh pipeline dijalankan di **Google Colab** dengan data disimpan di **Google Drive**.

## 🔄 Alur Pipeline

```
Merge per Genre ─► Merge Semua ─► Dedup + Cleaning
                                        │
                  ┌─────────────────────┘
                  ▼
   Sampling & Labeling Manual ─► Klasifikasi Musik / Non-Musik
                                        │
                  ┌─────────────────────┴──────────────┐
                  ▼                                    ▼
      Agregasi Time Series Harian        Preprocessing Teks (Sastrawi)
                  │                                    │
                  ▼                                    ▼
          LSTM Multivariate                    LDA Topic Modeling
      (prediksi proporsi genre)           (topik percakapan musik)
```


| Notebook | Fungsi |
|---|---|
| `2.MergeDataPerGenreFIX` | Menggabungkan CSV tweet per genre + menambah kolom `is_genre` |
| `3.MergeAllDataFIX` | Menggabungkan semua genre menjadi satu dataset (`merged_all_music_data.csv`) |
| `SampleMusicProp` | Cleaning awal, deteksi kandidat musik via keyword, lalu sampling proporsional untuk dilabeli manual |
| `DedupCleaningTeks` | Hapus duplikat (`id_str`), hapus teks kosong, cleaning teks, ringkasan data per tahun & genre |
| `MusicKlasifik` | Melatih classifier musik vs non-musik (TF-IDF + LinearSVC) dan menerapkannya ke seluruh data |
| `TimeSeriesPop` | Agregasi harian jumlah tweet per genre dan proporsinya (`*_share`) |
| `PreprocessingLDAMusic` | Preprocessing teks untuk LDA: stopword, tokenisasi, stemming (Sastrawi) |
| `LSTMMusikMultivariate` | Training & evaluasi model LSTM untuk memprediksi proporsi genre |
| `LDAMusicTopicModeling` | Pemilihan jumlah topik (coherence), training LDA, analisis topik per genre & per bulan |
| `MusicLabelClassification` | Eksperimen awal klasifikasi: labeling manual dan perbandingan MultinomialNB, Logistic Regression, LinearSVC |

> Jalankan notebook **berurutan sesuai yang diatas**

## 📊 Dataset

Data tidak disertakan di repo ini (ukuran besar dan terkait ketentuan platform). Ringkasan datanya:

| Tahap | Jumlah |
|---|---|
| Setelah merge, dedup, dan cleaning | **689.098** tweet |
| Terklasifikasi sebagai musik | **331.767** tweet |
| Dokumen akhir untuk LDA (setelah preprocessing) | **302.803** dokumen |
| Periode analisis | 1 Jan 2021 – 31 Des 2025 |
| Genre | pop, rock, metal, hip-hop |

Kolom penting: `created_at`, `full_text`, `id_str`, `is_genre`, `is_music`.

## 🧠 Metodologi & Hasil

### 1. Klasifikasi Tweet Musik vs Non-Musik
- Data latih: 4.000 tweet berlabel manual (3.000 kandidat musik, 1.000 non-musik), split 80/20 (stratified).
- Model: `TfidfVectorizer` (unigram + bigram, 10.000 fitur) + `LinearSVC (C=0.25)`.
- **Akurasi: 79,5%** pada data uji (800 tweet), F1 ≈ 0,81 (non-musik) dan 0,77 (musik).

<p align="center"><img src="images/confusion_matrix.png" alt="Confusion Matrix" width="420"></p>

### 2. Peramalan LSTM
- Target: proporsi harian tiap genre (`pop_share`, `rock_share`, `metal_share`, `hiphop_share`), output `softmax` sehingga total proporsi = 1.
- Split kronologis: **train** 2021–2023, **validasi** 2024, **test** 2025.
- Arsitektur: `LSTM(32)` → `Dropout(0.12)` → `Dense(16, ReLU)` → `Dense(4, Softmax)`, window **45 hari**, Adam (lr 0,003), loss MSE, EarlyStopping + ReduceLROnPlateau.

| Evaluasi (data test 2025) | RMSE | MAE |
|---|---|---|
| Harian (rata-rata 4 genre) | 0,1229 | 0,0911 |
| Agregasi bulanan (rata-rata 4 genre) | 0,0369 | 0,0290 |

Prediksi lebih akurat pada level bulanan dibanding harian. Genre dengan proporsi kecil (metal, hip-hop) punya error relatif lebih tinggi.

Proporsi aktual harian 4 genre selama 2021–2025:

![Tren genre aktual](images/tren_genre_aktual.png)

Historis 2021–2025 (bulanan) dan **forecast 2026**:

![Forecast LSTM 2026](images/lstm_forecast_2026.png)

Dari hasil forecast, pop diperkirakan tetap menjadi genre dengan proporsi tertinggi (puncak ±52,8% pada Agustus 2026), diikuti rock (±40,9% pada Januari 2026), sedangkan hip-hop dan metal tetap kecil (±9,9% dan ±5,4%). Pada data historis terlihat dominasi pop menurun dari 2021 ke 2023 sementara rock naik dan mendekati proporsi pop.

### 3. Topic Modeling LDA
- Preprocessing: lowercase, hapus URL/mention/angka, stopword Bahasa Indonesia + stopword kustom (slang), stemming Sastrawi.
- Representasi: Bag-of-Words (`min_df=5`, `max_df=0.95`), 23.550 kosakata.
- Jumlah topik dipilih lewat coherence `c_v` pada rentang 2–15 → **14 topik** (coherence **0,4732**).
- Output: kata dominan tiap topik, distribusi topik per genre, dan tren topik per bulan.

![Coherence Score](images/lda_coherence.png)

Ringkasan 14 topik beserta genre dominan di tiap topik:

![Ringkasan topik LDA](images/lda_ringkasan_topik.png)

Perubahan proporsi topik per bulan:

![Topik LDA per bulan](images/lda_topik_bulanan.png)

## 🚀 Cara Menjalankan

1. Upload folder notebook ke Google Drive dan buka tiap notebook di [Google Colab](https://colab.research.google.com/).
2. Sesuaikan path Google Drive di setiap notebook (default: `/content/drive/MyDrive/DataMusic21-25/...`).
3. Jalankan notebook **berurutan dari 2 sampai 8**.
4. Dependensi utama (kebanyakan sudah ada di Colab):

```bash
pip install pandas numpy scikit-learn tensorflow matplotlib plotly joblib gensim Sastrawi tqdm
```

## ⚠️ Catatan

- Klasifikasi musik masih menyisakan error (~20%), yang ikut memengaruhi hasil LSTM dan LDA.
- Data 2025 relatif sedikit dibanding tahun lain, sehingga evaluasi test perlu dibaca dengan hati-hati.

## 🛠️ Tech Stack

Python · Google Colab · pandas · scikit-learn · TensorFlow/Keras · gensim · Sastrawi · Matplotlib · Plotly

## 👤 Author

**Muahammad Raikhan Shidik** — [GitHub](https://https://github.com/Keymaxc) · [LinkedIn](www.linkedin.com/in/muhammad-raikhan-shidik-822b90251)

## 📄 Lisensi

Kode dalam repository ini dilisensikan di bawah [MIT License](LICENSE). Dataset tweet tidak termasuk dalam lisensi ini.
