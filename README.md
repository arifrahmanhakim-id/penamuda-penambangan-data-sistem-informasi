# Kode Sumber — *Penambangan Data: Memahami Algoritma Lewat Hitungan Manual dan Python*

Pendamping buku **Penambangan Data: Memahami Algoritma Lewat Hitungan Manual dan Python** karya **Arif Rahman Hakim, dkk.**

Semua kode di buku tersedia di sini, sehingga Anda dapat **mereplikasi setiap
hitungan manual dengan Python tanpa mengetik ulang**. Kode diuji dengan
Python 3.12 dan matplotlib 3.11.2, mlxtend 0.25.0, numpy 2.5.5, pandas 3.1.1, scikit-learn 1.9.1, scipy 1.18.1.

## Persiapan (sekali saja)

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Dua cara menjalankan

1. **Terminal.** Masuk ke folder bab, lalu jalankan skripnya:
   ```bash
   cd bab-06-regresi-linear
   python bab06_regresi.py
   ```
2. **Jupyter Notebook.** Buka berkas `.ipynb` di folder bab (misalnya
   `bab-06-regresi-linear/bab-06-regresi-linear.ipynb`) lalu *Run All*.

> Jalankan skrip atau notebook **dari dalam folder babnya** agar folder `data/`
> terbaca. Skrip `*_grafik.py` menyimpan gambarnya di folder `gambar/`.

## Isi per bab

| Folder | Bab | Berkas kode |
|---|---|---|
| `bab-01-pengantar/` | BAB 1 — Penambangan Data dan Seni Menghitung Manual | `bab01_hitung.py`, `bab01_grafik.py` |
| `bab-02-statistik/` | BAB 2 — Statistik Deskriptif dan Korelasi | `bab02_statistik.py`, `bab02_grafik.py` |
| `bab-03-jarak/` | BAB 3 — Ukuran Jarak dan Kemiripan | `bab03_jarak.py`, `bab03_gower.py`, `bab03_grafik.py` |
| `bab-04-pembersihan/` | BAB 4 — Pembersihan Data | `bab04_bersih.py`, `bab04_pencilan.py`, `bab04_grafik.py` |
| `bab-05-transformasi/` | BAB 5 — Transformasi Data dan Reduksi Dimensi | `bab05_transformasi.py`, `bab05_pca.py`, `bab05_grafik.py` |
| `bab-06-regresi-linear/` | BAB 6 — Regresi Linear | `bab06_regresi.py`, `bab06_grafik.py` |
| `bab-07-nb-knn/` | BAB 7 — Naive Bayes dan K-Nearest Neighbors | `bab07_nb.py`, `bab07_knn.py`, `bab07_grafik.py` |
| `bab-08-pohon-keputusan/` | BAB 8 — Pohon Keputusan | `bab08_id3.py`, `bab08_sklearn.py`, `bab08_grafik.py` |
| `bab-09-regresi-logistik/` | BAB 9 — Regresi Logistik | `bab09_logistik.py`, `bab09_grafik.py` |
| `bab-10-evaluasi/` | BAB 10 — Evaluasi Model Klasifikasi | `bab10_metrik.py`, `bab10_cv.py`, `bab10_grafik.py` |
| `bab-11-klasterisasi/` | BAB 11 — Klasterisasi | `bab11_kmeans.py`, `bab11_hierarki.py`, `bab11_grafik.py` |
| `bab-12-asosiasi/` | BAB 12 — Aturan Asosiasi | `bab12_apriori.py`, `bab12_grafik.py` |

## Dataset

Folder `dataset/` berisi salinan semua data buku dalam format CSV, diberi awalan
nomor bab. Semua data sengaja dibuat kecil agar dapat dihitung dengan tangan.

| Berkas | Asal | Keterangan |
|---|---|---|
| `bab-01_pelanggan.csv` | `bab-01-pengantar/` | 8 baris; kolom: id,kota,member,kepuasan,tahun,transaksi,belanja,churn |
| `bab-02_kunjungan.csv` | `bab-02-statistik/` | 10 baris; kolom: id,durasi,belanja |
| `bab-03_pelanggan.csv` | `bab-03-jarak/` | 8 baris; kolom: id,kota,member,kepuasan,tahun,transaksi,belanja,churn |
| `bab-03_titik.csv` | `bab-03-jarak/` | 5 baris; kolom: id,kunjungan,keranjang |
| `bab-04_hilang.csv` | `bab-04-pembersihan/` | 6 baris; kolom: kunjungan,transaksi,belanja |
| `bab-04_kotor.csv` | `bab-04-pembersihan/` | 7 baris; kolom: id,kota,umur,belanja |
| `bab-04_kunjungan.csv` | `bab-04-pembersihan/` | 10 baris; kolom: id,durasi,belanja |
| `bab-05_pelanggan.csv` | `bab-05-transformasi/` | 8 baris; kolom: id,kota,member,kepuasan,tahun,transaksi,belanja,churn |
| `bab-05_titik.csv` | `bab-05-transformasi/` | 5 baris; kolom: id,kunjungan,keranjang |
| `bab-06_iklan.csv` | `bab-06-regresi-linear/` | 6 baris; kolom: bulan,iklan,diskon,penjualan |
| `bab-07_durasi.csv` | `bab-07-nb-knn/` | 7 baris; kolom: durasi,kelas |
| `bab-07_pelanggan14.csv` | `bab-07-nb-knn/` | 14 baris; kolom: id,kanal,harga,kirim,member,beli_lagi |
| `bab-07_tetangga.csv` | `bab-07-nb-knn/` | 8 baris; kolom: id,kunjungan,keranjang,churn |
| `bab-08_pelanggan14.csv` | `bab-08-pohon-keputusan/` | 14 baris; kolom: id,kanal,harga,kirim,member,beli_lagi |
| `bab-09_promo.csv` | `bab-09-regresi-logistik/` | 8 baris; kolom: id,email_dibuka,beli |
| `bab-10_skor.csv` | `bab-10-evaluasi/` | 12 baris; kolom: id,aktual,skor |
| `bab-10_tetangga.csv` | `bab-10-evaluasi/` | 8 baris; kolom: id,kunjungan,keranjang,churn |
| `bab-11_segmen.csv` | `bab-11-klasterisasi/` | 6 baris; kolom: id,frekuensi,nilai |
| `bab-12_transaksi.csv` | `bab-12-asosiasi/` | 8 baris; kolom: id,barang |

## Lisensi

Kode boleh digunakan, diubah, dan dibagikan untuk keperluan belajar dan mengajar
dengan menyebutkan sumbernya.
