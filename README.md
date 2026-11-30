# Kode Sumber — *Penambangan Data untuk Sistem Informasi: Memahami Algoritma Lewat Hitungan Manual dan Python*

Pendamping buku **Penambangan Data untuk Sistem Informasi: Memahami Algoritma Lewat Hitungan Manual dan Python** karya **Arif Rahman Hakim, dkk.**

Semua kode di buku tersedia di sini, sehingga Anda dapat **mereplikasi setiap
hitungan manual dengan Python tanpa mengetik ulang**. Kode diuji dengan
Python 3.12 dan matplotlib 3.11.2, numpy 2.5.5, pandas 3.1.1, scikit-learn 1.9.1, scipy 1.18.1.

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
   `bab-03-knn/bab-03-knn.ipynb`) lalu *Run All*.

> Jalankan skrip atau notebook **dari dalam folder babnya** agar folder `data/`
> terbaca. Skrip `*_grafik.py` menyimpan gambarnya di folder `gambar/`.

## Isi per bab

| Folder | Bab | Berkas kode |
|---|---|---|
| `bab-01-bekal-hitung/` | BAB 1 — Dasar Hitung untuk Data | `bab01_hitung.py`, `bab01_kasus.py` |
| `bab-02-jarak/` | BAB 2 — Mengukur Kemiripan Data | `bab02_jarak.py`, `bab02_gower.py`, `bab02_grafik.py`, `bab02_kasus.py` |
| `bab-03-knn/` | BAB 3 — Prediksi dengan Tetangga Terdekat | `bab03_knn.py`, `bab03_grafik.py`, `bab03_kasus.py` |
| `bab-04-pohon-keputusan/` | BAB 4 — Pohon Keputusan | `bab04_id3.py`, `bab04_sklearn.py`, `bab04_grafik.py`, `bab04_kasus.py` |
| `bab-05-ensemble/` | BAB 5 — Menggabungkan Beberapa Model | `bab05_bagging.py`, `bab05_adaboost.py`, `bab05_grafik.py`, `bab05_kasus.py` |
| `bab-06-perceptron/` | BAB 6 — Jaringan Saraf Tiruan | `bab06_perceptron.py`, `bab06_jst.py`, `bab06_kasus.py`, `bab06_grafik.py` |
| `bab-07-tidak-seimbang/` | BAB 7 — Mendeteksi Transaksi Curang | `bab07_smote.py`, `bab07_grafik.py`, `bab07_kasus.py` |
| `bab-08-teks/` | BAB 8 — Mengolah Teks Keluhan Pelanggan | `bab08_tfidf.py`, `bab08_kasus.py`, `bab08_grafik.py` |
| `bab-09-deret-waktu/` | BAB 9 — Meramalkan Penjualan | `bab09_ramal.py`, `bab09_grafik.py`, `bab09_kasus.py` |
| `bab-10-dbscan/` | BAB 10 — Mengelompokkan Data Lokasi | `bab10_dbscan.py`, `bab10_data.py`, `bab10_kasus.py`, `bab10_grafik.py` |
| `bab-11-rekomendasi/` | BAB 11 — Sistem Rekomendasi Produk | `bab11_cf.py`, `bab11_data.py`, `bab11_kasus.py`, `bab11_grafik.py` |
| `bab-12-pagerank/` | BAB 12 — Mengurutkan Halaman Web | `bab12_pagerank.py`, `bab12_kasus.py`, `bab12_grafik.py` |

## Dataset

Folder `dataset/` berisi salinan semua data buku dalam format CSV, diberi awalan
nomor bab. Semua data sengaja dibuat kecil agar dapat dihitung dengan tangan.

| Berkas | Asal | Keterangan |
|---|---|---|
| `bab-01_pelanggan.csv` | `bab-01-bekal-hitung/` | 8 baris; kolom: id,kota,member,kepuasan,tahun,transaksi,belanja,churn |
| `bab-01_pesanan.csv` | `bab-01-bekal-hitung/` | 4 baris; kolom: pelanggan,kaos,topi,tas |
| `bab-02_pelanggan.csv` | `bab-02-jarak/` | 8 baris; kolom: id,kota,member,kepuasan,tahun,transaksi,belanja,churn |
| `bab-02_pembeli_produk.csv` | `bab-02-jarak/` | 4 baris; kolom: produk,c1,c2,c3,c4,c5,c6 |
| `bab-02_titik.csv` | `bab-02-jarak/` | 5 baris; kolom: id,kunjungan,keranjang |
| `bab-02_ulasan_produk.csv` | `bab-02-jarak/` | 4 baris; kolom: produk,kualitas,harga,kirim,kemasan |
| `bab-03_kirim.csv` | `bab-03-knn/` | 8 baris; kolom: id,jarak,berat,hari |
| `bab-03_tetangga.csv` | `bab-03-knn/` | 8 baris; kolom: id,kunjungan,keranjang,churn,belanja |
| `bab-04_batal.csv` | `bab-04-pohon-keputusan/` | 10 baris; kolom: id,metode,waktu,akun,batal |
| `bab-04_pelanggan14.csv` | `bab-04-pohon-keputusan/` | 14 baris; kolom: id,kanal,harga,kirim,member,beli_lagi |
| `bab-05_langganan.csv` | `bab-05-ensemble/` | 10 baris; kolom: id,bulan,aktif |
| `bab-05_pelanggan14.csv` | `bab-05-ensemble/` | 14 baris; kolom: id,kanal,harga,kirim,member,beli_lagi |
| `bab-06_promo.csv` | `bab-06-perceptron/` | 4 baris; kolom: id,email,kupon,beli |
| `bab-06_tetangga.csv` | `bab-06-perceptron/` | 8 baris; kolom: id,kunjungan,keranjang,churn,belanja |
| `bab-07_transaksi.csv` | `bab-07-tidak-seimbang/` | 14 baris; kolom: id,nominal,frekuensi,kelas |
| `bab-08_keluhan.csv` | `bab-08-teks/` | 20 baris; kolom: id,teks,kategori,peran |
| `bab-08_tiket.csv` | `bab-08-teks/` | 4 baris; kolom: id,teks,kategori |
| `bab-09_kopi.csv` | `bab-09-deret-waktu/` | 10 baris; kolom: minggu,terjual |
| `bab-09_penjualan.csv` | `bab-09-deret-waktu/` | 10 baris; kolom: minggu,terjual |
| `bab-10_lokasi.csv` | `bab-10-dbscan/` | 12 baris; kolom: id,x,y |
| `bab-10_pesanan.csv` | `bab-10-dbscan/` | 68 baris; kolom: id,x_km,y_km |
| `bab-11_rating.csv` | `bab-11-rekomendasi/` | 5 baris; kolom: pengguna,botol,tas,payung,jaket,sepatu |
| `bab-11_ulasan.csv` | `bab-11-rekomendasi/` | 40 baris; kolom: pelanggan,botol,tas,dompet,jam,payung,jaket,sepatu,topi |
| `bab-12_bantuan.csv` | `bab-12-pagerank/` | 29 baris; kolom: asal,tujuan |
| `bab-12_tautan.csv` | `bab-12-pagerank/` | 7 baris; kolom: asal,tujuan |

## Lisensi

Kode boleh digunakan, diubah, dan dibagikan untuk keperluan belajar dan mengajar
dengan menyebutkan sumbernya.
