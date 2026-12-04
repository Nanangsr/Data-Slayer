# Human Fall Detection — Data Slayer 2.0 (Tim Statcore)

Klasifikasi frame video menjadi **jatuh** atau **bukan jatuh** untuk kompetisi Data Slayer 2.0 (Telkom University Purwokerto, 2024). Tim: Nanang Safiu Ridho, Achmad Rivqi, Andi Ullia.

## Data
4.294 frame berlabel dari 4 subjek (subject-1 s.d. subject-4): 1.546 frame jatuh (jatuh ke depan, belakang, samping) dan 2.748 frame bukan jatuh (melompat, berbaring, memungut barang, dan lainnya). 2.152 frame uji tanpa label.

## Metode
MobileNetV2 pralatih ImageNet (dibekukan), Global Average Pooling, Dense 256 + L2 + Dropout, class weight untuk ketidakseimbangan kelas, augmentasi gambar, AdamW, early stopping. Lalu fine-tuning 50 lapisan terakhir dengan SGD.

## Hasil (validasi 25%, dibagi acak per frame)
| Tahap | Akurasi | Recall jatuh | Frame jatuh terlewat |
|---|---|---|---|
| Kepala model saja | 0,89 | 0,84 | 77 dari 484 |
| Setelah fine-tuning | 0,88 | 0,79 | 102 dari 484 |

Untuk deteksi jatuh, recall kelas jatuh paling penting, jadi model **sebelum** fine-tuning lebih baik.

## Keterbatasan
- Validasi dibagi acak per frame. Frame berurutan dari video yang sama sangat mirip, dan hanya ada 4 subjek, sehingga skor validasi kemungkinan terlalu optimistis. Evaluasi yang lebih jujur: leave-one-subject-out (latih di 3 subjek, uji di subjek ke-4).
- Model melihat satu frame saja, tanpa urutan waktu.
- Folder `train/` dan `test/` berisi data dari panitia lomba; cek aturan lomba sebelum menyebarkannya ulang.

## Menjalankan
Notebook `Notebook_Statcore.ipynb` dibuat di Google Colab dan membaca data dari Google Drive; ubah `train_dir` dan `test_dir` ke folder `train/` dan `test/` di repo ini.
