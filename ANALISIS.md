# Laporan Analisis: Tiny-GPT dengan Mini Corpus

**Nama:**
**NIM:**
**Mata Kuliah:** Data Mining ST167

---

## 1. Deskripsi Corpus

- **Topik corpus:** Kopi dan Budaya Ngopi di Indonesia
- **Jumlah kata:** ±2039 kata (cek ulang dengan perintah di README)
- **Sumber/alasan pemilihan topik:** _(isi alasan Anda — atau jelaskan jika mengganti topik corpus)_

## 2. Arsitektur Model

| Komponen | Nilai |
|---|---|
| Jumlah layer (n_layer) | 4 |
| Jumlah attention head (n_head) | 4 |
| Dimensi embedding (n_embd) | 128 |
| Block size (panjang konteks) | 64 |
| Dropout | 0.1 |
| Optimizer | AdamW, lr = 3e-4 |
| Jumlah iterasi training | 1500 |

_(Sesuaikan tabel ini jika Anda mengubah hyperparameter di `CONFIG`)_

## 3. Hasil Eksperimen Tiga Mode Tokenisasi

Salin tabel hasil dari `results.txt` ke sini setelah menjalankan `python tinygpt.py --mode all`:

| Mode | Vocab Size | Jumlah Parameter | Waktu Training (s) | Train Loss | Val Loss | Val Perplexity |
|------|-----------|-------------------|---------------------|-----------|----------|-----------------|
| char | | | | | | |
| word | | | | | | |
| bpe  | | | | | | |

Sertakan juga gambar `loss_curves.png` di laporan (jika format laporan adalah Word/PDF).

## 4. Contoh Hasil Generate Teks

Salin contoh teks hasil generate dari `results.txt` untuk masing-masing mode:

**Char-level:**
```
(tempel hasil generate di sini)
```

**Word-level:**
```
(tempel hasil generate di sini)
```

**BPE:**
```
(tempel hasil generate di sini)
```

## 5. Pertanyaan Pemandu Analisis

Jawab pertanyaan berikut berdasarkan hasil eksperimen Anda:

1. **Mode tokenisasi mana yang menghasilkan val loss / perplexity terendah? Mengapa menurut Anda demikian?**
   _(Jawaban Anda di sini — kaitkan dengan ukuran vocab dan panjang sequence)_

2. **Bagaimana perbedaan kualitas teks yang dihasilkan (generate) antar mode? Mana yang paling "masuk akal" secara tata bahasa, dan mana yang paling acak?**
   _(Jawaban Anda di sini)_

3. **Mode mana yang paling cepat dilatih (waktu training)? Apa hubungannya dengan ukuran vocabulary dan jumlah parameter?**
   _(Jawaban Anda di sini)_

4. **Apa kelebihan dan kekurangan dari masing-masing mode tokenisasi berdasarkan hasil eksperimen Anda?**

   | Mode | Kelebihan | Kekurangan |
   |------|-----------|------------|
   | Char | | |
   | Word | | |
   | BPE  | | |

5. **Mengingat corpus yang digunakan relatif kecil (±2000 kata), menurut Anda mode tokenisasi mana yang paling cocok untuk skenario "mini corpus" seperti ini? Jelaskan alasannya.**
   _(Jawaban Anda di sini)_

6. **Jika corpus diperbesar (misal 50.000+ kata), apakah Anda memperkirakan hasil perbandingan ini akan berubah? Jelaskan alasan Anda.**
   _(Jawaban Anda di sini)_

## 6. Kesimpulan

_(Ringkasan 1-2 paragraf: temuan utama, mode tokenisasi terbaik untuk kasus ini, dan
pembelajaran yang didapat tentang arsitektur Transformer & tokenisasi dari tugas ini.)_
