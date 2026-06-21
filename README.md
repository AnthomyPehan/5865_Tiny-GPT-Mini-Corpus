# Tugas: Membangun Tiny-GPT dengan Mini Corpus

Project ini memenuhi tugas pada slide "9. Membangun Tiny GPT dengan Mini Corpus":
1. ✅ Corpus teks > 2000 kata (`corpus.txt`, topik: Kopi & Budaya Ngopi di Indonesia)
2. ✅ Melatih model Tiny-GPT dengan corpus tersebut
3. ✅ Mencoba beberapa pendekatan mode tokenisasi (char-level, word-level, BPE/subword)
4. ✅ Menampilkan hasil & melakukan analisis performa model

## Struktur Project

```
tinygpt-project/
├── corpus.txt              # mini corpus (>2000 kata) — GANTI dengan topik Anda sendiri jika mau
├── transformer_blocks.py   # implementasi blok Transformer (attention, feedforward, GPT)
├── tokenizers_custom.py    # 3 mode tokenizer: char, word, bpe (sentencepiece)
├── tinygpt.py               # script utama: training, evaluasi, generate teks
├── requirements.txt
├── README.md
└── ANALISIS.md              # template laporan analisis untuk diisi
```

## Cara Menjalankan di VS Code

1. **Buka folder ini di VS Code**
   `File > Open Folder...` lalu pilih folder `tinygpt-project`.

2. **Buat virtual environment** (disarankan), buka terminal di VS Code (`` Ctrl+` ``):
   ```bash
   python -m venv venv
   # Windows
   venv\Scripts\activate
   # Mac/Linux
   source venv/bin/activate
   ```

3. **Install dependency:**
   ```bash
   pip install -r requirements.txt
   ```
   Atau sesuai prerequisite di slide:
   ```bash
   pip install torch sentencepiece matplotlib
   ```

4. **Jalankan training untuk satu mode tokenisasi saja** (lebih cepat, untuk uji coba):
   ```bash
   python tinygpt.py --mode char
   python tinygpt.py --mode word
   python tinygpt.py --mode bpe
   ```

5. **Jalankan & bandingkan ketiga mode sekaligus** (untuk laporan tugas):
   ```bash
   python tinygpt.py --mode all
   ```
   Ini akan menghasilkan:
   - `results.txt` — tabel perbandingan (vocab size, jumlah parameter, waktu training, train/val loss, perplexity) + contoh teks hasil generate tiap mode
   - `loss_curves.png` — grafik kurva val loss ketiga mode

## Mengganti Corpus dengan Topik Anda Sendiri

Tugas membebaskan topik corpus. Cukup ganti isi `corpus.txt` dengan teks bertopik bebas
(minimal 2000 kata, semakin variatif kosakatanya semakin menarik untuk dibandingkan
antar mode tokenisasi). Cek jumlah kata dengan:
```bash
python -c "print(len(open('corpus.txt', encoding='utf-8').read().split()))"
```

## Mengatur Parameter Training

Semua hyperparameter ada di dictionary `CONFIG` pada bagian atas `tinygpt.py`:

| Parameter      | Fungsi                                      |
|----------------|----------------------------------------------|
| `block_size`   | Panjang konteks (jumlah token yang dilihat model) |
| `n_embd`       | Dimensi embedding                             |
| `n_head`       | Jumlah attention head                         |
| `n_layer`      | Jumlah blok Transformer (kedalaman model)     |
| `max_iters`    | Jumlah iterasi training                       |
| `lr`           | Learning rate                                 |
| `bpe_vocab_size` | Ukuran vocabulary untuk tokenizer BPE       |

Jika dijalankan di laptop tanpa GPU, model ini tetap ringan (~4 layer, ~128 dim) sehingga
training pada corpus kecil tetap berjalan cukup cepat di CPU (beberapa menit untuk
`max_iters=1500`). Kurangi `max_iters` jika ingin uji coba lebih cepat.

## Tiga Mode Tokenisasi yang Dibandingkan

1. **Char-level** — setiap karakter adalah satu token. Vocabulary sangat kecil (~50-60),
   tetapi urutan token (sequence) menjadi sangat panjang.
2. **Word-level** — setiap kata adalah satu token. Vocabulary besar (ratusan-ribuan,
   tergantung corpus), urutan token jauh lebih pendek, tapi rawan `<unk>` untuk kata
   yang jarang muncul / di luar corpus.
3. **BPE (Byte Pair Encoding)** via SentencePiece — subword tokenization, kompromi
   antara dua pendekatan di atas. Vocabulary bisa diatur (default 400), mampu menangani
   kata baru dengan memecahnya menjadi subword yang sudah dikenal.

## Langkah Selanjutnya untuk Laporan Tugas

1. Jalankan `python tinygpt.py --mode all`
2. Buka `results.txt` dan `loss_curves.png`
3. Isi `ANALISIS.md` berdasarkan hasil tersebut (sudah disediakan template & pertanyaan
   pemandu analisis)
4. Kumpulkan: `corpus.txt`, kode (`*.py`), `results.txt`, `loss_curves.png`, dan
   `ANALISIS.md` (atau export ke PDF/Word sesuai format pengumpulan dosen)
