"""
tokenizers.py
-------------
Implementasi tiga pendekatan tokenisasi yang berbeda untuk dibandingkan
performanya pada Tiny-GPT:

1. CharTokenizer  -> tokenisasi per karakter (vocab sangat kecil)
2. WordTokenizer  -> tokenisasi per kata (vocab besar, mengikuti spasi)
3. BPETokenizer   -> Byte Pair Encoding menggunakan SentencePiece (subword)
"""

import os
import re
import sentencepiece as spm


class CharTokenizer:
    """Tokenisasi level karakter. Setiap karakter unik menjadi satu token."""

    name = "char"

    def __init__(self, text: str):
        chars = sorted(list(set(text)))
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for i, ch in enumerate(chars)}
        self.vocab_size = len(chars)

    def encode(self, text: str):
        return [self.stoi[c] for c in text if c in self.stoi]

    def decode(self, ids):
        return "".join(self.itos[i] for i in ids)


class WordTokenizer:
    """Tokenisasi level kata sederhana berbasis regex (kata & tanda baca
    dipisah, dipisahkan oleh spasi saat decode)."""

    name = "word"

    def __init__(self, text: str):
        tokens = re.findall(r"\w+|[^\w\s]", text, re.UNICODE)
        vocab = sorted(set(tokens))
        vocab = ["<unk>"] + vocab
        self.stoi = {w: i for i, w in enumerate(vocab)}
        self.itos = {i: w for i, w in enumerate(vocab)}
        self.vocab_size = len(vocab)

    def _tokenize(self, text: str):
        return re.findall(r"\w+|[^\w\s]", text, re.UNICODE)

    def encode(self, text: str):
        return [self.stoi.get(tok, self.stoi["<unk>"]) for tok in self._tokenize(text)]

    def decode(self, ids):
        words = [self.itos[i] for i in ids]
        # gabungkan dengan spasi, kecuali sebelum tanda baca
        out = ""
        for w in words:
            if re.match(r"^[^\w\s]$", w) and out:
                out += w
            else:
                out += (" " if out else "") + w
        return out


class BPETokenizer:
    """Tokenisasi subword menggunakan algoritma BPE (SentencePiece)."""

    name = "bpe"

    def __init__(self, text: str, vocab_size: int = 500,
                 model_prefix: str = "bpe_corpus"):
        corpus_path = "_bpe_train_input.txt"
        with open(corpus_path, "w", encoding="utf-8") as f:
            f.write(text)

        if not os.path.exists(f"{model_prefix}.model"):
            spm.SentencePieceTrainer.Train(
                input=corpus_path,
                model_prefix=model_prefix,
                vocab_size=vocab_size,
                model_type="bpe",
                character_coverage=1.0,
                pad_id=0, unk_id=1, bos_id=2, eos_id=3,
            )

        self.sp = spm.SentencePieceProcessor()
        self.sp.load(f"{model_prefix}.model")
        self.vocab_size = self.sp.get_piece_size()

        if os.path.exists(corpus_path):
            os.remove(corpus_path)

    def encode(self, text: str):
        return self.sp.encode(text, out_type=int)

    def decode(self, ids):
        return self.sp.decode(ids)


def get_tokenizer(mode: str, text: str, bpe_vocab_size: int = 500):
    """Factory function untuk memilih mode tokenizer: 'char', 'word', atau 'bpe'."""
    mode = mode.lower()
    if mode == "char":
        return CharTokenizer(text)
    elif mode == "word":
        return WordTokenizer(text)
    elif mode == "bpe":
        return BPETokenizer(text, vocab_size=bpe_vocab_size)
    else:
        raise ValueError(f"Mode tokenizer tidak dikenali: {mode}")
