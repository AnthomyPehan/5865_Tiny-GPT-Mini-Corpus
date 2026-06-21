"""
tinygpt.py
----------
Script utama untuk:
1. Memuat corpus.txt
2. Melatih Tiny-GPT dengan beberapa mode tokenisasi (char / word / bpe)
3. Mengevaluasi & membandingkan performa tiap mode (loss, perplexity, waktu, ukuran vocab)
4. Menghasilkan contoh teks (text generation) dari tiap model
5. Menyimpan hasil ke results.txt dan grafik loss ke loss_curves.png

Cara menjalankan (lihat juga README.md):
    python tinygpt.py --mode char
    python tinygpt.py --mode word
    python tinygpt.py --mode bpe
    python tinygpt.py --mode all      # menjalankan & membandingkan ketiganya
"""

import argparse
import math
import time

import torch
import matplotlib.pyplot as plt

from transformer_blocks import GPT
from tokenizers_custom import get_tokenizer

torch.manual_seed(1337)

# -----------------------------
# Konfigurasi (boleh diubah)
# -----------------------------
CONFIG = {
    "block_size": 64,        # panjang konteks (jumlah token)
    "n_embd": 128,           # dimensi embedding
    "n_head": 4,             # jumlah attention head
    "n_layer": 4,            # jumlah blok transformer
    "dropout": 0.1,
    "batch_size": 32,
    "max_iters": 1500,       # jumlah iterasi training
    "eval_interval": 150,
    "eval_iters": 50,
    "lr": 3e-4,
    "bpe_vocab_size": 400,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
}


def load_corpus(path="corpus.txt"):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def get_batches(data: torch.Tensor, block_size: int, batch_size: int, device: str):
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model, train_data, val_data, cfg):
    model.eval()
    out = {}
    for split, data in [("train", train_data), ("val", val_data)]:
        losses = torch.zeros(cfg["eval_iters"])
        for k in range(cfg["eval_iters"]):
            xb, yb = get_batches(data, cfg["block_size"], cfg["batch_size"], cfg["device"])
            _, loss = model(xb, yb)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def train_one_mode(mode: str, raw_text: str, cfg: dict):
    print(f"\n{'=' * 60}")
    print(f"MODE TOKENISASI: {mode.upper()}")
    print(f"{'=' * 60}")

    tokenizer = get_tokenizer(mode, raw_text, bpe_vocab_size=cfg["bpe_vocab_size"])
    ids = tokenizer.encode(raw_text)
    print(f"Ukuran vocabulary : {tokenizer.vocab_size}")
    print(f"Jumlah token total: {len(ids)}")

    if len(ids) < cfg["block_size"] * 2:
        # fallback agar tetap bisa berjalan pada corpus kecil dengan vocab besar (mis. word-level)
        cfg = dict(cfg)
        cfg["block_size"] = max(8, len(ids) // 4)

    data = torch.tensor(ids, dtype=torch.long)
    n = int(0.9 * len(data))
    train_data, val_data = data[:n], data[n:]

    model = GPT(
        vocab_size=tokenizer.vocab_size,
        n_embd=cfg["n_embd"],
        n_head=cfg["n_head"],
        n_layer=cfg["n_layer"],
        block_size=cfg["block_size"],
        dropout=cfg["dropout"],
    ).to(cfg["device"])

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Jumlah parameter model: {n_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"])

    history = {"iter": [], "train_loss": [], "val_loss": []}
    start_time = time.time()

    for it in range(cfg["max_iters"] + 1):
        if it % cfg["eval_interval"] == 0 or it == cfg["max_iters"]:
            losses = estimate_loss(model, train_data, val_data, cfg)
            history["iter"].append(it)
            history["train_loss"].append(losses["train"])
            history["val_loss"].append(losses["val"])
            print(f"  iter {it:5d} | train loss {losses['train']:.4f} | "
                  f"val loss {losses['val']:.4f} | val ppl {math.exp(losses['val']):.2f}")

        xb, yb = get_batches(train_data, cfg["block_size"], cfg["batch_size"], cfg["device"])
        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    train_time = time.time() - start_time

    # Generate sample text
    context = torch.zeros((1, 1), dtype=torch.long, device=cfg["device"])
    generated_ids = model.generate(context, max_new_tokens=120, temperature=0.9, top_k=40)[0].tolist()
    generated_text = tokenizer.decode(generated_ids)

    final_val_loss = history["val_loss"][-1]
    result = {
        "mode": mode,
        "vocab_size": tokenizer.vocab_size,
        "n_params": n_params,
        "train_time_sec": train_time,
        "final_train_loss": history["train_loss"][-1],
        "final_val_loss": final_val_loss,
        "final_val_ppl": math.exp(final_val_loss),
        "generated_text": generated_text,
        "history": history,
    }
    return result


def plot_loss_curves(results: list, out_path="loss_curves.png"):
    plt.figure(figsize=(8, 5))
    for r in results:
        plt.plot(r["history"]["iter"], r["history"]["val_loss"], marker="o", label=f"{r['mode']} (val)")
    plt.xlabel("Iterasi")
    plt.ylabel("Loss (cross-entropy)")
    plt.title("Perbandingan Val Loss antar Mode Tokenisasi")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    print(f"\nGrafik loss disimpan ke: {out_path}")


def write_report(results: list, out_path="results.txt"):
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("HASIL EKSPERIMEN TINY-GPT DENGAN MINI CORPUS\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"{'Mode':<8}{'Vocab':<10}{'Params':<12}{'Waktu(s)':<12}"
                f"{'TrainLoss':<12}{'ValLoss':<12}{'ValPPL':<10}\n")
        f.write("-" * 76 + "\n")
        for r in results:
            f.write(f"{r['mode']:<8}{r['vocab_size']:<10}{r['n_params']:<12,}"
                     f"{r['train_time_sec']:<12.2f}{r['final_train_loss']:<12.4f}"
                     f"{r['final_val_loss']:<12.4f}{r['final_val_ppl']:<10.2f}\n")

        f.write("\n\nCONTOH HASIL GENERATE TEKS PER MODE\n")
        f.write("=" * 60 + "\n")
        for r in results:
            f.write(f"\n--- Mode: {r['mode']} ---\n")
            f.write(r["generated_text"] + "\n")

    print(f"Laporan hasil disimpan ke: {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Tiny-GPT dengan Mini Corpus")
    parser.add_argument("--mode", type=str, default="all",
                         choices=["char", "word", "bpe", "all"],
                         help="Mode tokenisasi yang digunakan")
    parser.add_argument("--corpus", type=str, default="corpus.txt")
    args = parser.parse_args()

    raw_text = load_corpus(args.corpus)
    print(f"Corpus dimuat: {len(raw_text)} karakter, {len(raw_text.split())} kata")
    print(f"Device: {CONFIG['device']}")

    modes = ["char", "word", "bpe"] if args.mode == "all" else [args.mode]

    results = []
    for mode in modes:
        result = train_one_mode(mode, raw_text, CONFIG)
        results.append(result)

    write_report(results)
    if len(results) > 1:
        plot_loss_curves(results)

    print("\nSELESAI. Lihat results.txt (dan loss_curves.png jika mode=all) untuk analisis.")


if __name__ == "__main__":
    main()
