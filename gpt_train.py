"""Train the Urdu MiniGPT (Member 3).

Run from the repository root:

    python gpt_train.py --train-ids artifacts/data/train.npy \
      --val-ids artifacts/data/val.npy \
      --tokenizer artifacts/tokenizer/tokenizer.model \
      --context-length 128 --d-model 128 --heads 4 --layers 4 \
      --dropout 0.1 --seed 42 --max-steps 1000 --out-dir runs/baseline

Batches use x = ids[i:i+T] and y = ids[i+1:i+T+1] with random start indices;
cross-entropy is applied over [B*T, V] logits and [B*T] targets. Validation
runs on fixed non-overlapping windows from the start of the array, with
dropout off and gradients disabled, so every evaluation is repeatable.
best.pt is saved whenever validation loss improves. The run directory also
receives metrics.csv (step,train_loss,val_loss) and run_config.json.
"""

import argparse
import csv
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from gpt_model import GPT, GPTConfig, load_checkpoint, save_checkpoint
from tokenizer import UrduTokenizer


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-ids", type=Path, required=True,
                        help="1-D int64 token array, e.g. artifacts/data/train.npy")
    parser.add_argument("--val-ids", type=Path, required=True,
                        help="1-D int64 token array, e.g. artifacts/data/val.npy")
    parser.add_argument("--tokenizer", type=Path, required=True,
                        help="tokenizer .model file; its sha256 is stored in the checkpoint")
    parser.add_argument("--vocab-size", type=int, default=None,
                        help="override the vocabulary size (default: tokenizer vocab_size)")
    parser.add_argument("--context-length", type=int, default=128)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--eval-every", type=int, default=100,
                        help="validate every N steps and at the final step")
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--device", default="auto",
                        help="auto | cpu | cuda (auto uses CUDA when available)")
    parser.add_argument("--out-dir", type=Path, required=True,
                        help="e.g. runs/baseline; receives best.pt, metrics.csv, run_config.json")
    args = parser.parse_args(argv)
    if args.max_steps < 1:
        parser.error("--max-steps must be >= 1")
    if args.batch_size < 1 or args.eval_batch_size < 1:
        parser.error("batch sizes must be >= 1")
    if args.lr <= 0 or args.warmup_steps < 0:
        parser.error("--lr must be positive and --warmup-steps >= 0")
    if not 0.0 <= args.dropout < 1.0:
        parser.error("--dropout must be in [0, 1)")
    return args


def resolve_device(name):
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_ids(path, context_length):
    ids = np.load(path, allow_pickle=False)
    if ids.ndim != 1:
        raise ValueError(f"{path} must be a 1-D token array, got shape {ids.shape}")
    if ids.dtype != np.int64:
        ids = ids.astype(np.int64)
    if len(ids) < context_length + 2:
        raise ValueError(f"{path} has {len(ids)} tokens; need at least context_length + 2")
    return ids


def sample_batch(ids, batch_size, context_length, generator, device):
    max_start = len(ids) - context_length - 1
    starts = torch.randint(max_start + 1, (batch_size,), generator=generator).tolist()
    x = torch.stack([torch.from_numpy(ids[s:s + context_length]) for s in starts])
    y = torch.stack([torch.from_numpy(ids[s + 1:s + context_length + 1]) for s in starts])
    return x.to(device), y.to(device)


def build_windows(ids, context_length):
    starts = range(0, len(ids) - context_length, context_length)
    x = torch.stack([torch.from_numpy(ids[s:s + context_length]) for s in starts])
    y = torch.stack([torch.from_numpy(ids[s + 1:s + context_length + 1]) for s in starts])
    return x, y


@torch.no_grad()
def evaluate(model, windows_x, windows_y, device, batch_size):
    model.eval()
    total_nll = 0.0
    targets = 0
    for i in range(0, len(windows_x), batch_size):
        logits = model(windows_x[i:i + batch_size].to(device))
        nll = F.cross_entropy(
            logits.float().reshape(-1, logits.size(-1)),
            windows_y[i:i + batch_size].to(device).reshape(-1),
            reduction="sum",
        )
        total_nll += nll.item()
        targets += windows_y[i:i + batch_size].numel()
    return total_nll / targets


def lr_at(step, base_lr, warmup_steps, max_steps, min_frac=0.1):
    if step <= warmup_steps:
        return base_lr * step / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    min_lr = base_lr * min_frac
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def make_optimizer(model, lr, weight_decay):
    decay, no_decay = [], []
    for parameter in model.parameters():
        if not parameter.requires_grad:
            continue
        (decay if parameter.dim() >= 2 else no_decay).append(parameter)
    groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95))


def verify_reload(model, out_dir, device, windows_x):
    reloaded, checkpoint = load_checkpoint(out_dir / "best.pt", device=device)
    reloaded.eval()
    with torch.no_grad():
        logits = model(windows_x[:8].to(device))
        logits_reloaded = reloaded(windows_x[:8].to(device))
    torch.testing.assert_close(logits, logits_reloaded, rtol=1e-4, atol=1e-5)
    return checkpoint


def main(argv=None):
    args = parse_args(argv)
    device = resolve_device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    torch.manual_seed(args.seed)

    tokenizer = UrduTokenizer.load(args.tokenizer)
    vocab_size = args.vocab_size if args.vocab_size is not None else tokenizer.vocab_size
    tokenizer_sha256 = hashlib.sha256(args.tokenizer.read_bytes()).hexdigest()
    train_ids = load_ids(args.train_ids, args.context_length)
    val_ids = load_ids(args.val_ids, args.context_length)

    config = GPTConfig(
        vocab_size=vocab_size,
        context_length=args.context_length,
        d_model=args.d_model,
        n_heads=args.heads,
        n_layers=args.layers,
        dropout=args.dropout,
    )
    model = GPT(config).to(device)
    parameters = model.num_parameters()
    windows_x, windows_y = build_windows(val_ids, args.context_length)
    generator = torch.Generator().manual_seed(args.seed)
    optimizer = make_optimizer(model, args.lr, args.weight_decay)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.out_dir / "metrics.csv"
    metrics_file = metrics_path.open("w", newline="", encoding="utf-8")
    metrics_writer = csv.writer(metrics_file)
    metrics_writer.writerow(["step", "train_loss", "val_loss"])

    tokens_processed = 0
    best_val_loss = math.inf
    best_step = 0
    train_loss_sum = 0.0
    train_loss_steps = 0
    rows = []
    started = time.perf_counter()
    print(f"device {device} | {parameters:,} trainable parameters | "
          f"train {len(train_ids):,} tokens | val {len(val_ids):,} tokens | "
          f"{len(windows_x)} fixed validation windows | tokenizer sha {tokenizer_sha256[:12]}...")

    for step in range(1, args.max_steps + 1):
        lr = lr_at(step, args.lr, args.warmup_steps, args.max_steps)
        for group in optimizer.param_groups:
            group["lr"] = lr

        model.train()
        x, y = sample_batch(train_ids, args.batch_size, args.context_length, generator, device)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        train_loss_sum += loss.item()
        train_loss_steps += 1
        tokens_processed += args.batch_size * args.context_length

        if step % args.eval_every == 0 or step == args.max_steps:
            train_loss = train_loss_sum / train_loss_steps
            train_loss_sum = 0.0
            train_loss_steps = 0
            val_loss = evaluate(model, windows_x, windows_y, device, args.eval_batch_size)
            metrics_writer.writerow([step, f"{train_loss:.6f}", f"{val_loss:.6f}"])
            metrics_file.flush()
            rows.append((step, train_loss, val_loss))
            marker = ""
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_step = step
                save_checkpoint(args.out_dir / "best.pt", model, tokenizer_sha256, step, val_loss)
                verify_reload(model, args.out_dir, device, windows_x)
                marker = " (saved best.pt, reload reproduces eval logits)"
            elapsed = time.perf_counter() - started
            print(f"step {step:>5}/{args.max_steps} | train {train_loss:.4f} | "
                  f"val {val_loss:.4f} | val ppl {math.exp(val_loss):.1f} | "
                  f"lr {lr:.2e} | {elapsed:.0f}s{marker}")

    metrics_file.close()
    train_seconds = time.perf_counter() - started
    final_train_loss = rows[-1][1]
    final_val_loss = rows[-1][2]

    _, saved_checkpoint = load_checkpoint(args.out_dir / "best.pt", device="cpu")
    print(f"best.pt verified: step {saved_checkpoint['step']} | "
          f"val {saved_checkpoint['val_loss']:.4f} | reload reproduced eval logits at every save")

    run_config = {
        "seed": args.seed,
        "device": str(device),
        "train_file": str(args.train_ids),
        "val_file": str(args.val_ids),
        "tokenizer": str(args.tokenizer),
        "tokenizer_sha256": tokenizer_sha256,
        "hyperparameters": {
            "context_length": args.context_length,
            "d_model": args.d_model,
            "n_heads": args.heads,
            "n_layers": args.layers,
            "dropout": args.dropout,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "warmup_steps": args.warmup_steps,
            "weight_decay": args.weight_decay,
            "grad_clip": args.grad_clip,
            "max_steps": args.max_steps,
            "eval_every": args.eval_every,
            "lr_schedule": "linear warmup then cosine to 0.1 * lr",
        },
        "trainable_parameters": parameters,
        "train_tokens": int(len(train_ids)),
        "val_tokens": int(len(val_ids)),
        "tokens_processed": tokens_processed,
        "train_seconds": round(train_seconds, 1),
        "final_train_loss": final_train_loss,
        "final_val_loss": final_val_loss,
        "final_val_perplexity": math.exp(final_val_loss),
        "best_val_loss": best_val_loss,
        "best_step": best_step,
    }
    (args.out_dir / "run_config.json").write_text(
        json.dumps(run_config, indent=2) + "\n", encoding="utf-8"
    )
    print(f"tokens processed ~{tokens_processed:,} ({tokens_processed / len(train_ids):.1f} "
          f"epochs) in {train_seconds:.0f}s")
    print(f"final train {final_train_loss:.4f} | final val {final_val_loss:.4f} | "
          f"best val {best_val_loss:.4f} at step {best_step}")
    print(f"wrote {metrics_path}, {args.out_dir / 'run_config.json'}, {args.out_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
