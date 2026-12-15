"""
Attention-based hallucination classifier — v7.

Dataset: 2985 samples, 5.6:1 ratio (2533 correct / 452 incorrect).

Changes from v6:
  - DATASET_DIR updated.
  - BATCH_SIZE 32: larger batches efficient with cached I/O; halves
    Python loop overhead per epoch vs batch 16.
  - FOCAL_GAMMA 1.5: ratio dropped 6.3->5.6:1, slightly less aggressive.
  - num_workers 4 + persistent_workers + prefetch_factor: keeps GPU
    fed between batches, eliminates worker restart overhead per epoch.
  - Architecture and all other hyperparameters unchanged.
"""

import csv
import random
from pathlib import Path
from collections import Counter

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import ReduceLROnPlateau

from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, confusion_matrix,
    f1_score, precision_score, recall_score,
)

# ============================================================
# CONFIG
# ============================================================

DATASET_DIR   = "MyCompressedArchive(1)"
CACHE_DIR     = "attention_cache"   # preprocessed tensors live here
LOG_CSV       = "training_log.csv"  # one row per epoch, plot anytime
BATCH_SIZE    = 32
EPOCHS        = 80
LEARNING_RATE = 8e-5
MAX_SEQ_LEN   = 64
LAST_N_LAYERS = 4
FOCAL_GAMMA   = 1.0
NUM_CLASSES   = 2
DEVICE        = "cuda" if torch.cuda.is_available() else "cpu"
SEED          = 42
PATIENCE      = 15

LABEL_MAP   = {"incorrect": 0, "correct": 1}
CLASS_NAMES = ["incorrect", "correct"]

# ============================================================
# REPRODUCIBILITY
# ============================================================

def seed_everything(seed=SEED):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# ============================================================
# SAFE DTYPE CAST
# ============================================================

def _to_float32(obj):
    if isinstance(obj, torch.Tensor):
        return obj.float().cpu()
    if isinstance(obj, (tuple, list)):
        return type(obj)(_to_float32(x) for x in obj)
    return obj

# ============================================================
# SCALAR FEATURES
# ============================================================

def _scalar_features(head_attn: torch.Tensor) -> list[float]:
    eps      = 1e-8
    entropy  = -(head_attn * torch.log(head_attn + eps)).sum(dim=-1).mean().item()
    seq      = head_attn.shape[-1]
    pos      = torch.arange(seq, dtype=torch.float32)
    max_pos  = head_attn.argmax(dim=-1).float()
    locality = (pos - max_pos).abs().mean().item()
    sink     = head_attn.max(dim=-1).values.mean().item()
    return [entropy, locality, sink]

# ============================================================
# SHARED SPATIAL HELPERS
# ============================================================

def _spatial_normalise(x: torch.Tensor, max_len: int) -> torch.Tensor:
    x = x[..., :max_len, :max_len]
    ph, pw = max_len - x.shape[-2], max_len - x.shape[-1]
    if ph > 0 or pw > 0:
        x = F.pad(x, (0, pw, 0, ph))
    x = torch.log1p(torch.clamp(x, min=0.0))
    x = (x - x.mean()) / (x.std() + 1e-8)
    return torch.clamp(x, -5.0, 5.0).float()

def _append_entropy_channels(x: torch.Tensor) -> torch.Tensor:
    eps = 1e-8
    ent = -(x * torch.log(x + eps)).sum(dim=-1)
    ent = ent.unsqueeze(-1).expand(-1, -1, x.shape[-1])
    return torch.cat([x, ent], dim=0)

def _stack_layers(layer_list: list[torch.Tensor], n: int) -> torch.Tensor:
    min_seq = min(t.shape[-1] for t in layer_list)
    aligned = [t[..., :min_seq, :min_seq] for t in layer_list]
    x = torch.stack(aligned)
    if x.shape[0] >= n:
        x = x[-n:]
    else:
        pad = torch.zeros(n - x.shape[0], *x.shape[1:])
        x = torch.cat([pad, x], dim=0)
    return x

# ============================================================
# PREPROCESSING
# ============================================================

def preprocess_generation_attention(raw, last_n=LAST_N_LAYERS, max_len=MAX_SEQ_LEN):
    raw   = _to_float32(raw)
    valid = [i for i in range(len(raw[0])) if raw[0][i] is not None]
    if not valid:
        raise ValueError("All generation attention layers are None.")

    layer_means = []
    for li in valid:
        rows = [raw[t][li].squeeze(0)[:, -1, :]
                for t in range(len(raw)) if raw[t][li] is not None]
        if not rows:
            continue
        min_k   = min(r.shape[-1] for r in rows)
        mean_1d = torch.stack([r[..., :min_k] for r in rows]).mean(0)
        mean_2d = mean_1d.unsqueeze(-2) * mean_1d.unsqueeze(-1)
        mean_2d = mean_2d / mean_2d.sum(-1, keepdim=True).clamp_min(1e-8)
        layer_means.append(mean_2d)

    if not layer_means:
        raise ValueError("Could not extract any generation attention layers.")

    x = _stack_layers(layer_means, last_n)
    scalars = [v for layer in x for head in layer for v in _scalar_features(head)]
    x = x.reshape(x.shape[0] * x.shape[1], x.shape[2], x.shape[3])
    x = _append_entropy_channels(x)
    x = _spatial_normalise(x, max_len)
    return x, torch.tensor(scalars, dtype=torch.float32)


def preprocess_prefill_attention(raw, last_n=LAST_N_LAYERS, max_len=MAX_SEQ_LEN):
    raw        = _to_float32(raw)
    layer_list = [item.squeeze(0) for item in raw
                  if isinstance(item, torch.Tensor)
                  and item.squeeze(0).dim() == 3
                  and item.squeeze(0).shape[-1] == item.squeeze(0).shape[-2]]
    if not layer_list:
        raise ValueError("No valid prefill layers found.")

    x = _stack_layers(layer_list, last_n)
    scalars = [v for layer in x for head in layer for v in _scalar_features(head)]
    x = x.reshape(x.shape[0] * x.shape[1], x.shape[2], x.shape[3])
    x = _append_entropy_channels(x)
    x = _spatial_normalise(x, max_len)
    return x, torch.tensor(scalars, dtype=torch.float32)

# ============================================================
# CACHE  — build once, load forever
# ============================================================

def build_cache(raw_samples: list[dict], cache_dir: str) -> list[dict]:
    """
    Preprocess every sample and save as a single .pt file per sample.
    Each cache file contains:
        {attn, pre, attn_sc, pre_sc, label}   — all float32 CPU tensors.

    Returns an updated sample list pointing at cache files.
    Skips samples that are already cached (safe to re-run).
    Prints a progress line every 100 samples.
    """
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)

    cached_samples = []
    skipped = 0

    for i, s in enumerate(raw_samples):
        out_file = cache_path / f"sample_{i:05d}.pt"

        if out_file.exists():
            # Already cached — just record it
            cached_samples.append({
                "cache_file": out_file,
                "label":      s["label"],
            })
            skipped += 1
            continue

        try:
            gen_raw = torch.load(s["attention"], map_location="cpu")
            attn_spatial, attn_scalars = preprocess_generation_attention(gen_raw)
            del gen_raw

            if s["prefill"] is not None:
                pre_raw = torch.load(s["prefill"], map_location="cpu")
                pre_spatial, pre_scalars = preprocess_prefill_attention(pre_raw)
                del pre_raw
            else:
                pre_spatial = attn_spatial.clone()
                pre_scalars = attn_scalars.clone()

            torch.save({
                "attn":    attn_spatial,
                "pre":     pre_spatial,
                "attn_sc": attn_scalars,
                "pre_sc":  pre_scalars,
                "label":   s["label"],
            }, out_file)

            cached_samples.append({
                "cache_file": out_file,
                "label":      s["label"],
            })

        except Exception as e:
            print(f"  [warn] skipping sample {i}: {e}")
            continue

        if (i + 1) % 100 == 0 or i == 0:
            print(f"  Cached {i+1}/{len(raw_samples)} "
                  f"({skipped} already existed)")

    if skipped == len(raw_samples):
        print(f"  All {skipped} samples already cached — skipping preprocessing.")
    else:
        print(f"  Cache complete: {len(cached_samples)} samples "
              f"({skipped} pre-existing) in '{cache_dir}'")

    return cached_samples

# ============================================================
# DATASET  — loads from cache only, very fast
# ============================================================

class CachedAttentionDataset(Dataset):
    """
    Loads preprocessed tensors from cache files.
    __getitem__ is a single torch.load on a small float32 file —
    typically <1ms vs >100ms for raw preprocessing.
    """

    def __init__(self, cached_samples: list[dict]) -> None:
        self.samples = cached_samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        data = torch.load(self.samples[idx]["cache_file"], map_location="cpu")
        return {
            "attention":    data["attn"],
            "prefill":      data["pre"],
            "attn_scalars": data["attn_sc"],
            "pre_scalars":  data["pre_sc"],
            "label":        torch.tensor(data["label"], dtype=torch.long),
        }

# ============================================================
# RAW SAMPLE SCANNER  — only used during cache build
# ============================================================

def scan_raw_samples(root_dir: str) -> list[dict]:
    samples = []
    root    = Path(root_dir)
    for label_name, label in LABEL_MAP.items():
        folder = root / label_name
        if not folder.exists():
            print(f"  [warn] missing folder: {folder}")
            continue
        for attn_file in sorted(folder.glob("*_attentions.pt")):
            base         = attn_file.name.replace("_attentions.pt", "")
            prefill_file = folder / f"{base}_prefill_attn.pt"
            json_file    = folder / f"{base}.json"
            if not json_file.exists():
                continue
            samples.append({
                "attention": attn_file,
                "prefill":   prefill_file if prefill_file.exists() else None,
                "label":     label,
            })
    print(f"Found {len(samples)} raw samples.")
    return samples

# ============================================================
# FOCAL LOSS
# ============================================================

class FocalLoss(nn.Module):
    def __init__(self, alpha: torch.Tensor, gamma: float = 2.0):
        super().__init__()
        self.register_buffer("alpha", alpha)
        self.gamma = gamma

    def forward(self, logits, targets):
        ce      = F.cross_entropy(logits, targets, reduction="none")
        pt      = torch.exp(-ce)
        alpha_t = self.alpha[targets]
        return (alpha_t * (1 - pt) ** self.gamma * ce).mean()

# ============================================================
# MODEL
# ============================================================

class SEBlock(nn.Module):
    def __init__(self, ch: int, r: int = 8):
        super().__init__()
        mid = max(1, ch // r)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(ch, mid, bias=False), nn.ReLU(),
            nn.Linear(mid, ch, bias=False), nn.Sigmoid(),
        )
    def forward(self, x):
        b, c = x.shape[:2]
        return x * self.fc(self.pool(x).view(b, c)).view(b, c, 1, 1)

class ResBlock(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1, bias=False), nn.GroupNorm(8, ch), nn.GELU(),
            nn.Conv2d(ch, ch, 3, padding=1, bias=False), nn.GroupNorm(8, ch),
        )
        self.se  = SEBlock(ch)
        self.act = nn.GELU()
    def forward(self, x):
        return self.act(self.se(self.body(x)) + x)

class SpatialEncoder(nn.Module):
    def __init__(self, in_channels: int, embed_dim: int = 192):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 64, 5, padding=2, bias=False),
            nn.GroupNorm(8, 64), nn.GELU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 128), nn.GELU(),
            ResBlock(128),
            nn.Conv2d(128, 256, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 256), nn.GELU(),
            ResBlock(256),
            ResBlock(256),
            nn.AdaptiveAvgPool2d(1),
        )
        self.proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, embed_dim), nn.GELU(), nn.Dropout(0.1),
        )
    def forward(self, x):
        return self.proj(self.net(x))

class HallucinationClassifier(nn.Module):
    def __init__(self, in_channels: int, scalar_dim: int,
                 embed_dim: int = 192, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.gen_enc = SpatialEncoder(in_channels, embed_dim)
        self.pre_enc = SpatialEncoder(in_channels, embed_dim)
        self.gate = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim), nn.GELU(),
            nn.Linear(embed_dim, 2), nn.Softmax(dim=-1),
        )
        self.scalar_mlp = nn.Sequential(
            nn.Linear(scalar_dim * 2, 64), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(64, 32),             nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Linear(embed_dim + 32, 256), nn.GELU(), nn.Dropout(0.35),
            nn.Linear(256, 64),             nn.GELU(), nn.Dropout(0.35),
            nn.Linear(64, num_classes),
        )

    def forward(self, attn, pre, attn_sc, pre_sc):
        a     = self.gen_enc(attn)
        p     = self.pre_enc(pre)
        g     = self.gate(torch.cat([a, p], dim=1))
        fused = g[:, 0:1] * a + g[:, 1:2] * p
        sc    = self.scalar_mlp(torch.cat([attn_sc, pre_sc], dim=1))
        return self.head(torch.cat([fused, sc], dim=1))

# ============================================================
# TRAIN / EVAL
# ============================================================

def train_one_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss = 0.0
    all_preds, all_labels = [], []

    for batch in loader:
        optimizer.zero_grad()
        logits = model(
            batch["attention"].to(DEVICE),
            batch["prefill"].to(DEVICE),
            batch["attn_scalars"].to(DEVICE),
            batch["pre_scalars"].to(DEVICE),
        )
        labels = batch["label"].to(DEVICE)
        loss   = criterion(logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        total_loss += loss.item()
        all_preds.extend(logits.argmax(1).cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    acc = 100.0 * sum(p == l for p, l in zip(all_preds, all_labels)) / len(all_labels)
    print(f"  [train] dist={Counter(all_preds)}")
    return total_loss / len(loader), acc


@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    total_loss = 0.0
    all_preds, all_labels = [], []

    for batch in loader:
        logits = model(
            batch["attention"].to(DEVICE),
            batch["prefill"].to(DEVICE),
            batch["attn_scalars"].to(DEVICE),
            batch["pre_scalars"].to(DEVICE),
        )
        labels = batch["label"].to(DEVICE)
        total_loss += criterion(logits, labels).item()
        all_preds.extend(logits.argmax(1).cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    acc      = 100.0 * sum(p == l for p, l in zip(all_preds, all_labels)) / len(all_labels)
    macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)

    # Per-class metrics (index 0 = incorrect, index 1 = correct)
    prec  = precision_score(all_labels, all_preds, average=None, zero_division=0)
    rec   = recall_score(all_labels, all_preds, average=None, zero_division=0)
    f1s   = f1_score(all_labels, all_preds, average=None, zero_division=0)

    print(f"\n  [val] dist={Counter(all_preds)}")
    print("  Confusion matrix:")
    print(confusion_matrix(all_labels, all_preds))
    print("  Classification report:")
    print(classification_report(all_labels, all_preds,
                                target_names=CLASS_NAMES, zero_division=0))

    return (
        total_loss / len(loader),
        acc,
        macro_f1,
        # per-class: [incorrect, correct]
        float(prec[0]), float(rec[0]), float(f1s[0]),   # incorrect
        float(prec[1]), float(rec[1]), float(f1s[1]),   # correct
    )

# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    seed_everything()

    # --------------------------------------------------------
    # Step 1: scan raw files and build/load cache
    # --------------------------------------------------------
    print("=" * 60)
    print("Building preprocessing cache (skips if already done)")
    print("=" * 60)

    raw_samples    = scan_raw_samples(DATASET_DIR)
    cached_samples = build_cache(raw_samples, CACHE_DIR)

    all_labels = [s["label"] for s in cached_samples]
    print("Class distribution:", Counter(all_labels))

    # --------------------------------------------------------
    # Step 2: probe one sample to get tensor dims
    # --------------------------------------------------------
    probe_data  = torch.load(cached_samples[0]["cache_file"], map_location="cpu")
    in_channels = probe_data["attn"].shape[0]
    scalar_dim  = probe_data["attn_sc"].shape[0]
    print(f"in_channels={in_channels}  scalar_dim={scalar_dim}")

    # --------------------------------------------------------
    # Step 3: split
    # --------------------------------------------------------
    indices  = list(range(len(cached_samples)))
    train_idx, val_idx = train_test_split(
        indices, test_size=0.2, stratify=all_labels, random_state=SEED
    )
    train_labels = [all_labels[i] for i in train_idx]

    train_ds = torch.utils.data.Subset(CachedAttentionDataset(cached_samples), train_idx)
    val_ds   = torch.utils.data.Subset(CachedAttentionDataset(cached_samples), val_idx)
    print(f"Train={len(train_ds)}  Val={len(val_ds)}")

    # --------------------------------------------------------
    # Step 4: loss, loaders, model
    # --------------------------------------------------------
    counts = torch.bincount(torch.tensor(train_labels), minlength=NUM_CLASSES).float()
    alpha  = sum(counts) / counts.clamp_min(1e-8)
    alpha  = alpha / alpha.sum()  # normalise to sum=1
    alpha  = alpha.to(DEVICE)
    print(f"Focal alpha: {[round(v,4) for v in alpha.cpu().tolist()]}")

    # num_workers=4: pure file I/O in __getitem__, safe to parallelise
    # persistent_workers: avoids worker restart between epochs
    # prefetch_factor: each worker pre-loads 2 batches ahead of GPU
    _nw = min(4, __import__("os").cpu_count() or 1)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=_nw, pin_memory=torch.cuda.is_available(),
                              persistent_workers=(_nw > 0),
                              prefetch_factor=2 if _nw > 0 else None)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=_nw, pin_memory=torch.cuda.is_available(),
                              persistent_workers=(_nw > 0),
                              prefetch_factor=2 if _nw > 0 else None)

    model = HallucinationClassifier(
        in_channels=in_channels,
        scalar_dim=scalar_dim,
    ).to(DEVICE)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable params: {n_params:,}")

    with torch.no_grad():
        priors = counts / counts.sum()
        model.head[-1].bias.copy_(torch.log(priors.to(DEVICE) + 1e-8))

    criterion = FocalLoss(alpha=alpha, gamma=FOCAL_GAMMA)
    optimizer = torch.optim.AdamW(model.parameters(),
                                  lr=LEARNING_RATE, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=LEARNING_RATE, epochs=EPOCHS, steps_per_epoch=len(train_loader), pct_start=0.1
    )

    best_macro_f1     = 0.0
    epochs_no_improve = 0

    # --------------------------------------------------------
    # CSV logger — append one row per epoch
    # --------------------------------------------------------
    csv_fields = [
        "epoch",
        "train_loss", "train_acc",
        "val_loss",   "val_acc",
        "macro_f1",
        "inc_precision", "inc_recall", "inc_f1",
        "cor_precision", "cor_recall", "cor_f1",
        "lr",
    ]
    log_path = Path(LOG_CSV)
    write_header = not log_path.exists()
    log_file = open(log_path, "a", newline="")
    csv_writer = csv.DictWriter(log_file, fieldnames=csv_fields)
    if write_header:
        csv_writer.writeheader()

    print("=" * 60)
    print("Training")
    print("=" * 60)

    for epoch in range(EPOCHS):
        print(f"\nEpoch {epoch+1}/{EPOCHS}")
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, criterion
        )
        (val_loss, val_acc, macro_f1,
         inc_p, inc_r, inc_f1,
         cor_p, cor_r, cor_f1) = evaluate(model, val_loader, criterion)

        lr_now = optimizer.param_groups[0]["lr"]

        print(f"  train_loss={train_loss:.4f}  train_acc={train_acc:.1f}%  "
              f"val_loss={val_loss:.4f}  val_acc={val_acc:.1f}%  "
              f"macro_f1={macro_f1:.4f}  lr={lr_now:.2e}")

        # Write CSV row
        csv_writer.writerow({
            "epoch":         epoch + 1,
            "train_loss":    round(train_loss, 6),
            "train_acc":     round(train_acc,  4),
            "val_loss":      round(val_loss,   6),
            "val_acc":       round(val_acc,    4),
            "macro_f1":      round(macro_f1,   6),
            "inc_precision": round(inc_p,      6),
            "inc_recall":    round(inc_r,      6),
            "inc_f1":        round(inc_f1,     6),
            "cor_precision": round(cor_p,      6),
            "cor_recall":    round(cor_r,      6),
            "cor_f1":        round(cor_f1,     6),
            "lr":            lr_now,
        })
        log_file.flush()   # visible to plotter while training is running

        if macro_f1 > best_macro_f1:
            best_macro_f1     = macro_f1
            epochs_no_improve = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "macro_f1":         macro_f1,
                "epoch":            epoch + 1,
                "in_channels":      in_channels,
                "scalar_dim":       scalar_dim,
            }, "best_attention_classifier.pt")
            print(f"Saved (macro_f1={macro_f1:.4f})")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= PATIENCE:
                print(f"  Early stopping at epoch {epoch+1} "
                      f"({PATIENCE} epochs without improvement)")
                break

    log_file.close()
    print("=" * 60)
    print(f"Best macro F1: {best_macro_f1:.4f}")
    print(f"Training log saved to: {LOG_CSV}")
    print("=" * 60)