import json
import random
from pathlib import Path
from collections import Counter

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import (
    Dataset,
    DataLoader,
    WeightedRandomSampler,
)

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
)

# ============================================================
# CONFIG
# ============================================================

DATASET_DIR = "attention_data"

BATCH_SIZE = 16
EPOCHS = 80
LEARNING_RATE = 3e-4

MAX_SEQ_LEN = 64
LAST_N_LAYERS = 4
NUM_HEADS = 8

NUM_CLASSES = 3

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

SEED = 42

LABEL_MAP = {"incorrect": 0, "partial": 1, "correct": 2}
CLASS_NAMES = ["incorrect", "partial", "correct"]

FOCAL_GAMMA = 2.0

# Dataset-level normalization
GLOBAL_MEAN = 0.15
GLOBAL_STD = 0.35

# ============================================================
# REPRODUCIBILITY
# ============================================================


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# FEATURE EXTRACTION
# ============================================================


def compute_entropy(attn, eps=1e-8):
    return -(attn * torch.log(attn + eps)).sum(dim=-1)


def compute_locality(attn):
    """
    Measures how local attention is.
    """

    seq = attn.shape[-1]

    pos = torch.arange(seq, device=attn.device)

    dist = (pos[None, :] - pos[:, None]).abs().float()

    weighted = attn * dist

    return weighted.mean()


def compute_sink_metric(attn):
    """
    Measures attention collapse onto sink tokens.
    """

    max_per_row = attn.max(dim=-1).values

    return max_per_row.mean()


def compute_head_diversity(attn):
    """
    Pairwise cosine diversity across heads.
    """

    h = attn.shape[0]

    flat = attn.reshape(h, -1)

    flat = F.normalize(flat, dim=-1)

    sim = flat @ flat.T

    diversity = 1.0 - sim.mean()

    return diversity


def preprocess_attention(
    attn_tensor,
    max_len: int = MAX_SEQ_LEN,
):
    """
    Returns:
        x: attention tensor [C, H, W]
        scalar_features: handcrafted metrics
    """

    layers = []

    for layer_idx, layer in enumerate(attn_tensor):

        tensor = None

        if isinstance(layer, torch.Tensor):
            tensor = layer

        elif isinstance(layer, (tuple, list)):

            for item in layer:
                if isinstance(item, torch.Tensor):
                    tensor = item
                    break

        if tensor is None:
            continue

        tensor = tensor.float().squeeze()

        if tensor.dim() != 3:
            continue

        h, s1, s2 = tensor.shape

        if s1 != s2:
            continue

        if h != NUM_HEADS:
            continue

        layers.append(tensor)

    if len(layers) == 0:
        raise ValueError("No valid attention matrices found.")

    min_seq = min(t.shape[-1] for t in layers)

    layers = [
        t[:, :min_seq, :min_seq]
        for t in layers
    ]

    x = torch.stack(layers, dim=0).float()

    # [L,H,S,S]

    if x.shape[0] >= LAST_N_LAYERS:
        x = x[-LAST_N_LAYERS:]
    else:

        pad = torch.zeros(
            LAST_N_LAYERS - x.shape[0],
            *x.shape[1:],
            dtype=x.dtype,
        )

        x = torch.cat([pad, x], dim=0)

    # flatten layers × heads

    x = x.reshape(
        x.shape[0] * x.shape[1],
        x.shape[2],
        x.shape[3],
    )

    # --------------------------------------------------------
    # handcrafted scalar features
    # --------------------------------------------------------

    scalar_features = []

    for head_attn in x:

        entropy_val = compute_entropy(
            head_attn
        ).mean()

        locality_val = compute_locality(
            head_attn
        )

        sink_val = compute_sink_metric(
            head_attn
        )

        scalar_features.extend([
            entropy_val,
            locality_val,
            sink_val,
        ])

    scalar_features = torch.tensor(
        scalar_features,
        dtype=torch.float32,
    )

    # --------------------------------------------------------
    # entropy maps
    # --------------------------------------------------------

    eps = 1e-8

    entropy = -(
        x * torch.log(x + eps)
    ).sum(dim=-1)

    entropy_map = (
        entropy.unsqueeze(-1)
        .repeat(1, 1, x.shape[-1])
    )

    # --------------------------------------------------------
    # diagonal maps
    # --------------------------------------------------------

    diag = torch.diagonal(
        x,
        dim1=-2,
        dim2=-1,
    )

    diag_map = (
        diag.unsqueeze(-1)
        .repeat(1, 1, x.shape[-1])
    )

    # concatenate channels

    x = torch.cat([
        x,
        entropy_map,
        diag_map,
    ], dim=0)

    # --------------------------------------------------------
    # crop/pad
    # --------------------------------------------------------

    x = x[..., :max_len, :max_len]

    pad_h = max_len - x.shape[-2]
    pad_w = max_len - x.shape[-1]

    if pad_h > 0 or pad_w > 0:

        x = F.pad(
            x,
            (0, pad_w, 0, pad_h),
        )

    # --------------------------------------------------------
    # normalization
    # --------------------------------------------------------

    x = torch.log1p(
        torch.clamp(x, min=0)
    )

    x = (
        x - GLOBAL_MEAN
    ) / GLOBAL_STD

    x = torch.clamp(x, -5.0, 5.0)

    return x.float(), scalar_features


# ============================================================
# DATASET
# ============================================================


class AttentionDataset(Dataset):

    def __init__(self, root_dir: str) -> None:

        self.samples = []

        root = Path(root_dir)

        for label_name, label in LABEL_MAP.items():

            folder = root / label_name

            if not folder.exists():
                print(f"[warn] folder not found: {folder}")
                continue

            for attn_file in sorted(folder.glob("*_attentions.pt")):

                base = attn_file.name.replace("_attentions.pt", "")

                prefill_file = folder / f"{base}_prefill_attn.pt"

                json_file = folder / f"{base}.json"

                if not prefill_file.exists():
                    continue

                if not json_file.exists():
                    continue

                self.samples.append({
                    "attention": attn_file,
                    "prefill": prefill_file,
                    "json": json_file,
                    "label": label,
                })

        print(f"Loaded {len(self.samples)} samples total.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):

        s = self.samples[idx]

        attn_raw = torch.load(
            s["attention"],
            map_location="cpu",
        )

        prefill_raw = torch.load(
            s["prefill"],
            map_location="cpu",
        )

        attention, attention_feats = preprocess_attention(attn_raw)

        prefill, prefill_feats = preprocess_attention(prefill_raw)

        if idx == 0:

            print("\n[Debug Sample]")
            print("attention:", attention.shape)
            print("prefill:", prefill.shape)

        return {
            "attention": attention,
            "prefill": prefill,

            "attention_feats": attention_feats,
            "prefill_feats": prefill_feats,

            "label": torch.tensor(
                s["label"],
                dtype=torch.long,
            ),
        }


# ============================================================
# MODEL
# ============================================================

class SmallAttentionEncoder(nn.Module):

    def __init__(
        self,
        in_channels,
        embed_dim=256,
    ):

        super().__init__()

        self.features = nn.Sequential(

            nn.Conv2d(
                in_channels,
                64,
                3,
                padding=1,
            ),

            nn.BatchNorm2d(64),
            nn.GELU(),

            nn.Conv2d(
                64,
                128,
                3,
                stride=2,
                padding=1,
            ),

            nn.BatchNorm2d(128),
            nn.GELU(),

            nn.Conv2d(
                128,
                256,
                3,
                stride=2,
                padding=1,
            ),

            nn.BatchNorm2d(256),
            nn.GELU(),

            nn.Conv2d(
                256,
                256,
                3,
                padding=1,
            ),

            nn.BatchNorm2d(256),
            nn.GELU(),
        )

        self.pool = nn.AdaptiveAvgPool2d((4, 4))

        self.proj = nn.Sequential(

            nn.Flatten(),

            nn.Linear(
                256 * 4 * 4,
                embed_dim,
            ),

            nn.GELU(),

            nn.Dropout(0.3),
        )

    def forward(self, x):

        x = self.features(x)

        x = self.pool(x)

        x = self.proj(x)

        return x

class HallucinationClassifier(nn.Module):

    def __init__(
        self,
        in_channels,
        feature_dim,
        num_classes=NUM_CLASSES,
        embed_dim=256,
    ):

        super().__init__()

        self.encoder = SmallAttentionEncoder(
            in_channels=in_channels,
            embed_dim=embed_dim,
        )

        self.gate = nn.Sequential(

            nn.Linear(
                embed_dim * 2,
                embed_dim,
            ),

            nn.GELU(),

            nn.Linear(embed_dim, 2),

            nn.Softmax(dim=-1),
        )

        self.feature_mlp = nn.Sequential(

            nn.Linear(
                feature_dim * 2,
                64,
            ),

            nn.GELU(),

            nn.Dropout(0.2),
        )

        self.classifier = nn.Sequential(

            nn.Linear(
                embed_dim + 64,
                256,
            ),

            nn.GELU(),

            nn.Dropout(0.3),

            nn.Linear(256, 128),

            nn.GELU(),

            nn.Dropout(0.3),

            nn.Linear(
                128,
                num_classes,
            ),
        )

    def forward(
        self,
        attention,
        prefill,
        attention_feats,
        prefill_feats,
    ):

        a = self.encoder(attention)

        p = self.encoder(prefill)

        g = self.gate(
            torch.cat([a, p], dim=1)
        )

        fused = (
            g[:, 0:1] * a
            + g[:, 1:2] * p
        )

        handcrafted = torch.cat([
            attention_feats,
            prefill_feats,
        ], dim=1)

        handcrafted = self.feature_mlp(
            handcrafted
        )

        fused = torch.cat([
            fused,
            handcrafted,
        ], dim=1)

        return self.classifier(fused)

# ============================================================
# TRAIN
# ============================================================

def train_one_epoch(
    model,
    loader,
    optimizer,
    scheduler,
    criterion,
    device,
):

    model.train()

    total_loss = 0.0

    all_preds = []
    all_labels = []

    total_grad_norm = 0.0

    for batch in loader:

        optimizer.zero_grad()

        logits = model(
            batch["attention"].to(device),
            batch["prefill"].to(device),

            batch["attention_feats"].to(device),
            batch["prefill_feats"].to(device),
        )

        labels = batch["label"].to(device)

        loss = criterion(logits, labels)

        loss.backward()

        gn = torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            1.0,
        )

        total_grad_norm += gn.item()

        optimizer.step()

        scheduler.step()

        total_loss += loss.item()

        preds = logits.argmax(dim=1)

        all_preds.extend(preds.cpu().tolist())

        all_labels.extend(labels.cpu().tolist())

    accuracy = 100.0 * sum(
        p == l
        for p, l in zip(all_preds, all_labels)
    ) / len(all_labels)

    print(
        f"  [train] dist={Counter(all_preds)} "
        f"grad_norm={total_grad_norm/len(loader):.3f}"
    )

    return total_loss / len(loader), accuracy


@torch.no_grad()
def evaluate(
    model,
    loader,
    criterion,
    device,
):

    model.eval()

    total_loss = 0.0

    all_preds = []
    all_labels = []
    all_probs = []

    for batch in loader:

        logits = model(
            batch["attention"].to(device),
            batch["prefill"].to(device),

            batch["attention_feats"].to(device),
            batch["prefill_feats"].to(device),
        )

        labels = batch["label"].to(device)

        loss = criterion(logits, labels)

        total_loss += loss.item()

        probs = torch.softmax(logits, dim=1)

        preds = logits.argmax(dim=1)

        all_preds.extend(preds.cpu().tolist())

        all_labels.extend(labels.cpu().tolist())

        all_probs.extend(probs.cpu().tolist())

    accuracy = 100.0 * sum(
        p == l
        for p, l in zip(all_preds, all_labels)
    ) / len(all_labels)

    macro_f1 = f1_score(
        all_labels,
        all_preds,
        average="macro",
    )

    print(f"\n[val] dist={Counter(all_preds)}")

    print("\nConfusion Matrix:")
    print(confusion_matrix(all_labels, all_preds))

    print("\nClassification Report:")
    print(classification_report(
        all_labels,
        all_preds,
        target_names=CLASS_NAMES,
        zero_division=0,
    ))

    print("\nSample probabilities:")
    for p in all_probs[:5]:
        print([round(v, 4) for v in p])

    return (
        total_loss / len(loader),
        accuracy,
        macro_f1,
    )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    seed_everything(SEED)

    print("=" * 60)
    print("Loading dataset")
    print("=" * 60)

    dataset = AttentionDataset(DATASET_DIR)

    if len(dataset) == 0:
        raise ValueError("No valid samples found.")

    all_labels = [s["label"] for s in dataset.samples]

    print("\nClass distribution:")
    print(Counter(all_labels))

    for name, idx in LABEL_MAP.items():
        print(f"{name}: {all_labels.count(idx)}")

    # --------------------------------------------------------
    # probe sample
    # --------------------------------------------------------

    probe = dataset[0]

    in_channels = probe["attention"].shape[0]

    feature_dim = probe[
        "attention_feats"
    ].shape[0]

    print(f"\nInput channels: {in_channels}")
    print(f"Feature dim: {feature_dim}")

    print(
        f"Tensor shape: "
        f"{probe['attention'].shape}"
    )

    # --------------------------------------------------------
    # split
    # --------------------------------------------------------

    indices = list(range(len(dataset)))

    train_idx, val_idx = train_test_split(
        indices,
        test_size=0.2,
        stratify=all_labels,
        random_state=SEED,
    )

    train_dataset = torch.utils.data.Subset(
        dataset,
        train_idx,
    )

    val_dataset = torch.utils.data.Subset(
        dataset,
        val_idx,
    )

    print(
        f"\nTrain samples: {len(train_dataset)}"
    )

    print(
        f"Validation samples: {len(val_dataset)}"
    )

    # --------------------------------------------------------
    # class weights
    # --------------------------------------------------------

    train_labels = [
        all_labels[i]
        for i in train_idx
    ]

    class_counts = torch.bincount(
        torch.tensor(train_labels),
        minlength=NUM_CLASSES,
    ).float()

    weights_per_class = (
        1.0 / class_counts
    )

    sample_weights = [
        weights_per_class[label]
        for label in train_labels
    ]

    sampler = WeightedRandomSampler(
        sample_weights,
        num_samples=len(sample_weights),
        replacement=True,
    )

    counts = torch.bincount(
        torch.tensor(train_labels),
        minlength=NUM_CLASSES,
    ).float()

    alpha_weights = (
        counts.sum()
        / (NUM_CLASSES * counts)
    )

    alpha_weights = (
        alpha_weights
        / alpha_weights.sum()
    )

    print("\nAlpha weights:")
    print(alpha_weights.tolist())

    # --------------------------------------------------------
    # dataloaders
    # --------------------------------------------------------

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        sampler=sampler,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    # --------------------------------------------------------
    # model
    # --------------------------------------------------------

    print("=" * 60)
    print("Building model")
    print("=" * 60)

    model = HallucinationClassifier(
        in_channels=in_channels,
        feature_dim=feature_dim,
    ).to(DEVICE)

    torch.backends.cudnn.benchmark = True

    n_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print(f"Trainable params: {n_params:,}")

    # --------------------------------------------------------
    # loss
    # --------------------------------------------------------

    criterion = nn.CrossEntropyLoss(
        weight=alpha_weights.to(DEVICE)
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=1e-4,
    )

    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=LEARNING_RATE,
        epochs=EPOCHS,
        steps_per_epoch=len(train_loader),
        pct_start=0.1,
    )

    # --------------------------------------------------------
    # training
    # --------------------------------------------------------

    print("=" * 60)
    print("Training")
    print("=" * 60)

    best_macro_f1 = 0.0

    for epoch in range(EPOCHS):

        print(f"\nEpoch {epoch + 1}/{EPOCHS}")

        train_loss, train_acc = train_one_epoch(

            model,
            train_loader,

            optimizer,
            scheduler,

            criterion,
            DEVICE,
        )

        val_loss, val_acc, macro_f1 = evaluate(

            model,
            val_loader,

            criterion,
            DEVICE,
        )

        print(
            f"\nSummary:"
            f"\n  train_loss={train_loss:.4f}"
            f"\n  train_acc={train_acc:.2f}%"
            f"\n  val_loss={val_loss:.4f}"
            f"\n  val_acc={val_acc:.2f}%"
            f"\n  macro_f1={macro_f1:.4f}"
            f"\n  lr={optimizer.param_groups[0]['lr']:.2e}"
        )

        # ----------------------------------------------------
        # checkpoint on macro F1
        # ----------------------------------------------------

        if macro_f1 > best_macro_f1:

            best_macro_f1 = macro_f1

            torch.save({

                "model_state_dict":
                    model.state_dict(),

                "macro_f1":
                    macro_f1,

                "epoch":
                    epoch + 1,

                "in_channels":
                    in_channels,

            }, "best_attention_classifier.pt")

            print(
                f"\n✓ Saved best model "
                f"(macro_f1={macro_f1:.4f})"
            )

    print("=" * 60)

    print(
        f"Best validation macro F1: "
        f"{best_macro_f1:.4f}"
    )

    print("=" * 60)