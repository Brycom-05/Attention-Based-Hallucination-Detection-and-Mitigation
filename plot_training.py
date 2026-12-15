"""
plot_training.py — visualise training_log.csv produced by the classifier.

Usage:
    python plot_training.py                        # reads training_log.csv
    python plot_training.py --log my_run.csv       # custom log file
    python plot_training.py --save curves.png      # save instead of show

Safe to run while training is still in progress — reads whatever rows
exist at the time and plots them.  Re-run at any point for an update.
"""

import argparse
import csv
import sys
from pathlib import Path

# ── Argument parsing ──────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--log",  default="training_log.csv", help="Path to CSV log")
parser.add_argument("--save", default=None,               help="Save figure to this path instead of showing")
args = parser.parse_args()

log_path = Path(args.log)
if not log_path.exists():
    print(f"Log file not found: {log_path}")
    print("Run the classifier first, or pass --log <path>.")
    sys.exit(1)

# ── Load CSV ──────────────────────────────────────────────────────────────────
rows = []
with open(log_path, newline="") as f:
    reader = csv.DictReader(f)
    for row in reader:
        rows.append({k: float(v) for k, v in row.items()})

if not rows:
    print("CSV is empty — no epochs logged yet.")
    sys.exit(1)

epochs        = [r["epoch"]         for r in rows]
train_loss    = [r["train_loss"]    for r in rows]
val_loss      = [r["val_loss"]      for r in rows]
train_acc     = [r["train_acc"]     for r in rows]
val_acc       = [r["val_acc"]       for r in rows]
macro_f1      = [r["macro_f1"]      for r in rows]
inc_precision = [r["inc_precision"] for r in rows]
inc_recall    = [r["inc_recall"]    for r in rows]
inc_f1        = [r["inc_f1"]        for r in rows]
cor_precision = [r["cor_precision"] for r in rows]
cor_recall    = [r["cor_recall"]    for r in rows]
cor_f1        = [r["cor_f1"]        for r in rows]
lr_values     = [r["lr"]            for r in rows]

best_epoch = int(rows[macro_f1.index(max(macro_f1))]["epoch"])

# ── Plot ──────────────────────────────────────────────────────────────────────
try:
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
except ImportError:
    print("matplotlib not installed — run: pip install matplotlib")
    sys.exit(1)

fig = plt.figure(figsize=(16, 10))
fig.suptitle(f"Training curves — best macro F1 at epoch {best_epoch}",
             fontsize=13, fontweight="bold")

gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.38, wspace=0.32)

def _vline(ax):
    ax.axvline(best_epoch, color="grey", linestyle="--", linewidth=0.8,
               label=f"best (ep {best_epoch})")

# ── 1. Loss ───────────────────────────────────────────────────────────────────
ax1 = fig.add_subplot(gs[0, 0])
ax1.plot(epochs, train_loss, label="train loss", color="#4C72B0")
ax1.plot(epochs, val_loss,   label="val loss",   color="#DD8452")
_vline(ax1)
ax1.set_title("Loss")
ax1.set_xlabel("Epoch")
ax1.legend(fontsize=8)
ax1.grid(alpha=0.3)

# ── 2. Accuracy ───────────────────────────────────────────────────────────────
ax2 = fig.add_subplot(gs[0, 1])
ax2.plot(epochs, train_acc, label="train acc", color="#4C72B0")
ax2.plot(epochs, val_acc,   label="val acc",   color="#DD8452")
_vline(ax2)
ax2.set_title("Accuracy (%)")
ax2.set_xlabel("Epoch")
ax2.legend(fontsize=8)
ax2.grid(alpha=0.3)

# ── 3. Macro F1 ───────────────────────────────────────────────────────────────
ax3 = fig.add_subplot(gs[0, 2])
ax3.plot(epochs, macro_f1, label="macro F1", color="#55A868", linewidth=1.5)
_vline(ax3)
ax3.set_title("Macro F1")
ax3.set_xlabel("Epoch")
ax3.set_ylim(0, 1)
ax3.legend(fontsize=8)
ax3.grid(alpha=0.3)

# ── 4. Incorrect class P/R/F1 ────────────────────────────────────────────────
ax4 = fig.add_subplot(gs[1, 0])
ax4.plot(epochs, inc_precision, label="precision", color="#C44E52")
ax4.plot(epochs, inc_recall,    label="recall",    color="#8172B2")
ax4.plot(epochs, inc_f1,        label="F1",        color="#937860", linewidth=1.5)
_vline(ax4)
ax4.set_title("Incorrect class")
ax4.set_xlabel("Epoch")
ax4.set_ylim(0, 1)
ax4.legend(fontsize=8)
ax4.grid(alpha=0.3)

# ── 5. Correct class P/R/F1 ──────────────────────────────────────────────────
ax5 = fig.add_subplot(gs[1, 1])
ax5.plot(epochs, cor_precision, label="precision", color="#C44E52")
ax5.plot(epochs, cor_recall,    label="recall",    color="#8172B2")
ax5.plot(epochs, cor_f1,        label="F1",        color="#937860", linewidth=1.5)
_vline(ax5)
ax5.set_title("Correct class")
ax5.set_xlabel("Epoch")
ax5.set_ylim(0, 1)
ax5.legend(fontsize=8)
ax5.grid(alpha=0.3)

# ── 6. Learning rate ─────────────────────────────────────────────────────────
ax6 = fig.add_subplot(gs[1, 2])
ax6.plot(epochs, lr_values, color="#4C72B0", linewidth=1.2)
_vline(ax6)
ax6.set_title("Learning rate")
ax6.set_xlabel("Epoch")
ax6.set_yscale("log")
ax6.grid(alpha=0.3)

if args.save:
    plt.savefig(args.save, dpi=150, bbox_inches="tight")
    print(f"Saved to {args.save}")
else:
    plt.show()