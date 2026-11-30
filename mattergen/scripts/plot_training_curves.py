"""Plot training loss curves from MatterGen lightning metrics.csv files."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def load_epoch_metrics(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    epoch_df = df.dropna(subset=["loss_train_epoch"]).copy()
    epoch_df["epoch_rel"] = epoch_df["epoch"] - epoch_df["epoch"].min()
    return epoch_df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, nargs="+", required=True,
                        help="Path(s) to metrics.csv files")
    parser.add_argument("--labels", type=str, nargs="+", default=None)
    parser.add_argument("--output", type=str, default="training_curves.png")
    args = parser.parse_args()

    labels = args.labels or [Path(p).parent.parent.parent.name for p in args.csv]

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    fig.suptitle("MatterGen 2nd Pretraining: Training Loss Curves", fontsize=14, fontweight="bold")

    metrics = [
        ("loss_train_epoch", "Total Loss"),
        ("pos_train_epoch", "Position Loss"),
        ("cell_train_epoch", "Cell/Lattice Loss"),
        ("atomic_numbers_train_epoch", "Atomic Numbers Loss"),
    ]

    for csv_path, label in zip(args.csv, labels):
        df = load_epoch_metrics(csv_path)
        for ax, (col, title) in zip(axes.flat, metrics):
            ax.plot(df["epoch_rel"], df[col], label=label, linewidth=1.5, alpha=0.85)

    for ax, (col, title) in zip(axes.flat, metrics):
        ax.set_title(title, fontsize=12)
        ax.set_xlabel("Epoch (relative)")
        ax.set_ylabel("Loss")
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

    # Also plot validation loss if available
    fig_val, ax_val = plt.subplots(1, 1, figsize=(7, 5))
    ax_val.set_title("Validation Loss", fontsize=12, fontweight="bold")
    for csv_path, label in zip(args.csv, labels):
        df = pd.read_csv(csv_path)
        val_df = df.dropna(subset=["loss_val"]).copy()
        if len(val_df) > 0:
            val_df["epoch_rel"] = val_df["epoch"] - val_df["epoch"].min()
            ax_val.plot(val_df["epoch_rel"], val_df["loss_val"], "o-",
                        label=label, markersize=3, linewidth=1.5)
    ax_val.set_xlabel("Epoch (relative)")
    ax_val.set_ylabel("Validation Loss")
    ax_val.legend()
    ax_val.grid(True, alpha=0.3)

    plt.figure(fig.number)
    plt.tight_layout()
    fig.savefig(args.output, dpi=150, bbox_inches="tight")
    print(f"Saved training curves to {args.output}")

    val_output = args.output.replace(".png", "_val.png")
    fig_val.tight_layout()
    fig_val.savefig(val_output, dpi=150, bbox_inches="tight")
    print(f"Saved validation curves to {val_output}")


if __name__ == "__main__":
    main()
