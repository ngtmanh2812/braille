"""Plot recognition benchmark results."""

from pathlib import Path


def plot_comparison(summaries: list[dict[str, object]], output_dir: Path, split: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.5))
    labels = [str(row["configuration"]) for row in summaries]
    values = [float(row["cer"]) for row in summaries]
    bars = ax.bar(labels, values, color=["#ba1723", "#2563eb", "#d99b00", "#16a34a"][:len(labels)])
    top = max(values) if values else 0.0
    ax.set_ylim(0, max(0.1, top * 1.18))
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, val + max(0.003, top * 0.025),
                f"{val:.4f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_ylabel("Character error rate (CER)")
    ax.set_title(f"Synthetic {split} split: threshold and denoising configurations")
    ax.tick_params(axis="x", labelrotation=15)
    fig.tight_layout()
    fig.savefig(output_dir / "comparison_cer.png", dpi=160)
    plt.close(fig)
