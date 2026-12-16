"""Plot recognition benchmark results."""

from pathlib import Path


def plot_comparison(summaries: list[dict[str, object]], output_dir: Path, split: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar([str(row["configuration"]) for row in summaries], [float(row["cer"]) for row in summaries])
    ax.set_ylabel("Character error rate (CER)")
    ax.set_title(f"Synthetic {split} split: threshold and denoising configurations")
    ax.tick_params(axis="x", labelrotation=20)
    fig.tight_layout()
    fig.savefig(output_dir / "comparison_cer.png", dpi=160)
    plt.close(fig)
