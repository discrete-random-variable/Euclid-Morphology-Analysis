"""Build a visual, code-independent PDF overview of the Euclid Q1 project."""

from __future__ import annotations

import json
from pathlib import Path
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import FormatStrFormatter


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "project_guide.pdf"
METRICS = json.loads((ROOT / "checkpoints" / "cnn_final_test_metrics.json").read_text(encoding="utf-8"))
HISTORY = json.loads((ROOT / "checkpoints" / "cnn_final_training_history.json").read_text(encoding="utf-8"))
CNN_FIGURE = ROOT / "reports" / "figures" / "cnn_final_summary.png"

NAVY = "#15324B"
BLUE = "#3E78A8"
TEAL = "#248A83"
GOLD = "#E9A23B"
CORAL = "#D9654B"
INK = "#243746"
MUTED = "#5E7080"
PALE = "#F1F5F8"
WHITE = "#FFFFFF"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 11,
    "axes.labelsize": 9,
    "pdf.fonttype": 42,
})


def base_page(section: str, page: int):
    fig = plt.figure(figsize=(8.27, 11.69), facecolor=WHITE)
    fig.text(0.075, 0.965, "EUCLID Q1  /  PROJECT GUIDE", color=TEAL, fontsize=8, weight="bold")
    fig.text(0.925, 0.965, section.upper(), color=MUTED, fontsize=8, ha="right")
    fig.add_artist(plt.Line2D([0.075, 0.925], [0.948, 0.948], color="#D9E2E8", lw=0.8))
    fig.add_artist(plt.Line2D([0.075, 0.925], [0.052, 0.052], color="#D9E2E8", lw=0.8))
    fig.text(0.075, 0.032, "Learning galaxy morphology from catalogue data and images", color=MUTED, fontsize=7.5)
    fig.text(0.925, 0.032, f"{page} / 5", color=MUTED, fontsize=7.5, ha="right")
    return fig


def heading(fig, title, subtitle=None, y=0.90):
    fig.text(0.075, y, title, color=NAVY, fontsize=22, weight="bold", va="top")
    if subtitle:
        fig.text(0.078, y - 0.055, subtitle, color=MUTED, fontsize=10, va="top")


def card(fig, x, y, w, h, title, body, color=BLUE, title_size=10, body_size=8.5):
    patch = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.014",
        transform=fig.transFigure, facecolor=PALE, edgecolor="#DDE6EC", linewidth=0.8,
    )
    fig.patches.append(patch)
    fig.add_artist(plt.Line2D([x + 0.012, x + 0.012], [y + 0.02, y + h - 0.02],
                              color=color, lw=3, solid_capstyle="round"))
    fig.text(x + 0.03, y + h - 0.025, title, color=NAVY, fontsize=title_size, weight="bold", va="top")
    fig.text(x + 0.03, y + h - 0.06, body, color=INK, fontsize=body_size, va="top", linespacing=1.35)


def section_label(fig, text, x, y):
    fig.text(x, y, text.upper(), color=TEAL, fontsize=8, weight="bold")


def build_page_1(pdf):
    fig = base_page("Overview", 1)
    fig.text(0.075, 0.89, "Three ways to predict\ngalaxy morphology", color=NAVY,
             fontsize=27, weight="bold", va="top", linespacing=1.05)
    fig.text(0.078, 0.77, "A comparison of catalogue measurements, compact image embeddings,\nand a convolutional neural network on Euclid Q1 galaxies.",
             color=MUTED, fontsize=11, va="top", linespacing=1.5)

    card(fig, 0.075, 0.59, 0.85, 0.12, "THE RESEARCH QUESTION",
         "How much of the morphology score can inexpensive catalogue data recover,\ncompared with image-derived representations and raw galaxy cutouts?",
         color=GOLD, title_size=9.5, body_size=10)

    section_label(fig, "Three input representations", 0.078, 0.535)
    cards = [
        (0.075, "1  Catalogue", "22 numerical features\nXGBoost regression", BLUE),
        (0.37, "2  PCA embeddings", "40 or 100 image-derived\nfeatures; Ridge regression", TEAL),
        (0.665, "3  Raw cutouts", "VIS+Y images at 128 x 128\nSmall CNN on a T4 GPU", CORAL),
    ]
    for x, title, body, color in cards:
        box = FancyBboxPatch((x, 0.395), 0.26, 0.105, boxstyle="round,pad=0.012,rounding_size=0.014",
                             transform=fig.transFigure, facecolor=PALE, edgecolor="#DDE6EC", linewidth=0.8)
        fig.patches.append(box)
        fig.text(x + 0.02, 0.465, title, color=color, fontsize=10, weight="bold", va="top")
        fig.text(x + 0.02, 0.43, body, color=INK, fontsize=8.2, va="top", linespacing=1.35)
    for x in (0.345, 0.64):
        fig.text(x, 0.44, ">", color=MUTED, fontsize=18, ha="center", va="center", weight="bold")

    card(fig, 0.075, 0.205, 0.85, 0.145, "THE RESULT",
         "PCA-100 produced the closest predictions. The CNN was a clear improvement\nover catalogue-only modeling, but did not surpass the precomputed image embeddings.\nAll scores are predictions of a Zoobot-derived label, not independent ground truth.",
         color=TEAL, title_size=10, body_size=9.2)
    fig.text(0.08, 0.135, "380,111 galaxies   |   342 tiles   |   One shared tile-grouped split",
             color=NAVY, fontsize=10, weight="bold")
    fig.text(0.08, 0.102, "Train 264,343  /  Validation 63,378  /  Test 52,390",
             color=MUTED, fontsize=9)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def build_final_mae_figure():
    rows = [
        ("PCA-100 Ridge", 0.0230073, TEAL),
        ("PCA-40 Ridge", 0.0253374, BLUE),
        ("Raw VIS+Y CNN", 0.0576694, CORAL),
        ("Catalogue XGBoost + astrophysical features", 0.1066409, "#8A9AA8"),
        ("Catalogue XGBoost", 0.1087622, MUTED),
    ]
    fig, ax = plt.subplots(figsize=(8.2, 4.6), facecolor=WHITE)
    names = [row[0] for row in rows][::-1]
    values = [row[1] for row in rows][::-1]
    colors = [row[2] for row in rows][::-1]
    bars = ax.barh(names, values, color=colors, height=0.62)
    for bar, value in zip(bars, values):
        ax.text(value + 0.002, bar.get_y() + bar.get_height() / 2, f"{value:.4f}",
                va="center", color=INK, fontsize=9)
    ax.set_xlim(0, 0.13)
    ax.set_xlabel("Held-out test MAE (lower is better)", color=INK)
    ax.set_title("Predictive error across the three representations", color=NAVY,
                 fontsize=14, weight="bold", loc="left", pad=14)
    ax.grid(axis="x", alpha=0.18)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#CFD9E0")
    ax.tick_params(axis="y", length=0, labelsize=9, colors=INK)
    ax.tick_params(axis="x", colors=MUTED)
    fig.tight_layout()
    target = ROOT / "reports" / "figures" / "final_test_mae_comparison.png"
    fig.savefig(target, dpi=200, bbox_inches="tight", facecolor=WHITE)
    plt.close(fig)
    return target


def build_page_2(pdf):
    fig = base_page("Data and evaluation", 2)
    heading(fig, "Data and evaluation", "The same held-out galaxies anchor the three representation comparisons.")

    section_label(fig, "Primary target", 0.08, 0.79)
    fig.text(0.08, 0.755, "smooth-or-featured_featured-or-disk_fraction", color=NAVY,
             fontsize=12, weight="bold")
    fig.text(0.08, 0.715, "A continuous score from 0 to 1 derived by the Euclid Q1 / Zoobot morphology pipeline.",
             color=INK, fontsize=9.5)

    section_label(fig, "Spatial split", 0.08, 0.655)
    ax = fig.add_axes([0.08, 0.555, 0.84, 0.065])
    shares = [264343, 63378, 52390]
    colors = [BLUE, GOLD, TEAL]
    left = 0
    for n, color in zip(shares, colors):
        ax.barh([0], [n], left=left, color=color, height=0.55)
        left += n
    ax.set_xlim(0, sum(shares))
    ax.set_yticks([])
    ax.set_xticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    labels = [("Train", shares[0], colors[0]), ("Validation", shares[1], colors[1]), ("Test", shares[2], colors[2])]
    xlocs = [0.08, 0.47, 0.72]
    for x, (name, count, color) in zip(xlocs, labels):
        fig.text(x, 0.525, name, color=color, fontsize=9, weight="bold")
        fig.text(x, 0.502, f"{count:,} galaxies", color=INK, fontsize=8.5)

    card(fig, 0.075, 0.34, 0.85, 0.12, "WHY GROUP BY TILE?",
         "Nearby galaxies may share spatial conditions. A two-stage GroupShuffleSplit keeps\neach tile entirely within train, validation, or test. The realized row shares differ\nfrom 70/15/15 because tiles have unequal sizes.", color=BLUE)

    card(fig, 0.075, 0.18, 0.85, 0.115, "TEST SET CHECK",
         "All 52,390 CNN prediction IDs match the saved test assignment exactly, across\n52 test tiles. No tile IDs were mismatched.", color=TEAL)

    card(fig, 0.075, 0.075, 0.85, 0.075, "COMPARABILITY NOTE",
         "Experiments 1-2 refit on train + validation; the CNN fit on train and used validation to select its epoch.",
         color=GOLD, title_size=8.7, body_size=8.1)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def build_page_3(pdf):
    fig = base_page("Comparative results", 3)
    heading(fig, "The score comparison", "Lower error is better. Every row uses the same 52,390-galaxy test split.")

    ax = fig.add_axes([0.13, 0.47, 0.76, 0.32])
    names = ["Catalogue XGBoost", "Raw-image CNN", "PCA-40 Ridge", "PCA-100 Ridge"]
    maes = [0.1088, 0.057669404, 0.0253, 0.0230]
    bars = ax.barh(names[::-1], maes[::-1], color=[TEAL, BLUE, CORAL, MUTED])
    for bar, value in zip(bars, maes[::-1]):
        ax.text(value + 0.002, bar.get_y() + bar.get_height() / 2, f"{value:.4f}",
                va="center", color=INK, fontsize=9)
    ax.set_xlim(0, 0.13)
    ax.set_xlabel("Test MAE")
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.tick_params(axis="y", length=0)

    section_label(fig, "Complete test metrics", 0.08, 0.415)
    table_ax = fig.add_axes([0.08, 0.235, 0.84, 0.16])
    table_ax.axis("off")
    table_data = [
        ["Representation / model", "MAE", "RMSE", "R2"],
        ["Catalogue XGBoost", "0.1088", "0.1475", "0.6702"],
        ["Raw VIS+Y CNN", "0.0577", "0.0829", "0.8958"],
        ["PCA-40 Ridge", "0.0253", "0.0337", "0.9828"],
        ["PCA-100 Ridge", "0.0230", "0.0309", "0.9855"],
    ]
    table = table_ax.table(cellText=table_data[1:], colLabels=table_data[0], cellLoc="left",
                           colLoc="left", loc="center", colWidths=[0.52, 0.16, 0.16, 0.16])
    table.auto_set_font_size(False)
    table.set_fontsize(8.5)
    table.scale(1, 1.55)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#DDE6EC")
        if row == 0:
            cell.set_facecolor(NAVY)
            cell.get_text().set_color(WHITE)
            cell.get_text().set_weight("bold")
        elif row % 2:
            cell.set_facecolor(PALE)

    card(fig, 0.075, 0.075, 0.85, 0.115, "INTERPRETATION",
         "The CNN reduces catalogue XGBoost MAE by about 47%. PCA-100 has about 2.5x\nlower MAE than the CNN. Image-derived representations carry substantially more\nsignal for reproducing this target than the selected catalogue measurements.",
         color=TEAL, title_size=9, body_size=8.5)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def build_page_4(pdf):
    fig = base_page("The CNN experiment", 4)
    heading(fig, "Raw-image CNN on a Colab T4", "A compact model was trained directly on all training-split VIS+Y cutouts.")

    settings = [
        ("Input", "128 x 128 RGB"),
        ("Batch", "64"),
        ("Optimizer", "AdamW, lr 0.001"),
        ("Epochs", "15; best = 14"),
        ("GPU", "Tesla T4"),
    ]
    for i, (label, value) in enumerate(settings):
        x = 0.075 + i * 0.172
        box = FancyBboxPatch((x, 0.745), 0.155, 0.075, boxstyle="round,pad=0.008,rounding_size=0.01",
                             transform=fig.transFigure, facecolor=PALE, edgecolor="#DDE6EC", linewidth=0.7)
        fig.patches.append(box)
        fig.text(x + 0.012, 0.795, label.upper(), color=TEAL, fontsize=7, weight="bold", va="top")
        fig.text(x + 0.012, 0.765, value, color=NAVY, fontsize=8, weight="bold", va="top")

    fig.text(0.08, 0.71,
             "Three convolution / pooling stages feed a small regression head. The best checkpoint was selected by validation MAE; the test split was scored after training.",
             color=INK, fontsize=9.1, va="top", wrap=True)
    fig.text(0.08, 0.665, "Validation trend and held-out test predictions", color=NAVY, fontsize=11, weight="bold")
    ax = fig.add_axes([0.08, 0.335, 0.84, 0.30])
    ax.imshow(plt.imread(CNN_FIGURE))
    ax.axis("off")

    section_label(fig, "Observed compute cost", 0.08, 0.29)
    cost_data = [
        ["Model / step", "Fit or predict time"],
        ["PCA-100 Ridge (precomputed features)", "0.69 s / 0.007 s"],
        ["Catalogue XGBoost", "3.60 s / 0.036 s"],
        ["CNN train + validation (T4)", "98.4 min"],
        ["CNN test scoring (T4)", "100.5 s"],
        ["3.82 GB image archive download", "23.7 min"],
    ]
    tax = fig.add_axes([0.08, 0.105, 0.84, 0.175])
    tax.axis("off")
    table = tax.table(cellText=cost_data[1:], colLabels=cost_data[0], cellLoc="left", colLoc="left",
                      loc="center", colWidths=[0.67, 0.33])
    table.auto_set_font_size(False)
    table.set_fontsize(7.6)
    table.scale(1, 1.08)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#DDE6EC")
        if row == 0:
            cell.set_facecolor(NAVY)
            cell.get_text().set_color(WHITE)
            cell.get_text().set_weight("bold")
        elif row % 2:
            cell.set_facecolor(PALE)
    fig.text(0.08, 0.075,
             "Different hardware and timing scopes; PCA feature-generation cost is excluded.",
             fontsize=7.7, color=MUTED)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def build_page_5(pdf):
    fig = base_page("Conclusions", 5)
    heading(fig, "What the project establishes", "A direct answer to the research question, with the limits kept in view.")

    card(fig, 0.075, 0.69, 0.85, 0.13, "ANSWER",
         "Catalogue data recovers useful but limited signal. Precomputed PCA image features\nrecover the target most accurately. A small CNN on raw images improves on catalogue\nmodels but does not surpass PCA-100 in this experiment.",
         color=TEAL, title_size=10, body_size=9.2)

    section_label(fig, "How to read the result", 0.08, 0.65)
    bullets = [
        "The target is a Zoobot-derived score, not independent expert ground truth.",
        "PCA embeddings are also image-derived and linked to the broader Zoobot pipeline; their strong score is not independent morphology validation.",
        "The CNN used 264,343 train galaxies and selected its checkpoint on validation. Experiment 1-2 final fits used train plus validation (327,721).",
        "One tile-grouped split was used. Tile separation does not eliminate correlations between neighboring tiles.",
        "The local catalogue lacks the Dirichlet concentration fields described in the dataset documentation, so label-uncertainty weighting was not possible.",
    ]
    y = 0.615
    for line in bullets:
        wrapped = textwrap.fill(line, width=118, subsequent_indent="  ")
        fig.text(0.09, y, "- " + wrapped, color=INK, fontsize=8.0, va="top", linespacing=1.25)
        line_count = len(wrapped.splitlines())
        y -= 0.022 * line_count + 0.014

    card(fig, 0.075, 0.205, 0.85, 0.12, "PRACTICAL TAKEAWAY",
         "PCA-100 gave the best measured accuracy with a compact Ridge model. The CNN\nshows that raw VIS+Y pixels are predictive, with a 98-minute GPU fit. The upstream\ncost of producing the precomputed PCA features is not included in that comparison.",
         color=GOLD, title_size=9.2, body_size=8.7)

    section_label(fig, "Glossary and sources", 0.08, 0.16)
    fig.text(0.08, 0.135,
             "MAE = average absolute error  |  RMSE = error with larger misses weighted more  |  R2 = variance explained",
             color=INK, fontsize=7.7)
    fig.text(0.08, 0.108, "Data: zenodo.org/records/15106473  |  Paper: doi.org/10.1051/0004-6361/202555140",
             color=MUTED, fontsize=7.7)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def main():
    if not CNN_FIGURE.is_file():
        raise FileNotFoundError(CNN_FIGURE)
    build_final_mae_figure()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(OUT, metadata={
        "Title": "Project Guide - Learning Galaxy Morphology from Euclid Q1",
        "Author": "Euclid Q1 ML Project",
        "Subject": "Code-independent overview of data, methods, results, and limitations",
    }) as pdf:
        build_page_1(pdf)
        build_page_2(pdf)
        build_page_3(pdf)
        build_page_4(pdf)
        build_page_5(pdf)
    print(f"Created {OUT}")


if __name__ == "__main__":
    main()
