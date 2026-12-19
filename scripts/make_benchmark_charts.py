"""Render the published IFMTBench charts and the square social graphic."""
from pathlib import Path
import json
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports" / "ifmtbench"
ASSETS = ROOT / "docs" / "assets"
MODELS = ("base", "V3.1", "V4", "V5")
LABELS = ("Qwen3.5-2B", "V3.1", "V4", "V5")
COLORS = ("#8995a8", "#769cca", "#466da8", "#08786b")
INK = "#142440"
MUTED = "#4f6076"
BACKGROUND = "#f7f9fc"
SPLITS = ("pilot", "single", "multi")
SPLIT_LABELS = ("Pilot", "Single constraint", "Multiple constraints")
CONSTRAINTS = {
    "代码标签保留翻译": "Code tags",
    "术语表约束翻译": "Glossary",
    "带上下文背景翻译": "Context",
    "结构化数据翻译": "Structured data",
    "风格指令遵循": "Style",
    "内联代码保留翻译": "Inline code",
    "布局保留翻译": "Layout",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def frame(title, subtitle, height, left=0.19):
    fig, ax = plt.subplots(figsize=(9.6, height), facecolor=BACKGROUND)
    fig.subplots_adjust(left=left, right=0.95, bottom=0.13, top=1 - 1.08 / height)
    fig.text(0.045, 1 - 0.20 / height, title, fontsize=20, weight="bold", color=INK, va="top")
    fig.text(0.045, 1 - 0.56 / height, subtitle, fontsize=10, color=MUTED, va="top")
    ax.set_facecolor(BACKGROUND)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, labelcolor=MUTED, labelsize=9, pad=7)
    ax.grid(axis="x", color="#dce4ef")
    ax.set_axisbelow(True)
    ax.invert_yaxis()
    return fig, ax


def save(fig, name):
    fig.savefig(ASSETS / f"benchmark-{name}.png", dpi=180)
    plt.close(fig)


def comparison(name, title, categories, values):
    fig, ax = frame(title, "IFMTBench · Local Qwen3.5-35B-A3B judge · Score out of 100",
                    2.3 + len(categories) * 0.91, left=0.30 if name.startswith("multi") else 0.19)
    positions = np.arange(len(categories))
    for index, (label, color, scores) in enumerate(zip(LABELS, COLORS, values)):
        bars = ax.barh(positions + (index - 1.5) * 0.19, scores, height=0.155,
                       color=color, label=label)
        ax.bar_label(bars, fmt="%.1f", padding=4, fontsize=8, color=INK)
    ax.set_yticks(positions, categories)
    ax.set_xticks(range(0, 101, 20))
    ax.set_xlim(0, 107)
    fig.legend(loc="upper left", bbox_to_anchor=(0.045, 1 - 0.74 / fig.get_figheight()),
               ncols=4, frameon=False, borderaxespad=0, fontsize=9, labelcolor=MUTED)
    save(fig, name)


def breakdown(split):
    key = f"{split}_constraint"
    results = [read_json(REPORTS / model / split / "eval_summary.json")[key] for model in MODELS]
    categories = [
        " + ".join(CONSTRAINTS[value.removeprefix("机器翻译-")] for value in re.findall(r"'([^']+)'", name))
        for name in results[0]
    ]
    values = [[row[name]["avg_score"] * 100 for name in results[0]] for row in results]
    comparison(f"{split}-breakdown",
               "Single-constraint results" if split == "single" else "Multi-constraint results",
               categories, values)


def gains_chart(gains):
    fig, ax = frame("V5 improvement over the base model", "IFMTBench · Local judge · Score-point gain", 3.5)
    positions = np.arange(len(SPLITS))
    bars = ax.barh(positions, gains, height=0.48, color=COLORS[-1])
    ax.bar_label(bars, labels=[f"+{gain:.2f}" for gain in gains], padding=7, color=INK, weight="bold")
    ax.set_yticks(positions, SPLIT_LABELS)
    ax.set_xticks(range(0, 21, 5))
    ax.set_xlim(0, 21)
    save(fig, "delta")


def social_card(scores, gains):
    fig = plt.figure(figsize=(9, 9), facecolor=BACKGROUND)

    def label(x, y, value, size, color=INK, weight="normal", align="left"):
        fig.text(x, y, value, fontsize=size, color=color, weight=weight, ha=align, va="center")

    label(0.07, 0.927, "LocaleZero-2B", 31, weight="bold")
    label(0.07, 0.873, "Glossary-aware UI localization", 15, MUTED)
    label(0.07, 0.769, "IFMTBench results", 17, weight="bold")
    label(0.07, 0.73, "Local judge · Overall score out of 100", 11, MUTED)
    columns = (0.53, 0.71, 0.91)
    for x, heading in zip(columns, ("Pilot", "Single", "Multi")):
        label(x, 0.653, heading, 13, weight="bold", align="right")
    for index, (model, values) in enumerate(zip(("Base Qwen3.5-2B", *LABELS[1:]), scores)):
        y = 0.59 - index * 0.072
        color = COLORS[-1] if index == 3 else INK
        weight = "bold" if index == 3 else "normal"
        fig.add_artist(plt.Rectangle((0.065, y - 0.031), 0.87, 0.062,
                                     color="#e2f0eb" if index == 3 else "#edf1f7", linewidth=0))
        label(0.085, y, model, 14, color, weight)
        for x, value in zip(columns, values):
            label(x, y, f"{value:.2f}", 14, color, weight, align="right")
    label(0.085, 0.29, "V5 vs. base", 13, weight="bold")
    for x, value in zip(columns, gains):
        label(x, 0.29, f"+{value:.2f}", 14, COLORS[-1], "bold", "right")
    label(0.07, 0.171, "Judge  /  Qwen3.5-35B-A3B", 12, MUTED)
    label(0.07, 0.128, "Hardware  /  1× NVIDIA RTX PRO 6000 Blackwell", 12, MUTED)
    label(0.07, 0.076, "Local scores for within-run comparison", 10, MUTED)
    fig.savefig(ROOT / "LocaleZero-LinkedIn.png", dpi=120)
    plt.close(fig)


def main():
    ASSETS.mkdir(parents=True, exist_ok=True)
    rows = read_json(REPORTS / "overall.json")["rows"]
    scores = {(row["model"], row["split"]): row["overall_avg"] * 100 for row in rows}
    values = [[scores[model, split] for split in SPLITS] for model in MODELS]
    gains = [v5 - base for v5, base in zip(values[-1], values[0])]
    comparison("overall", "IFMTBench scores by model", SPLIT_LABELS, values)
    breakdown("single")
    breakdown("multi")
    gains_chart(gains)
    social_card(values, gains)


if __name__ == "__main__":
    main()
