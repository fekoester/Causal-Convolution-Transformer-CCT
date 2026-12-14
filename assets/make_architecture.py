"""Draw the CCT block diagram (assets/architecture.png). Pure matplotlib, no model needed.

    python assets/make_architecture.py
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

BLUE, ORANGE, GREEN, GRAY, DARK = "#4C78A8", "#F58518", "#54A24B", "#BBBBBB", "#333333"


def box(ax, x, y, w, h, text, color, fs=10):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=color, ec=DARK, lw=1.0, alpha=0.9))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, color="white" if color != GRAY else DARK)


def arrow(ax, p, q, **kw):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=12, lw=1.2, color=DARK, **kw))


def plus(ax, x, y):
    ax.add_patch(plt.Circle((x, y), 0.17, fc="white", ec=DARK, lw=1.2))
    ax.text(x, y, "+", ha="center", va="center", fontsize=13)


def block_panel(ax):
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 11)
    ax.axis("off")
    ax.set_title("(a) one CCT block", fontsize=12, loc="left")
    # residual stream
    arrow(ax, (1.0, 0.4), (1.0, 10.6))
    ax.text(0.55, 0.5, "x", fontsize=12, style="italic")
    ax.text(0.35, 10.3, "x'", fontsize=12, style="italic")
    # conv branch
    y0 = 3.2
    plus(ax, 1.0, y0)
    xs = [3.3, 5.3, 7.3]
    labels = ["path 1", "path 2", "path K"]
    for x, lab in zip(xs, labels):
        box(ax, x, 1.5, 1.6, 0.6, "causal Conv1d\nwindow L+1", BLUE, fs=8)
        box(ax, x, 2.35, 1.6, 0.45, "LayerNorm", GRAY, fs=8)
        box(ax, x, 3.05, 1.6, 0.45, "GELU" if lab != "path K" else "identity", GRAY, fs=8)
        arrow(ax, (x, 1.8), (x, 2.12))
        arrow(ax, (x, 2.58), (x, 2.82))
        arrow(ax, (x, 3.3), (x, 3.9))
        ax.text(x, 0.35, lab, ha="center", fontsize=8, color=DARK)
    ax.text(6.3, 1.5, "...", fontsize=14, ha="center", va="center")
    box(ax, 5.3, 4.2, 5.4, 0.55, "sum  ×  s   (s = 1/K)", BLUE, fs=9)
    ax.plot([1.0, 2.0], [0.8, 0.8], color=DARK, lw=1.2)
    for x in xs:
        ax.plot([2.0, x], [0.8, 0.8], color=DARK, lw=1.2)
        arrow(ax, (x, 0.8), (x, 1.2))
    arrow(ax, (2.6, 4.2), (1.2, y0 + 0.05))
    ax.text(8.3, 4.2, "conv branch", fontsize=9, color=BLUE, va="center")
    # attention + MLP in parallel
    y1 = 8.6
    plus(ax, 1.0, y1)
    ax.plot([1.0, 2.0], [5.4, 5.4], color=DARK, lw=1.2)
    for x, name, col in [(3.6, "Attention\n(causal)", ORANGE), (6.6, "MLP", GREEN)]:
        ax.plot([2.0, x], [5.4, 5.4], color=DARK, lw=1.2)
        arrow(ax, (x, 5.4), (x, 5.8))
        box(ax, x, 6.15, 2.0, 0.5, "LayerNorm", GRAY, fs=8)
        box(ax, x, 7.1, 2.0, 0.9, name, col, fs=10)
        arrow(ax, (x, 7.55), (x, 8.0))
    box(ax, 5.1, 8.3, 4.6, 0.45, "sum", GRAY, fs=8)
    arrow(ax, (2.8, 8.3), (1.2, y1 - 0.05))
    ax.text(7.7, 8.3, "GPT-J style\nparallel block", fontsize=9, color=DARK, va="center")


def window_panel(ax):
    T, L, t = 12, 3, 8
    ax.set_xlim(-0.8, T)
    ax.set_ylim(-0.8, 3.3)
    ax.axis("off")
    ax.set_title("(b) causal convolution: output t sees x[t-L .. t] only", fontsize=12, loc="left")
    for i in range(T):
        inside = t - L <= i <= t
        ax.add_patch(plt.Rectangle((i, 0), 0.85, 0.85, fc=BLUE if inside else "#E6E6E6", ec=DARK, lw=0.8))
        ax.text(i + 0.42, -0.45, f"{i}", ha="center", fontsize=8, color=DARK)
        ax.add_patch(plt.Rectangle((i, 2.2), 0.85, 0.85, fc=ORANGE if i == t else "#E6E6E6", ec=DARK, lw=0.8))
    for i in range(t - L, t + 1):
        arrow(ax, (i + 0.42, 0.9), (t + 0.42, 2.15))
    ax.text(-0.75, 0.42, "input", va="center", fontsize=9)
    ax.text(-0.75, 2.62, "output", va="center", fontsize=9)
    ax.text(t + 1.2, 1.4, f"kernel size L+1 = {L + 1}\nleft padding only", fontsize=9, va="center")


def main():
    fig = plt.figure(figsize=(12, 5.2))
    a = fig.add_axes([0.01, 0.02, 0.5, 0.92])
    b = fig.add_axes([0.53, 0.25, 0.46, 0.55])
    block_panel(a)
    window_panel(b)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "architecture.png")
    fig.savefig(out, dpi=120)
    print("wrote", out)


if __name__ == "__main__":
    main()
