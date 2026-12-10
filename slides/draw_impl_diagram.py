"""Draw the Implementation Plan diagram: one iteration of LLM-guided search inside ATiM."""
import os
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams["font.family"] = "Liberation Sans"  # Arial-compatible metrics

GRAY = ("#E9EBEF", "#6B7280")    # from ATiM
BLUE = ("#DCE8FB", "#2F6BD8")    # from Reasoning Compiler
ORANGE = ("#FDE6CF", "#E07B16")  # new in our work
INK = "#111827"

W, H = 16, 4.4
fig, ax = plt.subplots(figsize=(W, H), dpi=200)
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")

bw, bh, y = 2.66, 1.45, 1.95
xs = [0.1, 3.3, 6.5, 9.7, 12.9]
boxes = [
    ("Select node", "MCTS", BLUE),
    ("Propose\ntransformations", "GPT-6 Luna", ORANGE),
    ("Drop invalid code", "ATiM verifier", GRAY),
    ("Score candidates", "ATiM cost model", GRAY),
    ("Measure", "UPMEM / simulator", GRAY),
]

for x, (title, sub, (fill, edge)) in zip(xs, boxes):
    ax.add_patch(FancyBboxPatch((x, y), bw, bh, boxstyle="round,pad=0.02,rounding_size=0.18",
                                facecolor=fill, edgecolor=edge, linewidth=2.2))
    ax.text(x + bw / 2, y + bh * 0.66, title, ha="center", va="center", fontsize=15.5,
            fontweight="bold", color=INK, linespacing=1.05)
    ax.text(x + bw / 2, y + bh * 0.22, sub, ha="center", va="center", fontsize=13,
            color=edge, fontweight="bold", linespacing=1.0)

# forward arrows
for i in range(4):
    a = FancyArrowPatch((xs[i] + bw + 0.05, y + bh / 2), (xs[i + 1] - 0.05, y + bh / 2),
                        arrowstyle="-|>", mutation_scale=22, linewidth=2.2, color=INK)
    ax.add_patch(a)

# feedback arrow: Measure -> Select node (below the boxes)
yb = y - 0.55
ax.add_patch(FancyArrowPatch((xs[4] + bw / 2, y - 0.03), (xs[4] + bw / 2, yb),
                             arrowstyle="-", linewidth=2.2, color=INK))
ax.add_patch(FancyArrowPatch((xs[4] + bw / 2, yb), (xs[0] + bw / 2, yb),
                             arrowstyle="-", linewidth=2.2, color=INK))
ax.add_patch(FancyArrowPatch((xs[0] + bw / 2, yb), (xs[0] + bw / 2, y - 0.03),
                             arrowstyle="-|>", mutation_scale=22, linewidth=2.2, color=INK))
ax.text((xs[0] + xs[4] + bw) / 2, yb - 0.3, "Update the tree with measured execution time",
        ha="center", va="center", fontsize=14, color=INK)

# LLM input note above the LLM box
ax.text(xs[1] + bw / 2, y + bh + 0.42,
        "Input: programs + transformation history + UPMEM facts",
        ha="center", va="center", fontsize=13, color=ORANGE[1], style="italic",
        transform=ax.transData)
ax.add_patch(FancyArrowPatch((xs[1] + bw / 2, y + bh + 0.28), (xs[1] + bw / 2, y + bh + 0.04),
                             arrowstyle="-|>", mutation_scale=16, linewidth=1.6, color=ORANGE[1]))

# legend
lx, ly = 3.3, 0.25
for label, (fill, edge) in [("From ATiM", GRAY), ("From Reasoning Compiler", BLUE),
                            ("New in our work", ORANGE)]:
    ax.add_patch(FancyBboxPatch((lx, ly - 0.15), 0.42, 0.3, boxstyle="round,pad=0.01,rounding_size=0.06",
                                facecolor=fill, edgecolor=edge, linewidth=1.8))
    ax.text(lx + 0.58, ly, label, ha="left", va="center", fontsize=13.5, color=INK)
    lx += {"From ATiM": 2.3, "From Reasoning Compiler": 3.9, "New in our work": 0}[label]

fig.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "impl_plan_diagram.png"), bbox_inches="tight",
            pad_inches=0.08, facecolor="white")
fig.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "impl_plan_diagram.svg"), bbox_inches="tight",
            pad_inches=0.08, facecolor="white")
print("saved")
