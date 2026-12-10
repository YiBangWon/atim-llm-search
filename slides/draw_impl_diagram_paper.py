"""Implementation Plan figure in a paper-figure style (thin black lines, serif text, muted colors)."""
import os
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, Polygon, FancyArrowPatch
from matplotlib import font_manager

for f in font_manager.findSystemFonts():
    if "mscore" in f:
        font_manager.fontManager.addfont(f)
plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["mathtext.fontset"] = "stix"

K = "#1a1a1a"          # line / text
TEAL = "#1f7a68"       # dark accent
GREEN = "#7fb95b"      # light accent
YELLOW = "#f6ef86"     # "ours" highlight
GRAYF = "#d9d9d9"      # gray fill
LW = 1.1

fig, ax = plt.subplots(figsize=(16, 4.3), dpi=220)
ax.set_xlim(0, 16)
ax.set_ylim(0, 4.3)
ax.axis("off")


def panel(x, y, w, h, num, title, fill="white", dashed=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.08",
                                facecolor=fill, edgecolor=K, linewidth=LW,
                                linestyle=(0, (4, 2.5)) if dashed else "-"))
    cx, cy = x + 0.2, y + h - 0.22
    ax.add_patch(Circle((cx, cy), 0.11, facecolor="white", edgecolor=K, linewidth=0.9, zorder=5))
    ax.text(cx, cy - 0.005, str(num), ha="center", va="center", fontsize=10, fontweight="bold",
            color=K, zorder=6)
    ax.text(cx + 0.18, cy, title, ha="left", va="center", fontsize=13.5, fontweight="bold", color=K)


def arrow(p0, p1, lw=LW, ms=11, color=K):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=ms, linewidth=lw,
                                 color=color, shrinkA=0, shrinkB=0))


def caption(x, y, text, style="italic"):
    ax.text(x, y, text, ha="center", va="center", fontsize=11.5, style=style, color=K)


W, H, Y = 2.86, 2.55, 1.35
GAP = 0.39
X = [0.12 + i * (W + GAP) for i in range(5)]

# ---------------- (1) Select node: MCTS tree ----------------
x0 = X[0]
panel(x0, Y, W, H, 1, "Select node", fill="#efefef")
cx = x0 + W / 2
lv = [(cx, Y + 1.8), [(cx - 0.65, Y + 1.25), (cx + 0.65, Y + 1.25)],
      [(cx - 0.95, Y + 0.7), (cx - 0.35, Y + 0.7), (cx + 0.35, Y + 0.7), (cx + 0.95, Y + 0.7)]]
root = lv[0]
sel_path = [root, lv[1][1], lv[2][2]]
for c in lv[1]:
    ax.plot([root[0], c[0]], [root[1], c[1]], color=K, lw=0.9, zorder=1)
for i, c in enumerate(lv[2]):
    p = lv[1][0] if i < 2 else lv[1][1]
    ax.plot([p[0], c[0]], [p[1], c[1]], color=K, lw=0.9, zorder=1)
for a, b in zip(sel_path[:-1], sel_path[1:]):
    ax.plot([a[0], b[0]], [a[1], b[1]], color=TEAL, lw=2.4, zorder=2)
for c in [root] + lv[1] + lv[2]:
    on = c in sel_path
    ax.add_patch(Circle(c, 0.12, facecolor=GREEN if on else "white", edgecolor=K, lw=0.9, zorder=3))
caption(cx, Y + 0.17, "MCTS (UCT)")

# ---------------- (2) Propose transformations: LLM (ours) ----------------
x0 = X[1]
panel(x0, Y, W, H, 2, "Propose", fill="#fdfbe3")
# inputs (doc icons)
labels = ["IR", "history", "UPMEM"]
for i, lab in enumerate(labels):
    dx, dy = x0 + 0.2, Y + 1.62 - i * 0.48
    ax.add_patch(Polygon([(dx, dy), (dx + 0.32, dy), (dx + 0.42, dy - 0.1), (dx + 0.42, dy - 0.36),
                          (dx, dy - 0.36)], facecolor="white", edgecolor=K, lw=0.8))
    for j in range(3):
        ax.plot([dx + 0.06, dx + 0.34], [dy - 0.1 - j * 0.08] * 2, color="#8c8c8c", lw=0.6)
    ax.text(dx + 0.5, dy - 0.18, lab, ha="left", va="center", fontsize=10.5, color=K)
# LLM box
lx, ly = x0 + 1.72, Y + 1.12
ax.add_patch(Rectangle((lx, ly), 0.62, 0.42, facecolor=GRAYF, edgecolor=K, lw=0.9))
ax.text(lx + 0.31, ly + 0.21, "LLM", ha="center", va="center", fontsize=11, color=K)
arrow((x0 + 1.3, ly + 0.21), (lx - 0.02, ly + 0.21), ms=9)
# output: mutator list
ox, oy = x0 + 1.67, Y + 0.6
for j, c in enumerate([GREEN, GREEN, TEAL]):
    ax.add_patch(Rectangle((ox + j * 0.24, oy), 0.2, 0.2, facecolor=c, edgecolor=K, lw=0.7))
ax.text(ox + 0.34, oy - 0.17, "mutators", ha="center", va="center", fontsize=10.5, color=K)
arrow((lx + 0.31, ly - 0.02), (lx + 0.31, oy + 0.23), ms=9)
caption(x0 + W / 2, Y + 0.17, "GPT-6 Luna")

# ---------------- (3) Verify ----------------
x0 = X[2]
panel(x0, Y, W, H, 3, "Verify code")
row_y = Y + 1.2
for j in range(6):
    bx = x0 + 0.38 + j * 0.36
    bad = j in (1, 4)
    ax.add_patch(Rectangle((bx, row_y), 0.26, 0.26, facecolor="white" if bad else GREEN,
                           edgecolor=K, lw=0.8))
    if bad:
        ax.plot([bx + 0.03, bx + 0.23], [row_y + 0.03, row_y + 0.23], color=K, lw=1.1)
        ax.plot([bx + 0.03, bx + 0.23], [row_y + 0.23, row_y + 0.03], color=K, lw=1.1)
ax.text(x0 + W / 2, row_y + 0.52, "candidates", ha="center", va="center", fontsize=10.5, color=K)
ax.text(x0 + W / 2, row_y - 0.32, "invalid UPMEM code removed", ha="center", va="center",
        fontsize=10.5, color=K)
caption(x0 + W / 2, Y + 0.17, "ATiM verifier")

# ---------------- (4) Score ----------------
x0 = X[3]
panel(x0, Y, W, H, 4, "Score")
bx0, by0 = x0 + 0.55, Y + 0.6
ax.annotate("", xy=(bx0 - 0.12, by0 + 1.35), xytext=(bx0 - 0.12, by0 - 0.02),
            arrowprops=dict(arrowstyle="-|>", lw=0.9, color=K, mutation_scale=9))
ax.text(bx0 - 0.3, by0 + 0.62, "score", rotation=90, ha="center", va="center", fontsize=10.5)
heights = [1.05, 0.9, 0.78, 0.45, 0.32, 0.22]
for j, hgt in enumerate(heights):
    ax.add_patch(Rectangle((bx0 + j * 0.3, by0), 0.22, hgt, facecolor=TEAL if j < 3 else GRAYF,
                           edgecolor=K, lw=0.7))
ax.plot([bx0 - 0.05, bx0 + 1.85], [by0 + 0.62] * 2, color=K, lw=0.8, ls=(0, (3, 2)))
ax.plot([bx0 - 0.12, bx0 + 1.85], [by0, by0], color=K, lw=0.9)
ax.text(bx0 + 0.6, by0 + 1.2, "to measure", ha="center", va="center", fontsize=10.5)
caption(x0 + W / 2, Y + 0.17, "ATiM cost model")

# ---------------- (5) Measure ----------------
x0 = X[4]
panel(x0, Y, W, H, 5, "Measure")
dx, dy = x0 + 0.3, Y + 0.95
ax.add_patch(Rectangle((dx, dy), 2.26, 0.62, facecolor="white", edgecolor=K, lw=0.9))
for j in range(8):
    ax.add_patch(Rectangle((dx + 0.1 + j * 0.27, dy + 0.17), 0.19, 0.3, facecolor=TEAL if j % 2 == 0 else GREEN,
                           edgecolor=K, lw=0.6))
for j in range(18):
    ax.plot([dx + 0.12 + j * 0.12] * 2, [dy, dy - 0.08], color=K, lw=0.7)
ax.text(dx + 1.13, dy + 0.85, "UPMEM DIMM (DPUs)", ha="center", va="center", fontsize=10.5)
ax.text(dx + 1.13, dy - 0.3, "execution time", ha="center", va="center", fontsize=10.5)
caption(x0 + W / 2, Y + 0.17, "UPMEM / simulator")

# ---------------- arrows between panels ----------------
for i in range(4):
    arrow((X[i] + W + 0.04, Y + H / 2), (X[i + 1] - 0.04, Y + H / 2), ms=12)

# feedback loop
yb = Y - 0.42
mx = X[4] + W / 2
sx = X[0] + W / 2
ax.plot([mx, mx], [Y - 0.02, yb], color=K, lw=LW)
ax.plot([mx, sx], [yb, yb], color=K, lw=LW)
arrow((sx, yb), (sx, Y - 0.02), ms=12)
ax.text((sx + mx) / 2, yb - 0.22, "update the tree with the measured execution time",
        ha="center", va="center", fontsize=12, style="italic")

# ---------------- legend ----------------
ly = 0.2
items = [("white", "from ATiM"), ("#efefef", "from Reasoning Compiler"), ("#fdfbe3", "modified in our work")]
lx = 4.6
for fill, lab in items:
    ax.add_patch(Rectangle((lx, ly - 0.09), 0.2, 0.2, facecolor=fill, edgecolor=K, lw=0.8))
    ax.text(lx + 0.3, ly, lab, ha="left", va="center", fontsize=12)
    lx += 0.3 + 0.083 * len(lab) + 0.55

fig.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "impl_plan_diagram_paper.png"), bbox_inches="tight",
            pad_inches=0.05, facecolor="white")
fig.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "impl_plan_diagram_paper.svg"), bbox_inches="tight",
            pad_inches=0.05, facecolor="white")
print("saved")
