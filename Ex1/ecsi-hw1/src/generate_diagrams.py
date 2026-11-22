"""Generate architectural flowcharts and conceptual schematics for reports.

Generates:
  1. figures/flowchart_ga.pdf and .png (Vectorized Binary GA execution workflow)
  2. figures/partition_schematic.pdf and .png (Spatial domain decomposition variants)
  3. figures/schema_disruption.pdf and .png (Schema defining length & disruption model)
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np


def generate_ga_flowchart(figures_dir: Path) -> None:
    plt.rcParams["mathtext.fontset"] = "cm"
    fig, ax = plt.subplots(figsize=(8.8, 11.2))
    ax.axis("off")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 14)

    box_style = dict(boxstyle="round,pad=0.5", facecolor="#e8f4f8", edgecolor="#2b5c8f", linewidth=1.5)
    decision_style = dict(boxstyle="round4,pad=0.5", facecolor="#fff2cc", edgecolor="#d6b656", linewidth=1.5)
    op_style = dict(boxstyle="round,pad=0.4", facecolor="#e2f0d9", edgecolor="#70ad47", linewidth=1.5)
    term_style = dict(boxstyle="round,pad=0.5", facecolor="#f8cecc", edgecolor="#b85450", linewidth=1.5)

    # Nodes with LaTeX math font formulas
    ax.text(5, 13.2, "START\n" + r"$\mathrm{Parameters:}\; P \in \{50, 100, 200\},\; p_c \in [0.6, 0.95],\; p_m = 1/L,\; b=16,\; B=10{,}000$",
            ha="center", va="center", bbox=box_style, fontsize=9.5, fontweight="bold")
    ax.text(5, 11.8, "INITIALIZE POPULATION\n" + r"$\mathrm{Sample}\; \mathbf{X}^{(0)} \in \{0, 1\}^{P \times (n \cdot b)}\; \mathrm{uniformly}$",
            ha="center", va="center", bbox=op_style, fontsize=9)
    ax.text(5, 10.4, "DECODE & EVALUATE INITIALIZATION\n" + r"$x_j = \mathrm{lo}_j + (\mathrm{hi}_j - \mathrm{lo}_j) \cdot \frac{u_j}{2^b-1}, \quad \mathbf{x}_i \in \mathbb{R}^n$" + "\n" + r"$P\; \mathrm{evaluations\; used}\; (\mathrm{Counter} = P)$",
            ha="center", va="center", bbox=op_style, fontsize=9)
    ax.text(5, 9.0, "IDENTIFY CURRENT BEST (ELITE)\n" + r"$\mathbf{x}^* = \arg\min_{i} f(\mathbf{x}_i), \quad f^* = \min_{i} f(\mathbf{x}_i)$",
            ha="center", va="center", bbox=box_style, fontsize=9)
    
    # Offspring loop
    ax.text(5, 7.6, "SELECTION & VARIATION\n" + r"$\bullet\; \mathrm{Tournament\; Selection:}\; k=2\; (\mathrm{with\; replacement})$" + "\n" + r"$\bullet\; \mathrm{1-Point\; Crossover:}\; p_c \in [0.6, 0.95]$" + "\n" + r"$\bullet\; \mathrm{Bit-Flip\; Mutation:}\; p_m = 1/L \rightarrow \mathbb{E}[\mathrm{flips}] = 1.0$",
            ha="center", va="center", bbox=op_style, fontsize=9)
    ax.text(5, 6.0, r"$\mathrm{EVALUATE}\; P - 1\; \mathrm{OFFSPRING}$" + "\n" + r"$\mathbf{x}_{\mathrm{elite}}\; \mathrm{is\; preserved\; (NOT\; re-evaluated)}$" + "\n" + r"$\mathrm{Counter} \leftarrow \mathrm{Counter} + (P - 1)$",
            ha="center", va="center", bbox=op_style, fontsize=9)
    ax.text(5, 4.6, "GENERATIONAL UPDATE & ELITISM\n" + r"$\mathcal{P}^{(t+1)} = \{\mathbf{x}^*\} \cup \{\mathbf{o}_1, \dots, \mathbf{o}_{P-1}\}$" + "\n" + r"$\mathrm{Update}\; \mathbf{x}^*_{\mathrm{best}} \leftarrow \arg\min f(\mathbf{x}), \quad f^*_{\mathrm{best}} \leftarrow \min f(\mathbf{x})$",
            ha="center", va="center", bbox=op_style, fontsize=9)
    
    ax.text(5, 3.0, "BUDGET CONDITION MET?\n" + r"$\mathrm{Counter} \geq B = 10{,}000$",
            ha="center", va="center", bbox=decision_style, fontsize=9.5, fontweight="bold")
    ax.text(5, 1.2, "TERMINATE & EXPORT RESULTS\n" + r"$\mathrm{Final}\; \mathbf{x}^*, f^*(\mathbf{x}^*), \mathbf{c}_{1:100}\; (\mathrm{Convergence\; Curve})$",
            ha="center", va="center", bbox=term_style, fontsize=9.5, fontweight="bold")

    # Arrows
    arrow_props = dict(arrowstyle="->", lw=1.5, color="#2b5c8f")
    ax.annotate("", xy=(5, 12.3), xytext=(5, 12.7), arrowprops=arrow_props)
    ax.annotate("", xy=(5, 10.9), xytext=(5, 11.3), arrowprops=arrow_props)
    ax.annotate("", xy=(5, 9.5), xytext=(5, 9.9), arrowprops=arrow_props)
    ax.annotate("", xy=(5, 8.2), xytext=(5, 8.5), arrowprops=arrow_props)
    ax.annotate("", xy=(5, 6.6), xytext=(5, 7.0), arrowprops=arrow_props)
    ax.annotate("", xy=(5, 5.2), xytext=(5, 5.5), arrowprops=arrow_props)
    ax.annotate("", xy=(5, 3.7), xytext=(5, 4.1), arrowprops=arrow_props)
    
    # Decision arrows
    ax.annotate("Yes", xy=(5, 1.8), xytext=(5, 2.3), arrowprops=arrow_props, ha="right", fontsize=9, fontweight="bold")
    # Loop back arrow for No
    ax.annotate("No (Next Gen)", xy=(8.5, 7.6), xytext=(6.5, 3.0),
                arrowprops=dict(arrowstyle="->", lw=1.5, color="#c00000", connectionstyle="arc3,rad=-0.4"),
                fontsize=9, fontweight="bold", color="#c00000")
    ax.annotate("", xy=(6.8, 7.6), xytext=(8.5, 7.6), arrowprops=dict(arrowstyle="->", lw=1.5, color="#c00000"))

    fig.suptitle("Vectorized Binary GA Workflow with Exact Budget Accounting", fontsize=12, fontweight="bold", y=0.98)
    fig.tight_layout()
    fig.savefig(figures_dir / "flowchart_ga.pdf")
    fig.savefig(figures_dir / "flowchart_ga.png", dpi=200)
    plt.close(fig)


def generate_partition_schematic(figures_dir: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 7.2))
    axes = axes.ravel()

    # 1. Single GA
    ax = axes[0]
    ax.set_title("Single GA (Baseline)\nFull Domain, $P=100$, 10k evals", fontsize=9.5, fontweight="bold")
    ax.add_patch(patches.Rectangle((0, 0), 10, 10, facecolor="#e8f4f8", edgecolor="#2b5c8f", lw=2))
    ax.plot(5, 5, 'r*', markersize=12, label="Optimum $x^*$")
    ax.set_xlim(-1, 11); ax.set_ylim(-1, 11); ax.set_xticks([0, 10]); ax.set_yticks([0, 10])
    ax.set_xticklabels(["$lo_1$", "$hi_1$"]); ax.set_yticklabels(["$lo_2$", "$hi_2$"])
    ax.legend(loc="lower right", fontsize=8)

    # 2. k=2 (a) Midpoint
    ax = axes[1]
    ax.set_title("$k=2$ (a) Midpoint Cut\n2 Regions along $x_1$, $P=50$, 5k evals each", fontsize=9.5, fontweight="bold")
    ax.add_patch(patches.Rectangle((0, 0), 5, 10, facecolor="#d9ead3", edgecolor="#38761d", lw=1.5, label="Region 0"))
    ax.add_patch(patches.Rectangle((5, 0), 5, 10, facecolor="#fff2cc", edgecolor="#bf9000", lw=1.5, label="Region 1"))
    ax.axvline(5, color="red", linestyle="--", lw=2, label="Cut ($x_1=0$)")
    ax.plot(5, 5, 'r*', markersize=12)
    ax.set_xlim(-1, 11); ax.set_ylim(-1, 11); ax.set_xticks([0, 5, 10]); ax.set_yticks([0, 10])
    ax.set_xticklabels(["$lo_1$", "Cut", "$hi_1$"]); ax.set_yticklabels(["$lo_2$", "$hi_2$"])
    ax.legend(loc="lower right", fontsize=7.5)

    # 3. k=4 (a) 4 Bands
    ax = axes[2]
    ax.set_title("$k=4$ (a) 4 Equal Bands\n4 Regions along $x_1$, $P=25$, 2.5k evals each", fontsize=9.5, fontweight="bold")
    colors = ["#d9ead3", "#fff2cc", "#fce5cd", "#ead1dc"]
    for i in range(4):
        ax.add_patch(patches.Rectangle((i*2.5, 0), 2.5, 10, facecolor=colors[i], edgecolor="gray", lw=1.2))
        ax.text(i*2.5 + 1.25, 8.5, f"$R_{i}$", ha="center", fontsize=8, fontweight="bold")
    ax.plot(5, 5, 'r*', markersize=12)
    ax.axvline(5, color="red", linestyle="--", lw=2)
    ax.set_xlim(-1, 11); ax.set_ylim(-1, 11); ax.set_xticks([0, 2.5, 5, 7.5, 10]); ax.set_yticks([0, 10])
    ax.set_xticklabels(["$lo_1$", "", "Mid", "", "$hi_1$"]); ax.set_yticklabels(["$lo_2$", "$hi_2$"])

    # 4. 2x2 (a) Quadrants
    ax = axes[3]
    ax.set_title("$2 \\times 2$ (a) 4 Quadrants\nSplit $x_1$ and $x_2$, $P=25$, 2.5k evals each", fontsize=9.5, fontweight="bold")
    quad_colors = [["#d9ead3", "#fff2cc"], ["#fce5cd", "#ead1dc"]]
    for i in range(2):
        for j in range(2):
            ax.add_patch(patches.Rectangle((i*5, j*5), 5, 5, facecolor=quad_colors[j][i], edgecolor="gray", lw=1.2))
            ax.text(i*5 + 2.5, j*5 + 2.5, f"$R_{{{j},{i}}}$", ha="center", va="center", fontsize=8.5, fontweight="bold")
    ax.axvline(5, color="red", linestyle="--", lw=1.5)
    ax.axhline(5, color="red", linestyle="--", lw=1.5)
    ax.plot(5, 5, 'r*', markersize=12)
    ax.set_xlim(-1, 11); ax.set_ylim(-1, 11); ax.set_xticks([0, 5, 10]); ax.set_yticks([0, 5, 10])
    ax.set_xticklabels(["$lo_1$", "Cut", "$hi_1$"]); ax.set_yticklabels(["$lo_2$", "Cut", "$hi_2$"])

    # 5. k=2 (c) 37% Offset
    ax = axes[4]
    ax.set_title("$k=2$ (c) Asymmetric 37% Cut\n$R_0$ (37% width, $P=37$), $R_1$ (63%, $P=63$)", fontsize=9.5, fontweight="bold")
    ax.add_patch(patches.Rectangle((0, 0), 3.7, 10, facecolor="#d9ead3", edgecolor="#38761d", lw=1.5, label="$R_0$ (37%)"))
    ax.add_patch(patches.Rectangle((3.7, 0), 6.3, 10, facecolor="#fff2cc", edgecolor="#bf9000", lw=1.5, label="$R_1$ (63%)"))
    ax.axvline(3.7, color="purple", linestyle="-.", lw=2, label="Offset Cut (37%)")
    ax.plot(5, 5, 'r*', markersize=12, label="Optimum $x^*$ (Interior of $R_1$)")
    ax.set_xlim(-1, 11); ax.set_ylim(-1, 11); ax.set_xticks([0, 3.7, 10]); ax.set_yticks([0, 10])
    ax.set_xticklabels(["$lo_1$", "37%", "$hi_1$"]); ax.set_yticklabels(["$lo_2$", "$hi_2$"])
    ax.legend(loc="lower right", fontsize=7.5)

    # 6. k=2 (d) 5% Overlap Margin
    ax = axes[5]
    ax.set_title("$k=2$ (d) 5% Overlap Margin\nMidpoint cut with $\\pm 5\\%$ boundary overlap", fontsize=9.5, fontweight="bold")
    ax.add_patch(patches.Rectangle((0, 0), 5.25, 10, facecolor="#d9ead3", alpha=0.6, edgecolor="#38761d", lw=1.5, label="$R_0$ [$lo, 50\\%+5\\%$]"))
    ax.add_patch(patches.Rectangle((4.75, 0), 5.25, 10, facecolor="#fff2cc", alpha=0.6, edgecolor="#bf9000", lw=1.5, label="$R_1$ [$50\\%-5\\%, hi$]"))
    ax.add_patch(patches.Rectangle((4.75, 0), 0.5, 10, facecolor="#f4cccc", hatch="//", edgecolor="red", alpha=0.8, label="Overlap Zone"))
    ax.plot(5, 5, 'r*', markersize=12)
    ax.set_xlim(-1, 11); ax.set_ylim(-1, 11); ax.set_xticks([0, 4.75, 5.25, 10]); ax.set_yticks([0, 10])
    ax.set_xticklabels(["$lo_1$", "47.5%", "52.5%", "$hi_1$"], fontsize=7.5); ax.set_yticklabels(["$lo_2$", "$hi_2$"])
    ax.legend(loc="lower right", fontsize=7.5)

    fig.suptitle("Spatial Domain Decomposition Schemes for Part B Partitioned Search", fontsize=12, fontweight="bold", y=0.99)
    fig.tight_layout()
    fig.savefig(figures_dir / "partition_schematic.pdf")
    fig.savefig(figures_dir / "partition_schematic.png", dpi=200)
    plt.close(fig)


def generate_schema_disruption(figures_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.axis("off")
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6)

    # Chromosome representation
    L = 10
    box_w = 0.9
    start_x = 1.5
    y = 3.5

    schema_bits = ["*", "1", "*", "*", "0", "*", "1", "*", "*", "*"]
    fixed_indices = [1, 4, 6]

    for i in range(L):
        is_fixed = i in fixed_indices
        bg_col = "#ffcccc" if is_fixed else "#f0f0f0"
        edge_col = "#cc0000" if is_fixed else "#888888"
        lw = 2.0 if is_fixed else 1.0
        rect = patches.Rectangle((start_x + i * box_w, y), box_w, 1.0, facecolor=bg_col, edgecolor=edge_col, lw=lw)
        ax.add_patch(rect)
        ax.text(start_x + i * box_w + box_w / 2, y + 0.5, schema_bits[i], ha="center", va="center",
                fontsize=13, fontweight="bold", color="#990000" if is_fixed else "black")
        ax.text(start_x + i * box_w + box_w / 2, y - 0.3, str(i + 1), ha="center", fontsize=8, color="#555555")

    # Defining length delta(H) annotation
    first_fixed_x = start_x + 1 * box_w + box_w / 2
    last_fixed_x = start_x + 6 * box_w + box_w / 2
    ax.annotate("", xy=(first_fixed_x, y + 1.3), xytext=(last_fixed_x, y + 1.3),
                arrowprops=dict(arrowstyle="<->", lw=2, color="#003366"))
    ax.text((first_fixed_x + last_fixed_x) / 2, y + 1.5, "Defining Length $\\delta(H) = 7 - 2 = 5$",
            ha="center", fontsize=10, fontweight="bold", color="#003366")

    # Order o(H) annotation
    ax.text(6.0, y + 2.1, "Order $o(H) = 3$ (Number of fixed bits: loci 2, 5, 7)",
            ha="center", fontsize=10, fontweight="bold", color="#990000")

    # Cut point disruption zone
    ax.annotate("Crossover Cut in this interval\ndisrupts Schema $H$",
                xy=(start_x + 3.5 * box_w, y), xytext=(start_x + 3.5 * box_w, y - 1.5),
                ha="center", fontsize=9, fontweight="bold", color="#cc0000",
                arrowprops=dict(arrowstyle="->", lw=1.8, color="#cc0000"))

    # Mutation disruption formula
    formula_text = (
        r"$\mathrm{Survival\ (1-pt\ Crossover)} \geq 1 - p_c \frac{\delta(H)}{L - 1}$" + "\n" +
        r"$\mathrm{Survival\ (Bit-Flip\ Mutation)} = (1 - p_m)^{o(H)} \approx 1 - o(H) p_m$"
    )
    ax.text(6.0, 0.6, formula_text, ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#e8f4f8", edgecolor="#2b5c8f", lw=1.2),
            fontsize=9.5)

    fig.suptitle("Schema Defining Length $\\delta(H)$, Order $o(H)$, and Disruption Bounds", fontsize=11, fontweight="bold", y=0.98)
    fig.tight_layout()
    fig.savefig(figures_dir / "schema_disruption.pdf")
    fig.savefig(figures_dir / "schema_disruption.png", dpi=200)
    plt.close(fig)


def main() -> None:
    figures_dir = Path("figures")
    figures_dir.mkdir(parents=True, exist_ok=True)
    print("Generating flowchart_ga...")
    generate_ga_flowchart(figures_dir)
    print("Generating partition_schematic...")
    generate_partition_schematic(figures_dir)
    print("Generating schema_disruption...")
    generate_schema_disruption(figures_dir)
    print("All architectural diagrams generated successfully.")


if __name__ == "__main__":
    main()
