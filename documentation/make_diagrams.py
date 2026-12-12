"""Draws the SAD diagrams (use case, context diagram, architecture).

Run from the project root:  python documentation/make_diagrams.py
Outputs PNGs and documentation/sad_diagrams.pdf.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Ellipse, FancyBboxPatch, Rectangle

OUT = Path(__file__).resolve().parent


def canvas(title, w=12, h=7):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, 12); ax.set_ylim(0, 7); ax.axis("off")
    ax.set_title(title, fontsize=15, fontweight="bold")
    return fig, ax


def box(ax, x, y, w, h, text, fc="#e3f0fa", ec="#2a7ab0", fs=9.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03", fc=fc, ec=ec, lw=1.6))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)


def arrow(ax, p, q, label="", off=(0, 0.12), fs=8.5, color="#333"):
    ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="->", lw=1.4, color=color))
    if label:
        ax.text((p[0] + q[0]) / 2 + off[0], (p[1] + q[1]) / 2 + off[1], label,
                ha="center", va="bottom", fontsize=fs, color=color)


def use_case():
    fig, ax = canvas("Use Case Diagram - Smart Mobility Demand Prediction DSS")
    ax.add_patch(Rectangle((3, 0.4), 6, 6.0, fc="white", ec="#555", lw=1.6))
    ax.text(6, 6.1, "System boundary: Streamlit DSS", ha="center", fontsize=10, style="italic")
    cases = ["View Overview Dashboard", "Enter Scenario & Predict Demand",
             "Compare / Select Models", "Get Demand Recommendation", "View Data Source & Features"]
    ys = [5.2, 4.2, 3.2, 2.2, 1.2]
    for t, y in zip(cases, ys):
        ax.add_patch(Ellipse((6, y), 4.6, 0.8, fc="#e3f0fa", ec="#2a7ab0", lw=1.5))
        ax.text(6, y, t, ha="center", va="center", fontsize=9.5)
    # actor
    ax.plot([1.5], [4.4], "o", ms=22, mfc="white", mec="k"); ax.plot([1.5, 1.5], [4.2, 3.4], "k-")
    ax.plot([0.9, 2.1], [3.9, 3.9], "k-"); ax.plot([1.5, 1.0], [3.4, 2.8], "k-"); ax.plot([1.5, 2.0], [3.4, 2.8], "k-")
    ax.text(1.5, 2.3, "Operations Manager\n(primary user)", ha="center", fontsize=9.5)
    for y in ys:
        ax.plot([1.9, 3.7], [3.9, y], color="#555", lw=1)
    ax.plot([10.5], [3.2], "s", ms=22, mfc="#fff3cd", mec="k")
    ax.text(10.5, 2.4, "UCI Repository\n(hour.csv)", ha="center", fontsize=9.5)
    ax.plot([10.2, 8.3], [3.3, 3.2], "k--", lw=1)
    ax.text(9.35, 3.45, "<<provides data>>", ha="center", fontsize=8)
    return fig


def context():
    fig, ax = canvas("Context Diagram (Level 0)")
    ax.add_patch(Ellipse((6, 3.5), 4.2, 3.0, fc="#e3f0fa", ec="#2a7ab0", lw=2))
    ax.text(6, 3.5, "Smart Mobility\nDemand Prediction\n& Decision Support System", ha="center", va="center",
            fontsize=11, fontweight="bold")
    box(ax, 0.2, 2.9, 2.2, 1.2, "Operations Manager\n(external entity)", fc="#fff3cd", ec="#b8860b")
    box(ax, 9.6, 2.9, 2.2, 1.2, "UCI Bike Sharing\nRepository\n(external entity)", fc="#fff3cd", ec="#b8860b")
    arrow(ax, (2.4, 3.9), (3.95, 4.0), "Scenario inputs\n(season, hour, weather...)", off=(0.0, 0.3))
    arrow(ax, (3.95, 3.0), (2.4, 3.1), "Predicted demand, level,\nrecommendation, metrics", off=(-0.1, -0.85))
    arrow(ax, (9.6, 3.5), (8.1, 3.5), "hour.csv\n(historical rentals)", off=(0, 0.15))
    return fig


def architecture():
    fig, ax = canvas("System Architecture")
    box(ax, 0.3, 5.3, 2.4, 1.1, "User\n(browser)", fc="#fff3cd", ec="#b8860b")
    box(ax, 3.4, 5.3, 2.8, 1.1, "Streamlit UI (app.py)\nOverview | Predict\nEvaluation | About")
    box(ax, 6.9, 5.3, 2.4, 1.1, "Input encoder\nbuild_input_row()")
    box(ax, 9.7, 5.3, 2.1, 1.1, "Trained models\nLR | DT | RF\n(sklearn Pipelines)", fc="#d4edda", ec="#3b9a5b")
    arrow(ax, (2.7, 5.85), (3.4, 5.85)); arrow(ax, (6.2, 5.85), (6.9, 5.85)); arrow(ax, (9.3, 5.85), (9.7, 5.85))
    box(ax, 6.9, 3.4, 2.4, 1.1, "Recommendation\nengine\nLow / Moderate / High", fc="#d4edda", ec="#3b9a5b")
    arrow(ax, (10.3, 5.3), (9.3, 4.4), "count", off=(0.5, 0.1))
    arrow(ax, (6.9, 3.95), (4.8, 5.3), "prediction + level\n+ action shown to user", off=(-0.9, -0.1))
    # training flow
    ax.text(0.3, 2.75, "Offline / first-run training flow", fontsize=10, style="italic")
    box(ax, 0.3, 1.3, 2.3, 1.1, "UCI hour.csv\n(data/)", fc="#fff3cd", ec="#b8860b")
    box(ax, 3.2, 1.3, 2.6, 1.1, "data_preprocessing.py\nclean, features,\nchronological 80/20 split")
    box(ax, 6.4, 1.3, 2.6, 1.1, "model_training.py\nfit on train,\nMAE/MSE/RMSE/R2 on test")
    box(ax, 9.6, 1.3, 2.2, 1.1, "models/*.joblib\nmetrics.json", fc="#d4edda", ec="#3b9a5b")
    arrow(ax, (2.6, 1.85), (3.2, 1.85)); arrow(ax, (5.8, 1.85), (6.4, 1.85)); arrow(ax, (9.0, 1.85), (9.6, 1.85))
    arrow(ax, (10.9, 2.4), (10.9, 5.3), "loaded at\nrun time", off=(0.0, -0.5))
    return fig


def main():
    figs = {"use_case_diagram": use_case(), "context_diagram": context(), "architecture_diagram": architecture()}
    with PdfPages(OUT / "sad_diagrams.pdf") as pdf:
        for name, fig in figs.items():
            fig.savefig(OUT / f"{name}.png", dpi=150, bbox_inches="tight")
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)
    print("Diagrams written to", OUT)


if __name__ == "__main__":
    main()
