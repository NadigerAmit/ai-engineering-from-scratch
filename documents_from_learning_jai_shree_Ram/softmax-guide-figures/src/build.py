"""Draws the figures for the Softmax guide. Run: python3 softmax-guide-figures/src/build.py"""
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import softmax

matplotlib.rcParams.update({
    "svg.fonttype": "none",
    "font.family": "sans-serif",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#444",
    "axes.titleweight": "bold",
    "figure.facecolor": "white",
})

OUT = pathlib.Path(__file__).resolve().parent.parent
INDIGO, TEAL, AMBER, GREY = "#4f46e5", "#0d9488", "#d97706", "#9ca3af"


def save(fig, name):
    fig.savefig(OUT / name, format="svg", bbox_inches="tight")
    plt.close(fig)


def bar_labels(ax, bars, fmt="{:.4f}"):
    for b in bars:
        h = b.get_height()
        ax.annotate(fmt.format(h), (b.get_x() + b.get_width() / 2, h),
                    ha="center", va="bottom" if h >= 0 else "top",
                    xytext=(0, 3 if h >= 0 else -3), textcoords="offset points", fontsize=10)


def logits_to_probs():
    names = ["Action", "Comedy", "Drama"]
    z = np.array([2.0, 1.0, 0.1])
    p = softmax(z)
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.4))
    bar_labels(a, a.bar(names, z, color=GREY), "{:.1f}")
    a.set_title("Logits (raw scores)")
    a.set_ylim(0, 2.6)
    bar_labels(b, b.bar(names, p, color=INDIGO))
    b.set_title("Softmax probabilities (sum = 1)")
    b.set_ylim(0, 0.8)
    fig.suptitle("Softmax keeps the ranking and makes the scores a distribution", y=1.04)
    save(fig, "fig-sm-logits-to-probs.svg")


def temperature():
    z = np.array([2.0, 1.0, 0.0])
    temps = [0.5, 1.0, 2.0]
    colors = [INDIGO, TEAL, AMBER]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    w = 0.26
    x = np.arange(3)
    for i, (t, c) in enumerate(zip(temps, colors)):
        bars = ax.bar(x + (i - 1) * w, softmax(z / t), w, color=c, label=f"T = {t}")
        bar_labels(ax, bars, "{:.3f}")
    ax.set_xticks(x, ["Class 1 (z=2)", "Class 2 (z=1)", "Class 3 (z=0)"])
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("probability")
    ax.set_title("Low T sharpens the distribution, high T flattens it")
    ax.legend(frameon=False)
    save(fig, "fig-sm-temperature.svg")


def cross_entropy():
    p = np.linspace(0.01, 1, 400)
    pts = np.array([0.99, 0.90, 0.50, 0.10, 0.01])
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.plot(p, -np.log(p), color=INDIGO, lw=2.2)
    ax.scatter(pts, -np.log(pts), color=AMBER, zorder=3)
    offsets = {0.99: (-40, 60), 0.90: (-30, 38)}
    for q in pts:
        ax.annotate(f"p={q:g}\nL={-np.log(q):.3f}", (q, -np.log(q)), xytext=offsets.get(q, (8, 6)),
                    textcoords="offset points", fontsize=9,
                    arrowprops=dict(arrowstyle="-", color=GREY) if q in offsets else None)
    ax.set_xlabel("probability assigned to the correct class")
    ax.set_ylabel("loss  L = -log p  (nats)")
    ax.set_title("Cross-entropy punishes confident mistakes steeply")
    ax.set_xlim(0, 1.08)
    ax.set_ylim(0, 5.2)
    save(fig, "fig-sm-cross-entropy.svg")


def sigmoid():
    x = np.linspace(-8, 8, 400)
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.plot(x, 1 / (1 + np.exp(-x)), color=TEAL, lw=2.2)
    ax.axhline(0.5, color=GREY, lw=0.8, ls="--")
    ax.axvline(0, color=GREY, lw=0.8, ls="--")
    ax.scatter([0, 1], [0.5, 1 / (1 + np.exp(-1))], color=AMBER, zorder=3)
    ax.annotate("sigma(0) = 0.5", (0, 0.5), xytext=(10, -14), textcoords="offset points")
    ax.annotate("sigma(1) = 0.731", (1, 0.731), xytext=(10, -14), textcoords="offset points")
    ax.set_xlabel("logit x")
    ax.set_ylabel("sigma(x)")
    ax.set_title("Sigmoid maps one logit to a probability between 0 and 1")
    save(fig, "fig-sm-sigmoid.svg")


def next_token():
    tokens = ["Paris", "London", "Berlin", "Rome"]
    z = np.array([5.0, 2.0, 1.0, 0.5])
    fig, ax = plt.subplots(figsize=(8, 3.6))
    w = 0.26
    x = np.arange(4)
    for i, (t, c) in enumerate(zip([0.5, 1.0, 2.0], [INDIGO, TEAL, AMBER])):
        bars = ax.bar(x + (i - 1) * w, softmax(z / t), w, color=c, label=f"T = {t}")
        bar_labels(ax, bars, "{:.3f}")
    ax.set_xticks(x, tokens)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("probability")
    ax.set_title("Next-token distribution for the illustrative logits [5, 2, 1, 0.5]")
    ax.legend(frameon=False)
    save(fig, "fig-sm-next-token.svg")


def calibration():
    conf = np.array([0.55, 0.65, 0.75, 0.85, 0.95])
    acc_over = np.array([0.52, 0.58, 0.64, 0.70, 0.78])
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.plot([0.5, 1], [0.5, 1], color=GREY, ls="--", label="perfect calibration")
    ax.plot(conf, acc_over, color=AMBER, marker="o", lw=2, label="overconfident model (illustrative)")
    ax.fill_between(conf, acc_over, conf, color=AMBER, alpha=0.15)
    ax.set_xlabel("mean confidence in bin")
    ax.set_ylabel("observed accuracy in bin")
    ax.set_title("Reliability diagram")
    ax.legend(frameon=False, loc="upper left")
    ax.set_aspect("equal")
    save(fig, "fig-sm-calibration.svg")


if __name__ == "__main__":
    logits_to_probs()
    temperature()
    cross_entropy()
    sigmoid()
    next_token()
    calibration()
    print("wrote figures to", OUT)
