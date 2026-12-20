"""Draws the figures for the Eigenvalues guide. Run: python3 eigen-guide-figures/src/build.py"""
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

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
INDIGO, TEAL, AMBER, GREY, RED = "#4f46e5", "#0d9488", "#d97706", "#9ca3af", "#dc2626"


def save(fig, name):
    fig.savefig(OUT / name, format="svg", bbox_inches="tight")
    plt.close(fig)


def arrow(ax, v, color, label=None, lw=2.2, start=(0, 0), ls="-"):
    ax.annotate("", xy=(start[0] + v[0], start[1] + v[1]), xytext=start,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, ls=ls, shrinkA=0, shrinkB=0))
    if label:
        ax.text(start[0] + v[0], start[1] + v[1], " " + label, color=color, fontsize=10,
                va="bottom", ha="left")


def setup(ax, lim, title):
    ax.set_xlim(*lim[0])
    ax.set_ylim(*lim[1])
    ax.set_aspect("equal")
    ax.axhline(0, color="#ddd", lw=0.8, zorder=0)
    ax.axvline(0, color="#ddd", lw=0.8, zorder=0)
    ax.set_title(title, fontsize=11)


def eigen_directions():
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 4.6))
    D = np.diag([2.0, 3.0])
    setup(a, ((-0.5, 4.6), (-0.5, 4)), "Stretch x by 2 and y by 3")
    sq = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]).T
    a.plot(*sq, color=GREY, lw=1.5, label="before")
    a.plot(*(D @ sq), color=INDIGO, lw=1.5, label="after")
    arrow(a, (2, 0), TEAL, "e1 -> 2 e1")
    arrow(a, (0, 3), AMBER, "e2 -> 3 e2")
    arrow(a, (1, 1), GREY)
    arrow(a, (2, 3), RED, "(1,1) -> (2,3)")
    a.legend(frameon=False, loc="lower right")

    A = np.array([[4.0, 2.0], [1.0, 3.0]])
    setup(b, ((-5.5, 5.5), (-3.5, 4.5)), "A = [[4,2],[1,3]]: circle becomes an ellipse")
    t = np.linspace(0, 2 * np.pi, 200)
    circ = np.vstack([np.cos(t), np.sin(t)])
    b.plot(*circ, color=GREY, lw=1.5, label="unit circle")
    b.plot(*(A @ circ), color=INDIGO, lw=1.5, label="after A")
    for lam, v, c in [(5, np.array([2, 1]) / np.sqrt(5), TEAL), (2, np.array([-1, 1]) / np.sqrt(2), AMBER)]:
        b.plot(*np.array([-6 * v, 6 * v]).T, color=c, lw=0.8, ls="--")
        arrow(b, v, c)
        arrow(b, lam * v, c, f"lambda = {lam}")
    b.legend(frameon=False, loc="lower right", fontsize=9)
    fig.suptitle("Eigenvectors are the arrows that stay on their own line", y=1.02)
    save(fig, "fig-eg-directions.svg")


def eigenvalue_meaning():
    vals = [(1, "1: unchanged"), (2, "2: twice as long"), (0.5, "0.5: half as long"),
            (-1, "-1: same length, reversed"), (-2, "-2: twice as long, reversed"), (0, "0: collapses to zero")]
    fig, ax = plt.subplots(figsize=(8, 4))
    for i, (lam, lab) in enumerate(vals):
        y = -i
        arrow(ax, (1, 0), GREY, start=(0, y + 0.12), lw=1.8)
        if lam == 0:
            ax.plot([0], [y - 0.12], "o", color=RED)
        else:
            arrow(ax, (lam, 0), INDIGO if lam > 0 else RED, start=(0, y - 0.12), lw=2.2)
        ax.text(2.7, y, lab, va="center", fontsize=10)
    ax.axvline(0, color="#999", lw=0.8)
    ax.set_xlim(-2.5, 6.5)
    ax.set_ylim(-5.6, 0.9)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_title("What the eigenvalue does to an eigenvector (grey = before, colour = after)")
    save(fig, "fig-eg-eigenvalue-meaning.svg")


def rotation():
    fig, ax = plt.subplots(figsize=(4.8, 4.6))
    setup(ax, ((-1.8, 1.8), (-1.8, 1.8)), "90-degree rotation: every arrow turns")
    R = np.array([[0, -1], [1, 0]])
    for v, c in [((1, 0), TEAL), ((1, 1), AMBER), ((-1, 0.5), INDIGO)]:
        v = np.array(v, float)
        arrow(ax, v, c, lw=1.6, ls="--")
        arrow(ax, R @ v, c, lw=2.4)
    ax.text(-1.7, -1.7, "dashed = before, solid = after", fontsize=9, color="#555")
    save(fig, "fig-eg-rotation.svg")


def covariance_signs():
    rng = np.random.default_rng(5)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9))
    for ax, rho, title in zip(axes, [0.9, -0.9, 0.0],
                              ["Positive covariance", "Negative covariance", "Near-zero covariance"]):
        X = rng.multivariate_normal([0, 0], [[1, rho], [rho, 1]], size=80)
        c = np.cov(X, rowvar=False)[0, 1]
        ax.scatter(*X.T, s=14, color=INDIGO, alpha=0.7)
        setup(ax, ((-3.5, 3.5), (-3.5, 3.5)), f"{title}\ncov(X,Y) = {c:.2f}")
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
    fig.suptitle("Covariance shows whether two features rise together", y=1.04)
    save(fig, "fig-eg-covariance-signs.svg")


def principal_axes():
    C = np.array([[2.0, 1.0], [1.0, 2.0]])
    rng = np.random.default_rng(3)
    X = rng.multivariate_normal([0, 0], C, size=200)
    w, V = np.linalg.eigh(C)
    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    setup(ax, ((-5, 5), (-5, 5)), "Eigenvectors of C are the axes of the cloud")
    ax.scatter(*X.T, s=12, color=GREY, alpha=0.6)
    for lam, v, c, lab in [(w[1], V[:, 1], TEAL, "PC1 (lambda = 3)"), (w[0], V[:, 0], AMBER, "PC2 (lambda = 1)")]:
        arrow(ax, 2 * np.sqrt(lam) * v, c, lw=2.6)
        ax.text(*(2.15 * np.sqrt(lam) * v), lab, color=c, fontsize=10,
                ha="left" if v[0] > 0 else "right", va="bottom")
    ax.set_xlabel("feature 1")
    ax.set_ylabel("feature 2")
    save(fig, "fig-eg-principal-axes.svg")


def pca_projection():
    C = np.array([[2.0, 1.0], [1.0, 2.0]])
    rng = np.random.default_rng(3)
    X = rng.multivariate_normal([0, 0], C, size=15)
    X = X - X.mean(0)
    S = X.T @ X / (len(X) - 1)
    w, V = np.linalg.eigh(S)
    u = V[:, 1]
    ratio = w[1] / w.sum()
    P = np.outer(X @ u, u)
    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    setup(ax, ((-4.5, 4.5), (-4.5, 4.5)), f"Project onto PC1: keeps {ratio:.0%} of the variance")
    ax.plot(*np.array([-5 * u, 5 * u]).T, color=TEAL, lw=1.4)
    for p, q in zip(X, P):
        ax.plot([p[0], q[0]], [p[1], q[1]], color=GREY, lw=0.8)
    ax.scatter(*X.T, s=22, color=INDIGO, label="original points", zorder=3)
    ax.scatter(*P.T, s=22, color=AMBER, label="projected onto PC1", zorder=3)
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    ax.set_xlabel("feature 1")
    ax.set_ylabel("feature 2")
    save(fig, "fig-eg-pca-projection.svg")


def rnn_powers():
    steps = np.arange(0, 51)
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for lam, c in [(1.1, RED), (1.0, TEAL), (0.9, INDIGO)]:
        ax.plot(steps, lam ** steps, color=c, lw=2.2, label=f"|lambda| = {lam}")
    ax.set_yscale("log")
    ax.set_xlabel("time step t (same matrix applied again and again)")
    ax.set_ylabel("signal size (log scale)")
    ax.set_title("Repeated multiplication: grow, stay, or fade")
    ax.annotate(f"1.1^50 = {1.1 ** 50:.1f}", (50, 1.1 ** 50), xytext=(-70, -4), textcoords="offset points", color=RED)
    ax.annotate(f"0.9^50 = {0.9 ** 50:.4f}", (50, 0.9 ** 50), xytext=(-95, 8), textcoords="offset points", color=INDIGO)
    ax.legend(frameon=False, loc="upper left")
    save(fig, "fig-eg-rnn-powers.svg")


def descent_conditioning():
    def run(lams, lr, n):
        x = np.array([1.0, 1.0])
        pts = [x.copy()]
        for _ in range(n):
            x = x - lr * np.array(lams) * x
            pts.append(x.copy())
        return np.array(pts)

    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 4.4))
    for ax, lams, lr, n, title in [
        (a, (1, 1), 0.5, 8, "Curvatures 1 and 1 (round bowl)"),
        (b, (1, 10), 0.19, 25, "Curvatures 1 and 10 (long narrow valley)"),
    ]:
        g = np.linspace(-1.2, 1.2, 200)
        X, Y = np.meshgrid(g, g)
        ax.contour(X, Y, 0.5 * (lams[0] * X ** 2 + lams[1] * Y ** 2), levels=10, colors="#ddd", linewidths=0.8)
        pts = run(lams, lr, n)
        ax.plot(*pts.T, "-o", color=INDIGO, ms=3.5, lw=1.2)
        ax.scatter([0], [0], color=AMBER, zorder=3)
        ax.set_aspect("equal")
        ax.set_xlim(-1.2, 1.2)
        ax.set_ylim(-1.2, 1.2)
        ax.set_title(f"{title}\nlearning rate {lr}, {n} steps", fontsize=10)
    fig.suptitle("Eigenvalues of the Hessian decide how easy gradient descent is", y=1.03)
    save(fig, "fig-eg-descent-conditioning.svg")


if __name__ == "__main__":
    eigen_directions()
    eigenvalue_meaning()
    rotation()
    covariance_signs()
    principal_axes()
    pca_projection()
    rnn_powers()
    descent_conditioning()
    print("wrote figures to", OUT)
