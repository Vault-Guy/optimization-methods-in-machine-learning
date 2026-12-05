"""Generate every illustration for lecture 12 with Python and matplotlib."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)
BLUE = "#003D7C"
PINK = "#E52E5A"
GREEN = "#2A7F62"
GRAY = "#596775"
PALE = "#B8CDE0"
ORANGE = "#B26316"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
    "font.size": 10,
    "axes.labelsize": 10,
    "axes.titlesize": 10.5,
    "figure.facecolor": "white",
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def save(fig, name):
    fig.tight_layout(pad=0.9)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.08)
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", pad_inches=0.08, dpi=180)
    plt.close(fig)


def gd(A, x0, alpha, steps):
    x = np.asarray(x0, dtype=float).copy()
    path = [x.copy()]
    for _ in range(steps):
        x -= alpha * (A @ x)
        path.append(x.copy())
    return np.array(path)


def heavy_ball(A, x0, alpha, beta, steps):
    x_prev = np.asarray(x0, dtype=float).copy()
    x = x_prev.copy()
    path = [x.copy()]
    for _ in range(steps):
        x_next = x - alpha * (A @ x) + beta * (x - x_prev)
        x_prev, x = x, x_next
        path.append(x.copy())
    return np.array(path)


def nesterov_fixed(A, x0, alpha, beta, steps):
    x = np.asarray(x0, dtype=float).copy()
    y = x.copy()
    path = [x.copy()]
    for _ in range(steps):
        x_next = y - alpha * (A @ y)
        y = x_next + beta * (x_next - x)
        x = x_next
        path.append(x.copy())
    return np.array(path)


def nesterov_convex(grad, x0, L, steps, restart=None):
    x = np.asarray(x0, dtype=float).copy()
    y = x.copy()
    t = 1.0
    path = [x.copy()]
    for k in range(steps):
        x_next = y - grad(y) / L
        t_next = (1.0 + np.sqrt(1.0 + 4.0 * t * t)) / 2.0
        beta = (t - 1.0) / t_next
        y_next = x_next + beta * (x_next - x)
        x, y, t = x_next, y_next, t_next
        if restart is not None and (k + 1) % restart == 0:
            y, t = x.copy(), 1.0
        path.append(x.copy())
    return np.array(path)


def objective(A, path):
    return np.einsum("ki,ij,kj->k", path, A, path) / 2.0


theta = np.deg2rad(28)
R = np.array([[np.cos(theta), -np.sin(theta)],
              [np.sin(theta), np.cos(theta)]])
A = R @ np.diag([1.0, 100.0]) @ R.T
x0 = R @ np.array([2.0, 0.25])
alpha_gd = 2.0 / 101.0
alpha_hb = 4.0 / 121.0
beta_hb = 81.0 / 121.0
alpha_nag = 1.0 / 100.0
beta_nag = 9.0 / 11.0


def contours(ax):
    grid = np.linspace(-2.35, 2.35, 300)
    X, Y = np.meshgrid(grid, grid)
    Z = 0.5 * (A[0, 0] * X**2 + 2 * A[0, 1] * X * Y + A[1, 1] * Y**2)
    ax.contour(X, Y, Z, levels=[0.2, 0.8, 2, 5, 12, 30, 65, 120],
               colors=PALE, linewidths=0.9)
    ax.scatter([0], [0], marker="*", s=55, color=GREEN, zorder=6)
    ax.set(xlim=(-2.35, 2.35), ylim=(-2.35, 2.35), xlabel="$x_1$", ylabel="$x_2$")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.12)


paths5 = [
    ("Градиентный спуск", gd(A, x0, alpha_gd, 5), BLUE),
    ("Тяжёлый шарик", heavy_ball(A, x0, alpha_hb, beta_hb, 5), PINK),
    ("Нестеров", nesterov_fixed(A, x0, alpha_nag, beta_nag, 5), ORANGE),
]
fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.45), sharex=True)
markers = ["o", "s", "D"]
for (title, path, color), marker in zip(paths5, markers):
    u = path @ R  # u_k = R^T x_k; row vectors are multiplied by R
    for j, ax in enumerate(axes):
        ax.plot(range(6), u[:, j], marker=marker, ms=5.7, lw=2.2,
                color=color, label=title, zorder=3)
for j, ax in enumerate(axes):
    ax.axhline(0, color=GRAY, lw=1.0, alpha=0.7)
    ax.set(xlim=(-0.15, 5.15), xticks=range(6), xlabel="номер шага $k$",
           ylabel=rf"$u_{{k,{j+1}}}$")
    ax.grid(alpha=0.18)
axes[0].set_title("Медленное направление: $\\lambda=1$")
axes[1].set_title("Быстрое направление: $\\lambda=100$")
axes[0].set_ylim(1.25, 2.08)
axes[1].set_ylim(-1.05, 1.05)
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center",
           bbox_to_anchor=(0.5, 1.13), ncol=3, frameon=False, fontsize=9.2)
save(fig, "same_quadratic_trajectories")

steps = 90
fig, ax = plt.subplots(figsize=(7.2, 3.7))
for title, path, color in [
    ("градиентный спуск", gd(A, x0, alpha_gd, steps), BLUE),
    ("тяжёлый шарик", heavy_ball(A, x0, alpha_hb, beta_hb, steps), PINK),
    ("Нестеров, постоянный параметр", nesterov_fixed(A, x0, alpha_nag, beta_nag, steps), ORANGE),
]:
    values = objective(A, path)
    ax.semilogy(range(len(values)), np.maximum(values / values[0], 1e-16),
                color=color, lw=2.0, label=title)
ax.set(xlabel="номер шага $k$", ylabel=r"$f(x_k)/f(x_0)$",
       title="Одна квадратичная задача и один старт для трёх методов", ylim=(1e-12, 2))
ax.legend(loc="upper right", frameon=False, fontsize=8.6)
ax.grid(alpha=0.17, which="both")
save(fig, "same_quadratic_rates")

fig, ax = plt.subplots(figsize=(8.9, 3.35))
stages = [
    (2.15, 2.0, 1.5, GRAY, "$x_{k-1}=2$", "$x_k=1.5$", "предыдущий шаг"),
    (1.25, 1.5, 1.2, ORANGE, "$x_k=1.5$", "$y_k=1.2$", "вынос: $\\beta(x_k-x_{k-1})=-0.3$"),
    (0.35, 1.2, 0.6, GREEN, "$y_k=1.2$", "$x_{k+1}=0.6$", "шаг по градиенту: $-\\alpha f'(y_k)=-0.6$"),
]
for y, x_from, x_to, color, from_label, to_label, stage_label in stages:
    ax.hlines(y, 0.4, 2.12, color=PALE, lw=1.0)
    ax.annotate("", xy=(x_to, y), xytext=(x_from, y),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=2.6,
                                mutation_scale=15, shrinkA=9, shrinkB=9))
    ax.plot([x_from, x_to], [y, y], "o", ms=8, color=color)
    ax.text(x_from, y + 0.17, from_label, color=color, ha="center", fontsize=10.8)
    ax.text(x_to, y - 0.19, to_label, color=color, ha="center", va="top", fontsize=10.8)
    ax.text(0.37, y + 0.17, stage_label, color=color, ha="left", fontsize=10.2)
ax.set(xlim=(0.32, 2.2), ylim=(-0.08, 2.7), yticks=[],
       xticks=[0.5, 1.0, 1.5, 2.0], xlabel="координата $x$ на прямой")
ax.spines["left"].set_visible(False)
ax.tick_params(axis="y", length=0)
save(fig, "lookahead_numberline")

fig, ax = plt.subplots(figsize=(5.8, 3.55))
lambdas = np.linspace(1, 100, 350)
a = 1 - lambdas / 100
s = (1 + beta_nag) * a
disc = s * s - 4 * beta_nag * a
roots1 = 0.5 * (s + np.lib.scimath.sqrt(disc))
roots2 = 0.5 * (s - np.lib.scimath.sqrt(disc))
q = 0.9
angle = np.linspace(0, 2 * np.pi, 360)
ax.plot(q * np.cos(angle), q * np.sin(angle), color=PALE,
        lw=1.5, ls="--", label=r"граница $|z|=0.9$")
ax.scatter(roots1.real, roots1.imag, c=lambdas, cmap="viridis", s=9)
ax.scatter(roots2.real, roots2.imag, c=lambdas, cmap="viridis", s=9)
ax.scatter([q, 0], [0, 0], c=[PINK, GREEN], marker="x", s=75, zorder=5)
ax.text(q - 0.02, 0.10, r"$\lambda=\mu$", ha="right", color=PINK, fontsize=9)
ax.text(-0.07, -0.13, r"$\lambda=L$", ha="right", color=GREEN, fontsize=9)
ax.axhline(0, color=GRAY, lw=0.6)
ax.axvline(0, color=GRAY, lw=0.6)
ax.set(xlim=(-1.05, 1.05), ylim=(-1.02, 1.02),
       xlabel=r"$\operatorname{Re}z$", ylabel=r"$\operatorname{Im}z$",
       title="Корни рекурсии ошибки по собственным направлениям")
ax.set_aspect("equal", adjustable="box")
ax.legend(loc="lower left", frameon=False, fontsize=8.5)
save(fig, "nesterov_roots")

kappa = np.logspace(0.08, 3, 260)
fig, ax = plt.subplots(figsize=(6.8, 3.5))
ax.semilogx(kappa, (kappa - 1) / (kappa + 1), lw=2.1, color=BLUE,
            label="градиентный спуск")
ax.semilogx(kappa, (np.sqrt(kappa) - 1) / (np.sqrt(kappa) + 1), lw=2.1,
            color=PINK, label="тяжёлый шарик на квадратичной задаче")
ax.semilogx(kappa, 1 - 1 / np.sqrt(kappa), lw=2.1, color=ORANGE,
            label="Нестеров, постоянный параметр")
ax.set(xlabel=r"число обусловленности $\kappa=L/\mu$",
       ylabel="асимптотический множитель", ylim=(-0.03, 1.02),
       title="Меньший множитель соответствует более быстрой сходимости")
ax.legend(loc="lower right", frameon=False, fontsize=8.2)
ax.grid(alpha=0.17)
save(fig, "quadratic_rate_factors")

t = 1.0
t_values, betas = [t], []
for _ in range(45):
    t_next = (1 + np.sqrt(1 + 4 * t * t)) / 2
    betas.append((t - 1) / t_next)
    t = t_next
    t_values.append(t)
fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.1))
axes[0].plot(range(len(t_values)), t_values, color=BLUE, lw=2)
axes[0].plot(range(len(t_values)), (np.arange(len(t_values)) + 2) / 2,
             color=GRAY, ls="--", label=r"$(k+2)/2$")
axes[0].set(xlabel="$k$", ylabel="$t_k$", title="Параметр растёт примерно линейно")
axes[0].legend(frameon=False, loc="upper left")
axes[1].plot(range(len(betas)), betas, color=ORANGE, lw=2)
axes[1].set(xlabel="$k$", ylabel=r"$\beta_k$", title="Вес экстраполяции возрастает", ylim=(-0.02, 1.02))
for ax in axes:
    ax.grid(alpha=0.16)
save(fig, "momentum_schedule")

start = np.array([1.0, 0.0])
slow_A = np.diag([1.0, 100.0])
gd_path = gd(slow_A, start, 1 / 100, 80)
nag_path = nesterov_convex(lambda z: slow_A @ z, start, 100.0, 80)
gd_values = objective(slow_A, gd_path)
nag_values = objective(slow_A, nag_path)
first_rise = next(k for k in range(1, len(nag_values))
                  if nag_values[k] > nag_values[k - 1])
fig, ax = plt.subplots(figsize=(7.2, 3.5))
ax.semilogy(range(81), gd_values, color=BLUE, lw=2,
            label="градиентный спуск")
ax.semilogy(range(81), nag_values, color=ORANGE, lw=2,
            label="Нестеров с переменным весом")
ax.scatter([first_rise - 1, first_rise],
           nag_values[[first_rise - 1, first_rise]], color=PINK, s=27, zorder=5)
ax.annotate("значение выросло", xy=(first_rise, nag_values[first_rise]),
            xytext=(first_rise + 10, 0.002), fontsize=8.6,
            arrowprops=dict(arrowstyle="->", color=PINK, lw=1), color=PINK)
ax.set(xlabel="номер шага $k$", ylabel=r"$f(x_k)-f^*$",
       title=r"$f(x)=\frac{1}{2}(x_1^2+100x_2^2)$, $x_0=(1,0)$", ylim=(1e-6, 1))
ax.legend(loc="upper right", frameon=False, fontsize=8.1)
ax.grid(alpha=0.16, which="both")
save(fig, "smooth_convex_example")

restart_period = 28
gd_path = gd(A, x0, alpha_gd, 120)
restart_path = nesterov_convex(lambda x: A @ x, x0, 100.0, 120,
                                restart=restart_period)
fig, ax = plt.subplots(figsize=(7.2, 3.55))
ax.semilogy(range(121), np.maximum(objective(A, gd_path), 1e-15),
            color=BLUE, lw=2, label="градиентный спуск")
ax.semilogy(range(121), np.maximum(objective(A, restart_path), 1e-15),
            color=ORANGE, lw=2, label="Нестеров с перезапуском")
for k in range(restart_period, 121, restart_period):
    ax.axvline(k, color=PALE, lw=0.9, ls=":")
ax.set(xlabel="число градиентных шагов", ylabel=r"$f(x_k)-f^*$",
       title=r"Квадратичная задача из лекции 11; перезапуск через 28 шагов")
ax.legend(loc="upper right", frameon=False, fontsize=8.5)
ax.grid(alpha=0.16, which="both")
save(fig, "restart_comparison")

print(f"Generated {len(list(OUT.glob('*.pdf')))} PDF figures in {OUT}")
