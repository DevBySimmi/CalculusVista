import numpy as np
import matplotlib.pyplot as plt
from scipy import integrate
from matplotlib.animation import FuncAnimation

# ==============================
# CALCULUS VISUALIZATION SUITE
# Enhanced Version
# ==============================

plt.style.use('dark_background')

# ------------------------------
# Function Definition
# ------------------------------
def f(x):
    return x**2 * np.sin(x) + 1

# ------------------------------
# Riemann Sum Function
# ------------------------------
def riemann_sum(func, a, b, n, method='midpoint'):
    dx = (b - a) / n
    x = np.linspace(a, b, n + 1)

    if method == 'left':
        x_sample = x[:-1]
    elif method == 'right':
        x_sample = x[1:]
    elif method == 'midpoint':
        x_sample = (x[:-1] + x[1:]) / 2

    y_sample = func(x_sample)

    return np.sum(y_sample * dx), x_sample, y_sample, dx

# ------------------------------
# Main Graph Setup
# ------------------------------
fig, axes = plt.subplots(2, 2, figsize=(15, 10))
fig.patch.set_facecolor('#111111')

fig.suptitle(
    r'✨ Advanced Calculus Visualization Suite ✨',
    fontsize=20,
    color='cyan',
    fontweight='bold'
)

# Main curve
x = np.linspace(0, 2*np.pi, 1000)
y = f(x)

# Integration interval
a, b = np.pi/2, 3*np.pi/2

# Exact Integral
exact, _ = integrate.quad(f, a, b)

# Different methods for comparison
methods = ['left', 'right', 'midpoint', 'midpoint']
n_values = [5, 10, 20, 50]

# ------------------------------
# Draw Subplots
# ------------------------------
for ax, n, method in zip(axes.flat, n_values, methods):

    # Curve
    ax.plot(
        x,
        y,
        color='deepskyblue',
        linewidth=2.5,
        label=r'$f(x)=x^2\sin(x)+1$'
    )

    # Gradient fill
    ax.fill_between(
        x,
        y,
        alpha=0.15,
        color='cyan'
    )

    # Riemann Approximation
    approx, x_sample, y_sample, dx = riemann_sum(
        f, a, b, n, method=method
    )

    # Rectangles
    for xs, ys in zip(x_sample, y_sample):
        ax.bar(
            xs,
            ys,
            width=dx,
            alpha=0.35,
            color='hotpink',
            edgecolor='white',
            align='center'
        )

    # Vertical interval lines
    ax.axvline(a, color='lime', linestyle='--', linewidth=2)
    ax.axvline(b, color='lime', linestyle='--', linewidth=2)

    # Error
    error = abs(exact - approx)

    # Title
    ax.set_title(
        f'{method.upper()} METHOD | n={n}\n'
        f'Approx={approx:.4f} | Error={error:.5f}',
        fontsize=11,
        color='white'
    )

    # Labels
    ax.set_xlabel('x', color='white')
    ax.set_ylabel('f(x)', color='white')

    # Limits
    ax.set_xlim(0, 2*np.pi)

    # Grid
    ax.grid(True, alpha=0.2)

    # Legend
    ax.legend()

# Better spacing
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.show()

# ======================================
# Convergence Graph
# ======================================

n_vals = np.logspace(1, 3, 25).astype(int)
errors = []

for n in n_vals:
    approx, _, _, _ = riemann_sum(f, a, b, n)
    errors.append(abs(approx - exact))

plt.figure(figsize=(11, 6))
plt.style.use('dark_background')

# Error curve
plt.loglog(
    n_vals,
    errors,
    'o-',
    linewidth=2,
    markersize=6,
    label='Numerical Error'
)

# Reference line
reference = 1 / n_vals
plt.loglog(
    n_vals,
    reference,
    '--',
    linewidth=2,
    label=r'Reference $1/n$ Decay'
)

# Labels
plt.title(
    '📉 Convergence of Riemann Sum Approximation',
    fontsize=18,
    color='cyan'
)

plt.xlabel('Number of intervals (n)', fontsize=12)
plt.ylabel('Absolute Error', fontsize=12)

# Grid
plt.grid(True, which='both', alpha=0.3)

# Legend
plt.legend()

plt.show()

# ======================================
# BONUS: SIMPLE ANIMATION
# ======================================

fig_anim, ax_anim = plt.subplots(figsize=(10, 6))
plt.style.use('dark_background')

ax_anim.set_xlim(a, b)
ax_anim.set_ylim(min(y)-5, max(y)+5)

ax_anim.plot(x, y, color='cyan', linewidth=2)

ax_anim.set_title(
    '🎬 Animated Riemann Sum Convergence',
    fontsize=18,
    color='white'
)

def animate(frame):
    ax_anim.collections.clear()

    n = frame + 2

    approx, x_sample, y_sample, dx = riemann_sum(
        f, a, b, n
    )

    for xs, ys in zip(x_sample, y_sample):
        ax_anim.bar(
            xs,
            ys,
            width=dx,
            alpha=0.4,
            color='orange',
            edgecolor='white',
            align='center'
        )

    ax_anim.set_title(
        f'n = {n} | Approx = {approx:.5f}',
        color='white',
        fontsize=16
    )

ani = FuncAnimation(
    fig_anim,
    animate,
    frames=60,
    interval=200,
    repeat=True
)

plt.show()