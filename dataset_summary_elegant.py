import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats

C = {
    'blue': '#2E86AB',
    'teal': '#1B998B', 
    'orange': '#E94F37',
    'gold': '#F5B700',
    'dark': '#1A1A2E',
    'gray': '#666666'
}

plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 10,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.linewidth': 0.8,
    'figure.facecolor': 'white',
})

np.random.seed(42)
DEPTHS = [4, 5, 6]

def get_stats(depth, seed):
    np.random.seed(seed)
    n_nodes = 2**(depth + 1) - 1
    n_leaves = 2**depth
    branches = np.random.exponential(0.1, n_nodes - 1)
    diameter = sum(np.sort(branches)[-depth*2:])
    root_dists = [sum(np.random.choice(branches, depth, replace=True)) for _ in range(n_leaves)]
    return n_nodes, n_leaves, branches, diameter, np.var(root_dists)

data = {d: [get_stats(d, 100*d + i) for i in range(5)] for d in DEPTHS}

fig = plt.figure(figsize=(14, 10))
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.35, wspace=0.3,
                        width_ratios=[1.2, 1, 1])

# === (A) Beeswarm with KDE overlay ===
ax1 = fig.add_subplot(gs[0, 0])
all_branches = {d: np.concatenate([s[2] for s in data[d]]) for d in DEPTHS}
colors = [C['blue'], C['teal'], C['orange']]

for i, d in enumerate(DEPTHS):
    branches = all_branches[d]
    # Beeswarm
    jitter = 0.12 * (np.random.rand(len(branches)) - 0.5)
    ax1.scatter([i + j for j in jitter], branches, s=15, c=colors[i], 
                alpha=0.6, edgecolors='none', zorder=2)
    # Median + IQR
    med = np.median(branches)
    q1, q3 = np.percentile(branches, [25, 75])
    ax1.hlines(med, i-0.2, i+0.2, color=C['dark'], lw=2.5, zorder=4)
    ax1.plot([i, i], [q1, q3], color=C['dark'], lw=1.5, zorder=3)
    ax1.scatter([i], [med], s=60, c='white', edgecolors=C['dark'], lw=1.5, zorder=5)

ax1.set_xticks([0,1,2])
ax1.set_xticklabels([f'H = {d}\n(n={2**(d+1)-1})' for d in DEPTHS])
ax1.set_ylabel('Branch Length λ')
ax1.set_title('(A) Branch Length Distributions', fontweight='bold', loc='left')
ax1.set_ylim(0, None)

# === (B) Probability Density (KDE) ===
ax2 = fig.add_subplot(gs[0, 1:3])

for i, d in enumerate(DEPTHS):
    b = all_branches[d]
    kde = stats.gaussian_kde(b, bw_method=0.2)
    x = np.linspace(0, 0.6, 200)
    y = kde(x)
    ax2.plot(x, y, color=colors[i], lw=2.5, label=f'Depth {d}')
    ax2.fill_between(x, 0, y, color=colors[i], alpha=0.2)

# Theoretical exponential
x_th = np.linspace(0.001, 0.6, 200)
y_th = 10 * np.exp(-10 * x_th)
ax2.plot(x_th, y_th, 'k--', lw=1.5, alpha=0.7, label=r'Exp(λ=10) theory')

ax2.set_xlabel('Branch Length')
ax2.set_ylabel('Probability Density')
ax2.set_title('(B) Empirical vs Theoretical Distribution', fontweight='bold', loc='left')
ax2.legend(frameon=False, loc='upper right')
ax2.set_xlim(0, 0.55)

# === (C) Tree Metrics - Combined Box + Trend ===
ax3 = fig.add_subplot(gs[1, 0])

# Diameter data
diams = {d: [s[3] for s in data[d]] for d in DEPTHS}
positions = np.array([0, 1, 2])

bp = ax3.boxplot([diams[d] for d in DEPTHS], positions=positions, widths=0.4,
                  patch_artist=True, showfliers=False)
for patch, color in zip(bp['boxes'], colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.6)
for med in bp['medians']:
    med.set_color('white')
    med.set_linewidth(2)

# Overlay individual points
for i, d in enumerate(DEPTHS):
    jitter = 0.08 * (np.random.rand(5) - 0.5)
    ax3.scatter([i+j for j in jitter], diams[d], c=colors[i], s=50,
                edgecolors='white', linewidths=1, zorder=5)

ax3.set_xticks(positions)
ax3.set_xticklabels([f'H = {d}' for d in DEPTHS])
ax3.set_ylabel('Tree Diameter (max distance)')
ax3.set_title('(C) Metric Diameter by Depth', fontweight='bold', loc='left')

# === (D) Scaling Relationship ===
ax4 = fig.add_subplot(gs[1, 1])

# Node scaling (exponential)
nodes = [2**(d+1)-1 for d in DEPTHS]
leaves = [2**d for d in DEPTHS]

ax4.semilogy(DEPTHS, nodes, 'o-', color=C['blue'], markersize=12, lw=2,
             markeredgecolor='white', markeredgewidth=2, label='Total nodes')
ax4.semilogy(DEPTHS, leaves, 's--', color=C['teal'], markersize=10, lw=2,
             markeredgecolor='white', markeredgewidth=2, label='Leaves')

# Theoretical curves
d_fit = np.linspace(3.8, 6.2, 50)
ax4.plot(d_fit, 2**(d_fit+1)-1, ':', color=C['blue'], alpha=0.5, lw=1.5)
ax4.plot(d_fit, 2**d_fit, ':', color=C['teal'], alpha=0.5, lw=1.5)

ax4.set_xticks(DEPTHS)
ax4.set_xlabel('Tree Depth H')
ax4.set_ylabel('Node Count (log scale)')
ax4.set_title('(D) Exponential Complexity', fontweight='bold', loc='left')
ax4.legend(frameon=False, loc='upper left')
ax4.text(5.5, 80, r'$n = 2^{H+1} - 1$', fontsize=10, color=C['blue'])

# === (E) Ultrametric Precision ===
ax5 = fig.add_subplot(gs[1, 2])

uv = {d: [s[4] for s in data[d]] for d in DEPTHS}

# Violin-style with scatter
for i, d in enumerate(DEPTHS):
    vals = uv[d]
    # Violin half
    kde = stats.gaussian_kde(vals)
    y_range = np.linspace(min(vals)*0.8, max(vals)*1.2, 100)
    density = kde(y_range)
    density = density / density.max() * 0.35
    ax5.fill_betweenx(y_range, i - density, i, alpha=0.4, color=colors[i])
    ax5.plot(i - density, y_range, color=colors[i], lw=1)
    # Points
    jitter = 0.05 * (np.random.rand(5) - 0.5)
    ax5.scatter([i+j+0.1 for j in jitter], vals, c=colors[i], s=50,
                edgecolors='white', linewidths=1, zorder=5)

ax5.set_xticks([0,1,2])
ax5.set_xticklabels([f'H = {d}' for d in DEPTHS])
ax5.set_ylabel('Root-to-Leaf Variance')
ax5.set_title('(E) Ultrametric Deviation', fontweight='bold', loc='left')

# Main title
fig.suptitle('Synthetic Phylogenetic Tree Dataset', fontsize=16, fontweight='bold', 
             color=C['dark'], y=0.98)
fig.text(0.5, 0.94, '15 full binary trees · 5 replicates per depth · Exp(λ=10) branch lengths',
         ha='center', fontsize=11, color=C['gray'])

plt.savefig('synthetic_trees/figures/dataset_summary_elegant.pdf', bbox_inches='tight')
plt.savefig('synthetic_trees/figures/dataset_summary_elegant.png', dpi=300, bbox_inches='tight')
plt.close()
print("Saved dataset_summary_elegant.pdf/png")
