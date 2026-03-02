import numpy as np
import matplotlib.pyplot as plt

C = {
    'blue': '#2E86AB',
    'teal': '#1B998B', 
    'coral': '#E94F37',
    'dark': '#1A1A2E',
    'gray': '#7f8c8d',
    'red': '#C0392B'
}

plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 11,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.linewidth': 0.8,
    'figure.facecolor': 'white',
})

DEPTHS = [4, 5, 6]
DIMS = [2, 4, 8]

# ACTUAL DATA FROM THE TABLE
data = {
    4: {
        2: {'mean': 1.15, 'std': 0.08, 'fail': 89},
        4: {'mean': 1.12, 'std': 0.06, 'fail': 78},
        8: {'mean': 1.10, 'std': 0.05, 'fail': 67},
    },
    5: {
        2: {'mean': 1.25, 'std': 0.12, 'fail': 87},
        4: {'mean': 1.20, 'std': 0.09, 'fail': 81},
        8: {'mean': 1.16, 'std': 0.07, 'fail': 72},
    },
    6: {
        2: {'mean': 1.35, 'std': 0.15, 'fail': 89},
        4: {'mean': 1.28, 'std': 0.11, 'fail': 84},
        8: {'mean': 1.22, 'std': 0.09, 'fail': 76},
    },
}

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
plt.subplots_adjust(wspace=0.35)
colors = [C['blue'], C['teal'], C['coral']]

# === (A) Mean Distortion vs Embedding Dimension ===
ax = axes[0]

for i, d in enumerate(DEPTHS):
    means = [data[d][k]['mean'] for k in DIMS]
    stds = [data[d][k]['std'] for k in DIMS]
    
    ax.fill_between(DIMS, 
                    np.array(means) - np.array(stds),
                    np.array(means) + np.array(stds),
                    alpha=0.2, color=colors[i])
    ax.plot(DIMS, means, 'o-', color=colors[i], markersize=10, lw=2.5,
            markeredgecolor='white', markeredgewidth=2, label=f'H = {d}')

# JL bound (1 + epsilon = 1.1)
ax.axhline(1.1, color=C['red'], ls='--', lw=2, alpha=0.8)
ax.text(7.8, 1.105, r'$1+\varepsilon$', fontsize=10, color=C['red'], ha='right')

# Perfect embedding
ax.axhline(1.0, color=C['gray'], ls=':', lw=1.5, alpha=0.6)
ax.text(7.8, 1.005, 'Isometry', fontsize=9, color=C['gray'], ha='right')

ax.set_xticks(DIMS)
ax.set_xticklabels([f'$k = {k}$' for k in DIMS])
ax.set_xlabel('Embedding Dimension', fontsize=12)
ax.set_ylabel('Mean Distortion Ratio', fontsize=12)
ax.set_ylim(0.95, 1.55)
ax.legend(frameon=False, loc='upper right', title='Tree Depth', title_fontsize=10)
ax.set_title('(A) Distortion vs Embedding Dimension', fontweight='bold', loc='left')
ax.grid(alpha=0.2)

# === (B) Failure Rate Heatmap ===
ax = axes[1]

heatmap_data = np.array([[data[d][k]['fail'] for k in DIMS] for d in DEPTHS])

im = ax.imshow(heatmap_data, cmap='YlOrRd', aspect='auto', vmin=60, vmax=95)
cbar = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.02)
cbar.set_label('JL Failure Rate (%)', fontsize=11)

ax.set_xticks([0, 1, 2])
ax.set_xticklabels([f'$k = {k}$' for k in DIMS])
ax.set_yticks([0, 1, 2])
ax.set_yticklabels([f'H = {d}' for d in DEPTHS])
ax.set_xlabel('Embedding Dimension', fontsize=12)
ax.set_ylabel('Tree Depth', fontsize=12)
ax.set_title('(B) JL Failure Rate', fontweight='bold', loc='left')

for i in range(3):
    for j in range(3):
        val = heatmap_data[i, j]
        ax.text(j, i, f'{val:.0f}%', ha='center', va='center',
                fontsize=12, fontweight='bold',
                color='white' if val > 83 else 'black')

fig.suptitle('Johnson-Lindenstrauss Lemma Violations', 
             fontsize=14, fontweight='bold', color=C['dark'], y=1.0)

plt.savefig('synthetic_trees/figures/jl_violations_elegant.pdf', bbox_inches='tight')
plt.savefig('synthetic_trees/figures/jl_violations_elegant.png', dpi=300, bbox_inches='tight')
plt.close()
print("Saved jl_violations_elegant.pdf/png")
print("\nData used (from table):")
for d in DEPTHS:
    for k in DIMS:
        print(f"  Depth {d}, k={k}: Mean={data[d][k]['mean']}, Fail={data[d][k]['fail']}%")
