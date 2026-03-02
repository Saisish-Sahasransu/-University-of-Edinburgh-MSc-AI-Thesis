"""
JL geodesic distortion analysis on the flat torus T^2.
Generates per-sample-size figures and summary tables.
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.distance import pdist, squareform
from scipy import stats as sp_stats

R, r = 4.0, 1.5
D_AMBIENT = 50
K_PROJ = 25

THEME_N150 = {
    'primary': '#1e3a5f',
    'secondary': '#3d5a80',
    'accent': '#ee6c4d',
    'light': '#98c1d9',
    'bg': '#f7f9fc',
    'cmap': 'Blues'
}

THEME_N250 = {
    'primary': '#5c4033',
    'secondary': '#8b5a2b',
    'accent': '#2a9d8f',
    'light': '#e9c46a',
    'bg': '#fef9f3',
    'cmap': 'YlOrBr'
}


def sample_torus(n, seed=42):
    np.random.seed(seed)
    theta = np.random.uniform(0, 2 * np.pi, n)
    phi = np.random.uniform(0, 2 * np.pi, n)
    x = (R + r * np.cos(phi)) * np.cos(theta)
    y = (R + r * np.cos(phi)) * np.sin(theta)
    z = r * np.sin(phi)
    return np.column_stack([x, y, z]), theta, phi


def extend_to_high_dim(theta, phi, D=50, sigma=0.2, seed=43):
    np.random.seed(seed)
    n = len(theta)
    X_ext = np.zeros((n, D - 3))
    for d in range(D - 3):
        X_ext[:, d] = np.sin((d + 1) * theta) * np.cos((d + 1) * phi) + sigma * np.random.randn(n)
    return X_ext


def geodesic_distance(theta1, phi1, theta2, phi2):
    dtheta = np.minimum(np.abs(theta1 - theta2), 2 * np.pi - np.abs(theta1 - theta2))
    dphi = np.minimum(np.abs(phi1 - phi2), 2 * np.pi - np.abs(phi1 - phi2))
    return np.sqrt((R * dtheta) ** 2 + (r * dphi) ** 2)


def compute_geodesic_matrix(theta, phi):
    n = len(theta)
    G = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            G[i, j] = geodesic_distance(theta[i], phi[i], theta[j], phi[j])
            G[j, i] = G[i, j]
    return G


def random_projection(D, k, seed=44):
    np.random.seed(seed)
    return np.random.randn(k, D) / np.sqrt(k)


def compute_distortion(X, G, Phi):
    Y = X @ Phi.T
    D_proj = squareform(pdist(Y, 'euclidean'))
    with np.errstate(divide='ignore', invalid='ignore'):
        delta = np.abs(D_proj - G) / G
        delta[G == 0] = 0
    return delta, Y, D_proj


def compute_failure_rate(delta, epsilon):
    n = delta.shape[0]
    upper_tri = delta[np.triu_indices(n, k=1)]
    return np.sum(upper_tri > epsilon) / len(upper_tri)


def run_experiment(n, seed=42):
    X_3d, theta, phi = sample_torus(n, seed)
    X_ext = extend_to_high_dim(theta, phi, D_AMBIENT, 0.2, seed + 1)
    X = np.hstack([X_3d, X_ext])
    G = compute_geodesic_matrix(theta, phi)
    Phi = random_projection(D_AMBIENT, K_PROJ, seed + 2)
    delta, Y, D_proj = compute_distortion(X, G, Phi)
    geodesics = G[np.triu_indices(n, k=1)]
    distortions = delta[np.triu_indices(n, k=1)]
    return X_3d, G, delta, geodesics, distortions, Y, D_proj


def compute_statistics(geodesics, distortions, delta):
    mean_d = np.mean(distortions)
    median_d = np.median(distortions)
    std_d = np.std(distortions)
    n_pairs = len(distortions)

    epsilons = [0.1, 0.2, 0.3, 0.5]
    failure_rates = {eps: compute_failure_rate(delta, eps) for eps in epsilons}

    ks_stat, ks_p = sp_stats.kstest(distortions, 'norm', args=(mean_d, std_d))

    skewness = sp_stats.skew(distortions)
    kurtosis = sp_stats.kurtosis(distortions)

    bins = np.linspace(geodesics.min(), geodesics.max(), 20)
    bin_idx = np.digitize(geodesics, bins)
    bin_means = []
    for i in range(1, len(bins)):
        mask = bin_idx == i
        if np.sum(mask) > 3:
            bin_means.append(distortions[mask].mean())
    if len(bin_means) > 2:
        slope_trend = np.polyfit(range(len(bin_means)), bin_means, 1)[0]
    else:
        slope_trend = np.nan

    cohens_d = (mean_d - 0.0) / std_d if std_d > 0 else np.nan

    return {
        'mean': mean_d, 'median': median_d, 'std': std_d, 'n_pairs': n_pairs,
        'failure_rates': failure_rates,
        'ks_stat': ks_stat, 'ks_p': ks_p,
        'skewness': skewness, 'kurtosis': kurtosis,
        'slope_trend': slope_trend,
        'cohens_d': cohens_d,
    }


def create_figure(n, theme, seed, outdir, filename):
    plt.rcParams.update({
        'font.size': 11, 'font.family': 'serif', 'mathtext.fontset': 'cm',
        'axes.linewidth': 1.0, 'axes.labelsize': 12, 'axes.titlesize': 14,
        'axes.titleweight': 'bold', 'legend.fontsize': 10,
        'figure.facecolor': theme['bg'], 'axes.facecolor': 'white',
        'axes.edgecolor': theme['primary'], 'axes.labelcolor': theme['primary'],
        'xtick.color': theme['primary'], 'ytick.color': theme['primary'],
    })

    X_3d, G, delta, geodesics, distortions, Y, D_proj = run_experiment(n, seed=seed)
    n_pairs = len(distortions)

    fig = plt.figure(figsize=(14, 10), facecolor=theme['bg'])

    ax1 = fig.add_subplot(221, projection='3d', facecolor='white')
    u, v = np.linspace(0, 2 * np.pi, 70), np.linspace(0, 2 * np.pi, 45)
    U, V = np.meshgrid(u, v)
    ax1.plot_surface((R + r * np.cos(V)) * np.cos(U), (R + r * np.cos(V)) * np.sin(U),
                     r * np.sin(V), cmap=theme['cmap'], alpha=0.25, linewidth=0, antialiased=True)
    point_delta = np.array([delta[i, :].mean() for i in range(n)])
    scatter = ax1.scatter(X_3d[:, 0], X_3d[:, 1], X_3d[:, 2], c=point_delta, cmap=theme['cmap'],
                          s=45, edgecolor='white', linewidth=0.4, alpha=0.95, zorder=5)
    ax1.set_xlabel('x', labelpad=6, color=theme['primary'])
    ax1.set_ylabel('y', labelpad=6, color=theme['primary'])
    ax1.set_zlabel('z', labelpad=6, color=theme['primary'])
    ax1.set_title(f'(a) Torus with n = {n} Points', pad=12, color=theme['primary'])
    ax1.view_init(elev=22, azim=40)
    ax1.xaxis.pane.fill = ax1.yaxis.pane.fill = ax1.zaxis.pane.fill = False
    ax1.set_xlim([-6.5, 6.5]); ax1.set_ylim([-6.5, 6.5]); ax1.set_zlim([-3, 3])
    cbar = fig.colorbar(scatter, ax=ax1, shrink=0.55, pad=0.08, aspect=18)
    cbar.set_label('Mean distortion', fontsize=10, color=theme['primary'])

    ax2 = fig.add_subplot(222, facecolor='white')
    hb = ax2.hexbin(geodesics, distortions, gridsize=28, cmap=theme['cmap'], mincnt=1, alpha=0.8, edgecolors='none')
    bins = np.linspace(geodesics.min(), geodesics.max(), 20)
    bin_idx = np.digitize(geodesics, bins)
    bin_means = [distortions[bin_idx == i].mean() if np.sum(bin_idx == i) > 3 else np.nan for i in range(1, len(bins))]
    bin_stds = [distortions[bin_idx == i].std() if np.sum(bin_idx == i) > 3 else np.nan for i in range(1, len(bins))]
    bin_centers = (bins[:-1] + bins[1:]) / 2
    valid = ~np.isnan(bin_means)
    ax2.fill_between(bin_centers[valid], np.maximum(0, np.array(bin_means)[valid] - np.array(bin_stds)[valid]),
                     np.array(bin_means)[valid] + np.array(bin_stds)[valid], color=theme['accent'], alpha=0.25)
    ax2.plot(bin_centers[valid], np.array(bin_means)[valid], color=theme['accent'], linewidth=3, label='Mean +/- std')
    ax2.set_xlabel(r'Geodesic distance $G_{ij}$', color=theme['primary'])
    ax2.set_ylabel(r'Distortion $\delta_{ij}$', color=theme['primary'])
    ax2.set_title('(b) Distortion vs Geodesic Distance', pad=12, color=theme['primary'])
    ax2.legend(loc='upper right', framealpha=0.95)
    ax2.grid(True, alpha=0.3, color=theme['secondary'])
    ax2.set_xlim([0, geodesics.max() * 1.02])
    ax2.set_ylim([0, min(1.0, np.percentile(distortions, 98))])
    fig.colorbar(hb, ax=ax2, shrink=0.75, pad=0.02).set_label('Count', color=theme['primary'])

    ax3 = fig.add_subplot(223, facecolor='white')
    ax3.hist(distortions[distortions < 1.2], bins=50, color=theme['secondary'], alpha=0.85,
             edgecolor='white', linewidth=0.4, density=True)
    mean_d, median_d, std_d = np.mean(distortions), np.median(distortions), np.std(distortions)
    ax3.axvline(mean_d, color=theme['accent'], linewidth=3, linestyle='--', label=f'Mean = {mean_d:.3f}')
    ax3.axvline(median_d, color=theme['light'], linewidth=3, linestyle=':', label=f'Median = {median_d:.3f}')
    ax3.set_xlabel(r'Distortion $\delta_{ij}$', color=theme['primary'])
    ax3.set_ylabel('Density', color=theme['primary'])
    ax3.set_title(f'(c) Distribution ({n_pairs:,} pairs)', pad=12, color=theme['primary'])
    ax3.legend(loc='upper right', framealpha=0.95)
    ax3.grid(True, alpha=0.3, axis='y', color=theme['secondary'])
    ax3.set_xlim([0, 1.2])
    stats_text = f'Mean = {mean_d:.3f}\nStd = {std_d:.3f}'
    ax3.text(0.97, 0.75, stats_text, transform=ax3.transAxes, fontsize=11, va='top', ha='right',
             bbox=dict(boxstyle='round,pad=0.4', facecolor='white', edgecolor=theme['primary'], alpha=0.95),
             color=theme['primary'])

    ax4 = fig.add_subplot(224, facecolor='white')
    epsilons = np.linspace(0.01, 1.0, 120)
    failure_rates = [compute_failure_rate(delta, eps) for eps in epsilons]
    ax4.fill_between(epsilons, failure_rates, alpha=0.3, color=theme['secondary'])
    ax4.plot(epsilons, failure_rates, color=theme['secondary'], linewidth=3)
    for eps in [0.1, 0.2, 0.3, 0.5]:
        rho = compute_failure_rate(delta, eps)
        ax4.plot(eps, rho, 'o', color=theme['accent'], markersize=10, markeredgecolor='white', markeredgewidth=2, zorder=5)
        ax4.annotate(f'{rho:.0%}', xy=(eps, rho), xytext=(eps, rho + 0.06), fontsize=10, ha='center',
                     color=theme['primary'], fontweight='bold')
    ax4.set_xlabel(r'Tolerance $\varepsilon$', color=theme['primary'])
    ax4.set_ylabel(r'Failure rate $\rho$', color=theme['primary'])
    ax4.set_title('(d) JL Failure Rate', pad=12, color=theme['primary'])
    ax4.grid(True, alpha=0.3, color=theme['secondary'])
    ax4.set_xlim([0, 1]); ax4.set_ylim([0, 1])
    for y_line in [0.25, 0.5, 0.75]:
        ax4.axhline(y_line, color=theme['secondary'], linewidth=0.5, linestyle='--', alpha=0.4)

    plt.tight_layout(pad=2.5)
    filepath = f'{outdir}/{filename}'
    fig.savefig(filepath + '.png', dpi=250, bbox_inches='tight', facecolor=theme['bg'])
    fig.savefig(filepath + '.pdf', bbox_inches='tight', facecolor=theme['bg'])
    plt.close()

    print(f"Saved {filename}.png/pdf")

    return compute_statistics(geodesics, distortions, delta)


def print_table1(stats_150, stats_250):
    print("\n--- Table 1: Distortion Statistics ---")
    print(f"{'Statistic':<25} {'n=150':>10} {'n=250':>10}")
    print("-" * 47)
    print(f"{'Mean E[delta]':<25} {stats_150['mean']:>10.3f} {stats_250['mean']:>10.3f}")
    print(f"{'Median Med[delta]':<25} {stats_150['median']:>10.3f} {stats_250['median']:>10.3f}")
    print(f"{'Std sigma[delta]':<25} {stats_150['std']:>10.3f} {stats_250['std']:>10.3f}")
    print(f"{'Pairwise distances':<25} {stats_150['n_pairs']:>10,} {stats_250['n_pairs']:>10,}")
    print(f"{'Skewness':<25} {stats_150['skewness']:>10.3f} {stats_250['skewness']:>10.3f}")
    print(f"{'Kurtosis':<25} {stats_150['kurtosis']:>10.3f} {stats_250['kurtosis']:>10.3f}")
    print(f"{'KS stat':<25} {stats_150['ks_stat']:>10.3f} {stats_250['ks_stat']:>10.3f}")
    print(f"{'KS p-value':<25} {stats_150['ks_p']:>10.4f} {stats_250['ks_p']:>10.4f}")
    print(f"{'Cohen d (vs 0)':<25} {stats_150['cohens_d']:>10.3f} {stats_250['cohens_d']:>10.3f}")
    print(f"{'Slope (geo vs dist)':<25} {stats_150['slope_trend']:>10.4f} {stats_250['slope_trend']:>10.4f}")


def print_table2(stats_150, stats_250):
    print("\n--- Table 2: Failure Rates ---")
    print(f"{'Tolerance eps':>15} {'n=150':>10} {'n=250':>10}")
    print("-" * 37)
    for eps in [0.1, 0.2, 0.3, 0.5]:
        r150 = stats_150['failure_rates'][eps]
        r250 = stats_250['failure_rates'][eps]
        print(f"{eps:>15.1f} {r150:>9.1%} {r250:>9.1%}")


if __name__ == "__main__":
    outdir = 'synthetic_torus/figures'

    print("Running n=150 experiment...")
    stats_150 = create_figure(150, THEME_N150, seed=42, outdir=outdir, filename='jl_torus_n150')

    print("\nRunning n=250 experiment...")
    stats_250 = create_figure(250, THEME_N250, seed=100, outdir=outdir, filename='jl_torus_n250')

    print_table1(stats_150, stats_250)
    print_table2(stats_150, stats_250)
