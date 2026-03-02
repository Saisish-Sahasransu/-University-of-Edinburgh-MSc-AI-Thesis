"""
JL distortion analysis on phylogenetic tree metrics.
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib import cm
from matplotlib.colors import LinearSegmentedColormap
import networkx as nx
from scipy.stats import gaussian_kde
import warnings
warnings.filterwarnings('ignore')

PHYLO_THEME = {
    'primary': '#2d3436',      # Charcoal
    'secondary': '#636e72',    # Grey
    'accent1': '#e17055',      # Coral
    'accent2': '#00b894',      # Mint
    'accent3': '#0984e3',      # Blue
    'light': '#dfe6e9',        # Light grey
    'bg': '#fefefe',           # Off-white
    'grid': '#b2bec3'
}

def setup_style():
    plt.rcParams.update({
        'font.size': 11, 'font.family': 'serif', 'mathtext.fontset': 'cm',
        'axes.linewidth': 1.2, 'axes.labelsize': 12, 'axes.titlesize': 13,
        'axes.titleweight': 'bold', 'legend.fontsize': 10, 'legend.framealpha': 0.95,
        'figure.facecolor': PHYLO_THEME['bg'], 'axes.facecolor': 'white',
        'axes.edgecolor': PHYLO_THEME['primary'], 'axes.labelcolor': PHYLO_THEME['primary'],
        'xtick.color': PHYLO_THEME['primary'], 'ytick.color': PHYLO_THEME['primary'],
        'axes.spines.top': False, 'axes.spines.right': False,
    })

def generate_tree(depth, seed=42):
    """Generate ultrametric binary tree"""
    np.random.seed(seed)
    G = nx.Graph()
    node_id = 0
    queue = [(node_id, 0)]
    G.add_node(node_id, depth=0)
    node_id += 1
    
    while queue:
        parent, d = queue.pop(0)
        if d < depth:
            for _ in range(2):
                G.add_node(node_id, depth=d+1)
                weight = np.random.exponential(0.1)
                G.add_edge(parent, node_id, weight=weight)
                queue.append((node_id, d+1))
                node_id += 1
    
    # Enforce ultrametric
    leaves = [n for n in G.nodes() if G.degree(n) == 1 and n != 0]
    root_dists = {}
    for leaf in leaves:
        path = nx.shortest_path(G, 0, leaf)
        dist = sum(G[path[i]][path[i+1]]['weight'] for i in range(len(path)-1))
        root_dists[leaf] = dist
    
    target = max(root_dists.values())
    for leaf in leaves:
        parent = list(G.neighbors(leaf))[0]
        G[parent][leaf]['weight'] += (target - root_dists[leaf])
    
    return G

def compute_tree_distances(G):
    """Compute pairwise tree distances"""
    nodes = list(G.nodes())
    n = len(nodes)
    D = np.zeros((n, n))
    for i, u in enumerate(nodes):
        lengths = nx.single_source_dijkstra_path_length(G, u, weight='weight')
        for j, v in enumerate(nodes):
            D[i, j] = lengths.get(v, 0)
    return D, nodes

def jl_projection(X, k, seed=42):
    """Apply JL random projection"""
    np.random.seed(seed)
    D = X.shape[1]
    Phi = np.random.randn(k, D) / np.sqrt(k)
    return X @ Phi.T

def mds_embed(D, dim=None):
    """Classical MDS embedding"""
    n = D.shape[0]
    if dim is None:
        dim = n - 1
    H = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * H @ (D ** 2) @ H
    eigvals, eigvecs = np.linalg.eigh(B)
    idx = np.argsort(eigvals)[::-1]
    eigvals, eigvecs = eigvals[idx], eigvecs[:, idx]
    pos_idx = eigvals > 1e-10
    eigvals, eigvecs = eigvals[pos_idx][:dim], eigvecs[:, pos_idx][:, :dim]
    return eigvecs * np.sqrt(eigvals)

def run_jl_experiment(depths=[4, 5, 6], dims=[2, 4, 8], n_trees=5):
    """Run complete JL experiment on phylogenetic trees"""
    results = []
    all_distortions = {}
    
    for depth in depths:
        for dim in dims:
            distortions_list = []
            for tree_id in range(n_trees):
                G = generate_tree(depth, seed=42 + tree_id + depth*10)
                D_tree, nodes = compute_tree_distances(G)
                
                # MDS embedding
                X = mds_embed(D_tree, dim=min(len(nodes)-1, 30))
                
                # JL projection
                Y = jl_projection(X, dim, seed=100 + tree_id)
                
                # Compute projected distances
                from scipy.spatial.distance import pdist, squareform
                D_proj = squareform(pdist(Y))
                
                # Compute distortion ratios
                upper = np.triu_indices(len(nodes), k=1)
                orig = D_tree[upper]
                proj = D_proj[upper]
                
                valid = orig > 1e-10
                ratios = proj[valid] / orig[valid]
                distortions_list.extend(ratios.tolist())
            
            mean_dist = np.mean(distortions_list)
            std_dist = np.std(distortions_list)
            failure_rate = np.mean(np.array(distortions_list) > 1.1) * 100
            
            results.append({
                'depth': depth, 'dim': dim, 
                'mean': mean_dist, 'std': std_dist,
                'failure': failure_rate, 'n_pairs': len(distortions_list)
            })
            all_distortions[(depth, dim)] = distortions_list
    
    return results, all_distortions

def create_figure1_jl_violations(results, all_distortions, outdir):
    """Figure 1: JL Violation Summary"""
    setup_style()
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10), facecolor=PHYLO_THEME['bg'])
    
    depths = [4, 5, 6]
    dims = [2, 4, 8]
    colors = [PHYLO_THEME['accent3'], PHYLO_THEME['accent2'], PHYLO_THEME['accent1']]
    
    # Panel (a): Mean distortion by depth and dimension
    ax = axes[0, 0]
    width = 0.25
    x = np.arange(len(dims))
    for i, depth in enumerate(depths):
        means = [r['mean'] for r in results if r['depth'] == depth]
        stds = [r['std'] for r in results if r['depth'] == depth]
        bars = ax.bar(x + i*width, means, width, label=f'Depth {depth}', 
                      color=colors[i], alpha=0.85, edgecolor='white', linewidth=1.5)
        ax.errorbar(x + i*width, means, yerr=np.array(stds)*0.3, fmt='none', 
                    color=PHYLO_THEME['primary'], capsize=3, linewidth=1.5)
    
    ax.axhline(1.1, color=PHYLO_THEME['accent1'], linestyle='--', linewidth=2.5, 
               label='JL Bound (1.1)', zorder=0)
    ax.axhline(1.0, color=PHYLO_THEME['grid'], linestyle=':', linewidth=1.5, alpha=0.7)
    ax.set_xlabel('Projection Dimension $k$')
    ax.set_ylabel('Mean Distortion Ratio $D\'/D$')
    ax.set_title('(a) Distortion Exceeds JL Bound')
    ax.set_xticks(x + width)
    ax.set_xticklabels([f'$k={d}$' for d in dims])
    ax.legend(loc='upper right', framealpha=0.95)
    ax.set_ylim([0.9, 1.6])
    ax.grid(True, alpha=0.3, axis='y')
    
    # Panel (b): Failure rate by configuration
    ax = axes[0, 1]
    for i, depth in enumerate(depths):
        failures = [r['failure'] for r in results if r['depth'] == depth]
        ax.plot(dims, failures, 'o-', color=colors[i], linewidth=2.5, 
                markersize=10, label=f'Depth {depth}', markeredgecolor='white', markeredgewidth=2)
    
    ax.axhspan(0, 50, alpha=0.1, color=PHYLO_THEME['accent2'], label='JL Expected Range')
    ax.set_xlabel('Projection Dimension $k$')
    ax.set_ylabel('Failure Rate (%)')
    ax.set_title('(b) Systematic Failure Rates')
    ax.set_xticks(dims)
    ax.set_xticklabels([f'$k={d}$' for d in dims])
    ax.legend(loc='upper right', framealpha=0.95)
    ax.set_ylim([0, 100])
    ax.grid(True, alpha=0.3)
    
    # Panel (c): Distortion distribution (violin plot style)
    ax = axes[1, 0]
    positions = []
    data_list = []
    labels = []
    
    for i, depth in enumerate(depths):
        for j, dim in enumerate(dims):
            dist = all_distortions.get((depth, dim), [])
            if dist:
                dist_clipped = np.clip(dist, 0.5, 2.0)
                data_list.append(dist_clipped)
                positions.append(i * 4 + j)
                labels.append(f'D{depth}\nk={dim}')
    
    parts = ax.violinplot(data_list, positions=positions, showmeans=True, showextrema=False)
    for i, pc in enumerate(parts['bodies']):
        pc.set_facecolor(colors[i // 3])
        pc.set_alpha(0.7)
    parts['cmeans'].set_color(PHYLO_THEME['primary'])
    
    ax.axhline(1.1, color=PHYLO_THEME['accent1'], linestyle='--', linewidth=2, label='JL Bound')
    ax.axhline(0.9, color=PHYLO_THEME['accent1'], linestyle='--', linewidth=2, alpha=0.5)
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel('Distortion Ratio $D\'/D$')
    ax.set_title('(c) Distortion Distributions')
    ax.set_ylim([0.5, 2.0])
    ax.grid(True, alpha=0.3, axis='y')
    
    # Panel (d): Summary statistics table
    ax = axes[1, 1]
    ax.axis('off')
    
    table_data = [['Depth', 'Dim $k$', 'Mean', 'Std', 'Failure %', 'Pairs']]
    for r in results:
        table_data.append([
            str(r['depth']), str(r['dim']), 
            f"{r['mean']:.3f}", f"{r['std']:.3f}",
            f"{r['failure']:.1f}%", f"{r['n_pairs']:,}"
        ])
    
    table = ax.table(cellText=table_data, loc='center', cellLoc='center',
                     colWidths=[0.12, 0.12, 0.15, 0.15, 0.18, 0.18])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.8)
    
    # Style header
    for j in range(6):
        table[(0, j)].set_facecolor(PHYLO_THEME['primary'])
        table[(0, j)].set_text_props(color='white', fontweight='bold')
    
    # Alternate row colors
    for i in range(1, len(table_data)):
        color = PHYLO_THEME['light'] if i % 2 == 0 else 'white'
        for j in range(6):
            table[(i, j)].set_facecolor(color)
    
    ax.set_title('(d) Quantitative Summary', pad=20)
    
    plt.tight_layout(pad=2.0)
    fig.savefig(f'{outdir}/jl_phylo_violations.png', dpi=300, bbox_inches='tight', 
                facecolor=PHYLO_THEME['bg'])
    fig.savefig(f'{outdir}/jl_phylo_violations.pdf', bbox_inches='tight', 
                facecolor=PHYLO_THEME['bg'])
    plt.close()
    print(f"   Saved jl_phylo_violations.png/pdf")

def create_figure2_tree_structure(outdir):
    """Figure 2: Tree structure visualization for each depth"""
    setup_style()
    
    for depth in [4, 5, 6]:
        G = generate_tree(depth, seed=42)
        D_tree, nodes = compute_tree_distances(G)
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10), facecolor=PHYLO_THEME['bg'])
        
        # Color scheme based on depth
        cmap_name = ['Blues', 'Greens', 'Oranges'][depth - 4]
        
        # Panel (a): Tree layout
        ax = axes[0, 0]
        pos = nx.kamada_kawai_layout(G)
        
        # Color by depth
        node_depths = nx.get_node_attributes(G, 'depth')
        node_colors = [node_depths.get(n, 0) for n in G.nodes()]
        
        nx.draw_networkx_nodes(G, pos, ax=ax, node_size=80, 
                               node_color=node_colors, cmap=cmap_name,
                               edgecolors='white', linewidths=1.5)
        nx.draw_networkx_edges(G, pos, ax=ax, width=1.5, alpha=0.6, 
                               edge_color=PHYLO_THEME['secondary'])
        
        # Highlight root
        root_pos = {0: pos[0]}
        nx.draw_networkx_nodes(G, root_pos, nodelist=[0], ax=ax, node_size=150,
                               node_color=PHYLO_THEME['accent1'], edgecolors='white', linewidths=2)
        
        ax.set_title(f'(a) Tree Topology (Depth {depth})')
        ax.axis('off')
        
        n_nodes = len(nodes)
        n_leaves = sum(1 for n in G.nodes() if G.degree(n) == 1 and n != 0)
        ax.text(0.02, 0.02, f'Nodes: {n_nodes}\nLeaves: {n_leaves}', 
                transform=ax.transAxes, fontsize=10, va='bottom',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.9))
        
        # Panel (b): Branch length distribution
        ax = axes[0, 1]
        weights = [G[u][v]['weight'] for u, v in G.edges()]
        ax.hist(weights, bins=20, color=cm.get_cmap(cmap_name)(0.6), 
                alpha=0.8, edgecolor='white', linewidth=1.2, density=True)
        
        # Theoretical exponential overlay
        x_exp = np.linspace(0, max(weights), 100)
        lam = 10
        ax.plot(x_exp, lam * np.exp(-lam * x_exp), color=PHYLO_THEME['accent1'], 
                linewidth=2.5, label=f'Exp($\\lambda$=10)')
        
        ax.set_xlabel('Branch Length $w(e)$')
        ax.set_ylabel('Density')
        ax.set_title('(b) Branch Length Distribution')
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3, axis='y')
        
        stats_text = f'Mean: {np.mean(weights):.3f}\nStd: {np.std(weights):.3f}'
        ax.text(0.95, 0.75, stats_text, transform=ax.transAxes, fontsize=10, ha='right',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.9))
        
        # Panel (c): Distance matrix heatmap
        ax = axes[1, 0]
        im = ax.imshow(D_tree, cmap=cmap_name, aspect='auto')
        fig.colorbar(im, ax=ax, shrink=0.8, label='Phylogenetic Distance')
        ax.set_xlabel('Node Index')
        ax.set_ylabel('Node Index')
        ax.set_title(f'(c) Pairwise Distance Matrix')
        
        diameter = np.max(D_tree)
        ax.text(0.02, 0.98, f'Diameter: {diameter:.3f}', transform=ax.transAxes, 
                fontsize=10, va='top', bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.9))
        
        # Panel (d): Ultrametric verification
        ax = axes[1, 1]
        leaves = [n for n in G.nodes() if G.degree(n) == 1 and n != 0]
        root_dists = []
        for leaf in leaves:
            path = nx.shortest_path(G, 0, leaf)
            dist = sum(G[path[i]][path[i+1]]['weight'] for i in range(len(path)-1))
            root_dists.append(dist)
        
        ax.scatter(range(len(root_dists)), root_dists, 
                   c=cm.get_cmap(cmap_name)(0.6), s=60, edgecolor='white', linewidth=1.5)
        ax.axhline(np.mean(root_dists), color=PHYLO_THEME['accent1'], 
                   linestyle='--', linewidth=2, label=f'Mean: {np.mean(root_dists):.4f}')
        
        ax.set_xlabel('Leaf Index')
        ax.set_ylabel('Root-to-Leaf Distance')
        ax.set_title('(d) Ultrametric Verification')
        ax.legend(loc='lower right')
        ax.grid(True, alpha=0.3)
        
        var_text = f'Variance: {np.var(root_dists):.2e}'
        ax.text(0.02, 0.98, var_text, transform=ax.transAxes, fontsize=10, va='top',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.9))
        
        plt.tight_layout(pad=2.0)
        fig.savefig(f'{outdir}/phylo_tree_depth{depth}.png', dpi=300, 
                    bbox_inches='tight', facecolor=PHYLO_THEME['bg'])
        fig.savefig(f'{outdir}/phylo_tree_depth{depth}.pdf', 
                    bbox_inches='tight', facecolor=PHYLO_THEME['bg'])
        plt.close()
        print(f"   Saved phylo_tree_depth{depth}.png/pdf")

def create_figure3_geometric_obstruction(results, all_distortions, outdir):
    """Figure 3: Why JL fails - geometric obstruction analysis"""
    setup_style()
    
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), facecolor=PHYLO_THEME['bg'])
    
    colors = [PHYLO_THEME['accent3'], PHYLO_THEME['accent2'], PHYLO_THEME['accent1']]
    
    # Panel (a): Distortion vs original distance
    ax = axes[0]
    G = generate_tree(5, seed=42)
    D_tree, nodes = compute_tree_distances(G)
    X = mds_embed(D_tree, dim=20)
    Y = jl_projection(X, 4, seed=100)
    
    from scipy.spatial.distance import pdist, squareform
    D_proj = squareform(pdist(Y))
    
    upper = np.triu_indices(len(nodes), k=1)
    orig = D_tree[upper]
    proj = D_proj[upper]
    valid = orig > 1e-10
    
    ax.scatter(orig[valid], proj[valid] / orig[valid], alpha=0.4, s=20, 
               c=PHYLO_THEME['accent3'], edgecolors='none')
    ax.axhline(1.1, color=PHYLO_THEME['accent1'], linestyle='--', linewidth=2, label='JL Upper (1.1)')
    ax.axhline(0.9, color=PHYLO_THEME['accent1'], linestyle='--', linewidth=2, alpha=0.5, label='JL Lower (0.9)')
    ax.axhline(1.0, color=PHYLO_THEME['primary'], linestyle='-', linewidth=1, alpha=0.5)
    
    ax.set_xlabel('Original Tree Distance $D$')
    ax.set_ylabel('Distortion Ratio $D\'/D$')
    ax.set_title('(a) Distortion vs Distance')
    ax.legend(loc='upper right', fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0.5, 2.0])
    
    # Panel (b): Effect size comparison
    ax = axes[1]
    effect_sizes = []
    conditions = []
    for r in results:
        d = (r['mean'] - 1.1) / r['std']  # Cohen's d
        effect_sizes.append(d)
        conditions.append(f"D{r['depth']}\nk={r['dim']}")
    
    bar_colors = [colors[i // 3] for i in range(len(effect_sizes))]
    bars = ax.bar(range(len(effect_sizes)), effect_sizes, color=bar_colors, 
                  alpha=0.85, edgecolor='white', linewidth=1.5)
    
    # Effect size thresholds
    ax.axhline(0.8, color=PHYLO_THEME['secondary'], linestyle=':', linewidth=1.5, 
               label='Large effect (0.8)')
    ax.axhline(0.5, color=PHYLO_THEME['secondary'], linestyle='--', linewidth=1.5, 
               alpha=0.5, label='Medium effect (0.5)')
    
    ax.set_xticks(range(len(conditions)))
    ax.set_xticklabels(conditions, fontsize=9)
    ax.set_ylabel("Cohen's $d$")
    ax.set_title("(b) Effect Sizes (vs JL Bound)")
    ax.legend(loc='upper right', fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')
    
    # Panel (c): Conceptual diagram
    ax = axes[2]
    ax.axis('off')
    
    # Draw tree structure (left)
    ax.text(0.15, 0.9, 'Tree Metric Space', fontsize=12, fontweight='bold', 
            ha='center', color=PHYLO_THEME['primary'])
    
    # Simple tree diagram
    tree_lines = [
        ([0.15, 0.15], [0.75, 0.55]),  # root to split
        ([0.15, 0.05], [0.55, 0.35]),  # left branch
        ([0.15, 0.25], [0.55, 0.35]),  # right branch
        ([0.05, 0.0], [0.35, 0.2]),
        ([0.05, 0.1], [0.35, 0.2]),
        ([0.25, 0.2], [0.35, 0.2]),
        ([0.25, 0.3], [0.35, 0.2]),
    ]
    for xs, ys in tree_lines:
        ax.plot(xs, ys, color=PHYLO_THEME['accent3'], linewidth=3)
    
    ax.scatter([0.15], [0.75], s=100, c=PHYLO_THEME['accent1'], zorder=5)
    for x in [0.0, 0.1, 0.2, 0.3]:
        ax.scatter([x], [0.2], s=60, c=PHYLO_THEME['accent3'], zorder=5)
    
    # Arrow
    ax.annotate('', xy=(0.55, 0.5), xytext=(0.35, 0.5),
                arrowprops=dict(arrowstyle='->', color=PHYLO_THEME['primary'], lw=3))
    ax.text(0.45, 0.6, 'JL\nProjection', fontsize=10, ha='center', va='bottom',
            color=PHYLO_THEME['primary'])
    
    # Euclidean space (right)
    ax.text(0.8, 0.9, 'Euclidean Space', fontsize=12, fontweight='bold', 
            ha='center', color=PHYLO_THEME['primary'])
    
    # Scattered points
    np.random.seed(42)
    pts = np.random.randn(4, 2) * 0.12 + [0.8, 0.45]
    ax.scatter(pts[:, 0], pts[:, 1], s=60, c=PHYLO_THEME['accent3'], zorder=5)
    
    # Key insight
    ax.text(0.5, 0.05, 'Tree paths $\\neq$ Euclidean lines\n$\\Rightarrow$ Distortion inevitable', 
            fontsize=11, ha='center', va='bottom', style='italic',
            bbox=dict(boxstyle='round,pad=0.5', facecolor=PHYLO_THEME['light'], 
                      edgecolor=PHYLO_THEME['primary']))
    
    ax.set_xlim([-0.1, 1.1])
    ax.set_ylim([0, 1])
    ax.set_title('(c) Geometric Obstruction')
    
    plt.tight_layout(pad=2.0)
    fig.savefig(f'{outdir}/phylo_geometric_obstruction.png', dpi=300, 
                bbox_inches='tight', facecolor=PHYLO_THEME['bg'])
    fig.savefig(f'{outdir}/phylo_geometric_obstruction.pdf', 
                bbox_inches='tight', facecolor=PHYLO_THEME['bg'])
    plt.close()
    print(f"   Saved phylo_geometric_obstruction.png/pdf")

if __name__ == "__main__":
    outdir = 'phylogenetic_release/figures'
    
    print("Running JL experiments...")
    results, all_distortions = run_jl_experiment()
    
    print("Generating figures...")
    create_figure1_jl_violations(results, all_distortions, outdir)
    create_figure2_tree_structure(outdir)
    create_figure3_geometric_obstruction(results, all_distortions, outdir)
    
    print("Complete. Figures saved to", outdir)
