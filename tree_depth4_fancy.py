"""
Depth-4 binary tree: topology, branch lengths, distance matrix, ultrametric verification.
"""
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx

np.random.seed(42)

def generate_tree_original(depth):
    tree = nx.Graph()
    n_nodes = 2**(depth + 1) - 1
    for i in range(n_nodes):
        tree.add_node(i)
    for i in range(n_nodes // 2):
        left_child = 2 * i + 1
        right_child = 2 * i + 2
        if left_child < n_nodes:
            tree.add_edge(i, left_child)
        if right_child < n_nodes:
            tree.add_edge(i, right_child)
    for u, v in tree.edges():
        branch_length = np.random.exponential(0.1)
        tree[u][v]['weight'] = branch_length
    return tree

np.random.seed(42)
G = generate_tree_original(4)

def get_depth(node):
    if node == 0:
        return 0
    parent = (node - 1) // 2
    return 1 + get_depth(parent)

node_depths = {n: get_depth(n) for n in G.nodes()}

nodes = list(G.nodes())
n = len(nodes)
D = np.zeros((n, n))
for i, u in enumerate(nodes):
    lengths = dict(nx.single_source_dijkstra_path_length(G, u, weight='weight'))
    for j, v in enumerate(nodes):
        D[i, j] = lengths.get(v, 0)

fig, axes = plt.subplots(2, 2, figsize=(11, 9))
plt.rcParams.update({'font.family': 'serif', 'font.size': 10})

ax = axes[0, 0]
shells = [[] for _ in range(5)]
for node in G.nodes():
    shells[node_depths[node]].append(node)
shells = [s for s in shells if s]
pos = nx.shell_layout(G, nlist=shells)

colors = [node_depths[n] for n in G.nodes()]
nodes_plot = nx.draw_networkx_nodes(G, pos, ax=ax, node_size=60,
                                     node_color=colors, cmap='plasma',
                                     edgecolors='white', linewidths=0.8,
                                     vmin=0, vmax=4)
nx.draw_networkx_edges(G, pos, ax=ax, width=0.6, alpha=0.4, edge_color='#555555')
nx.draw_networkx_nodes(G, pos, nodelist=[0], ax=ax, node_size=120,
                       node_color='#d62728', edgecolors='white', linewidths=2)

cbar = fig.colorbar(nodes_plot, ax=ax, shrink=0.7, pad=0.02)
cbar.set_label('Depth', fontsize=9)
ax.set_title('(a) Phylogenetic structure', fontsize=11, fontweight='bold')
ax.text(0.02, 0.02, 'n=31, leaves=16', transform=ax.transAxes, fontsize=9,
        bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))
ax.axis('off')

ax = axes[0, 1]
weights = [G[u][v]['weight'] for u, v in G.edges()]
ax.hist(weights, bins=20, color='#5ab4ac', alpha=0.8, edgecolor='white',
        linewidth=0.5, density=True)
x = np.linspace(0, max(weights)*1.1, 100)
ax.plot(x, 10 * np.exp(-10 * x), 'r-', linewidth=2, label='Exponential($\\lambda$=10)')
ax.set_xlabel('Branch Length')
ax.set_ylabel('Probability Density')
ax.set_title(f'(b) Branch Length Distribution\nMean={np.mean(weights):.3f}, Std={np.std(weights):.3f}',
             fontsize=11, fontweight='bold')
ax.legend(loc='upper right')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

ax = axes[1, 0]
im = ax.imshow(D, cmap='viridis', aspect='auto')
cbar = fig.colorbar(im, ax=ax, shrink=0.8)
cbar.set_label('Phylogenetic Distance', fontsize=9)
ax.set_xlabel('Node Index')
ax.set_ylabel('Node Index')
ax.set_title(f'(c) Pairwise Distance Matrix\nDiameter={np.max(D):.3f}', fontsize=11, fontweight='bold')

ax = axes[1, 1]
leaves = [n for n in G.nodes() if G.degree(n) == 1]
root_dists = []
for leaf in leaves:
    path = nx.shortest_path(G, 0, leaf)
    dist = sum(G[path[i]][path[i+1]]['weight'] for i in range(len(path)-1))
    root_dists.append(dist)

bp = ax.boxplot([root_dists], positions=[1], widths=0.6, patch_artist=True)
bp['boxes'][0].set_facecolor('#8dd3c7')
bp['boxes'][0].set_alpha(0.7)
bp['medians'][0].set_color('black')

x_jitter = 1 + 0.15 * (np.random.rand(len(root_dists)) - 0.5)
ax.scatter(x_jitter, root_dists, c='#2ca02c', s=30, alpha=0.7,
           edgecolors='white', linewidths=0.5, zorder=5)

ax.axhline(np.mean(root_dists), color='#d62728', linestyle='--', linewidth=1.5,
           label=f'Mean = {np.mean(root_dists):.3f}')
ax.set_ylabel('Distance from Root')
ax.set_title(f'(d) Ultrametric Property Verification\nLeaf Distance Variance={np.var(root_dists):.6f}',
             fontsize=11, fontweight='bold')
ax.set_xticks([1])
ax.set_xticklabels(['All Leaves'])
ax.legend(loc='upper right')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

plt.tight_layout()
fig.savefig('synthetic_trees/figures/tree_depth4_fancy.pdf', bbox_inches='tight')
fig.savefig('synthetic_trees/figures/tree_depth4_fancy.png', dpi=300, bbox_inches='tight')
plt.close()

print("Saved tree_depth4_fancy.pdf/png")
print(f"Stats: n={len(nodes)}, leaves={len(leaves)}, diameter={np.max(D):.3f}, var={np.var(root_dists):.6f}")
