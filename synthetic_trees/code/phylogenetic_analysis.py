import numpy as np
import networkx as nx
from scipy.spatial.distance import pdist, squareform
from scipy.stats import pearsonr, spearmanr
import pandas as pd
from typing import List, Dict, Tuple, Optional
import warnings

class PhylogeneticAnalyzer:
    """
    Comprehensive phylogenetic analysis toolkit for Johnson-Lindenstrauss lemma research.
    
    This class provides methods for analyzing phylogenetic tree structures, computing
    tree-based distance metrics, and evaluating the preservation of evolutionary
    relationships under various embedding techniques.
    
    Mathematical Foundation:
    - Tree distances based on path lengths in phylogenetic topology
    - Ultrametric property: all leaves equidistant from root (molecular clock)
    - Hierarchical structure preservation metrics
    """
    
    def __init__(self):
        self.distance_matrices = {}
        self.tree_statistics = {}
        
    def compute_tree_distances(self, tree: nx.Graph) -> np.ndarray:
        """
        Compute pairwise distances in phylogenetic tree using tree path lengths.
        
        For phylogenetic trees, distance between nodes u and v is:
        d_T(u,v) = |path(u, LCA(u,v))| + |path(v, LCA(u,v))|
        
        where LCA(u,v) is the Lowest Common Ancestor.
        
        Args:
            tree: NetworkX graph representing phylogenetic tree
            
        Returns:
            Symmetric distance matrix of shape (n_nodes, n_nodes)
        """
        # Get all nodes (both internal and leaves)
        nodes = list(tree.nodes())
        n_nodes = len(nodes)
        
        # Compute shortest path distances
        distances = np.zeros((n_nodes, n_nodes))
        
        # Use NetworkX shortest path for tree distances
        path_lengths = dict(nx.all_pairs_shortest_path_length(tree))
        
        for i, node_i in enumerate(nodes):
            for j, node_j in enumerate(nodes):
                distances[i, j] = path_lengths[node_i][node_j]
        
        return distances
    
    def analyze_tree_hyperbolicity(self, tree: nx.Graph) -> Dict[str, float]:
        """
        Measure how "hyperbolic" a tree structure is using geometric properties.
        
        Hyperbolic trees should have:
        1. Low Gromov hyperbolicity (δ-hyperbolicity)
        2. Exponential growth in node count by level
        3. High clustering coefficient at each level
        
        Args:
            tree: NetworkX graph representing phylogenetic tree
            
        Returns:
            Dictionary of hyperbolicity metrics
        """
        metrics = {}
        
        # Compute Gromov hyperbolicity (simplified approximation)
        # True δ-hyperbolicity requires four-point condition checking
        try:
            # For trees, hyperbolicity should be close to 0
            distances = self.compute_tree_distances(tree)
            
            # Sample quadruples of points and compute four-point condition
            nodes = list(tree.nodes())
            if len(nodes) >= 4:
                delta_samples = []
                
                # Sample 100 random quadruples
                for _ in range(min(100, len(nodes)//4)):
                    quad = np.random.choice(nodes, 4, replace=False)
                    quad_indices = [nodes.index(q) for q in quad]
                    
                    # Four-point condition: δ = max(d12+d34, d13+d24) - d14+d23
                    d12 = distances[quad_indices[0], quad_indices[1]]
                    d13 = distances[quad_indices[0], quad_indices[2]]
                    d14 = distances[quad_indices[0], quad_indices[3]]
                    d23 = distances[quad_indices[1], quad_indices[2]]
                    d24 = distances[quad_indices[1], quad_indices[3]]
                    d34 = distances[quad_indices[2], quad_indices[3]]
                    
                    delta = 0.5 * (max(d12+d34, d13+d24) - (d14+d23))
                    delta_samples.append(delta)
                
                metrics['gromov_hyperbolicity'] = np.mean(delta_samples)
                metrics['hyperbolicity_std'] = np.std(delta_samples)
            else:
                metrics['gromov_hyperbolicity'] = 0.0
                metrics['hyperbolicity_std'] = 0.0
            
        except Exception as e:
            warnings.warn(f"Hyperbolicity computation failed: {e}")
            metrics['gromov_hyperbolicity'] = np.nan
            metrics['hyperbolicity_std'] = np.nan
        
        # Tree structural properties
        metrics['average_clustering'] = nx.average_clustering(tree)
        metrics['diameter'] = nx.diameter(tree) if nx.is_connected(tree) else np.inf
        metrics['radius'] = nx.radius(tree) if nx.is_connected(tree) else np.inf
        
        # Degree distribution (should be low for trees)
        degrees = [d for n, d in tree.degree()]
        metrics['max_degree'] = max(degrees)
        metrics['avg_degree'] = np.mean(degrees)
        
        return metrics
    
    def stratify_distances_by_depth(self, tree: nx.Graph, root_node: Optional[int] = None) -> Dict[str, np.ndarray]:
        """
        Stratify pairwise distances by the tree levels they span.
        
        This analysis reveals which types of evolutionary relationships
        (same-level vs cross-level) are most vulnerable to dimensionality reduction.
        
        Categories:
        - Same-level: Both nodes at same distance from root (siblings/cousins)
        - Cross-level-1: Nodes differ by 1 level (parent-child)
        - Cross-level-2: Nodes differ by 2 levels (grandparent-grandchild)
        - etc.
        
        Args:
            tree: NetworkX graph representing phylogenetic tree
            root_node: Root node ID (auto-detected if None)
            
        Returns:
            Dictionary mapping relationship types to distance arrays
        """
        if root_node is None:
            # Find root as node with highest betweenness centrality
            centrality = nx.betweenness_centrality(tree)
            root_node = max(centrality, key=centrality.get)
        
        # Compute distances from root to all nodes
        root_distances = nx.single_source_shortest_path_length(tree, root_node)
        
        # Get all nodes and their levels
        nodes = list(tree.nodes())
        levels = [root_distances[node] for node in nodes]
        
        # Compute tree distances
        tree_distances = self.compute_tree_distances(tree)
        
        # Stratify by level relationships
        stratified_distances = {
            'same_level': [],
            'cross_level_1': [],
            'cross_level_2': [],
            'cross_level_3+': []
        }
        
        for i in range(len(nodes)):
            for j in range(i+1, len(nodes)):
                level_diff = abs(levels[i] - levels[j])
                distance = tree_distances[i, j]
                
                if level_diff == 0:
                    stratified_distances['same_level'].append(distance)
                elif level_diff == 1:
                    stratified_distances['cross_level_1'].append(distance)
                elif level_diff == 2:
                    stratified_distances['cross_level_2'].append(distance)
                else:
                    stratified_distances['cross_level_3+'].append(distance)
        
        # Convert to numpy arrays
        for key in stratified_distances:
            stratified_distances[key] = np.array(stratified_distances[key]) if stratified_distances[key] else np.array([])
        
        return stratified_distances
    
    def evaluate_distance_preservation(self, original_distances: np.ndarray, 
                                     embedded_distances: np.ndarray) -> Dict[str, float]:
        """
        Comprehensive evaluation of how well an embedding preserves tree distances.
        
        Metrics computed:
        1. Pearson correlation (linear relationship preservation)
        2. Spearman correlation (rank-order preservation) 
        3. Maximum distortion (worst-case distance change)
        4. Mean absolute relative error (MARE)
        5. Procrustes analysis (geometric relationship preservation)
        
        Args:
            original_distances: Tree-based distance matrix
            embedded_distances: Euclidean distances in embedding space
            
        Returns:
            Dictionary of preservation metrics
        """
        # Flatten distance matrices (excluding diagonal)
        n = original_distances.shape[0]
        mask = np.triu(np.ones((n, n)), k=1).astype(bool)
        
        orig_flat = original_distances[mask]
        embed_flat = embedded_distances[mask]
        
        # Remove zero distances to avoid division issues
        nonzero_mask = orig_flat > 0
        orig_nonzero = orig_flat[nonzero_mask]
        embed_nonzero = embed_flat[nonzero_mask]
        
        metrics = {}
        
        try:
            # Correlation measures
            metrics['pearson_r'], metrics['pearson_p'] = pearsonr(orig_nonzero, embed_nonzero)
            metrics['spearman_r'], metrics['spearman_p'] = spearmanr(orig_nonzero, embed_nonzero)
            
            # Distortion measures
            distortion_ratios = embed_nonzero / orig_nonzero
            metrics['max_distortion'] = np.max(distortion_ratios)
            metrics['min_compression'] = np.min(distortion_ratios)
            metrics['mean_distortion'] = np.mean(distortion_ratios)
            metrics['std_distortion'] = np.std(distortion_ratios)
            
            # Mean Absolute Relative Error
            metrics['mare'] = np.mean(np.abs(embed_nonzero - orig_nonzero) / orig_nonzero)
            
            # Root Mean Square Error (normalized)
            metrics['rmse_normalized'] = np.sqrt(np.mean(((embed_nonzero - orig_nonzero) / orig_nonzero)**2))
            
        except Exception as e:
            warnings.warn(f"Distance preservation evaluation failed: {e}")
            for key in ['pearson_r', 'pearson_p', 'spearman_r', 'spearman_p', 
                       'max_distortion', 'min_compression', 'mean_distortion', 
                       'std_distortion', 'mare', 'rmse_normalized']:
                metrics[key] = np.nan
        
        return metrics
    
    def analyze_ancestor_retrieval(self, tree: nx.Graph, embedding: np.ndarray, 
                                 k_neighbors: int = 5) -> Dict[str, float]:
        """
        Test whether embeddings preserve ancestral relationships.
        
        For each leaf node, we check if its k nearest neighbors in the embedding
        include its actual ancestors in the phylogenetic tree. This measures
        whether the embedding preserves meaningful biological relationships.
        
        Args:
            tree: NetworkX graph representing phylogenetic tree  
            embedding: Node embeddings of shape (n_nodes, embedding_dim)
            k_neighbors: Number of nearest neighbors to check
            
        Returns:
            Dictionary with retrieval performance metrics
        """
        from sklearn.metrics import roc_auc_score
        from scipy.spatial.distance import cdist
        
        nodes = list(tree.nodes())
        
        # Find leaf nodes (degree 1)
        leaf_nodes = [n for n in nodes if tree.degree(n) == 1]
        
        if len(leaf_nodes) < 2:
            return {'retrieval_auc': np.nan, 'precision_at_k': np.nan}
        
        # Compute embedding distances
        embed_distances = cdist(embedding, embedding, metric='euclidean')
        
        retrieval_scores = []
        precision_scores = []
        
        for leaf_idx, leaf_node in enumerate(leaf_nodes):
            try:
                # Find true ancestors in tree
                ancestors = set()
                current = leaf_node
                
                # Walk up the tree to collect all ancestors
                for neighbor in tree.neighbors(current):
                    # Simple heuristic: ancestor has higher degree (more central)
                    if tree.degree[neighbor] > tree.degree[current]:
                        ancestors.add(neighbor)
                        
                        # Continue up the tree
                        visited = {current, neighbor}
                        queue = [neighbor]
                        
                        while queue:
                            node = queue.pop(0)
                            for next_neighbor in tree.neighbors(node):
                                if next_neighbor not in visited:
                                    if tree.degree[next_neighbor] >= tree.degree[node]:
                                        ancestors.add(next_neighbor)
                                        queue.append(next_neighbor)
                                    visited.add(next_neighbor)
                
                if len(ancestors) == 0:
                    continue
                
                # Find k nearest neighbors in embedding
                leaf_embed_idx = nodes.index(leaf_node)
                distances_to_leaf = embed_distances[leaf_embed_idx]
                
                # Get indices of k nearest neighbors (excluding self)
                nearest_indices = np.argsort(distances_to_leaf)[1:k_neighbors+1]
                nearest_nodes = [nodes[idx] for idx in nearest_indices]
                
                # Compute precision: fraction of k neighbors that are true ancestors
                true_ancestors_found = len(set(nearest_nodes) & ancestors)
                precision = true_ancestors_found / min(k_neighbors, len(ancestors))
                precision_scores.append(precision)
                
                # For AUC: create binary labels for all nodes
                y_true = np.array([1 if nodes[i] in ancestors else 0 for i in range(len(nodes))])
                y_scores = -distances_to_leaf  # Negative distance = higher score
                
                if np.sum(y_true) > 0 and np.sum(y_true) < len(y_true):
                    auc = roc_auc_score(y_true, y_scores)
                    retrieval_scores.append(auc)
                    
            except Exception as e:
                warnings.warn(f"Ancestor retrieval failed for leaf {leaf_node}: {e}")
                continue
        
        return {
            'retrieval_auc': np.mean(retrieval_scores) if retrieval_scores else np.nan,
            'precision_at_k': np.mean(precision_scores) if precision_scores else np.nan,
            'n_leaves_tested': len(precision_scores)
        }
    
    def compute_tree_statistics(self, tree: nx.Graph) -> Dict[str, float]:
        """
        Comprehensive statistical characterization of phylogenetic tree structure.
        
        Args:
            tree: NetworkX graph representing phylogenetic tree
            
        Returns:
            Dictionary of tree statistics
        """
        stats = {}
        
        # Basic topology
        stats['n_nodes'] = tree.number_of_nodes()
        stats['n_edges'] = tree.number_of_edges()
        stats['is_tree'] = nx.is_tree(tree)
        stats['is_connected'] = nx.is_connected(tree)
        
        # Tree-specific metrics
        if nx.is_tree(tree) and nx.is_connected(tree):
            stats['diameter'] = nx.diameter(tree)
            stats['radius'] = nx.radius(tree)
            stats['center_size'] = len(nx.center(tree))
            
            # Degree distribution
            degrees = [d for n, d in tree.degree()]
            stats['max_degree'] = max(degrees)
            stats['min_degree'] = min(degrees)
            stats['avg_degree'] = np.mean(degrees)
            stats['degree_variance'] = np.var(degrees)
            
            # Structural balance
            stats['n_leaves'] = sum(1 for d in degrees if d == 1)
            stats['n_internal'] = stats['n_nodes'] - stats['n_leaves']
            stats['leaf_ratio'] = stats['n_leaves'] / stats['n_nodes']
            
        else:
            # Fill with NaN for non-tree structures
            for key in ['diameter', 'radius', 'center_size', 'max_degree', 
                       'min_degree', 'avg_degree', 'degree_variance', 
                       'n_leaves', 'n_internal', 'leaf_ratio']:
                stats[key] = np.nan
        
        # Add hyperbolicity metrics
        hyperbolicity_metrics = self.analyze_tree_hyperbolicity(tree)
        stats.update(hyperbolicity_metrics)
        
        # Ensure all values are floats for consistency
        return {k: float(v) if isinstance(v, (int, np.integer, np.floating)) else v for k, v in stats.items()}
