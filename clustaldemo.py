#!/usr/bin/env python3
"""
PDB Clustering Script using MDAnalysis and DBSCAN

This script:
1. Accepts a list of directories containing PDB files
2. Uses MDAnalysis to cluster PDB files with DBSCAN
3. Generates distance maps and DBSCAN plots
"""

import MDAnalysis as mda
from MDAnalysis.analysis import align, rms
import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt
import seaborn as sns
import argparse
import os
import glob
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')


class PDBClusterer:
    """Class to handle PDB file clustering using DBSCAN"""
    
    def __init__(self, pdb_files, selection='protein and name CA', align_selection=None):
        """
        Initialize the PDB clusterer
        
        Parameters:
        -----------
        pdb_files : list
            List of paths to PDB files
        selection : str
            MDAnalysis selection string for RMSD calculation (default: 'protein and name CA')
        align_selection : str
            MDAnalysis selection string for alignment (default: same as selection)
        """
        self.pdb_files = sorted(pdb_files)
        self.selection = selection
        self.align_selection = align_selection or selection
        self.n_structures = len(pdb_files)
        self.distance_matrix = None
        self.labels = None
        self.universes = []
        
        print(f"Found {self.n_structures} PDB files")
        
    def load_structures(self):
        """Load all PDB structures"""
        print("Loading structures...")
        self.universes = []
        
        for pdb_file in self.pdb_files:
            try:
                u = mda.Universe(pdb_file)
                self.universes.append(u)
            except Exception as e:
                print(f"Warning: Could not load {pdb_file}: {e}")
        
        print(f"Successfully loaded {len(self.universes)} structures")
        
    def compute_distance_matrix(self, reference_idx=0, align_structures=True):
        """
        Compute pairwise RMSD distance matrix
        
        Parameters:
        -----------
        reference_idx : int
            Index of reference structure for alignment (default: 0)
        align_structures : bool
            Whether to align structures before RMSD calculation (default: True)
            Set to False for docking results where you want to measure actual positional differences
        """
        print("Computing pairwise RMSD distance matrix...")
        
        if not self.universes:
            self.load_structures()
        
        n = len(self.universes)
        self.distance_matrix = np.zeros((n, n))
        
        # Optionally align all structures to reference
        if align_structures:
            print("Aligning structures to reference...")
            reference = self.universes[reference_idx]
            for i, u in enumerate(self.universes):
                if i != reference_idx:
                    align.alignto(u, reference, select=self.align_selection)
        else:
            print("Skipping alignment - computing RMSD on original coordinates")
        
        # Compute pairwise RMSD
        for i in range(n):
            for j in range(i+1, n):
                # Get atom positions for selected atoms
                pos_i = self.universes[i].select_atoms(self.selection).positions
                pos_j = self.universes[j].select_atoms(self.selection).positions
                
                # Calculate RMSD
                rmsd = rms.rmsd(pos_i, pos_j, superposition=False)
                self.distance_matrix[i, j] = rmsd
                self.distance_matrix[j, i] = rmsd
        
        print(f"Distance matrix shape: {self.distance_matrix.shape}")
        print(f"RMSD range: {self.distance_matrix[self.distance_matrix > 0].min():.2f} - {self.distance_matrix.max():.2f} Å")
        
        return self.distance_matrix
    
    def cluster_dbscan(self, eps=2.0, min_samples=2):
        """
        Perform DBSCAN clustering
        
        Parameters:
        -----------
        eps : float
            Maximum distance between two samples for them to be in same neighborhood
        min_samples : int
            Minimum number of samples in a neighborhood for a point to be core point
        """
        print(f"\nPerforming DBSCAN clustering (eps={eps}, min_samples={min_samples})...")
        
        if self.distance_matrix is None:
            self.compute_distance_matrix()
        
        # DBSCAN clustering using precomputed distance matrix
        dbscan = DBSCAN(eps=eps, min_samples=min_samples, metric='precomputed')
        self.labels = dbscan.fit_predict(self.distance_matrix)
        
        # Get clustering statistics
        n_clusters = len(set(self.labels)) - (1 if -1 in self.labels else 0)
        n_noise = list(self.labels).count(-1)
        
        print(f"Number of clusters: {n_clusters}")
        print(f"Number of noise points: {n_noise}")
        
        # Print cluster sizes
        unique_labels = set(self.labels)
        for label in sorted(unique_labels):
            if label == -1:
                continue
            cluster_size = list(self.labels).count(label)
            print(f"  Cluster {label}: {cluster_size} structures")
        
        # Calculate silhouette score if we have clusters
        if n_clusters > 1 and n_noise < len(self.labels):
            # Only calculate for non-noise points
            mask = self.labels != -1
            if mask.sum() > 1:
                score = silhouette_score(self.distance_matrix[mask][:, mask], 
                                        self.labels[mask], metric='precomputed')
                print(f"Silhouette score: {score:.3f}")
        
        return self.labels
    
    def plot_distance_matrix(self, output_file='distance_matrix.png', figsize=(10, 8)):
        """Plot the distance matrix as a heatmap"""
        print(f"\nGenerating distance matrix plot...")
        
        fig, ax = plt.subplots(figsize=figsize)
        
        im = ax.imshow(self.distance_matrix, cmap='viridis', aspect='auto')
        
        ax.set_xlabel('Structure Index')
        ax.set_ylabel('Structure Index')
        ax.set_title('Pairwise RMSD Distance Matrix')
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('RMSD (Å)', rotation=270, labelpad=20)
        
        plt.tight_layout()
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"Saved distance matrix plot to {output_file}")
        plt.close()
    
    def plot_distance_heatmap_with_clusters(self, output_file='distance_matrix_clustered.png', 
                                           figsize=(12, 10)):
        """Plot distance matrix with cluster annotations"""
        print(f"\nGenerating clustered distance matrix plot...")
        
        if self.labels is None:
            print("Warning: No clustering performed yet. Run cluster_dbscan() first.")
            return
        
        # Sort structures by cluster label
        sorted_indices = np.argsort(self.labels)
        sorted_matrix = self.distance_matrix[sorted_indices][:, sorted_indices]
        sorted_labels = self.labels[sorted_indices]
        
        fig, ax = plt.subplots(figsize=figsize)
        
        # Plot heatmap
        im = ax.imshow(sorted_matrix, cmap='viridis', aspect='auto')
        
        # Add cluster boundaries
        cluster_changes = np.where(np.diff(sorted_labels) != 0)[0] + 0.5
        for change in cluster_changes:
            ax.axhline(change, color='red', linewidth=2, linestyle='--')
            ax.axvline(change, color='red', linewidth=2, linestyle='--')
        
        ax.set_xlabel('Structure Index (sorted by cluster)')
        ax.set_ylabel('Structure Index (sorted by cluster)')
        ax.set_title('Pairwise RMSD Distance Matrix (Sorted by Cluster)')
        
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('RMSD (Å)', rotation=270, labelpad=20)
        
        plt.tight_layout()
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"Saved clustered distance matrix plot to {output_file}")
        plt.close()
    
    def plot_clusters(self, output_file='dbscan_clusters.png', figsize=(12, 6)):
        """Plot cluster assignments"""
        print(f"\nGenerating cluster assignment plot...")
        
        if self.labels is None:
            print("Warning: No clustering performed yet. Run cluster_dbscan() first.")
            return
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
        
        # Plot 1: Cluster assignment for each structure
        colors = plt.cm.tab10(np.linspace(0, 1, len(set(self.labels))))
        color_map = {label: colors[i] for i, label in enumerate(sorted(set(self.labels)))}
        
        bar_colors = [color_map[label] for label in self.labels]
        ax1.bar(range(len(self.labels)), [1]*len(self.labels), color=bar_colors, width=1.0)
        ax1.set_xlabel('Structure Index')
        ax1.set_ylabel('Cluster')
        ax1.set_title('DBSCAN Cluster Assignments')
        ax1.set_ylim(0, 1.5)
        
        # Create legend
        legend_elements = [plt.Rectangle((0, 0), 1, 1, fc=color_map[label], 
                                        label=f'Cluster {label}' if label != -1 else 'Noise')
                          for label in sorted(set(self.labels))]
        ax1.legend(handles=legend_elements, loc='upper right')
        
        # Plot 2: Cluster size distribution
        unique_labels, counts = np.unique(self.labels, return_counts=True)
        
        colors_bar = [color_map[label] for label in unique_labels]
        labels_str = ['Noise' if label == -1 else f'C{label}' for label in unique_labels]
        
        ax2.bar(labels_str, counts, color=colors_bar)
        ax2.set_xlabel('Cluster')
        ax2.set_ylabel('Number of Structures')
        ax2.set_title('Cluster Size Distribution')
        ax2.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"Saved cluster plot to {output_file}")
        plt.close()
    
    def plot_dendrogram_style(self, output_file='cluster_dendrogram_style.png', 
                             figsize=(14, 6)):
        """Plot a dendrogram-style visualization of clusters"""
        print(f"\nGenerating dendrogram-style plot...")
        
        if self.labels is None:
            print("Warning: No clustering performed yet. Run cluster_dbscan() first.")
            return
        
        from scipy.cluster.hierarchy import dendrogram, linkage
        
        # Perform hierarchical clustering for dendrogram
        linkage_matrix = linkage(self.distance_matrix, method='average')
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
        
        # Plot dendrogram
        dendrogram(linkage_matrix, ax=ax1, no_labels=True)
        ax1.set_xlabel('Structure Index')
        ax1.set_ylabel('Distance (RMSD)')
        ax1.set_title('Hierarchical Clustering Dendrogram')
        
        # Plot DBSCAN cluster membership vs RMSD to centroid
        cluster_rmsd = []
        cluster_ids = []
        
        for label in sorted(set(self.labels)):
            if label == -1:
                continue
            cluster_mask = self.labels == label
            cluster_distances = self.distance_matrix[cluster_mask][:, cluster_mask]
            
            if cluster_distances.size > 0:
                # Calculate mean distance to cluster members
                mean_distances = cluster_distances.mean(axis=1)
                cluster_rmsd.extend(mean_distances)
                cluster_ids.extend([label] * len(mean_distances))
        
        if cluster_rmsd:
            ax2.scatter(cluster_ids, cluster_rmsd, alpha=0.6)
            ax2.set_xlabel('Cluster ID')
            ax2.set_ylabel('Mean RMSD to Cluster Members (Å)')
            ax2.set_title('Intra-cluster RMSD Distribution')
        
        plt.tight_layout()
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"Saved dendrogram-style plot to {output_file}")
        plt.close()
    
    def plot_dbscan_scatter(self, output_file='dbscan_scatter.png', figsize=(16, 12)):
        """Plot DBSCAN clustering results with multiple dimensionality reduction methods and RMSD distribution"""
        print(f"\nGenerating DBSCAN scatter plots...")
        
        if self.labels is None:
            print("Warning: No clustering performed yet. Run cluster_dbscan() first.")
            return
        
        from sklearn.manifold import MDS, TSNE
        from sklearn.decomposition import PCA
        
        # Try to import UMAP, fall back gracefully if not available
        try:
            from umap import UMAP
            has_umap = True
        except ImportError:
            has_umap = False
            print("  Note: UMAP not available. Install with: pip install umap-learn")
        
        # Adjust grid based on UMAP availability
        n_rows = 4 if has_umap else 3
        fig = plt.figure(figsize=figsize)
        gs = fig.add_gridspec(n_rows, 2, hspace=0.3, wspace=0.3)
        
        # Color map for clusters
        unique_labels = sorted(set(self.labels))
        colors = plt.cm.tab10(np.linspace(0, 1, max(10, len(unique_labels))))
        color_map = {label: colors[i % len(colors)] for i, label in enumerate(unique_labels)}
        
        # Plot 1: MDS 2D projection
        ax1 = fig.add_subplot(gs[0, 0])
        print("  Computing MDS projection...")
        mds = MDS(n_components=2, dissimilarity='precomputed', random_state=42)
        coords_2d = mds.fit_transform(self.distance_matrix)
        
        for label in unique_labels:
            mask = self.labels == label
            if label == -1:
                ax1.scatter(coords_2d[mask, 0], coords_2d[mask, 1], 
                           c='lightgray', marker='o', s=50, alpha=0.5, 
                           edgecolors='black', linewidths=0.5, label='Noise')
            else:
                ax1.scatter(coords_2d[mask, 0], coords_2d[mask, 1], 
                           c=[color_map[label]], s=100, alpha=0.7, 
                           edgecolors='black', linewidths=0.5, label=f'Cluster {label}')
        
        ax1.set_xlabel('MDS Dimension 1', fontsize=10)
        ax1.set_ylabel('MDS Dimension 2', fontsize=10)
        ax1.set_title('MDS 2D Projection', fontsize=12, fontweight='bold')
        ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: t-SNE 2D projection
        ax2 = fig.add_subplot(gs[0, 1])
        print("  Computing t-SNE projection...")
        tsne = TSNE(n_components=2, metric='precomputed', init='random', random_state=42, perplexity=min(30, len(self.pdb_files)-1))
        coords_tsne = tsne.fit_transform(self.distance_matrix)
        
        for label in unique_labels:
            mask = self.labels == label
            if label == -1:
                ax2.scatter(coords_tsne[mask, 0], coords_tsne[mask, 1], 
                           c='lightgray', marker='o', s=50, alpha=0.5,
                           edgecolors='black', linewidths=0.5, label='Noise')
            else:
                ax2.scatter(coords_tsne[mask, 0], coords_tsne[mask, 1], 
                           c=[color_map[label]], s=100, alpha=0.7,
                           edgecolors='black', linewidths=0.5, label=f'Cluster {label}')
        
        ax2.set_xlabel('t-SNE Dimension 1', fontsize=10)
        ax2.set_ylabel('t-SNE Dimension 2', fontsize=10)
        ax2.set_title('t-SNE 2D Projection', fontsize=12, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: PCA 2D projection
        row_idx = 1
        ax3 = fig.add_subplot(gs[row_idx, 0])
        print("  Computing PCA projection...")
        pca = PCA(n_components=2)
        coords_pca = pca.fit_transform(self.distance_matrix)
        
        for label in unique_labels:
            mask = self.labels == label
            if label == -1:
                ax3.scatter(coords_pca[mask, 0], coords_pca[mask, 1], 
                           c='lightgray', marker='o', s=50, alpha=0.5,
                           edgecolors='black', linewidths=0.5, label='Noise')
            else:
                ax3.scatter(coords_pca[mask, 0], coords_pca[mask, 1], 
                           c=[color_map[label]], s=100, alpha=0.7,
                           edgecolors='black', linewidths=0.5, label=f'Cluster {label}')
        
        ax3.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)', fontsize=10)
        ax3.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)', fontsize=10)
        ax3.set_title('PCA 2D Projection', fontsize=12, fontweight='bold')
        ax3.grid(True, alpha=0.3)
        
        # Plot 4: UMAP if available
        if has_umap:
            ax4 = fig.add_subplot(gs[row_idx, 1])
            print("  Computing UMAP projection...")
            umap = UMAP(n_components=2, metric='precomputed', random_state=42, n_neighbors=min(15, len(self.pdb_files)-1))
            coords_umap = umap.fit_transform(self.distance_matrix)
            
            for label in unique_labels:
                mask = self.labels == label
                if label == -1:
                    ax4.scatter(coords_umap[mask, 0], coords_umap[mask, 1], 
                               c='lightgray', marker='o', s=50, alpha=0.5,
                               edgecolors='black', linewidths=0.5, label='Noise')
                else:
                    ax4.scatter(coords_umap[mask, 0], coords_umap[mask, 1], 
                               c=[color_map[label]], s=100, alpha=0.7,
                               edgecolors='black', linewidths=0.5, label=f'Cluster {label}')
            
            ax4.set_xlabel('UMAP Dimension 1', fontsize=10)
            ax4.set_ylabel('UMAP Dimension 2', fontsize=10)
            ax4.set_title('UMAP 2D Projection', fontsize=12, fontweight='bold')
            ax4.grid(True, alpha=0.3)
            row_idx += 1
        
        # Plot 5: RMSD distribution histogram
        ax5 = fig.add_subplot(gs[row_idx, :])
        rmsd_values = self.distance_matrix[np.triu_indices_from(self.distance_matrix, k=1)]
        
        ax5.hist(rmsd_values, bins=50, alpha=0.7, edgecolor='black', color='steelblue')
        ax5.axvline(rmsd_values.mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {rmsd_values.mean():.2f} Å')
        ax5.axvline(np.median(rmsd_values), color='green', linestyle='--', linewidth=2, label=f'Median: {np.median(rmsd_values):.2f} Å')
        ax5.set_xlabel('RMSD (Å)', fontsize=10)
        ax5.set_ylabel('Frequency', fontsize=10)
        ax5.set_title('Pairwise RMSD Distribution', fontsize=12, fontweight='bold')
        ax5.legend(fontsize=10)
        ax5.grid(True, alpha=0.3, axis='y')
        row_idx += 1
        
        # Plot 4: RMSD vs Structure Index
        ax_rmsd = fig.add_subplot(gs[row_idx, 0])
        # Calculate mean RMSD for each structure
        mean_rmsd_per_structure = self.distance_matrix.mean(axis=1)
        
        for label in unique_labels:
            mask = self.labels == label
            indices = np.where(mask)[0]
            if label == -1:
                ax_rmsd.scatter(indices, mean_rmsd_per_structure[mask], 
                           c='lightgray', marker='o', s=50, alpha=0.5,
                           edgecolors='black', linewidths=0.5, label='Noise')
            else:
                ax_rmsd.scatter(indices, mean_rmsd_per_structure[mask], 
                           c=[color_map[label]], s=50, alpha=0.7,
                           edgecolors='black', linewidths=0.5, label=f'Cluster {label}')
        
        ax_rmsd.set_xlabel('Structure Index', fontsize=10)
        ax_rmsd.set_ylabel('Mean RMSD to All Structures (Å)', fontsize=10)
        ax_rmsd.set_title('Mean RMSD per Structure', fontsize=12, fontweight='bold')
        ax_rmsd.legend(fontsize=8)
        ax_rmsd.grid(True, alpha=0.3)
        
        # Plot 5: Cluster statistics
        ax_stats = fig.add_subplot(gs[row_idx, 1])
        
        cluster_stats = []
        for label in sorted(unique_labels):
            if label == -1:
                continue
            mask = self.labels == label
            cluster_distances = self.distance_matrix[mask][:, mask]
            
            if cluster_distances.size > 0:
                intra_rmsd = cluster_distances[np.triu_indices_from(cluster_distances, k=1)]
                if len(intra_rmsd) > 0:
                    cluster_stats.append({
                        'label': label,
                        'size': mask.sum(),
                        'mean_rmsd': intra_rmsd.mean(),
                        'std_rmsd': intra_rmsd.std()
                    })
        
        if cluster_stats:
            labels_plot = [f"C{s['label']}" for s in cluster_stats]
            means = [s['mean_rmsd'] for s in cluster_stats]
            stds = [s['std_rmsd'] for s in cluster_stats]
            
            x_pos = np.arange(len(labels_plot))
            ax_stats.bar(x_pos, means, yerr=stds, capsize=5, alpha=0.7, 
                   color=[color_map[s['label']] for s in cluster_stats])
            ax_stats.set_xticks(x_pos)
            ax_stats.set_xticklabels(labels_plot, fontsize=8)
            ax_stats.set_ylabel('Intra-cluster RMSD (Å)', fontsize=10)
            ax_stats.set_title('Mean Intra-cluster RMSD', fontsize=12, fontweight='bold')
            ax_stats.grid(True, alpha=0.3, axis='y')
            
            # Add size annotations
            for i, s in enumerate(cluster_stats):
                ax_stats.text(i, means[i] + stds[i], f"n={s['size']}", 
                        ha='center', va='bottom', fontsize=7)
        
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"Saved DBSCAN scatter plots to {output_file}")
        plt.close()
    
    def save_cluster_info(self, output_file='cluster_info.txt'):
        """Save clustering information to a text file"""
        print(f"\nSaving cluster information to {output_file}...")
        
        with open(output_file, 'w') as f:
            f.write("DBSCAN Clustering Results\n")
            f.write("=" * 50 + "\n\n")
            
            f.write(f"Total structures: {len(self.pdb_files)}\n")
            f.write(f"Selection: {self.selection}\n\n")
            
            if self.labels is not None:
                n_clusters = len(set(self.labels)) - (1 if -1 in self.labels else 0)
                n_noise = list(self.labels).count(-1)
                
                f.write(f"Number of clusters: {n_clusters}\n")
                f.write(f"Number of noise points: {n_noise}\n\n")
                
                # Write cluster assignments with model numbers
                f.write("Cluster Assignments:\n")
                f.write("-" * 50 + "\n")
                
                for label in sorted(set(self.labels)):
                    cluster_mask = self.labels == label
                    cluster_indices = [i for i in range(len(self.pdb_files)) if cluster_mask[i]]
                    cluster_files = [self.pdb_files[i] for i in cluster_indices]
                    
                    # Extract model numbers from filenames
                    import re
                    model_numbers = []
                    for f_path in cluster_files:
                        fname = os.path.basename(f_path)
                        match = re.search(r'model[_-]?(\d+)', fname, re.IGNORECASE)
                        if match:
                            model_numbers.append(int(match.group(1)))
                    
                    if label == -1:
                        f.write(f"\nNoise ({len(cluster_files)} structures):\n")
                    else:
                        f.write(f"\nCluster {label} ({len(cluster_files)} structures):\n")
                    
                    # Write model numbers on one line for easy copying
                    if model_numbers:
                        f.write(f"  Model numbers: {', '.join(map(str, sorted(model_numbers)))}\n")
                    
                    # Write full paths
                    f.write(f"  Files:\n")
                    for file in cluster_files:
                        f.write(f"    {file}\n")
        
        print(f"Cluster information saved to {output_file}")
    
    def save_representative_structures(self, output_dir='representatives'):
        """
        Save representative structures (cluster centroids) for each cluster
        
        For each cluster, finds the structure closest to the cluster centroid
        and copies it to the output directory
        """
        if self.labels is None:
            print("Warning: No clustering performed yet.")
            return
        
        print(f"\nSaving representative structures to {output_dir}/...")
        os.makedirs(output_dir, exist_ok=True)
        
        import shutil
        
        for label in sorted(set(self.labels)):
            if label == -1:
                continue  # Skip noise
            
            cluster_mask = self.labels == label
            cluster_indices = np.where(cluster_mask)[0]
            
            # Get distances within cluster
            cluster_distances = self.distance_matrix[cluster_mask][:, cluster_mask]
            
            # Find centroid (structure with minimum average distance to others)
            mean_distances = cluster_distances.mean(axis=1)
            centroid_idx_in_cluster = mean_distances.argmin()
            centroid_idx = cluster_indices[centroid_idx_in_cluster]
            
            # Copy representative file
            src_file = self.pdb_files[centroid_idx]
            dst_file = os.path.join(output_dir, f'cluster_{label}_representative.pdb')
            shutil.copy2(src_file, dst_file)
            
            print(f"  Cluster {label}: {os.path.basename(src_file)} "
                  f"(avg RMSD: {mean_distances[centroid_idx_in_cluster]:.2f} Å)")
        
        print(f"Representative structures saved to {output_dir}/")
    
    def save_cluster_multimodel_pdb(self, output_dir='cluster_models'):
        """
        Create multi-model PDB files for each cluster with full complexes
        Each cluster gets a PDB file with all structures as different MODELs
        Includes the entire complex (receptor + ligand) for visualization
        """
        if self.labels is None:
            print("Warning: No clustering performed yet.")
            return
        
        print(f"\nCreating multi-model PDB files for each cluster in {output_dir}/...")
        os.makedirs(output_dir, exist_ok=True)
        
        import re
        
        for label in sorted(set(self.labels)):
            if label == -1:
                # Optionally save noise as well
                cluster_name = 'noise'
            else:
                cluster_name = f'cluster_{label}'
            
            cluster_mask = self.labels == label
            cluster_indices = np.where(cluster_mask)[0]
            
            output_file = os.path.join(output_dir, f'{cluster_name}_multimodel.pdb')
            
            with open(output_file, 'w') as out_f:
                out_f.write(f"REMARK   DBSCAN {cluster_name.upper()}\n")
                out_f.write(f"REMARK   {len(cluster_indices)} structures\n")
                out_f.write(f"REMARK   Selection used for clustering: {self.selection}\n")
                out_f.write(f"REMARK   Full complexes included for visualization\n")
                
                for model_num, idx in enumerate(cluster_indices, 1):
                    # Extract model number from filename for labeling
                    fname = os.path.basename(self.pdb_files[idx])
                    match = re.search(r'model[_-]?(\d+)', fname, re.IGNORECASE)
                    model_label = match.group(1) if match else str(model_num)
                    
                    out_f.write(f"REMARK   MODEL {model_num} = {fname} (original model_{model_label})\n")
                
                for model_num, idx in enumerate(cluster_indices, 1):
                    out_f.write(f"MODEL     {model_num:4d}\n")
                    
                    # Read the original PDB file to preserve TER records and formatting
                    with open(self.pdb_files[idx], 'r') as orig_pdb:
                        in_model = False
                        for line in orig_pdb:
                            if line.startswith('MODEL'):
                                in_model = True
                                continue  # Skip original MODEL line, we wrote our own
                            elif line.startswith('ENDMDL'):
                                break  # We'll write our own ENDMDL
                            elif line.startswith('END'):
                                break
                            elif line.startswith(('ATOM', 'HETATM', 'TER')):
                                # Write the line as-is to preserve formatting and TER records
                                out_f.write(line)
                            elif in_model and line.strip():
                                # Write other content within MODEL block (e.g., ANISOU if present)
                                if not line.startswith('REMARK'):
                                    out_f.write(line)
                    
                    out_f.write("ENDMDL\n")
                
                out_f.write("END\n")
            
            print(f"  {cluster_name}: {len(cluster_indices)} models -> {output_file}")
        
        print(f"Multi-model PDB files saved to {output_dir}/")
    
    def save_cluster_separate_pdbs(self, output_dir='cluster_pdbs', use_symlinks=False):
        """
        Save separate PDB files for each structure organized by cluster.
        This is the recommended approach for PyMOL visualization as it avoids
        chain ID conflicts and allows proper object naming.
        
        Args:
            output_dir: Directory to save cluster subdirectories
            use_symlinks: If True, create symbolic links instead of copying files
                         (more efficient but links can break if files move)
        """
        if self.labels is None:
            print("Warning: No clustering performed yet.")
            return
            
        action = "symlinks" if use_symlinks else "copies"
        print(f"\nCreating separate PDB files ({action}) for each cluster in {output_dir}/...")
        
        import re
        import shutil
        
        for label in sorted(set(self.labels)):
            if label == -1:
                cluster_name = 'noise'
            else:
                cluster_name = f'cluster_{label}'
            
            cluster_mask = self.labels == label
            cluster_indices = np.where(cluster_mask)[0]
            
            # Create subdirectory for this cluster
            cluster_dir = os.path.join(output_dir, cluster_name)
            os.makedirs(cluster_dir, exist_ok=True)
            
            # Write cluster info file
            info_file = os.path.join(cluster_dir, 'cluster_info.txt')
            with open(info_file, 'w') as f:
                f.write(f"DBSCAN {cluster_name.upper()}\n")
                f.write(f"Number of structures: {len(cluster_indices)}\n")
                f.write(f"Selection used for clustering: {self.selection}\n\n")
                f.write("Structures in this cluster:\n")
                for idx in cluster_indices:
                    fname = os.path.basename(self.pdb_files[idx])
                    f.write(f"  {fname}\n")
            
            # Copy or symlink each PDB file to the cluster directory
            for idx in cluster_indices:
                src_file = self.pdb_files[idx]
                fname = os.path.basename(src_file)
                dst_file = os.path.join(cluster_dir, fname)
                
                if use_symlinks:
                    # Create symbolic link (relative path for portability)
                    rel_src = os.path.relpath(src_file, cluster_dir)
                    if os.path.exists(dst_file) or os.path.islink(dst_file):
                        os.remove(dst_file)
                    os.symlink(rel_src, dst_file)
                else:
                    # Copy file
                    shutil.copy2(src_file, dst_file)
            
            print(f"  {cluster_name}: {len(cluster_indices)} structures -> {cluster_dir}/")
        
        print(f"Separate PDB files saved to {output_dir}/")
        
        # Generate PyMOL loading scripts for each cluster
        self._generate_pymol_scripts(output_dir)
    
    def _generate_pymol_scripts(self, cluster_dir):
        """Generate PyMOL scripts to load all structures in each cluster"""
        print(f"\nGenerating PyMOL loading scripts...")
        
        import re
        
        for label in sorted(set(self.labels)):
            if label == -1:
                cluster_name = 'noise'
            else:
                cluster_name = f'cluster_{label}'
            
            cluster_mask = self.labels == label
            cluster_indices = np.where(cluster_mask)[0]
            
            # Create PyMOL script
            script_file = os.path.join(cluster_dir, f'load_{cluster_name}.pml')
            
            with open(script_file, 'w') as f:
                f.write(f"# PyMOL script to load all structures from {cluster_name}\n")
                f.write(f"# Usage: pymol load_{cluster_name}.pml\n")
                f.write(f"# Or in PyMOL command line: @load_{cluster_name}.pml\n")
                f.write(f"# Or run from cluster directory: cd {cluster_name} && pymol ../load_{cluster_name}.pml\n\n")
                
                # Load commands with unique object names
                f.write("# Load all structures with unique object names to prevent overwriting\n")
                f.write("# The second parameter gives each structure a unique name in PyMOL\n")
                for idx in cluster_indices:
                    fname = os.path.basename(self.pdb_files[idx])
                    base_name = os.path.splitext(fname)[0]
                    # Use unique object name - this is crucial to prevent PyMOL from overwriting
                    f.write(f"load {cluster_name}/{fname}, {cluster_name}_{base_name}\n")
                
                f.write("\n# Color protein and DNA differently\n")
                f.write("color cyan, not (resn A+G+C+T+U+DA+DG+DC+DT+DU)\n")
                f.write("color orange, resn A+G+C+T+U+DA+DG+DC+DT+DU\n")
                
                f.write("\n# Set representation\n")
                f.write("hide everything\n")
                f.write("show cartoon\n")
                f.write("show sticks, resn A+G+C+T+U+DA+DG+DC+DT+DU\n")
                
                f.write("\n# Align all structures to the first one (optional - comment out for original docking poses)\n")
                f.write("# First structure will be the reference\n")
                first_fname = os.path.basename(self.pdb_files[cluster_indices[0]])
                first_base = os.path.splitext(first_fname)[0]
                f.write(f"# alignto {cluster_name}_{first_base}\n")
                
                f.write("\n# Center view\n")
                f.write("zoom\n")
                
                f.write("\n# Optional: Group all structures together\n")
                f.write(f"# group {cluster_name}_all, {cluster_name}_*\n")
                
                f.write("\n# Optional: Show only the first structure initially\n")
                f.write("# disable all\n")
                f.write(f"# enable {cluster_name}_{first_base}\n")
            
            print(f"  Created PyMOL script: load_{cluster_name}.pml")
        
        print(f"PyMOL scripts saved to {cluster_dir}/")
    
    def plot_dendrogram_with_labels(self, output_file='dendrogram_labeled.png', 
                                     figsize=(16, 8), show_model_numbers=True):
        """Plot dendrogram with model numbers as labels"""
        print(f"\nGenerating labeled dendrogram...")
        
        from scipy.cluster.hierarchy import dendrogram, linkage
        import re
        
        # Perform hierarchical clustering
        linkage_matrix = linkage(self.distance_matrix, method='average')
        
        # Extract model numbers from filenames
        labels = []
        for pdb_file in self.pdb_files:
            fname = os.path.basename(pdb_file)
            if show_model_numbers:
                match = re.search(r'model[_-]?(\d+)', fname, re.IGNORECASE)
                if match:
                    labels.append(f"M{match.group(1)}")
                else:
                    labels.append(fname[:10])
            else:
                labels.append(fname[:10])
        
        fig, ax = plt.subplots(figsize=figsize)
        
        # Plot dendrogram with labels
        dendro = dendrogram(linkage_matrix, ax=ax, labels=labels,
                           leaf_font_size=6 if len(labels) > 50 else 8)
        
        # Color code by DBSCAN cluster if available
        if self.labels is not None:
            # Get leaf order from dendrogram
            leaf_order = dendro['leaves']
            
            # Color the x-axis labels by cluster
            unique_labels = set(self.labels)
            colors = plt.cm.tab10(np.linspace(0, 1, max(10, len(unique_labels))))
            color_map = {label: colors[i % len(colors)] for i, label in enumerate(sorted(unique_labels))}
            color_map[-1] = 'gray'  # Noise in gray
            
            for i, leaf_idx in enumerate(leaf_order):
                cluster_label = self.labels[leaf_idx]
                ax.get_xticklabels()[i].set_color(color_map[cluster_label])
                if cluster_label != -1:
                    ax.get_xticklabels()[i].set_weight('bold')
        
        ax.set_xlabel('Model Number', fontsize=12)
        ax.set_ylabel('Distance (RMSD in Å)', fontsize=12)
        ax.set_title('Hierarchical Clustering Dendrogram with Model Labels', fontsize=14)
        
        # Add legend for DBSCAN clusters
        if self.labels is not None:
            from matplotlib.patches import Patch
            legend_elements = []
            for label in sorted(unique_labels):
                if label == -1:
                    legend_elements.append(Patch(facecolor='gray', label='Noise'))
                else:
                    legend_elements.append(Patch(facecolor=color_map[label], 
                                                label=f'DBSCAN Cluster {label}'))
            ax.legend(handles=legend_elements, loc='upper right', fontsize=9)
        
        plt.tight_layout()
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"Saved labeled dendrogram to {output_file}")
        plt.close()


def find_pdb_files(directories, filter_pattern=None):
    """
    Find all PDB files in given directories
    
    Parameters:
    -----------
    directories : list
        List of directory paths to search for PDB files
    filter_pattern : str, optional
        If provided, only include PDB files with this string in the filename
        (e.g., "model" to only get model_1.pdb, model_2.pdb, etc.)
    
    Returns:
    --------
    list : List of paths to PDB files
    """
    pdb_files = []
    
    for directory in directories:
        if os.path.isdir(directory):
            # Find all .pdb files in directory
            pattern = os.path.join(directory, "*.pdb")
            found_files = glob.glob(pattern)
            
            # Apply filter if specified
            if filter_pattern:
                found_files = [f for f in found_files if filter_pattern.lower() in os.path.basename(f).lower()]
                print(f"Found {len(found_files)} PDB files matching '{filter_pattern}' in {directory}")
            else:
                print(f"Found {len(found_files)} PDB files in {directory}")
            
            pdb_files.extend(found_files)
        elif os.path.isfile(directory) and directory.endswith('.pdb'):
            # Single PDB file
            if filter_pattern is None or filter_pattern.lower() in os.path.basename(directory).lower():
                pdb_files.append(directory)
                print(f"Added single PDB file: {directory}")
            else:
                print(f"Skipped {directory} (does not match filter '{filter_pattern}')")
        else:
            print(f"Warning: {directory} is not a valid directory or PDB file")
    
    return pdb_files


def main():
    """Main function"""
    parser = argparse.ArgumentParser(
        description='Cluster PDB files using DBSCAN and generate distance maps',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Cluster PDB files in a single directory
  python clustaldemo.py -d /path/to/pdb/files -e 2.5 -m 3
  
  # Cluster PDB files from multiple directories
  python clustaldemo.py -d /path/to/dir1 /path/to/dir2 -e 3.0 -m 2
  
  # Use custom selection for RMSD calculation
  python clustaldemo.py -d /path/to/pdb/files -s "protein and name CA" -e 2.0
  
  # Filter for HDOCK model files (model_1.pdb, model_2.pdb, etc.)
  python clustaldemo.py -d /path/to/hdock/output -f model
  
  # Cluster DNA/RNA ligand from HDOCK output
  python clustaldemo.py -d /path/to/hdock/output -s "nucleic" -e 3.0
  
  # Cluster only chain B (protein ligand) from HDOCK output
  python clustaldemo.py -d /path/to/hdock/output -c B -e 3.0
  
  # No filtering (process all PDB files)
  python clustaldemo.py -d /path/to/pdb/files -f ""
        """
    )
    
    parser.add_argument('-d', '--directories', nargs='+', required=True,
                       help='Directory(ies) containing PDB files')
    parser.add_argument('-e', '--eps', type=float, default=2.0,
                       help='DBSCAN eps parameter (maximum distance, default: 2.0 Å)')
    parser.add_argument('-m', '--min-samples', type=int, default=2,
                       help='DBSCAN min_samples parameter (default: 2)')
    parser.add_argument('-s', '--selection', type=str, default=None,
                       help='MDAnalysis selection string (default: auto-detect based on --chain)')
    parser.add_argument('-c', '--chain', type=str, default=None,
                       help='Specific chain ID to analyze (e.g., "B" for ligand chain). If not specified, uses all chains.')
    parser.add_argument('-o', '--output-dir', type=str, default='clustering_output',
                       help='Output directory for plots and results (default: clustering_output)')
    parser.add_argument('-f', '--filter', type=str, default='model',
                       help='Filter pattern for PDB filenames (default: "model", use empty string "" for no filter)')
    parser.add_argument('--no-align', action='store_true',
                       help='Do not align structures before RMSD calculation (recommended for docking results)')
    parser.add_argument('--align-selection', type=str, default=None,
                       help='Custom selection for alignment (e.g., "protein" to align on receptor for mixed analyses)')
    parser.add_argument('--use-symlinks', action='store_true',
                       help='Use symbolic links instead of copying PDB files (more efficient but fragile)')
    
    args = parser.parse_args()
    
    # Determine selection string
    if args.selection:
        selection = args.selection
    elif args.chain:
        selection = f'protein and name CA and segid {args.chain}'
        print(f"Auto-generated selection for chain {args.chain}: {selection}")
    else:
        selection = 'protein and name CA'
        print(f"Using default selection: {selection}")
        print(f"TIP: For HDOCK with DNA/RNA ligands, use: -s \"nucleic\"")
        print(f"     For HDOCK with protein ligands in chain B, use: -c B")
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    print(f"Output directory: {args.output_dir}\n")
    
    # Find PDB files with filter
    filter_pattern = args.filter if args.filter else None
    if filter_pattern:
        print(f"Filtering PDB files containing '{filter_pattern}' in filename\n")
    pdb_files = find_pdb_files(args.directories, filter_pattern=filter_pattern)
    
    if len(pdb_files) < 2:
        print("Error: Need at least 2 PDB files for clustering")
        return
    
    print(f"\nTotal PDB files found: {len(pdb_files)}\n")
    
    # Initialize clusterer with custom align_selection if provided
    align_sel = args.align_selection if args.align_selection else selection
    clusterer = PDBClusterer(pdb_files, selection=selection, align_selection=align_sel)
    
    # Load structures and compute distance matrix
    clusterer.load_structures()
    clusterer.compute_distance_matrix(align_structures=not args.no_align)
    
    # Perform DBSCAN clustering
    clusterer.cluster_dbscan(eps=args.eps, min_samples=args.min_samples)
    
    # Generate plots
    output_prefix = os.path.join(args.output_dir, '')
    clusterer.plot_distance_matrix(output_file=output_prefix + 'distance_matrix.png')
    clusterer.plot_distance_heatmap_with_clusters(
        output_file=output_prefix + 'distance_matrix_clustered.png')
    clusterer.plot_clusters(output_file=output_prefix + 'dbscan_clusters.png')
    clusterer.plot_dendrogram_style(output_file=output_prefix + 'cluster_dendrogram.png')
    clusterer.plot_dbscan_scatter(output_file=output_prefix + 'dbscan_scatter.png')
    clusterer.plot_dendrogram_with_labels(output_file=output_prefix + 'dendrogram_labeled.png')
    
    # Save cluster information and validation outputs
    clusterer.save_cluster_info(output_file=output_prefix + 'cluster_info.txt')
    clusterer.save_representative_structures(output_dir=os.path.join(args.output_dir, 'representatives'))
    clusterer.save_cluster_separate_pdbs(output_dir=os.path.join(args.output_dir, 'cluster_pdbs'),
                                         use_symlinks=args.use_symlinks)
    # Note: Multi-model PDB files have issues with PyMOL chain ID conflicts
    # clusterer.save_cluster_multimodel_pdb(output_dir=os.path.join(args.output_dir, 'cluster_models'))
    
    print("\n" + "=" * 50)
    print("Clustering analysis complete!")
    print(f"All outputs saved to: {args.output_dir}")
    print("=" * 50)


if __name__ == "__main__":
    main()