"""
Main clustering class for PDB structures
"""

import os
import numpy as np
import MDAnalysis as mda
from sklearn.cluster import DBSCAN
from scipy.cluster.hierarchy import linkage, fcluster

from .metrics import DistanceMetrics
from .analysis import InterfaceAnalyzer


class PDBClusterer:
    """
    Main class for clustering PDB structures using various distance metrics
    """
    
    def __init__(self, pdb_files, selection='protein and name CA', align_selection=None):
        """
        Initialize the PDB clusterer
        
        Parameters:
        -----------
        pdb_files : list
            List of paths to PDB files
        selection : str
            MDAnalysis selection string for RMSD calculation
        align_selection : str
            MDAnalysis selection string for alignment
        """
        self.pdb_files = sorted(pdb_files)
        self.selection = selection
        self.align_selection = align_selection or selection
        self.n_structures = len(pdb_files)
        
        # State
        self.distance_matrix = None
        self.metric_name = "Unknown"
        self.metric_unit = ""
        self.labels = None
        self.universes = []
        self.representative_indices = {}
        
        # Jaccard-specific data
        self.contact_sets = None
        self.contact_residue_pairs = None
        
        print(f"Found {self.n_structures} PDB files")
    
    def load_structures(self):
        """Load all PDB structures using MDAnalysis"""
        print("Loading structures...")
        self.universes = []
        
        for pdb_file in self.pdb_files:
            try:
                u = mda.Universe(pdb_file)
                self.universes.append(u)
            except Exception as e:
                print(f"Warning: Could not load {pdb_file}: {e}")
        
        print(f"Successfully loaded {len(self.universes)} structures")
    
    def compute_distance_matrix(self, reference_idx=0, align_structures=True, normalize=False, n_jobs=1):
        """
        Compute pairwise RMSD distance matrix
        
        Parameters:
        -----------
        reference_idx : int
            Index of reference structure for alignment
        align_structures : bool
            Whether to align structures before RMSD
        normalize : bool
            Whether to normalize to [0, 1]
        n_jobs : int
            Number of parallel jobs (-1 for all cores)
        """
        if len(self.universes) == 0:
            raise ValueError("No structures loaded. Call load_structures() first.")
        
        print(f"Computing pairwise RMSD distance matrix...")
        
        self.distance_matrix = DistanceMetrics.compute_rmsd_matrix(
            self.universes,
            selection=self.selection,
            align_structures=align_structures,
            reference_idx=reference_idx,
            normalize=normalize,
            n_jobs=n_jobs
        )
        
        self.metric_name = "RMSD"
        self.metric_unit = "Å"
        
        non_zero = self.distance_matrix[self.distance_matrix > 0]
        if len(non_zero) > 0:
            print(f"RMSD range: {non_zero.min():.2f} - {non_zero.max():.2f} {self.metric_unit}")
        print(f"Distance matrix shape: {self.distance_matrix.shape}")
    
    def compute_jaccard_contact_matrix(self, distance_cutoff=4.5,
                                       protein_selection='protein',
                                       nucleic_selection='nucleic',
                                       n_jobs=1):
        """
        Compute Jaccard distance matrix based on protein-DNA contacts
        
        Parameters:
        -----------
        distance_cutoff : float
            Contact distance cutoff in Angstroms
        protein_selection : str
            MDTraj selection for protein
        nucleic_selection : str
            MDTraj selection for nucleic acid
        n_jobs : int
            Number of parallel jobs (-1 for all cores)
        """
        self.distance_matrix, self.contact_sets, self.contact_residue_pairs = \
            DistanceMetrics.compute_jaccard_matrix(
                self.pdb_files,
                distance_cutoff=distance_cutoff,
                protein_selection=protein_selection,
                nucleic_selection=nucleic_selection,
                n_jobs=n_jobs
            )
        
        # Store Jaccard matrix separately for later use
        self.jaccard_distance_matrix = self.distance_matrix.copy()
        
        self.metric_name = "Jaccard Contact Score"
        self.metric_unit = "(normalized)"
        
        print(f"✓ Contact lists stored (use export_contacts() to save)")
    
    def cluster_dbscan(self, eps=2.0, min_samples=2):
        """
        Perform DBSCAN clustering
        
        Parameters:
        -----------
        eps : float
            Maximum distance between two samples
        min_samples : int
            Minimum number of samples in a neighborhood
        """
        print(f"\nPerforming DBSCAN clustering (eps={eps}, min_samples={min_samples})...")
        
        if self.distance_matrix is None:
            raise ValueError("No distance matrix available. Run compute_distance_matrix() or compute_jaccard_contact_matrix() first.")
        
        # DBSCAN clustering
        dbscan = DBSCAN(eps=eps, min_samples=min_samples, metric='precomputed')
        self.labels = dbscan.fit_predict(self.distance_matrix)
        
        # Statistics
        n_clusters = len(set(self.labels)) - (1 if -1 in self.labels else 0)
        n_noise = list(self.labels).count(-1)
        
        print(f"Number of clusters: {n_clusters}")
        print(f"Number of noise points: {n_noise}")
        
        for i in range(n_clusters):
            cluster_size = list(self.labels).count(i)
            print(f"  Cluster {i}: {cluster_size} structures")
        
        return self.labels
    
    def cluster_hierarchical(self, n_clusters=5, method='average', metric='precomputed'):
        """
        Perform hierarchical clustering
        
        Parameters:
        -----------
        n_clusters : int
            Number of clusters to form
        method : str
            Linkage method ('average', 'single', 'complete', 'ward')
        metric : str
            Distance metric ('precomputed' uses the distance matrix)
        """
        print(f"\nPerforming hierarchical clustering ({method} linkage, {n_clusters} clusters)...")
        
        if self.distance_matrix is None:
            raise ValueError("No distance matrix available")
        
        # Convert distance matrix to condensed form for linkage
        from scipy.spatial.distance import squareform
        condensed_dist = squareform(self.distance_matrix)
        
        # Perform linkage
        Z = linkage(condensed_dist, method=method)
        
        # Form flat clusters
        self.labels = fcluster(Z, n_clusters, criterion='maxclust') - 1  # 0-indexed
        
        print(f"Number of clusters: {n_clusters}")
        for i in range(n_clusters):
            cluster_size = list(self.labels).count(i)
            print(f"  Cluster {i}: {cluster_size} structures")
        
        return self.labels
    
    def get_interface_stats(self):
        """Get interface statistics (requires Jaccard computation)"""
        if self.contact_residue_pairs is None:
            raise ValueError("No contact data. Run compute_jaccard_contact_matrix() first.")
        
        return InterfaceAnalyzer.get_interface_stats(
            self.pdb_files,
            self.contact_residue_pairs,
            self.labels,
            self.representative_indices
        )
    
    def get_binding_hotspots(self, cluster_id=None):
        """Get binding hotspots (requires Jaccard computation)"""
        if self.contact_residue_pairs is None:
            raise ValueError("No contact data. Run compute_jaccard_contact_matrix() first.")
        
        return InterfaceAnalyzer.get_binding_hotspots(
            self.contact_residue_pairs,
            self.labels,
            cluster_id
        )
    
    def get_cluster_signature(self, cluster_id, threshold=50):
        """Get consensus interface for a cluster"""
        if self.contact_residue_pairs is None:
            raise ValueError("No contact data. Run compute_jaccard_contact_matrix() first.")
        
        return InterfaceAnalyzer.get_cluster_signature(
            self.contact_residue_pairs,
            self.labels,
            cluster_id,
            threshold
        )
    
    def get_cluster_summary(self, threshold=50):
        """Get summary table of all clusters with consensus residues"""
        if self.contact_residue_pairs is None:
            raise ValueError("No contact data. Run compute_jaccard_contact_matrix() first.")
        if self.labels is None:
            raise ValueError("No clustering results. Run cluster_dbscan() or cluster_hierarchical() first.")
        
        return InterfaceAnalyzer.get_cluster_summary(
            self.contact_residue_pairs,
            self.labels,
            threshold
        )
