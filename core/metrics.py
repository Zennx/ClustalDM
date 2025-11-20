"""
Distance metric computation for structural clustering
"""

import numpy as np
import mdtraj as md
import MDAnalysis as mda
from MDAnalysis.analysis import rms, align
from joblib import Parallel, delayed


class DistanceMetrics:
    """Collection of distance metric computation methods"""
    
    @staticmethod
    def _process_structure_contacts(pdb_file, distance_cutoff, protein_selection, nucleic_selection):
        """
        Helper function to process a single structure for contact detection.
        Used for parallel processing.
        
        Returns:
        --------
        tuple : (contact_set, contact_list)
        """
        try:
            # Load structure with MDTraj
            traj = md.load(pdb_file)
            topology = traj.topology
            
            # Select protein and nucleic atoms
            protein_atoms = topology.select(protein_selection)
            nucleic_atoms = topology.select(nucleic_selection)
            
            if len(protein_atoms) == 0 or len(nucleic_atoms) == 0:
                return set(), []
            
            # Create all possible atom pairs
            pairs = np.array([(p, n) for p in protein_atoms for n in nucleic_atoms])
            
            # Compute distances (vectorized)
            distances = md.compute_distances(traj, pairs)[0]
            
            # Find contacts below cutoff
            contact_mask = distances <= (distance_cutoff / 10.0)  # Å to nm
            contact_atom_pairs = pairs[contact_mask]
            
            # Convert to protein residue contacts
            protein_residues_in_contact = set()
            contact_list = []
            
            for p_idx, n_idx in contact_atom_pairs:
                p_res = topology.atom(p_idx).residue
                n_res = topology.atom(n_idx).residue
                
                # CRITICAL: Include chain ID to distinguish different chains and L-R symmetry
                protein_res_id = f"{p_res.chain.chain_id}:{p_res.name}{p_res.resSeq}"
                nucleic_res_id = f"{n_res.chain.chain_id}:{n_res.name}{n_res.resSeq}"
                
                # Add to set of protein residues in contact
                protein_residues_in_contact.add(protein_res_id)
                
                # Store full pair for export
                contact_list.append({
                    'protein_residue': protein_res_id,
                    'nucleic_residue': nucleic_res_id,
                    'protein_res_idx': p_res.index,
                    'nucleic_res_idx': n_res.index,
                    'protein_chain': p_res.chain.chain_id,
                    'nucleic_chain': n_res.chain.chain_id
                })
            
            return protein_residues_in_contact, contact_list
            
        except Exception as e:
            print(f"  Warning: Error processing {pdb_file}: {e}")
            return set(), []
    
    @staticmethod
    def _compute_rmsd_pair(i, j, universes, selection):
        """
        Helper function to compute RMSD between two structures.
        Used for parallel processing.
        
        Returns:
        --------
        tuple : (i, j, rmsd_value)
        """
        try:
            rmsd_value = rms.rmsd(
                universes[i].select_atoms(selection).positions,
                universes[j].select_atoms(selection).positions,
                superposition=False
            )
            return (i, j, rmsd_value)
        except Exception as e:
            return (i, j, np.nan)
    
    @staticmethod
    def compute_rmsd_matrix(universes, selection='protein and name CA', 
                           align_structures=True, reference_idx=0, normalize=False, n_jobs=1):
        """
        Compute pairwise RMSD distance matrix
        
        NOTE: n_jobs parameter is IGNORED - RMSD is computed serially as it's faster
        due to pickling overhead in parallel processing.
        
        Parameters:
        -----------
        universes : list
            List of MDAnalysis Universe objects
        selection : str
            Selection string for RMSD calculation
        align_structures : bool
            Whether to align structures before RMSD
        reference_idx : int
            Index of reference structure for alignment
        normalize : bool
            Whether to normalize to [0, 1]
        n_jobs : int
            IGNORED - kept for API compatibility
        
        Returns:
        --------
        np.ndarray : Distance matrix
        """
        n = len(universes)
        distance_matrix = np.zeros((n, n))
        
        if align_structures:
            print("Aligning structures to reference...")
            reference = universes[reference_idx]
            for u in universes:
                try:
                    align.AlignTraj(u, reference, select=selection, in_memory=True).run()
                except Exception as e:
                    print(f"Warning: Could not align structure: {e}")
        else:
            print("Skipping alignment - computing RMSD on original coordinates")
        
        print("Computing pairwise RMSD (serial - faster than parallel)...")
        for i in range(n):
            for j in range(i+1, n):
                try:
                    rmsd_value = rms.rmsd(
                        universes[i].select_atoms(selection).positions,
                        universes[j].select_atoms(selection).positions,
                        superposition=False
                    )
                    distance_matrix[i, j] = rmsd_value
                    distance_matrix[j, i] = rmsd_value
                except Exception as e:
                    print(f"Warning: Could not compute RMSD between {i} and {j}: {e}")
                    distance_matrix[i, j] = np.nan
                    distance_matrix[j, i] = np.nan
        
        if normalize:
            max_dist = np.nanmax(distance_matrix)
            if max_dist > 0:
                distance_matrix = distance_matrix / max_dist
        
        return distance_matrix
    
    @staticmethod
    def compute_jaccard_matrix(pdb_files, distance_cutoff=4.5, 
                              protein_selection='protein', 
                              nucleic_selection='nucleic',
                              n_jobs=1):
        """
        Compute Jaccard distance matrix based on protein-DNA interface contacts
        
        Key insight: Compares protein residues in contact, NOT residue pairs.
        This makes binding modes comparable even with different DNA sequences.
        
        Parameters:
        -----------
        pdb_files : list
            List of PDB file paths
        distance_cutoff : float
            Contact distance cutoff in Angstroms
        protein_selection : str
            MDTraj selection for protein
        nucleic_selection : str
            MDTraj selection for nucleic acid
        n_jobs : int
            Number of parallel jobs (-1 for all cores, 1 for serial)
        
        Returns:
        --------
        tuple : (distance_matrix, contact_sets, contact_residue_pairs)
        """
        n = len(pdb_files)
        print(f"Computing Jaccard contact distance matrix (cutoff={distance_cutoff} Å)...")
        print(f"Step 1/2: Computing interface contacts for all structures...")
        if n_jobs != 1:
            print(f"  Using parallel processing with n_jobs={n_jobs}")
        
        # Process structures in parallel
        results = Parallel(n_jobs=n_jobs, verbose=5 if n_jobs != 1 else 0)(
            delayed(DistanceMetrics._process_structure_contacts)(
                pdb_file, distance_cutoff, protein_selection, nucleic_selection
            )
            for pdb_file in pdb_files
        )
        
        # Unpack results
        contact_sets = [r[0] for r in results]
        contact_residue_pairs = [r[1] for r in results]
        
        # Step 2: Compute Jaccard distances
        print(f"Step 2/2: Computing Jaccard distances from contact sets...")
        
        contact_counts = [len(cs) for cs in contact_sets]
        print(f"  Contact statistics: min={min(contact_counts) if contact_counts else 0}, "
              f"max={max(contact_counts) if contact_counts else 0}, "
              f"mean={np.mean(contact_counts) if contact_counts else 0:.1f}")
        
        jaccard_matrix = np.zeros((n, n))
        
        for i in range(n):
            for j in range(i+1, n):
                # Jaccard similarity = |A ∩ B| / |A ∪ B|
                intersection = len(contact_sets[i] & contact_sets[j])
                union = len(contact_sets[i] | contact_sets[j])
                
                if union > 0:
                    jaccard_sim = intersection / union
                else:
                    jaccard_sim = 0.0
                
                # Convert to distance
                jaccard_dist = 1.0 - jaccard_sim
                jaccard_matrix[i, j] = jaccard_dist
                jaccard_matrix[j, i] = jaccard_dist
        
        # Diagonal should be 0 (identical to self)
        np.fill_diagonal(jaccard_matrix, 0.0)
        
        # Summary stats
        non_diag = jaccard_matrix[np.triu_indices(n, k=1)]
        if len(non_diag) > 0:
            print(f"Jaccard distance range: {non_diag.min():.3f} - {non_diag.max():.3f}")
            print(f"  Mean distance: {non_diag.mean():.3f} (closer to 0 = more similar)")
        
        return jaccard_matrix, contact_sets, contact_residue_pairs
