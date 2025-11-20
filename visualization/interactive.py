"""
Interactive visualization functions using Plotly and py3Dmol
"""

import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import py3Dmol
from sklearn.decomposition import PCA
from sklearn.manifold import MDS, TSNE


def create_interactive_scatter(df, distance_matrix):
    """
    Create interactive scatter plot with structure preview on hover
    
    Parameters:
    -----------
    df : pd.DataFrame
        Interface statistics DataFrame
    distance_matrix : np.ndarray
        Distance matrix for PCA projection
    
    Returns:
    --------
    plotly.graph_objects.Figure
    """
    # Reduce to 2D using PCA (MDS on distance matrix)
    from sklearn.manifold import MDS
    
    if distance_matrix.shape[0] > 2:
        # Use MDS for distance matrix visualization (better than PCA for distances)
        print(f"Computing MDS projection for {distance_matrix.shape[0]} structures...")
        mds = MDS(n_components=2, dissimilarity='precomputed', random_state=42, n_init=1, max_iter=300)
        coords_2d = mds.fit_transform(distance_matrix)
        print(f"✓ MDS complete. Coords range: X=[{coords_2d[:, 0].min():.2f}, {coords_2d[:, 0].max():.2f}], Y=[{coords_2d[:, 1].min():.2f}, {coords_2d[:, 1].max():.2f}]")
    else:
        # Not enough points, just use first two dimensions
        coords_2d = np.column_stack([np.arange(distance_matrix.shape[0]), np.zeros(distance_matrix.shape[0])])
        print(f"✓ Too few points for MDS, using simple layout")
    
    # Create hover text with interface info
    hover_text = []
    for idx, row in df.iterrows():
        text = f"<b>{row['structure']}</b><br>"
        text += f"Cluster: {row['cluster']}<br>"
        text += f"Protein residues: {row['n_protein_residues']}<br>"
        if len(row['protein_residues']) > 50:
            text += f"Interface: {row['protein_residues'][:47]}..."
        else:
            text += f"Interface: {row['protein_residues']}"
        hover_text.append(text)
    
    # Create figure
    fig = go.Figure()
    
    # Add scatter points colored by cluster
    colors = df['cluster'].values
    print(f"Creating scatter plot with {len(colors)} points, clusters: {set(colors)}")
    
    fig.add_trace(go.Scatter(
        x=coords_2d[:, 0],
        y=coords_2d[:, 1],
        mode='markers',
        marker=dict(
            size=12,
            color=colors,
            colorscale='Viridis',
            showscale=True,
            colorbar=dict(title="Cluster ID"),
            line=dict(width=1, color='white')
        ),
        text=hover_text,
        hoverinfo='text',
        customdata=df['structure'].values,
    ))
    
    print(f"✓ Scatter plot created successfully")
    
    fig.update_layout(
        title="Interactive Structure Clustering Map (MDS Projection)",
        xaxis_title="Dimension 1",
        yaxis_title="Dimension 2",
        height=600,
        hovermode='closest',
        template='plotly', paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        xaxis=dict(zerolinecolor='#808080', gridcolor='#e0e0e0'),
        yaxis=dict(zerolinecolor='#808080', gridcolor='#e0e0e0')
    )
    
    return fig


def create_hotspot_histogram(hotspots_df, top_n=None, smooth=True, split_by_chain=False):
    """
    Create binding hotspot histogram - genome browser style
    
    Parameters:
    -----------
    hotspots_df : pd.DataFrame
        Hotspot data from InterfaceAnalyzer
    top_n : int
        Number of top hotspots to display (None = all)
    smooth : bool
        If True, use bar chart; if False, use gradient bars
    split_by_chain : bool
        If True, return dict of figures by chain; if False, return single combined figure
    
    Returns:
    --------
    plotly.graph_objects.Figure or dict of Figures (if split_by_chain=True)
    """
    import re
    
    # Extract residue numbers for sorting
    def extract_resnum(res_str):
        # Handle both "ARG123" and "A:ARG123" formats
        match = re.search(r'(\d+)', res_str)
        return int(match.group(1)) if match else 0
    
    # Extract chain ID for grouping
    def extract_chain(res_str):
        if ':' in res_str:
            return res_str.split(':')[0]
        return 'A'  # Default chain if not specified
    
    # Add residue number and chain columns
    hotspots_df = hotspots_df.copy()
    hotspots_df['resnum'] = hotspots_df['residue'].apply(extract_resnum)
    hotspots_df['chain'] = hotspots_df['residue'].apply(extract_chain)
    
    # Sort by chain, then residue number
    hotspots_df = hotspots_df.sort_values(['chain', 'resnum'])
    
    # Optionally limit to top N
    if top_n is not None:
        top_residues = hotspots_df.nlargest(top_n, 'percentage')
        hotspots_df = top_residues.sort_values(['chain', 'resnum'])
    
    # Color scheme for chains
    chain_colors = {
        'A': 'rgb(220, 53, 69)',   # Red
        'B': 'rgb(13, 110, 253)',   # Blue
        'C': 'rgb(25, 135, 84)',    # Green
        'D': 'rgb(255, 193, 7)',    # Yellow/Orange
        'E': 'rgb(111, 66, 193)',   # Purple
        'F': 'rgb(13, 202, 240)',   # Cyan
    }
    
    if split_by_chain:
        # Create separate figures for each chain
        figures = {}
        chains = sorted(hotspots_df['chain'].unique())
        
        for chain in chains:
            chain_data = hotspots_df[hotspots_df['chain'] == chain]
            
            if len(chain_data) == 0:
                continue
            
            color = chain_colors.get(chain, 'rgb(108, 117, 125)')  # Gray for others
            
            fig = go.Figure()
            
            fig.add_trace(go.Bar(
                x=chain_data['resnum'],
                y=chain_data['percentage'],
                marker=dict(
                    color=color,
                    line=dict(width=0)
                ),
                hovertemplate='<b>%{text}</b><br>Position: %{x}<br>Frequency: %{y:.1f}%<extra></extra>',
                text=chain_data['residue'],
                name=f'Chain {chain}'
            ))
            
            fig.update_layout(
                title=f'Chain {chain} Binding Hotspots',
                xaxis_title='Residue Position',
                yaxis_title='Binding Frequency (%)',
                height=350,
                template='plotly', paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                hovermode='closest',
                bargap=0.1,
                xaxis=dict(zerolinecolor='#808080', gridcolor='#e0e0e0'),
                yaxis=dict(zerolinecolor='#808080', gridcolor='#e0e0e0')
            )
            
            figures[chain] = fig
        
        return figures
    
    else:
        # Single combined figure with color by chain
        fig = go.Figure()
        
        # Color each bar by its chain
        colors = [chain_colors.get(chain, 'rgb(108, 117, 125)') for chain in hotspots_df['chain']]
        
        fig.add_trace(go.Bar(
            x=hotspots_df['resnum'],
            y=hotspots_df['percentage'],
            marker=dict(
                color=colors,
                line=dict(width=0)
            ),
            hovertemplate='<b>%{text}</b><br>Position: %{x}<br>Frequency: %{y:.1f}%<extra></extra>',
            text=hotspots_df['residue'],
            name='Binding Frequency'
        ))
        
        fig.update_layout(
            title='Protein Binding Hotspots (All Chains)',
            xaxis_title='Residue Position',
            yaxis_title='Binding Frequency (%)',
            height=400,
            template='plotly', paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            hovermode='closest',
            bargap=0.1,
            xaxis=dict(zerolinecolor='#808080', gridcolor='#e0e0e0'),
            yaxis=dict(zerolinecolor='#808080', gridcolor='#e0e0e0')
        )
        
        return fig


def create_mol_viewer_html(pdb_file, width=800, height=600, 
                          protein_style='cartoon', protein_color='cyan',
                          dna_style='stick', show_surface=False, 
                          surface_opacity=0.5, zoom_level=1.0, color_by_sasa=False,
                          sasa_min=0, sasa_max=100):
    """
    Create py3Dmol HTML for structure viewing with ligand-centered camera
    
    Parameters:
    -----------
    pdb_file : str
        Path to PDB file
    width : int
        Viewer width in pixels
    height : int
        Viewer height in pixels
    protein_style : str
        Style for protein: 'cartoon', 'stick', 'sphere', 'line'
    protein_color : str
        Color for protein representation (or 'sasa' for ΔSASA coloring)
    dna_style : str
        Style for DNA: 'stick', 'sphere', 'line', 'cartoon'
    show_surface : bool
        Show protein surface
    surface_opacity : float
        Surface opacity (0-1)
    zoom_level : float
        Zoom multiplier (1.0 = default)
    color_by_sasa : bool
        If True, color protein by B-factor (ΔSASA values)
    
    Returns:
    --------
    str : HTML string for embedding
    """
    # Read PDB file
    with open(pdb_file, 'r') as f:
        pdb_data = f.read()
    
    # Create viewer
    view = py3Dmol.view(width=width, height=height)
    view.addModel(pdb_data, 'pdb')
    
    # Style protein
    protein_sel = {'and': [{'not': {'resn': ['DA', 'DT', 'DG', 'DC', 'A', 'T', 'G', 'C', 'U']}}]}
    
    # Determine if we're using a colorscheme (chain, spectrum, etc.) vs solid color
    using_colorscheme = False
    show_sas_surface = False
    
    # Handle SASA/surface accessibility visualization
    if color_by_sasa or protein_color == 'sasa':
        # For SASA visualization, color by B-factor (which contains ΔSASA values)
        # Use a gradient from blue (low/exposed) to red (high/buried)
        show_sas_surface = True
        using_colorscheme = False
        
        # Color protein by B-factor using gradient with dynamic range
        # Note: Using 'rwb' (red-white-blue) gradient
        # Blue (low) = exposed residues, Red (high) = buried residues
        bfactor_style = {
            'colorscheme': {
                'prop': 'b',  # B-factor property
                'gradient': 'rwb',  # Red-White-Blue gradient
                'min': sasa_min,
                'max': sasa_max
            }
        }
        
        if protein_style == 'cartoon':
            view.setStyle(protein_sel, {'cartoon': bfactor_style})
        elif protein_style == 'stick':
            view.setStyle(protein_sel, {'stick': bfactor_style})
        elif protein_style == 'sphere':
            view.setStyle(protein_sel, {'sphere': bfactor_style})
        elif protein_style == 'line':
            view.setStyle(protein_sel, {'line': bfactor_style})
    elif protein_color == 'chain':
        # Color by chain - use py3Dmol's built-in chain coloring
        using_colorscheme = True
        if protein_style == 'cartoon':
            view.setStyle(protein_sel, {'cartoon': {'colorscheme': 'chain'}})
        elif protein_style == 'stick':
            view.setStyle(protein_sel, {'stick': {'colorscheme': 'chain'}})
        elif protein_style == 'sphere':
            view.setStyle(protein_sel, {'sphere': {'colorscheme': 'chain'}})
        elif protein_style == 'line':
            view.setStyle(protein_sel, {'line': {'colorscheme': 'chain'}})
    else:
        # Use solid color
        if protein_style == 'cartoon':
            view.setStyle(protein_sel, {'cartoon': {'color': protein_color}})
        elif protein_style == 'stick':
            view.setStyle(protein_sel, {'stick': {'color': protein_color}})
        elif protein_style == 'sphere':
            view.setStyle(protein_sel, {'sphere': {'color': protein_color}})
        elif protein_style == 'line':
            view.setStyle(protein_sel, {'line': {'color': protein_color}})
    
    # Add SAS surface for solvent accessibility visualization
    if show_sas_surface:
        # Add surface colored by B-factor (ΔSASA values) with dynamic range
        view.addSurface(py3Dmol.VDW, {
            'opacity': 0.85,
            'colorscheme': {
                'prop': 'b',  # B-factor property
                'gradient': 'rwb',  # Red-White-Blue gradient
                'min': sasa_min,
                'max': sasa_max
            }
        }, protein_sel)
    
    # Add regular surface if requested (and not showing SAS)
    elif show_surface:
        if protein_style == 'cartoon' and using_colorscheme:
            # Use semi-transparent white surface for cartoon+colorscheme
            # This lets the cartoon ribbons with their colors show through
            view.addSurface(py3Dmol.VDW, {'opacity': surface_opacity, 'color': 'white'}, protein_sel)
        elif protein_color == 'chain':
            # For chain coloring (non-cartoon), we can't color surface by chain in py3Dmol
            # So use white transparent surface to avoid confusion
            view.addSurface(py3Dmol.VDW, {'opacity': surface_opacity, 'color': 'white'}, protein_sel)
        else:
            # For solid colors, match the protein color
            view.addSurface(py3Dmol.VDW, {'opacity': surface_opacity, 'color': protein_color}, protein_sel)
    
    # Style DNA/RNA
    dna_sel = {'resn': ['DA', 'DT', 'DG', 'DC', 'A', 'T', 'G', 'C', 'U']}
    
    if dna_style == 'stick':
        view.setStyle(dna_sel, {'stick': {'radius': 0.3, 'colorscheme': 'nucleicAcidColorscheme'}})
    elif dna_style == 'sphere':
        view.setStyle(dna_sel, {'sphere': {'colorscheme': 'nucleicAcidColorscheme'}})
    elif dna_style == 'line':
        view.setStyle(dna_sel, {'line': {'colorscheme': 'nucleicAcidColorscheme'}})
    elif dna_style == 'cartoon':
        view.setStyle(dna_sel, {'cartoon': {'colorscheme': 'nucleicAcidColorscheme'}})
    
    # Center view on nucleic acid (ligand) with zoom level
    view.zoomTo(dna_sel, zoom_level * 1.0)
    
    # Don't set background - let it be transparent, CSS will handle it
    # (py3Dmol will use default which we can override with CSS)
    
    return view._make_html()


def create_scatter_multimethod(df, distance_matrix, method='mds'):
    """
    Create interactive scatter plot with multiple dimensionality reduction methods
    
    Parameters:
    -----------
    df : pd.DataFrame
        Interface statistics DataFrame
    distance_matrix : np.ndarray
        Distance matrix for projection
    method : str
        Dimensionality reduction method: 'mds', 'tsne', or 'pca'
    
    Returns:
    --------
    plotly.graph_objects.Figure
    """
    if distance_matrix.shape[0] <= 2:
        coords_2d = np.column_stack([np.arange(distance_matrix.shape[0]), np.zeros(distance_matrix.shape[0])])
    elif method == 'mds':
        print(f"Computing MDS projection...")
        mds = MDS(n_components=2, dissimilarity='precomputed', random_state=42, n_init=1, max_iter=300)
        coords_2d = mds.fit_transform(distance_matrix)
    elif method == 'tsne':
        print(f"Computing t-SNE projection...")
        # t-SNE with precomputed metric requires init='random' (not 'pca')
        tsne = TSNE(n_components=2, metric='precomputed', random_state=42, 
                    perplexity=min(30, distance_matrix.shape[0]-1),
                    init='random')  # FIX: Must use 'random' init with precomputed metric
        coords_2d = tsne.fit_transform(distance_matrix)
    elif method == 'pca':
        print(f"Computing PCA projection (on distance matrix)...")
        pca = PCA(n_components=2, random_state=42)
        coords_2d = pca.fit_transform(distance_matrix)
    else:
        raise ValueError(f"Unknown method: {method}")
    
    print(f"✓ {method.upper()} complete. Coords range: X=[{coords_2d[:, 0].min():.2f}, {coords_2d[:, 0].max():.2f}], Y=[{coords_2d[:, 1].min():.2f}, {coords_2d[:, 1].max():.2f}]")
    
    # Create hover text
    hover_text = []
    for idx, row in df.iterrows():
        text = f"<b>{row['structure']}</b><br>"
        text += f"Cluster: {row['cluster']}<br>"
        text += f"Protein residues: {row['n_protein_residues']}<br>"
        if len(row['protein_residues']) > 50:
            text += f"Interface: {row['protein_residues'][:47]}..."
        else:
            text += f"Interface: {row['protein_residues']}"
        hover_text.append(text)
    
    # Color map for clusters
    cluster_colors = {}
    unique_clusters = sorted(df['cluster'].unique())
    color_palette = px.colors.qualitative.Plotly
    for i, cluster_id in enumerate(unique_clusters):
        if cluster_id == -1:
            cluster_colors[cluster_id] = '#888888'  # Gray for noise
        else:
            cluster_colors[cluster_id] = color_palette[i % len(color_palette)]
    
    df['color'] = df['cluster'].map(cluster_colors)
    
    # Create figure
    fig = go.Figure()
    
    for cluster_id in unique_clusters:
        mask = df['cluster'] == cluster_id
        cluster_df = df[mask]
        cluster_coords = coords_2d[mask]
        cluster_hover = [h for h, m in zip(hover_text, mask) if m]
        
        label = f"Cluster {cluster_id}" if cluster_id != -1 else "Noise"
        
        fig.add_trace(go.Scatter(
            x=cluster_coords[:, 0],
            y=cluster_coords[:, 1],
            mode='markers',
            name=label,
            marker=dict(
                size=10,
                color=cluster_colors[cluster_id],
                line=dict(width=1, color='white')
            ),
            text=cluster_hover,
            hovertemplate='%{text}<extra></extra>'
        ))
    
    method_name = {'mds': 'MDS', 'tsne': 't-SNE', 'pca': 'PCA'}[method]
    fig.update_layout(
        title=f'Cluster Visualization ({method_name} Projection)',
        xaxis_title=f'{method_name} Component 1',
        yaxis_title=f'{method_name} Component 2',
        hovermode='closest',
        showlegend=True,
        height=600,
        template='plotly', paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        xaxis=dict(zerolinecolor='#808080', gridcolor='#e0e0e0'),
        yaxis=dict(zerolinecolor='#808080', gridcolor='#e0e0e0')
    )
    
    return fig


def create_distance_heatmap(distance_matrix, labels, metric_name='Distance'):
    """
    Create interactive heatmap of distance matrix
    
    Parameters:
    -----------
    distance_matrix : np.ndarray
        Distance matrix
    labels : array-like
        Cluster labels for each structure
    metric_name : str
        Name of the distance metric
    
    Returns:
    --------
    plotly.graph_objects.Figure
    """
    # Sort by cluster for better visualization
    sorted_indices = np.argsort(labels)
    sorted_matrix = distance_matrix[sorted_indices][:, sorted_indices]
    sorted_labels = np.array(labels)[sorted_indices]
    
    # Create hover text with cluster info
    hover_text = []
    for i in range(len(sorted_labels)):
        row_text = []
        for j in range(len(sorted_labels)):
            row_text.append(
                f"Structure {i} (Cluster {sorted_labels[i]}) vs<br>"
                f"Structure {j} (Cluster {sorted_labels[j]})<br>"
                f"{metric_name}: {sorted_matrix[i,j]:.3f}"
            )
        hover_text.append(row_text)
    
    fig = go.Figure(data=go.Heatmap(
        z=sorted_matrix,
        text=hover_text,
        hovertemplate='%{text}<extra></extra>',
        colorscale='Viridis',
        colorbar=dict(title=metric_name)
    ))
    
    fig.update_layout(
        title=f'{metric_name} Matrix (sorted by cluster)',
        xaxis_title='Structure Index',
        yaxis_title='Structure Index',
        width=700,
        height=700,
        paper_bgcolor='rgba(0,0,0,0)', 
        plot_bgcolor='rgba(0,0,0,0)',
        xaxis=dict(scaleanchor='y', scaleratio=1, constrain='domain'),
        yaxis=dict(scaleanchor='x', constrain='domain'),
        margin=dict(l=60, r=60, t=80, b=60)
    )
    
    return fig


def create_cluster_size_distribution(labels):
    """
    Create bar chart of cluster size distribution
    
    Parameters:
    -----------
    labels : array-like
        Cluster labels
    
    Returns:
    --------
    plotly.graph_objects.Figure
    """
    import pandas as pd
    
    cluster_counts = pd.Series(labels).value_counts().sort_index()
    
    colors = ['#888888' if idx == -1 else '#1f77b4' for idx in cluster_counts.index]
    labels_text = [f"Noise" if idx == -1 else f"Cluster {idx}" for idx in cluster_counts.index]
    
    fig = go.Figure(data=[
        go.Bar(
            x=labels_text,
            y=cluster_counts.values,
            marker_color=colors,
            text=cluster_counts.values,
            textposition='auto',
        )
    ])
    
    fig.update_layout(
        title='Cluster Size Distribution',
        xaxis_title='Cluster',
        yaxis_title='Number of Structures',
        height=400,
        template='plotly', paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        showlegend=False,
        xaxis=dict(zerolinecolor='#808080', gridcolor='#e0e0e0'),
        yaxis=dict(zerolinecolor='#808080', gridcolor='#e0e0e0')
    )
    
    return fig


def create_knn_distance_plot(distance_matrix, k=4, eps=None):
    """
    Create k-NN distance plot for DBSCAN eps optimization
    
    The "elbow" in this plot suggests a good eps value.
    
    Parameters:
    -----------
    distance_matrix : np.ndarray
        Distance matrix
    k : int
        Number of nearest neighbors (typically min_samples)
    eps : float, optional
        Current eps value to show as reference line
    
    Returns:
    --------
    plotly.graph_objects.Figure
    """
    n = distance_matrix.shape[0]
    
    # For each point, find the k-th nearest neighbor distance
    knn_distances = []
    for i in range(n):
        # Get all distances from point i, excluding self (distance 0)
        distances = distance_matrix[i, :]
        distances = distances[distances > 0]  # Remove self-distance
        
        if distances.shape[0] >= k:
            # Sort and get k-th nearest neighbor
            sorted_dist = np.sort(distances)
            knn_distances.append(sorted_dist[k-1])
        else:
            # Not enough neighbors
            knn_distances.append(np.nan)
    
    # Sort k-NN distances in descending order
    knn_distances = np.array(knn_distances)
    knn_distances = knn_distances[~np.isnan(knn_distances)]
    knn_distances_sorted = np.sort(knn_distances)[::-1]
    
    # Create plot
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        y=knn_distances_sorted,
        mode='lines+markers',
        marker=dict(size=4, color='#1f77b4'),
        line=dict(color='#1f77b4', width=2),
        name=f'{k}-NN Distance',
        hovertemplate='Point: %{x}<br>Distance: %{y:.3f}<extra></extra>'
    ))
    
    # Add eps reference line if provided
    if eps is not None:
        fig.add_hline(
            y=eps, 
            line_dash="dash", 
            line_color="red",
            annotation_text=f"Current eps = {eps:.3f}",
            annotation_position="right"
        )
    
    fig.update_layout(
        title=f'{k}-Nearest Neighbor Distance Graph<br><sub>The "elbow" suggests optimal eps value for DBSCAN</sub>',
        xaxis_title='Points (sorted by distance)',
        yaxis_title=f'{k}-NN Distance',
        height=450,
        template='plotly', paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        hovermode='closest',
        xaxis=dict(zerolinecolor='#808080', gridcolor='#e0e0e0'),
        yaxis=dict(zerolinecolor='#808080', gridcolor='#e0e0e0')
    )
    
    return fig
