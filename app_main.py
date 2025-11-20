#!/usr/bin/env python3
"""
ClustalDM - Main Interactive Application
Strategy: Compute both RMSD + Jaccard, cluster by Jaccard only, use RMSD as QC
"""

import os
import sys
from pathlib import Path
import warnings

# Suppress joblib resource tracker warnings (harmless cleanup warnings from sklearn)
warnings.filterwarnings('ignore', category=UserWarning, module='joblib')

print("Loading dependencies...")
try:
    from shiny import App, ui, render, reactive
    import pandas as pd
    import numpy as np
    print("✓ Shiny and data libraries loaded")
except ImportError as e:
    print(f"✗ Import failed: {e}")
    sys.exit(1)

# Import modular components
try:
    from core import PDBClusterer, find_pdb_files, InterfaceAnalyzer
    from visualization import (
        create_scatter_multimethod,
        create_hotspot_histogram,
        create_mol_viewer_html,
        create_distance_heatmap,
        create_cluster_size_distribution,
        create_knn_distance_plot
    )
    print("✓ Core and visualization modules loaded")
except ImportError as e:
    print(f"✗ Module import failed: {e}")
    sys.exit(1)

print("\nAll imports successful! Starting app...\n")

# Global state
clust = None
pdb_dir_path = None


# UI Definition
app_ui = ui.page_fluid(
    # Add Plotly.js
    ui.head_content(
        ui.HTML('<script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>'),
        ui.tags.style("""
            /* Dark mode theme */
            body {
                background-color: #1a1a1a !important;
                color: #e0e0e0 !important;
            }
            
            * {
                color: #e0e0e0;
            }
            
            .container-fluid {
                background-color: #1a1a1a !important;
                color: #e0e0e0 !important;
            }
            
            .well, .card {
                background-color: #2d2d2d !important;
                border: 1px solid #404040 !important;
                color: #e0e0e0 !important;
            }
            
            .card-header {
                background-color: #353535 !important;
                border-bottom: 1px solid #404040 !important;
                color: #ffffff !important;
            }
            
            .sidebar {
                background-color: #252525 !important;
                border-right: 1px solid #404040 !important;
                color: #e0e0e0 !important;
            }
            
            h1, h2, h3, h4, h5, h6, p, span, div, label {
                color: #e0e0e0 !important;
            }
            
            .nav-tabs {
                border-bottom: 1px solid #404040 !important;
            }
            
            .nav-tabs .nav-link {
                background-color: #2d2d2d !important;
                border: 1px solid #404040 !important;
                color: #b0b0b0 !important;
            }
            
            .nav-tabs .nav-link:hover {
                background-color: #3d3d3d !important;
                color: #ffffff !important;
            }
            
            .nav-tabs .nav-link.active {
                background-color: #1a1a1a !important;
                border-bottom-color: transparent !important;
                color: #ffffff !important;
            }
            
            input[type="text"], input[type="number"], select, textarea {
                background-color: #2d2d2d !important;
                border: 1px solid #404040 !important;
                color: #e0e0e0 !important;
            }
            
            input[type="text"]:focus, input[type="number"]:focus, select:focus {
                background-color: #353535;
                border-color: #5a9fd4;
                color: #ffffff;
            }
            
            .btn-primary {
                background-color: #5a9fd4;
                border-color: #4a8fc4;
            }
            
            .btn-primary:hover {
                background-color: #4a8fc4;
                border-color: #3a7fb4;
            }
            
            .btn-outline-secondary {
                background-color: #2d2d2d;
                border-color: #404040;
                color: #b0b0b0;
            }
            
            .btn-outline-secondary:hover {
                background-color: #3d3d3d;
                color: #ffffff;
            }
            
            .shiny-notification {
                background-color: #2d2d2d !important;
                border: 1px solid #404040 !important;
                color: #e0e0e0 !important;
            }
            
            pre {
                background-color: #1a1a1a !important;
                border: 1px solid #404040 !important;
                color: #00ff00 !important;
            }
            
            /* DataGrid/Table styling */
            .shiny-data-grid {
                background-color: #2d2d2d !important;
            }
            
            .shiny-data-grid th {
                background-color: #4a5568 !important;
                color: #ffffff !important;
                border-color: #404040 !important;
            }
            
            .shiny-data-grid td {
                background-color: #2d2d2d !important;
                color: #e0e0e0 !important;
                border-color: #404040 !important;
            }
            
            .shiny-data-grid tr:hover {
                background-color: #3d3d3d !important;
            }
            
            /* Plotly with transparent backgrounds + default template - CSS controls bg/text/gridlines */
            .plotly-graph-div,
            .js-plotly-plot {
                background-color: #1a1a1a;
            }
            
            /* Dark mode: make text light */
            .js-plotly-plot text {
                fill: #e0e0e0 !important;
            }
            
            /* Dark mode: hover labels */
            .js-plotly-plot .hoverlayer .hovertext,
            .js-plotly-plot .hoverlayer text {
                fill: #212529 !important;
            }
            
            .js-plotly-plot .hoverlayer path {
                fill: #ffffff !important;
                stroke: #cccccc !important;
            }
            
            /* Dark mode: make gridlines visible */
            .js-plotly-plot .gridlayer line,
            .js-plotly-plot .gridlayer path {
                stroke: #404040 !important;
            }
            
            /* Dark mode: zero lines AND axis borders */
            .js-plotly-plot .zerolinelayer line,
            .js-plotly-plot line.xlines-above,
            .js-plotly-plot line.ylines-above,
            .js-plotly-plot .xlines-below line,
            .js-plotly-plot .ylines-below line,
            .js-plotly-plot .overaxes-above line {
                stroke: #808080 !important;
            }
            
            /* Dark mode: catch all for axis elements */
            .js-plotly-plot g.xaxislayer-above path,
            .js-plotly-plot g.yaxislayer-above path,
            .js-plotly-plot g.xaxislayer-above line,
            .js-plotly-plot g.yaxislayer-above line {
                stroke: #808080 !important;
            }
            
            /* Dark mode: catch-all for any white lines/paths */
            .js-plotly-plot line[stroke="white"],
            .js-plotly-plot line[stroke="#ffffff"],
            .js-plotly-plot line[stroke="rgb(255, 255, 255)"],
            .js-plotly-plot path[stroke="white"],
            .js-plotly-plot path[stroke="#ffffff"],
            .js-plotly-plot path[stroke="rgb(255, 255, 255)"] {
                stroke: #808080 !important;
            }
            
            /* 3Dmol viewer dark mode */
            canvas {
                background-color: #1a1a1a !important;
            }
            
            .viewer_3Dmoljs {
                background-color: #1a1a1a !important;
            }
            
            .viewer_3Dmoljs canvas {
                background-color: #1a1a1a !important;
            }
            
            .text-primary {
                color: #5a9fd4 !important;
            }
            
            .text-info {
                color: #4dd4f1 !important;
            }
            
            .text-success {
                color: #6abf69 !important;
            }
            
            .text-warning {
                color: #f9ca24 !important;
            }
            
            .text-danger {
                color: #e76f51 !important;
            }
            
            /* Light mode overrides when active */
            body.light-mode {
                background-color: #ffffff !important;
                color: #212529 !important;
            }
            
            body.light-mode * {
                color: #212529 !important;
            }
            
            /* Light mode colored text - keep colors visible */
            body.light-mode .text-primary {
                color: #007bff !important;
            }
            
            body.light-mode .text-info {
                color: #17a2b8 !important;
            }
            
            body.light-mode .text-success {
                color: #28a745 !important;
            }
            
            body.light-mode .text-warning {
                color: #ffc107 !important;
            }
            
            body.light-mode .text-danger {
                color: #dc3545 !important;
            }
            
            body.light-mode .container-fluid {
                background-color: #ffffff !important;
            }
            
            body.light-mode .well, body.light-mode .card {
                background-color: #f8f9fa !important;
                border: 1px solid #dee2e6 !important;
                color: #212529 !important;
            }
            
            body.light-mode .card-header {
                background-color: #e9ecef !important;
                border-bottom: 1px solid #dee2e6 !important;
                color: #212529 !important;
            }
            
            body.light-mode .sidebar {
                background-color: #f8f9fa !important;
                border-right: 1px solid #dee2e6 !important;
                color: #212529 !important;
            }
            
            body.light-mode h1, body.light-mode h2, body.light-mode h3, body.light-mode h4, body.light-mode h5, body.light-mode h6, 
            body.light-mode p, body.light-mode span, body.light-mode div, body.light-mode label {
                color: #212529 !important;
            }
            
            body.light-mode .nav-tabs {
                border-bottom: 1px solid #dee2e6 !important;
            }
            
            body.light-mode .nav-tabs .nav-link {
                background-color: #f8f9fa !important;
                border: 1px solid #dee2e6 !important;
                color: #495057 !important;
            }
            
            body.light-mode .nav-tabs .nav-link:hover {
                background-color: #e9ecef !important;
                color: #212529 !important;
            }
            
            body.light-mode .nav-tabs .nav-link.active {
                background-color: #ffffff !important;
                border-bottom-color: transparent !important;
                color: #212529 !important;
            }
            
            body.light-mode input[type="text"], body.light-mode input[type="number"], body.light-mode select, body.light-mode textarea {
                background-color: #ffffff !important;
                border: 1px solid #ced4da !important;
                color: #212529 !important;
            }
            
            body.light-mode input[type="text"]:focus, body.light-mode input[type="number"]:focus, body.light-mode select:focus {
                background-color: #ffffff !important;
                border-color: #80bdff !important;
                color: #212529 !important;
            }
            
            body.light-mode .btn-primary {
                background-color: #007bff !important;
                border-color: #007bff !important;
                color: #ffffff !important;
            }
            
            body.light-mode .btn-outline-secondary {
                background-color: #ffffff !important;
                border-color: #6c757d !important;
                color: #6c757d !important;
            }
            
            body.light-mode .shiny-notification {
                background-color: #ffffff !important;
                border: 1px solid #dee2e6 !important;
                color: #212529 !important;
            }
            
            body.light-mode .shiny-data-grid {
                background-color: #ffffff !important;
            }
            
            body.light-mode .shiny-data-grid th {
                background-color: #e9ecef !important;
                color: #212529 !important;
                border-color: #dee2e6 !important;
            }
            
            body.light-mode .shiny-data-grid td {
                background-color: #ffffff !important;
                color: #212529 !important;
                border-color: #dee2e6 !important;
            }
            
            body.light-mode .shiny-data-grid tr:hover {
                background-color: #f8f9fa !important;
            }
            
            body.light-mode pre {
                background-color: #f8f9fa !important;
                border: 1px solid #dee2e6 !important;
                color: #28a745 !important;
            }
            
            /* Light mode Plotly - override bg, text, and gridlines */
            body.light-mode .plotly-graph-div,
            body.light-mode .js-plotly-plot {
                background-color: #ffffff !important;
            }
            
            /* Light mode: make text dark */
            body.light-mode .js-plotly-plot text {
                fill: #212529 !important;
            }
            
            /* Light mode: hover labels - keep them readable */
            body.light-mode .js-plotly-plot .hoverlayer .hovertext,
            body.light-mode .js-plotly-plot .hoverlayer text {
                fill: #212529 !important;
            }
            
            body.light-mode .js-plotly-plot .hoverlayer path {
                fill: #ffffff !important;
                stroke: #666666 !important;
            }
            
            /* Light mode: make gridlines visible on white */
            body.light-mode .js-plotly-plot .gridlayer line,
            body.light-mode .js-plotly-plot .gridlayer path {
                stroke: #d0d0d0 !important;
            }
            
            /* Light mode: zero lines AND axis borders */
            body.light-mode .js-plotly-plot .zerolinelayer line,
            body.light-mode .js-plotly-plot line.xlines-above,
            body.light-mode .js-plotly-plot line.ylines-above,
            body.light-mode .js-plotly-plot .xlines-below line,
            body.light-mode .js-plotly-plot .ylines-below line,
            body.light-mode .js-plotly-plot .overaxes-above line {
                stroke: #606060 !important;
            }
            
            /* Light mode: catch all for axis elements */
            body.light-mode .js-plotly-plot g.xaxislayer-above path,
            body.light-mode .js-plotly-plot g.yaxislayer-above path,
            body.light-mode .js-plotly-plot g.xaxislayer-above line,
            body.light-mode .js-plotly-plot g.yaxislayer-above line {
                stroke: #606060 !important;
            }
            
            body.light-mode canvas {
                background-color: #ffffff !important;
            }
            
            body.light-mode .viewer_3Dmoljs {
                background-color: #ffffff !important;
            }
            
            /* Theme toggle button */
            #theme_toggle {
                position: fixed;
                top: 10px;
                right: 20px;
                z-index: 9999;
                border-radius: 20px;
                padding: 8px 16px;
                font-size: 16px;
            }
            
            /* Structure info box - adapt to theme */
            #structure_info > div {
                background-color: #2d2d2d !important;
                border-left-color: #5a9fd4 !important;
            }
            
            #structure_info > div * {
                color: #e0e0e0 !important;
            }
            
            body.light-mode #structure_info > div {
                background-color: #f8f9fa !important;
                border-left-color: #0d6efd !important;
            }
            
            body.light-mode #structure_info > div * {
                color: #212529 !important;
            }
            
            body.light-mode #structure_info > div span {
                color: #0d6efd !important;
            }
        """),
        ui.tags.script("""
            // Check system preference on load
            function getSystemTheme() {
                return window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
            }
            
            // Apply theme
            function applyTheme(theme) {
                if (theme === 'light') {
                    document.body.classList.add('light-mode');
                } else {
                    document.body.classList.remove('light-mode');
                }
                localStorage.setItem('theme', theme);
                
                // Update button text
                const btn = document.getElementById('theme_toggle');
                if (btn) {
                    btn.textContent = theme === 'dark' ? '☀️ Light' : '🌙 Dark';
                }
            }
            
            // Initialize theme from localStorage or system preference
            window.addEventListener('DOMContentLoaded', function() {
                const savedTheme = localStorage.getItem('theme') || getSystemTheme();
                applyTheme(savedTheme);
            });
            
            // Listen for theme changes WITHOUT reload
            Shiny.addCustomMessageHandler('theme-change', function(message) {
                applyTheme(message.theme);
            });
        """)
    ),
    # Header with title and theme toggle
    ui.div(
        ui.h1("🧬 ClustalDM - Interactive Clustering Analysis", style="display: inline-block; margin: 20px;"),
        ui.input_action_button("theme_toggle", "🌙 Dark", class_="btn btn-sm btn-outline-secondary"),
        style="position: relative;"
    ),
    
    ui.layout_sidebar(
        ui.sidebar(
            ui.h4("Configuration"),
            ui.div(
                ui.input_text("pdb_dir", "PDB Directory:", 
                             value="",
                             placeholder="/path/to/pdb/files"),
                ui.input_action_button("browse_dir", "📁 Browse...", 
                                      class_="btn-sm btn-outline-secondary",
                                      style="margin-top: 5px; margin-bottom: 10px;"),
                style="margin-bottom: 10px;"
            ),
            ui.input_text("filter_pattern", "Filename Filter:", 
                         value="model",
                         placeholder="e.g., model"),
            ui.input_text("motif_residues", "Motif Residues (optional):", 
                         value="",
                         placeholder="e.g., A:10-20,B:30-35"),
            ui.tags.small("Format: Chain:Start-End, comma-separated", 
                         style="color: #6c757d; display: block; margin-top: -5px; margin-bottom: 5px;"),
            ui.input_radio_buttons(
                "sasa_mode",
                "ΔSASA Calculation:",
                choices={
                    "combined": "Combined (Total Interface)",
                    "split": "Split by Chains"
                },
                selected="combined"
            ),
            ui.tags.small("Split mode calculates ΔSASA for each chain separately", 
                         style="color: #6c757d; display: block; margin-top: -5px; margin-bottom: 10px;"),
            ui.hr(),
            ui.h5("Clustering (Jaccard)"),
            ui.input_slider("eps", "DBSCAN eps:", 
                           min=0.1, max=1.0, value=0.3, step=0.05),
            ui.input_slider("min_samples", "DBSCAN min_samples:", 
                           min=2, max=10, value=2, step=1),
            ui.hr(),
            ui.input_action_button("run_clustering", "🚀 Run Analysis", class_="btn-primary"),
            ui.hr(),
            ui.h5("Status"),
            ui.output_text_verbatim("status"),
            width=320
        ),
        
        ui.navset_tab(
            ui.nav_panel(
                "📊 Overview",
                # Summary cards - 3 column layout
                ui.row(
                    ui.column(4,
                        ui.card(
                            ui.card_header("Cluster Summary"),
                            ui.output_ui("cluster_summary_cards")
                        )
                    ),
                    ui.column(4,
                        ui.card(
                            ui.card_header("Quality Metrics - Structure"),
                            ui.output_ui("structure_quality_cards")
                        )
                    ),
                    ui.column(4,
                        ui.card(
                            ui.card_header("Quality Metrics - Interface"),
                            ui.output_ui("interface_quality_cards")
                        )
                    )
                ),
                ui.hr(),
                ui.card(
                    ui.card_header("Cluster Summary Table with RMSD QC"),
                    ui.output_data_frame("cluster_summary_table")
                ),
                ui.hr(),
                ui.card(
                    ui.card_header("Cluster Size Distribution"),
                    ui.output_ui("cluster_size_plot")
                ),
                ui.hr(),
                ui.card(
                    ui.card_header("K-NN Distance Graph (DBSCAN eps Optimization)"),
                    ui.output_ui("knn_distance_plot")
                ),
                ui.hr(),
                ui.card(
                    ui.card_header("Jaccard Distance Matrix"),
                    ui.output_ui("jaccard_heatmap")
                ),
                ui.hr(),
                ui.card(
                    ui.card_header("RMSD Distance Matrix"),
                    ui.output_ui("rmsd_heatmap")
                )
            ),
            ui.nav_panel(
                "📊 Interactive Maps",
                ui.layout_sidebar(
                    ui.sidebar(
                        ui.h5("Visualization Method"),
                        ui.input_radio_buttons(
                            "scatter_method",
                            "Dimensionality Reduction:",
                            choices={
                                "mds": "MDS (Multidimensional Scaling)",
                                "tsne": "t-SNE (t-Distributed Stochastic Neighbor Embedding)",
                                "pca": "PCA (Principal Component Analysis)"
                            },
                            selected="mds"
                        ),
                        ui.hr(),
                        ui.markdown("""
                        **Method Comparison:**
                        - **MDS**: Preserves pairwise distances (best for distance matrices)
                        - **t-SNE**: Emphasizes local structure, reveals clusters
                        - **PCA**: Linear projection, fast but may miss non-linear patterns
                        """),
                        width=300
                    ),
                    ui.card(
                        ui.card_header("Jaccard Distance Clustering"),
                        ui.output_ui("interactive_scatter")
                    )
                )
            ),
            ui.nav_panel(
                "🔥 Binding Hotspots",
                ui.card(
                    ui.card_header("Consensus Residues by Cluster"),
                    ui.output_data_frame("consensus_residues_table")
                ),
                ui.hr(),
                ui.card(
                    ui.card_header("All Chains Combined (Color-coded: Red=A, Blue=B)"),
                    ui.output_ui("hotspot_plot_combined")
                ),
                ui.hr(),
                ui.card(
                    ui.card_header("Per-Chain Hotspot Analysis"),
                    ui.output_ui("hotspot_plots_by_chain")
                ),
                ui.hr(),
                ui.output_ui("hotspot_note"),
                ui.hr(),
                ui.card(
                    ui.card_header("Per-Cluster Hotspot Analysis"),
                    ui.input_select("cluster_select_hotspot", "Select Cluster:", choices=[], width="300px"),
                    ui.output_ui("cluster_hotspot_plot")
                ),
                ui.hr(),
                ui.card(
                    ui.card_header("Hotspot Data"),
                    ui.output_data_frame("hotspot_table")
                )
            ),
            ui.nav_panel(
                "📋 Structure Details",
                ui.card(
                    ui.card_header("Interface statistics for all structures"),
                    ui.output_data_frame("stats_table")
                )
            ),
            ui.nav_panel(
                "🔬 3D Viewer",
                ui.layout_sidebar(
                    ui.sidebar(
                        ui.h5("Display Settings"),
                        ui.input_select("structure_select", "Structure:", choices=[], width="100%"),
                        ui.hr(),
                        ui.input_select("protein_style", "Protein Style:", 
                                       choices=["cartoon", "stick", "sphere", "line"],
                                       selected="cartoon"),
                        ui.input_select("protein_color", "Protein Color:",
                                       choices={"cyan": "Cyan", "gray": "Gray", "green": "Green", 
                                               "blue": "Blue", "purple": "Purple", 
                                               "chain": "By Chain", "sasa": "Surface Accessibility"},
                                       selected="cyan"),
                        ui.p("Select 'By Chain' to color each chain differently, or 'Surface Accessibility' to show solvent-exposed (red) vs buried (blue) residues (SASA)", 
                             style="font-size: 0.85em; color: #666; margin-top: 5px;"),
                        ui.input_select("dna_style", "DNA Style:",
                                       choices=["stick", "sphere", "line", "cartoon"],
                                       selected="stick"),
                        ui.input_checkbox("show_surface", "Show Surface", value=False),
                        ui.input_slider("surface_opacity", "Surface Opacity:",
                                       min=0.1, max=1.0, value=0.5, step=0.1),
                        ui.input_slider("zoom_level", "Zoom Level:",
                                       min=0.5, max=2.0, value=1.0, step=0.1),
                        width=280
                    ),
                    ui.card(
                        ui.card_header("Interactive 3D Structure Viewer"),
                        ui.output_ui("structure_info"),
                        ui.output_ui("structure_viewer")
                    )
                )
            ),
            ui.nav_panel(
                "💾 Export",
                ui.card(
                    ui.card_header("Export Results"),
                    ui.layout_sidebar(
                        ui.sidebar(
                            ui.h5("Export Options"),
                            ui.input_text("export_dir", "Output Directory:", 
                                         value="./results",
                                         placeholder="/path/to/output"),
                            ui.input_action_button("browse_export_dir", "📁 Browse...", 
                                                  class_="btn-sm btn-outline-secondary",
                                                  style="margin-top: 5px; margin-bottom: 15px;"),
                            ui.hr(),
                            ui.h6("Data to Export:"),
                            ui.input_checkbox("export_cluster_info", "Cluster Information", value=True),
                            ui.input_checkbox("export_stats_table", "Structure Statistics", value=True),
                            ui.input_checkbox("export_summary_table", "Cluster Summary", value=True),
                            ui.input_checkbox("export_rmsd_stats", "RMSD Statistics", value=True),
                            ui.input_checkbox("export_sasa_csv", "ΔSASA Results (CSV)", value=True),
                            ui.hr(),
                            ui.h6("Plots to Export:"),
                            ui.input_checkbox("export_cluster_plot", "Cluster Visualization", value=True),
                            ui.input_checkbox("export_size_dist", "Size Distribution", value=True),
                            ui.input_checkbox("export_knn_plot", "K-NN Distance Plot", value=True),
                            ui.input_checkbox("export_heatmaps", "Distance Heatmaps", value=True),
                            ui.hr(),
                            ui.input_action_button("do_export", "📥 Export Selected", class_="btn-success btn-block"),
                            width=280
                        ),
                        ui.div(
                            ui.h5("Export Status"),
                            ui.output_text_verbatim("export_status"),
                            style="padding: 20px;"
                        )
                    )
                )
            )
        )
    )
)


# Server Logic
def server(input, output, session):
    global clust, pdb_dir_path
    
    # Reactive values
    interface_stats = reactive.Value(None)
    hotspots = reactive.Value(None)
    cluster_summary = reactive.Value(None)
    rmsd_stats = reactive.Value(None)
    rmsd_matrix = reactive.Value(None)
    sasa_data = reactive.Value(None)  # ΔSASA results
    current_motif = reactive.Value(None)  # Store motif for SASA visualization
    analysis_complete = reactive.Value(False)  # Track if analysis is done
    status_log = reactive.Value([])  # NEW: Terminal-style output log
    current_theme = reactive.Value('dark')  # Track current theme
    export_status_msg = reactive.Value("Select files to export and click Export")  # Export status
    
    def log_status(message):
        """Add message to status log"""
        current_log = status_log.get()
        current_log.append(message)
        status_log.set(current_log)
    
    # Import visualization functions for export
    from visualization.interactive import (
        create_interactive_scatter,
        create_cluster_size_distribution,
        create_knn_distance_plot,
        create_distance_heatmap
    )
    
    @reactive.effect
    @reactive.event(input.theme_toggle)
    async def toggle_theme():
        """Toggle between light and dark themes - CSS only, no reload"""
        theme = current_theme.get()
        new_theme = 'light' if theme == 'dark' else 'dark'
        current_theme.set(new_theme)
        
        # Apply theme via CSS only (no page reload)
        await session.send_custom_message('theme-change', {'theme': new_theme})
    
    @reactive.effect
    @reactive.event(input.browse_dir)
    def handle_browse():
        """Open system directory browser using tkinter"""
        try:
            import tkinter as tk
            from tkinter import filedialog
            
            # Create a hidden root window
            root = tk.Tk()
            root.withdraw()
            root.attributes('-topmost', True)
            
            # Open directory dialog
            directory = filedialog.askdirectory(
                title="Select PDB Directory"
            )
            
            if directory:
                ui.update_text("pdb_dir", value=directory)
                ui.notification_show(f"Selected: {directory}", type="success", duration=3)
            
            root.destroy()
        except Exception as e:
            ui.notification_show(f"Browser error: {str(e)}", type="warning", duration=5)
    
    @reactive.effect
    @reactive.event(input.browse_export_dir)
    def handle_browse_export():
        """Open system directory browser for export directory"""
        try:
            import tkinter as tk
            from tkinter import filedialog
            
            root = tk.Tk()
            root.withdraw()
            root.attributes('-topmost', True)
            
            directory = filedialog.askdirectory(
                title="Select Export Directory"
            )
            
            if directory:
                ui.update_text("export_dir", value=directory)
                ui.notification_show(f"Export directory: {directory}", type="success", duration=3)
            
            root.destroy()
        except Exception as e:
            ui.notification_show(f"Browser error: {str(e)}", type="warning", duration=5)
    
    # Export handler
    @reactive.effect
    @reactive.event(input.do_export)
    def export_handler():
        """Export selected data and plots to directory"""
        import os
        import shutil
        from datetime import datetime
        
        print("🔥 EXPORT BUTTON CLICKED!")  # DEBUG
        ui.notification_show("Export button clicked!", type="message", duration=2)  # DEBUG
        print(f"Export dir: {input.export_dir()}")  # DEBUG
        
        # Set exporting status immediately
        export_status_msg.set("📦 Exporting... Please wait...")
        
        export_dir = input.export_dir().strip()
        if not export_dir:
            export_status_msg.set("⚠️ Please select an output directory")
            return
        
        if not analysis_complete.get():
            export_status_msg.set("⚠️ Run analysis first before exporting")
            return
        
        # Create directory if it doesn't exist
        os.makedirs(export_dir, exist_ok=True)
        
        # Track what was exported
        exported = []
        
        try:
            # Export data files if checked
            if input.export_cluster_info():
                # Generate cluster info text file
                info_path = os.path.join(export_dir, "cluster_info.txt")
                with open(info_path, 'w') as f:
                    f.write("=== CLUSTER INFORMATION ===\n\n")
                    unique_labels = sorted(set(clust.labels))
                    for label in unique_labels:
                        cluster_name = f"Cluster {label}" if label != -1 else "Noise"
                        members = [os.path.basename(clust.pdb_files[i]) for i, l in enumerate(clust.labels) if l == label]
                        f.write(f"{cluster_name}: {len(members)} structures\n")
                        for member in members:
                            f.write(f"  - {member}\n")
                        f.write("\n")
                exported.append("cluster_info.txt")
            
            if input.export_stats_table() and interface_stats.get() is not None:
                stats_path = os.path.join(export_dir, "cluster_statistics.csv")
                interface_stats.get().to_csv(stats_path, index=False)
                exported.append("cluster_statistics.csv")
            
            if input.export_summary_table() and cluster_summary.get() is not None:
                summary_path = os.path.join(export_dir, "cluster_summary.csv")
                cluster_summary.get().to_csv(summary_path, index=False)
                exported.append("cluster_summary.csv")
            
            if input.export_rmsd_stats() and rmsd_stats.get() is not None:
                rmsd_path = os.path.join(export_dir, "cluster_rmsd_summary.csv")
                rmsd_stats.get().to_csv(rmsd_path, index=False)
                exported.append("cluster_rmsd_summary.csv")
            
            # Export ΔSASA data CSV if available and checked
            if input.export_sasa_csv() and sasa_data.get() is not None:
                sasa_path = os.path.join(export_dir, "delta_sasa_results.csv")
                sasa_data.get().to_csv(sasa_path, index=False)
                exported.append("delta_sasa_results.csv")
            
            # Export plots if checked - regenerate them for export
            if input.export_cluster_plot() and clust is not None and interface_stats.get() is not None:
                fig = create_scatter_multimethod(
                    interface_stats.get(),
                    clust.distance_matrix,
                    method=input.scatter_method()
                )
                fig_path = os.path.join(export_dir, "cluster_visualization.png")
                fig.write_image(fig_path, width=1200, height=800)
                exported.append("cluster_visualization.png")
            
            if input.export_size_dist() and clust is not None:
                fig = create_cluster_size_distribution(clust.labels)
                fig_path = os.path.join(export_dir, "cluster_size_distribution.png")
                fig.write_image(fig_path, width=1000, height=600)
                exported.append("cluster_size_distribution.png")
            
            if input.export_knn_plot() and clust is not None:
                fig = create_knn_distance_plot(clust.distance_matrix, k=input.min_samples(), eps=input.eps())
                fig_path = os.path.join(export_dir, "knn_distance_plot.png")
                fig.write_image(fig_path, width=1000, height=600)
                exported.append("knn_distance_plot.png")
            
            if input.export_heatmaps() and clust is not None:
                # Export Jaccard heatmap
                jaccard_fig = create_distance_heatmap(
                    clust.distance_matrix,
                    clust.labels,
                    metric_name="Jaccard Distance"
                )
                fig_path = os.path.join(export_dir, "jaccard_heatmap.png")
                jaccard_fig.write_image(fig_path, width=1000, height=900)
                exported.append("jaccard_heatmap.png")
                
                # Export RMSD heatmap if available
                if rmsd_matrix() is not None:
                    rmsd_fig = create_distance_heatmap(
                        rmsd_matrix(),
                        clust.labels,
                        metric_name="RMSD Distance"
                    )
                    fig_path = os.path.join(export_dir, "rmsd_heatmap.png")
                    rmsd_fig.write_image(fig_path, width=1000, height=900)
                    exported.append("rmsd_heatmap.png")
            
            # Update status
            if exported:
                timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                status_msg = f"✅ Exported {len(exported)} files to {export_dir}\n[{timestamp}]\n\n" + "\n".join(f"  • {f}" for f in exported)
            else:
                status_msg = "⚠️ No files selected for export"
            
            export_status_msg.set(status_msg)
            
        except Exception as e:
            import traceback
            export_status_msg.set(f"❌ Export failed: {str(e)}\n\n{traceback.format_exc()}")
    
    # Export status output
    @output
    @render.text
    def export_status():
        if not analysis_complete.get():
            return "Run analysis first, then select files to export"
        return export_status_msg.get()
    
    @reactive.effect
    @reactive.event(input.run_clustering)
    def run_analysis():
        global clust, pdb_dir_path
        
        # Show immediate notification for job submission
        ui.notification_show("🚀 Running analysis...", type="message", duration=3)
        
        # Clear previous log
        status_log.set([])
        
        pdb_dir = input.pdb_dir()
        filter_pat = input.filter_pattern()
        eps_val = input.eps()
        min_samp = input.min_samples()
        
        # Show input acknowledgement
        log_status("=" * 50)
        log_status("🚀 Starting Analysis...")
        log_status("=" * 50)
        log_status(f"Input Directory: {pdb_dir}")
        log_status(f"Filter Pattern: {filter_pat}")
        log_status(f"DBSCAN eps: {eps_val}")
        log_status(f"DBSCAN min_samples: {min_samp}")
        log_status("")
        
        if not pdb_dir or not os.path.isdir(pdb_dir):
            log_status("❌ ERROR: Invalid directory path")
            ui.notification_show("Please enter a valid directory path", type="error")
            return
        
        pdb_dir_path = pdb_dir
        
        try:
            # Find PDB files
            log_status("Searching for PDB files...")
            pdb_files = find_pdb_files([pdb_dir], filter_pattern=filter_pat if filter_pat else None)
            
            if not pdb_files:
                log_status(f"❌ No PDB files found with filter '{filter_pat}'")
                ui.notification_show(f"No PDB files found with filter '{filter_pat}'!", type="error")
                return
            
            log_status(f"✓ Found {len(pdb_files)} PDB files")
            log_status("")
            
            # Initialize clusterer
            log_status("Initializing clusterer...")
            clust = PDBClusterer(pdb_files)
            log_status("✓ Clusterer initialized")
            log_status("")
            
            # STEP 1: Compute Jaccard matrix (chain-aware!)
            log_status("STEP 1: Computing Jaccard contact matrix...")
            clust.compute_jaccard_contact_matrix(n_jobs=-1)  # Use all CPU cores
            log_status("✓ Jaccard matrix computed")
            log_status("")
            
            # STEP 2: Compute RMSD matrix for QC (nucleic P atoms, no alignment)
            log_status("STEP 2: Computing RMSD matrix (for QC)...")
            # Load structures for RMSD calculation
            clust.load_structures()
            # Temporarily change selection for RMSD calculation
            original_selection = clust.selection
            clust.selection = 'nucleic and name P'
            clust.compute_distance_matrix(align_structures=False)  # Serial RMSD (faster!)
            rmsd_mat = clust.distance_matrix.copy()  # Save RMSD matrix
            rmsd_matrix.set(rmsd_mat)
            clust.selection = original_selection  # Restore original
            log_status("✓ RMSD matrix computed")
            log_status("")
            
            # STEP 2.5: Compute ΔSASA for each structure
            log_status("STEP 2.5: Computing ΔSASA (buried surface area)...")
            from core.analysis import InterfaceAnalyzer
            
            # Parse motif residues if provided
            motif_input = input.motif_residues().strip()
            motif_dict = InterfaceAnalyzer.parse_motif_residues(motif_input) if motif_input else None
            
            # Store motif for later use in visualization
            current_motif.set(motif_dict)
            
            # Only use motif and split mode if motif is actually provided
            use_motif = motif_dict is not None and len(motif_dict) > 0
            
            if use_motif:
                log_status(f"  Using motif: {motif_input}")
            
            # Calculate ΔSASA for each structure
            sasa_results = []
            for idx, pdb_file in enumerate(clust.pdb_files):
                try:
                    # Get protein and nucleic chains from contact data
                    contacts = clust.contact_residue_pairs[idx]
                    protein_chains = set()
                    nucleic_chains = set()
                    
                    for contact in contacts:
                        # Parse chain from residue identifier (format: "Chain:Resnum")
                        prot_res = contact['protein_residue']
                        nuc_res = contact['nucleic_residue']
                        
                        if ':' in prot_res:
                            protein_chains.add(prot_res.split(':')[0])
                        if ':' in nuc_res:
                            nucleic_chains.add(nuc_res.split(':')[0])
                    
                    # Calculate ΔSASA - only pass motif if it's provided
                    split_mode = input.sasa_mode() == "split" and use_motif
                    sasa_result = InterfaceAnalyzer.calculate_delta_sasa(
                        pdb_file,
                        list(protein_chains),
                        list(nucleic_chains),
                        motif_residues=motif_dict if use_motif else None,
                        split_by_chain=split_mode
                    )
                    
                    result_dict = {
                        'structure': os.path.basename(pdb_file),
                        'total_delta_sasa': sasa_result['total_delta_sasa'],
                        'motif_delta_sasa': sasa_result.get('motif_delta_sasa'),
                        'motif_sasa_protein': sasa_result.get('motif_sasa_protein'),
                        'sasa_complex': sasa_result['sasa_complex'],
                        'sasa_protein': sasa_result['sasa_protein'],
                        'sasa_nucleic': sasa_result['sasa_nucleic']
                    }
                    
                    # Add per-chain ΔSASA if in split mode
                    if split_mode and 'chain_sasa' in sasa_result:
                        for chain_id, chain_sasa_val in sasa_result['chain_sasa'].items():
                            result_dict[f'chain_{chain_id}_sasa'] = chain_sasa_val
                    
                    sasa_results.append(result_dict)
                    
                except Exception as e:
                    log_status(f"  ⚠️ ΔSASA failed for {os.path.basename(pdb_file)}: {str(e)}")
                    sasa_results.append({
                        'structure': os.path.basename(pdb_file),
                        'total_delta_sasa': np.nan,
                        'motif_delta_sasa': np.nan,
                        'motif_sasa_protein': np.nan,
                        'sasa_complex': np.nan,
                        'sasa_protein': np.nan,
                        'sasa_nucleic': np.nan
                    })
            
            # Store ΔSASA results
            sasa_df = pd.DataFrame(sasa_results)
            
            # DEBUG: Check what we actually got
            log_status(f"DEBUG: Created SASA DataFrame with {len(sasa_df)} rows")
            log_status(f"DEBUG: SASA DataFrame columns: {sasa_df.columns.tolist()}")
            if len(sasa_df) > 0:
                log_status(f"DEBUG: First row total_delta_sasa: {sasa_df['total_delta_sasa'].iloc[0]}")
                log_status(f"DEBUG: First row structure: {sasa_df['structure'].iloc[0]}")
            
            sasa_data.set(sasa_df)  # Save to reactive value
            log_status(f"✓ ΔSASA computed for {len(sasa_results)} structures")
            
            # Log motif ΔSASA range only if motif was used
            if use_motif and 'motif_delta_sasa' in sasa_df.columns:
                motif_values = sasa_df['motif_delta_sasa'].dropna()
                if len(motif_values) > 0:
                    log_status(f"  Motif ΔSASA range: {motif_values.min():.1f} - {motif_values.max():.1f} Å²")
            
            log_status(f"  Total ΔSASA range: {sasa_df['total_delta_sasa'].min():.1f} - {sasa_df['total_delta_sasa'].max():.1f} Å²")
            log_status("")
            
            # STEP 3: Cluster by Jaccard only
            log_status("STEP 3: Clustering by Jaccard distance...")
            # Restore Jaccard matrix for clustering
            clust.distance_matrix = clust.jaccard_distance_matrix
            clust.metric_name = "Jaccard"
            
            clust.cluster_dbscan(eps=eps_val, min_samples=min_samp)
            
            n_clusters = len(set(clust.labels)) - (1 if -1 in clust.labels else 0)
            n_noise = sum(1 for l in clust.labels if l == -1)
            log_status(f"✓ Clustering complete: {n_clusters} clusters, {n_noise} noise points")
            log_status("")
            
            # STEP 4: Compute RMSD stats per cluster
            log_status("STEP 4: Computing inter-cluster RMSD statistics...")
            rmsd_qc = compute_rmsd_qc(clust.labels, rmsd_mat)
            rmsd_stats.set(rmsd_qc)
            log_status("✓ RMSD QC computed")
            log_status("")
            
            # Get statistics
            log_status("Computing interface statistics...")
            stats_df = clust.get_interface_stats()
            
            # Mark representative structures based on medoid
            if 'medoid_idx' in rmsd_qc.columns:
                # Create a mapping of cluster -> medoid_idx
                medoid_map = dict(zip(rmsd_qc['cluster'], rmsd_qc['medoid_idx']))
                
                # Add structure index to stats_df
                stats_df['structure_idx'] = range(len(stats_df))
                
                # Mark representatives
                def is_representative(row):
                    cluster = row['cluster']
                    if cluster == -1:  # Noise points
                        return False
                    medoid_idx = medoid_map.get(cluster, -1)
                    return row['structure_idx'] == medoid_idx
                
                stats_df['representative'] = stats_df.apply(is_representative, axis=1)
                stats_df = stats_df.drop(columns=['structure_idx'])
            
            # Merge ΔSASA data if available
            sasa_df_current = sasa_data.get()
            if sasa_df_current is not None:
                log_status(f"DEBUG: SASA data has {len(sasa_df_current)} rows")
                log_status(f"DEBUG: Stats data has {len(stats_df)} rows")
                log_status(f"DEBUG: SASA columns: {sasa_df_current.columns.tolist()}")
                log_status(f"DEBUG: Stats columns before merge: {stats_df.columns.tolist()}")
                
                # Check structure names match
                log_status(f"DEBUG: Sample SASA structures: {sasa_df_current['structure'].head(3).tolist()}")
                log_status(f"DEBUG: Sample Stats structures: {stats_df['structure'].head(3).tolist()}")
                
                # Merge all SASA columns except 'structure' (which is the key)
                sasa_cols_to_merge = [col for col in sasa_df_current.columns if col != 'structure']
                stats_df = stats_df.merge(
                    sasa_df_current[['structure'] + sasa_cols_to_merge], 
                    on='structure', 
                    how='left'
                )
                log_status(f"DEBUG: Stats columns after merge: {stats_df.columns.tolist()}")
                log_status(f"DEBUG: Sample total ΔSASA values: {stats_df['total_delta_sasa'].head(3).tolist()}")
                if 'motif_delta_sasa' in stats_df.columns:
                    log_status(f"DEBUG: Sample motif ΔSASA values: {stats_df['motif_delta_sasa'].head(3).tolist()}")
            
            interface_stats.set(stats_df)
            
            # Get hotspots
            hotspots_df = clust.get_binding_hotspots()
            hotspots.set(hotspots_df)
            log_status("✓ Hotspot analysis complete")
            log_status("")
            
            # Get cluster summary withwe RMSD QC
            summary_df = clust.get_cluster_summary(threshold=50)
            
            # Add RMSD stats to summary
            summary_with_rmsd = summary_df.merge(
                rmsd_qc, on='cluster', how='left'
            )
            
            # Add ΔSASA stats to summary (mean and std per cluster)
            sasa_df_current = sasa_data.get()
            if sasa_df_current is not None and 'total_delta_sasa' in sasa_df_current.columns:
                # Merge cluster labels with SASA data
                sasa_with_labels = sasa_df_current.copy()
                sasa_with_labels['cluster'] = clust.labels
                
                # Calculate cluster-level ΔSASA statistics
                agg_dict = {'total_delta_sasa': ['mean', 'std', 'max']}
                if 'motif_delta_sasa' in sasa_with_labels.columns:
                    agg_dict['motif_delta_sasa'] = ['mean', 'std']
                
                # Add per-chain ΔSASA columns if available
                chain_cols = [col for col in sasa_with_labels.columns if col.startswith('chain_') and col.endswith('_sasa')]
                for col in chain_cols:
                    agg_dict[col] = ['mean', 'std']
                
                sasa_cluster_stats = sasa_with_labels.groupby('cluster').agg(agg_dict).reset_index()
                
                # Flatten column names
                new_cols = ['cluster', 'mean_delta_sasa', 'std_delta_sasa', 'max_delta_sasa']
                if 'motif_delta_sasa' in agg_dict:
                    new_cols.extend(['mean_motif_sasa', 'std_motif_sasa'])
                
                # Add chain-specific column names
                for col in chain_cols:
                    chain_id = col.replace('chain_', '').replace('_sasa', '')
                    new_cols.extend([f'mean_chain_{chain_id}_sasa', f'std_chain_{chain_id}_sasa'])
                
                sasa_cluster_stats.columns = new_cols
                
                # Merge with summary
                summary_with_rmsd = summary_with_rmsd.merge(
                    sasa_cluster_stats, on='cluster', how='left'
                )
                log_status("✓ ΔSASA stats added to cluster summary")
            
            cluster_summary.set(summary_with_rmsd)
            log_status("✓ Cluster summary computed")
            log_status("")
            
            # Update selectors
            structure_names = [os.path.basename(f) for f in clust.pdb_files]
            ui.update_select("structure_select", choices=structure_names)
            
            cluster_ids = [str(c) for c in sorted(set(clust.labels)) if c != -1]
            ui.update_select("cluster_select_hotspot", choices=cluster_ids)
            
            # Set analysis complete flag
            analysis_complete.set(True)
            log_status("="*50)
            log_status("✅ Analysis Complete!")
            log_status(f"Results: {n_clusters} clusters, {n_noise} noise points")
            log_status("="*50)
            
            ui.notification_show("✅ Analysis complete!", type="message")
            
        except Exception as e:
            analysis_complete.set(False)
            ui.notification_show(f"Error: {str(e)}", type="error")
            log_status("❌ ERROR: Analysis failed")
            log_status(f"Error details: {str(e)}")
            import traceback
            traceback.print_exc()
    
    @output
    @render.text
    def status():
        # Display accumulated terminal-style log
        log_messages = status_log.get()
        
        if not log_messages:
            return "No analysis run yet.\nEnter directory and click 'Run Analysis'."
        
        return "\n".join(log_messages)
    
    # ========== OVERVIEW TAB ==========
    
    @output
    @render.ui
    def cluster_summary_cards():
        """Summary cards showing cluster counts"""
        if not analysis_complete.get() or clust is None:
            return ui.p("Run analysis to see summary", style="padding: 20px; text-align: center;")
        
        n_clusters = len(set(clust.labels)) - (1 if -1 in clust.labels else 0)
        n_noise = sum(1 for l in clust.labels if l == -1)
        n_total = len(clust.pdb_files)
        
        return ui.TagList(
            ui.div(
                ui.h2(f"{n_clusters}", class_="text-primary", style="font-size: 3em; margin: 10px 0;"),
                ui.p("Clusters Found", style="margin: 5px 0;"),
                class_="text-center mb-3",
                style="padding: 10px;"
            ),
            ui.div(
                ui.h2(f"{n_total}", class_="text-info", style="font-size: 3em; margin: 10px 0;"),
                ui.p("Total Structures", style="margin: 5px 0;"),
                class_="text-center mb-3",
                style="padding: 10px;"
            ),
            ui.div(
                ui.h2(f"{n_noise}", class_="text-warning", style="font-size: 3em; margin: 10px 0;"),
                ui.p("Noise Points", style="margin: 5px 0;"),
                class_="text-center",
                style="padding: 10px;"
            )
        )
    
    @output
    @render.ui
    def structure_quality_cards():
        """Quality metric cards for structure metrics (Silhouette, RMSD)"""
        rmsd_mat = rmsd_matrix.get()
        if not analysis_complete.get() or rmsd_mat is None or clust is None:
            return ui.p("Run analysis to see metrics", style="padding: 20px; text-align: center;")
        
        # Calculate silhouette score on Jaccard distances
        from sklearn.metrics import silhouette_score as calc_silhouette
        try:
            # Only compute if we have clusters (not all noise)
            if len(set(clust.labels)) > 1 and -1 not in set(clust.labels):
                silhouette = calc_silhouette(clust.jaccard_distance_matrix, clust.labels, metric='precomputed')
            elif len(set(clust.labels)) > 2:  # Have clusters + noise
                # Filter out noise
                mask = clust.labels != -1
                silhouette = calc_silhouette(
                    clust.jaccard_distance_matrix[mask][:, mask],
                    clust.labels[mask],
                    metric='precomputed'
                )
            else:
                silhouette = 0.0
        except:
            silhouette = 0.0
        
        # Get sequential RMSD from cluster summary
        rmsd_qc_df = rmsd_stats.get()
        if rmsd_qc_df is not None and 'mean_rmsd_sequential' in rmsd_qc_df.columns:
            # Average sequential RMSD across all real clusters (exclude noise)
            real_clusters = rmsd_qc_df[rmsd_qc_df['cluster'] != -1]
            if len(real_clusters) > 0:
                mean_rmsd_seq = real_clusters['mean_rmsd_sequential'].mean()
            else:
                mean_rmsd_seq = rmsd_mat.mean()
        else:
            mean_rmsd_seq = rmsd_mat.mean()
        
        max_rmsd = rmsd_mat.max()
        
        # 3 structure quality cards
        return ui.TagList(
            ui.div(
                ui.h2(f"{silhouette:.3f}", class_="text-success", style="font-size: 3em; margin: 10px 0;"),
                ui.p("Silhouette Score", style="margin: 5px 0;"),
                class_="text-center mb-3",
                style="padding: 10px;"
            ),
            ui.div(
                ui.h2(f"{mean_rmsd_seq:.1f} Å", class_="text-info", style="font-size: 3em; margin: 10px 0;"),
                ui.p("Mean RMSD", style="margin: 5px 0; font-size: 0.9em;"),
                class_="text-center mb-3",
                style="padding: 10px;"
            ),
            ui.div(
                ui.h2(f"{max_rmsd:.1f} Å", class_="text-danger", style="font-size: 3em; margin: 10px 0;"),
                ui.p("Max RMSD", style="margin: 5px 0;"),
                class_="text-center",
                style="padding: 10px;"
            )
        )
    
    @output
    @render.ui
    def interface_quality_cards():
        """Quality metric cards for interface metrics (ΔSASA)"""
        if not analysis_complete.get() or clust is None:
            return ui.p("Run analysis to see metrics", style="padding: 20px; text-align: center;")
        
        # Get ΔSASA statistics
        sasa_df = sasa_data.get()
        if sasa_df is not None and 'total_delta_sasa' in sasa_df.columns:
            mean_sasa = sasa_df['total_delta_sasa'].mean()
            max_sasa = sasa_df['total_delta_sasa'].max()
            # Get motif SASA on protein (should be constant, take first non-null value)
            if 'motif_sasa_protein' in sasa_df.columns:
                motif_sasa_protein = sasa_df['motif_sasa_protein'].dropna().iloc[0] if len(sasa_df['motif_sasa_protein'].dropna()) > 0 else None
            else:
                motif_sasa_protein = None
        else:
            # No SASA data
            return ui.p("ΔSASA not calculated", style="padding: 20px; text-align: center; color: #999;")
        
        # 3 interface quality cards
        cards = [
            ui.div(
                ui.h2(f"{mean_sasa:.0f} Å²", class_="text-warning", style="font-size: 3em; margin: 10px 0;"),
                ui.p("Mean Buried ΔSASA", style="margin: 5px 0; font-size: 0.9em;"),
                class_="text-center mb-3",
                style="padding: 10px;"
            ),
            ui.div(
                ui.h2(f"{max_sasa:.0f} Å²", class_="text-warning", style="font-size: 3em; margin: 10px 0;"),
                ui.p("Max Buried ΔSASA", style="margin: 5px 0; font-size: 0.9em;"),
                class_="text-center mb-3",
                style="padding: 10px;"
            )
        ]
        
        # Add motif SASA if available
        if motif_sasa_protein is not None:
            cards.append(
                ui.div(
                    ui.h2(f"{motif_sasa_protein:.0f} Å²", class_="text-warning", style="font-size: 3em; margin: 10px 0;"),
                    ui.p("Motif SASA", style="margin: 5px 0;"),
                    class_="text-center",
                    style="padding: 10px;"
                )
            )
        else:
            # Placeholder for alignment
            cards.append(
                ui.div(
                    ui.h2("—", class_="text-muted", style="font-size: 3em; margin: 10px 0;"),
                    ui.p("Motif SASA", style="margin: 5px 0; color: #999;"),
                    class_="text-center",
                    style="padding: 10px;"
                )
            )
        
        return ui.TagList(*cards)
    
    @output
    @render.data_frame
    def cluster_summary_table():
        summary_df = cluster_summary.get()
        if summary_df is None:
            return pd.DataFrame()
        
        # Add medoid structure name if we have it
        if 'medoid_idx' in summary_df.columns and clust is not None:
            summary_df['medoid_structure'] = summary_df['medoid_idx'].apply(
                lambda idx: os.path.basename(clust.pdb_files[idx]) if idx >= 0 and idx < len(clust.pdb_files) else 'N/A'
            )
        
        # Show key columns including BOTH RMSD metrics and medoid info (removed consensus_residues)
        display_cols = ['cluster', 'binding_mode', 'n_structures', 'n_consensus', 
                       'mean_rmsd_sequential', 'medoid_avg_rmsd', 'medoid_structure',
                       'mean_rmsd', 'median_rmsd', 'max_rmsd']
        
        # Add ΔSASA columns if available
        if 'mean_delta_sasa' in summary_df.columns:
            display_cols.extend(['mean_delta_sasa', 'std_delta_sasa', 'max_delta_sasa'])
        if 'mean_motif_sasa' in summary_df.columns:
            display_cols.extend(['mean_motif_sasa', 'std_motif_sasa'])
        
        # Add per-chain ΔSASA columns if available
        chain_sasa_cols = [col for col in summary_df.columns if col.startswith('mean_chain_') and col.endswith('_sasa')]
        for col in chain_sasa_cols:
            display_cols.append(col)
            # Also add std columns
            std_col = col.replace('mean_', 'std_')
            if std_col in summary_df.columns:
                display_cols.append(std_col)
        
        available_cols = [c for c in display_cols if c in summary_df.columns]
        display_df = summary_df[available_cols].copy()
        
        # Rename for clarity with proper units
        rename_map = {}
        if 'mean_rmsd_sequential' in display_df.columns:
            rename_map['mean_rmsd_sequential'] = 'mean_rmsd_seq'
        if 'mean_rmsd' in display_df.columns:
            rename_map['mean_rmsd'] = 'mean_rmsd_all'
        if 'medoid_avg_rmsd' in display_df.columns:
            rename_map['medoid_avg_rmsd'] = 'medoid_rmsd'
        if 'mean_delta_sasa' in display_df.columns:
            rename_map['mean_delta_sasa'] = 'Mean Buried ΔSASA (Å²)'
        if 'std_delta_sasa' in display_df.columns:
            rename_map['std_delta_sasa'] = 'Std Buried ΔSASA (Å²)'
        if 'max_delta_sasa' in display_df.columns:
            rename_map['max_delta_sasa'] = 'Max Buried ΔSASA (Å²)'
        if 'mean_motif_sasa' in display_df.columns:
            rename_map['mean_motif_sasa'] = 'Mean Motif ΔSASA (Å²)'
        if 'std_motif_sasa' in display_df.columns:
            rename_map['std_motif_sasa'] = 'Std Motif ΔSASA (Å²)'
        
        # Rename per-chain ΔSASA columns
        for col in display_df.columns:
            if col.startswith('mean_chain_') and col.endswith('_sasa'):
                chain_id = col.replace('mean_chain_', '').replace('_sasa', '')
                rename_map[col] = f'Mean Chain {chain_id} ΔSASA (Å²)'
            elif col.startswith('std_chain_') and col.endswith('_sasa'):
                chain_id = col.replace('std_chain_', '').replace('_sasa', '')
                rename_map[col] = f'Std Chain {chain_id} ΔSASA (Å²)'
        
        if rename_map:
            display_df = display_df.rename(columns=rename_map)
        
        # Format numeric columns to 4 significant figures
        numeric_cols = ['mean_rmsd_seq', 'mean_rmsd_all', 'median_rmsd', 'max_rmsd', 'min_rmsd', 'medoid_rmsd',
                       'Mean Buried ΔSASA (Å²)', 'Std Buried ΔSASA (Å²)', 'Max Buried ΔSASA (Å²)',
                       'Mean Motif ΔSASA (Å²)', 'Std Motif ΔSASA (Å²)']
        
        # Add chain ΔSASA columns to numeric formatting
        for col in display_df.columns:
            if 'Chain' in col and 'ΔSASA' in col:
                numeric_cols.append(col)
        
        for col in numeric_cols:
            if col in display_df.columns:
                display_df[col] = display_df[col].apply(lambda x: f"{x:.4g}" if pd.notna(x) else x)
        
        return render.DataGrid(display_df, width="100%", height=400)
    
    @output
    @render.ui
    def knn_distance_plot():
        if not analysis_complete.get() or clust is None:
            return ui.p("Run analysis to see k-NN distance graph", style="padding: 20px; text-align: center;")
        
        try:
            # Use the same k as min_samples from input
            k = input.min_samples()
            eps_val = input.eps()
            fig = create_knn_distance_plot(clust.jaccard_distance_matrix, k=k, eps=eps_val)
            html = fig.to_html(full_html=False, include_plotlyjs='require', div_id='knn_distance')
            wrapped_html = f'<div style="width: 100%; height: 450px;">{html}</div>'
            return ui.HTML(wrapped_html)
        except Exception as e:
            import traceback
            return ui.HTML(f"<pre style='color: red;'>Error: {e}\n{traceback.format_exc()}</pre>")
    
    @output
    @render.ui
    def cluster_size_plot():
        if not analysis_complete.get() or clust is None:
            return ui.p("Run analysis to see cluster sizes", style="padding: 20px; text-align: center;")
        
        try:
            fig = create_cluster_size_distribution(clust.labels)
            html = fig.to_html(full_html=False, include_plotlyjs='require', div_id='cluster_size_dist')
            wrapped_html = f'<div style="width: 100%; height: 400px;">{html}</div>'
            return ui.HTML(wrapped_html)
        except Exception as e:
            return ui.HTML(f"<pre style='color: red;'>Error: {e}</pre>")
    
    @output
    @render.ui
    def jaccard_heatmap():
        if not analysis_complete.get() or clust is None:
            return ui.p("Run analysis to see Jaccard distance matrix", style="padding: 20px; text-align: center;")
        
        try:
            fig = create_distance_heatmap(clust.jaccard_distance_matrix, clust.labels, metric_name='Jaccard Distance')
            return ui.HTML(fig.to_html(full_html=False, include_plotlyjs='require'))
        except Exception as e:
            return ui.HTML(f"<pre style='color: red;'>Error: {e}</pre>")
    
    @output
    @render.ui
    def rmsd_heatmap():
        rmsd_mat = rmsd_matrix.get()
        if not analysis_complete.get() or rmsd_mat is None or clust is None:
            return ui.p("Run analysis to see RMSD distance matrix", style="padding: 20px; text-align: center;")
        
        try:
            fig = create_distance_heatmap(rmsd_mat, clust.labels, metric_name='RMSD (Å)')
            return ui.HTML(fig.to_html(full_html=False, include_plotlyjs='require'))
        except Exception as e:
            return ui.HTML(f"<pre style='color: red;'>Error: {e}</pre>")
    
    # ========== INTERACTIVE MAPS TAB ==========
    
    @output
    @render.ui
    def interactive_scatter():
        stats_df = interface_stats.get()
        if stats_df is None or clust is None:
            return ui.p("Run analysis to see interactive plot", style="padding: 20px; text-align: center;")
        
        try:
            method = input.scatter_method()
            print(f"\n=== Creating {method.upper()} scatter plot ===")
            
            # Use Jaccard matrix for visualization
            fig = create_scatter_multimethod(stats_df, clust.jaccard_distance_matrix, method=method)
            
            html = fig.to_html(full_html=False, include_plotlyjs='require', div_id='scatter_plot')
            wrapped_html = f'<div style="width: 100%; height: 600px;">{html}</div>'
            
            return ui.HTML(wrapped_html)
            
        except Exception as e:
            import traceback
            error_msg = f"Error: {e}\n{traceback.format_exc()}"
            print(error_msg)
            return ui.HTML(f"<pre style='color: red;'>{error_msg}</pre>")
    
    # ========== HOTSPOTS TAB ==========
    
    @output
    @render.ui
    def hotspot_plot_combined():
        hotspots_df = hotspots.get()
        if hotspots_df is None:
            return ui.p("Run analysis to see hotspot analysis", style="padding: 20px; text-align: center;")
        
        try:
            fig = create_hotspot_histogram(hotspots_df, top_n=None, smooth=True, split_by_chain=False)
            html = fig.to_html(full_html=False, include_plotlyjs='require', div_id='hotspot_combined')
            wrapped_html = f'<div style="width: 100%; height: 450px;">{html}</div>'
            return ui.HTML(wrapped_html)
        except Exception as e:
            import traceback
            return ui.HTML(f"<pre style='color: red;'>Error: {e}\n{traceback.format_exc()}</pre>")
    
    @output
    @render.ui
    def hotspot_plots_by_chain():
        hotspots_df = hotspots.get()
        if hotspots_df is None:
            return ui.p("Run analysis to see per-chain plots", style="padding: 20px; text-align: center;")
        
        try:
            figs_dict = create_hotspot_histogram(hotspots_df, top_n=None, smooth=True, split_by_chain=True)
            
            if not figs_dict:
                return ui.p("No chain data available")
            
            html_parts = []
            for chain in sorted(figs_dict.keys()):
                fig = figs_dict[chain]
                html = fig.to_html(full_html=False, include_plotlyjs='require', div_id=f'hotspot_chain_{chain}')
                html_parts.append(f'<div style="width: 100%; height: 380px; margin-bottom: 20px;">{html}</div>')
            
            return ui.HTML(''.join(html_parts))
            
        except Exception as e:
            import traceback
            return ui.HTML(f"<pre style='color: red;'>Error: {e}\n{traceback.format_exc()}</pre>")
    
    @output
    @render.ui
    def cluster_hotspot_plot():
        """Per-cluster hotspot plot"""
        if clust is None or not input.cluster_select_hotspot():
            return ui.p("Select a cluster", style="padding: 20px; text-align: center;")
        
        try:
            cluster_id = int(input.cluster_select_hotspot())
            cluster_hotspots = clust.get_binding_hotspots(cluster_id=cluster_id)
            
            if cluster_hotspots.empty:
                return ui.p(f"No data for cluster {cluster_id}")
            
            n_structures = sum(1 for l in clust.labels if l == cluster_id)
            
            # Small cluster warning
            if n_structures <= 3:
                warning_html = f"""
                <div style="padding: 10px; background-color: #fff3cd; border-left: 4px solid #ffc107; 
                           border-radius: 5px; margin-bottom: 10px; color: #212529;">
                    <b>⚠️ Small Cluster</b>: Only {n_structures} structure(s). 
                    Frequencies will be high (multiples of {100/n_structures:.1f}%).
                </div>
                """
            else:
                warning_html = ""
            
            fig = create_hotspot_histogram(cluster_hotspots, top_n=None, smooth=True, split_by_chain=False)
            fig.update_layout(title=f'Cluster {cluster_id} Binding Pattern ({n_structures} structures)')
            
            html = fig.to_html(full_html=False, include_plotlyjs='require', div_id=f'cluster_{cluster_id}_hotspot')
            wrapped_html = f'<div style="width: 100%; height: 450px;">{html}</div>'
            
            return ui.HTML(warning_html + wrapped_html)
            
        except Exception as e:
            import traceback
            return ui.HTML(f"<pre style='color: red;'>Error: {e}\n{traceback.format_exc()}</pre>")
    
    @output
    @render.data_frame
    def consensus_residues_table():
        """Table showing consensus residues for each cluster"""
        summary_df = cluster_summary.get()
        if summary_df is None:
            return pd.DataFrame()
        
        # Extract just cluster and consensus_residues columns
        if 'consensus_residues' in summary_df.columns:
            consensus_df = summary_df[['cluster', 'binding_mode', 'n_structures', 'n_consensus', 'consensus_residues']].copy()
            
            # Rename for clarity
            consensus_df = consensus_df.rename(columns={
                'n_structures': 'Structures',
                'n_consensus': 'Consensus Count',
                'consensus_residues': 'Consensus Residues',
                'binding_mode': 'Binding Mode'
            })
            
            return render.DataGrid(consensus_df, width="100%", height=400)
        else:
            return pd.DataFrame()
    
    @output
    @render.ui
    def hotspot_note():
        note_html = """
        <div style="padding: 15px; background-color: #fff3cd; border-left: 4px solid #ffc107; border-radius: 5px; color: #212529;">
            <b>ℹ️ Note:</b> Different residues may appear at the same position because this shows 
            <b>all structures combined</b>. Use <b>Cmd/Ctrl+F</b> to search for specific residues.
            Check the <b>Overview</b> tab for consensus residues within each binding mode.
        </div>
        """
        return ui.HTML(note_html)
    
    @output
    @render.data_frame
    def hotspot_table():
        hotspots_df = hotspots.get()
        if hotspots_df is None:
            return pd.DataFrame()
        
        return render.DataGrid(hotspots_df, width="100%", height=400)
    
    # ========== STRUCTURE DETAILS TAB ==========
    
    @output
    @render.data_frame
    def stats_table():
        stats_df = interface_stats.get()
        if stats_df is None:
            return pd.DataFrame()
        
        # Create detailed table with contact lists
        display_df = stats_df.copy()
        
        if 'protein_residues' in display_df.columns:
            display_df['protein_contacts'] = display_df['protein_residues'].apply(
                lambda x: x if len(x) <= 100 else x[:97] + '...'
            )
        
        if 'nucleic_residues' in display_df.columns:
            display_df['nucleic_contacts'] = display_df['nucleic_residues'].apply(
                lambda x: x if len(x) <= 100 else x[:97] + '...'
            )
        
        # Start with basic columns (contacts will be added at the end)
        cols = ['structure', 'cluster', 'n_protein_residues', 'n_nucleic_residues', 'representative']
        
        # Add ΔSASA columns if available - format to 4 s.f.
        if 'total_delta_sasa' in display_df.columns:
            display_df['Buried ΔSASA (Å²)'] = display_df['total_delta_sasa'].apply(lambda x: f"{x:.4g}" if pd.notna(x) else "")
            cols.append('Buried ΔSASA (Å²)')
        if 'motif_delta_sasa' in display_df.columns:
            display_df['Motif ΔSASA (Å²)'] = display_df['motif_delta_sasa'].apply(lambda x: f"{x:.4g}" if pd.notna(x) else "")
            cols.append('Motif ΔSASA (Å²)')
        
        # Add per-chain ΔSASA columns if available (split mode) - format to 4 s.f.
        chain_sasa_cols = [col for col in display_df.columns if col.startswith('chain_') and col.endswith('_sasa')]
        for col in sorted(chain_sasa_cols):  # Sort to ensure consistent order
            # Extract chain ID from column name (e.g., 'chain_A_sasa' -> 'A')
            chain_id = col.replace('chain_', '').replace('_sasa', '')
            new_name = f'Chain {chain_id} ΔSASA (Å²)'
            display_df[new_name] = display_df[col].apply(lambda x: f"{x:.4g}" if pd.notna(x) else "")
            cols.append(new_name)
        
        # Add contact lists at the end
        if 'protein_contacts' in display_df.columns:
            cols.append('protein_contacts')
        if 'nucleic_contacts' in display_df.columns:
            cols.append('nucleic_contacts')
        
        available_cols = [c for c in cols if c in display_df.columns]
        display_df = display_df[available_cols]
        
        return render.DataGrid(display_df, width="100%", height=600)
    
    # ========== 3D VIEWER TAB ==========
    
    @output
    @render.ui
    def structure_info():
        if clust is None or not input.structure_select():
            return ui.p("")
        
        try:
            structure_name = input.structure_select()
            stats_df = interface_stats.get()
            if stats_df is not None:
                struct_info = stats_df[stats_df['structure'] == structure_name].iloc[0]
                
                info_html = f"""
                <div style="padding: 10px; background-color: #f8f9fa; margin-bottom: 10px; border-radius: 5px; border-left: 4px solid #0d6efd;">
                    <b>{structure_name}</b> - <span style="color: #0d6efd;">Cluster {struct_info['cluster']}</span><br>
                    <small>Protein residues: {struct_info['n_protein_residues']} | DNA/RNA residues: {struct_info['n_nucleic_residues']}</small><br>
                    <small>Interface: {struct_info.get('protein_residues', '')[:80]}...</small>
                </div>
                """
                return ui.HTML(info_html)
        except Exception as e:
            pass
        return ui.p("")
    
    @output
    @render.ui
    def structure_viewer():
        if clust is None or not input.structure_select():
            return ui.p("Select a structure to view in 3D", style="padding: 20px; text-align: center;")
        
        try:
            structure_name = input.structure_select()
            pdb_file = None
            for f in clust.pdb_files:
                if os.path.basename(f) == structure_name:
                    pdb_file = f
                    break
            
            if not pdb_file or not os.path.exists(pdb_file):
                return ui.p(f"Structure not found: {structure_name}")
            
            # Check if we need to create a SASA-colored PDB
            pdb_to_display = pdb_file
            sasa_min = 0
            sasa_max = 100
            
            if input.protein_color() == 'sasa':
                # Create a PDB with ΔSASA values in B-factor column
                try:
                    log_status(f"Creating ΔSASA visualization for {structure_name}...")
                    print(f"\n🔬 Starting ΔSASA visualization for {structure_name}")
                    
                    # Get contact data for this structure to identify chains correctly
                    structure_idx = None
                    for i, f in enumerate(clust.pdb_files):
                        if os.path.basename(f) == structure_name:
                            structure_idx = i
                            break
                    
                    contacts = None
                    if structure_idx is not None and clust.contact_residue_pairs:
                        contacts = clust.contact_residue_pairs[structure_idx]
                        print(f"   ✓ Found {len(contacts)} contacts for chain detection")
                    else:
                        print(f"   ⚠️ No contact data available (idx={structure_idx})")
                    
                    motif = current_motif.get()
                    print(f"   Calling create_sasa_viewer_pdb...")
                    
                    sasa_pdb = InterfaceAnalyzer.create_sasa_viewer_pdb(
                        pdb_file, 
                        motif_residues=motif,
                        contacts=contacts
                    )
                    
                    print(f"   Returned from create_sasa_viewer_pdb: {sasa_pdb}")
                    
                    if sasa_pdb and os.path.exists(sasa_pdb):
                        pdb_to_display = sasa_pdb
                        log_status(f"✓ ΔSASA PDB created: {os.path.basename(sasa_pdb)}")
                        
                        # Read metadata for color range
                        meta_file = sasa_pdb.replace('.pdb', '_meta.txt')
                        if os.path.exists(meta_file):
                            with open(meta_file, 'r') as f:
                                for line in f:
                                    if line.startswith('min='):
                                        sasa_min = float(line.split('=')[1])
                                    elif line.startswith('max='):
                                        sasa_max = float(line.split('=')[1])
                            log_status(f"✓ Color range: {sasa_min:.2f} - {sasa_max:.2f} Ų")
                    else:
                        log_status("⚠️ Could not create ΔSASA visualization - using original PDB")
                        print(f"   ⚠️ SASA PDB creation failed or file doesn't exist")
                
                except Exception as e:
                    import traceback
                    error_msg = f"Error creating ΔSASA visualization: {str(e)}"
                    log_status(f"❌ {error_msg}")
                    print(f"\n❌ {error_msg}")
                    print(traceback.format_exc())
                    # Fall back to original PDB
                    pdb_to_display = pdb_file
            
            # Create 3D viewer
            print(f"   Creating viewer for: {os.path.basename(pdb_to_display)}")
            viewer_html = create_mol_viewer_html(
                pdb_to_display, 
                width=900, 
                height=650,
                protein_style=input.protein_style(),
                protein_color=input.protein_color(),
                dna_style=input.dna_style(),
                show_surface=input.show_surface(),
                surface_opacity=input.surface_opacity(),
                zoom_level=input.zoom_level(),
                color_by_sasa=(input.protein_color() == 'sasa'),
                sasa_min=sasa_min,
                sasa_max=sasa_max
            )
            
            return ui.HTML(viewer_html)
        
        except Exception as e:
            import traceback
            log_status(f"❌ Error loading structure: {e}")
            return ui.p(f"Error loading structure: {e}\n\n{traceback.format_exc()}")


# Helper function: Compute RMSD QC stats
def compute_rmsd_qc(labels, rmsd_matrix):
    """
    Compute inter-cluster RMSD statistics for QC
    
    Uses a sequential arrangement approach (greedy nearest-neighbor path)
    to better represent cluster tightness, rather than averaging ALL pairwise distances.
    
    Think of it like: A → B → C → D (chain) instead of averaging all pairs (AB, AC, AD, BC, BD, CD)
    This gives a better sense of how structures are "arranged" in sequence.
    
    Also computes the medoid: the structure with minimum average RMSD to all others in the cluster.
    The medoid is the most representative structure.
    """
    unique_clusters = sorted(set(labels))
    rows = []
    
    for cluster_id in unique_clusters:
        indices = [i for i, l in enumerate(labels) if l == cluster_id]
        
        if len(indices) < 2:
            rows.append({
                'cluster': cluster_id,
                'mean_rmsd': 0.0,
                'mean_rmsd_sequential': 0.0,
                'median_rmsd': 0.0,
                'max_rmsd': 0.0,
                'min_rmsd': 0.0,
                'medoid_idx': indices[0] if indices else -1,
                'medoid_avg_rmsd': 0.0
            })
            continue
        
        # Method 1: ALL pairwise RMSD (old method - for comparison)
        cluster_rmsds_all = []
        for i in range(len(indices)):
            for j in range(i+1, len(indices)):
                cluster_rmsds_all.append(rmsd_matrix[indices[i], indices[j]])
        
        # Method 2: SEQUENTIAL arrangement (greedy nearest-neighbor path)
        # Start with first structure, build a path by always picking nearest unvisited neighbor
        visited = [indices[0]]
        unvisited = set(indices[1:])
        sequential_rmsds = []
        
        current = indices[0]
        while unvisited:
            # Find nearest unvisited neighbor
            min_dist = float('inf')
            nearest = None
            for candidate in unvisited:
                dist = rmsd_matrix[current, candidate]
                if dist < min_dist:
                    min_dist = dist
                    nearest = candidate
            
            if nearest is not None:
                sequential_rmsds.append(min_dist)
                visited.append(nearest)
                unvisited.remove(nearest)
                current = nearest
        
        # Method 3: MEDOID computation
        # Find the structure with minimum average RMSD to all others in cluster
        medoid_idx = None
        min_avg_rmsd = float('inf')
        
        for idx in indices:
            avg_rmsd = np.mean([rmsd_matrix[idx, other] for other in indices if other != idx])
            if avg_rmsd < min_avg_rmsd:
                min_avg_rmsd = avg_rmsd
                medoid_idx = idx
        
        rows.append({
            'cluster': cluster_id,
            'mean_rmsd': np.mean(cluster_rmsds_all),  # OLD: all pairs
            'mean_rmsd_sequential': np.mean(sequential_rmsds) if sequential_rmsds else 0.0,  # NEW: sequential
            'median_rmsd': np.median(cluster_rmsds_all),
            'max_rmsd': np.max(cluster_rmsds_all),
            'min_rmsd': np.min(cluster_rmsds_all),
            'medoid_idx': medoid_idx,
            'medoid_avg_rmsd': min_avg_rmsd
        })
    
    return pd.DataFrame(rows)


# Create app
app = App(app_ui, server)

if __name__ == "__main__":
    print("=" * 70)
    print("🧬 ClustalDM - Main Interactive Application")
    print("=" * 70)
    print("\n✨ Strategy:")
    print("  1. Compute BOTH Jaccard (chain-aware) + RMSD")
    print("  2. Cluster by Jaccard ONLY (binding mode)")
    print("  3. Use RMSD as QC metric (inter-cluster similarity)")
    print("\n🚀 Starting server...")
    print("=" * 70)
    print()
