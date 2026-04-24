"""
Dataset Benchmark Pipeline
Processes all GLB meshes in dataset_benchmarks and computes quality metrics.

Output format:
{
  "details": { "asset_name", "asset_description", "brief_description" },
  "metrics": { texture_size, vertices, decimation_faces, approx_islands, collision_ratio, aabb, anchor_origin },
  "quality_metrics": { watertight_percent, manifold_edge_ratio, ... }
}

Usage:
    python batch_mesh_analysis.py [--output results/] [--dataset objaverse] [--verbose]
"""

import argparse
import json
import os
import re
import sys
import time
import traceback
import gc
import logging
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing

import numpy as np

try:
    import trimesh
    # Suppress verbose trimesh logging (DEBUG, INFO)
    logging.getLogger('trimesh').setLevel(logging.WARNING)
except ImportError:
    raise ImportError("Please install trimesh: pip install trimesh[easy]")


# =============================================================================
# Mesh Loading
# =============================================================================

def load_glb_mesh(filepath: str) -> trimesh.Trimesh:
    """Load a GLB file and return the combined mesh with transforms applied."""
    try:
        mesh = trimesh.load(filepath, force='mesh')
        if isinstance(mesh, trimesh.Trimesh):
            return mesh
    except:
        pass
    
    scene = trimesh.load(filepath, force='scene')
    
    if isinstance(scene, trimesh.Trimesh):
        return scene
    
    # Use dump(concatenate=True) to properly apply node transforms
    # This is important for ABO and Objaverse which have scale/rotation transforms
    try:
        combined = scene.dump(concatenate=True)
        if isinstance(combined, trimesh.Trimesh):
            return combined
    except:
        pass
    
    # Fallback: manually extract and transform meshes
    meshes = []
    for node_name in scene.graph.nodes_geometry:
        transform, geometry_name = scene.graph[node_name]
        geometry = scene.geometry[geometry_name]
        if isinstance(geometry, trimesh.Trimesh):
            # Apply the transform to get world-space vertices
            mesh_copy = geometry.copy()
            mesh_copy.apply_transform(transform)
            meshes.append(mesh_copy)
    
    if not meshes:
        raise ValueError(f"No valid meshes found in {filepath}")
    
    combined = trimesh.util.concatenate(meshes)
    del meshes
    return combined


def load_scene_for_textures(filepath: str) -> Any:
    """Load scene to extract texture information."""
    try:
        return trimesh.load(filepath, force='scene')
    except:
        return None


# =============================================================================
# Basic Metrics (for "metrics" section)
# =============================================================================

def get_texture_sizes(scene_or_mesh: Any) -> List[int]:
    """Extract texture sizes from a scene or single mesh."""
    texture_sizes = []
    
    try:
        from PIL import Image
    except ImportError:
        Image = None
    
    def extract_from_material(geometry):
        if hasattr(geometry, 'visual') and hasattr(geometry.visual, 'material'):
            material = geometry.visual.material
            
            if hasattr(material, 'baseColorTexture') and material.baseColorTexture is not None:
                if hasattr(material.baseColorTexture, 'shape'):
                    h, w = material.baseColorTexture.shape[:2]
                    texture_sizes.append(max(w, h))
            
            if hasattr(material, 'image') and material.image is not None:
                if Image and isinstance(material.image, Image.Image):
                    w, h = material.image.size
                    texture_sizes.append(max(w, h))

    if hasattr(scene_or_mesh, 'geometry'):
        for name, geometry in scene_or_mesh.geometry.items():
            extract_from_material(geometry)
    else:
        extract_from_material(scene_or_mesh)
    
    return texture_sizes if texture_sizes else [0]


def count_connected_components(mesh: trimesh.Trimesh) -> int:
    """Count connected components (islands) using graph-based approach."""
    try:
        import networkx as nx
        edges = mesh.face_adjacency
        graph = nx.Graph()
        graph.add_nodes_from(range(len(mesh.faces)))
        graph.add_edges_from(edges)
        result = nx.number_connected_components(graph)
        graph.clear()  # Clear graph to free memory
        del graph
        return result
    except ImportError:
        try:
            from scipy.sparse.csgraph import connected_components
            from scipy.sparse import csr_matrix
            
            edges = mesh.face_adjacency
            n_faces = len(mesh.faces)
            data = np.ones(len(edges) * 2)
            row = np.concatenate([edges[:, 0], edges[:, 1]])
            col = np.concatenate([edges[:, 1], edges[:, 0]])
            adj_matrix = csr_matrix((data, (row, col)), shape=(n_faces, n_faces))
            
            n_components, _ = connected_components(adj_matrix, directed=False)
            return int(n_components)
        except ImportError:
            return -1


def compute_aabb(mesh: trimesh.Trimesh) -> List[float]:
    """Compute axis-aligned bounding box dimensions."""
    bounds = mesh.bounds
    dimensions = bounds[1] - bounds[0]
    return [round(float(d), 6) for d in dimensions]


def compute_anchor_origin(mesh: trimesh.Trimesh) -> List[float]:
    """Compute offset from mesh center to origin."""
    centroid = mesh.centroid
    return [round(float(-c), 6) for c in centroid]


# =============================================================================
# Quality Metrics (for "quality_metrics" section)
# =============================================================================

def compute_manifold_edge_ratio(mesh: trimesh.Trimesh) -> float:
    """Compute ratio of manifold edges to total edges."""
    try:
        edges_sorted = mesh.edges_sorted
        unique_edges, counts = np.unique(edges_sorted, axis=0, return_counts=True)
        
        if len(unique_edges) == 0:
            return 0.0
        
        manifold_edges = np.sum(counts == 2)
        total_edges = len(unique_edges)
        
        return manifold_edges / total_edges
    except:
        return -1.0


def count_degenerate_triangles(mesh: trimesh.Trimesh, area_threshold: float = 1e-10) -> int:
    """Count triangles with near-zero area."""
    areas = mesh.area_faces
    return int(np.sum(areas < area_threshold))


def compute_bounding_box_volume(mesh: trimesh.Trimesh) -> float:
    """Compute bounding box volume."""
    bounds = mesh.bounds
    dimensions = bounds[1] - bounds[0]
    return float(np.prod(dimensions))


def compute_mesh_volume(mesh: trimesh.Trimesh) -> float:
    """Compute mesh volume (convex hull for non-watertight)."""
    if mesh.is_watertight:
        return float(mesh.volume)
    else:
        try:
            return float(mesh.convex_hull.volume)
        except:
            return 0.0


def compute_collision_volume_ratio(collision_mesh: trimesh.Trimesh, main_mesh: trimesh.Trimesh) -> float:
    """Compute collision volume / bounding box volume ratio."""
    collision_volume = compute_mesh_volume(collision_mesh)
    bbox_volume = compute_bounding_box_volume(main_mesh)
    
    if bbox_volume <= 0:
        return 0.0
    
    return collision_volume / bbox_volume


def compute_surface_area(mesh: trimesh.Trimesh) -> float:
    """Compute total surface area."""
    return float(mesh.area)


def compute_average_edge_length(mesh: trimesh.Trimesh) -> float:
    """Compute average edge length using cached values."""
    if len(mesh.edges_unique_length) == 0:
        return 0.0
    return float(np.mean(mesh.edges_unique_length))


def compute_aspect_ratio(mesh: trimesh.Trimesh) -> float:
    """Compute bounding box aspect ratio."""
    bounds = mesh.bounds
    dimensions = bounds[1] - bounds[0]
    return float(np.max(dimensions) / np.min(dimensions)) if np.min(dimensions) > 0 else 0.0


def count_non_manifold_vertices(mesh: trimesh.Trimesh) -> int:
    """Count vertices on non-manifold edges."""
    try:
        edges_sorted = mesh.edges_sorted
        unique_edges, counts = np.unique(edges_sorted, axis=0, return_counts=True)
        
        non_manifold_mask = counts > 2
        non_manifold_edges = unique_edges[non_manifold_mask]
        
        if len(non_manifold_edges) == 0:
            return 0
            
        non_manifold_vertices = np.unique(non_manifold_edges.flatten())
        return len(non_manifold_vertices)
    except:
        return -1


def check_normal_consistency(mesh: trimesh.Trimesh) -> float:
    """Check if normals are consistently oriented."""
    try:
        if mesh.is_winding_consistent:
            return 100.0
        else:
            return 50.0
    except:
        return 0.0


def compute_mesh_complexity(mesh: trimesh.Trimesh) -> float:
    """Compute vertices per unit bounding box volume."""
    bbox_volume = compute_bounding_box_volume(mesh)
    if bbox_volume <= 0:
        return 0.0
    return len(mesh.vertices) / bbox_volume


def has_uv_coordinates(mesh: trimesh.Trimesh) -> bool:
    """Check for UV coordinates."""
    if hasattr(mesh.visual, 'uv') and mesh.visual.uv is not None:
        return len(mesh.visual.uv) > 0
    return False


# =============================================================================
# Main Analysis Function
# =============================================================================

def analyze_single_mesh(
    mesh_path: str,
    collision_mesh_path: Optional[str] = None,
    fast_mode: bool = False
) -> Dict[str, Any]:
    """
    Analyze a single mesh and return results in the target format.
    """
    mesh = None
    scene = None
    collision_mesh = None
    
    try:
        # Load scene once and extract both mesh and texture info
        scene = trimesh.load(mesh_path, force='scene')
        
        if isinstance(scene, trimesh.Trimesh):
            mesh = scene
            scene = None  # No separate scene needed
        else:
            # Use to_geometry() to apply node transforms and concatenate meshes
            # This is important for ABO and Objaverse which have scale/rotation transforms
            try:
                mesh = scene.to_geometry()
            except:
                # Fallback: manually extract and transform meshes
                meshes = []
                for node_name in scene.graph.nodes_geometry:
                    transform, geometry_name = scene.graph[node_name]
                    geometry = scene.geometry[geometry_name]
                    if isinstance(geometry, trimesh.Trimesh):
                        mesh_copy = geometry.copy()
                        mesh_copy.apply_transform(transform)
                        meshes.append(mesh_copy)
                
                if not meshes:
                    raise ValueError(f"No valid meshes found in {mesh_path}")
                
                mesh = trimesh.util.concatenate(meshes)
                del meshes
        
        collision_mesh = None
        if collision_mesh_path and os.path.exists(collision_mesh_path):
            try:
                collision_mesh = load_glb_mesh(collision_mesh_path)
            except:
                collision_mesh = None
        
        # Compute metrics
        manifold_ratio = compute_manifold_edge_ratio(mesh)
        
        # Build result structure
        result = {
            "details": {
                "asset_name": Path(mesh_path).stem,
                "asset_description": "",
                "brief_description": ""
            },
            "metrics": {
                "texture_size": max(get_texture_sizes(scene)) if scene else 0,
                "vertices": len(mesh.vertices),
                "decimation_faces": len(mesh.faces),
                "approx_islands": count_connected_components(mesh) if not fast_mode else -1,
                "collision_ratio": 0.0,
                "aabb": compute_aabb(mesh),
                "anchor_origin": compute_anchor_origin(mesh)
            },
            "quality_metrics": {
                "watertight_percent": round(manifold_ratio * 100.0, 2) if manifold_ratio >= 0 else -1,
                "manifold_edge_ratio": round(manifold_ratio, 4) if manifold_ratio >= 0 else -1,
                "degenerate_triangle_count": count_degenerate_triangles(mesh),
                "collision_volume_ratio": 0.0,
                "collision_vertices": 0,
                "collision_faces": 0,
                "additional_metrics": {
                    "surface_area": round(compute_surface_area(mesh), 6),
                    "mesh_volume": round(compute_mesh_volume(mesh), 6),
                    "bounding_box_volume": round(compute_bounding_box_volume(mesh), 6),
                    "average_edge_length": round(compute_average_edge_length(mesh), 6),
                    "aspect_ratio": round(compute_aspect_ratio(mesh), 4),
                    "non_manifold_vertices": count_non_manifold_vertices(mesh),
                    "has_uv_coordinates": has_uv_coordinates(mesh),
                    "unique_edges": len(mesh.edges_unique),
                    "euler_number": int(mesh.euler_number) if hasattr(mesh, 'euler_number') else None,
                    "normal_consistency_percent": round(check_normal_consistency(mesh), 2) if not fast_mode else -1,
                    "mesh_complexity": round(compute_mesh_complexity(mesh), 2) if not fast_mode else -1
                }
            }
        }
        
        # Add collision metrics if available
        if collision_mesh is not None:
            collision_ratio = compute_collision_volume_ratio(collision_mesh, mesh)
            result["metrics"]["collision_ratio"] = round(collision_ratio, 4)
            result["quality_metrics"]["collision_volume_ratio"] = round(collision_ratio, 4)
            result["quality_metrics"]["collision_vertices"] = len(collision_mesh.vertices)
            result["quality_metrics"]["collision_faces"] = len(collision_mesh.faces)
            # Store triangle count of the hull
            result["metrics"]["collision_triangles"] = len(collision_mesh.faces)
            # Compute vertex containment percentage (percentage of mesh vertices inside the hull)
            try:
                inside = collision_mesh.contains(mesh.vertices)
                containment_percent = float(np.mean(inside) * 100.0)
            except Exception:
                containment_percent = 0.0
            result["quality_metrics"]["vertex_containment_percent"] = round(containment_percent, 2)
        
        return result
    
    finally:
        # Explicit cleanup to prevent memory leaks
        del mesh
        del scene
        del collision_mesh
        gc.collect()


def process_mesh_file(args: Tuple[str, Optional[str], bool, str, Dict]) -> Tuple[str, Optional[Dict], Optional[str]]:
    """
    Process a single mesh file (used for parallel processing).
    Returns: (asset_id, result_dict or None, error_message or None)
    """
    mesh_path, collision_path, fast_mode, asset_id, metadata = args
    
    try:
        result = analyze_single_mesh(mesh_path, collision_path, fast_mode)
        
        # Add metadata (name, description) from the loaded metadata
        if metadata:
            source = metadata.get("source", "")
            
            # Get the display name (short name)
            asset_name = metadata.get("name")
            # If name is missing or generic like "model", use asset_id with underscores replaced
            if not asset_name or asset_name.lower() == "model":
                asset_name = asset_id.replace('_', ' ')
            
            # Get the description - handle different dataset structures
            if source == "abo":
                # ABO: use product_title as description (full Amazon listing)
                description = metadata.get("product_title") or metadata.get("description")
            elif source == "hssd":
                # HSSD: description may be null, use category as fallback
                description = metadata.get("description")
                if not description and metadata.get("category"):
                    description = f"HSSD {metadata.get('category')} object"
            elif source == "gso":
                # GSO: use the folder name as description (same as name)
                description = metadata.get("description") or asset_id.replace('_', ' ')
            elif source == "objaverse":
                # Objaverse: has actual descriptions
                description = metadata.get("description")
            else:
                description = metadata.get("description")
            
            # Get brief description (category or short summary)
            brief = metadata.get("category")
            if not brief and metadata.get("categories"):
                cats = metadata.get("categories")
                brief = cats[0] if isinstance(cats, list) and cats else None
            
            result["details"]["asset_name"] = asset_name
            result["details"]["asset_description"] = description
            result["details"]["brief_description"] = brief
            
            # Add extra metadata fields
            result["details"]["source"] = source
            result["details"]["has_collision_mesh"] = metadata.get("has_collision_mesh")
            
            # Dataset-specific fields
            if source == "abo":
                result["details"]["brand"] = metadata.get("brand")
                result["details"]["color"] = metadata.get("color")
                result["details"]["material"] = metadata.get("material")
            elif source == "hssd":
                result["details"]["is_articulated"] = metadata.get("is_articulated")
                result["details"]["is_pickable"] = metadata.get("is_pickable")
                result["details"]["wordnet_synset"] = metadata.get("wordnet_synset")
            elif source == "objaverse":
                if metadata.get("tags"):
                    result["details"]["tags"] = metadata.get("tags")
                if metadata.get("categories"):
                    result["details"]["categories"] = metadata.get("categories")
                result["details"]["author"] = metadata.get("author")
                result["details"]["license"] = metadata.get("license")
        else:
            # No metadata - use asset_id as name
            result["details"]["asset_name"] = asset_id.replace('_', ' ')
            result["details"]["asset_description"] = asset_id.replace('_', ' ')
        
        return (asset_id, result, None)
    except Exception as e:
        error_msg = f"{str(e)}\n{traceback.format_exc()}"
        return (asset_id, None, error_msg)


# =============================================================================
# Dataset Discovery
# =============================================================================

def discover_hssd_pairs(dataset_dir: str) -> List[Tuple[str, str, Optional[str]]]:
    """
    Discover HSSD mesh pairs (visual + collider).
    Returns: List of (asset_id, mesh_path, collider_path or None)
    """
    pairs = []
    files = os.listdir(dataset_dir)
    
    # Find all visual meshes (not .collider.glb or .filteredSupportSurface.glb)
    visual_meshes = [f for f in files if f.endswith('.glb') 
                    and not f.endswith('.collider.glb')
                    and not f.endswith('.filteredSupportSurface.glb')]
    
    for mesh_file in visual_meshes:
        asset_id = mesh_file.replace('.glb', '')
        mesh_path = os.path.join(dataset_dir, mesh_file)
        
        # Look for matching collider
        collider_file = asset_id + '.collider.glb'
        collider_path = os.path.join(dataset_dir, collider_file)
        
        if not os.path.exists(collider_path):
            collider_path = None
        
        pairs.append((asset_id, mesh_path, collider_path))
    
    return pairs


def discover_simple_meshes(dataset_dir: str) -> List[Tuple[str, str, Optional[str]]]:
    """
    Discover simple meshes (GLB/OBJ files in flat folder).
    Automatically links <asset_id>.collider.glb if present.
    Returns: List of (asset_id, mesh_path, collision_path)
    """
    meshes = []
    files = os.listdir(dataset_dir)
    
    # Filter for main meshes (exclude colliders)
    main_meshes = [f for f in files if (f.endswith('.glb') or f.endswith('.obj')) 
                   and not f.endswith('.collider.glb') 
                   and not f.endswith('.collider.obj')]
    
    for f in main_meshes:
        asset_id = os.path.splitext(f)[0]
        mesh_path = os.path.join(dataset_dir, f)
        
        # Check for matching collider
        collider_glb = asset_id + ".collider.glb"
        collider_obj = asset_id + ".collider.obj"
        
        collision_path = None
        if collider_glb in files:
            collision_path = os.path.join(dataset_dir, collider_glb)
        elif collider_obj in files:
            collision_path = os.path.join(dataset_dir, collider_obj)
            
        meshes.append((asset_id, mesh_path, collision_path))
    
    return meshes


def discover_gso_meshes(dataset_dir: str) -> List[Tuple[str, str, Optional[str]]]:
    """
    Discover GSO meshes (GLB or OBJ files in nested folder structure).
    Structure: gso-sym/{object_name}/meshes/model.glb (or model.obj)
    Prefers GLB over OBJ if both exist.
    Returns: List of (asset_id, mesh_path, None)
    """
    meshes = []
    
    gso_sym_dir = os.path.join(dataset_dir, 'gso-sym')
    if not os.path.exists(gso_sym_dir):
        # Fallback to simple mesh discovery if no gso-sym folder
        return discover_simple_meshes(dataset_dir)
    
    for obj_name in os.listdir(gso_sym_dir):
        obj_dir = os.path.join(gso_sym_dir, obj_name, 'meshes')
        if os.path.isdir(obj_dir):
            # Prefer GLB over OBJ
            glb_path = os.path.join(obj_dir, 'model.glb')
            obj_path = os.path.join(obj_dir, 'model.obj')
            
            if os.path.exists(glb_path):
                meshes.append((obj_name, glb_path, None))
            elif os.path.exists(obj_path):
                meshes.append((obj_name, obj_path, None))
    
    return meshes


def discover_all_datasets(benchmarks_dir: str) -> Dict[str, List[Tuple[str, str, Optional[str]]]]:
    """
    Discover all datasets and their meshes.
    Returns: {dataset_name: [(asset_id, mesh_path, collision_path), ...]}
    """
    datasets = {}
    
    for dataset_name in os.listdir(benchmarks_dir):
        dataset_dir = os.path.join(benchmarks_dir, dataset_name)
        
        if not os.path.isdir(dataset_dir):
            continue
        
        # Skip empty directories
        if not os.listdir(dataset_dir):
            continue
        
        if dataset_name == 'hssd':
            # HSSD has collision pairs
            datasets[dataset_name] = discover_hssd_pairs(dataset_dir)
        elif dataset_name == 'gso':
            # GSO has nested folder structure with OBJ files
            datasets[dataset_name] = discover_gso_meshes(dataset_dir)
        else:
            # Other datasets have simple meshes (GLB/OBJ in flat folder)
            datasets[dataset_name] = discover_simple_meshes(dataset_dir)
    
    return datasets


# =============================================================================
# Metadata Loading
# =============================================================================

def load_dataset_metadata(benchmarks_dir: str, dataset_name: str) -> Dict[str, Any]:
    """Load metadata for a dataset from the metadata JSON file."""
    metadata_path = os.path.join(benchmarks_dir, "metadata", f"{dataset_name}_metadata.json")
    
    if os.path.exists(metadata_path):
        try:
            with open(metadata_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            print(f"  Warning: Could not load metadata from {metadata_path}: {e}")
    
    return {}


# =============================================================================
# Batch Processing
# =============================================================================

def process_dataset(
    dataset_name: str,
    mesh_list: List[Tuple[str, str, Optional[str]]],
    output_dir: str,
    benchmarks_dir: str = "dataset_benchmarks",
    fast_mode: bool = False,
    parallel: bool = True,
    max_workers: int = None,
    verbose: bool = False,
    incremental_save: bool = True
) -> Dict[str, Any]:
    """
    Process all meshes in a dataset.
    Supports incremental saving and resuming from partial results.
    """
    if max_workers is None:
        max_workers = max(1, multiprocessing.cpu_count() - 1)
    
    # Ensure output directory exists early for incremental saves
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, f"{dataset_name}_metrics.json")
    error_file = os.path.join(output_dir, f"{dataset_name}_errors.json")
    
    # Load existing results if available (for resuming)
    results = {}
    errors = {}
    
    if incremental_save and os.path.exists(output_file):
        try:
            with open(output_file, 'r', encoding='utf-8') as f:
                results = json.load(f)
            if verbose:
                print(f"  Loaded {len(results)} existing results from {output_file}")
        except Exception as e:
            if verbose:
                print(f"  Warning: Could not load existing results: {e}")
    
    if incremental_save and os.path.exists(error_file):
        try:
            with open(error_file, 'r', encoding='utf-8') as f:
                errors = json.load(f)
        except:
            pass
    
    # Load metadata for this dataset
    metadata = load_dataset_metadata(benchmarks_dir, dataset_name)
    if verbose and metadata:
        print(f"  Loaded metadata for {len(metadata)} assets")
    
    total = len(mesh_list)
    
    # Filter out already processed meshes
    if incremental_save:
        already_done = set(results.keys()) | set(errors.keys())
        mesh_list = [(aid, mp, cp) for aid, mp, cp in mesh_list if aid not in already_done]
        if verbose and len(already_done) > 0:
            print(f"  Skipping {len(already_done)} already processed, {len(mesh_list)} remaining")
    
    remaining = len(mesh_list)
    
    if remaining == 0:
        if verbose:
            print(f"  All {total} meshes already processed!")
        return {
            "dataset": dataset_name,
            "total": total,
            "successful": len(results),
            "failed": len(errors),
            "elapsed_seconds": 0,
            "output_file": output_file
        }
    
    if verbose:
        print(f"\n[{dataset_name}] Processing {remaining} meshes...")
    
    start_time = time.time()
    
    # Prepare arguments (now includes metadata)
    args_list = [
        (mesh_path, collision_path, fast_mode, asset_id, metadata.get(asset_id, {}))
        for asset_id, mesh_path, collision_path in mesh_list
    ]
    
    def save_incremental():
        """Save current results to disk."""
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        if errors:
            with open(error_file, 'w', encoding='utf-8') as f:
                json.dump(errors, f, indent=2, ensure_ascii=False)
    
    if parallel and remaining > 1:
        # Parallel processing with robust error handling
        # Process in batches to recover from worker crashes
        batch_size = 50  # Larger batches = less overhead from pool creation
        completed = 0
        
        for batch_start in range(0, remaining, batch_size):
            batch_end = min(batch_start + batch_size, remaining)
            batch_args = args_list[batch_start:batch_end]
            
            try:
                with ProcessPoolExecutor(max_workers=max_workers) as executor:
                    futures = {executor.submit(process_mesh_file, args): args[3] for args in batch_args}
                    
                    for future in as_completed(futures):
                        asset_id = futures[future]
                        try:
                            returned_id, result, error = future.result(timeout=120)
                            if result:
                                results[returned_id] = result
                            if error:
                                errors[returned_id] = error
                        except Exception as e:
                            errors[asset_id] = f"Worker crash: {str(e)}"
                        
                        completed += 1
                        
                        if verbose and completed % 10 == 0:
                            elapsed = time.time() - start_time
                            rate = completed / elapsed if elapsed > 0 else 0
                            eta = (remaining - completed) / rate if rate > 0 else 0
                            print(f"  Progress: {completed}/{remaining} ({rate:.1f}/s, ETA: {eta:.0f}s)")
            
            except Exception as e:
                # Pool broke, process remaining batch items sequentially
                if verbose:
                    print(f"  Warning: Pool error, processing batch sequentially: {e}")
                for args in batch_args:
                    asset_id = args[3]
                    if asset_id not in results and asset_id not in errors:
                        try:
                            returned_id, result, error = process_mesh_file(args)
                            if result:
                                results[returned_id] = result
                            if error:
                                errors[returned_id] = error
                        except Exception as inner_e:
                            errors[asset_id] = f"Sequential fallback error: {str(inner_e)}"
                        completed += 1
            
            # Incremental save after each batch
            if incremental_save:
                save_incremental()
                if verbose and (batch_end % 50 == 0 or batch_end == remaining):
                    print(f"  [Saved checkpoint: {len(results)} results, {len(errors)} errors]")
            
            # Force garbage collection after each batch to prevent memory growth
            gc.collect()
    else:
        # Sequential processing
        for i, args in enumerate(args_list):
            asset_id, result, error = process_mesh_file(args)
            
            if result:
                results[asset_id] = result
            if error:
                errors[asset_id] = error
            
            if verbose and (i + 1) % 10 == 0:
                print(f"  Progress: {i + 1}/{remaining}")
            
            # Incremental save every 25 meshes (less frequent to reduce IO overhead)
            if incremental_save and (i + 1) % 25 == 0:
                save_incremental()
                gc.collect()  # Force garbage collection
        
        # Final incremental save
        if incremental_save:
            save_incremental()
    
    elapsed = time.time() - start_time
    
    if verbose:
        print(f"  Completed: {len(results)} successful, {len(errors)} failed in {elapsed:.1f}s")
    
    # Final save (redundant but ensures everything is saved)
    os.makedirs(output_dir, exist_ok=True)
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    if errors:
        with open(error_file, 'w', encoding='utf-8') as f:
            json.dump(errors, f, indent=2, ensure_ascii=False)
    
    return {
        "dataset": dataset_name,
        "total": total,
        "successful": len(results),
        "failed": len(errors),
        "elapsed_seconds": round(elapsed, 2),
        "output_file": output_file
    }


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Batch process dataset meshes for quality metrics."
    )
    parser.add_argument(
        "--benchmarks",
        type=str,
        default="dataset_benchmarks",
        help="Path to dataset_benchmarks directory"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="results",
        help="Output directory for results JSON files"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Process only this dataset (e.g., 'objaverse', 'abo', 'hssd')"
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Fast mode: skip slow computations (islands, normal consistency)"
    )
    parser.add_argument(
        "--sequential",
        action="store_true",
        help="Disable parallel processing"
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Number of parallel workers (default: CPU count - 1)"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print progress messages"
    )
    parser.add_argument(
        "--single",
        type=str,
        default=None,
        help="Process a single mesh file and print result"
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Start fresh, don't resume from existing partial results"
    )
    parser.add_argument(
        "--no-incremental",
        action="store_true",
        help="Disable incremental saving (save only at end)"
    )
    
    args = parser.parse_args()
    
    # Single file mode
    if args.single:
        if not os.path.exists(args.single):
            print(f"Error: File not found: {args.single}")
            return 1
        
        result = analyze_single_mesh(args.single, fast_mode=args.fast)
        print(json.dumps(result, indent=2))
        return 0
    
    # Batch mode
    benchmarks_dir = args.benchmarks
    if not os.path.exists(benchmarks_dir):
        print(f"Error: Benchmarks directory not found: {benchmarks_dir}")
        return 1
    
    # Discover datasets
    if args.verbose:
        print(f"Discovering datasets in {benchmarks_dir}...")
    
    datasets = discover_all_datasets(benchmarks_dir)
    
    if not datasets:
        print("No datasets found!")
        return 1
    
    if args.verbose:
        for name, meshes in datasets.items():
            print(f"  {name}: {len(meshes)} meshes")
    
    # Filter to single dataset if specified
    if args.dataset:
        if args.dataset not in datasets:
            print(f"Error: Dataset '{args.dataset}' not found. Available: {list(datasets.keys())}")
            return 1
        datasets = {args.dataset: datasets[args.dataset]}
    
    # Handle --no-resume: delete existing results files
    if args.no_resume:
        for dataset_name in datasets.keys():
            metrics_file = os.path.join(args.output, f"{dataset_name}_metrics.json")
            errors_file = os.path.join(args.output, f"{dataset_name}_errors.json")
            if os.path.exists(metrics_file):
                os.remove(metrics_file)
                if args.verbose:
                    print(f"  Removed existing {metrics_file}")
            if os.path.exists(errors_file):
                os.remove(errors_file)
                if args.verbose:
                    print(f"  Removed existing {errors_file}")
    
    incremental_save = not args.no_incremental
    
    # Process datasets
    summaries = []
    for dataset_name, mesh_list in datasets.items():
        summary = process_dataset(
            dataset_name,
            mesh_list,
            args.output,
            benchmarks_dir=benchmarks_dir,
            fast_mode=args.fast,
            parallel=not args.sequential,
            max_workers=args.workers,
            verbose=args.verbose,
            incremental_save=incremental_save
        )
        summaries.append(summary)
    
    # Print summary
    print("\n" + "=" * 60)
    print("BATCH PROCESSING COMPLETE")
    print("=" * 60)
    
    total_meshes = sum(s["total"] for s in summaries)
    total_success = sum(s["successful"] for s in summaries)
    total_failed = sum(s["failed"] for s in summaries)
    total_time = sum(s["elapsed_seconds"] for s in summaries)
    
    for s in summaries:
        print(f"\n{s['dataset']}:")
        print(f"  Processed: {s['successful']}/{s['total']} ({s['failed']} failed)")
        print(f"  Time: {s['elapsed_seconds']}s")
        print(f"  Output: {s['output_file']}")
    
    print(f"\nTotal: {total_success}/{total_meshes} meshes in {total_time:.1f}s")
    
    return 0


if __name__ == "__main__":
    # Required for Windows multiprocessing
    multiprocessing.freeze_support()
    sys.exit(main())
