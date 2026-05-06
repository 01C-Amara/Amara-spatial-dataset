#!/usr/bin/env python3
"""Convert a single GLB to THOR pkl.gz format. Used with xargs for parallelism."""

import gzip
import os
import pickle
import sys

import numpy as np
import trimesh
from PIL import Image


def extract_texture(source, attr, size=(512, 512)):
    # Try individual geometries first (Scene has per-geometry materials)
    geoms = []
    if isinstance(source, trimesh.Scene):
        geoms = list(source.geometry.values())
    elif isinstance(source, trimesh.Trimesh):
        geoms = [source]

    for geom in geoms:
        try:
            if hasattr(geom, "visual") and hasattr(geom.visual, "material"):
                tex = getattr(geom.visual.material, attr, None)
                if isinstance(tex, Image.Image):
                    return tex.convert("RGB").resize(size)
                if isinstance(tex, np.ndarray):
                    return Image.fromarray(tex).convert("RGB").resize(size)
        except Exception:
            continue

    return Image.new("RGB", size, (180, 180, 180) if attr == "baseColorTexture" else (0, 0, 0))


def flatten(scene_or_mesh):
    if isinstance(scene_or_mesh, trimesh.Scene):
        meshes = []
        for name, geom in scene_or_mesh.geometry.items():
            if isinstance(geom, trimesh.Trimesh):
                try:
                    t = scene_or_mesh.graph.get(name)[0]
                    geom = geom.copy().apply_transform(t)
                except Exception:
                    pass
                meshes.append(geom)
        return trimesh.util.concatenate(meshes) if meshes else None
    return scene_or_mesh


def main():
    glb_path = sys.argv[1]
    output_dir = sys.argv[2] if len(sys.argv) > 2 else os.path.expanduser("~/.objathor-assets/spatial10k/assets")

    basename = os.path.basename(glb_path).replace(".glb", "")
    asset_id = basename
    asset_dir = os.path.join(output_dir, asset_id)
    pkl_path = os.path.join(asset_dir, f"{asset_id}.pkl.gz")

    if os.path.exists(pkl_path):
        return

    collision_glb = glb_path.replace(".glb", ".collision.glb")
    if not os.path.exists(collision_glb):
        collision_glb = None

    try:
        raw = trimesh.load(glb_path, force=None)
        mesh = flatten(raw)
        if mesh is None:
            print(f"FAIL {asset_id}: no geometry", file=sys.stderr)
            return

        os.makedirs(asset_dir, exist_ok=True)

        src = raw if isinstance(raw, trimesh.Scene) else mesh
        extract_texture(src, "baseColorTexture").save(os.path.join(asset_dir, "albedo.jpg"), quality=85)
        extract_texture(src, "normalTexture").save(os.path.join(asset_dir, "normal.jpg"), quality=85)
        extract_texture(src, "emissiveTexture").save(os.path.join(asset_dir, "emission.jpg"), quality=85)

        verts = [{"x": float(v[0]), "y": float(v[1]), "z": float(v[2])} for v in mesh.vertices]
        norms = [{"x": float(n[0]), "y": float(n[1]), "z": float(n[2])} for n in mesh.vertex_normals]
        tris = mesh.faces.flatten().tolist()

        if hasattr(mesh.visual, "uv") and mesh.visual.uv is not None:
            uvs = [{"x": float(u[0]), "y": float(u[1])} for u in mesh.visual.uv]
        else:
            uvs = [{"x": 0.0, "y": 0.0}] * len(mesh.vertices)

        try:
            pts = mesh.sample(100)
        except Exception:
            pts = mesh.bounds
        vis = [{"x": float(p[0]), "y": float(p[1]), "z": float(p[2])} for p in pts]

        # Collider
        if collision_glb:
            try:
                cm = flatten(trimesh.load(collision_glb, force=None))
                if cm is None:
                    cm = mesh
            except Exception:
                cm = mesh
        else:
            cm = mesh
        bounds = cm.bounds
        center = (bounds[0] + bounds[1]) / 2
        ext = bounds[1] - bounds[0]
        colliders = [{
            "center": {"x": float(center[0]), "y": float(center[1]), "z": float(center[2])},
            "size": {"x": float(ext[0]), "y": float(ext[1]), "z": float(ext[2])},
            "rotation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0},
        }]

        thor = {
            "action": "CreateObjectPrefab",
            "name": asset_id,
            "receptacleCandidate": False,
            "albedoTexturePath": f"/root/processed_models/{asset_id}/albedo.jpg",
            "normalTexturePath": f"/root/processed_models/{asset_id}/normal.jpg",
            "emissionTexturePath": f"/root/processed_models/{asset_id}/emission.jpg",
            "vertices": verts,
            "triangles": tris,
            "normals": norms,
            "visibilityPoints": vis,
            "uvs": uvs,
            "yRotOffset": np.float64(0.0),
            "colliders": colliders,
        }

        with gzip.open(pkl_path, "wb") as f:
            pickle.dump(thor, f)

    except Exception as e:
        print(f"FAIL {asset_id}: {e}", file=sys.stderr)


if __name__ == "__main__":
    main()
