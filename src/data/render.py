"""Unified HDRI render pipeline for AmaraSpatial and Objaverse meshes.

One shader, one HDRI, one tonemap, one camera math — applied identically to both
datasets so the CLIP embeddings compared in the paper are pipeline-symmetric.
"""

import os
from pathlib import Path

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")

import cv2
import numpy as np
import trimesh
from PIL import Image


def _unit(v):
    a = np.array(v, dtype=float)
    return a / np.linalg.norm(a)


L_KEY  = _unit([0.4, 0.6, 1.0])
L_FILL = _unit([-0.6, 0.2, 0.3])
L_RIM  = _unit([0.0, 0.5, -0.8])
BASE_RGB = np.array([170.0, 175.0, 185.0])

ORTHO_VIEWS = {
    "front": (np.array([0.0, 0.0,  1.0]), np.array([0.0, 1.0, 0.0])),
    "right": (np.array([1.0, 0.0,  0.0]), np.array([0.0, 1.0, 0.0])),
    "back":  (np.array([0.0, 0.0, -1.0]), np.array([0.0, 1.0, 0.0])),
    "left":  (np.array([-1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])),
}


def parse_color(value):
    value = value.strip()
    if value.startswith("#"):
        value = value[1:]
        if len(value) != 6:
            raise ValueError("hex color must be #RRGGBB")
        return tuple(int(value[i:i + 2], 16) for i in (0, 2, 4))
    parts = [int(p.strip()) for p in value.split(",")]
    if len(parts) != 3:
        raise ValueError("color must be #RRGGBB or R,G,B")
    return tuple(max(0, min(255, p)) for p in parts)


def load_mesh(glb_path):
    loaded = trimesh.load(str(glb_path), force="mesh", process=False)
    if isinstance(loaded, trimesh.Scene):
        if not loaded.geometry:
            raise ValueError("empty scene")
        mesh = loaded.dump(concatenate=True)
    elif isinstance(loaded, trimesh.Trimesh):
        mesh = loaded
    else:
        raise ValueError(f"unsupported mesh type: {type(loaded).__name__}")
    if not isinstance(mesh, trimesh.Trimesh):
        raise ValueError("scene.dump did not produce a Trimesh")
    mesh.apply_translation(-mesh.centroid)
    ext = mesh.bounding_box.extents.max()
    if ext > 0:
        mesh.apply_scale(1.0 / ext)
    return mesh


def load_hdri(path, exposure=1.15):
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"could not read HDRI: {path}")
    if img.ndim == 2:
        img = np.repeat(img[:, :, None], 3, axis=2)
    if img.shape[2] > 3:
        img = img[:, :, :3]
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32)
    img = np.maximum(np.nan_to_num(img, nan=0.0, posinf=0.0, neginf=0.0), 0.0)
    ref = float(np.percentile(img, 95))
    if ref > 1e-6:
        img = img / ref
    return img * exposure


def sample_env(env, dirs):
    dirs = dirs / np.linalg.norm(dirs, axis=1, keepdims=True).clip(min=1e-8)
    h, w = env.shape[:2]
    u = (np.arctan2(dirs[:, 0], dirs[:, 2]) / (2.0 * np.pi) + 0.5) % 1.0
    v = np.arccos(np.clip(dirs[:, 1], -1.0, 1.0)) / np.pi
    x = u * (w - 1); y = v * (h - 1)
    x0 = np.floor(x).astype(int); y0 = np.floor(y).astype(int)
    x1 = (x0 + 1) % w; y1 = np.clip(y0 + 1, 0, h - 1)
    wx = (x - x0)[:, None]; wy = (y - y0)[:, None]
    top = env[y0, x0] * (1.0 - wx) + env[y0, x1] * wx
    bot = env[y1, x0] * (1.0 - wx) + env[y1, x1] * wx
    return top * (1.0 - wy) + bot * wy


def aces_tonemap(x):
    return np.clip((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0)


def gamma_encode(x):
    return np.clip(x, 0.0, 1.0) ** (1.0 / 2.2)


def _extract_texture(mesh):
    try:
        vis = mesh.visual
        uv = getattr(vis, "uv", None)
        mat = getattr(vis, "material", None)
        if uv is None or mat is None:
            return None, None
        img = getattr(mat, "image", None) or getattr(mat, "baseColorTexture", None)
        if img is None:
            return None, None
        return np.array(img.convert("RGB"), dtype=float), np.array(uv, dtype=float)
    except Exception:
        return None, None


def _bake_vertex_colors(mesh):
    try:
        return mesh.visual.to_color().vertex_colors[:, :3].astype(float)
    except Exception:
        return None


def _sample_texture(tex, uv_arr, faces, locs, tri_idx, verts):
    th, tw = tex.shape[:2]
    if len(uv_arr) == len(verts):
        face_uvs = uv_arr[faces[tri_idx]]
    elif len(uv_arr) == len(faces) * 3:
        face_uvs = uv_arr.reshape(-1, 3, 2)[tri_idx]
    else:
        raise ValueError(f"unexpected UV length {len(uv_arr)}")
    tv = verts[faces[tri_idx]]
    v0, v1, v2 = tv[:, 0], tv[:, 1], tv[:, 2]
    e1, e2 = v1 - v0, v2 - v0; pp = locs - v0
    d00 = np.einsum("ni,ni->n", e1, e1); d01 = np.einsum("ni,ni->n", e1, e2)
    d11 = np.einsum("ni,ni->n", e2, e2); d20 = np.einsum("ni,ni->n", pp, e1)
    d21 = np.einsum("ni,ni->n", pp, e2)
    denom = np.maximum(d00 * d11 - d01 * d01, 1e-12)
    bv = np.clip((d11 * d20 - d01 * d21) / denom, 0, 1)
    bw = np.clip((d00 * d21 - d01 * d20) / denom, 0, 1)
    bu = np.clip(1.0 - bv - bw, 0, 1)
    uv = bu[:, None] * face_uvs[:, 0] + bv[:, None] * face_uvs[:, 1] + bw[:, None] * face_uvs[:, 2]
    x = (uv[:, 0] % 1.0) * (tw - 1); y = ((1.0 - uv[:, 1]) % 1.0) * (th - 1)
    x0 = np.floor(x).astype(int); y0 = np.floor(y).astype(int)
    x1 = np.clip(x0 + 1, 0, tw - 1); y1 = np.clip(y0 + 1, 0, th - 1)
    wx = (x - x0)[:, None]; wy = (y - y0)[:, None]
    top = tex[y0, x0] * (1.0 - wx) + tex[y0, x1] * wx
    bot = tex[y1, x0] * (1.0 - wx) + tex[y1, x1] * wx
    return top * (1.0 - wy) + bot * wy


def _surface_base(mesh, locs, tri_idx, tex, uv_arr, vertex_colors):
    base = None
    if tex is not None and uv_arr is not None:
        try:
            base = _sample_texture(tex, uv_arr, mesh.faces, locs, tri_idx, mesh.vertices)
        except Exception:
            base = None
    if base is None and vertex_colors is not None:
        base = vertex_colors[mesh.faces[tri_idx, 0]]
    if base is None:
        base = np.broadcast_to(BASE_RGB, (len(tri_idx), 3)).copy()
    return np.clip(base / 255.0, 0.0, 1.0)


def shade(dirs, normals, ray_idx, tri_idx, mesh, locs, tex, uv_arr, vertex_colors,
          env, size, bg_rgb, img=None, pixel_idx=None):
    if img is None:
        img = np.full((size, size, 3), bg_rgb, dtype=np.uint8)
    if not len(ray_idx):
        return img
    view = -dirs[ray_idx]
    n = normals.copy()
    facing = np.einsum("ni,ni->n", n, view)[:, None]
    n = np.where(facing < 0.0, -n, n)
    n = n / np.linalg.norm(n, axis=1, keepdims=True).clip(min=1e-8)

    base = _surface_base(mesh, locs, tri_idx, tex, uv_arr, vertex_colors)
    base_linear = base ** 2.2

    env_normal = sample_env(env, n)
    ambient = np.percentile(env.reshape(-1, 3), 85, axis=0)[None, :]
    key_color  = sample_env(env, np.repeat(L_KEY[None, :],  len(n), axis=0))
    fill_color = sample_env(env, np.repeat(L_FILL[None, :], len(n), axis=0))
    rim_color  = sample_env(env, np.repeat(L_RIM[None, :],  len(n), axis=0))

    d_key  = np.clip(n @ L_KEY,  0.0, 1.0)[:, None]
    d_fill = np.clip(n @ L_FILL, 0.0, 1.0)[:, None]
    d_rim  = np.clip(n @ L_RIM,  0.0, 1.0)[:, None]
    hemi = np.clip(0.45 + 0.55 * n[:, 1:2], 0.20, 1.0)
    diffuse = (
        ambient * 0.48
        + env_normal * (0.08 + 0.12 * hemi)
        + key_color  * d_key  * 0.40
        + fill_color * d_fill * 0.16
        + rim_color  * d_rim  * 0.16
    )

    refl = 2.0 * np.einsum("ni,ni->n", n, view)[:, None] * n - view
    env_refl = sample_env(env, refl)
    fresnel = (1.0 - np.clip(np.einsum("ni,ni->n", n, view), 0.0, 1.0))[:, None] ** 5.0
    specular = env_refl * (0.045 + 0.16 * fresnel)

    color = (base_linear * diffuse + specular) * 1.03
    color = gamma_encode(aces_tonemap(color))
    color = np.clip((color - 0.5) * 1.08 + 0.5, 0.0, 1.0)
    out_idx = ray_idx if pixel_idx is None else pixel_idx[ray_idx]
    img[out_idx // size, out_idx % size] = np.clip(color * 255.0, 0, 255).astype(np.uint8)
    return img


def _trace_tile(mesh, origins, dirs):
    locs, ray_idx, tri_idx = mesh.ray.intersects_location(origins, dirs, multiple_hits=False)
    normals = mesh.face_normals[tri_idx] if len(tri_idx) else np.zeros((0, 3))
    return locs, ray_idx, tri_idx, normals


def _shade_image(mesh, gen_rays, size, env, bg_rgb, tex, uv_arr, vertex_colors, tile_size=128):
    img = np.full((size, size, 3), bg_rgb, dtype=np.uint8)
    tile_size = max(16, int(tile_size))
    for y0 in range(0, size, tile_size):
        y1 = min(size, y0 + tile_size)
        for x0 in range(0, size, tile_size):
            x1 = min(size, x0 + tile_size)
            origins, dirs = gen_rays(x0, x1, y0, y1)
            locs, ray_idx, tri_idx, normals = _trace_tile(mesh, origins, dirs)
            pixel_idx = (np.arange(y0, y1, dtype=np.int64)[:, None] * size
                         + np.arange(x0, x1, dtype=np.int64)[None, :]).ravel()
            shade(dirs, normals, ray_idx, tri_idx, mesh, locs, tex, uv_arr, vertex_colors,
                  env, size, bg_rgb, img=img, pixel_idx=pixel_idx)
    return img


def render_ortho(mesh, view_dir, world_up, env, size, bg_rgb, tex=None, uv_arr=None,
                 vertex_colors=None, tile_size=128, fit_margin=0.58):
    forward = -_unit(view_dir)
    right = _unit(np.cross(forward, world_up))
    up = np.cross(right, forward)
    extents = mesh.bounds[1] - mesh.bounds[0]
    half_extent = np.max(extents) * fit_margin
    cam_distance = np.max(extents) * 2.0
    center = (mesh.bounds[0] + mesh.bounds[1]) * 0.5
    cam_center = center - forward * cam_distance
    ux = np.linspace(-half_extent, half_extent, size)
    uy = np.linspace(half_extent, -half_extent, size)

    def gen_rays(x0, x1, y0, y1):
        gx, gy = np.meshgrid(ux[x0:x1], uy[y0:y1])
        n = (y1 - y0) * (x1 - x0)
        origins = (cam_center[None, :]
                   + gx.ravel()[:, None] * right[None, :]
                   + gy.ravel()[:, None] * up[None, :])
        dirs = np.tile(forward, (n, 1))
        return origins, dirs

    return _shade_image(mesh, gen_rays, size, env, bg_rgb, tex, uv_arr, vertex_colors, tile_size)


def render_perspective(mesh, env, size, bg_rgb, pitch_deg=35.0, yaw_deg=45.0,
                       tex=None, uv_arr=None, vertex_colors=None, tile_size=128, margin=1.6):
    bounds = mesh.bounds
    extents = bounds[1] - bounds[0]
    center = (bounds[0] + bounds[1]) * 0.5
    fov = np.pi / 3.0
    pitch = np.radians(pitch_deg); yaw = np.radians(yaw_deg)
    rotated_w = extents[0] * abs(np.cos(yaw)) + extents[2] * abs(np.sin(yaw))
    rotated_d = extents[0] * abs(np.sin(yaw)) + extents[2] * abs(np.cos(yaw))
    effective_h = extents[1] * np.cos(pitch) + rotated_d * np.sin(pitch)
    d = max(rotated_w, effective_h) / 2.0 * margin / np.tan(fov / 2.0)
    cam = np.array([
        center[0] + d * np.sin(yaw) * np.cos(pitch),
        center[1] + d * np.sin(pitch),
        center[2] + d * np.cos(yaw) * np.cos(pitch),
    ])
    forward = _unit(center - cam)
    right = _unit(np.cross(forward, np.array([0.0, 1.0, 0.0])))
    up = np.cross(right, forward)
    half_h = np.tan(fov / 2.0)
    px = np.linspace(-half_h, half_h, size)
    py = np.linspace(half_h, -half_h, size)

    def gen_rays(x0, x1, y0, y1):
        gx, gy = np.meshgrid(px[x0:x1], py[y0:y1])
        n = (y1 - y0) * (x1 - x0)
        dirs = (gx.ravel()[:, None] * right[None, :]
                + gy.ravel()[:, None] * up[None, :]
                + forward[None, :])
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        origins = np.tile(cam, (n, 1))
        return origins, dirs

    return _shade_image(mesh, gen_rays, size, env, bg_rgb, tex, uv_arr, vertex_colors, tile_size)


def render_all_views(glb_path, out_dir, hdri_path, ortho_size=256, perspective_size=512,
                     bg_rgb=(255, 255, 255), exposure=1.15, ssaa=2,
                     pitch_deg=35.0, yaw_deg=45.0, force=False):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    expected = [out_dir / f"{v}.png" for v in ORTHO_VIEWS] + [out_dir / "perspective.png"]
    if not force and all(p.is_file() and p.stat().st_size > 0 for p in expected):
        return expected

    env = load_hdri(hdri_path, exposure)
    mesh = load_mesh(glb_path)
    tex, uv_arr = _extract_texture(mesh)
    vertex_colors = None if tex is not None else _bake_vertex_colors(mesh)
    resample = getattr(getattr(Image, "Resampling", Image), "LANCZOS")

    render_size = ortho_size * max(1, ssaa)
    for name, (view_dir, up) in ORTHO_VIEWS.items():
        out = out_dir / f"{name}.png"
        if out.is_file() and not force:
            continue
        rgb = render_ortho(mesh, view_dir, up, env, render_size, bg_rgb,
                           tex=tex, uv_arr=uv_arr, vertex_colors=vertex_colors)
        img = Image.fromarray(rgb)
        if render_size != ortho_size:
            img = img.resize((ortho_size, ortho_size), resample)
        img.save(out)

    persp_render_size = perspective_size * max(1, ssaa)
    rgb = render_perspective(mesh, env, persp_render_size, bg_rgb, pitch_deg, yaw_deg,
                             tex=tex, uv_arr=uv_arr, vertex_colors=vertex_colors)
    img = Image.fromarray(rgb)
    if persp_render_size != perspective_size:
        img = img.resize((perspective_size, perspective_size), resample)
    img.save(out_dir / "perspective.png")
    return expected
