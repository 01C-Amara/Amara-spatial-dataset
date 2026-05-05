import numpy as np
from PIL import Image, ImageDraw, ImageFont


def font(size, bold=False):
    names = (
        ("Urbanist-SemiBold.ttf", "urbanist.ttf", "segoeuisb.ttf", "arialbd.ttf")
        if bold else
        ("Urbanist-Regular.ttf", "urbanist.ttf", "segoeui.ttf", "arial.ttf")
    )
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            continue
    return ImageFont.load_default()


def background_rgb(img):
    arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
    edge = np.concatenate([
        arr[:3].reshape(-1, 3), arr[-3:].reshape(-1, 3),
        arr[:, :3].reshape(-1, 3), arr[:, -3:].reshape(-1, 3),
    ])
    return tuple(int(x) for x in np.median(edge, axis=0))


def foreground_bbox(img, tol=24, pad_frac=0.06):
    arr = np.asarray(img.convert("RGB"), dtype=np.int16)
    bg = np.array(background_rgb(img), dtype=np.int16)
    diff = np.linalg.norm(arr - bg[None, None, :], axis=2)
    mask = diff > tol
    if not mask.any():
        return None
    ys, xs = np.where(mask)
    x0, x1 = xs.min(), xs.max() + 1
    y0, y1 = ys.min(), ys.max() + 1
    pad = max(2, int(max(x1 - x0, y1 - y0) * pad_frac))
    return max(0, x0 - pad), max(0, y0 - pad), min(img.width, x1 + pad), min(img.height, y1 + pad)


def replace_edge_background(img, dst_bg, tol=30):
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    dst = np.array(dst_bg, dtype=np.float32)
    edge = np.concatenate([arr[:, :3, :], arr[:, -3:, :]], axis=1).mean(axis=1)
    diff = np.linalg.norm(arr - edge[:, None, :], axis=2)
    mask = np.clip((tol - diff) / tol, 0.0, 1.0)[:, :, None]
    out = arr * (1.0 - mask) + dst[None, None, :] * mask
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), "RGB")


def fit_panel(img, w, h, bg_rgb=(255, 255, 255), fit_scale=1.0):
    img = img.convert("RGB")
    img = replace_edge_background(img, bg_rgb)
    bbox = foreground_bbox(img)
    if bbox is not None:
        img = img.crop(bbox)
    panel = Image.new("RGB", (w, h), bg_rgb)
    resample = getattr(getattr(Image, "Resampling", Image), "LANCZOS")
    max_w = max(1, int((w - 14) * fit_scale))
    max_h = max(1, int((h - 12) * fit_scale))
    img.thumbnail((max_w, max_h), resample)
    if img.width > w or img.height > h:
        img.thumbnail((w - 6, h - 6), resample)
    panel.paste(img, ((w - img.width) // 2, (h - img.height) // 2))
    return panel


def draw_badge(canvas, cx, cy, r, ok):
    scale = 4
    pad = 2
    size = (r + pad) * 2
    hi = Image.new("RGBA", (size * scale, size * scale), (0, 0, 0, 0))
    draw = ImageDraw.Draw(hi)
    hr = r * scale
    hcx = hcy = (r + pad) * scale
    color = (60, 172, 55) if ok else (226, 57, 57)
    draw.ellipse((hcx - hr, hcy - hr, hcx + hr, hcy + hr), fill=color + (255,))
    if ok:
        pts = [(hcx - hr * 0.45, hcy + hr * 0.02),
               (hcx - hr * 0.10, hcy + hr * 0.35),
               (hcx + hr * 0.46, hcy - hr * 0.35)]
        draw.line(pts, fill=(255, 255, 255, 255),
                  width=max(2 * scale, int(hr * 0.25)), joint="curve")
    else:
        w = max(2 * scale, int(hr * 0.22))
        draw.line((hcx - hr * 0.42, hcy - hr * 0.42, hcx + hr * 0.42, hcy + hr * 0.42),
                  fill=(255, 255, 255, 255), width=w)
        draw.line((hcx - hr * 0.42, hcy + hr * 0.42, hcx + hr * 0.42, hcy - hr * 0.42),
                  fill=(255, 255, 255, 255), width=w)
    resample = getattr(getattr(Image, "Resampling", Image), "LANCZOS")
    badge = hi.resize((size, size), resample)
    canvas.paste(badge, (cx - r - pad, cy - r - pad), badge)


def wrap_label(label, font_obj, max_width, draw, max_lines=2):
    if not label:
        return [""]
    words = label.split()
    lines, current = [], []
    for word in words:
        test = " ".join(current + [word]) if current else word
        if draw.textbbox((0, 0), test, font=font_obj)[2] <= max_width or not current:
            current.append(word)
        else:
            lines.append(" ".join(current))
            current = [word]
            if len(lines) >= max_lines:
                break
    if current and len(lines) < max_lines:
        lines.append(" ".join(current))
    if len(lines) >= max_lines:
        remaining = words[sum(len(l.split()) for l in lines):]
        if remaining:
            last = lines[-1]
            while remaining and draw.textbbox((0, 0), last + " ...", font=font_obj)[2] > max_width:
                parts = last.rsplit(" ", 1)
                if len(parts) < 2:
                    break
                last = parts[0]
            lines[-1] = last + " ..."
    return lines or [""]
