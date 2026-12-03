"""Tiện ích cho dataset phát hiện biển số `archive` (YOLO, mỗi dòng: cls x1 y1 x2 y2 x3 y3 x4 y4, toạ độ chuẩn hoá).

- load_det(root): đọc ảnh + nhãn -> (images DataFrame, boxes DataFrame)
- to_quad(pts): đưa polygon bất kỳ (≥4 điểm) về tứ giác
- order_quad(q): sắp 4 góc theo thứ tự chuẩn TL, TR, BR, BL (cùng chiều kim đồng hồ trong toạ độ ảnh)
- quad_geom(q): kích thước, tỉ lệ, góc nghiêng, lồi/tự cắt
- warp_plate(img, q): cắt & nắn thẳng biển số
"""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

CLASSES = {0: "BSD", 1: "BSV"}          # BSD = biển dài (1 dòng), BSV = biển vuông (2 dòng)
IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}


def find_root(start=None):
    p = Path(start or Path.cwd()).resolve()
    for q in [p, *p.parents]:
        if (q / "utils" / "lp_utils.py").exists():
            return q
    raise FileNotFoundError("không tìm thấy thư mục dự án (chứa utils/lp_utils.py)")


def load_det(root, splits=("train", "val")):
    """Trả về (imgs, boxes).
    imgs : 1 dòng / ảnh  - img, split, id, source, label_file, has_label, n_boxes, W, H
    boxes: 1 dòng / box  - img, split, id, source, line, cls, n_pts, pts (np.ndarray Nx2 chuẩn hoá), raw
    """
    root = Path(root)
    irows, brows = [], []
    for split in splits:
        idir, ldir = root / "images" / split, root / "labels" / split
        imgs = sorted(p for p in idir.iterdir() if p.suffix.lower() in IMG_EXTS)
        for ip in imgs:
            lp = ldir / (ip.stem + ".txt")
            with Image.open(ip) as im:          # chỉ đọc header -> nhanh
                W, H = im.size
            lines = lp.read_text(encoding="utf-8").splitlines() if lp.exists() else []
            n = 0
            for k, line in enumerate(lines):
                v = line.split()
                if not v:
                    continue
                n += 1
                nums = np.array(v[1:], float)
                brows.append(dict(img=str(ip.relative_to(root)).replace("\\", "/"), split=split, id=ip.stem,
                                  source=ip.stem.rsplit("_", 1)[0], line=k, cls=int(float(v[0])),
                                  n_pts=len(nums) // 2 if len(nums) % 2 == 0 else -1,
                                  pts=nums.reshape(-1, 2) if len(nums) % 2 == 0 else None, raw=line, W=W, H=H))
            irows.append(dict(img=str(ip.relative_to(root)).replace("\\", "/"), split=split, id=ip.stem,
                              source=ip.stem.rsplit("_", 1)[0], label_file=str(lp.relative_to(root)).replace("\\", "/"),
                              has_label=lp.exists(), n_boxes=n, W=W, H=H))
        # nhãn mồ côi (không có ảnh)
        stems = {p.stem for p in imgs}
        for lp in ldir.glob("*.txt"):
            if lp.stem not in stems:
                irows.append(dict(img=None, split=split, id=lp.stem, source=lp.stem.rsplit("_", 1)[0],
                                  label_file=str(lp.relative_to(root)).replace("\\", "/"), has_label=True,
                                  n_boxes=-1, W=np.nan, H=np.nan))
    return pd.DataFrame(irows), pd.DataFrame(brows)


# ------------------------------------------------------------------ hình học
def _line_intersect(p1, p2, p3, p4):
    """Giao điểm đường thẳng (p1,p2) và (p3,p4); None nếu gần song song."""
    d = (p1[0] - p2[0]) * (p3[1] - p4[1]) - (p1[1] - p2[1]) * (p3[0] - p4[0])
    if abs(d) < 1e-9:
        return None
    a = p1[0] * p2[1] - p1[1] * p2[0]
    b = p3[0] * p4[1] - p3[1] * p4[0]
    return np.array([(a * (p3[0] - p4[0]) - (p1[0] - p2[0]) * b) / d,
                     (a * (p3[1] - p4[1]) - (p1[1] - p2[1]) * b) / d])


def to_quad(pts):
    """Polygon ≥4 điểm (pixel) -> tứ giác lồi.
    Lặp: bỏ cạnh ngắn nhất bằng cách kéo dài 2 cạnh kề tới giao điểm (khôi phục góc bị 'cắt vát').
    Nếu giao điểm vô lý (quá xa) thì chỉ bỏ đỉnh gây mất ít diện tích nhất."""
    p = np.asarray(pts, float)
    p = p[np.r_[True, np.linalg.norm(np.diff(p, axis=0), axis=1) > 1e-6]]   # bỏ điểm trùng liên tiếp
    hull = cv2.convexHull(p.astype(np.float32)).reshape(-1, 2).astype(float)
    if len(hull) < 4:
        return None
    while len(hull) > 4:
        n = len(hull)
        edges = [np.linalg.norm(hull[(i + 1) % n] - hull[i]) for i in range(n)]
        i = int(np.argmin(edges))
        a, b = hull[i], hull[(i + 1) % n]
        x = _line_intersect(hull[i - 1], a, b, hull[(i + 2) % n])
        scale = np.ptp(hull, axis=0).max()
        if x is not None and np.linalg.norm(x - (a + b) / 2) < 0.5 * scale:
            pts_new = list(hull)
            pts_new[i] = x                 # cạnh (a,b) co lại thành giao điểm x
            del pts_new[(i + 1) % n]
            hull = np.array(pts_new)
        else:
            loss = [abs(cv2.contourArea(np.delete(hull, j, 0).astype(np.float32))) for j in range(n)]
            hull = np.delete(hull, int(np.argmax(loss)), 0)
    return hull


def order_quad(q):
    """Sắp 4 điểm: TL, TR, BR, BL (chiều kim đồng hồ trong toạ độ ảnh, y hướng xuống)."""
    q = np.asarray(q, float)
    c = q.mean(0)
    ang = np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0])
    q = q[np.argsort(ang)]                       # tăng dần góc = chiều kim đồng hồ khi y hướng xuống
    # Cạnh trên là cạnh có hướng gần +x nhất (đi từ trái sang phải). Đúng với biển nghiêng < 45°,
    # kể cả biển dài nghiêng mạnh - trường hợp quy tắc "TL = min(x+y)" chọn nhầm góc dưới-trái.
    dirs = np.roll(q, -1, axis=0) - q
    cos = dirs[:, 0] / (np.linalg.norm(dirs, axis=1) + 1e-9)
    return np.roll(q, -int(np.argmax(cos)), axis=0)


def quad_geom(q):
    """q: 4x2 pixel, đã order. Trả về dict hình học."""
    tl, tr, br, bl = q
    w = (np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)) / 2
    h = (np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) / 2
    area = abs(cv2.contourArea(q.astype(np.float32)))
    angle = np.degrees(np.arctan2(tr[1] - tl[1], tr[0] - tl[0]))
    return dict(qw=w, qh=h, q_aspect=w / max(h, 1e-6), q_area=area, angle=angle,
                convex=bool(cv2.isContourConvex(q.astype(np.float32))),
                fill=area / max(w * h, 1e-6))


def signed_area(p):
    p = np.asarray(p, float)
    return 0.5 * np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1])


def warp_plate(img, q, out_h=None):
    """Cắt & nắn thẳng biển. q: 4x2 pixel đã order (TL,TR,BR,BL). out_h=None -> giữ độ phân giải gốc."""
    g = quad_geom(q)
    w, h = max(2, int(round(g["qw"]))), max(2, int(round(g["qh"])))
    if out_h:
        w, h = max(2, int(round(w * out_h / h))), out_h
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
    M = cv2.getPerspectiveTransform(q.astype(np.float32), dst)
    return cv2.warpPerspective(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def read_bgr(path):
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)


def dhash(gray, size=16):
    g = cv2.resize(gray, (size + 1, size), interpolation=cv2.INTER_AREA)
    return (g[:, 1:] > g[:, :-1]).flatten()


# ------------------------------------------------------------------ chỉ số
def _start_corner(p):
    d = p[0] - p.mean(0)
    return ("T" if d[1] < 0 else "B") + ("L" if d[0] < 0 else "R")


def compute_det_metrics(root, imgs, boxes, crop_h=48):
    """Thêm cột chỉ số vào imgs & boxes (đọc toàn bộ ảnh, ~1 phút cho archive).
    quad / raw_px làm tròn 0.01 px để kết quả ổn định giữa các lần chạy."""
    import hashlib
    root = Path(root)
    irows, brows = [], []
    by_img = boxes.groupby("img").groups
    for r in imgs.itertuples():
        if r.img is None or (isinstance(r.img, float)):
            irows.append(dict(img=r.img, ok=False)); continue
        data = (root / r.img).read_bytes()
        im = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if im is None:
            irows.append(dict(img=r.img, ok=False)); continue
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        irows.append(dict(img=r.img, ok=True, md5=hashlib.md5(data).hexdigest(),
                          dhash="".join("1" if b else "0" for b in dhash(g)),
                          brightness=float(g.mean()), contrast=float(g.std())))
        H, W = g.shape
        for bi in by_img.get(r.img, []):
            b = boxes.loc[bi]
            out = dict(img=r.img)
            if b.pts is None or len(b.pts) < 4:
                out.update(valid=False); brows.append((bi, out)); continue
            px = b.pts * [W, H]
            q = px if len(px) == 4 else to_quad(px)
            if q is None or abs(signed_area(q)) < 4:
                out.update(valid=False, raw_px=px.round(2)); brows.append((bi, out)); continue
            qo = order_quad(q)
            geo = quad_geom(qo)
            crop = warp_plate(g, qo, out_h=crop_h)
            cn = ((crop.astype(np.float32) - crop.mean()) / (crop.std() + 1e-6)).astype(np.float32)
            out.update(valid=True, oob=bool(((b.pts < -1e-3) | (b.pts > 1 + 1e-3)).any()),
                       raw_cw=bool(signed_area(px) > 0) if len(px) == 4 else None,
                       raw_start=_start_corner(px), raw_canonical=bool(len(px) == 4 and np.allclose(px, qo)),
                       quad=qo.round(2), raw_px=px.round(2),
                       cx=float(qo[:, 0].mean() / W), cy=float(qo[:, 1].mean() / H),
                       rel_area=geo["q_area"] / (W * H), crop_brightness=float(crop.mean()),
                       crop_contrast=float(crop.std()),
                       crop_edge=float(np.abs(cv2.Sobel(cn, cv2.CV_32F, 1, 0)).mean()), **geo)
            brows.append((bi, out))
    mi = pd.DataFrame(irows)
    mb = pd.DataFrame([o for _, o in sorted(brows, key=lambda t: t[0])], index=[i for i, _ in sorted(brows, key=lambda t: t[0])])
    mb = mb.reindex(boxes.index)
    return imgs.merge(mi, on="img", how="left"), boxes.join(mb.drop(columns=["img"]))


# ------------------------------------------------------------------ vẽ
BOX_COLORS = {0: (48, 114, 244), 1: (148, 184, 0)}   # BGR: BSD cam, BSV xanh ngọc (palette slot 2, 3)


def draw_quads(img, quads, classes, thick=None, numbers=False):
    im = img.copy()
    t = thick or max(2, int(round(max(im.shape[:2]) / 250)))
    for q, c in zip(quads, classes):
        q = np.asarray(q).astype(int)
        cv2.polylines(im, [q], True, BOX_COLORS.get(int(c), (0, 0, 255)), t, cv2.LINE_AA)
        if numbers:
            for i, p in enumerate(q):
                cv2.circle(im, tuple(int(v) for v in p), t + 2, (0, 0, 255) if i == 0 else (255, 255, 255), -1)
    return im


def context_crop(img, quad, pad=0.35, size=200):
    q = np.asarray(quad, float)
    x0, y0 = q.min(0); x1, y1 = q.max(0)
    pw, ph = (x1 - x0) * pad + 8, (y1 - y0) * pad + 8
    H, W = img.shape[:2]
    X0, Y0, X1, Y1 = int(max(0, x0 - pw)), int(max(0, y0 - ph)), int(min(W, x1 + pw)), int(min(H, y1 + ph))
    c = img[Y0:Y1, X0:X1]
    s = size / max(c.shape[:2])
    return cv2.resize(c, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST if s > 2 else cv2.INTER_AREA), (X0, Y0, s)


def show_box_grid(root, rows, cols=6, size=200, title=None, notes=None):
    """rows: DataFrame box (cần img, quad, cls). Vẽ vùng quanh box + polygon (chấm đỏ = đỉnh đầu tiên TL)."""
    import matplotlib.pyplot as plt
    rows = rows.reset_index()
    if not len(rows):
        print("(không có box)"); return
    r = (len(rows) + cols - 1) // cols
    fig, axes = plt.subplots(r, cols, figsize=(2.3 * cols, 2.45 * r), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    cache = {}
    for ax, b in zip(axes.flat, rows.itertuples()):
        if b.img not in cache:
            cache = {b.img: read_bgr(Path(root) / b.img)}
        im = cache[b.img]
        q = np.asarray(b.quad if getattr(b, "quad", None) is not None else b.raw_px)
        c, (X0, Y0, s) = context_crop(im, q, size=size)
        c = draw_quads(c, [(q - [X0, Y0]) * s], [b.cls], thick=2, numbers=True)
        ax.imshow(cv2.cvtColor(c, cv2.COLOR_BGR2RGB))
        t = f"{b.id} #{b.line} {CLASSES.get(b.cls, b.cls)}"
        if notes is not None:
            t += "\n" + str(notes(b))
        ax.set_title(t, fontsize=7.5, loc="left")
    if title:
        fig.suptitle(title, x=0.01, ha="left", fontweight="bold", fontsize=11)
    fig.tight_layout(); plt.show()


def show_img_grid(root, imgs_df, boxes_df, cols=4, width=3.4, title=None, notes=None):
    """Ảnh đầy đủ + mọi box của ảnh."""
    import matplotlib.pyplot as plt
    imgs_df = imgs_df.reset_index(drop=True)
    if not len(imgs_df):
        print("(không có ảnh)"); return
    r = (len(imgs_df) + cols - 1) // cols
    fig, axes = plt.subplots(r, cols, figsize=(width * cols, width * 0.8 * r), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, row in zip(axes.flat, imgs_df.itertuples()):
        im = read_bgr(Path(root) / row.img)
        bb = boxes_df[boxes_df.img == row.img]
        qs = [q if q is not None else p for q, p in zip(bb.quad, bb.raw_px)]
        ax.imshow(cv2.cvtColor(draw_quads(im, qs, bb.cls), cv2.COLOR_BGR2RGB))
        t = f"{row.id} ({row.split}) {row.W}×{row.H}"
        if notes is not None:
            t += "\n" + str(notes(row))
        ax.set_title(t, fontsize=8, loc="left")
    if title:
        fig.suptitle(title, x=0.01, ha="left", fontweight="bold", fontsize=11)
    fig.tight_layout(); plt.show()


# ------------------------------------------------------------------ ghép biển với dataset OCR
def _vec32(g):
    v = cv2.resize(g, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    v -= v.mean()
    return v / (np.linalg.norm(v) + 1e-6)


def match_with_ocr(det_root, boxes, ocr_root, ocr_df, min_corr=0.75, top_k=3,
                   scales=(0.85, 1.0, 1.15, 1.3, 1.5)):
    """Tìm ảnh trong dataset OCR được cắt từ chính biển số của box detection.

    1. Sàng lọc: tương quan ảnh xám 32x32 (bbox của biển  <->  ảnh OCR), giữ top_k ứng viên >= min_corr.
    2. Xác nhận: tìm ảnh OCR bên trong vùng quanh biển ở ảnh gốc (template matching đa tỉ lệ).
    Trả về 1 dòng / box có ứng viên: box (index của boxes), ocr (index của ocr_df), corr, fine.
    Ngưỡng fine >= 0.9 = trùng chắc chắn (đã kiểm tra bằng mắt theo từng dải điểm)."""
    det_root, ocr_root = Path(det_root), Path(ocr_root)
    A, regions, cur = [], [], None
    for b in boxes.itertuples():
        if b.img != cur:
            g = cv2.cvtColor(read_bgr(det_root / b.img), cv2.COLOR_BGR2GRAY)
            cur = b.img
        q = np.asarray(b.quad)
        x0, y0 = q.min(0)
        x1, y1 = q.max(0)
        w, h = x1 - x0, y1 - y0
        A.append(_vec32(g[max(0, int(y0)):int(np.ceil(y1)), max(0, int(x0)):int(np.ceil(x1))]))
        X0, Y0 = int(max(0, x0 - 0.5 * w)), int(max(0, y0 - 0.5 * h))
        regions.append((g[Y0:int(min(g.shape[0], y1 + 0.5 * h)), X0:int(min(g.shape[1], x1 + 0.5 * w))], h))
    og = [cv2.imdecode(np.fromfile(str(ocr_root / p), np.uint8), cv2.IMREAD_GRAYSCALE) for p in ocr_df.path]
    sim = np.array(A) @ np.array([_vec32(o) for o in og]).T
    top = np.argsort(-sim, axis=1)[:, :top_k]
    out = []
    for i, bidx in enumerate(boxes.index):
        reg, h = regions[i]
        for j in top[i]:
            if sim[i, j] < min_corr:
                continue
            o, best = og[j], -1.0
            for k in scales:
                th = int(round(h * k))
                tw = int(round(o.shape[1] * th / o.shape[0]))
                if 6 <= th <= reg.shape[0] and 6 <= tw <= reg.shape[1]:
                    t = cv2.resize(o, (tw, th), interpolation=cv2.INTER_AREA)
                    best = max(best, float(cv2.matchTemplate(reg, t, cv2.TM_CCOEFF_NORMED).max()))
            out.append((bidx, ocr_df.index[j], float(sim[i, j]), best))
    m = pd.DataFrame(out, columns=["box", "ocr", "corr", "fine"])
    return m.sort_values("fine", ascending=False).drop_duplicates("box").reset_index(drop=True)
