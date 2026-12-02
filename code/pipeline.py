"""
碎屑颗粒自动分割管线 v5（批量）
  扫描 input/ 下所有图片，逐张处理:
    颜色分割 → 腐蚀标记 → 分水岭 → 多边形 → 形状参数 → px CSV/SVG/PNG
  输出到 output/<图片名>/ 子目录

用法: .venv\\Scripts\\python.exe code\\pipeline_v4.py
"""
import os, sys, json, glob
import numpy as np, cv2
from skimage.morphology import erosion, disk, remove_small_objects
from skimage.segmentation import watershed

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INPUT_DIR = os.path.join(ROOT, "input")
DATA_DIR = os.path.join(ROOT, "data")
OUT_DIR = os.path.join(ROOT, "output")
os.makedirs(INPUT_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


def imread_any(path):
    return cv2.imdecode(np.fromfile(path, np.uint8), 1)


def imwrite_any(path, img):
    cv2.imencode(os.path.splitext(path)[1], img)[1].tofile(path)


def shape_params(poly):
    """计算 Iamage 全套形状参数"""
    pts = np.array(poly, dtype=float)
    n = len(pts)
    area = 0.0
    for i in range(n):
        x1, y1 = pts[i]; x2, y2 = pts[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    area = abs(area) / 2.0
    if area < 1:
        return None
    peri = sum(float(np.hypot(pts[(i+1)%n][0]-pts[i][0],
                               pts[(i+1)%n][1]-pts[i][1])) for i in range(n))
    angs = np.linspace(0, np.pi, 360)
    feret = np.array([np.ptp(pts[:,0]*np.cos(a) + pts[:,1]*np.sin(a))
                      for a in angs])
    L = float(np.max(feret))
    ang_L = angs[int(np.argmax(feret))]
    W = float(np.ptp(pts[:,0]*np.cos(ang_L+np.pi/2) + pts[:,1]*np.sin(ang_L+np.pi/2)))
    d_eq = float(np.sqrt(4 * area / np.pi))
    hull = cv2.convexHull(pts.astype(np.float32).reshape(-1,1,2))
    hull_area = float(cv2.contourArea(hull))
    return {
        "area_px2": round(area, 1), "peri_px": round(peri, 1),
        "d_eq_px": round(d_eq, 2), "L_feret_px": round(L, 2),
        "W_feret_px": round(W, 2),
        "aspect_ratio": round(L/W, 3) if W > 0 else "",
        "circularity": round(4*np.pi*area/(peri**2), 3) if peri > 0 else "",
        "sphericity": round(np.pi**(1/3)*(6*area/np.pi)**(2/3)/peri, 3) if peri > 0 else "",
        "solidity": round(area/hull_area, 3) if hull_area > 0 else "",
        "form_factor": round(area/(L*W), 3) if L*W > 0 else "",
        "roundness": round(1-(L-W)/L, 3) if L > 0 else "",
        "roughness": round(peri/(np.pi*d_eq), 3) if d_eq > 0 else "",
        "extent": round(area/((np.ptp(pts[:,0]))*(np.ptp(pts[:,1]))), 3)
                   if (np.ptp(pts[:,0]))*(np.ptp(pts[:,1])) > 0 else "",
        "n_vertices": n,
        "cx": round(float(pts[:,0].mean()), 1),
        "cy": round(float(pts[:,1].mean()), 1),
    }


# PNG / SVG 颜色（与 annotate.py 一致）
COLOR_MAP = {
    "auto":   {"bgr": (255, 0, 255), "hex": "#FF00FF"},  # 洋红
    "split":  {"bgr": (255, 0, 0),   "hex": "#0000FF"},  # 蓝
    "manual": {"bgr": (0, 128, 255), "hex": "#FF8000"},  # 橙
}
TEXT_MAP = {
    "auto":   {"bgr": (0, 255, 0),   "hex": "#00FF00"},  # 绿
    "split":  {"bgr": (255, 255, 0), "hex": "#00FFFF"},  # 青
    "manual": {"bgr": (0, 128, 255), "hex": "#FF8000"},  # 橙
}


def process_one(img_path):
    """处理单张图片，返回 (stem, grains, rows)"""
    stem = os.path.splitext(os.path.basename(img_path))[0]
    img = imread_any(img_path)
    if img is None:
        print(f"  ✗ 无法读取 {img_path}", flush=True)
        return None
    HH, WW = img.shape[:2]
    hv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # 1. 颜色分割
    mask = ((hv[:,:,1]>55)&(hv[:,:,2]>40)&(hv[:,:,2]<228)&(hv[:,:,0]>3)&(hv[:,:,0]<24)).astype(np.uint8)*255
    mask[int(HH*0.93):,:]=0; mask[:,int(WW*0.79):]=0
    mask = remove_small_objects(mask>0, max_size=180).astype(np.uint8)*255

    # 2. 腐蚀 + 分水岭
    best = None
    for r in range(4, 14):
        er = erosion(mask>0, disk(r))
        er = remove_small_objects(er, max_size=90).astype(np.uint8)*255
        res = cv2.connectedComponents(er)
        lab, n = (res[0], res[1]) if isinstance(res[0], np.ndarray) else (res[1], res[0])
        if best is None or n > best[1]:
            best = (r, n, lab)
    r_opt, n_er, er_lab = best
    markers = np.zeros((HH,WW), np.int32)
    uniq, cnts = np.unique(er_lab, return_counts=True)
    keep = 0
    for u, c in zip(uniq, cnts):
        if u == 0 or c < 50: continue
        keep += 1; markers[er_lab==u] = keep
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    seg = watershed(-dist, markers, mask=(mask>0), connectivity=2)
    seg = (seg*(mask>0)).astype(np.int32)
    n_regions = len(np.unique(seg))-1

    # 3. 多边形 + 形状参数
    grains = []
    rows = []
    for i in range(1, n_regions+1):
        mi = (seg==i).astype(np.uint8)*255
        area = int((mi>0).sum())
        if area < 160: continue
        cc, _ = cv2.findContours(mi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cc, key=cv2.contourArea)
        peri = cv2.arcLength(c, True)
        ap = cv2.approxPolyDP(c, 0.006*peri, True)
        if len(ap)<3: ap=c
        poly = ap.reshape(-1,2).astype(int).tolist()
        gid = len(grains)+1
        grains.append({"id": gid, "poly": poly, "source": "auto"})
        sp = shape_params(poly)
        if sp:
            sp["id"] = gid; sp["source"] = "auto"
            rows.append(sp)

    return stem, grains, rows


def process_all():
    imgs = sorted([p for p in glob.glob(os.path.join(INPUT_DIR, "*"))
                   if p.lower().endswith(IMG_EXTS)])
    if not imgs:
        print(f"[input] {INPUT_DIR} 下没有图片", flush=True)
        print("        请把颗粒照片放进 input/ 文件夹后重跑", flush=True)
        return

    print(f"[input] 发现 {len(imgs)} 张图片:", flush=True)
    for p in imgs:
        print(f"  - {os.path.basename(p)}", flush=True)

    import csv
    for img_path in imgs:
        stem = os.path.splitext(os.path.basename(img_path))[0]
        print(f"\n===== {stem} =====", flush=True)
        res = process_one(img_path)
        if res is None:
            continue
        stem2, grains, rows = res
        out_sub = OUT_DIR  # 平铺输出

        # JSON 供 annotate.py 加载
        json.dump(grains, open(os.path.join(DATA_DIR, f"{stem2}_grains.json"),
                  "w", encoding="utf-8"), ensure_ascii=False, indent=1)

        # CSV (px)
        if rows:
            cols = list(rows[0].keys())
            with open(os.path.join(out_sub, f"{stem2}_grains_stats_px.csv"), "w",
                      newline="", encoding="utf-8-sig") as f:
                w = csv.DictWriter(f, cols); w.writeheader(); w.writerows(rows)

        # PNG（单张，原尺寸，带编号）
        img = imread_any(img_path)
        vis = img.copy()
        for g in grains:
            col = COLOR_MAP.get(g["source"], COLOR_MAP["auto"])["bgr"]
            cv2.polylines(vis, [np.array(g["poly"]).reshape(-1,1,2)], True, col, 2)
            cx = int(np.mean([p[0] for p in g["poly"]]))
            cy = int(np.mean([p[1] for p in g["poly"]]))
            txt = TEXT_MAP.get(g["source"], TEXT_MAP["auto"])["bgr"]
            cv2.putText(vis, str(g["id"]), (cx-8, cy+4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0,0,0), 3, cv2.LINE_AA)
            cv2.putText(vis, str(g["id"]), (cx-8, cy+4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.40, txt, 1, cv2.LINE_AA)
        imwrite_any(os.path.join(out_sub, f"{stem2}_outlines.png"), vis)

        # SVG（矢量，带编号）
        xs = [q[0] for g in grains for q in g["poly"]]
        ys = [q[1] for g in grains for q in g["poly"]]
        x0, x1 = min(xs)-40, max(xs)+40
        y0, y1 = min(ys)-40, max(ys)+40
        svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{x1-x0:.0f}" '
               f'height="{y1-y0:.0f}" viewBox="{x0:.0f} {y0:.0f} {x1-x0:.0f} {y1-y0:.0f}">',
               f'<rect x="{x0:.0f}" y="{y0:.0f}" width="{x1-x0:.0f}" '
               f'height="{y1-y0:.0f}" fill="#ffffff"/>']
        for g in grains:
            c = COLOR_MAP.get(g["source"], COLOR_MAP["auto"])["hex"]
            th = TEXT_MAP.get(g["source"], TEXT_MAP["auto"])["hex"]
            d = "M " + " L ".join(f"{q[0]} {q[1]}" for q in g["poly"]) + " Z"
            svg.append(f'<path d="{d}" fill="none" stroke="{c}" stroke-width="1.8"/>')
            cx = np.mean([q[0] for q in g["poly"]]); cy = np.mean([q[1] for q in g["poly"]])
            svg.append(f'<text x="{cx:.0f}" y="{cy+5:.0f}" font-size="11" '
                       f'text-anchor="middle" fill="{th}" '
                       f'stroke="#000" stroke-width="2">{g["id"]}</text>')
        svg.append('</svg>')
        open(os.path.join(out_sub, f"{stem2}_grains_outline.svg"), "w",
             encoding="utf-8").write("\n".join(svg))

        n = len(grains)
        print(f"  ✓ {n} 颗 → output/{stem2}_*.csv / _*.svg / _*.png", flush=True)


if __name__ == "__main__":
    process_all()