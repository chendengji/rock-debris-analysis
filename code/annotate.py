"""碎屑颗粒交互式标注工具 v3

特性:
  - 选图: 从 input/ 文件夹选择图片（下拉框）
  - 滚轮缩放: 鼠标滚轮放大/缩小
  - 单按钮导出: 一次导出 CSV + SVG + PNG（文件名=输入名_类型.后缀）
  - 四模式: C 标定 / D 手绘 / E 编辑 / X 手工分割

用法: .venv\\Scripts\\python.exe code\\annotate.py
"""
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import cv2, numpy as np, json, csv, os, sys, io, glob
import queue, threading, contextlib
import pipeline  # 同目录：批处理自动管线（process_all / process_one）
from skimage import __version__ as _skv

if getattr(sys, "frozen", False):
    # PyInstaller 打包后：ROOT = exe 所在目录（用户放置位置，input/data/output 建在旁边）
    ROOT = os.path.dirname(os.path.abspath(sys.executable))
else:
    # 开发模式：脚本在 code/ 下，ROOT = 项目根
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


class IamageDescriptors:
    """Iamage / 地质颗粒形状参数集"""

    @staticmethod
    def all(poly):
        pts = np.array(poly, dtype=float)
        n = len(pts)
        area = 0.0
        for i in range(n):
            x1, y1 = pts[i]; x2, y2 = pts[(i + 1) % n]
            area += x1 * y2 - x2 * y1
        area = abs(area) / 2.0
        if area < 1:
            return {"error": "area too small"}
        peri = 0.0
        for i in range(n):
            a, b = pts[i], pts[(i + 1) % n]
            peri += float(np.hypot(b[0] - a[0], b[1] - a[1]))
        angs = np.linspace(0, np.pi, 360)
        feret = np.array([np.ptp(pts[:,0]*np.cos(a) + pts[:,1]*np.sin(a))
                          for a in angs])
        L = float(np.max(feret))
        ang_L = angs[int(np.argmax(feret))]
        W = float(np.ptp(pts[:,0]*np.cos(ang_L+np.pi/2) + pts[:,1]*np.sin(ang_L+np.pi/2)))
        d_eq = float(np.sqrt(4 * area / np.pi))
        hull = cv2.convexHull(pts.astype(np.float32).reshape(-1, 1, 2))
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


COLOR_MAP = {
    "auto":   {"bgr": (255, 0, 255), "hex": "#FF00FF"},
    "split":  {"bgr": (255, 0, 0),   "hex": "#0000FF"},
    "manual": {"bgr": (0, 128, 255), "hex": "#FF8000"},
}
TEXT_MAP = {
    "auto":   {"bgr": (0, 255, 0),   "hex": "#00FF00"},
    "split":  {"bgr": (255, 255, 0), "hex": "#00FFFF"},
    "manual": {"bgr": (0, 128, 255), "hex": "#FF8000"},
}

MODES = ["calib", "draw", "edit", "split"]
MODE_LABEL = {"calib": "标定刻度 [C]", "draw": "手绘颗粒 [D]",
              "edit": "编辑颗粒 [E]", "split": "手工分割 [X]"}


class App:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("碎屑颗粒标注工具 v3")
        self.root.geometry("1100x800")

        # 状态
        self.mode = "calib"
        self.grains = []
        self.calib_ticks = []
        self.calib_poly = None
        self.calib_rms = None
        self.cur_pts = []
        self._draw_clk = 0          # 双击计数（回退多余点用）
        self.selected_id = None
        self.drag_vertex = None
        self._split_line = None
        self.R = 9

        # 缩放
        self.zoom = 1.0
        self.disp_scale = 0.5

        self._build_panel()
        self._bind()

        # 加载图片
        self.image_list = self._list_images()
        if not self.image_list:
            messagebox.showerror("无图片", f"input/ 文件夹没有图片\n请把颗粒照片放进去")
            raise SystemExit
        self.stem = self.image_list[0]
        self._load_image(self.stem)
        self._load_data()
        self._status()
        self._refresh()

    # ================= 图片 =================
    def _list_images(self):
        return [os.path.splitext(os.path.basename(p))[0]
                for p in sorted(glob.glob(os.path.join(INPUT_DIR, "*")))
                if p.lower().endswith(IMG_EXTS)]

    def _img_path(self):
        return os.path.join(INPUT_DIR, self.stem + ".jpg") if os.path.exists(
            os.path.join(INPUT_DIR, self.stem + ".jpg")) else next(
            (os.path.join(INPUT_DIR, self.stem + e) for e in IMG_EXTS
             if os.path.exists(os.path.join(INPUT_DIR, self.stem + e))), None)

    def _load_image(self, stem):
        self.stem = stem
        path = self._img_path()
        self.img = imread_any(path)
        if self.img is None:
            return
        self.H, self.W = self.img.shape[:2]
        self.grains = []
        self.calib_ticks = []
        self.calib_poly = None
        self.calib_rms = None
        self.cur_pts = []
        self.selected_id = None
        self.zoom = 1.0
        self._compute_base_scale()
        self._refresh()

    def _compute_base_scale(self):
        # 适配画布
        cw = self.cv.winfo_width() if self.cv.winfo_width() > 100 else 800
        ch = self.cv.winfo_height() if self.cv.winfo_height() > 100 else 750
        self.base_scale = min(cw / self.W, ch / self.H, 1.0)
        self.disp_scale = self.base_scale * self.zoom

    # ================= 数据 =================
    def _load_data(self):
        gp = os.path.join(DATA_DIR, f"{self.stem}_grains.json")
        if os.path.exists(gp):
            raw = json.load(open(gp, encoding="utf-8"))
            self.grains = [{"id": g["id"], "poly": [tuple(p) for p in g["poly"]],
                            "source": g.get("source", "auto")} for g in raw]
        cp = os.path.join(DATA_DIR, f"{self.stem}_calibration.json")
        if os.path.exists(cp):
            c = json.load(open(cp, encoding="utf-8"))
            self.calib_ticks = c.get("ticks", [])
            if self.calib_ticks:
                self._fit_calib()

    def save(self, silent=False):
        calib = {"ticks": self.calib_ticks,
                 "poly": list(self.calib_poly) if self.calib_poly is not None else [],
                 "rms_px": self.calib_rms}
        json.dump(calib, open(os.path.join(DATA_DIR, f"{self.stem}_calibration.json"),
                  "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        grains = [{"id": g["id"], "poly": [list(p) for p in g["poly"]],
                   "source": g.get("source", "manual")} for g in self.grains]
        json.dump(grains, open(os.path.join(DATA_DIR, f"{self.stem}_grains.json"),
                  "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        self._status(); self._refresh()
        if not silent:
            messagebox.showinfo("已保存", f"标定 {len(self.calib_ticks)} 个\n"
                                f"颗粒 {len(self.grains)} 颗\n→ data/{self.stem}_*.json")

    def _autosave(self):
        """静默保存：每次关键操作后自动调用，防止丢失工作"""
        try: self.save(silent=True)
        except Exception: pass

    def _on_close(self):
        """窗口关闭：先保存再退出，不丢工作"""
        self._autosave()
        self.root.destroy()

    def _run_pipeline(self):
        """自动识别：跑管线识别当前图片的颗粒，加载进工具供手动修改"""
        path = self._img_path()
        if path is None:
            messagebox.showwarning("无图片", f"input/ 下找不到 {self.stem} 的图片")
            return
        manual = [g for g in self.grains if g.get("source") != "auto"]
        if self.grains and not messagebox.askyesno(
                "重新识别",
                f"当前已有 {len(self.grains)} 颗颗粒（手动 {len(manual)} 颗）。\n"
                f"重新自动识别会覆盖，继续？"):
            return
        self.stat_lbl.config(text=f"⏳ 自动识别中… {self.stem}")
        self.root.update_idletasks()
        res = pipeline.process_one(path)
        if res is None:
            messagebox.showerror("识别失败", f"无法处理 {self.stem}")
            self._status()
            return
        _, grains, rows = res
        self.grains = grains
        self.selected_id = None
        self.cur_pts = []
        self._autosave()   # 识别结果立即静默保存
        self._refresh()
        self._status()
        messagebox.showinfo("识别完成",
            f"{self.stem}: 自动识别到 {len(grains)} 颗颗粒\n"
            f"可手动编辑（分割/补画/编辑），最后点「导出全部」")

    # ================= 渲染 =================
    def _refresh(self):
        from PIL import Image, ImageTk
        # ① 先缩原图到显示尺寸（单次缩放，避免轮廓二次缩放错位）
        sw = int(self.W * self.disp_scale); sh = int(self.H * self.disp_scale)
        img = cv2.resize(self.img, (sw, sh), interpolation=cv2.INTER_AREA)
        # ② 在显示图上按 disp_scale 绘制所有叠加层
        # 颗粒
        for g in self.grains:
            src = g.get("source", "auto")
            col = COLOR_MAP.get(src, COLOR_MAP["auto"])["bgr"]
            if g["id"] == self.selected_id:
                col = (255, 0, 255)
            pts = np.array(g["poly"]) * self.disp_scale
            for i in range(len(pts)):
                a, b = pts[i], pts[(i + 1) % len(pts)]
                cv2.line(img, tuple(map(int, a)), tuple(map(int, b)), col, 2)
            cx = int(pts[:, 0].mean()); cy = int(pts[:, 1].mean())
            txt = TEXT_MAP.get(src, TEXT_MAP["auto"])["bgr"]
            cv2.putText(img, str(g["id"]), (cx - 6, cy + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(img, str(g["id"]), (cx - 6, cy + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.40, txt, 1, cv2.LINE_AA)
            if self.mode == "edit" and g["id"] == self.selected_id:
                for p in pts:
                    cv2.circle(img, tuple(map(int, p)), 4, (0, 255, 255), -1)
        # 标定刻度
        for t in self.calib_ticks:
            x, y = int(t["px"] * self.disp_scale), int(t["py"] * self.disp_scale)
            cv2.circle(img, (x, y), 7, (0, 120, 255), 2)
            cv2.putText(img, f"{t['cm']}", (x + 9, y + 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 120, 255), 1)
        # 分割线
        if self.mode == "split" and self._split_line:
            a, b = self._split_line
            pa = (int(a[0]*self.disp_scale), int(a[1]*self.disp_scale))
            pb = (int(b[0]*self.disp_scale), int(b[1]*self.disp_scale))
            cv2.line(img, pa, pb, (255, 0, 0), 2)
            cv2.circle(img, pa, 4, (255, 0, 0), -1)
        # 绘制中
        if self.cur_pts:
            pts = np.array(self.cur_pts) * self.disp_scale
            for i in range(len(pts)):
                a, b = pts[i], pts[(i + 1) % len(pts)]
                cv2.line(img, tuple(map(int, a)), tuple(map(int, b)), (255, 255, 0), 2)
            for p in pts:
                cv2.circle(img, tuple(map(int, p)), 5, (255, 255, 0), -1)

        # ③ 转 Tk 图
        buf = io.BytesIO()
        Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).save(buf, format="PNG")
        self.tk_img = ImageTk.PhotoImage(Image.open(io.BytesIO(buf.getvalue())))
        self.cv.delete("photo")
        self.cv.create_image(0, 0, anchor=tk.NW, image=self.tk_img)
        self.cv.config(scrollregion=(0, 0, sw, sh))

    # ================= 交互 =================
    def _bind(self):
        self.cv.bind("<Button-1>", self._on_click)
        self.cv.bind("<Double-Button-1>", self._on_double)
        self.cv.bind("<Button-3>", self._on_right)
        self.cv.bind("<B1-Motion>", self._on_drag)
        self.cv.bind("<ButtonRelease-1>", self._on_release)
        self.cv.bind("<MouseWheel>", self._on_wheel)
        self.root.bind("<Delete>", self._on_del)
        self.root.bind("<Control-s>", lambda e: self.save())
        self.root.bind("<Key-c>", lambda e: self._set_mode("calib"))
        self.root.bind("<Key-d>", lambda e: self._set_mode("draw"))
        self.root.bind("<Key-e>", lambda e: self._set_mode("edit"))
        self.root.bind("<Key-x>", lambda e: self._set_mode("split"))

    def _s(self, ex, ey):
        # canvasx/canvasy 包含滚动偏移 → 正确的显示坐标
        cx = self.cv.canvasx(ex)
        cy = self.cv.canvasy(ey)
        return (cx / self.disp_scale, cy / self.disp_scale)

    def _on_wheel(self, e):
        # 以鼠标为中心缩放
        factor = 1.15 if e.delta > 0 else 1 / 1.15
        new_zoom = max(0.2, min(8.0, self.zoom * factor))
        # 光标处的图像坐标（含滚动偏移）
        cur_cx = self.cv.canvasx(e.x)
        cur_cy = self.cv.canvasy(e.y)
        old_scale = self.disp_scale
        img_x = cur_cx / old_scale
        img_y = cur_cy / old_scale
        self.zoom = new_zoom
        self.disp_scale = self.base_scale * self.zoom
        self._refresh()
        # 重定位视图：光标处的图像点回到光标位置
        cw = self.W * self.disp_scale
        ch = self.H * self.disp_scale
        target_x = img_x * self.disp_scale
        target_y = img_y * self.disp_scale
        if cw > 0 and ch > 0:
            self.cv.xview_moveto((target_x - e.x) / cw)
            self.cv.yview_moveto((target_y - e.y) / ch)

    def _on_click(self, e):
        px, py = self._s(e.x, e.y)
        if self.mode == "calib":
            self._place_calib(px, py)
        elif self.mode == "draw":
            self.cur_pts.append((px, py))
            # 记录双击产生的点数（tkinter 双击 = 2 次 Button-1 + 1 次 Double-Button-1）
            self._draw_clk = getattr(self, "_draw_clk", 0) + 1
            self._refresh()
        elif self.mode == "edit":
            self._pick_grain(px, py)
        elif self.mode == "split":
            self._split_click(px, py)

    def _on_double(self, e):
        px, py = self._s(e.x, e.y)
        if self.mode == "draw":
            # 双击的 2 次 Button-1 各多加了一个点 → 回退，只闭合不加点
            n = min(getattr(self, "_draw_clk", 0), 2)
            if n:
                del self.cur_pts[len(self.cur_pts) - n:]
            self._draw_clk = 0
            if len(self.cur_pts) >= 3:
                self._finish_polygon()
            else:
                self.cur_pts = []; self._refresh()
            return
        if self.mode == "edit":
            hit = self._pick_vertex(px, py)
            if hit:
                self._insert_vertex(hit[0], hit[1])
            else:
                g = next((g for g in self.grains if g["id"] == self.selected_id), None)
                if g and self._add_vertex_at_edge(px, py, g):
                    self._refresh(); self._autosave()   # 边上插顶点 → 自动保存
            return

    def _on_right(self, e):
        if self.mode == "edit" and self.selected_id is not None:
            px, py = self._s(e.x, e.y)
            g = next((g for g in self.grains if g["id"] == self.selected_id), None)
            if g:
                vi = self._near_vertex(px, py, g)
                if vi >= 0:
                    self._delete_vertex(self.selected_id, vi)
                    return
        self.cur_pts = []
        self._refresh()

    def _on_drag(self, e):
        if self.mode == "split" and self._split_line is not None:
            px, py = self._s(e.x, e.y)
            self._split_line = (self._split_line[0], (px, py))
            self._refresh()
            return
        if self.drag_vertex:
            gid, vi = self.drag_vertex
            px, py = self._s(e.x, e.y)
            g = next(g for g in self.grains if g["id"] == gid)
            g["poly"][vi] = (int(px), int(py))
            self._refresh()

    def _on_release(self, e):
        if self.mode == "split" and self._split_line is not None:
            self._do_split()
        self.drag_vertex = None
        self._split_line = None
        # 拖顶点/分割结束 → 自动保存
        if self.grains: self._autosave()

    def _on_del(self, e):
        if self.selected_id is not None:
            self.grains = [g for g in self.grains if g["id"] != self.selected_id]
            self.selected_id = None
            self._refresh()
            self._autosave()   # 删颗粒 → 自动保存

    # ================= 标定 =================
    def _place_calib(self, px, py):
        win = tk.Toplevel(self.root)
        win.title("输入刻度值 (cm)")
        tk.Label(win, text=f"像素 ({px:.0f}, {py:.0f})\n对应刻度 cm:").pack(padx=10, pady=8)
        ent = tk.Entry(win, width=8); ent.pack(pady=4); ent.focus_set()
        def ok(_=None):
            try:
                cm = float(ent.get())
            except ValueError:
                messagebox.showerror("错误", "请输入数字"); return
            self.calib_ticks.append({"px": round(px, 1), "py": round(py, 1), "cm": cm})
            win.destroy(); self._fit_calib(); self._refresh()
        ent.bind("<Return>", ok)
        tk.Button(win, text="确定", command=ok).pack(pady=6)
        win.grab_set()

    def _fit_calib(self):
        if len(self.calib_ticks) < 3:
            self.calib_rms = None; self.calib_poly = None; return
        ys = np.array([t["py"] for t in self.calib_ticks])
        cms = np.array([t["cm"] for t in self.calib_ticks])
        self.calib_poly = np.polyfit(cms, ys, 2)
        self.calib_rms = float(np.sqrt(((np.polyval(self.calib_poly, cms) - ys) ** 2).mean()))
        self._status()
        self._autosave()   # 标定拟合完成 → 自动保存

    def _status(self):
        lab = {"calib": "标定", "draw": "绘制", "edit": "编辑", "split": "分割"}
        t = f"图={self.stem}  模式={lab.get(self.mode,'?')}  "
        t += f"刻度={len(self.calib_ticks)}  颗粒={len(self.grains)}  "
        t += f"缩放={self.zoom:.1f}x"
        if self.calib_rms is not None:
            t += f"  RMS={self.calib_rms:.1f}px"
        self.stat_lbl.config(text=t)

    # ================= 绘制 =================
    def _finish_polygon(self):
        poly = [(int(round(x)), int(round(y))) for x, y in self.cur_pts]
        if poly[0] == poly[-1]: poly = poly[:-1]
        if len(poly) < 3:
            self.cur_pts = []; self._refresh(); return
        gid = max([g["id"] for g in self.grains], default=0) + 1
        self.grains.append({"id": gid, "poly": poly, "source": "manual"})
        self.cur_pts = []; self._refresh(); self._status()
        self._autosave()   # 手绘完成 → 自动保存

    # ================= 编辑 =================
    def _near_vertex(self, px, py, g):
        pts = np.array(g["poly"], dtype=float)
        for i, (vx, vy) in enumerate(pts):
            if np.hypot(px - vx, py - vy) < self.R:
                return i
        return -1

    def _pick_grain(self, px, py):
        for g in reversed(self.grains):
            i = self._near_vertex(px, py, g)
            if i >= 0:
                self.selected_id = g["id"]; self.drag_vertex = (g["id"], i)
                self._refresh(); return
        for g in reversed(self.grains):
            if self._pip(px, py, np.array(g["poly"], dtype=float)):
                self.selected_id = g["id"]; self._refresh(); return
        self.selected_id = None; self._refresh()

    def _pick_vertex(self, px, py):
        for g in self.grains:
            i = self._near_vertex(px, py, g)
            if i >= 0: return g["id"], i
        return None

    def _add_vertex_at_edge(self, px, py, g):
        pts = np.array(g["poly"], dtype=float); n = len(pts)
        best_d, best_i, best_t = 1e9, -1, 0.5
        for i in range(n):
            a, b = pts[i], pts[(i + 1) % n]
            ab = b - a; L2 = float(ab @ ab)
            if L2 < 1e-6: continue
            t = float(np.clip(((px - a[0]) * ab[0] + (py - a[1]) * ab[1]) / L2, 0, 1))
            d = float(np.hypot(px - (a[0] + t * ab[0]), py - (a[1] + t * ab[1])))
            if d < best_d: best_d, best_i, best_t = d, i, t
        if best_i < 0 or best_d > self.R * 1.5: return False
        a, b = pts[best_i], pts[(best_i + 1) % n]
        g["poly"].insert(best_i + 1, (int(round(a[0] + best_t*(b[0]-a[0]))),
                                     int(round(a[1] + best_t*(b[1]-a[1])))))
        return True

    def _delete_vertex(self, gid, vi):
        g = next(g for g in self.grains if g["id"] == gid)
        if len(g["poly"]) <= 3:
            if messagebox.askyesno("顶点过少", "只剩 3 个顶点，删除整颗？"):
                self.grains = [x for x in self.grains if x["id"] != gid]
                self.selected_id = None
            return
        del g["poly"][vi]; self._refresh(); self._autosave()   # 删顶点 → 自动保存

    def _insert_vertex(self, gid, vi):
        g = next(g for g in self.grains if g["id"] == gid)
        a, b = np.array(g["poly"][vi]), np.array(g["poly"][(vi + 1) % len(g["poly"])])
        m = ((a + b) / 2).astype(int)
        g["poly"].insert(vi + 1, (int(m[0]), int(m[1])))
        self._refresh(); self._autosave()   # 插顶点 → 自动保存

    @staticmethod
    def _pip(x, y, poly):
        n = len(poly); inside = False; j = n - 1
        for i in range(n):
            xi, yi = poly[i]; xj, yj = poly[j]
            if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi) + xi):
                inside = not inside
            j = i
        return inside

    # ================= 手工分割 =================
    def _split_click(self, px, py):
        for g in reversed(self.grains):
            if self._pip(px, py, np.array(g["poly"], dtype=float)):
                self.selected_id = g["id"]
                self._split_line = ((px, py), (px, py))
                self._refresh(); return
        self._split_line = None; self._refresh()

    def _do_split(self):
        from shapely.geometry import Polygon, LineString
        from shapely.ops import split
        g = next((g for g in self.grains if g["id"] == self.selected_id), None)
        if g is None or self._split_line is None: return
        start, end = self._split_line
        if abs(start[0]-end[0]) < 5 and abs(start[1]-end[1]) < 5: return
        poly = Polygon(g["poly"])
        if not poly.is_valid: poly = poly.buffer(0)
        dx, dy = end[0]-start[0], end[1]-start[1]
        L = max(abs(dx), abs(dy)); ext = 200
        long_line = LineString([
            (start[0] - dx/L*ext if L else 0, start[1] - dy/L*ext if L else 0),
            (end[0] + dx/L*ext if L else 0, end[1] + dy/L*ext if L else 0)])
        try:
            parts = split(poly, long_line)
            polys = [p for p in parts.geoms if isinstance(p, Polygon) and p.area > 200]
        except Exception:
            polys = []
        if len(polys) < 2:
            self._split_line = None; self._refresh(); return
        new_id = max([x["id"] for x in self.grains]) + 1
        self.grains = [x for x in self.grains if x["id"] != self.selected_id]
        for pi, p in enumerate(polys):
            pts = list(p.exterior.coords)[:-1]
            clean = [(round(x), round(y)) for x, y in pts]
            if len(clean) >= 3:
                self.grains.append({"id": new_id + pi, "poly": clean, "source": "split"})
        self._split_line = None; self.selected_id = None
        self._status(); self._refresh()
        self._autosave()   # 分割完成 → 自动保存

    # ================= 导出（单按钮） =================
    def export_all(self):
        if not self.grains:
            messagebox.showwarning("无数据", "没有颗粒可导出"); return
        paths = []

        # ---- CSV（有标定→mm，无标定→px） ----
        has_calib = self.calib_poly is not None and len(self.calib_poly) >= 3
        if has_calib:
            csv_path = os.path.join(OUT_DIR, f"{self.stem}_grains_stats_mm.csv")
        else:
            csv_path = os.path.join(OUT_DIR, f"{self.stem}_grains_stats_px.csv")
        rows = []
        for g in self.grains:
            d = IamageDescriptors.all(g["poly"])
            if "error" in d: continue
            row = {"id": g["id"], "source": g.get("source", "?"),
                   "area_px2": d["area_px2"], "peri_px": d["peri_px"],
                   "d_eq_px": d["d_eq_px"], "L_feret_px": d["L_feret_px"],
                   "W_feret_px": d["W_feret_px"],
                   "aspect_ratio": d["aspect_ratio"], "circularity": d["circularity"],
                   "sphericity": d["sphericity"], "solidity": d["solidity"],
                   "form_factor": d["form_factor"], "roundness": d["roundness"],
                   "roughness": d["roughness"], "extent": d["extent"],
                   "n_vertices": d["n_vertices"], "cx": d["cx"], "cy": d["cy"]}
            if has_calib:
                ppc = float(np.polyval(np.polyder(self.calib_poly), d["cy"]))
                mm = lambda v: round(v/ppc*10, 3) if ppc and ppc > 0 else ""
                row["d_eq_mm"] = mm(d["d_eq_px"]); row["L_feret_mm"] = mm(d["L_feret_px"])
                row["W_feret_mm"] = mm(d["W_feret_px"])
                row["area_mm2"] = round(d["area_px2"]/(ppc**2)*100, 3) if ppc else ""
                row["px_per_cm"] = round(ppc, 1)
            rows.append(row)
        with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
        paths.append(csv_path)

        # ---- SVG ----
        svg_path = os.path.join(OUT_DIR, f"{self.stem}_grains_outline.svg")
        xs = [q[0] for g in self.grains for q in g["poly"]]
        ys = [q[1] for g in self.grains for q in g["poly"]]
        x0, x1 = min(xs)-40, max(xs)+40; y0, y1 = min(ys)-40, max(ys)+40
        svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{x1-x0:.0f}" '
               f'height="{y1-y0:.0f}" viewBox="{x0:.0f} {y0:.0f} {x1-x0:.0f} {y1-y0:.0f}">',
               f'<rect x="{x0:.0f}" y="{y0:.0f}" width="{x1-x0:.0f}" '
               f'height="{y1-y0:.0f}" fill="#ffffff"/>']
        for g in self.grains:
            src = g.get("source", "auto")
            c = COLOR_MAP.get(src, COLOR_MAP["auto"])["hex"]
            th = TEXT_MAP.get(src, TEXT_MAP["auto"])["hex"]
            d = "M " + " L ".join(f"{q[0]} {q[1]}" for q in g["poly"]) + " Z"
            svg.append(f'<path d="{d}" fill="none" stroke="{c}" stroke-width="1.8"/>')
            cx = np.mean([q[0] for q in g["poly"]]); cy = np.mean([q[1] for q in g["poly"]])
            svg.append(f'<text x="{cx:.0f}" y="{cy+5:.0f}" font-size="11" '
                       f'text-anchor="middle" fill="{th}" '
                       f'stroke="#000" stroke-width="2">{g["id"]}</text>')
        svg.append('</svg>')
        open(svg_path, "w", encoding="utf-8").write("\n".join(svg))
        paths.append(svg_path)

        # ---- PNG（当前视图，原图分辨率） ----
        png_path = os.path.join(OUT_DIR, f"{self.stem}_outlines.png")
        vis = self.img.copy()
        for g in self.grains:
            src = g.get("source", "auto")
            col = COLOR_MAP.get(src, COLOR_MAP["auto"])["bgr"]
            cv2.polylines(vis, [np.array(g["poly"]).reshape(-1,1,2)], True, col, 2)
            cx = int(np.mean([p[0] for p in g["poly"]])); cy = int(np.mean([p[1] for p in g["poly"]]))
            txt = TEXT_MAP.get(src, TEXT_MAP["auto"])["bgr"]
            cv2.putText(vis, str(g["id"]), (cx-8, cy+4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0,0,0), 3, cv2.LINE_AA)
            cv2.putText(vis, str(g["id"]), (cx-8, cy+4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.40, txt, 1, cv2.LINE_AA)
        imwrite_any(png_path, vis)
        paths.append(png_path)

        # 同时保存数据
        self.save()
        messagebox.showinfo("已导出", "全部导出完成:\n" + "\n".join(paths))

    # ================= 面板 =================
    def _build_panel(self):
        # 画布（带滚动条）
        wrap = tk.Frame(self.root)
        wrap.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.cv = tk.Canvas(wrap, bg="#333", cursor="crosshair",
                            xscrollincrement=10, yscrollincrement=10)
        hbar = tk.Scrollbar(wrap, orient=tk.HORIZONTAL, command=self.cv.xview)
        vbar = tk.Scrollbar(wrap, orient=tk.VERTICAL, command=self.cv.yview)
        self.cv.config(xscrollcommand=hbar.set, yscrollcommand=vbar.set)
        self.cv.grid(row=0, column=0, sticky="nsew")
        vbar.grid(row=0, column=1, sticky="ns")
        hbar.grid(row=1, column=0, sticky="ew")
        wrap.grid_rowconfigure(0, weight=1); wrap.grid_columnconfigure(0, weight=1)

        # 右侧面板
        r = tk.Frame(self.root, width=340)
        r.pack(side=tk.RIGHT, fill=tk.Y)
        tk.Label(r, text="碎屑颗粒标注工具 v3", font=("", 11, "bold")).pack(pady=6)

        # 选图
        tk.Label(r, text="选择图片:").pack(anchor="w", padx=8)
        self.img_var = tk.StringVar()
        self.img_box = ttk.Combobox(r, textvariable=self.img_var,
                                    values=self._list_images() if hasattr(self, '_list_images') else [],
                                    state="readonly", width=24)
        self.img_box.pack(fill="x", padx=8, pady=2)
        self.img_box.bind("<<ComboboxSelected>>", self._on_img_change)

        # 模式
        tk.Label(r, text="操作模式:").pack(anchor="w", padx=8)
        self.mode_var = tk.StringVar(value=self.mode)
        for m in MODES:
            tk.Radiobutton(r, text=MODE_LABEL[m], value=m, variable=self.mode_var,
                           command=lambda v=m: self._set_mode(v)).pack(anchor="w", padx=8)

        ttk.Separator(r, orient="horizontal").pack(fill="x", pady=6)
        help = ("左键=放置点/选择  双击=闭合多边形\n"
                "右键=取消/删顶点  Delete=删选中\n"
                "滚轮=缩放  Ctrl+S=保存\n"
                "X=手工分割粘连颗粒")
        tk.Label(r, text=help, justify="left").pack(anchor="w", padx=8, pady=4)

        ttk.Separator(r, orient="horizontal").pack(fill="x", pady=6)
        for lab, cmd in [("自动识别 (pipeline)", self._run_pipeline),
                         ("导出全部 (CSV+SVG+PNG)", self.export_all),
                         ("清除全部颗粒", self.clear_grains),
                         ("退出", self._on_close)]:
            tk.Button(r, text=lab, command=cmd).pack(fill="x", padx=8, pady=2)

        # 自动管线（批处理）
        ttk.Separator(r, orient="horizontal").pack(fill="x", pady=6)
        tk.Button(r, text="▶ 运行自动管线", command=self.run_pipeline,
                  bg="#e8f0fe").pack(fill="x", padx=8, pady=2)
        logf = tk.Frame(r); logf.pack(fill="both", expand=True, padx=8, pady=4)
        self.log_box = tk.Text(logf, height=8, state="disabled", bg="#f5f5f5",
                               font=("Consolas", 8), wrap="word")
        logv = tk.Scrollbar(logf, command=self.log_box.yview)
        self.log_box.config(yscrollcommand=logv.set)
        self.log_box.pack(side="left", fill="both", expand=True)
        logv.pack(side="right", fill="y")

        ttk.Separator(r, orient="horizontal").pack(fill="x", pady=6)
        self.stat_lbl = tk.Label(r, text="", fg="#060", wraplength=330)
        self.stat_lbl.pack(fill="x", padx=8)

    def _on_img_change(self, _=None):
        new_stem = self.img_var.get()
        if new_stem and new_stem != self.stem:
            self._load_image(new_stem)
            self._load_data()
            self._status(); self._refresh()

    def _set_mode(self, m):
        self.mode = m; self.mode_var.set(m)
        self.cur_pts = []; self._status(); self._refresh()

    def clear_grains(self):
        if messagebox.askyesno("确认", "清除全部颗粒？"):
            self.grains = []; self.selected_id = None
            self._refresh(); self._status()

    # ================= 自动管线（批处理） =================
    def _log(self, msg):
        self.log_box.config(state="normal")
        self.log_box.insert("end", msg)
        self.log_box.see("end")
        self.log_box.config(state="disabled")

    def run_pipeline(self):
        if getattr(self, "_pipe_running", False):
            return
        self._pipe_running = True
        self._log("▶ 运行自动管线（扫描 input/）...\n")
        q = queue.Queue()

        class _W:
            def __init__(s, qq): s.qq = qq
            def write(s, t):
                if t: s.qq.put(t)
            def flush(s): pass

        def worker():
            try:
                with contextlib.redirect_stdout(_W(q)):
                    pipeline.process_all()
                q.put("__DONE__")
            except Exception as e:
                q.put("__ERR__ %s" % e)

        threading.Thread(target=worker, daemon=True).start()
        self.root.after(100, lambda: self._poll_pipeline(q))

    def _poll_pipeline(self, q):
        try:
            while True:
                m = q.get_nowait()
                if m == "__DONE__":
                    self._log("✓ 自动管线完成\n")
                    self._pipe_running = False
                    self.img_box["values"] = self._list_images()
                    return
                if isinstance(m, str) and m.startswith("__ERR__"):
                    self._log("✗ " + m[6:] + "\n")
                    self._pipe_running = False
                    return
                self._log(m)
        except queue.Empty:
            pass
        self.root.after(100, lambda: self._poll_pipeline(q))

    def run(self):
        self._status()
        self.root.mainloop()


if __name__ == "__main__":
    App().run()