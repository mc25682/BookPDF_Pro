"""BookPDF Pro Windows 桌面版图形界面。支持导入图片/文件夹/ZIP/扫描版PDF，高清小体积压缩、OCR 与书签管理。"""

from pathlib import Path
from types import SimpleNamespace
from multiprocessing import freeze_support
import os
import sys
import threading
import subprocess
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import bookpdf


MODE_OPTIONS = [
    ("hq", "高清柔灰（推荐：16级抗锯齿无损，画质极佳且体积小）"),
    ("compact", "轻量柔灰（4级抗锯齿无损，体积接近黑白但无锯齿）"),
    ("gray", "净白灰阶 JPEG（适合大量插图/浅铅笔字/公式）"),
    ("color", "高清彩图（适合红头文件/彩色印章/图表批注）"),
    ("bw", "优化纯黑白 G4（纯文字极小体积归档）"),
]


def open_path(path: Path):
    """在系统默认程序中打开文件或文件夹。"""
    p = str(path)
    if sys.platform == "win32":
        os.startfile(p)
    elif sys.platform == "darwin":
        subprocess.Popen(["open", p])
    else:
        subprocess.Popen(["xdg-open", p])


class BookPDFApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("BookPDF Pro — 中文扫描书高清压缩、OCR 与书签工具")
        self.geometry("820x680")
        self.minsize(760, 620)

        self.input_items = []
        self.cancel_event = threading.Event()
        self.worker_thread = None

        self._setup_style()
        self._build_ui()

    def _setup_style(self):
        style = ttk.Style(self)
        for theme in ("vista", "xpnative", "clam", "default"):
            if theme in style.theme_names():
                style.theme_use(theme)
                break
        style.configure("TButton", padding=(10, 5))
        style.configure("Accent.TButton", padding=(14, 6), font=("Microsoft YaHei UI", 10, "bold"))
        style.configure("TLabelframe.Label", font=("Microsoft YaHei UI", 9, "bold"))

    def _build_ui(self):
        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill="both", expand=True, padx=10, pady=(10, 6))

        self.tab_build = ttk.Frame(self.notebook, padding=10)
        self.tab_marks = ttk.Frame(self.notebook, padding=10)
        self.notebook.add(self.tab_build, text="  压缩与合成 PDF  ")
        self.notebook.add(self.tab_marks, text="  书签提取与校订  ")

        self._build_compress_tab()
        self._build_marks_tab()

        # 底部共用进度与日志区
        log_frame = ttk.LabelFrame(self, text="运行进度与日志", padding=8)
        log_frame.pack(fill="both", expand=False, padx=10, pady=(0, 10))

        prog_row = ttk.Frame(log_frame)
        prog_row.pack(fill="x", pady=(0, 6))
        self.progress = ttk.Progressbar(prog_row, mode="determinate")
        self.progress.pack(side="left", fill="x", expand=True, padx=(0, 8))
        self.lbl_progress = ttk.Label(prog_row, text="就绪", width=18, anchor="e")
        self.lbl_progress.pack(side="right")

        text_wrap = ttk.Frame(log_frame)
        text_wrap.pack(fill="both", expand=True)
        self.log_text = tk.Text(text_wrap, height=8, wrap="word", state="disabled", font=("Consolas", 9))
        scroll = ttk.Scrollbar(text_wrap, orient="vertical", command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=scroll.set)
        self.log_text.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")

    def _build_compress_tab(self):
        # 1. 输入文件列表
        src_frame = ttk.LabelFrame(self.tab_build, text="1. 导入图片、文件夹、ZIP 或扫描版 PDF（按列表顺序合并）", padding=8)
        src_frame.pack(fill="both", expand=True, pady=(0, 8))

        btn_row = ttk.Frame(src_frame)
        btn_row.pack(fill="x", pady=(0, 6))
        ttk.Button(btn_row, text="添加图片 / PDF / ZIP", command=self._add_files).pack(side="left", padx=(0, 6))
        ttk.Button(btn_row, text="添加整个文件夹", command=self._add_folder).pack(side="left", padx=(0, 6))
        ttk.Button(btn_row, text="上移", command=lambda: self._move_item(-1)).pack(side="left", padx=(0, 4))
        ttk.Button(btn_row, text="下移", command=lambda: self._move_item(1)).pack(side="left", padx=(0, 4))
        ttk.Button(btn_row, text="移除选中", command=self._remove_selected).pack(side="left", padx=(0, 4))
        ttk.Button(btn_row, text="清空列表", command=self._clear_items).pack(side="right")

        list_wrap = ttk.Frame(src_frame)
        list_wrap.pack(fill="both", expand=True)
        self.listbox = tk.Listbox(list_wrap, height=6, selectmode="extended")
        sb = ttk.Scrollbar(list_wrap, orient="vertical", command=self.listbox.yview)
        self.listbox.configure(yscrollcommand=sb.set)
        self.listbox.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")

        # 2. 画质与参数设置
        opt_frame = ttk.LabelFrame(self.tab_build, text="2. 画质压缩与功能设置", padding=8)
        opt_frame.pack(fill="x", pady=(0, 8))

        row1 = ttk.Frame(opt_frame)
        row1.pack(fill="x", pady=3)
        ttk.Label(row1, text="画质模式:").pack(side="left")
        self.mode_var = tk.StringVar(value=MODE_OPTIONS[0][1])
        self.mode_combo = ttk.Combobox(
            row1,
            textvariable=self.mode_var,
            values=[label for _, label in MODE_OPTIONS],
            state="readonly",
            width=58,
        )
        self.mode_combo.pack(side="left", padx=(6, 0), fill="x", expand=True)

        row2 = ttk.Frame(opt_frame)
        row2.pack(fill="x", pady=3)
        ttk.Label(row2, text="目标上限 DPI:").pack(side="left")
        self.dpi_var = tk.IntVar(value=300)
        ttk.Spinbox(row2, from_=150, to=600, increment=50, textvariable=self.dpi_var, width=6).pack(side="left", padx=(4, 14))

        ttk.Label(row2, text="JPEG 质量:").pack(side="left")
        self.quality_var = tk.IntVar(value=80)
        ttk.Spinbox(row2, from_=50, to=95, increment=5, textvariable=self.quality_var, width=5).pack(side="left", padx=(4, 14))

        ttk.Label(row2, text="图片页宽(mm):").pack(side="left")
        self.width_var = tk.DoubleVar(value=150.0)
        ttk.Spinbox(row2, from_=80, to=300, increment=10, textvariable=self.width_var, width=6).pack(side="left", padx=(4, 14))

        ttk.Label(row2, text="并行进程:").pack(side="left")
        default_workers = min(4, max(1, (os.cpu_count() or 2) // 2))
        self.workers_var = tk.IntVar(value=default_workers)
        ttk.Spinbox(row2, from_=1, to=8, textvariable=self.workers_var, width=4).pack(side="left", padx=(4, 0))

        row3 = ttk.Frame(opt_frame)
        row3.pack(fill="x", pady=3)
        self.whiten_var = tk.BooleanVar(value=True)
        self.ocr_var = tk.BooleanVar(value=True)
        self.toc_auto_var = tk.BooleanVar(value=True)
        self.redo_var = tk.BooleanVar(value=False)
        self.drop_blank_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(row3, text="纸底净白去灰斑", variable=self.whiten_var).pack(side="left", padx=(0, 12))
        ttk.Checkbutton(row3, text="启用 OCR 可检索文字层", variable=self.ocr_var).pack(side="left", padx=(0, 12))
        ttk.Checkbutton(row3, text="自动识别目录并建书签", variable=self.toc_auto_var).pack(side="left", padx=(0, 12))
        ttk.Checkbutton(row3, text="强制重压已有文字的PDF", variable=self.redo_var).pack(side="left", padx=(0, 12))
        ttk.Checkbutton(row3, text="过滤空白页", variable=self.drop_blank_var).pack(side="left")

        row4 = ttk.Frame(opt_frame)
        row4.pack(fill="x", pady=3)
        ttk.Label(row4, text="指定目录 PDF 页（可选，如 7-10，留空自动识别）:").pack(side="left")
        self.build_toc_var = tk.StringVar(value="")
        ttk.Entry(row4, textvariable=self.build_toc_var, width=22).pack(side="left", padx=(6, 0))

        # 3. 输出与执行
        out_frame = ttk.LabelFrame(self.tab_build, text="3. 输出 PDF", padding=8)
        out_frame.pack(fill="x")

        out_row = ttk.Frame(out_frame)
        out_row.pack(fill="x", pady=(0, 6))
        self.build_out_var = tk.StringVar(value="")
        ttk.Entry(out_row, textvariable=self.build_out_var).pack(side="left", fill="x", expand=True, padx=(0, 6))
        ttk.Button(out_row, text="选择保存位置...", command=self._choose_build_output).pack(side="left")

        act_row = ttk.Frame(out_frame)
        act_row.pack(fill="x")
        self.btn_start_build = ttk.Button(act_row, text="开始处理并输出 PDF", style="Accent.TButton", command=self._start_build)
        self.btn_start_build.pack(side="left", padx=(0, 8))
        self.btn_cancel_build = ttk.Button(act_row, text="取消任务", command=self._cancel_task, state="disabled")
        self.btn_cancel_build.pack(side="left", padx=(0, 8))
        ttk.Button(act_row, text="打开输出目录", command=lambda: self._open_output_dir(self.build_out_var.get())).pack(side="right")

    def _build_marks_tab(self):
        info = ttk.Label(
            self.tab_marks,
            text="针对已有可检索 PDF：可自动识别目录生成 .bookmarks.csv 与书签，也可在 Excel/WPS 校订 CSV 后一键写回最终 PDF（不重压图像）。",
            wraplength=760,
        )
        info.pack(fill="x", pady=(0, 10))

        f1 = ttk.LabelFrame(self.tab_marks, text="源文件与书签校订表", padding=10)
        f1.pack(fill="x", pady=(0, 10))

        r1 = ttk.Frame(f1)
        r1.pack(fill="x", pady=4)
        ttk.Label(r1, text="输入 PDF:", width=14).pack(side="left")
        self.marks_src_var = tk.StringVar()
        ttk.Entry(r1, textvariable=self.marks_src_var).pack(side="left", fill="x", expand=True, padx=(0, 6))
        ttk.Button(r1, text="选择 PDF...", command=self._choose_marks_src).pack(side="left")

        r2 = ttk.Frame(f1)
        r2.pack(fill="x", pady=4)
        ttk.Label(r2, text="目录页码(可选):", width=14).pack(side="left")
        self.marks_toc_var = tk.StringVar()
        ttk.Entry(r2, textvariable=self.marks_toc_var, width=25).pack(side="left", padx=(0, 10))
        ttk.Label(r2, text="例: 7-10 或 5,7-9（留空则自动探测前45页）").pack(side="left")

        r3 = ttk.Frame(f1)
        r3.pack(fill="x", pady=4)
        ttk.Label(r3, text="书签 CSV(可选):", width=14).pack(side="left")
        self.marks_csv_var = tk.StringVar()
        ttk.Entry(r3, textvariable=self.marks_csv_var).pack(side="left", fill="x", expand=True, padx=(0, 6))
        ttk.Button(r3, text="选择 CSV...", command=self._choose_marks_csv).pack(side="left", padx=(0, 4))
        ttk.Button(r3, text="打开编辑", command=self._open_marks_csv).pack(side="left")

        r4 = ttk.Frame(f1)
        r4.pack(fill="x", pady=4)
        ttk.Label(r4, text="输出 PDF:", width=14).pack(side="left")
        self.marks_out_var = tk.StringVar()
        ttk.Entry(r4, textvariable=self.marks_out_var).pack(side="left", fill="x", expand=True, padx=(0, 6))
        ttk.Button(r4, text="选择保存位置...", command=self._choose_marks_output).pack(side="left")

        act = ttk.Frame(self.tab_marks)
        act.pack(fill="x", pady=6)
        self.btn_start_marks = ttk.Button(act, text="生成 / 更新书签与目录链接", style="Accent.TButton", command=self._start_marks)
        self.btn_start_marks.pack(side="left", padx=(0, 8))
        ttk.Button(act, text="打开输出目录", command=lambda: self._open_output_dir(self.marks_out_var.get())).pack(side="right")

    # ---- 文件与列表交互 ----
    def _add_files(self):
        paths = filedialog.askopenfilenames(
            title="选择图片、扫描版 PDF 或 ZIP 压缩包",
            filetypes=[
                ("所有支持的文件", "*.pdf *.zip *.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff"),
                ("PDF 文件", "*.pdf"),
                ("图片文件", "*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff"),
                ("ZIP 压缩包", "*.zip"),
            ],
        )
        for p in paths:
            if p not in self.input_items:
                self.input_items.append(p)
                self.listbox.insert("end", p)
        self._suggest_build_output()

    def _add_folder(self):
        folder = filedialog.askdirectory(title="选择包含图片或 PDF 的文件夹")
        if folder and folder not in self.input_items:
            self.input_items.append(folder)
            self.listbox.insert("end", folder)
            self._suggest_build_output()

    def _suggest_build_output(self):
        if not self.build_out_var.get() and self.input_items:
            first = Path(self.input_items[0])
            suggested = first.parent / f"{first.stem}_高清版.pdf"
            self.build_out_var.set(str(suggested))

    def _move_item(self, delta):
        sel = list(self.listbox.curselection())
        if len(sel) != 1:
            return
        idx = sel[0]
        new_idx = idx + delta
        if 0 <= new_idx < len(self.input_items):
            self.input_items[idx], self.input_items[new_idx] = (
                self.input_items[new_idx],
                self.input_items[idx],
            )
            self.listbox.delete(0, "end")
            for item in self.input_items:
                self.listbox.insert("end", item)
            self.listbox.selection_set(new_idx)

    def _remove_selected(self):
        for idx in reversed(self.listbox.curselection()):
            self.input_items.pop(idx)
            self.listbox.delete(idx)

    def _clear_items(self):
        self.input_items.clear()
        self.listbox.delete(0, "end")

    def _choose_build_output(self):
        path = filedialog.asksaveasfilename(
            title="保存输出 PDF",
            defaultextension=".pdf",
            filetypes=[("PDF 文件", "*.pdf")],
        )
        if path:
            self.build_out_var.set(path)

    def _choose_marks_src(self):
        path = filedialog.askopenfilename(title="选择已有 PDF", filetypes=[("PDF 文件", "*.pdf")])
        if path:
            self.marks_src_var.set(path)
            if not self.marks_out_var.get():
                p = Path(path)
                self.marks_out_var.set(str(p.parent / f"{p.stem}_完整书签.pdf"))

    def _choose_marks_csv(self):
        path = filedialog.askopenfilename(title="选择校订后的书签 CSV", filetypes=[("CSV 文件", "*.csv")])
        if path:
            self.marks_csv_var.set(path)

    def _open_marks_csv(self):
        csv_path = self.marks_csv_var.get().strip()
        if not csv_path and self.marks_out_var.get().strip():
            candidate = Path(self.marks_out_var.get().strip()).with_suffix(".bookmarks.csv")
            if candidate.exists():
                csv_path = str(candidate)
        if csv_path and Path(csv_path).exists():
            open_path(Path(csv_path))
        else:
            messagebox.showinfo("提示", "请先选择一个已存在的 .csv 文件，或先执行一次自动提取。")

    def _choose_marks_output(self):
        path = filedialog.asksaveasfilename(
            title="保存带书签的 PDF",
            defaultextension=".pdf",
            filetypes=[("PDF 文件", "*.pdf")],
        )
        if path:
            self.marks_out_var.set(path)

    def _open_output_dir(self, out_str):
        if not out_str:
            return
        folder = Path(out_str).parent
        if folder.exists():
            open_path(folder)

    # ---- 日志与线程调度 ----
    def _append_log(self, msg):
        def _do():
            self.log_text.configure(state="normal")
            self.log_text.insert("end", msg + "\n")
            self.log_text.see("end")
            self.log_text.configure(state="disabled")

        self.after(0, _do)

    def _update_progress(self, current, total):
        def _do():
            self.progress["maximum"] = max(1, total)
            self.progress["value"] = current
            self.lbl_progress.configure(text=f"处理中 {current}/{total} 页")

        self.after(0, _do)

    def _set_running(self, running):
        state = "disabled" if running else "normal"
        cancel_state = "normal" if running else "disabled"
        self.btn_start_build.configure(state=state)
        self.btn_start_marks.configure(state=state)
        self.btn_cancel_build.configure(state=cancel_state)

    def _cancel_task(self):
        self.cancel_event.set()
        self._append_log("正在取消任务，请稍候...")

    def _selected_mode_key(self):
        label = self.mode_var.get()
        for k, v in MODE_OPTIONS:
            if v == label:
                return k
        return "hq"

    def _run_in_thread(self, args):
        self.cancel_event.clear()
        self._set_running(True)
        self.progress["value"] = 0
        self.lbl_progress.configure(text="准备中...")

        def worker():
            try:
                summary = bookpdf.run_task(
                    args,
                    progress_cb=self._update_progress,
                    cancel_event=self.cancel_event,
                    log_cb=self._append_log,
                )
                self.after(0, lambda: self._on_done(summary, args.output))
            except bookpdf.CancelledError:
                self._append_log("任务已取消。")
                self.after(0, lambda: self.lbl_progress.configure(text="已取消"))
            except Exception as e:
                self._append_log(f"出错: {e}")
                self.after(0, lambda err=str(e): messagebox.showerror("处理失败", err))
                self.after(0, lambda: self.lbl_progress.configure(text="出错"))
            finally:
                self.after(0, lambda: self._set_running(False))

        self.worker_thread = threading.Thread(target=worker, daemon=True)
        self.worker_thread.start()

    def _on_done(self, summary, out_path):
        self.progress["value"] = self.progress["maximum"]
        self.lbl_progress.configure(text="全部完成")
        messagebox.showinfo(
            "处理完成",
            f"输出文件: {out_path}\n"
            f"总页数: {summary['pages']} 页\n"
            f"书签数: {summary['bookmarks']} 个\n"
            f"目录跳转链接: {summary['links']} 个\n"
            f"最终体积: {summary['size_mb']:.2f} MB",
        )

    def _start_build(self):
        if not self.input_items:
            messagebox.showwarning("提示", "请先添加至少一个图片、文件夹、ZIP 或 PDF 文件。")
            return
        out_str = self.build_out_var.get().strip()
        if not out_str:
            messagebox.showwarning("提示", "请选择输出 PDF 保存位置。")
            return
        out_path = Path(out_str)
        overwrite = False
        if out_path.exists():
            if not messagebox.askyesno("覆盖确认", f"文件已存在：\n{out_path}\n是否覆盖？"):
                return
            overwrite = True

        toc_spec = self.build_toc_var.get().strip() or None
        args = SimpleNamespace(
            command="build",
            inputs=list(self.input_items),
            mode=self._selected_mode_key(),
            dpi=int(self.dpi_var.get()),
            quality=int(self.quality_var.get()),
            no_whiten=not self.whiten_var.get(),
            no_ocr=not self.ocr_var.get(),
            width=float(self.width_var.get()),
            workers=int(self.workers_var.get()),
            cache=None,
            redo=bool(self.redo_var.get()),
            drop_blank=bool(self.drop_blank_var.get()),
            output=out_path,
            overwrite=overwrite,
            toc=toc_spec,
            csv=None,
            no_toc=not self.toc_auto_var.get(),
        )
        self._run_in_thread(args)

    def _start_marks(self):
        src_str = self.marks_src_var.get().strip()
        out_str = self.marks_out_var.get().strip()
        if not src_str or not Path(src_str).exists():
            messagebox.showwarning("提示", "请选择有效的输入 PDF 文件。")
            return
        if not out_str:
            messagebox.showwarning("提示", "请选择输出 PDF 保存位置。")
            return
        out_path = Path(out_str)
        overwrite = False
        if out_path.exists():
            if not messagebox.askyesno("覆盖确认", f"文件已存在：\n{out_path}\n是否覆盖？"):
                return
            overwrite = True

        csv_str = self.marks_csv_var.get().strip()
        toc_str = self.marks_toc_var.get().strip()
        args = SimpleNamespace(
            command="marks",
            source=Path(src_str),
            output=out_path,
            overwrite=overwrite,
            toc=toc_str or None,
            csv=Path(csv_str) if csv_str else None,
            no_toc=False,
        )
        self._run_in_thread(args)


def main():
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass
    app = BookPDFApp()
    app.mainloop()


if __name__ == "__main__":
    freeze_support()
    main()
