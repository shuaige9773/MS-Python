"""Tkinter 图形界面。

线程模型：耗时操作（加噪、去噪、比较、批量处理、训练）在后台线程执行；
Tk 控件不是线程安全的，所以参数一律在主线程读取后传给后台任务，
后台任务只返回结果，界面由主线程通过 after() 轮询后更新。
"""

import math
import platform
import threading
import tkinter as tk
from concurrent.futures import ThreadPoolExecutor
from tkinter import HORIZONTAL, Scale, Scrollbar, filedialog, messagebox, simpledialog, ttk

import cv2
import matplotlib
import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from . import denoise, metrics, noise
from .batch import batch_process
from .io_utils import IMAGE_EXTS, imread, imwrite
from .models import MODEL_REGISTRY, default_device, denoise_with_model, load_model, model_title
from .train import TrainingStopped, load_images, train_model

TRADITIONAL_METHODS = ("mean", "median", "wavelet")


class ImageDenoisingApp:
    def __init__(self, root):
        self.root = root
        self.root.title("多光谱图像噪声添加与去噪处理")
        self.root.geometry("1280x800")

        self.setup_styles()
        self.setup_chinese_font()

        # 图像数据（均为 BGR uint8）
        self.original_img = None
        self.noisy_img = None
        self.denoised_img = None
        self.denoised_title = "去噪结果"

        # 图像质量评估指标
        self.psnr_value = tk.StringVar(value="PSNR: N/A")
        self.ssim_value = tk.StringVar(value="SSIM: N/A")
        self.mse_value = tk.StringVar(value="MSE: N/A")
        self.sam_value = tk.StringVar(value="SAM: N/A")

        # 后台任务：同一时间只运行一个，避免多个任务同时修改图像数据
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.stop_event = threading.Event()
        self.progress = tk.DoubleVar()
        self._busy = False
        self._worker_progress = None
        self._worker_status = None

        # 深度学习模型
        self.device = default_device()
        self.models = {}    # 模型名 -> nn.Module
        self.trained = {}   # 模型名 -> 是否加载了训练好的权重

        self.setup_ui()
        self.setup_shortcuts()
        self.init_deep_learning_models()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    # ===================== 初始化 =====================

    def setup_styles(self):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("Title.TLabel", font=("Arial", 14, "bold"))
        style.configure("Processing.TButton", font=("Arial", 10, "bold"))

    def setup_chinese_font(self):
        """根据操作系统设置 matplotlib 的中文字体。"""
        system = platform.system()
        if system == "Windows":
            fonts = ["Microsoft YaHei", "SimHei"]
        elif system == "Darwin":
            fonts = ["PingFang SC", "Heiti SC", "Arial Unicode MS"]
        else:
            fonts = ["WenQuanYi Micro Hei", "Noto Sans CJK SC", "Noto Sans SC"]
        matplotlib.rcParams["font.sans-serif"] = fonts + ["DejaVu Sans"]
        matplotlib.rcParams["axes.unicode_minus"] = False

    def setup_shortcuts(self):
        self.root.bind("<Control-o>", lambda e: self.load_image())
        self.root.bind("<Control-s>", lambda e: self.save_image())
        self.root.bind("<Control-q>", lambda e: self.on_close())

    def init_deep_learning_models(self):
        """创建模型并加载 models/ 目录下的权重。"""
        errors = []
        for name in MODEL_REGISTRY:
            try:
                self.models[name], self.trained[name] = load_model(name, self.device)
            except Exception as e:  # 权重文件损坏或与模型结构不匹配
                self.models.pop(name, None)
                self.trained[name] = False
                errors.append(f"{model_title(name)}: {e}")
        self.update_model_status()
        if errors:
            self.update_status("部分模型加载失败 —— " + "；".join(errors))
        else:
            self.update_status(f"就绪 (设备: {self.device})")

    # ===================== 界面构建 =====================

    def setup_ui(self):
        # 状态栏先创建，保证窗口缩小时不会被挤掉
        self.create_status_bar()
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        self.create_control_panel(main_frame)
        self.create_image_display(main_frame)

    def create_control_panel(self, parent):
        outer = ttk.Frame(parent)
        outer.pack(side=tk.LEFT, fill=tk.BOTH, padx=5, pady=5)

        v_scrollbar = Scrollbar(outer, orient=tk.VERTICAL)
        v_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        canvas = tk.Canvas(outer, yscrollcommand=v_scrollbar.set, width=300, highlightthickness=0)
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        v_scrollbar.config(command=canvas.yview)

        inner = ttk.Frame(canvas)
        canvas.create_window((0, 0), window=inner, anchor="nw")
        # 内容高度变化（如切换噪声类型）时同步更新滚动范围
        inner.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))

        ttk.Label(inner, text="控制面板", style="Title.TLabel").pack(padx=5, pady=5)
        self.create_file_operations(inner)
        self.create_noise_controls(inner)
        self.create_denoise_controls(inner)
        self.create_deep_learning_controls(inner)
        self.create_quality_metrics(inner)

        self.progress_bar = ttk.Progressbar(inner, variable=self.progress, maximum=100,
                                            length=250, mode="determinate")
        self.progress_bar.pack(fill=tk.X, padx=5, pady=10)

        self._bind_mousewheel(outer, canvas)
        return outer

    def _bind_mousewheel(self, area, canvas):
        """鼠标位于控制面板上时，滚轮滚动面板（兼容 Windows / macOS / Linux）。"""
        def on_wheel(event):
            if event.num == 4:
                step = -1
            elif event.num == 5:
                step = 1
            else:
                step = -1 if event.delta > 0 else 1
            canvas.yview_scroll(step, "units")

        def inside_area():
            widget = self.root.winfo_containing(*self.root.winfo_pointerxy())
            return widget is not None and str(widget).startswith(str(area))

        def on_enter(_):
            for seq in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
                canvas.bind_all(seq, on_wheel)

        def on_leave(_):
            if not inside_area():  # 移到面板内的子控件上时也会触发 Leave，需要排除
                for seq in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
                    canvas.unbind_all(seq)

        area.bind("<Enter>", on_enter)
        area.bind("<Leave>", on_leave)

    def create_file_operations(self, parent):
        frame = ttk.LabelFrame(parent, text="文件操作")
        frame.pack(fill=tk.X, padx=5, pady=5)
        for text, command in [("加载图像 (Ctrl+O)", self.load_image),
                              ("保存结果 (Ctrl+S)", self.save_image),
                              ("批量处理", self.batch_process)]:
            ttk.Button(frame, text=text, command=command,
                       style="Processing.TButton").pack(fill=tk.X, padx=5, pady=2)

    def create_noise_controls(self, parent):
        noise_frame = ttk.LabelFrame(parent, text="噪声类型")
        noise_frame.pack(fill=tk.X, padx=5, pady=5)

        self.noise_type = tk.StringVar(value="gaussian")
        for value, text in noise.NOISE_TYPES.items():
            ttk.Radiobutton(noise_frame, text=text, variable=self.noise_type, value=value,
                            command=self.update_noise_params).pack(anchor=tk.W)

        self.param_frame = ttk.LabelFrame(parent, text="噪声参数")
        self.param_frame.pack(fill=tk.X, padx=5, pady=5)
        self.create_all_noise_params()

        ttk.Button(parent, text="添加噪声", command=self.add_noise_async,
                   style="Processing.TButton").pack(fill=tk.X, padx=5, pady=5)
        self.update_noise_params()

    def _labeled_scale(self, parent, title, from_, to, resolution, initial, fmt):
        ttk.Label(parent, text=title).pack(anchor=tk.W)
        scale = Scale(parent, from_=from_, to=to, orient=HORIZONTAL, resolution=resolution)
        scale.set(initial)
        scale.pack(fill=tk.X)
        label = ttk.Label(parent, text=f"当前值: {fmt(initial)}")
        label.pack(anchor=tk.W)
        scale.config(command=lambda v: label.config(text=f"当前值: {fmt(float(v))}"))
        return scale

    def create_all_noise_params(self):
        as_int = lambda v: f"{int(v)}"
        self.gaussian_frame = ttk.Frame(self.param_frame)
        self.sigma_scale = self._labeled_scale(self.gaussian_frame, "标准差 (σ)", 0, 100, 1, 25, as_int)

        self.sp_frame = ttk.Frame(self.param_frame)
        self.sp_scale = self._labeled_scale(self.sp_frame, "噪声密度", 0, 0.5, 0.01, 0.05,
                                            lambda v: f"{v:.2f}")

        self.poisson_frame = ttk.Frame(self.param_frame)
        self.poisson_scale = self._labeled_scale(self.poisson_frame, "光子数 λ（越小噪声越强）",
                                                 1, 50, 1, 10, as_int)

        self.blur_frame = ttk.Frame(self.param_frame)
        self.blur_length_scale = self._labeled_scale(self.blur_frame, "模糊长度", 1, 20, 1, 5, as_int)
        self.blur_angle_scale = self._labeled_scale(self.blur_frame, "模糊角度 (°)", 0, 180, 1, 45, as_int)

    def update_noise_params(self):
        """只显示当前噪声类型对应的参数。"""
        frames = {
            "gaussian": [self.gaussian_frame],
            "salt_pepper": [self.sp_frame],
            "poisson": [self.poisson_frame],
            "mixed": [self.gaussian_frame, self.sp_frame],
            "motion_blur": [self.blur_frame],
        }
        for frame in (self.gaussian_frame, self.sp_frame, self.poisson_frame, self.blur_frame):
            frame.pack_forget()
        for frame in frames[self.noise_type.get()]:
            frame.pack(fill=tk.X, padx=5, pady=5)

    def create_denoise_controls(self, parent):
        denoise_frame = ttk.LabelFrame(parent, text="传统去噪方法")
        denoise_frame.pack(fill=tk.X, padx=5, pady=5)
        notebook = ttk.Notebook(denoise_frame)
        notebook.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        self.mean_size = tk.IntVar(value=5)
        self.median_size = tk.IntVar(value=5)
        for tab_text, var in [("均值滤波", self.mean_size), ("中值滤波", self.median_size)]:
            tab = ttk.Frame(notebook)
            notebook.add(tab, text=tab_text)
            ttk.Label(tab, text="窗口大小").pack(anchor=tk.W, padx=5, pady=2)
            for size in denoise.KERNEL_SIZES:
                ttk.Radiobutton(tab, text=f"{size}x{size}", variable=var,
                                value=size).pack(anchor=tk.W, padx=10)

        wavelet_tab = ttk.Frame(notebook)
        notebook.add(wavelet_tab, text="小波变换")
        ttk.Label(wavelet_tab, text="小波基").pack(anchor=tk.W, padx=5, pady=2)
        self.wavelet_base = tk.StringVar(value="db4")
        ttk.Combobox(wavelet_tab, textvariable=self.wavelet_base, values=denoise.WAVELET_BASES,
                     width=15, state="readonly").pack(fill=tk.X, padx=10, pady=2)

        ttk.Label(wavelet_tab, text="分解层数").pack(anchor=tk.W, padx=5, pady=2)
        self.wavelet_level = tk.IntVar(value=3)
        for level in range(2, 6):
            ttk.Radiobutton(wavelet_tab, text=f"{level}层", variable=self.wavelet_level,
                            value=level).pack(anchor=tk.W, padx=10)

        ttk.Label(wavelet_tab, text="阈值模式").pack(anchor=tk.W, padx=5, pady=2)
        self.wavelet_mode = tk.StringVar(value="soft")
        ttk.Radiobutton(wavelet_tab, text="软阈值", variable=self.wavelet_mode,
                        value="soft").pack(anchor=tk.W, padx=10)
        ttk.Radiobutton(wavelet_tab, text="硬阈值", variable=self.wavelet_mode,
                        value="hard").pack(anchor=tk.W, padx=10)

        button_frame = ttk.Frame(parent)
        button_frame.pack(fill=tk.X, padx=5, pady=10)
        for text, color, method in [("▶ 均值滤波去噪", "#e1f5fe", "mean"),
                                    ("▶ 中值滤波去噪", "#e8f5e9", "median"),
                                    ("▶ 小波变换去噪", "#fff3e0", "wavelet")]:
            tk.Button(button_frame, text=text, bg=color, font=("Arial", 10, "bold"),
                      command=lambda m=method: self.denoise_async(m)).pack(fill=tk.X, pady=2)

    def create_deep_learning_controls(self, parent):
        dl_frame = ttk.LabelFrame(parent, text="深度学习去噪方法")
        dl_frame.pack(fill=tk.X, padx=5, pady=5)

        self.model_status_label = ttk.Label(dl_frame, text="模型状态: 检查中...", justify=tk.LEFT)
        self.model_status_label.pack(padx=5, pady=5, anchor=tk.W)

        for text, color, name in [("🧠 MS-ResNet去噪", "#e3f2fd", "ms_resnet"),
                                  ("🧠 DAE-SPP去噪", "#f3e5f5", "dae_spp")]:
            tk.Button(dl_frame, text=text, bg=color, font=("Arial", 10, "bold"),
                      command=lambda n=name: self.denoise_deep_learning_async(n)
                      ).pack(fill=tk.X, padx=5, pady=2)

        tk.Button(dl_frame, text="⚡ 比较所有方法", bg="#fce4ec", font=("Arial", 10, "bold"),
                  command=self.compare_all_methods).pack(fill=tk.X, padx=5, pady=5)

        train_frame = ttk.Frame(dl_frame)
        train_frame.pack(fill=tk.X, padx=5, pady=5)
        ttk.Label(train_frame, text="模型训练（使用当前噪声设置）").pack(anchor=tk.W)
        ttk.Button(train_frame, text="训练模型", command=self.train_models).pack(fill=tk.X, pady=2)

    def update_model_status(self):
        lines = [f"设备: {self.device}"]
        for name in MODEL_REGISTRY:
            if name not in self.models:
                state = "加载失败"
            elif self.trained.get(name):
                state = "已训练"
            else:
                state = "未训练（无权重文件）"
            lines.append(f"{model_title(name)}: {state}")
        self.model_status_label.config(text="\n".join(lines))

    def create_quality_metrics(self, parent):
        quality_frame = ttk.LabelFrame(parent, text="图像质量评估")
        quality_frame.pack(fill=tk.X, padx=5, pady=5)
        metrics_frame = ttk.Frame(quality_frame)
        metrics_frame.pack(fill=tk.X, padx=5, pady=5)

        for row, var in enumerate([self.psnr_value, self.ssim_value, self.mse_value, self.sam_value]):
            ttk.Label(metrics_frame, textvariable=var).grid(row=row, column=0, sticky=tk.W, padx=5)

        help_text = "PSNR: 越高越好 (>30dB 良好)\nSSIM: 越接近1越好\nMSE: 越低越好\nSAM: 越低越好 (弧度)"
        ttk.Label(metrics_frame, text=help_text, font=("Arial", 8), foreground="gray").grid(
            row=0, column=1, rowspan=4, padx=10, sticky=tk.W)

    def create_image_display(self, parent):
        image_frame = ttk.LabelFrame(parent, text="图像显示")
        image_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=5, pady=5)

        toolbar = ttk.Frame(image_frame)
        toolbar.pack(fill=tk.X, padx=5, pady=2)
        for text, layout in [("2x2视图", "2x2"), ("1x3视图", "1x3"), ("单图视图", "single")]:
            ttk.Button(toolbar, text=text,
                       command=lambda l=layout: self.change_view_layout(l)).pack(side=tk.LEFT, padx=2)

        self.fig = Figure(figsize=(10, 8), layout="constrained")
        self.canvas = FigureCanvasTkAgg(self.fig, master=image_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        self.current_layout = "2x2"
        self.setup_subplots()
        return image_frame

    def create_status_bar(self):
        status_frame = ttk.Frame(self.root)
        status_frame.pack(fill=tk.X, side=tk.BOTTOM)
        self.status_label = ttk.Label(status_frame, text="就绪", relief=tk.SUNKEN)
        self.status_label.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.image_info_label = ttk.Label(status_frame, text="", relief=tk.SUNKEN)
        self.image_info_label.pack(side=tk.RIGHT, padx=5)

    def update_status(self, text):
        self.status_label.config(text=text)

    # ===================== 图像显示 =====================

    def change_view_layout(self, layout):
        self.current_layout = layout
        self.setup_subplots()

    def setup_subplots(self):
        rows, cols = {"2x2": (2, 2), "1x3": (1, 3), "single": (1, 1)}[self.current_layout]
        self.fig.clear()
        self.axes = [self.fig.add_subplot(rows, cols, i + 1) for i in range(rows * cols)]
        self.refresh_display()

    def _panels(self):
        """当前布局下各子图要显示的 (图像, 标题)。"""
        panels = [(self.original_img, "原始图像"),
                  (self.noisy_img, "含噪图像"),
                  (self.denoised_img, self.denoised_title)]
        if self.current_layout == "single":
            # 单图视图显示最新一步的结果
            latest = [p for p in panels if p[0] is not None]
            return [latest[-1] if latest else (None, "图像显示")]
        if self.current_layout == "2x2":
            compared = None
            if self.noisy_img is not None and self.denoised_img is not None:
                compared = np.hstack((self.noisy_img, self.denoised_img))
            panels.append((compared, "图像对比（含噪 vs 去噪）"))
        return panels

    def display_image(self, ax, img, title):
        ax.clear()
        ax.axis("off")
        ax.set_title(title)
        if img is not None:
            ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

    def refresh_display(self):
        for ax, (img, title) in zip(self.axes, self._panels()):
            self.display_image(ax, img, title)
        self.canvas.draw_idle()

    # ===================== 后台任务 =====================

    def run_async(self, status, task, on_success, error_title, determinate=False):
        """在后台线程执行 task()，完成后在主线程调用 on_success(结果)。"""
        if self._busy:
            messagebox.showinfo("提示", "当前有任务正在处理，请稍候。")
            return False
        self._busy = True
        self.stop_event.clear()
        self._worker_progress = None
        self._worker_status = None
        self.update_status(status)
        if determinate:
            self.progress_bar.config(mode="determinate")
            self.progress.set(0)
        else:
            self.progress_bar.config(mode="indeterminate")
            self.progress_bar.start(15)
        future = self.executor.submit(task)
        self.root.after(50, self._poll_task, future, on_success, error_title)
        return True

    def report_progress(self, percent, status=None):
        """供后台线程调用：只记录数值，由主线程轮询时更新界面。"""
        self._worker_progress = percent
        if status:
            self._worker_status = status

    def _poll_task(self, future, on_success, error_title):
        if self._worker_progress is not None:
            self.progress.set(self._worker_progress)
        if self._worker_status:
            self.update_status(self._worker_status)
            self._worker_status = None
        if not future.done():
            self.root.after(50, self._poll_task, future, on_success, error_title)
            return

        self.progress_bar.stop()
        self.progress_bar.config(mode="determinate")
        self.progress.set(0)
        self._busy = False
        try:
            result = future.result()
        except TrainingStopped:
            self.update_status("训练已中止")
        except Exception as e:
            self.update_status(f"{error_title}: {e}")
            messagebox.showerror("错误", f"{error_title}: {e}")
        else:
            on_success(result)

    def _check_idle(self):
        if self._busy:
            messagebox.showinfo("提示", "当前有任务正在处理，请稍候。")
            return False
        return True

    def get_noise_params(self):
        return {
            "sigma": self.sigma_scale.get(),
            "density": self.sp_scale.get(),
            "lam": self.poisson_scale.get(),
            "blur_length": self.blur_length_scale.get(),
            "blur_angle": self.blur_angle_scale.get(),
        }

    def get_denoise_params(self):
        return {
            "mean_size": self.mean_size.get(),
            "median_size": self.median_size.get(),
            "wavelet_base": self.wavelet_base.get(),
            "wavelet_level": self.wavelet_level.get(),
            "wavelet_mode": self.wavelet_mode.get(),
        }

    def trained_models(self):
        return {n: m for n, m in self.models.items() if self.trained.get(n)}

    # ===================== 文件操作 =====================

    def load_image(self):
        if not self._check_idle():
            return
        exts = " ".join(f"*{e}" for e in IMAGE_EXTS)
        path = filedialog.askopenfilename(filetypes=[("图像文件", exts), ("所有文件", "*.*")])
        if not path:
            return
        img = imread(path)
        if img is None:
            messagebox.showerror("错误", "无法读取图像文件！")
            return
        self.original_img = img
        self.noisy_img = None
        self.denoised_img = None
        self.denoised_title = "去噪结果"
        h, w, c = img.shape
        self.image_info_label.config(text=f"图像: {w}x{h}, {c}通道")
        self.refresh_display()
        self.reset_metrics()
        self.update_status(f"已加载图像: {path}")

    def save_image(self):
        """保存去噪结果；还没有去噪时保存含噪图像。"""
        if self.denoised_img is not None:
            img, what = self.denoised_img, f"去噪结果（{self.denoised_title}）"
        elif self.noisy_img is not None:
            img, what = self.noisy_img, "含噪图像"
        else:
            messagebox.showwarning("提示", "没有可保存的结果，请先添加噪声或去噪！")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg"), ("BMP", "*.bmp"), ("TIFF", "*.tif")])
        if not path:
            return
        try:
            saved = imwrite(path, img)
        except Exception as e:
            messagebox.showerror("错误", f"保存图像时出错: {e}")
            return
        self.update_status(f"已保存{what}: {saved}")

    def batch_process(self):
        """对文件夹内所有图像按当前设置加噪并用全部方法去噪，结果和 metrics.csv 保存到输出文件夹。"""
        if not self._check_idle():
            return
        in_dir = filedialog.askdirectory(title="选择输入图像文件夹（干净图像）")
        if not in_dir:
            return
        out_dir = filedialog.askdirectory(title="选择结果输出文件夹")
        if not out_dir:
            return

        noise_type, noise_params = self.noise_type.get(), self.get_noise_params()
        params = self.get_denoise_params()
        methods = {
            denoise.describe_method(m, params):
                (lambda img, m=m: denoise.apply_traditional(img, m, params))
            for m in TRADITIONAL_METHODS
        }
        for name, model in self.trained_models().items():
            methods[model_title(name)] = lambda img, model=model: denoise_with_model(model, img, self.device)

        def task():
            return batch_process(
                in_dir, out_dir, noise_type, noise_params, methods, seed=0,
                progress=lambda i, n, f: self.report_progress(100 * i / n, f"批量处理 {i}/{n}: {f}"),
                stop_event=self.stop_event)

        def done(result):
            csv_path, summary = result
            lines = [f"{name}: PSNR {m['psnr']:.2f} dB, SSIM {m['ssim']:.4f}" for name, m in summary.items()]
            self.update_status(f"批量处理完成，评估结果: {csv_path}")
            messagebox.showinfo("批量处理完成",
                                f"结果已保存到:\n{out_dir}\n\n平均指标:\n" + "\n".join(lines))

        self.run_async(f"批量处理: {noise.describe_noise(noise_type, noise_params)}",
                       task, done, "批量处理时出错", determinate=True)

    # ===================== 加噪 / 去噪 =====================

    def add_noise_async(self):
        if self.original_img is None:
            messagebox.showwarning("提示", "请先加载图像！")
            return
        img, noise_type, params = self.original_img, self.noise_type.get(), self.get_noise_params()

        def done(noisy):
            self.noisy_img = noisy
            self.denoised_img = None  # 旧的去噪结果对应旧噪声，清除
            self.denoised_title = "去噪结果"
            self.refresh_display()
            self.reset_metrics()
            self.update_status(f"噪声添加完成: {noise.describe_noise(noise_type, params)}")

        self.run_async("正在添加噪声...", lambda: noise.apply_noise(img, noise_type, params),
                       done, "添加噪声时出错")

    def denoise_async(self, method):
        if self.noisy_img is None:
            messagebox.showwarning("提示", "请先添加噪声！")
            return
        noisy, params = self.noisy_img, self.get_denoise_params()
        title = denoise.describe_method(method, params)
        self.run_async(f"正在进行{title}...",
                       lambda: denoise.apply_traditional(noisy, method, params),
                       lambda out: self.show_denoised(out, title), "去噪处理时出错")

    def denoise_deep_learning_async(self, name):
        if self.noisy_img is None:
            messagebox.showwarning("提示", "请先添加噪声！")
            return
        title = model_title(name)
        model = self.models.get(name)
        if model is None:
            messagebox.showwarning("提示", f"{title} 模型未加载！")
            return
        if not self.trained.get(name) and not messagebox.askyesno(
                "提示", f"{title} 还没有训练好的权重（models/{name}.pth 不存在），\n"
                        f"随机权重的去噪结果没有参考意义。\n\n是否仍然继续？"):
            return
        noisy = self.noisy_img
        self.run_async(f"正在进行{title}去噪...",
                       lambda: denoise_with_model(model, noisy, self.device),
                       lambda out: self.show_denoised(out, f"{title}去噪"), "深度学习去噪时出错")

    def show_denoised(self, img, title):
        self.denoised_img = img
        self.denoised_title = title
        self.refresh_display()
        self.calculate_metrics()
        self.update_status(f"去噪处理完成: {title}")

    def compare_all_methods(self):
        if self.noisy_img is None:
            messagebox.showwarning("提示", "请先添加噪声！")
            return
        original, noisy, params = self.original_img, self.noisy_img, self.get_denoise_params()
        models = self.trained_models()
        skipped = [model_title(n) for n in MODEL_REGISTRY if n not in models]

        def task():
            items = [("原始图像", original, None), ("含噪图像", noisy, metrics.evaluate(original, noisy))]
            for method in TRADITIONAL_METHODS:
                out = denoise.apply_traditional(noisy, method, params)
                items.append((denoise.describe_method(method, params), out, metrics.evaluate(original, out)))
            for name, model in models.items():
                out = denoise_with_model(model, noisy, self.device)
                items.append((model_title(name), out, metrics.evaluate(original, out)))
            return items

        self.run_async("正在比较所有去噪方法...", task,
                       lambda items: self.show_comparison(items, skipped), "比较去噪方法时出错")

    def show_comparison(self, items, skipped):
        window = tk.Toplevel(self.root)
        window.title("去噪方法比较")
        window.geometry("1400x900")
        fig = Figure(figsize=(14, 9), layout="constrained")  # 自动排版，避免标题与图像重叠
        canvas = FigureCanvasTkAgg(fig, master=window)
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        cols = 3
        rows = math.ceil(len(items) / cols)
        for i, (title, img, m) in enumerate(items):
            ax = fig.add_subplot(rows, cols, i + 1)
            ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            ax.axis("off")
            if m is not None:
                title = (f"{title}\nPSNR: {m['psnr']:.2f} dB, SSIM: {m['ssim']:.3f}\n"
                         f"SAM: {m['sam']:.4f} rad")
            ax.set_title(title, fontsize=9)
        if skipped:
            fig.suptitle(f"未训练、未参与比较: {'、'.join(skipped)}", fontsize=9, color="gray")
        canvas.draw()
        self.update_status("方法比较完成")

    # ===================== 模型训练 =====================

    def train_models(self):
        if not self._check_idle():
            return
        data_dir = filedialog.askdirectory(title="选择训练图像文件夹（干净图像）")
        if not data_dir:
            return
        epochs = simpledialog.askinteger("训练设置", "训练轮数 (epoch)：", initialvalue=20,
                                         minvalue=1, maxvalue=1000, parent=self.root)
        if not epochs:
            return
        noise_type, params = self.noise_type.get(), self.get_noise_params()
        desc = noise.describe_noise(noise_type, params)
        if not messagebox.askyesno(
                "确认训练",
                f"将使用 {desc} 训练 MS-ResNet 和 DAE-SPP 各 {epochs} 轮，\n"
                f"并覆盖 models/ 目录下已有的权重。\n"
                f"在 CPU 上可能需要较长时间，关闭窗口可中止训练。\n\n是否开始？"):
            return

        names = list(MODEL_REGISTRY)

        def task():
            images = load_images(data_dir)
            results = {}
            for k, name in enumerate(names):
                def on_epoch(ep, total, loss, val_psnr, k=k, name=name):
                    self.report_progress(
                        100 * (k + ep / total) / len(names),
                        f"训练 {model_title(name)}: 第 {ep}/{total} 轮, "
                        f"loss={loss:.5f}, 验证PSNR={val_psnr:.2f} dB")
                results[name] = train_model(
                    name, images=images, epochs=epochs, noise_type=noise_type,
                    noise_params=params, device=self.device,
                    progress=on_epoch, stop_event=self.stop_event)
            return results

        def done(results):
            self.init_deep_learning_models()
            lines = [f"{model_title(n)}: 最佳验证 PSNR {r['best_psnr']:.2f} dB" for n, r in results.items()]
            messagebox.showinfo("训练完成", "\n".join(lines) + "\n\n权重已保存到 models/ 目录")

        self.run_async(f"正在读取训练图像: {data_dir}", task, done, "训练模型时出错", determinate=True)

    # ===================== 评估指标 =====================

    def calculate_metrics(self):
        if self.original_img is None or self.denoised_img is None:
            return
        m = metrics.evaluate(self.original_img, self.denoised_img)
        self.psnr_value.set(f"PSNR: {m['psnr']:.2f} dB")
        self.ssim_value.set(f"SSIM: {m['ssim']:.4f}")
        self.mse_value.set(f"MSE: {m['mse']:.2f}")
        self.sam_value.set(f"SAM: {m['sam']:.4f} rad")

    def reset_metrics(self):
        for var, name in [(self.psnr_value, "PSNR"), (self.ssim_value, "SSIM"),
                          (self.mse_value, "MSE"), (self.sam_value, "SAM")]:
            var.set(f"{name}: N/A")

    # ===================== 退出 =====================

    def on_close(self):
        self.stop_event.set()  # 通知训练 / 批量处理尽快结束
        self.executor.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()


def main():
    root = tk.Tk()
    ImageDenoisingApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
