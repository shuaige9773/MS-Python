"""多光谱图像加噪/去噪 GUI 应用。"""

import os
import glob
import platform
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import tkinter as tk
from tkinter import (
    filedialog,
    ttk,
    Scale,
    HORIZONTAL,
    Scrollbar,
    messagebox,
    simpledialog,
)
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

import processing
from models import MSResNet, DAE_SPP
from dataset import MultispectralDataset

MODEL_DIR = "models"
MS_RESNET_PATH = os.path.join(MODEL_DIR, "ms_resnet.pth")
DAE_SPP_PATH = os.path.join(MODEL_DIR, "dae_spp.pth")


class ImageDenoisingApp:
    def __init__(self, root):
        self.root = root
        self.root.title("多光谱图像噪声添加与去噪处理")
        self.root.geometry("1280x800")

        self.setup_styles()
        self.setup_chinese_font()

        self.original_img = None
        self.noisy_img = None
        self.denoised_img = None

        self.psnr_value = tk.StringVar(value="PSNR: N/A")
        self.ssim_value = tk.StringVar(value="SSIM: N/A")
        self.mse_value = tk.StringVar(value="MSE: N/A")
        self.sam_value = tk.StringVar(value="SAM: N/A")

        self.executor = ThreadPoolExecutor(max_workers=2)
        self.progress = tk.DoubleVar()

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.ms_resnet = None
        self.dae_spp = None
        self.models_loaded = False   # 模型已实例化
        self.weights_loaded = False  # 预训练权重已加载

        self.setup_ui()
        self.setup_shortcuts()
        self.init_deep_learning_models()

    # ------------------------------------------------------------------ #
    # 样式与字体
    # ------------------------------------------------------------------ #
    def setup_styles(self):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("Title.TLabel", font=("Arial", 14, "bold"))
        style.configure("Processing.TButton", font=("Arial", 10, "bold"))

    def setup_chinese_font(self):
        system = platform.system()
        if system == "Windows":
            plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
        elif system == "Darwin":
            plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC"]
        else:
            plt.rcParams["font.sans-serif"] = [
                "WenQuanYi Micro Hei",
                "Noto Sans CJK SC",
            ]
        plt.rcParams["axes.unicode_minus"] = False

    def setup_shortcuts(self):
        self.root.bind("<Control-o>", lambda e: self.load_image())
        self.root.bind("<Control-s>", lambda e: self.save_image())
        self.root.bind("<Control-q>", lambda e: self.root.quit())

    # ------------------------------------------------------------------ #
    # 深度学习模型
    # ------------------------------------------------------------------ #
    def init_deep_learning_models(self):
        try:
            self.ms_resnet = MSResNet(in_channels=3, out_channels=3).to(self.device)
            self.dae_spp = DAE_SPP(in_channels=3, out_channels=3).to(self.device)
            self.models_loaded = True

            loaded = []
            if os.path.exists(MS_RESNET_PATH):
                self.ms_resnet.load_state_dict(
                    torch.load(MS_RESNET_PATH, map_location=self.device)
                )
                self.ms_resnet.eval()
                loaded.append("MS-ResNet")
            if os.path.exists(DAE_SPP_PATH):
                self.dae_spp.load_state_dict(
                    torch.load(DAE_SPP_PATH, map_location=self.device)
                )
                self.dae_spp.eval()
                loaded.append("DAE-SPP")

            self.weights_loaded = len(loaded) > 0
            if self.weights_loaded:
                self.update_status(
                    f"深度学习权重已加载: {', '.join(loaded)} (设备: {self.device})"
                )
            else:
                self.update_status(
                    f"模型已就绪但无预训练权重，请先训练 (设备: {self.device})"
                )
        except Exception as e:
            self.models_loaded = False
            self.weights_loaded = False
            self.update_status(f"深度学习模型初始化失败: {str(e)}")

        self.update_model_status()
        self._update_dl_buttons_state()

    def update_model_status(self):
        if self.weights_loaded:
            self.model_status_label.config(
                text=f"模型状态: 权重已加载 (设备: {self.device})"
            )
        elif self.models_loaded:
            self.model_status_label.config(text="模型状态: 未加载权重 (需训练)")
        else:
            self.model_status_label.config(text="模型状态: 初始化失败")

    def _update_dl_buttons_state(self):
        state = tk.NORMAL if self.weights_loaded else tk.DISABLED
        for btn in (self.msresnet_btn, self.dae_btn, self.compare_btn):
            btn.config(state=state)

    # ------------------------------------------------------------------ #
    # UI 构建
    # ------------------------------------------------------------------ #
    def setup_ui(self):
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        self.create_control_panel(main_frame)
        self.create_image_display(main_frame)
        self.create_status_bar()

    def create_control_panel(self, parent):
        control_outer_frame = ttk.Frame(parent)
        control_outer_frame.pack(side=tk.LEFT, fill=tk.BOTH, padx=5, pady=5)

        v_scrollbar = Scrollbar(control_outer_frame, orient=tk.VERTICAL)
        v_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        control_canvas = tk.Canvas(
            control_outer_frame, yscrollcommand=v_scrollbar.set, width=300
        )
        control_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        v_scrollbar.config(command=control_canvas.yview)

        control_frame_inside = ttk.Frame(control_canvas)
        control_canvas.create_window(
            (0, 0), window=control_frame_inside, anchor="nw"
        )

        ttk.Label(
            control_frame_inside, text="控制面板", style="Title.TLabel"
        ).pack(padx=5, pady=5)

        self.create_file_operations(control_frame_inside)
        self.create_noise_controls(control_frame_inside)
        self.create_denoise_controls(control_frame_inside)
        self.create_deep_learning_controls(control_frame_inside)
        self.create_quality_metrics(control_frame_inside)

        self.progress_bar = ttk.Progressbar(
            control_frame_inside,
            variable=self.progress,
            maximum=100,
            length=250,
            mode="determinate",
        )
        self.progress_bar.pack(fill=tk.X, padx=5, pady=10)

        control_frame_inside.update_idletasks()
        control_canvas.config(scrollregion=control_canvas.bbox("all"))

        def _on_mousewheel(event):
            control_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

        control_canvas.bind(
            "<Enter>",
            lambda e: control_canvas.bind_all("<MouseWheel>", _on_mousewheel),
        )
        control_canvas.bind(
            "<Leave>", lambda e: control_canvas.unbind_all("<MouseWheel>")
        )
        return control_outer_frame

    def create_file_operations(self, parent):
        file_frame = ttk.LabelFrame(parent, text="文件操作")
        file_frame.pack(fill=tk.X, padx=5, pady=5)

        ttk.Button(
            file_frame,
            text="加载图像 (Ctrl+O)",
            command=self.load_image,
            style="Processing.TButton",
        ).pack(fill=tk.X, padx=5, pady=2)
        ttk.Button(
            file_frame,
            text="保存结果 (Ctrl+S)",
            command=self.save_image,
            style="Processing.TButton",
        ).pack(fill=tk.X, padx=5, pady=2)

        ttk.Label(file_frame, text="批量去噪方法").pack(anchor=tk.W, padx=5)
        self.batch_denoise_method = tk.StringVar(value="median")
        ttk.Combobox(
            file_frame,
            textvariable=self.batch_denoise_method,
            values=["mean", "median", "wavelet"],
            width=15,
            state="readonly",
        ).pack(fill=tk.X, padx=5, pady=2)
        ttk.Button(
            file_frame,
            text="批量处理",
            command=self.batch_process,
            style="Processing.TButton",
        ).pack(fill=tk.X, padx=5, pady=2)

    def create_noise_controls(self, parent):
        noise_frame = ttk.LabelFrame(parent, text="噪声类型")
        noise_frame.pack(fill=tk.X, padx=5, pady=5)

        self.noise_type = tk.StringVar(value="gaussian")
        noise_types = [
            ("高斯噪声", "gaussian"),
            ("椒盐噪声", "salt_pepper"),
            ("泊松噪声", "poisson"),
            ("混合噪声", "mixed"),
            ("动态模糊", "motion_blur"),
        ]
        for text, value in noise_types:
            ttk.Radiobutton(
                noise_frame,
                text=text,
                variable=self.noise_type,
                value=value,
                command=self.update_noise_params,
            ).pack(anchor=tk.W)

        self.param_frame = ttk.LabelFrame(parent, text="噪声参数")
        self.param_frame.pack(fill=tk.X, padx=5, pady=5)
        self.create_all_noise_params()

        ttk.Button(
            parent,
            text="添加噪声",
            command=self.add_noise_async,
            style="Processing.TButton",
        ).pack(fill=tk.X, padx=5, pady=5)

        self.update_noise_params()

    def create_all_noise_params(self):
        self.gaussian_frame = ttk.Frame(self.param_frame)
        ttk.Label(self.gaussian_frame, text="标准差 (σ)").pack(anchor=tk.W)
        self.sigma_scale = Scale(
            self.gaussian_frame, from_=0, to=100, orient=HORIZONTAL, resolution=1
        )
        self.sigma_scale.set(25)
        self.sigma_scale.pack(fill=tk.X)
        self.sigma_label = ttk.Label(self.gaussian_frame, text="当前值: 25")
        self.sigma_label.pack(anchor=tk.W)
        self.sigma_scale.config(
            command=lambda v: self.sigma_label.config(
                text=f"当前值: {int(float(v))}"
            )
        )

        self.sp_frame = ttk.Frame(self.param_frame)
        ttk.Label(self.sp_frame, text="噪声密度").pack(anchor=tk.W)
        self.sp_scale = Scale(
            self.sp_frame, from_=0, to=0.5, orient=HORIZONTAL, resolution=0.01
        )
        self.sp_scale.set(0.05)
        self.sp_scale.pack(fill=tk.X)
        self.sp_label = ttk.Label(self.sp_frame, text="当前值: 0.05")
        self.sp_label.pack(anchor=tk.W)
        self.sp_scale.config(
            command=lambda v: self.sp_label.config(
                text=f"当前值: {float(v):.2f}"
            )
        )

        self.poisson_frame = ttk.Frame(self.param_frame)
        ttk.Label(self.poisson_frame, text="噪声强度 (λ)").pack(anchor=tk.W)
        self.poisson_scale = Scale(
            self.poisson_frame, from_=1, to=50, orient=HORIZONTAL, resolution=1
        )
        self.poisson_scale.set(10)
        self.poisson_scale.pack(fill=tk.X)
        self.poisson_label = ttk.Label(self.poisson_frame, text="当前值: 10")
        self.poisson_label.pack(anchor=tk.W)
        self.poisson_scale.config(
            command=lambda v: self.poisson_label.config(
                text=f"当前值: {int(float(v))}"
            )
        )

        self.blur_frame = ttk.Frame(self.param_frame)
        ttk.Label(self.blur_frame, text="模糊长度").pack(anchor=tk.W)
        self.blur_length_scale = Scale(
            self.blur_frame, from_=1, to=20, orient=HORIZONTAL, resolution=1
        )
        self.blur_length_scale.set(5)
        self.blur_length_scale.pack(fill=tk.X)
        ttk.Label(self.blur_frame, text="模糊角度").pack(anchor=tk.W)
        self.blur_angle_scale = Scale(
            self.blur_frame, from_=0, to=180, orient=HORIZONTAL, resolution=1
        )
        self.blur_angle_scale.set(45)
        self.blur_angle_scale.pack(fill=tk.X)

    def update_noise_params(self):
        for frame in (
            self.gaussian_frame,
            self.sp_frame,
            self.poisson_frame,
            self.blur_frame,
        ):
            frame.pack_forget()

        noise_type = self.noise_type.get()
        if noise_type == "gaussian":
            self.gaussian_frame.pack(fill=tk.X, padx=5, pady=5)
        elif noise_type == "salt_pepper":
            self.sp_frame.pack(fill=tk.X, padx=5, pady=5)
        elif noise_type == "poisson":
            self.poisson_frame.pack(fill=tk.X, padx=5, pady=5)
        elif noise_type == "motion_blur":
            self.blur_frame.pack(fill=tk.X, padx=5, pady=5)
        elif noise_type == "mixed":
            self.gaussian_frame.pack(fill=tk.X, padx=5, pady=5)
            self.sp_frame.pack(fill=tk.X, padx=5, pady=5)

    def create_denoise_controls(self, parent):
        denoise_frame = ttk.LabelFrame(parent, text="传统去噪方法")
        denoise_frame.pack(fill=tk.X, padx=5, pady=5)

        notebook = ttk.Notebook(denoise_frame)
        notebook.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        mean_tab = ttk.Frame(notebook)
        notebook.add(mean_tab, text="均值滤波")
        ttk.Label(mean_tab, text="窗口大小").pack(anchor=tk.W, padx=5, pady=2)
        self.mean_size = tk.IntVar(value=5)
        for size in [3, 5, 7, 9]:
            ttk.Radiobutton(
                mean_tab, text=f"{size}x{size}", variable=self.mean_size,
                value=size,
            ).pack(anchor=tk.W, padx=10)

        median_tab = ttk.Frame(notebook)
        notebook.add(median_tab, text="中值滤波")
        ttk.Label(median_tab, text="窗口大小").pack(anchor=tk.W, padx=5, pady=2)
        self.median_size = tk.IntVar(value=5)
        for size in [3, 5, 7, 9]:
            ttk.Radiobutton(
                median_tab, text=f"{size}x{size}", variable=self.median_size,
                value=size,
            ).pack(anchor=tk.W, padx=10)

        wavelet_tab = ttk.Frame(notebook)
        notebook.add(wavelet_tab, text="小波变换")
        ttk.Label(wavelet_tab, text="小波基").pack(anchor=tk.W, padx=5, pady=2)
        self.wavelet_base = tk.StringVar(value="db4")
        bases = ["db1", "db2", "db4", "db8", "haar", "sym2", "sym4", "coif1",
                 "bior1.3"]
        ttk.Combobox(
            wavelet_tab, textvariable=self.wavelet_base, values=bases, width=15
        ).pack(fill=tk.X, padx=10, pady=2)

        ttk.Label(wavelet_tab, text="分解层数").pack(anchor=tk.W, padx=5, pady=2)
        self.wavelet_level = tk.IntVar(value=3)
        for level in range(2, 6):
            ttk.Radiobutton(
                wavelet_tab, text=f"{level}层", variable=self.wavelet_level,
                value=level,
            ).pack(anchor=tk.W, padx=10)

        ttk.Label(wavelet_tab, text="阈值模式").pack(anchor=tk.W, padx=5, pady=2)
        self.wavelet_mode = tk.StringVar(value="soft")
        ttk.Radiobutton(
            wavelet_tab, text="软阈值", variable=self.wavelet_mode, value="soft"
        ).pack(anchor=tk.W, padx=10)
        ttk.Radiobutton(
            wavelet_tab, text="硬阈值", variable=self.wavelet_mode, value="hard"
        ).pack(anchor=tk.W, padx=10)

        button_frame = ttk.Frame(parent)
        button_frame.pack(fill=tk.X, padx=5, pady=10)

        tk.Button(
            button_frame, text="▶ 均值滤波去噪", bg="#e1f5fe",
            font=("Arial", 10, "bold"),
            command=lambda: self.denoise_async("mean"),
        ).pack(fill=tk.X, pady=2)
        tk.Button(
            button_frame, text="▶ 中值滤波去噪", bg="#e8f5e9",
            font=("Arial", 10, "bold"),
            command=lambda: self.denoise_async("median"),
        ).pack(fill=tk.X, pady=2)
        tk.Button(
            button_frame, text="▶ 小波变换去噪", bg="#fff3e0",
            font=("Arial", 10, "bold"),
            command=lambda: self.denoise_async("wavelet"),
        ).pack(fill=tk.X, pady=2)

    def create_deep_learning_controls(self, parent):
        dl_frame = ttk.LabelFrame(parent, text="深度学习去噪方法")
        dl_frame.pack(fill=tk.X, padx=5, pady=5)

        self.model_status_label = ttk.Label(dl_frame, text="模型状态: 检查中...")
        self.model_status_label.pack(padx=5, pady=5)

        self.msresnet_btn = tk.Button(
            dl_frame, text="🧠 MS-ResNet去噪", bg="#e3f2fd",
            font=("Arial", 10, "bold"),
            command=lambda: self.denoise_deep_learning_async("ms_resnet"),
        )
        self.msresnet_btn.pack(fill=tk.X, padx=5, pady=2)

        self.dae_btn = tk.Button(
            dl_frame, text="🧠 DAE-SPP去噪", bg="#f3e5f5",
            font=("Arial", 10, "bold"),
            command=lambda: self.denoise_deep_learning_async("dae_spp"),
        )
        self.dae_btn.pack(fill=tk.X, padx=5, pady=2)

        self.compare_btn = tk.Button(
            dl_frame, text="⚡ 比较所有方法", bg="#fce4ec",
            font=("Arial", 10, "bold"), command=self.compare_all_methods,
        )
        self.compare_btn.pack(fill=tk.X, padx=5, pady=5)

        train_frame = ttk.Frame(dl_frame)
        train_frame.pack(fill=tk.X, padx=5, pady=5)
        ttk.Label(train_frame, text="模型训练（需要数据集）").pack(anchor=tk.W)
        ttk.Button(
            train_frame, text="训练模型", command=self.train_models
        ).pack(fill=tk.X, pady=2)

    def create_quality_metrics(self, parent):
        quality_frame = ttk.LabelFrame(parent, text="图像质量评估")
        quality_frame.pack(fill=tk.X, padx=5, pady=5)

        metrics_frame = ttk.Frame(quality_frame)
        metrics_frame.pack(fill=tk.X, padx=5, pady=5)

        ttk.Label(metrics_frame, textvariable=self.psnr_value).grid(
            row=0, column=0, sticky=tk.W, padx=5
        )
        ttk.Label(metrics_frame, textvariable=self.ssim_value).grid(
            row=1, column=0, sticky=tk.W, padx=5
        )
        ttk.Label(metrics_frame, textvariable=self.mse_value).grid(
            row=2, column=0, sticky=tk.W, padx=5
        )
        ttk.Label(metrics_frame, textvariable=self.sam_value).grid(
            row=3, column=0, sticky=tk.W, padx=5
        )

        help_text = (
            "PSNR: 越高越好 (>30dB 良好)\nSSIM: 越接近1越好\n"
            "MSE: 越低越好\nSAM: 越低越好 (弧度)"
        )
        ttk.Label(
            metrics_frame, text=help_text, font=("Arial", 8), foreground="gray"
        ).grid(row=0, column=1, rowspan=4, padx=10, sticky=tk.W)

    def create_image_display(self, parent):
        image_frame = ttk.LabelFrame(parent, text="图像显示")
        image_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=5, pady=5)

        toolbar_frame = ttk.Frame(image_frame)
        toolbar_frame.pack(fill=tk.X, padx=5, pady=2)
        ttk.Button(
            toolbar_frame, text="2x2视图",
            command=lambda: self.change_view_layout("2x2"),
        ).pack(side=tk.LEFT, padx=2)
        ttk.Button(
            toolbar_frame, text="1x3视图",
            command=lambda: self.change_view_layout("1x3"),
        ).pack(side=tk.LEFT, padx=2)
        ttk.Button(
            toolbar_frame, text="单图视图",
            command=lambda: self.change_view_layout("single"),
        ).pack(side=tk.LEFT, padx=2)

        self.fig = plt.Figure(figsize=(10, 8))
        self.canvas = FigureCanvasTkAgg(self.fig, master=image_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        self.current_layout = "2x2"
        self.setup_subplots()
        return image_frame

    def create_status_bar(self):
        status_frame = ttk.Frame(self.root)
        status_frame.pack(fill=tk.X, side=tk.BOTTOM)

        self.status_label = ttk.Label(
            status_frame, text="就绪", relief=tk.SUNKEN
        )
        self.status_label.pack(side=tk.LEFT, fill=tk.X, expand=True)

        self.image_info_label = ttk.Label(
            status_frame, text="", relief=tk.SUNKEN
        )
        self.image_info_label.pack(side=tk.RIGHT, padx=5)

    # ------------------------------------------------------------------ #
    # 显示
    # ------------------------------------------------------------------ #
    def change_view_layout(self, layout):
        self.current_layout = layout
        self.setup_subplots()
        self.refresh_display()

    def setup_subplots(self):
        self.fig.clear()
        if self.current_layout == "2x2":
            self.ax1 = self.fig.add_subplot(221)
            self.ax2 = self.fig.add_subplot(222)
            self.ax3 = self.fig.add_subplot(223)
            self.ax4 = self.fig.add_subplot(224)
            self.ax1.set_title("原始图像")
            self.ax2.set_title("含噪图像")
            self.ax3.set_title("去噪结果")
            self.ax4.set_title("图像对比")
            self.axes = [self.ax1, self.ax2, self.ax3, self.ax4]
        elif self.current_layout == "1x3":
            self.ax1 = self.fig.add_subplot(131)
            self.ax2 = self.fig.add_subplot(132)
            self.ax3 = self.fig.add_subplot(133)
            self.ax1.set_title("原始图像")
            self.ax2.set_title("含噪图像")
            self.ax3.set_title("去噪结果")
            self.axes = [self.ax1, self.ax2, self.ax3]
        else:  # single
            self.ax1 = self.fig.add_subplot(111)
            self.ax1.set_title("图像显示")
            self.axes = [self.ax1]

        for ax in self.axes:
            ax.axis("off")
        self.fig.tight_layout()
        self.canvas.draw()

    def refresh_display(self):
        for ax in self.axes:
            ax.clear()
            ax.axis("off")

        if self.current_layout in ("2x2", "1x3"):
            if self.original_img is not None:
                self.ax1.imshow(
                    cv2.cvtColor(self.original_img, cv2.COLOR_BGR2RGB)
                )
                self.ax1.set_title("原始图像")
            if self.noisy_img is not None and len(self.axes) > 1:
                self.ax2.imshow(
                    cv2.cvtColor(self.noisy_img, cv2.COLOR_BGR2RGB)
                )
                self.ax2.set_title("含噪图像")
            if self.denoised_img is not None and len(self.axes) > 2:
                self.ax3.imshow(
                    cv2.cvtColor(self.denoised_img, cv2.COLOR_BGR2RGB)
                )
                self.ax3.set_title("去噪结果")
            if (
                self.current_layout == "2x2"
                and len(self.axes) > 3
                and self.noisy_img is not None
                and self.denoised_img is not None
            ):
                noisy_rgb = cv2.cvtColor(self.noisy_img, cv2.COLOR_BGR2RGB)
                denoised_rgb = cv2.cvtColor(
                    self.denoised_img, cv2.COLOR_BGR2RGB
                )
                if noisy_rgb.shape == denoised_rgb.shape:
                    self.ax4.imshow(np.hstack((noisy_rgb, denoised_rgb)))
                    self.ax4.set_title("图像对比（含噪 vs 去噪）")
        self.canvas.draw()

    def display_image(self, ax, img_rgb, title):
        """在指定子图上显示一张 RGB 图像。"""
        ax.clear()
        ax.imshow(img_rgb)
        ax.set_title(title)
        ax.axis("off")
        self.canvas.draw()

    def update_status(self, message):
        """线程安全地更新状态栏文本。"""
        self.root.after(0, lambda: self.status_label.config(text=message))

    def reset_metrics(self):
        self.psnr_value.set("PSNR: N/A")
        self.ssim_value.set("SSIM: N/A")
        self.mse_value.set("MSE: N/A")
        self.sam_value.set("SAM: N/A")

    # ------------------------------------------------------------------ #
    # 文件操作
    # ------------------------------------------------------------------ #
    def load_image(self):
        file_path = filedialog.askopenfilename(
            filetypes=[("图像文件", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff")]
        )
        if not file_path:
            return
        try:
            img = cv2.imread(file_path)
            if img is None:
                messagebox.showerror("错误", "无法读取图像文件！")
                return
            self.original_img = img
            h, w, c = img.shape
            self.image_info_label.config(text=f"图像: {w}x{h}, {c}通道")
            self.noisy_img = None
            self.denoised_img = None
            self.refresh_display()
            self.reset_metrics()
            self.update_status(f"已加载图像: {os.path.basename(file_path)}")
        except Exception as e:
            messagebox.showerror("错误", f"加载图像时出错: {str(e)}")

    def save_image(self):
        if self.denoised_img is not None:
            img_to_save, default_name = self.denoised_img, "denoised.png"
        elif self.noisy_img is not None:
            img_to_save, default_name = self.noisy_img, "noisy.png"
        elif self.original_img is not None:
            img_to_save, default_name = self.original_img, "image.png"
        else:
            messagebox.showwarning("提示", "没有可保存的图像！")
            return

        file_path = filedialog.asksaveasfilename(
            defaultextension=".png",
            initialfile=default_name,
            filetypes=[
                ("PNG", "*.png"),
                ("JPEG", "*.jpg"),
                ("BMP", "*.bmp"),
                ("TIFF", "*.tif"),
            ],
        )
        if not file_path:
            return
        try:
            cv2.imwrite(file_path, img_to_save)
            self.update_status(f"已保存: {os.path.basename(file_path)}")
        except Exception as e:
            messagebox.showerror("错误", f"保存图像时出错: {str(e)}")

    def batch_process(self):
        input_dir = filedialog.askdirectory(title="选择输入图像目录")
        if not input_dir:
            return
        output_dir = filedialog.askdirectory(title="选择输出目录")
        if not output_dir:
            return
        method = self.batch_denoise_method.get()
        noise_type = self.noise_type.get()
        params = self._noise_params()
        denoise_params = self._denoise_params()
        self.update_status("正在批量处理...")
        self.progress.set(0)
        self.executor.submit(
            self.batch_process_worker,
            input_dir,
            output_dir,
            noise_type,
            params,
            method,
            denoise_params,
        )

    def batch_process_worker(
        self, input_dir, output_dir, noise_type, params, method, denoise_params
    ):
        try:
            exts = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif", "*.tiff")
            files = []
            for ext in exts:
                files.extend(glob.glob(os.path.join(input_dir, ext)))
            if not files:
                self.root.after(
                    0,
                    lambda: messagebox.showwarning(
                        "提示", "目录中没有图像文件！"
                    ),
                )
                return
            os.makedirs(output_dir, exist_ok=True)
            total = len(files)
            for i, fpath in enumerate(files):
                img = cv2.imread(fpath)
                if img is None:
                    continue
                noisy = processing.apply_noise(img, noise_type, params)
                denoised = processing.apply_denoise(
                    noisy, method, denoise_params
                )
                base = os.path.splitext(os.path.basename(fpath))[0]
                cv2.imwrite(
                    os.path.join(output_dir, f"{base}_noisy.png"), noisy
                )
                cv2.imwrite(
                    os.path.join(output_dir, f"{base}_denoised.png"), denoised
                )
                prog = (i + 1) / total * 100
                self.root.after(0, lambda p=prog: self.progress.set(p))
            self.update_status(
                f"批量处理完成，共 {total} 张图像 → {output_dir}"
            )
        except Exception as e:
            self.root.after(
                0,
                lambda: messagebox.showerror(
                    "错误", f"批量处理出错: {str(e)}"
                ),
            )
        finally:
            self.root.after(500, lambda: self.progress.set(0))

    # ------------------------------------------------------------------ #
    # 参数读取
    # ------------------------------------------------------------------ #
    def _noise_params(self):
        return {
            "sigma": self.sigma_scale.get(),
            "density": self.sp_scale.get(),
            "lam": self.poisson_scale.get(),
            "length": self.blur_length_scale.get(),
            "angle": self.blur_angle_scale.get(),
        }

    def _denoise_params(self):
        return {
            "mean_size": self.mean_size.get(),
            "median_size": self.median_size.get(),
            "wavelet": self.wavelet_base.get(),
            "level": self.wavelet_level.get(),
            "mode": self.wavelet_mode.get(),
        }

    # ------------------------------------------------------------------ #
    # 加噪
    # ------------------------------------------------------------------ #
    def add_noise_async(self):
        if self.original_img is None:
            messagebox.showwarning("提示", "请先加载图像！")
            return
        self.update_status("正在添加噪声...")
        self.progress.set(0)
        self.executor.submit(
            self.add_noise_worker, self.noise_type.get(), self._noise_params()
        )

    def add_noise_worker(self, noise_type, params):
        try:
            self.root.after(0, lambda: self.progress.set(30))
            self.noisy_img = processing.apply_noise(
                self.original_img, noise_type, params
            )
            self.root.after(0, lambda: self.progress.set(80))
            self.root.after(0, self.update_noise_display)
        except Exception as e:
            self.root.after(
                0,
                lambda: messagebox.showerror(
                    "错误", f"添加噪声时出错: {str(e)}"
                ),
            )
        finally:
            self.root.after(0, lambda: self.progress.set(100))
            self.root.after(500, lambda: self.progress.set(0))

    def update_noise_display(self):
        self.display_image(
            self.ax2,
            cv2.cvtColor(self.noisy_img, cv2.COLOR_BGR2RGB),
            "含噪图像",
        )
        self.refresh_display()
        self.reset_metrics()
        self.update_status("噪声添加完成")

    # ------------------------------------------------------------------ #
    # 传统去噪
    # ------------------------------------------------------------------ #
    def denoise_async(self, method):
        if self.noisy_img is None:
            messagebox.showwarning("提示", "请先添加噪声！")
            return
        self.update_status(f"正在进行{method}去噪...")
        self.progress.set(0)
        self.executor.submit(
            self.denoise_worker, method, self._denoise_params()
        )

    def denoise_worker(self, method, params):
        try:
            self.root.after(0, lambda: self.progress.set(40))
            self.denoised_img = processing.apply_denoise(
                self.noisy_img, method, params
            )
            titles = {
                "mean": f"均值滤波 ({params['mean_size']}x{params['mean_size']})",
                "median": f"中值滤波 ({params['median_size']}x"
                f"{params['median_size']})",
                "wavelet": f"小波变换去噪 ({params['wavelet']}, "
                f"{params['level']}层, {params['mode']}阈值)",
            }
            title = titles.get(method, method)
            self.root.after(0, lambda: self.progress.set(80))
            self.root.after(0, lambda: self.update_denoise_display(title))
        except Exception as e:
            self.root.after(
                0,
                lambda: messagebox.showerror(
                    "错误", f"去噪处理时出错: {str(e)}"
                ),
            )
        finally:
            self.root.after(0, lambda: self.progress.set(100))
            self.root.after(500, lambda: self.progress.set(0))

    # ------------------------------------------------------------------ #
    # 深度学习去噪
    # ------------------------------------------------------------------ #
    def _dl_denoise(self, img_bgr, model):
        """对 BGR 图像用给定模型去噪，返回 BGR uint8（内部按 RGB 推理）。"""
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        tensor = (
            torch.from_numpy(img_rgb.transpose(2, 0, 1))
            .float()
            .unsqueeze(0)
            / 255.0
        ).to(self.device)
        with torch.no_grad():
            out = model(tensor)
        out = out.squeeze(0).cpu().numpy()
        out = np.transpose(out, (1, 2, 0))
        out = np.clip(out * 255, 0, 255).astype(np.uint8)
        return cv2.cvtColor(out, cv2.COLOR_RGB2BGR)

    def denoise_deep_learning_async(self, model_name):
        if self.noisy_img is None:
            messagebox.showwarning("提示", "请先添加噪声！")
            return
        if not self.weights_loaded:
            messagebox.showwarning(
                "提示", "未加载预训练权重，结果不可用，请先训练模型！"
            )
            return
        self.update_status(f"正在进行{model_name}去噪...")
        self.progress.set(0)
        self.executor.submit(self.denoise_deep_learning_worker, model_name)

    def denoise_deep_learning_worker(self, model_name):
        try:
            self.root.after(0, lambda: self.progress.set(30))
            if model_name == "ms_resnet":
                model, title = self.ms_resnet, "MS-ResNet去噪"
            elif model_name == "dae_spp":
                model, title = self.dae_spp, "DAE-SPP去噪"
            else:
                raise ValueError(f"未知的模型: {model_name}")

            self.denoised_img = self._dl_denoise(self.noisy_img, model)
            self.root.after(0, lambda: self.progress.set(80))
            self.root.after(0, lambda: self.update_denoise_display(title))
        except Exception as e:
            self.root.after(
                0,
                lambda: messagebox.showerror(
                    "错误", f"深度学习去噪时出错: {str(e)}"
                ),
            )
        finally:
            self.root.after(0, lambda: self.progress.set(100))
            self.root.after(500, lambda: self.progress.set(0))

    def update_denoise_display(self, title):
        self.display_image(
            self.ax3,
            cv2.cvtColor(self.denoised_img, cv2.COLOR_BGR2RGB),
            title,
        )
        self.refresh_display()
        self.calculate_metrics()
        self.update_status("去噪处理完成")

    # ------------------------------------------------------------------ #
    # 方法比较（后台计算，主线程渲染）
    # ------------------------------------------------------------------ #
    def compare_all_methods(self):
        if self.noisy_img is None:
            messagebox.showwarning("提示", "请先添加噪声！")
            return

        compare_window = tk.Toplevel(self.root)
        compare_window.title("去噪方法比较")
        compare_window.geometry("1400x900")
        fig = plt.Figure(figsize=(14, 9))
        canvas = FigureCanvasTkAgg(fig, master=compare_window)
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        self.update_status("正在计算所有去噪方法...")
        denoise_params = self._denoise_params()
        self.executor.submit(
            self._compare_worker, fig, canvas, denoise_params
        )

    def _compare_worker(self, fig, canvas, params):
        try:
            methods = [
                ("原始图像", self.original_img),
                ("含噪图像", self.noisy_img),
                (
                    f"均值滤波({params['mean_size']}x{params['mean_size']})",
                    processing.mean_denoise(
                        self.noisy_img, params["mean_size"]
                    ),
                ),
                (
                    f"中值滤波({params['median_size']}x"
                    f"{params['median_size']})",
                    processing.median_denoise(
                        self.noisy_img, params["median_size"]
                    ),
                ),
                (
                    f"小波变换({params['wavelet']})",
                    processing.wavelet_denoise_color(
                        self.noisy_img,
                        params["wavelet"],
                        params["level"],
                        params["mode"],
                    ),
                ),
            ]
            if self.weights_loaded:
                methods.append(
                    ("MS-ResNet", self._dl_denoise(
                        self.noisy_img, self.ms_resnet))
                )
                methods.append(
                    ("DAE-SPP", self._dl_denoise(
                        self.noisy_img, self.dae_spp))
                )

            self.root.after(
                0, lambda: self._render_compare(fig, canvas, methods)
            )
            self.update_status("方法比较完成")
        except Exception as e:
            self.root.after(
                0,
                lambda: messagebox.showerror(
                    "错误", f"方法比较出错: {str(e)}"
                ),
            )

    def _render_compare(self, fig, canvas, methods):
        rows, cols = 3, 3
        for i, (title, img) in enumerate(methods):
            if i >= rows * cols or img is None:
                continue
            ax = fig.add_subplot(rows, cols, i + 1)
            ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            if i > 0 and self.original_img is not None:
                psnr = processing.calculate_psnr(self.original_img, img)
                ssim_val = processing.calculate_ssim(
                    cv2.cvtColor(self.original_img, cv2.COLOR_BGR2GRAY),
                    cv2.cvtColor(img, cv2.COLOR_BGR2GRAY),
                )
                sam = processing.calculate_sam(self.original_img, img)
                ax.set_title(
                    f"{title}\nPSNR: {psnr:.2f} dB, SSIM: {ssim_val:.3f}\n"
                    f"SAM: {sam:.4f} rad",
                    fontsize=9,
                )
            else:
                ax.set_title(title)
            ax.axis("off")
        fig.tight_layout()
        canvas.draw()

    # ------------------------------------------------------------------ #
    # 质量指标
    # ------------------------------------------------------------------ #
    def calculate_metrics(self):
        if self.original_img is None or self.denoised_img is None:
            return
        if processing.shapes_mismatch(self.original_img, self.denoised_img):
            self.update_status(
                "警告: 去噪结果与原图尺寸不一致，指标已按缩放后计算"
            )
        psnr = processing.calculate_psnr(self.original_img, self.denoised_img)
        self.psnr_value.set(f"PSNR: {psnr:.2f} dB")

        original_gray = cv2.cvtColor(self.original_img, cv2.COLOR_BGR2GRAY)
        denoised_gray = cv2.cvtColor(self.denoised_img, cv2.COLOR_BGR2GRAY)
        ssim_val = processing.calculate_ssim(original_gray, denoised_gray)
        self.ssim_value.set(f"SSIM: {ssim_val:.4f}")

        mse = processing.calculate_mse(self.original_img, self.denoised_img)
        self.mse_value.set(f"MSE: {mse:.2f}")

        sam = processing.calculate_sam(self.original_img, self.denoised_img)
        self.sam_value.set(f"SAM: {sam:.4f} rad")

    # ------------------------------------------------------------------ #
    # 训练
    # ------------------------------------------------------------------ #
    def train_models(self):
        data_dir = filedialog.askdirectory(title="选择干净图像训练目录")
        if not data_dir:
            return
        epochs = simpledialog.askinteger(
            "训练轮数", "请输入训练 epochs:", initialvalue=10, minvalue=1,
            maxvalue=500,
        )
        if not epochs:
            return
        noise_level = simpledialog.askinteger(
            "噪声级别", "高斯噪声标准差:", initialvalue=25, minvalue=1,
            maxvalue=100,
        )
        if not noise_level:
            return
        self.update_status("正在准备训练数据...")
        self.progress.set(0)
        self.executor.submit(
            self.train_worker, data_dir, epochs, noise_level
        )

    def train_worker(self, data_dir, epochs, noise_level):
        try:
            exts = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif", "*.tiff")
            files = []
            for ext in exts:
                files.extend(glob.glob(os.path.join(data_dir, ext)))
            if not files:
                self.root.after(
                    0,
                    lambda: messagebox.showwarning(
                        "提示", "训练目录中没有图像！"
                    ),
                )
                return

            # 统一尺寸，避免 batch 内尺寸不一致
            clean_images = []
            for f in files:
                img = cv2.imread(f)
                if img is None:
                    continue
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img = cv2.resize(img, (128, 128))
                clean_images.append(img.astype(np.float32))
            if not clean_images:
                self.root.after(
                    0,
                    lambda: messagebox.showwarning(
                        "提示", "没有可读取的训练图像！"
                    ),
                )
                return

            dataset = MultispectralDataset(
                clean_images, noise_type="gaussian", noise_level=noise_level
            )
            loader = DataLoader(dataset, batch_size=4, shuffle=True)

            os.makedirs(MODEL_DIR, exist_ok=True)
            criterion = nn.MSELoss()

            for model, path, name in (
                (self.ms_resnet, MS_RESNET_PATH, "MS-ResNet"),
                (self.dae_spp, DAE_SPP_PATH, "DAE-SPP"),
            ):
                model.train()
                optimizer = optim.Adam(model.parameters(), lr=1e-3)
                for epoch in range(epochs):
                    epoch_loss = 0.0
                    for noisy, clean in loader:
                        noisy = noisy.to(self.device)
                        clean = clean.to(self.device)
                        optimizer.zero_grad()
                        output = model(noisy)
                        loss = criterion(output, clean)
                        loss.backward()
                        optimizer.step()
                        epoch_loss += loss.item()
                    prog = (epoch + 1) / epochs * 100
                    self.root.after(
                        0, lambda p=prog: self.progress.set(p)
                    )
                    self.update_status(
                        f"训练 {name}: epoch {epoch + 1}/{epochs}, "
                        f"loss={epoch_loss / max(len(loader), 1):.4f}"
                    )
                model.eval()
                torch.save(model.state_dict(), path)

            self.weights_loaded = True
            self.root.after(0, self.update_model_status)
            self.root.after(0, self._update_dl_buttons_state)
            self.update_status("模型训练完成，权重已保存")
        except Exception as e:
            self.root.after(
                0,
                lambda: messagebox.showerror(
                    "错误", f"训练出错: {str(e)}"
                ),
            )
        finally:
            self.root.after(500, lambda: self.progress.set(0))
