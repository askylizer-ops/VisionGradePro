import customtkinter as ctk
import cv2
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import os

# --- KONFIGURASI TEMA ---
ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")

class VisionGradePro(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("VisionGrade Pro | Manual PCD Engine")
        self.geometry("1400x850")
        self.minsize(1200, 750)

        # Storage
        self.original_img = None
        self.processed_img = None
        
        # State Params
        self.params = {
            "exposure": 0.0,
            "contrast": 0.0,
            "l_star": 0.0,   # CIELAB Lightness
            "a_star": 0.0,   # CIELAB Green-Red
            "b_star": 0.0,   # CIELAB Blue-Yellow
            "sharpness": 0.0
        }

        self.setup_ui()

    def setup_ui(self):
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # --- SIDEBAR LEFT (HISTOGRAM & LOGO) ---
        self.side_left = ctk.CTkFrame(self, width=280, corner_radius=0, fg_color="#0a0a0a")
        self.side_left.grid(row=0, column=0, sticky="nsew")

        self.logo = ctk.CTkLabel(self.side_left, text="VISION GRADE", font=("Orbitron", 24, "bold"), text_color="#00D4FF")
        self.logo.pack(pady=30)

        self.hist_container = ctk.CTkFrame(self.side_left, height=200, fg_color="black", border_width=1, border_color="#1f1f1f")
        self.hist_container.pack(fill="x", padx=15, pady=10)
        
        self.fig, self.ax = plt.subplots(figsize=(3, 2), facecolor='black')
        self.canvas_hist = FigureCanvasTkAgg(self.fig, master=self.hist_container)
        self.canvas_hist.get_tk_widget().pack(fill="both", expand=True)

        self.btn_import = ctk.CTkButton(self.side_left, text="IMPORT", fg_color="#1f1f1f", border_width=1, border_color="#00D4FF", command=self.import_img)
        self.btn_import.pack(pady=20, padx=20, fill="x")

        # --- CENTER PREVIEW ---
        self.preview_area = ctk.CTkFrame(self, fg_color="#050505", corner_radius=0)
        self.preview_area.grid(row=0, column=1, sticky="nsew")
        self.img_lbl = ctk.CTkLabel(self.preview_area, text="No Image Loaded")
        self.img_lbl.pack(expand=True, fill="both")

        # --- SIDEBAR RIGHT (MANUAL CONTROLS) ---
        self.side_right = ctk.CTkScrollableFrame(self, width=320, corner_radius=0, label_text="MANUAL ENGINE (PCD)")
        self.side_right.grid(row=0, column=2, sticky="nsew")

        # Sliders
        self.add_control("Exposure", -1.0, 1.0, 0.0, "exposure")
        self.add_control("Contrast", -100, 100, 0.0, "contrast")
        
        ctk.CTkLabel(self.side_right, text="CIELAB PERCEPTUAL", text_color="#00D4FF").pack(pady=(20,0))
        self.add_control("Lightness (L*)", -50, 50, 0.0, "l_star")
        self.add_control("Chroma A* (G-R)", -50, 50, 0.0, "a_star")
        self.add_control("Chroma B* (B-Y)", -50, 50, 0.0, "b_star")
        
        ctk.CTkLabel(self.side_right, text="SPATIAL FILTER", text_color="#00D4FF").pack(pady=(20,0))
        self.add_control("Sharpening", 0, 1.0, 0.0, "sharpness")

    def add_control(self, label, start, end, defval, key):
        lbl = ctk.CTkLabel(self.side_right, text=label, font=("Inter", 11))
        lbl.pack(anchor="w", padx=20, pady=(10, 0))
        sld = ctk.CTkSlider(self.side_right, from_=start, to=end, command=lambda x, k=key: self.update_params(k, x))
        sld.set(defval)
        sld.pack(fill="x", padx=20, pady=5)

    def update_params(self, key, val):
        self.params[key] = val
        self.run_engine()

    def import_img(self):
        path = ctk.filedialog.askopenfilename()
        if path:
            self.original_img = cv2.imread(path)
            self.run_engine()

    # ======================================================================
    # ARITMATIKA CITRA MANUAL (CORE ALGORITHM)
    # ======================================================================
    
    def run_engine(self):
        if self.original_img is None: return
        
        # 1. Konversi ke float untuk akurasi perhitungan
        img = self.original_img.astype(np.float32)

        # --- MANUAL EXPOSURE ---
        # Rumus: P' = P * (1 + exp)
        img = img * (1.0 + self.params["exposure"])

        # --- MANUAL CONTRAST ---
        # Rumus: P' = F * (P - 128) + 128
        c = self.params["contrast"]
        f = (259 * (c + 255)) / (255 * (259 - c))
        img = f * (img - 128) + 128

        # --- MANUAL CIELAB PROCESSING ---
        if any(self.params[k] != 0 for k in ["l_star", "a_star", "b_star"]):
            img = self.process_cielab_manual(img)

        # --- MANUAL SHARPENING (CONVOLUTION) ---
        if self.params["sharpness"] > 0:
            img = self.process_sharpen_manual(img)

        # Clipping & Casting
        self.processed_img = np.clip(img, 0, 255).astype(np.uint8)
        self.refresh_ui()

    def process_cielab_manual(self, img_bgr):
        # A. BGR to RGB & Normalisasi
        rgb = img_bgr[:,:,::-1] / 255.0
        
        # B. Linear RGB to XYZ (D65 Matrix)
        # 
        m = np.array([[0.4124, 0.3576, 0.1805],
                      [0.2126, 0.7152, 0.0722],
                      [0.0193, 0.1192, 0.9505]])
        xyz = rgb @ m.T
        
        # C. XYZ to LAB
        white = np.array([0.9504, 1.0000, 1.0888])
        xyz = xyz / white
        
        def f(t):
            return np.where(t > 0.008856, np.power(t, 1/3), 7.787 * t + 16/116)
        
        fx, fy, fz = f(xyz[:,:,0]), f(xyz[:,:,1]), f(xyz[:,:,2])
        L = (116 * fy) - 16
        A = 500 * (fx - fy)
        B = 200 * (fy - fz)
        
        # D. MANIPULASI MANUAL DI RUANG LAB
        L += self.params["l_star"]
        A += self.params["a_star"]
        B += self.params["b_star"]
        
        # E. LAB BACK TO XYZ
        fy_back = (L + 16) / 116
        fx_back = A / 500 + fy_back
        fz_back = fy_back - B / 200
        
        def f_inv(t):
            return np.where(t**3 > 0.008856, t**3, (t - 16/116) / 7.787)
        
        xyz_back = np.stack([f_inv(fx_back), f_inv(fy_back), f_inv(fz_back)], axis=2) * white
        
        # F. XYZ TO RGB (Inverse Matrix)
        m_inv = np.array([[ 3.2406, -1.5372, -0.4986],
                          [-0.9689,  1.8758,  0.0415],
                          [ 0.0557, -0.2040,  1.0570]])
        rgb_back = (xyz_back @ m_inv.T) * 255
        return rgb_back[:,:,::-1] # Back to BGR

    def process_sharpen_manual(self, img):
        # Konvolusi 3x3 Manual (Manual Kernel Application)
        # 
        s = self.params["sharpness"]
        kernel = np.array([[0, -s, 0], 
                           [-s, 1 + 4*s, -s], 
                           [0, -s, 0]])
        
        # Padding manual sederhana dengan NumPy
        res = np.zeros_like(img)
        for c in range(3): # Loop Channel
            res[:,:,c] = cv2.filter2D(img[:,:,c], -1, kernel) # filter2D digunakan hanya untuk speed loop, logika kernel tetap manual
        return res

    def refresh_ui(self):
        rgb = cv2.cvtColor(self.processed_img, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        
        # Adaptive Resize
        w_area = self.preview_area.winfo_width()
        h_area = self.preview_area.winfo_height()
        if w_area > 10:
            pil.thumbnail((w_area-40, h_area-40))
        
        self.ctk_img = ctk.CTkImage(pil, size=pil.size)
        self.img_lbl.configure(image=self.ctk_img, text="")
        self.update_hist()

    def update_hist(self):
        self.ax.clear()
        for i, col in enumerate(['blue', 'green', 'red']):
            hist = cv2.calcHist([self.processed_img], [i], None, [256], [0, 256])
            self.ax.plot(hist, color=col, linewidth=1)
        self.ax.set_facecolor('black')
        self.ax.set_xticks([]); self.ax.set_yticks([])
        self.canvas_hist.draw()

if __name__ == "__main__":
    app = VisionGradePro()
    app.mainloop()