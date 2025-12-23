import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
import tmm_solver as tmm

class TMMApp:
    def __init__(self, root):
        self.root = root
        self.root.title("1D Photonic Crystal TMM Solver")
        self.root.geometry("1100x800")
        
        self.setup_ui()
        self.plot_initial()

    def setup_ui(self):
        # Configure layout
        self.root.columnconfigure(1, weight=1)
        self.root.rowconfigure(0, weight=1)
        
        # --- Sidebar ---
        sidebar = ttk.Frame(self.root, padding=15)
        sidebar.grid(row=0, column=0, sticky="ns")
        
        ttk.Label(sidebar, text="Layer Properties", font=("Segoe UI", 12, "bold")).pack(pady=(0, 10), anchor="w")
        
        self.n1_var = self.add_input(sidebar, "n1 (Refractive Index):", "1.5")
        self.d1_var = self.add_input(sidebar, "d1 (Thickness a):", "0.5")
        self.n2_var = self.add_input(sidebar, "n2 (Refractive Index):", "2.5")
        self.d2_var = self.add_input(sidebar, "d2 (Thickness a):", "0.5")
        
        ttk.Separator(sidebar, orient="horizontal").pack(fill="x", pady=15)
        
        ttk.Label(sidebar, text="Physical Scaling", font=("Segoe UI", 12, "bold")).pack(pady=(0, 10), anchor="w")
        self.a_nm_var = self.add_input(sidebar, "Lattice Constant a (nm):", "500")

        ttk.Separator(sidebar, orient="horizontal").pack(fill="x", pady=15)
        
        ttk.Label(sidebar, text="Simulation Settings", font=("Segoe UI", 12, "bold")).pack(pady=(0, 10), anchor="w")
        
        self.angle_var = self.add_input(sidebar, "Incidence Angle (deg):", "0")
        
        self.n_cells_frame = ttk.Frame(sidebar)
        self.n_cells_frame.pack(fill="x", pady=5)
        ttk.Label(self.n_cells_frame, text="Number of Cells (N) [Transmission]:").pack(anchor="w")
        self.n_cells_var = tk.StringVar(value="10")
        ttk.Entry(self.n_cells_frame, textvariable=self.n_cells_var).pack(fill="x")
        
        self.calc_btn = ttk.Button(sidebar, text="Calculate All", command=self.calculate)
        self.calc_btn.pack(pady=20, fill="x")
        
        # --- Plot Area (Tabs) ---
        plot_frame = ttk.Frame(self.root)
        plot_frame.grid(row=0, column=1, sticky="nsew", padx=10, pady=10)
        
        self.notebook = ttk.Notebook(plot_frame)
        self.notebook.pack(fill="both", expand=True)
        
        # Tab 1: Normalized Band Structure
        self.tab_band = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_band, text="Normalized Band Structure")
        self.setup_plot_tab(self.tab_band, "band")
        
        # Tab 2: Transmission
        self.tab_trans = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_trans, text="Transmission Spectrum")
        self.setup_plot_tab(self.tab_trans, "trans")

        # Tab 3: Physical Units
        self.tab_phys = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_phys, text="Physical Dispersion (rad/s)")
        self.setup_plot_tab(self.tab_phys, "phys")

    def add_input(self, parent, label, default):
        frame = ttk.Frame(parent)
        frame.pack(fill="x", pady=4)
        ttk.Label(frame, text=label).pack(anchor="w")
        var = tk.StringVar(value=default)
        ttk.Entry(frame, textvariable=var).pack(fill="x")
        return var

    def setup_plot_tab(self, parent, name):
        fig, ax = plt.subplots(figsize=(6, 5), dpi=100)
        canvas = FigureCanvasTkAgg(fig, master=parent)
        toolbar = NavigationToolbar2Tk(canvas, parent, pack_toolbar=False)
        toolbar.update()
        toolbar.pack(side="bottom", fill="x")
        canvas.get_tk_widget().pack(side="top", fill="both", expand=True)
        
        # Store references
        if name == "band":
            self.fig_band, self.ax_band, self.canvas_band = fig, ax, canvas
            ax.text(0.5, 0.5, "Click Calculate", ha='center', va='center', color='gray')
        elif name == "trans":
            self.fig_trans, self.ax_trans, self.canvas_trans = fig, ax, canvas
            ax.text(0.5, 0.5, "Click Calculate", ha='center', va='center', color='gray')
        elif name == "phys":
            self.fig_phys, self.ax_phys, self.canvas_phys = fig, ax, canvas
            ax.text(0.5, 0.5, "Click Calculate", ha='center', va='center', color='gray')

    def plot_initial(self):
        pass

    def calculate(self):
        try:
            n1 = float(self.n1_var.get())
            d1 = float(self.d1_var.get())
            n2 = float(self.n2_var.get())
            d2 = float(self.d2_var.get())
            theta = float(self.angle_var.get())
            N_cells = int(self.n_cells_var.get())
            a_nm = float(self.a_nm_var.get())
            
            # Wavelength/Frequency Range (Normalized)
            w_norm = np.linspace(0.001, 1.2, 500)
            
            # --- Common Calculations ---
            K, gaps = tmm.calculate_dispersion(n1, d1, n2, d2, w_norm, theta)
            T = tmm.calculate_transmission(n1, d1, n2, d2, N_cells, w_norm, theta)
            
            # Gap processing
            gap_regions_norm = []
            current_start = None
            for i, is_gap in enumerate(gaps):
                if is_gap and current_start is None:
                    current_start = w_norm[i]
                elif not is_gap and current_start is not None:
                    gap_regions_norm.append((current_start, w_norm[i-1]))
                    current_start = None
            if current_start is not None:
                gap_regions_norm.append((current_start, w_norm[-1]))
                
            # --- Plot 1: Normalized Band Structure ---
            self.ax_band.clear()
            self.ax_band.grid(True, linestyle='--', alpha=0.5)
            self.ax_band.plot(K, w_norm, 'b-', linewidth=1.5, label='Dispersion')
            self.ax_band.set_xlim(0, 1)
            self.ax_band.set_ylim(0, np.max(w_norm))
            self.ax_band.set_xlabel(r"Bloch Wavevector ($Ka / \pi$)")
            self.ax_band.set_ylabel(r"Normalized Frequency ($\omega a / 2\pi c$)")
            self.ax_band.set_title("Normalized Band Structure")
            
            for (start, end) in gap_regions_norm:
                self.ax_band.axhspan(start, end, color='yellow', alpha=0.3, label='Band Gap')
            
            self.deduplicate_legend(self.ax_band)
            self.canvas_band.draw()
            
            # --- Plot 2: Transmission ---
            self.ax_trans.clear()
            self.ax_trans.grid(True, linestyle='--', alpha=0.5)
            self.ax_trans.plot(w_norm, T, 'r-', linewidth=1.5, label='Transmittance')
            self.ax_trans.set_ylim(0, 1.05)
            self.ax_trans.set_xlabel(r"Normalized Frequency ($\omega a / 2\pi c$)")
            self.ax_trans.set_ylabel("Transmittance")
            self.ax_trans.set_title(f"Transmission (N={N_cells})")
            
            for (start, end) in gap_regions_norm:
                self.ax_trans.axvspan(start, end, color='yellow', alpha=0.2, label='Predicted Gap')
                
            self.deduplicate_legend(self.ax_trans)
            self.canvas_trans.draw()

            # --- Plot 3: Physical Units ---
            # Conversion: omega = F * 2 * pi * c / a
            c = 3e8
            a_m = a_nm * 1e-9
            omega = w_norm * (2 * np.pi * c) / a_m
            
            self.ax_phys.clear()
            self.ax_phys.grid(True, linestyle='--', alpha=0.5)
            self.ax_phys.plot(K, omega, 'g-', linewidth=1.5, label='Dispersion (Physical)')
            self.ax_phys.set_xlim(0, 1)
            self.ax_phys.set_ylim(0, np.max(omega))
            self.ax_phys.set_xlabel(r"Bloch Wavevector ($K [\pi/a]$)") # User asked for K units pi/a
            self.ax_phys.set_ylabel(r"Angular Frequency $\omega$ (rad/s)")
            self.ax_phys.set_title(f"Physical Dispersion (a = {a_nm} nm)")
            
            # Highlight gaps in physical freq
            for (start, end) in gap_regions_norm:
                start_w = start * (2 * np.pi * c) / a_m
                end_w = end * (2 * np.pi * c) / a_m
                self.ax_phys.axhspan(start_w, end_w, color='orange', alpha=0.3, label='Band Gap')
                
            self.deduplicate_legend(self.ax_phys)
            self.canvas_phys.draw()
            
        except ValueError:
            messagebox.showerror("Input Error", "Please ensure all fields are valid numbers.")
        except Exception as e:
            messagebox.showerror("Error", str(e))

    def deduplicate_legend(self, ax):
        handles, labels = ax.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        ax.legend(by_label.values(), by_label.keys())

if __name__ == "__main__":
    root = tk.Tk()
    app = TMMApp(root)
    root.mainloop()
