import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
import threading
import queue

# Import the core physics code
import photonic_crystal as pc

class PBGApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Photonic Band Gap Analyzer")
        self.root.geometry("1100x800")
        
        # Setup Styling
        self.setup_styles()
        
        # Queue for cross-thread communication
        self.queue = queue.Queue()
        
        # Main Layout
        self.create_layout()
        
        # Periodic check for queue messages
        self.check_queue()

    def setup_styles(self):
        style = ttk.Style()
        style.theme_use('clam')
        style.configure("TFrame", background="#f0f0f0")
        style.configure("TLabel", background="#f0f0f0", font=("Segoe UI", 10))
        style.configure("TButton", font=("Segoe UI", 10, "bold"), padding=6)
        style.configure("Header.TLabel", font=("Segoe UI", 14, "bold"), foreground="#333")

    def create_layout(self):
        # Configure grid weights
        self.root.columnconfigure(1, weight=1)
        self.root.rowconfigure(0, weight=1)
        
        # --- Sidebar (Controls) ---
        sidebar = ttk.Frame(self.root, padding=20)
        sidebar.grid(row=0, column=0, sticky="ns")
        
        ttk.Label(sidebar, text="Parameters", style="Header.TLabel").pack(pady=(0, 20), anchor="w")
        
        # Lattice Type
        self.create_input_group(sidebar, "Lattice Type:", self.create_combobox)
        
        # Dielectric Constant
        self.create_input_group(sidebar, "Dielectric Constant (εr):", self.create_entry, "11.56") # Silicon
        
        # Radius Ratio
        self.create_input_group(sidebar, "Radius Ratio (r/a):", self.create_entry, "0.2")
        
        # Plane Waves
        self.create_input_group(sidebar, "Plane Waves (NG):", self.create_entry, "100")
        
        # Info Note
        note_frame = ttk.Frame(sidebar)
        note_frame.pack(fill="x", pady=10)
        ttk.Label(note_frame, text="Note: Higher NG = Slower but more accurate.", 
                  font=("Segoe UI", 8), foreground="#555", wraplength=200).pack(anchor="w")
        
        # Calculate Button
        self.calc_btn = ttk.Button(sidebar, text="Calculate Band Structure", command=self.start_calculation)
        self.calc_btn.pack(pady=20, fill="x")
        
        # Results Section
        ttk.Label(sidebar, text="Results", style="Header.TLabel").pack(pady=(20, 10), anchor="w")
        self.result_text = tk.Text(sidebar, height=10, width=30, font=("Consolas", 9), state="disabled", bg="#fff")
        self.result_text.pack(fill="both", expand=False)
        
        # --- Main Area (Plot) ---
        plot_frame = ttk.Frame(self.root)
        plot_frame.grid(row=0, column=1, sticky="nsew", padx=10, pady=10)
        
        self.fig, self.ax = plt.subplots(figsize=(6, 5), dpi=100)
        self.fig.patch.set_facecolor('#f0f0f0')
        self.ax.set_title("Photonic Band Structure", fontsize=12)
        self.ax.set_ylabel("Frequency (ωa / 2πc)")
        self.ax.set_xlabel("Wave Vector (k)")
        self.ax.grid(True, linestyle='--', alpha=0.6)
        
        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.canvas.draw()
        
        toolbar = NavigationToolbar2Tk(self.canvas, plot_frame, pack_toolbar=False)
        toolbar.update()
        toolbar.pack(side="bottom", fill="x")
        self.canvas.get_tk_widget().pack(side="top", fill="both", expand=True)

    def create_input_group(self, parent, label_text, widget_creator, default=None):
        frame = ttk.Frame(parent)
        frame.pack(fill="x", pady=5)
        ttk.Label(frame, text=label_text).pack(anchor="w")
        widget = widget_creator(frame, default)
        return widget

    def create_combobox(self, parent, default):
        var = tk.StringVar(value="Square")
        cb = ttk.Combobox(parent, textvariable=var, values=["Square", "Triangular"], state="readonly")
        cb.pack(fill="x", pady=(2, 0))
        self.lattice_var = var
        return cb

    def create_entry(self, parent, default):
        var = tk.StringVar(value=default)
        entry = ttk.Entry(parent, textvariable=var)
        entry.pack(fill="x", pady=(2, 0))
        # Store reference based on label? Hacky but simple for now
        if default == "11.56": self.eps_var = var
        elif default == "0.2": self.r_var = var
        elif default == "100": self.ng_var = var
        return entry

    def start_calculation(self):
        # Validate inputs
        try:
            lattice = self.lattice_var.get()
            eps = float(self.eps_var.get())
            r_ratio = float(self.r_var.get())
            ng = int(self.ng_var.get())
            
            if r_ratio <= 0 or r_ratio >= 0.5:
                # Warning for overlapping cylinders
                if not messagebox.askyesno("Warning", "r/a > 0.5 usually implies overlapping cylinders. Continue?"):
                    return
            
            self.calc_btn.configure(state="disabled", text="Calculating...")
            self.result_text.configure(state="normal")
            self.result_text.delete(1.0, "end")
            self.result_text.insert("end", "Running PWE method...\nThis may take a moment.")
            self.result_text.configure(state="disabled")
            
            # Start thread
            thread = threading.Thread(target=self.run_physics, args=(lattice, eps, r_ratio, ng))
            thread.daemon = True
            thread.start()
            
        except ValueError:
            messagebox.showerror("Input Error", "Please ensure all numeric fields contain valid numbers.")

    def run_physics(self, lattice, eps, r_ratio, ng):
        try:
            a = 1.0 # Normalized lattice constant
            r = r_ratio * a
            eps_bg = 1.0 # Air background
            
            # Generate Path
            k_points, x_axis, labels, label_locs = pc.get_k_path(lattice, a, points_per_segment=20)
            
            # Calculate TE and TM
            freqs_te = []
            freqs_tm = []
            
            num_bands = 8
            
            # Just a loop, could parallelize k-points but threading in python is GIL limited. 
            # Operations are numpy heavy so it releases GIL effectively sometimes.
            # But simple loop is fine for now.
            
            total = len(k_points)
            
            for i, k in enumerate(k_points):
                fte = pc.solve_pwe(lattice, r, a, eps, eps_bg, ng, k, 'TE')
                ftm = pc.solve_pwe(lattice, r, a, eps, eps_bg, ng, k, 'TM')
                freqs_te.append(fte[:num_bands])
                freqs_tm.append(ftm[:num_bands])
                
                if i % 5 == 0:
                    prog = int((i / total) * 100)
                    # Optional: update progress (not implemented in UI but useful context)
            
            freqs_te = np.array(freqs_te)
            freqs_tm = np.array(freqs_tm)
            
            # Find Gaps
            gaps_te = pc.find_band_gaps(te_bands=freqs_te)
            gaps_tm = pc.find_band_gaps(tm_bands=freqs_tm)
            gaps_complete = pc.find_band_gaps(te_bands=freqs_te, tm_bands=freqs_tm)
            
            results = {
                "te": freqs_te, "tm": freqs_tm, 
                "x": x_axis, "labels": labels, "locs": label_locs,
                "gaps_te": gaps_te, "gaps_tm": gaps_tm, "gaps_c": gaps_complete
            }
            
            self.queue.put(("SUCCESS", results))
            
        except Exception as e:
            self.queue.put(("ERROR", str(e)))

    def check_queue(self):
        try:
            msg_type, data = self.queue.get_nowait()
            if msg_type == "SUCCESS":
                self.update_plot(data)
            elif msg_type == "ERROR":
                messagebox.showerror("Calculation Error", f"An error occurred:\n{data}")
                self.calc_btn.configure(state="normal", text="Calculate Band Structure")
        except queue.Empty:
            pass
        finally:
            self.root.after(100, self.check_queue)

    def update_plot(self, data):
        self.ax.clear()
        
        x = data["x"]
        te = data["te"]
        tm = data["tm"]
        
        # Plot Bands
        num_bands = te.shape[1]
        for i in range(num_bands):
            label_te = "TE (H_z)" if i == 0 else ""
            label_tm = "TM (E_z)" if i == 0 else ""
            self.ax.plot(x, te[:, i], 'r-', alpha=0.8, linewidth=1.5, label=label_te)
            self.ax.plot(x, tm[:, i], 'b--', alpha=0.8, linewidth=1.5, label=label_tm)
            
        # Draw Symmetry Lines
        for loc in data["locs"]:
            self.ax.axvline(x=loc, color='k', linestyle='-', linewidth=0.5)
            
        self.ax.set_xticks(data["locs"])
        self.ax.set_xticklabels(data["labels"])
        self.ax.set_xlim(x[0], x[-1])
        self.ax.set_ylim(0, np.max(te)*1.05)
        self.ax.set_ylabel("Frequency (ωa / 2πc)")
        self.ax.set_title("Photonic Band Structure")
        self.ax.legend(loc='upper right')
        
        # Highlight Gaps
        # We start with Complete gaps (Green), then maybe others if desired?
        # Let's just highlight complete gaps for clarity.
        for gap in data["gaps_c"]:
            self.ax.axhspan(gap[0], gap[1], color='green', alpha=0.2, label='Complete Gap')
            self.ax.text(x[-1]*0.05, (gap[0]+gap[1])/2, f"Gap: {gap[0]:.3f}-{gap[1]:.3f}", 
                         fontsize=9, color='green', fontweight='bold')

        self.canvas.draw()
        
        # Update Text
        txt = "Calculation Complete.\n"
        txt += f"TE Gaps: {len(data['gaps_te'])}\n"
        for g in data['gaps_te']: txt += f"  {g[0]:.3f} - {g[1]:.3f}\n"
        
        txt += f"\nTM Gaps: {len(data['gaps_tm'])}\n"
        for g in data['gaps_tm']: txt += f"  {g[0]:.3f} - {g[1]:.3f}\n"
        
        txt += f"\nComplete Gaps: {len(data['gaps_c'])}\n"
        for g in data['gaps_c']: txt += f"  {g[0]:.3f} - {g[1]:.3f}\n"
        
        self.result_text.configure(state="normal")
        self.result_text.delete(1.0, "end")
        self.result_text.insert("end", txt)
        self.result_text.configure(state="disabled")
        
        self.calc_btn.configure(state="normal", text="Calculate Band Structure")


if __name__ == "__main__":
    root = tk.Tk()
    app = PBGApp(root)
    root.mainloop()
