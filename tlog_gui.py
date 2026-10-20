"""
tlog_gui.py
===========
Interactive plot picker for PX4/ArduPilot .tlog analysis.

Run it with:
    python tlog_gui.py

Workflow:
  1. Browse to a .tlog file and click "Parse".
     Parsing runs in a background thread so the window doesn't freeze on
     large logs; progress is streamed into the console at the bottom.
  2. Once parsed, every available plot is listed as a checkbox. Plots whose
     required MAVLink messages aren't present in the log are greyed out
     automatically -- hover one to see what it's missing.
  3. Pick which drone(s) the per-drone plots apply to (defaults to all).
  4. Click "Generate Selected Plots". Each plot opens as its own tab on the
     right, with the normal matplotlib pan/zoom/save toolbar -- no more
     separate pop-up windows you have to close one by one.

Needs: pymavlink, pandas, matplotlib, numpy, and a Tk-enabled Python
(python3-tk on Debian/Ubuntu if you get a "No module named tkinter" error).
"""

import matplotlib
matplotlib.use("TkAgg")  # must happen before pyplot is imported anywhere, incl. by tlog_core

import queue
import threading
import traceback
import tkinter as tk
from pathlib import Path
from tkinter import ttk, filedialog, messagebox, scrolledtext

import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

import tlog_core


class ToolTip:
    """Small hover tooltip, used to explain why a plot checkbox is disabled."""

    def __init__(self, widget, text=""):
        self.widget = widget
        self.text = text
        self.tip = None
        widget.bind("<Enter>", self._show)
        widget.bind("<Leave>", self._hide)

    def set_text(self, text):
        self.text = text

    def _show(self, _event=None):
        if self.tip or not self.text:
            return
        x = self.widget.winfo_rootx() + 20
        y = self.widget.winfo_rooty() + self.widget.winfo_height() + 6
        self.tip = tk.Toplevel(self.widget)
        self.tip.wm_overrideredirect(True)
        self.tip.wm_geometry(f"+{x}+{y}")
        tk.Label(self.tip, text=self.text, background="#ffffe0", relief="solid",
                 borderwidth=1, font=("Segoe UI", 9), justify="left", wraplength=320).pack(ipadx=4, ipady=2)

    def _hide(self, _event=None):
        if self.tip:
            self.tip.destroy()
            self.tip = None


class TlogAnalyzerGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("PX4/ArduPilot TLOG Analyzer")
        self.root.geometry("1300x820")
        self.root.minsize(1000, 600)

        style = ttk.Style()
        if "clam" in style.theme_names():
            style.theme_use("clam")

        self.df_data = None
        self.tlog_path = tk.StringVar()
        self.output_dir = tk.StringVar(value=str(Path.cwd() / "tlog_analysis"))
        self.save_pngs = tk.BooleanVar(value=True)
        self.status_var = tk.StringVar(value="Load a .tlog file to begin.")

        self.log_queue = queue.Queue()
        self.result_queue = queue.Queue()

        self.checkbox_vars = {}      # key -> BooleanVar
        self.checkbox_widgets = {}   # key -> Checkbutton
        self.tooltips = {}           # key -> ToolTip
        self.open_figures = {}       # notebook tab id -> matplotlib Figure

        self._build_menu()
        self._build_layout()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.after(100, self._drain_queues)

    # ------------------------------------------------------------------ UI

    def _build_menu(self):
        menubar = tk.Menu(self.root)
        file_menu = tk.Menu(menubar, tearoff=0)
        file_menu.add_command(label="Open TLOG...", command=self._browse_file)
        file_menu.add_separator()
        file_menu.add_command(label="Exit", command=self._on_close)
        menubar.add_cascade(label="File", menu=file_menu)
        self.root.config(menu=menubar)

    def _build_layout(self):
        # --- top: file + parse controls ---
        top = ttk.Frame(self.root, padding=8)
        top.pack(side=tk.TOP, fill=tk.X)

        ttk.Label(top, text="TLOG file:").pack(side=tk.LEFT)
        ttk.Entry(top, textvariable=self.tlog_path, width=60).pack(side=tk.LEFT, padx=6)
        ttk.Button(top, text="Browse...", command=self._browse_file).pack(side=tk.LEFT)
        self.parse_btn = ttk.Button(top, text="Parse", command=self._start_parse)
        self.parse_btn.pack(side=tk.LEFT, padx=(10, 0))

        self.progress = ttk.Progressbar(top, mode="indeterminate", length=140)
        self.progress.pack(side=tk.LEFT, padx=10)

        ttk.Label(top, textvariable=self.status_var).pack(side=tk.LEFT, padx=6)

        # --- middle: paned window (controls | results) ---
        paned = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        paned.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=8, pady=(0, 8))

        controls = self._build_controls_panel(paned)
        paned.add(controls, weight=1)

        results = self._build_results_panel(paned)
        paned.add(results, weight=3)

        # --- bottom: log console ---
        log_frame = ttk.LabelFrame(self.root, text="Console", padding=4)
        log_frame.pack(side=tk.BOTTOM, fill=tk.X, padx=8, pady=(0, 8))
        self.log_text = scrolledtext.ScrolledText(log_frame, height=7, state="disabled", wrap="word",
                                                    font=("Consolas", 9))
        self.log_text.pack(fill=tk.BOTH, expand=True)

    def _build_controls_panel(self, parent):
        outer = ttk.Frame(parent)

        # Summary tree
        summary_frame = ttk.LabelFrame(outer, text="Loaded Drones", padding=4)
        summary_frame.pack(fill=tk.X, padx=4, pady=4)
        self.summary_tree = ttk.Treeview(summary_frame, columns=("count",), show="tree headings", height=6)
        self.summary_tree.heading("#0", text="Drone / Message")
        self.summary_tree.heading("count", text="Count")
        self.summary_tree.column("count", width=70, anchor="e")
        self.summary_tree.pack(fill=tk.X)

        # Drone selector (for per-drone plots)
        drone_frame = ttk.LabelFrame(outer, text="Apply per-drone plots to", padding=4)
        drone_frame.pack(fill=tk.X, padx=4, pady=4)
        self.drone_listbox = tk.Listbox(drone_frame, selectmode=tk.EXTENDED, height=4, exportselection=False)
        self.drone_listbox.pack(fill=tk.X, side=tk.LEFT, expand=True)
        drone_btns = ttk.Frame(drone_frame)
        drone_btns.pack(side=tk.LEFT, padx=4)
        ttk.Button(drone_btns, text="All", width=6, command=self._select_all_drones).pack(pady=2)
        ttk.Button(drone_btns, text="None", width=6, command=lambda: self.drone_listbox.selection_clear(0, tk.END)).pack(pady=2)
        ttk.Label(drone_frame, text="(none selected = all drones)", foreground="#666").pack(side=tk.LEFT, padx=6)

        # Scrollable checkbox area
        plots_frame = ttk.LabelFrame(outer, text="Plots to generate", padding=4)
        plots_frame.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

        canvas = tk.Canvas(plots_frame, highlightthickness=0)
        scrollbar = ttk.Scrollbar(plots_frame, orient="vertical", command=canvas.yview)
        self.checkbox_container = ttk.Frame(canvas)
        self.checkbox_container.bind(
            "<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        canvas.create_window((0, 0), window=self.checkbox_container, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        self._populate_plot_checkboxes()

        # Options
        opts_frame = ttk.LabelFrame(outer, text="Output", padding=4)
        opts_frame.pack(fill=tk.X, padx=4, pady=4)
        ttk.Checkbutton(opts_frame, text="Save PNGs / CSVs to disk", variable=self.save_pngs).pack(anchor="w")
        dir_row = ttk.Frame(opts_frame)
        dir_row.pack(fill=tk.X, pady=(4, 0))
        ttk.Entry(dir_row, textvariable=self.output_dir).pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(dir_row, text="...", width=3, command=self._browse_output_dir).pack(side=tk.LEFT, padx=4)

        # Action buttons
        action_frame = ttk.Frame(outer)
        action_frame.pack(fill=tk.X, padx=4, pady=8)
        self.select_all_btn = ttk.Button(action_frame, text="Select All", command=lambda: self._set_all_checks(True))
        self.select_all_btn.pack(side=tk.LEFT)
        self.select_none_btn = ttk.Button(action_frame, text="Select None", command=lambda: self._set_all_checks(False))
        self.select_none_btn.pack(side=tk.LEFT, padx=4)
        self.export_csv_btn = ttk.Button(action_frame, text="Export CSV", command=self._export_csv, state="disabled")
        self.export_csv_btn.pack(side=tk.LEFT, padx=4)

        self.generate_btn = ttk.Button(outer, text="Generate Selected Plots", command=self._generate_selected, state="disabled")
        self.generate_btn.pack(fill=tk.X, padx=4, pady=(0, 4))

        return outer

    def _populate_plot_checkboxes(self):
        sections = [
            ("Comparison plots (all drones)", "comparison"),
            ("Per-drone plots", "per_drone"),
            ("Reports", "report"),
        ]
        for title, category in sections:
            ttk.Label(self.checkbox_container, text=title, font=("Segoe UI", 9, "bold")).pack(anchor="w", pady=(6, 0))
            for item in tlog_core.PLOT_REGISTRY:
                if item["category"] != category:
                    continue
                var = tk.BooleanVar(value=False)
                cb = ttk.Checkbutton(self.checkbox_container, text=item["label"], variable=var, state="disabled")
                cb.pack(anchor="w", padx=12)
                self.checkbox_vars[item["key"]] = var
                self.checkbox_widgets[item["key"]] = cb
                self.tooltips[item["key"]] = ToolTip(cb, self._requirement_text(item))

    @staticmethod
    def _requirement_text(item):
        if "requires" in item:
            alternatives = [" + ".join(sorted(req_set)) for req_set in item["requires"]]
            return "Needs one of:\n  " + "\n  OR  ".join(alternatives)
        if "required_all" in item:
            return "Needs ALL of: " + ", ".join(sorted(item["required_all"]))
        return "Needs ANY of: " + ", ".join(sorted(item.get("required_any", [])))

    def _build_results_panel(self, parent):
        outer = ttk.Frame(parent)

        toolbar = ttk.Frame(outer)
        toolbar.pack(side=tk.TOP, fill=tk.X, pady=(0, 4))
        ttk.Button(toolbar, text="Save Current Figure As...", command=self._save_current_figure).pack(side=tk.LEFT)
        ttk.Button(toolbar, text="Close Current Tab", command=self._close_current_tab).pack(side=tk.LEFT, padx=4)
        ttk.Button(toolbar, text="Close All Tabs", command=self._close_all_tabs).pack(side=tk.LEFT)

        self.notebook = ttk.Notebook(outer)
        self.notebook.pack(fill=tk.BOTH, expand=True)

        placeholder = ttk.Frame(self.notebook)
        ttk.Label(placeholder, text="Generated plots will appear here as tabs.",
                  foreground="#666", padding=20).pack()
        self.notebook.add(placeholder, text="Welcome")

        return outer

    # ------------------------------------------------------------- actions

    def _browse_file(self):
        path = filedialog.askopenfilename(
            title="Select a MAVLink telemetry log",
            filetypes=[("Telemetry logs", "*.tlog *.bin *.log"), ("All files", "*.*")],
        )
        if path:
            self.tlog_path.set(path)

    def _browse_output_dir(self):
        path = filedialog.askdirectory(title="Select output folder")
        if path:
            self.output_dir.set(path)

    def _select_all_drones(self):
        self.drone_listbox.selection_set(0, tk.END)

    def _selected_sys_ids(self):
        sel = [self.drone_listbox.get(i) for i in self.drone_listbox.curselection()]
        if not sel:
            return None  # None => "all drones", handled downstream
        return [int(s.split()[-1]) for s in sel]

    def _set_all_checks(self, value):
        for key, cb in self.checkbox_widgets.items():
            if str(cb["state"]) != "disabled":
                self.checkbox_vars[key].set(value)

    # --------------------------------------------------------------- parse

    def _start_parse(self):
        path = self.tlog_path.get().strip()
        if not path:
            messagebox.showwarning("No file selected", "Choose a .tlog file first.")
            return

        self.parse_btn.config(state="disabled")
        self.generate_btn.config(state="disabled")
        self.export_csv_btn.config(state="disabled")
        self.progress.start(12)
        self.status_var.set("Parsing...")
        self.summary_tree.delete(*self.summary_tree.get_children())
        self._log(f"--- Parsing {path} ---")

        thread = threading.Thread(target=self._parse_worker, args=(path,), daemon=True)
        thread.start()

    def _parse_worker(self, path):
        try:
            drone_data = tlog_core.parse_tlog_multi_drone(
                path, log=self._log_threadsafe, progress_callback=self._progress_threadsafe
            )
            df_data = tlog_core.convert_to_dataframes(drone_data)
            self.result_queue.put(("parsed", df_data))
        except Exception as e:  # noqa: BLE001 - surface any parse failure to the GUI
            self.result_queue.put(("error", f"{e}\n{traceback.format_exc()}"))

    def _log_threadsafe(self, message):
        self.log_queue.put(message)

    def _progress_threadsafe(self, count):
        self.log_queue.put(f"Processed {count} messages...")

    def _drain_queues(self):
        # Console log lines
        try:
            while True:
                msg = self.log_queue.get_nowait()
                self._log(msg)
        except queue.Empty:
            pass

        # One-shot results (parse done / error)
        try:
            while True:
                kind, payload = self.result_queue.get_nowait()
                if kind == "parsed":
                    self._on_parsed(payload)
                elif kind == "error":
                    self._on_parse_error(payload)
        except queue.Empty:
            pass

        self.root.after(100, self._drain_queues)

    def _on_parsed(self, df_data):
        self.df_data = df_data
        self.progress.stop()
        self.parse_btn.config(state="normal")
        self.generate_btn.config(state="normal")
        self.export_csv_btn.config(state="normal")

        n_drones = len(df_data)
        self.status_var.set(f"Parsed \u2713  ({n_drones} drone{'s' if n_drones != 1 else ''})")
        self._log(f"--- Parse complete: {n_drones} drone(s) ---")

        self.drone_listbox.delete(0, tk.END)
        for sys_id, data in df_data.items():
            node = self.summary_tree.insert("", "end", text=f"Drone {sys_id}", open=True)
            for msg_type, df in sorted(data.items()):
                self.summary_tree.insert(node, "end", text=msg_type, values=(len(df),))
            self.drone_listbox.insert(tk.END, f"Drone {sys_id}")
        self._select_all_drones()

        self._refresh_checkbox_availability()

    def _on_parse_error(self, error_text):
        self.progress.stop()
        self.parse_btn.config(state="normal")
        self.status_var.set("Parse failed.")
        self._log(f"\u26a0\ufe0f Parse error:\n{error_text}")
        messagebox.showerror("Failed to parse log", error_text.splitlines()[0])

    def _refresh_checkbox_availability(self):
        for item in tlog_core.PLOT_REGISTRY:
            key = item["key"]
            cb = self.checkbox_widgets[key]
            available = tlog_core.registry_item_available(item, self.df_data)
            if available:
                cb.config(state="normal")
                self.tooltips[key].set_text(self._requirement_text(item) + "  (available)")
            else:
                cb.config(state="disabled")
                self.checkbox_vars[key].set(False)
                self.tooltips[key].set_text(self._requirement_text(item) + "  -- not found in this log")

    # ------------------------------------------------------------ generate

    def _generate_selected(self):
        if self.df_data is None:
            return
        selected_keys = [k for k, v in self.checkbox_vars.items() if v.get()]
        if not selected_keys:
            messagebox.showinfo("Nothing selected", "Check at least one plot to generate.")
            return

        out_dir = self.output_dir.get().strip() if self.save_pngs.get() else None
        sys_ids = self._selected_sys_ids()

        self.generate_btn.config(state="disabled")
        self.status_var.set("Generating...")
        self.root.update_idletasks()

        registry_by_key = {item["key"]: item for item in tlog_core.PLOT_REGISTRY}
        generated = 0
        for key in selected_keys:
            item = registry_by_key[key]
            try:
                if item["category"] == "comparison":
                    figs = item["func"](self.df_data, output_dir=out_dir, log=self._log)
                    for title, fig in figs:
                        self._add_figure_tab(title, fig)
                        generated += 1
                elif item["category"] == "per_drone":
                    figs = item["func"](self.df_data, sys_ids=sys_ids, output_dir=out_dir, log=self._log)
                    for title, fig in figs:
                        self._add_figure_tab(title, fig)
                        generated += 1
                elif item["category"] == "report":
                    stats, source, series = item["func"](self.df_data, sys_ids=sys_ids, output_dir=out_dir, log=self._log)
                    text = tlog_core.format_xtrack_report(stats, source)
                    self._add_text_tab(item["label"], text)
                    generated += 1
            except Exception as e:  # noqa: BLE001
                self._log(f"\u26a0\ufe0f '{item['label']}' failed: {e}")
                self._log(traceback.format_exc())
            self.root.update_idletasks()

        self.status_var.set(f"Generated {generated} plot(s).")
        self._log(f"--- Done: {generated} plot(s) generated ---")
        self.generate_btn.config(state="normal")

    def _add_figure_tab(self, title, fig):
        tab = ttk.Frame(self.notebook)
        canvas = FigureCanvasTkAgg(fig, master=tab)
        canvas.draw()
        toolbar = NavigationToolbar2Tk(canvas, tab, pack_toolbar=False)
        toolbar.update()
        toolbar.pack(side=tk.BOTTOM, fill=tk.X)
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        self.notebook.add(tab, text=title[:30])
        self.notebook.select(tab)
        self.open_figures[str(tab)] = fig

    def _add_text_tab(self, title, text):
        tab = ttk.Frame(self.notebook)
        widget = scrolledtext.ScrolledText(tab, wrap="word", font=("Consolas", 10))
        widget.insert("1.0", text)
        widget.config(state="disabled")
        widget.pack(fill=tk.BOTH, expand=True)
        self.notebook.add(tab, text=title[:30])
        self.notebook.select(tab)

    def _save_current_figure(self):
        tab = self.notebook.select()
        fig = self.open_figures.get(tab)
        if fig is None:
            messagebox.showinfo("No figure", "The current tab isn't a plot.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".png",
                                             filetypes=[("PNG", "*.png"), ("PDF", "*.pdf"), ("SVG", "*.svg")])
        if path:
            fig.savefig(path, dpi=300, bbox_inches="tight")
            self._log(f"Saved: {path}")

    def _close_current_tab(self):
        tab = self.notebook.select()
        if not tab:
            return
        fig = self.open_figures.pop(tab, None)
        if fig is not None:
            plt.close(fig)
        self.notebook.forget(tab)

    def _close_all_tabs(self):
        for tab_id, fig in list(self.open_figures.items()):
            plt.close(fig)
        self.open_figures.clear()
        for tab in self.notebook.tabs():
            self.notebook.forget(tab)

    def _export_csv(self):
        if self.df_data is None:
            return
        out_dir = self.output_dir.get().strip() or "tlog_analysis"
        sys_ids = self._selected_sys_ids()
        try:
            paths = tlog_core.export_to_csv(self.df_data, out_dir, sys_ids=sys_ids, log=self._log)
            self.status_var.set(f"Exported {len(paths)} CSV file(s).")
        except Exception as e:  # noqa: BLE001
            self._log(f"\u26a0\ufe0f CSV export failed: {e}")
            messagebox.showerror("Export failed", str(e))

    # ------------------------------------------------------------- logging

    def _log(self, message):
        self.log_text.config(state="normal")
        self.log_text.insert(tk.END, str(message) + "\n")
        self.log_text.see(tk.END)
        self.log_text.config(state="disabled")

    def _on_close(self):
        plt.close("all")
        self.root.destroy()


def main():
    root = tk.Tk()
    TlogAnalyzerGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
