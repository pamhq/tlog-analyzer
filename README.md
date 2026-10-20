# PX4/ArduPilot TLOG Analyzer

Refactored from your original single-file script into two files, plus a GUI
plot picker so you never have to comment/uncomment function calls again.

## Files

- **`tlog_core.py`** — all the actual logic: parsing the `.tlog`, converting
  to DataFrames, and every plot/analysis function. No GUI code here, so you
  can still run it headless (see below) or import it into a notebook.
- **`tlog_gui.py`** — the interactive picker. Run this one.

## Run it

```bash
pip install pymavlink pandas matplotlib numpy
python tlog_gui.py
```

If you're on Linux and get `ModuleNotFoundError: No module named 'tkinter'`,
install it via your package manager, e.g. `sudo apt install python3-tk`.

## How the GUI works

1. **Browse** to your `.tlog` and click **Parse**. This runs in the
   background so the window stays responsive on big logs — watch progress in
   the console at the bottom.
2. Once parsed, you'll see every drone's message types and counts on the
   left, and a checkbox for every available plot. **Plots are automatically
   greyed out if the log doesn't contain the MAVLink messages they need** —
   hover a disabled checkbox to see what's missing, instead of it silently
   failing or crashing like before.
3. Pick which drone(s) the per-drone plots should apply to (defaults to all
   if none are selected).
4. Click **Generate Selected Plots**. Each one opens as a tab on the right
   with the normal matplotlib pan/zoom/save toolbar, instead of a blocking
   pop-up window you have to close before the script continues.
5. **Export CSV** dumps one CSV per message type per selected drone, same as
   your original `export_to_csv`.

Checking "Save PNGs / CSVs to disk" also writes files to the output folder,
same layout as before (`tlog_analysis/drone_<id>/...`).

## What changed vs. the original script

- Every plot function now **returns** `(title, Figure)` pairs instead of
  calling `plt.show()`/`plt.close()` itself — that's what makes embedding
  them in tabs (or reusing them anywhere else) possible.
- **`PLOT_REGISTRY`** at the bottom of `tlog_core.py` is a single list
  describing every plot (label, required message types, whole-fleet vs.
  per-drone). Add a new plot function and one entry here, and it
  automatically shows up in the GUI with correct enable/disable behavior —
  no GUI code to touch.
- A few real bugs from the original got fixed along the way:
  - `plot_amsl` never actually saved its PNG — it does now.
  - `plot_attitude_vs_setpoint` would crash (`KeyError`) if
    `ATTITUDE_TARGET` had no quaternion field; it now skips that drone with
    a log message instead.
  - `plot_position_3d` called `plt.show()` *before* `plt.savefig()`, so the
    saved PNG could come out blank after you closed the window; save now
    happens first.
  - `BAD_DATA` MAVLink messages (corrupt packets) are now skipped during
    parsing instead of being stored as if they were real telemetry.
  - **`xtrack_error` / track offset**: PX4 multicopter SITL logs usually
    don't stream `NAV_CONTROLLER_OUTPUT` at all (it's an ArduPilot/L1
    fixed-wing-controller field), which is why it never showed up in the CSV
    export. The report now automatically falls back to computing the same
    quantity geometrically from `LOCAL_POSITION_NED` vs
    `POSITION_TARGET_LOCAL_NED` (perpendicular distance from actual position
    to the active setpoint segment) whenever the message — or its
    `xtrack_error` field — isn't present. Either way, ticking that report and
    generating it now writes `drone_<id>/csv/xtrack_error.csv` with the full
    per-sample time series, not just the summary stats, so you can compute
    your own mean/std or plot it yourself.

## Headless / scripted use

`tlog_core.py` still works standalone with no GUI, e.g. for CI or batch
processing:

```bash
python tlog_core.py path/to/file.tlog
```

This parses the log, runs every plot in `PLOT_REGISTRY` that the log
supports, saves them all to `tlog_analysis/`, and exports CSVs — the
equivalent of what your original `__main__` block did, but without needing
to hand-edit which functions are commented out.

You can also call individual functions directly from your own script:

```python
import tlog_core as tc

drone_data = tc.parse_tlog_multi_drone("flight.tlog")
df_data = tc.convert_to_dataframes(drone_data)

figs = tc.plot_altitude_comparison(df_data, output_dir="out")
```
