"""
tlog_core.py
============
Core parsing and plotting logic for PX4/ArduPilot MAVLink telemetry
(.tlog) analysis. Used from SITL tests or real flight logs.

This module is intentionally GUI-agnostic:
  * Every plot function returns a list of ``(title, matplotlib.figure.Figure)``
    tuples instead of calling ``plt.show()`` itself. That means the SAME
    function can be used to (a) save PNGs from a script, or (b) be embedded
    live inside the tlog_gui.py plot picker.
  * All "print" style progress/status messages go through a ``log`` callback
    (defaults to ``print``) so a GUI can redirect them into its own console
    widget instead of stdout.

PLOT_REGISTRY at the bottom describes every available plot: its label, which
MAVLink message types it needs, and whether it's a whole-fleet "comparison"
plot or a "per_drone" plot. The GUI uses this to build its checkbox list and
to automatically grey out plots the loaded log can't support.

Can still be run directly for a no-GUI batch export (see ``__main__``).
"""

from pymavlink import mavutil
import pandas as pd
import matplotlib.pyplot as plt
from collections import defaultdict
from pathlib import Path
import numpy as np

RAD2DEG = 57.2958


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

def parse_tlog_multi_drone(tlog_file, log=print, progress_every=5000, progress_callback=None):
    """
    Read a TLOG file and separate messages by MAVLink System ID.

    progress_callback(message_count), if given, is called every
    `progress_every` messages instead of logging text -- handy for a GUI
    progress bar. Otherwise a text line is sent to `log`.
    """
    if not Path(tlog_file).exists():
        raise FileNotFoundError(f"Log file not found: {tlog_file}")

    log(f"Reading {tlog_file}...")
    mlog = mavutil.mavlink_connection(tlog_file)

    drone_data = defaultdict(lambda: defaultdict(list))

    message_count = 0
    while True:
        msg = mlog.recv_match(blocking=False)
        if msg is None:
            break

        message_count += 1
        if message_count % progress_every == 0:
            if progress_callback:
                progress_callback(message_count)
            else:
                log(f"Processed {message_count} messages...")

        sys_id = msg.get_srcSystem()
        msg_type = msg.get_type()

        if msg_type == "BAD_DATA":
            continue

        msg_dict = msg.to_dict()
        msg_dict["timestamp"] = getattr(msg, "_timestamp", 0)

        drone_data[sys_id][msg_type].append(msg_dict)

    log(f"Total messages: {message_count}")
    log(f"Found {len(drone_data)} drones: {list(drone_data.keys())}")

    return drone_data


def convert_to_dataframes(drone_data):
    """Convert the raw per-drone message lists into one DataFrame per message type."""
    df_data = {}
    for sys_id, messages in drone_data.items():
        df_data[sys_id] = {}
        for msg_type, msg_list in messages.items():
            if len(msg_list) > 0:
                df_data[sys_id][msg_type] = pd.DataFrame(msg_list)
    return df_data


def available_message_types(df_data, sys_id=None):
    """Union of message types present -- for one drone, or across all drones if sys_id is None."""
    types = set()
    ids = [sys_id] if sys_id is not None else list(df_data.keys())
    for sid in ids:
        if sid in df_data:
            types |= set(df_data[sid].keys())
    return types


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _save(fig, path, log=print):
    try:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=300, bbox_inches="tight")
        log(f"Saved: {path}")
    except Exception as e:
        log(f"\u26a0\ufe0f Could not save {path}: {e}")


def _rel_time(df):
    return df["timestamp"] - df["timestamp"].iloc[0]


# ---------------------------------------------------------------------------
# Comparison plots (all drones on one figure)
# ---------------------------------------------------------------------------

def plot_position_3d(df_data, output_dir=None, log=print):
    """3D flight path for every drone that has GLOBAL_POSITION_INT."""
    fig = plt.figure(figsize=(15, 10))
    ax = fig.add_subplot(111, projection="3d")
    colors = ["b", "r", "g", "c", "m", "y", "k"]

    plotted = False
    for idx, (sys_id, data) in enumerate(df_data.items()):
        if "GLOBAL_POSITION_INT" not in data:
            continue
        df = data["GLOBAL_POSITION_INT"]
        lat = df["lat"] / 1e7
        lon = df["lon"] / 1e7
        alt = df["relative_alt"] / 1000
        ax.plot(lon, lat, alt, label=f"Drone {sys_id}", color=colors[idx % len(colors)],
                linewidth=2, marker="o", markersize=1)
        plotted = True

    if not plotted:
        plt.close(fig)
        log("plot_position_3d: no drone has GLOBAL_POSITION_INT data.")
        return []

    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_zlabel("Altitude (m)")
    ax.set_title("Flight Paths - All Drones")
    ax.legend()

    if output_dir:
        _save(fig, Path(output_dir) / "3d_paths.png", log)
    return [("All Drones - 3D Flight Path", fig)]


def plot_altitude_comparison(df_data, output_dir=None, log=print):
    """Relative altitude vs time, all drones overlaid."""
    fig = plt.figure(figsize=(15, 6))
    plotted = False
    for sys_id, data in df_data.items():
        if "GLOBAL_POSITION_INT" not in data:
            continue
        df = data["GLOBAL_POSITION_INT"]
        plt.plot(_rel_time(df), df["relative_alt"] / 1000, label=f"Drone {sys_id}", linewidth=2)
        plotted = True

    if not plotted:
        plt.close(fig)
        log("plot_altitude_comparison: no drone has GLOBAL_POSITION_INT data.")
        return []

    plt.xlabel("Time (seconds)")
    plt.ylabel("Altitude (m)")
    plt.title("Altitude Comparison")
    plt.legend()
    plt.grid(True, alpha=0.3)

    if output_dir:
        _save(fig, Path(output_dir) / "altitude_comparison.png", log)
    return [("Altitude Comparison (all drones)", fig)]


def plot_amsl(df_data, output_dir=None, log=print):
    """AMSL altitude vs time, all drones overlaid."""
    fig = plt.figure(figsize=(15, 6))
    plotted = False
    for sys_id, data in df_data.items():
        if "ALTITUDE" not in data:
            continue
        df = data["ALTITUDE"]
        plt.plot(_rel_time(df), df["altitude_amsl"], label=f"Drone {sys_id}", linewidth=2)
        plotted = True

    if not plotted:
        plt.close(fig)
        log("plot_amsl: no drone has ALTITUDE data.")
        return []

    plt.xlabel("Time (seconds)")
    plt.ylabel("Altitude (AMSL) (m)")
    plt.title("Altitude (AMSL) Comparison")
    plt.legend()
    plt.grid(True, alpha=0.3)

    if output_dir:
        _save(fig, Path(output_dir) / "amsl_comparison.png", log)
    return [("AMSL Altitude Comparison (all drones)", fig)]


def plot_airspeed_comparison(df_data, output_dir=None, log=print):
    """Airspeed vs time, all drones overlaid."""
    fig = plt.figure(figsize=(15, 6))
    plotted = False
    for sys_id, data in df_data.items():
        if "VFR_HUD" not in data:
            continue
        df = data["VFR_HUD"]
        plt.plot(_rel_time(df), df["airspeed"], label=f"Drone {sys_id}", linewidth=2)
        plotted = True

    if not plotted:
        plt.close(fig)
        log("plot_airspeed_comparison: no drone has VFR_HUD data.")
        return []

    plt.xlabel("Time (seconds)")
    plt.ylabel("Airspeed (m/s)")
    plt.title("Airspeed Comparison")
    plt.legend()
    plt.grid(True, alpha=0.3)

    if output_dir:
        _save(fig, Path(output_dir) / "airspeed_comparison.png", log)
    return [("Airspeed Comparison (all drones)", fig)]


def plot_vibration_z_comparison(df_data, output_dir=None, log=print):
    """Z-axis vibration vs time, all drones overlaid."""
    fig = plt.figure(figsize=(15, 6))
    plotted = False
    for sys_id, data in df_data.items():
        if "VIBRATION" not in data:
            continue
        df = data["VIBRATION"]
        plt.plot(_rel_time(df), df["vibration_z"], label=f"Drone {sys_id}", linewidth=2)
        plotted = True

    if not plotted:
        plt.close(fig)
        log("plot_vibration_z_comparison: no drone has VIBRATION data.")
        return []

    plt.xlabel("Time (seconds)")
    plt.ylabel("Vibration")
    plt.title("Vibration Comparison")
    plt.legend()
    plt.grid(True, alpha=0.3)

    if output_dir:
        _save(fig, Path(output_dir) / "vibration_comparison.png", log)
    return [("Vibration Z Comparison (all drones)", fig)]


# ---------------------------------------------------------------------------
# Per-drone plots
# ---------------------------------------------------------------------------

def _resolve_sys_ids(df_data, sys_ids):
    if sys_ids:
        return [s for s in sys_ids if s in df_data]
    return list(df_data.keys())


def plot_individual_drone(df_data, sys_ids=None, output_dir=None, log=print):
    """
    Comprehensive per-drone overview: altitude+speed, 2D ground track,
    battery voltage, attitude. Each section is its own figure and is only
    produced if the relevant message type is present.
    """
    figures = []
    for sys_id in _resolve_sys_ids(df_data, sys_ids):
        data = df_data[sys_id]
        drone_dir = Path(output_dir) / f"drone_{sys_id}" if output_dir else None

        # 1. Altitude + ground speed
        if "GLOBAL_POSITION_INT" in data:
            df = data["GLOBAL_POSITION_INT"]
            fig, axes = plt.subplots(2, 1, figsize=(15, 10))
            time = _rel_time(df)

            axes[0].plot(time, df["relative_alt"] / 1000, "b-", linewidth=2)
            axes[0].set_ylabel("Altitude (m)", fontsize=12)
            axes[0].set_title(f"Drone {sys_id} - Altitude", fontsize=14)
            axes[0].grid(True, alpha=0.3)

            vx, vy, vz = df["vx"] / 100, df["vy"] / 100, df["vz"] / 100
            speed = (vx ** 2 + vy ** 2 + vz ** 2) ** 0.5
            axes[1].plot(time, speed, "r-", linewidth=2)
            axes[1].set_xlabel("Time (s)", fontsize=12)
            axes[1].set_ylabel("Speed (m/s)", fontsize=12)
            axes[1].set_title(f"Drone {sys_id} - Ground Speed", fontsize=14)
            axes[1].grid(True, alpha=0.3)

            fig.tight_layout()
            if drone_dir:
                _save(fig, drone_dir / "altitude_speed.png", log)
            figures.append((f"Drone {sys_id} - Altitude & Speed", fig))

        # 2. 2D ground track
        if "GLOBAL_POSITION_INT" in data:
            df = data["GLOBAL_POSITION_INT"]
            fig = plt.figure(figsize=(10, 10))
            lat, lon = df["lat"] / 1e7, df["lon"] / 1e7
            plt.plot(lon, lat, "b-", linewidth=2, label="Path")
            plt.plot(lon.iloc[0], lat.iloc[0], "go", markersize=15, label="Start")
            plt.plot(lon.iloc[-1], lat.iloc[-1], "ro", markersize=15, label="End")
            plt.xlabel("Longitude", fontsize=12)
            plt.ylabel("Latitude", fontsize=12)
            plt.title(f"Drone {sys_id} - 2D Path", fontsize=14)
            plt.legend(fontsize=10)
            plt.grid(True, alpha=0.3)
            plt.axis("equal")
            if drone_dir:
                _save(fig, drone_dir / "path_2d.png", log)
            figures.append((f"Drone {sys_id} - 2D Ground Track", fig))

        # 3. Battery voltage
        if "BATTERY_STATUS" in data:
            df = data["BATTERY_STATUS"]
            fig = plt.figure(figsize=(15, 6))
            time = _rel_time(df)
            voltage = df["voltages"].apply(lambda x: x[0] if isinstance(x, list) and len(x) > 0 else 0) / 1000
            plt.plot(time, voltage, "g-", linewidth=2)
            plt.ylabel("Voltage (V)", fontsize=12)
            plt.xlabel("Time (s)", fontsize=12)
            plt.title(f"Drone {sys_id} - Battery Voltage", fontsize=14)
            plt.grid(True, alpha=0.3)
            if drone_dir:
                _save(fig, drone_dir / "battery.png", log)
            figures.append((f"Drone {sys_id} - Battery Voltage", fig))

        # 4. Attitude
        if "ATTITUDE" in data:
            df = data["ATTITUDE"]
            fig, axes = plt.subplots(3, 1, figsize=(15, 10))
            time = _rel_time(df)

            axes[0].plot(time, df["roll"] * RAD2DEG, "b-", linewidth=2)
            axes[0].set_ylabel("Roll (deg)", fontsize=12)
            axes[0].grid(True, alpha=0.3)

            axes[1].plot(time, df["pitch"] * RAD2DEG, "r-", linewidth=2)
            axes[1].set_ylabel("Pitch (deg)", fontsize=12)
            axes[1].grid(True, alpha=0.3)

            axes[2].plot(time, df["yaw"] * RAD2DEG, "g-", linewidth=2)
            axes[2].set_xlabel("Time (s)", fontsize=12)
            axes[2].set_ylabel("Yaw (deg)", fontsize=12)
            axes[2].grid(True, alpha=0.3)

            fig.suptitle(f"Drone {sys_id} - Attitude", fontsize=14)
            fig.tight_layout()
            if drone_dir:
                _save(fig, drone_dir / "attitude.png", log)
            figures.append((f"Drone {sys_id} - Attitude", fig))

        if not any(t.startswith(f"Drone {sys_id}") for t, _ in figures):
            log(f"Drone {sys_id}: none of GLOBAL_POSITION_INT/BATTERY_STATUS/ATTITUDE found, nothing to plot.")

    return figures


def plot_local_position_tracking(df_data, sys_ids=None, output_dir=None, log=print):
    """
    Compare LOCAL_POSITION_NED (actual) with POSITION_TARGET_LOCAL_NED
    (setpoint) in a single 3D plot per drone.
    Only keeps real in-flight points (z >= 0 for actual, z > 0 for setpoint).
    """
    figures = []
    for sys_id in _resolve_sys_ids(df_data, sys_ids):
        data = df_data[sys_id]
        if "LOCAL_POSITION_NED" not in data or "POSITION_TARGET_LOCAL_NED" not in data:
            log(f"Drone {sys_id}: needs both LOCAL_POSITION_NED and POSITION_TARGET_LOCAL_NED, skipping.")
            continue

        df_act = data["LOCAL_POSITION_NED"].copy()
        time_act = _rel_time(df_act)
        x_act, y_act, z_act = df_act["x"], df_act["y"], -df_act["z"]

        valid_mask = z_act >= 0
        if not valid_mask.any():
            log(f"Drone {sys_id}: no point with z >= 0 found.")
            continue
        start = valid_mask.idxmax()
        time_act, x_act, y_act, z_act = (s.iloc[start:] for s in (time_act, x_act, y_act, z_act))

        df_sp = data["POSITION_TARGET_LOCAL_NED"].copy()
        time_sp = _rel_time(df_sp)
        x_sp, y_sp, z_sp = df_sp["x"], df_sp["y"], -df_sp["z"]

        positive_mask = z_sp > 0
        if not positive_mask.any():
            log(f"Drone {sys_id}: no setpoint with z > 0 found (likely still on ground).")
            continue
        start_sp = positive_mask.idxmax()
        time_sp, x_sp, y_sp, z_sp = (s.iloc[start_sp:] for s in (time_sp, x_sp, y_sp, z_sp))

        change_mask = z_sp != z_sp.shift()
        time_sp, x_sp, y_sp, z_sp = time_sp[change_mask], x_sp[change_mask], y_sp[change_mask], z_sp[change_mask]

        fig = plt.figure(figsize=(15, 10))
        ax = fig.add_subplot(111, projection="3d")
        ax.plot(x_act, y_act, z_act, label=f"Drone {sys_id} - Actual", color="b", linewidth=1.0, alpha=0.85)
        ax.plot(x_sp, y_sp, z_sp, label=f"Drone {sys_id} - Desired", color="r", linestyle="--", linewidth=1, alpha=0.7)
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.set_zlabel("Z (m)")
        ax.set_title(f"Drone {sys_id} - Local Position Tracking (Actual vs Desired)")
        ax.legend()
        ax.grid(True, alpha=0.3)

        if output_dir:
            _save(fig, Path(output_dir) / f"drone_{sys_id}_local_tracking.png", log)
        figures.append((f"Drone {sys_id} - Local Position Tracking", fig))

    return figures


def plot_attitude_vs_setpoint(df_data, sys_ids=None, output_dir=None, log=print):
    """Compare actual roll/pitch/yaw with the ATTITUDE_TARGET quaternion setpoint."""

    def quat_to_euler(q):
        if isinstance(q, (list, tuple, np.ndarray)) and len(q) >= 4:
            w, x, y, z = q[0], q[1], q[2], q[3]
            roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
            pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))
            yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
            return roll * RAD2DEG, pitch * RAD2DEG, yaw * RAD2DEG
        return np.nan, np.nan, np.nan

    figures = []
    for sys_id in _resolve_sys_ids(df_data, sys_ids):
        data = df_data[sys_id]
        if "ATTITUDE" not in data or "ATTITUDE_TARGET" not in data:
            log(f"Drone {sys_id}: needs both ATTITUDE and ATTITUDE_TARGET, skipping.")
            continue

        df_att = data["ATTITUDE"].copy()
        df_target = data["ATTITUDE_TARGET"].copy()

        if "q" not in df_target.columns:
            log(f"Drone {sys_id}: ATTITUDE_TARGET has no quaternion field 'q', can't derive setpoint angles, skipping.")
            continue

        df_att["time"] = _rel_time(df_att)
        df_target["time"] = _rel_time(df_target)

        df_att["roll_deg"] = df_att["roll"] * RAD2DEG
        df_att["pitch_deg"] = df_att["pitch"] * RAD2DEG
        df_att["yaw_deg"] = df_att["yaw"] * RAD2DEG

        euler = df_target["q"].apply(quat_to_euler)
        df_target["roll_sp"] = euler.apply(lambda x: x[0])
        df_target["pitch_sp"] = euler.apply(lambda x: x[1])
        df_target["yaw_sp"] = euler.apply(lambda x: x[2])

        fig, axes = plt.subplots(3, 1, figsize=(15, 10))

        axes[0].plot(df_att["time"], df_att["roll_deg"], "b-", label="Actual")
        axes[0].plot(df_target["time"], df_target["roll_sp"], "r--", label="Setpoint")
        axes[0].set_ylabel("Roll (\u00b0)")
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        axes[1].plot(df_att["time"], df_att["pitch_deg"], "b-", label="Actual")
        axes[1].plot(df_target["time"], df_target["pitch_sp"], "r--", label="Setpoint")
        axes[1].set_ylabel("Pitch (\u00b0)")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        axes[2].plot(df_att["time"], df_att["yaw_deg"], "b-", label="Actual")
        axes[2].plot(df_target["time"], df_target["yaw_sp"], "r--", label="Setpoint")
        axes[2].set_ylabel("Yaw (\u00b0)")
        axes[2].set_xlabel("Time (s)")
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)

        fig.suptitle(f"Drone {sys_id} - Attitude Tracking")
        fig.tight_layout()

        if output_dir:
            _save(fig, Path(output_dir) / f"drone_{sys_id}_attitude.png", log)
        figures.append((f"Drone {sys_id} - Attitude vs Setpoint", fig))

    return figures


def plot_altitude_vs_setpoint(df_data, sys_ids=None, output_dir=None, log=print):
    """Compare actual altitude (GLOBAL_POSITION_INT) with the setpoint (POSITION_TARGET_LOCAL_NED)."""
    figures = []
    for sys_id in _resolve_sys_ids(df_data, sys_ids):
        data = df_data[sys_id]
        if "GLOBAL_POSITION_INT" not in data or "POSITION_TARGET_LOCAL_NED" not in data:
            log(f"Drone {sys_id}: needs both GLOBAL_POSITION_INT and POSITION_TARGET_LOCAL_NED, skipping.")
            continue

        df_act = data["GLOBAL_POSITION_INT"]
        df_sp = data["POSITION_TARGET_LOCAL_NED"]
        t_act = _rel_time(df_act)
        t_sp = _rel_time(df_sp)
        alt_act = df_act["relative_alt"] / 1000.0
        alt_sp = -df_sp["z"]
        change_mask = alt_sp != alt_sp.shift()
        t_sp, alt_sp = t_sp[change_mask], alt_sp[change_mask]

        fig = plt.figure(figsize=(12, 6))
        plt.plot(t_act, alt_act, label="Actual Altitude", lw=2)
        plt.plot(t_sp, alt_sp, "--", label="Setpoint", lw=2)
        plt.xlabel("Time (s)")
        plt.ylabel("Altitude (m)")
        plt.title(f"Drone {sys_id} - Altitude Tracking")
        plt.legend()
        plt.grid(True, alpha=0.3)

        if output_dir:
            _save(fig, Path(output_dir) / f"drone_{sys_id}_altitude_tracking.png", log)
        figures.append((f"Drone {sys_id} - Altitude vs Setpoint", fig))

    return figures


def plot_servo_output_raw(df_data, sys_ids=None, output_dir=None, log=print):
    """Plot each PWM channel of SERVO_OUTPUT_RAW separately, per drone."""
    figures = []
    for sys_id in _resolve_sys_ids(df_data, sys_ids):
        data = df_data[sys_id]
        if "SERVO_OUTPUT_RAW" not in data:
            log(f"Drone {sys_id}: no SERVO_OUTPUT_RAW data found, skipping.")
            continue

        df = data["SERVO_OUTPUT_RAW"].copy()
        time = _rel_time(df)

        servo_cols = [c for c in df.columns if c.startswith("servo") and c.endswith("_raw")]
        if not servo_cols:
            log(f"Drone {sys_id}: no servo channel columns found.")
            continue

        n_channels = len(servo_cols)
        n_cols = 2
        n_rows = (n_channels + 1) // n_cols

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, n_rows * 3))
        axes = np.array(axes).flatten()
        colors = plt.cm.tab10.colors

        i = 0
        for i, col in enumerate(sorted(servo_cols)):
            ch_num = col.replace("servo", "").replace("_raw", "")
            axes[i].plot(time, df[col], color=colors[i % len(colors)], linewidth=1.5)
            axes[i].set_title(f"Channel {ch_num}", fontsize=11)
            axes[i].set_ylabel("PWM (\u00b5s)", fontsize=10)
            axes[i].set_xlabel("Time (s)", fontsize=10)
            axes[i].set_ylim(800, 2200)
            axes[i].axhline(1500, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)
            axes[i].grid(True, alpha=0.3)

        for j in range(i + 1, len(axes)):
            axes[j].set_visible(False)

        fig.suptitle(f"Drone {sys_id} - Servo Output RAW", fontsize=14)
        fig.tight_layout()

        if output_dir:
            _save(fig, Path(output_dir) / f"drone_{sys_id}_servo_output_raw.png", log)
        figures.append((f"Drone {sys_id} - Servo Output RAW", fig))

    return figures


# ---------------------------------------------------------------------------
# Non-plot analysis / export
# ---------------------------------------------------------------------------

def compute_xtrack_error_from_position(df_data, sys_ids=None, log=print):
    """
    Fallback for when NAV_CONTROLLER_OUTPUT isn't in the log (common for PX4
    multicopter SITL -- that message is normally only populated by the
    fixed-wing L1 controller and often isn't streamed at all for MC builds).

    Computes the same quantity geometrically: for each LOCAL_POSITION_NED
    sample, the perpendicular distance from the actual (x, y) position to the
    straight-line segment between the two POSITION_TARGET_LOCAL_NED
    waypoints it was flying between at that time. Only airborne samples
    (up-positive altitude >= 0) are included, matching the trimming already
    used elsewhere in this file for the same messages.

    Returns {sys_id: DataFrame[timestamp_rel_s, xtrack_error_m, xtrack_error_abs_m]}.
    xtrack_error_m is signed (+ = right of track, - = left); xtrack_error_abs_m
    is what "mean offset from track" normally means and is what stats use.
    """
    out = {}
    for sys_id in _resolve_sys_ids(df_data, sys_ids):
        data = df_data[sys_id]
        if "LOCAL_POSITION_NED" not in data or "POSITION_TARGET_LOCAL_NED" not in data:
            continue

        df_act = data["LOCAL_POSITION_NED"].copy().sort_values("timestamp").reset_index(drop=True)
        df_sp = data["POSITION_TARGET_LOCAL_NED"].copy().sort_values("timestamp").reset_index(drop=True)

        # Keep actual samples only while airborne (NED z is down-positive).
        airborne = -df_act["z"] >= 0
        if not airborne.any():
            log(f"Drone {sys_id}: no airborne LOCAL_POSITION_NED samples found.")
            continue
        df_act = df_act.loc[airborne].reset_index(drop=True)

        # Waypoints = setpoints where the target (x, y) actually changes.
        wp_changed = (df_sp["x"] != df_sp["x"].shift()) | (df_sp["y"] != df_sp["y"].shift())
        waypoints = df_sp.loc[wp_changed, ["timestamp", "x", "y"]].reset_index(drop=True)
        if len(waypoints) < 2:
            log(f"Drone {sys_id}: fewer than 2 distinct position setpoints, can't define a track.")
            continue

        wp_times = waypoints["timestamp"].to_numpy()
        act_times = df_act["timestamp"].to_numpy()

        # For each actual sample, find the segment (prev waypoint -> next waypoint) it belongs to.
        seg_idx = np.searchsorted(wp_times, act_times, side="right")
        seg_idx = np.clip(seg_idx, 1, len(waypoints) - 1)

        p0x = waypoints["x"].to_numpy()[seg_idx - 1]
        p0y = waypoints["y"].to_numpy()[seg_idx - 1]
        p1x = waypoints["x"].to_numpy()[seg_idx]
        p1y = waypoints["y"].to_numpy()[seg_idx]

        ax = df_act["x"].to_numpy()
        ay = df_act["y"].to_numpy()

        dx, dy = p1x - p0x, p1y - p0y
        seg_len = np.hypot(dx, dy)
        seg_len_safe = np.where(seg_len == 0, 1e-9, seg_len)

        # Signed perpendicular distance of point to the line through (p0, p1).
        cross = (ax - p0x) * dy - (ay - p0y) * dx
        xtrack = cross / seg_len_safe
        # Degenerate (zero-length) segment: fall back to straight-line distance to the waypoint.
        xtrack = np.where(seg_len == 0, np.hypot(ax - p0x, ay - p0y), xtrack)

        rel_time = (df_act["timestamp"] - df_act["timestamp"].iloc[0]).to_numpy()

        result_df = pd.DataFrame({
            "timestamp_rel_s": rel_time,
            "xtrack_error_m": xtrack,
            "xtrack_error_abs_m": np.abs(xtrack),
        })
        out[sys_id] = result_df
        log(f"Drone {sys_id}: computed cross-track error from position data ({len(result_df)} samples).")

    return out


def get_xtrack_error(df_data, sys_ids=None, output_dir=None, log=print):
    """
    Mean/std/max lateral ("cross-track") offset from the intended track, per
    drone -- i.e. how far off the desired path the vehicle actually flew.

    Prefers NAV_CONTROLLER_OUTPUT.xtrack_error when the log actually has it
    with valid data. If that message is missing, or present but without a
    usable xtrack_error field (both happen with PX4 -- see
    compute_xtrack_error_from_position's docstring), it automatically falls
    back to computing the same quantity from LOCAL_POSITION_NED vs
    POSITION_TARGET_LOCAL_NED.

    When output_dir is given, ALSO writes the full per-sample series to
    <output_dir>/drone_<id>/csv/xtrack_error.csv -- this is the file that
    was missing before, since the raw message export only ever wrote a CSV
    for messages that were actually present in the log.

    Returns (stats, source, series):
      stats  -- {sys_id: {mean_xtrack_m, std_xtrack_m, max_xtrack_m, samples}}
      source -- {sys_id: string describing where the numbers came from}
      series -- {sys_id: DataFrame} the raw per-sample data behind the stats
    """
    stats, source, series = {}, {}, {}

    for sys_id in _resolve_sys_ids(df_data, sys_ids):
        data = df_data[sys_id]
        result_df = None

        if "NAV_CONTROLLER_OUTPUT" in data:
            raw = data["NAV_CONTROLLER_OUTPUT"]
            if "xtrack_error" in raw.columns:
                xtrack = raw["xtrack_error"]
                valid_mask = xtrack >= 0
                if valid_mask.any():
                    start = valid_mask.idxmax()
                    xtrack_valid = xtrack.iloc[start:]
                    rel_time = (raw["timestamp"] - raw["timestamp"].iloc[0]).iloc[start:]
                    result_df = pd.DataFrame({
                        "timestamp_rel_s": rel_time.to_numpy(),
                        "xtrack_error_m": xtrack_valid.to_numpy(),
                        "xtrack_error_abs_m": xtrack_valid.abs().to_numpy(),
                    })
                    source[sys_id] = "NAV_CONTROLLER_OUTPUT.xtrack_error"
                else:
                    log(f"Drone {sys_id}: NAV_CONTROLLER_OUTPUT.xtrack_error has no valid (>=0) "
                        f"samples -- falling back to position-based computation.")
            else:
                log(f"Drone {sys_id}: NAV_CONTROLLER_OUTPUT is present but has no 'xtrack_error' "
                    f"field (columns found: {list(raw.columns)}). This is common for PX4 "
                    f"multicopter SITL. Falling back to position-based computation.")
        else:
            log(f"Drone {sys_id}: NAV_CONTROLLER_OUTPUT message not found in this log "
                f"(PX4 multicopter SITL usually doesn't stream it). Falling back to "
                f"position-based computation.")

        if result_df is None:
            computed = compute_xtrack_error_from_position(df_data, sys_ids=[sys_id], log=log)
            if sys_id in computed:
                result_df = computed[sys_id]
                source[sys_id] = "computed from LOCAL_POSITION_NED vs POSITION_TARGET_LOCAL_NED"

        if result_df is None:
            log(f"Drone {sys_id}: no usable xtrack_error message and not enough position/setpoint "
                f"data to compute it either.")
            continue

        series[sys_id] = result_df
        stats[sys_id] = {
            "mean_xtrack_m": result_df["xtrack_error_abs_m"].mean(),
            "std_xtrack_m": result_df["xtrack_error_abs_m"].std(),
            "max_xtrack_m": result_df["xtrack_error_abs_m"].max(),
            "samples": len(result_df),
        }
        s = stats[sys_id]
        log(f"Drone {sys_id} [{source[sys_id]}] - offset from track (m): "
            f"mean={s['mean_xtrack_m']:.3f} std={s['std_xtrack_m']:.3f} max={s['max_xtrack_m']:.3f}")

        if output_dir:
            path = Path(output_dir) / f"drone_{sys_id}" / "csv" / "xtrack_error.csv"
            path.parent.mkdir(parents=True, exist_ok=True)
            result_df.to_csv(path, index=False)
            log(f"Saved: {path}")

    return stats, source, series


def format_xtrack_report(stats, source=None):
    """Render get_xtrack_error()'s stats (+ optional source info) as plain text."""
    if not stats:
        return "No xtrack error data available for the selected drone(s)."
    lines = ["Track Offset (Cross-Track Error) Report", "=" * 44, ""]
    for sys_id, r in stats.items():
        src_line = f"  source: {source[sys_id]}" if source and sys_id in source else ""
        lines += [
            f"Drone {sys_id}:",
            src_line,
            f"  mean offset : {r['mean_xtrack_m']:.3f} m",
            f"  std         : {r['std_xtrack_m']:.3f} m",
            f"  max offset  : {r['max_xtrack_m']:.3f} m",
            f"  samples     : {r['samples']}",
            "",
        ]
    return "\n".join(l for l in lines if l is not None)


def export_to_csv(df_data, output_dir, sys_ids=None, log=print):
    """Export one CSV per message type, per drone."""
    paths = []
    for sys_id in _resolve_sys_ids(df_data, sys_ids):
        drone_dir = Path(output_dir) / f"drone_{sys_id}" / "csv"
        drone_dir.mkdir(parents=True, exist_ok=True)
        for msg_type, df in df_data[sys_id].items():
            csv_path = drone_dir / f"{msg_type}.csv"
            df.to_csv(csv_path, index=False)
            paths.append(str(csv_path))
        log(f"Exported CSV files for Drone {sys_id}")
    return paths


# ---------------------------------------------------------------------------
# Registry -- drives the GUI's plot picker
# ---------------------------------------------------------------------------
# category: "comparison" (one figure, whole fleet, no drone picker needed)
#           "per_drone"  (needs a drone selection; may return several figures)
#           "report"     (per_drone, but returns text instead of a figure)

PLOT_REGISTRY = [
    dict(key="position_3d", label="3D Flight Path (all drones)", category="comparison",
         required_any={"GLOBAL_POSITION_INT"}, func=plot_position_3d),
    dict(key="altitude_comparison", label="Altitude Comparison (all drones)", category="comparison",
         required_any={"GLOBAL_POSITION_INT"}, func=plot_altitude_comparison),
    dict(key="amsl_comparison", label="AMSL Altitude Comparison (all drones)", category="comparison",
         required_any={"ALTITUDE"}, func=plot_amsl),
    dict(key="airspeed_comparison", label="Airspeed Comparison (all drones)", category="comparison",
         required_any={"VFR_HUD"}, func=plot_airspeed_comparison),
    dict(key="vibration_comparison", label="Vibration Z Comparison (all drones)", category="comparison",
         required_any={"VIBRATION"}, func=plot_vibration_z_comparison),

    dict(key="individual_drone", label="Individual Overview (altitude/speed, 2D path, battery, attitude)",
         category="per_drone",
         required_any={"GLOBAL_POSITION_INT", "BATTERY_STATUS", "ATTITUDE"}, func=plot_individual_drone),
    dict(key="local_position_tracking", label="Local Position Tracking (actual vs setpoint, 3D)",
         category="per_drone",
         required_all={"LOCAL_POSITION_NED", "POSITION_TARGET_LOCAL_NED"}, func=plot_local_position_tracking),
    dict(key="attitude_vs_setpoint", label="Attitude vs Setpoint", category="per_drone",
         required_all={"ATTITUDE", "ATTITUDE_TARGET"}, func=plot_attitude_vs_setpoint),
    dict(key="altitude_vs_setpoint", label="Altitude vs Setpoint", category="per_drone",
         required_all={"GLOBAL_POSITION_INT", "POSITION_TARGET_LOCAL_NED"}, func=plot_altitude_vs_setpoint),
    dict(key="servo_output_raw", label="Servo Output RAW (per channel)", category="per_drone",
         required_any={"SERVO_OUTPUT_RAW"}, func=plot_servo_output_raw),

    dict(key="xtrack_error", label="Track Offset / XTrack Error (report + CSV)", category="report",
         requires=[{"NAV_CONTROLLER_OUTPUT"}, {"LOCAL_POSITION_NED", "POSITION_TARGET_LOCAL_NED"}],
         func=get_xtrack_error),
]


def registry_item_available(item, df_data, sys_ids=None):
    """Would this registry entry find ANY data to plot, given the current selection?"""
    types = set()
    ids = sys_ids or list(df_data.keys())
    for sid in ids:
        types |= available_message_types(df_data, sid)
    if "requires" in item:
        # "requires" is a list of alternative requirement-sets -- available if ANY
        # one of them is fully satisfied (an OR of ANDs), e.g. "message A" OR "both B and C".
        return any(req_set.issubset(types) for req_set in item["requires"])
    if "required_all" in item:
        return item["required_all"].issubset(types)
    return bool(item.get("required_any", set()) & types)


# ---------------------------------------------------------------------------
# Optional headless batch mode
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    tlog_file = sys.argv[1] if len(sys.argv) > 1 else "08-24 12-29 dare-h-garm.tlog"
    output_dir = "tlog_analysis"

    drone_data = parse_tlog_multi_drone(tlog_file)
    df_data = convert_to_dataframes(drone_data)

    print("\n=== Summary ===")
    for sys_id, data in df_data.items():
        print(f"\nDrone {sys_id}:")
        for msg_type, df in data.items():
            print(f"  - {msg_type}: {len(df)} messages")

    for item in PLOT_REGISTRY:
        if item["category"] == "report":
            stats, source, series = item["func"](df_data, output_dir=output_dir)
            print(format_xtrack_report(stats, source))
            continue
        if not registry_item_available(item, df_data):
            continue
        for title, fig in item["func"](df_data, output_dir=output_dir):
            plt.close(fig)

    export_to_csv(df_data, output_dir)
    print("\n\u2705 Analysis complete! Check the 'tlog_analysis' folder.")
