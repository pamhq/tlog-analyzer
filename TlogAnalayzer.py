from pymavlink import mavutil
import pandas as pd
import matplotlib.pyplot as plt
from collections import defaultdict
from pathlib import Path
import numpy as np

def parse_tlog_multi_drone(tlog_file):
    """
    Read TLOG file and separate data by System ID
    """
    print(f"Reading {tlog_file}...")
    mlog = mavutil.mavlink_connection(tlog_file)
    
    # Store data by System ID and message type
    drone_data = defaultdict(lambda: defaultdict(list))
    
    message_count = 0
    while True:
        msg = mlog.recv_match(blocking=False)
        if msg is None:
            break
        
        message_count += 1
        if message_count % 10000 == 0:
            print(f"Processed {message_count} messages...")
        
        # Extract System ID
        sys_id = msg.get_srcSystem()
        msg_type = msg.get_type()
        
        # Convert message to dictionary
        msg_dict = msg.to_dict()
        msg_dict['timestamp'] = getattr(msg, '_timestamp', 0)
        
        drone_data[sys_id][msg_type].append(msg_dict)
    
    print(f"Total messages: {message_count}")
    print(f"Found {len(drone_data)} drones: {list(drone_data.keys())}")
    
    return drone_data

def convert_to_dataframes(drone_data):
    """
    Convert data to DataFrame for each drone and each message type
    """
    df_data = {}
    
    for sys_id, messages in drone_data.items():
        df_data[sys_id] = {}
        for msg_type, msg_list in messages.items():
            if len(msg_list) > 0:
                df_data[sys_id][msg_type] = pd.DataFrame(msg_list)
    
    return df_data

def plot_position_3d(df_data, output_dir='tlog_analysis'):
    """
    Plot 3D flight path for each drone
    """
    Path(output_dir).mkdir(exist_ok=True)
    
    fig = plt.figure(figsize=(15, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    colors = ['b', 'r', 'g', 'c', 'm', 'y', 'k']
    
    for idx, (sys_id, data) in enumerate(df_data.items()):
        if 'GLOBAL_POSITION_INT' in data:
            df = data['GLOBAL_POSITION_INT']
            
            # Convert units
            lat = df['lat'] / 1e7
            lon = df['lon'] / 1e7
            alt = df['relative_alt'] / 1000
            
            color = colors[idx % len(colors)]
            ax.plot(lon, lat, alt, 
                   label=f'Drone {sys_id}', 
                   color=color, 
                   linewidth=2,
                   marker='o',
                   markersize=1)
    
    ax.set_xlabel('Longitude')
    ax.set_ylabel('Latitude')
    ax.set_zlabel('Altitude (m)')
    ax.set_title('Flight Paths - All Drones')
    ax.legend()
    plt.show()
    plt.savefig(f'{output_dir}/3d_paths.png', dpi=300, bbox_inches='tight')
    plt.close()


def plot_local_position_tracking(df_data, output_dir='tlog_analysis'):
    """
    Plot comparison of LOCAL_POSITION_NED (actual) with POSITION_TARGET_LOCAL_NED (setpoint)
    in a single 3D plot.
    
    🚨 Updated version:
    - For actual: only keep real points (z >= 0).
    - For setpoint: remove all ground points (z > 0).
    """
    Path(output_dir).mkdir(exist_ok=True)
    
    for sys_id, data in df_data.items():
        if 'LOCAL_POSITION_NED' not in data or 'POSITION_TARGET_LOCAL_NED' not in data:
            print(f"Drone {sys_id}: one of the two required messages (LOCAL_POSITION_NED or POSITION_TARGET_LOCAL_NED) is missing.")
            continue
        
        # ==================== Actual data ====================
        df_act = data['LOCAL_POSITION_NED'].copy()
        time_act = df_act['timestamp'] - df_act['timestamp'].iloc[0]
        x_act = df_act['x']
        y_act = df_act['y']
        z_act = -df_act['z']          # NED z (down) -> up-positive
        
        # Keep only real points (z >= 0)
        valid_mask = z_act >= 0
        if not valid_mask.any():
            print(f"Drone {sys_id}: no point with z >= 0 found.")
            continue
        
        valid_start_idx = valid_mask.idxmax()
        
        time_act = time_act.iloc[valid_start_idx:]
        x_act = x_act.iloc[valid_start_idx:]
        y_act = y_act.iloc[valid_start_idx:]
        z_act = z_act.iloc[valid_start_idx:]
        
        # ==================== Setpoint data ====================
        df_sp = data['POSITION_TARGET_LOCAL_NED'].copy()
        time_sp = df_sp['timestamp'] - df_sp['timestamp'].iloc[0]
        x_sp = df_sp['x']
        y_sp = df_sp['y']
        z_sp = -df_sp['z']            # NED z (down) -> up-positive
        
        # Remove all ground points (z > 0) - keep only real points (z > 0)
        positive_mask = z_sp > 0
        if not positive_mask.any():
            print(f"Drone {sys_id}: no point with z > 0 found (all points may be on ground).")
            continue
        
        valid_start_idx_sp = positive_mask.idxmax()
        
        time_sp = time_sp.iloc[valid_start_idx_sp:]
        x_sp = x_sp.iloc[valid_start_idx_sp:]
        y_sp = y_sp.iloc[valid_start_idx_sp:]
        z_sp = z_sp.iloc[valid_start_idx_sp:]
        
        # Filter setpoint for points that change (exactly like previous altitude tracking)
        mask = z_sp != z_sp.shift()
        time_sp = time_sp[mask]
        x_sp = x_sp[mask]
        y_sp = y_sp[mask]
        z_sp = z_sp[mask]
        
        # Plot in a single 3D plot
        fig = plt.figure(figsize=(15, 10))
        ax = fig.add_subplot(111, projection='3d')
        
        color = 'b'  # fixed color for all drones
        
        # Actual path (starts from first real point)
        ax.plot(x_act, y_act, z_act, 
               label=f'Drone {sys_id} - Actual', 
               color='b', 
               linewidth=1.0,
               alpha=0.85)
        
        # Setpoint path (dotted) - only real points
        ax.plot(x_sp, y_sp, z_sp, 
               label=f'Drone {sys_id} - Desired', 
               color='r', 
               linestyle='--',
               linewidth=1,
               alpha=0.7)
        
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_zlabel('Z (m)')
        ax.set_title(f'Drone {sys_id} - Local Position Tracking (Actual vs Desired)')
        ax.legend()
        plt.grid(True, alpha=0.3)
        
        plt.show()
        plt.savefig(f'{output_dir}/drone_{sys_id}_local_tracking.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Drone {sys_id}: Local position tracking plot saved (negative z jumps removed + only positive setpoint points kept).")


def calculate_xtrack_error_meters(df_data, output_dir='tlog_analysis'):
    """
    Calculate average xtrack_error (lateral tracking error) in meters for each drone.
    
    🚨 Important note:
    - Remove spurious data (negative jumps) from the first real flight point.
    - Use only real data (z >= 0).
    - Calculate final average error.
    """
    Path(output_dir).mkdir(exist_ok=True)
    
    results = {}
    
    for sys_id, data in df_data.items():
        if 'NAV_CONTROLLER_OUTPUT' not in data:
            print(f"Drone {sys_id}: NAV_CONTROLLER_OUTPUT message not found.")
            continue
        
        df = data['NAV_CONTROLLER_OUTPUT'].copy()
        time = df['timestamp'] - df['timestamp'].iloc[0]
        
        xtrack = df['xtrack_error']  # unit: meters (exactly what you need)
        
        # Remove spurious data (from first real flight point)
        valid_mask = xtrack >= 0
        if not valid_mask.any():
            print(f"Drone {sys_id}: no data with xtrack_error >= 0 found.")
            continue
        
        valid_start_idx = valid_mask.idxmax()
        
        time_valid = time.iloc[valid_start_idx:]
        xtrack_valid = xtrack.iloc[valid_start_idx:]
        
        # Calculate average error
        mean_xtrack = xtrack_valid.mean()
        std_xtrack = xtrack_valid.std()
        max_xtrack = xtrack_valid.max()
        
        results[sys_id] = {
            'mean_xtrack_m': mean_xtrack,
            'std_xtrack_m': std_xtrack,
            'max_xtrack_m': max_xtrack,
            'samples': len(xtrack_valid)
        }
        
        print(f"\nDrone {sys_id} - xtrack_error (m):")
        print(f"  mean: {mean_xtrack:.3f} m")
        print(f"  standard x_track: {std_xtrack:.3f} m")
        print(f"  max: {max_xtrack:.3f} m")
    
    return results


def plot_altitude_comparison(df_data, output_dir='tlog_analysis'):
    """
    Plot altitude comparison for all drones
    """
    plt.figure(figsize=(15, 6))
    
    for sys_id, data in df_data.items():
        if 'GLOBAL_POSITION_INT' in data:
            df = data['GLOBAL_POSITION_INT']
            time = (df['timestamp'] - df['timestamp'].iloc[0])
            alt = df['relative_alt'] / 1000
            plt.plot(time, alt, label=f'Drone {sys_id}', linewidth=2)
    
    plt.xlabel('Time (seconds)')
    plt.ylabel('Altitude (m)')
    plt.title('Altitude Comparison')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()
    plt.savefig(f'{output_dir}/altitude_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()


def plot_amsl(df_data, output_dir='tlog_analysis'):
    """
    Plot altitude comparison (AMSL)
    """
    plt.figure(figsize=(15, 6))
    
    for sys_id, data in df_data.items():
        if 'ALTITUDE' in data:
            df = data['ALTITUDE']
            time = (df['timestamp'] - df['timestamp'].iloc[0])
            alt = df['altitude_amsl']
            plt.plot(time, alt, label=f'Drone {sys_id}', linewidth=2)
    
    plt.xlabel('Time (seconds)')
    plt.ylabel('Altitude(amsl) (m)')
    plt.title('Altitude(amsl) Comparison')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()
    plt.close()


def plot_airspeed_comparison(df_data, output_dir='tlog_analysis'):
    """
    Plot airspeed comparison
    """
    plt.figure(figsize=(15, 6))
    
    for sys_id, data in df_data.items():
        if 'VFR_HUD' in data:
            df = data['VFR_HUD']
            time = (df['timestamp'] - df['timestamp'].iloc[0])
            alt = df['airspeed']
            plt.plot(time, alt, label=f'Drone {sys_id}', linewidth=2)
    
    plt.xlabel('Time (seconds)')
    plt.ylabel('airspeed (m/s)')
    plt.title('Airspeed Comparison')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()
    plt.savefig(f'{output_dir}/airspeed_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    
def plot_vibration_z_comparison(df_data, output_dir='tlog_analysis'):
    """
    Plot vibration comparison
    """
    plt.figure(figsize=(15, 6))
    
    for sys_id, data in df_data.items():
        if 'VIBRATION' in data:
            df = data['VIBRATION']
            time = (df['timestamp'] - df['timestamp'].iloc[0])
            alt = df['vibration_z']
            plt.plot(time, alt, label=f'Drone {sys_id}', linewidth=2)
    
    plt.xlabel('Time (seconds)')
    plt.ylabel('Vibration')
    plt.title('Vibration Comparison')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()
    plt.savefig(f'{output_dir}/Vibration_Comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    

def plot_individual_drone(df_data, sys_id, output_dir='tlog_analysis'):
    """
    Comprehensive plots for one drone
    """
    drone_dir = f'{output_dir}/drone_{sys_id}'
    Path(drone_dir).mkdir(parents=True, exist_ok=True)
    
    data = df_data[sys_id]
    
    # 1. Altitude and speed plot
    if 'GLOBAL_POSITION_INT' in data:
        df = data['GLOBAL_POSITION_INT']
        
        fig, axes = plt.subplots(2, 1, figsize=(15, 10))
        time = (df['timestamp'] - df['timestamp'].iloc[0])
        
        # Altitude
        axes[0].plot(time, df['relative_alt'] / 1000, 'b-', linewidth=2)
        axes[0].set_ylabel('Altitude (m)', fontsize=12)
        axes[0].set_title(f'Drone {sys_id} - Altitude', fontsize=14)
        axes[0].grid(True, alpha=0.3)
        
        # Speed
        vx = df['vx'] / 100  # cm/s to m/s
        vy = df['vy'] / 100
        vz = df['vz'] / 100
        speed = (vx**2 + vy**2 + vz**2)**0.5
        
        axes[1].plot(time, speed, 'r-', linewidth=2)
        axes[1].set_xlabel('Time (s)', fontsize=12)
        axes[1].set_ylabel('Speed (m/s)', fontsize=12)
        axes[1].set_title(f'Drone {sys_id} - Ground Speed', fontsize=14)
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        plt.savefig(f'{drone_dir}/altitude_speed.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    # 2. 2D position plot
    if 'GLOBAL_POSITION_INT' in data:
        df = data['GLOBAL_POSITION_INT']
        
        plt.figure(figsize=(10, 10))
        lat = df['lat'] / 1e7
        lon = df['lon'] / 1e7
        
        plt.plot(lon, lat, 'b-', linewidth=2, label='Path')
        plt.plot(lon.iloc[0], lat.iloc[0], 'go', markersize=15, label='Start')
        plt.plot(lon.iloc[-1], lat.iloc[-1], 'ro', markersize=15, label='End')
        
        plt.xlabel('Longitude', fontsize=12)
        plt.ylabel('Latitude', fontsize=12)
        plt.title(f'Drone {sys_id} - 2D Path', fontsize=14)
        plt.legend(fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.axis('equal')
        plt.show()
        plt.savefig(f'{drone_dir}/path_2d.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    # 3. Battery plot
    if 'BATTERY_STATUS' in data or 'SYS_STATUS' in data:
        plt.figure(figsize=(15, 6))
        
        if 'BATTERY_STATUS' in data:
            df = data['BATTERY_STATUS']
            time = (df['timestamp'] - df['timestamp'].iloc[0])
            voltage = df['voltages'].apply(lambda x: x[0] if isinstance(x, list) and len(x) > 0 else 0) / 1000
            plt.plot(time, voltage, 'g-', linewidth=2)
            plt.ylabel('Voltage (V)', fontsize=12)
        
        plt.xlabel('Time (s)', fontsize=12)
        plt.title(f'Drone {sys_id} - Battery Voltage', fontsize=14)
        plt.grid(True, alpha=0.3)
        plt.savefig(f'{drone_dir}/battery.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    # 4. Attitude plot
    if 'ATTITUDE' in data:
        df = data['ATTITUDE']
        
        fig, axes = plt.subplots(3, 1, figsize=(15, 10))
        time = (df['timestamp'] - df['timestamp'].iloc[0])
        
        # Roll
        axes[0].plot(time, df['roll'] * 57.2958, 'b-', linewidth=2)  # radian to degree
        axes[0].set_ylabel('Roll (deg)', fontsize=12)
        axes[0].grid(True, alpha=0.3)
        
        # Pitch
        axes[1].plot(time, df['pitch'] * 57.2958, 'r-', linewidth=2)
        axes[1].set_ylabel('Pitch (deg)', fontsize=12)
        axes[1].grid(True, alpha=0.3)
        
        # Yaw
        axes[2].plot(time, df['yaw'] * 57.2958, 'g-', linewidth=2)
        axes[2].set_xlabel('Time (s)', fontsize=12)
        axes[2].set_ylabel('Yaw (deg)', fontsize=12)
        axes[2].grid(True, alpha=0.3)
        
        plt.suptitle(f'Drone {sys_id} - Attitude', fontsize=14)
        plt.tight_layout()
        plt.show()
        plt.savefig(f'{drone_dir}/attitude.png', dpi=300, bbox_inches='tight')
        plt.close()


def plot_attitude_vs_setpoint(df_data, output_dir='tlog_analysis'):
    """
    Compare actual angles with setpoint
    """
    
    for sys_id, data in df_data.items():
        if 'ATTITUDE' not in data or 'ATTITUDE_TARGET' not in data:
            continue
        
        df_att = data['ATTITUDE'].copy()
        df_target = data['ATTITUDE_TARGET'].copy()
        
        # Time and convert to degrees
        df_att['time'] = df_att['timestamp'] - df_att['timestamp'].iloc[0]
        df_target['time'] = df_target['timestamp'] - df_target['timestamp'].iloc[0]
        
        df_att['roll_deg'] = df_att['roll'] * 57.2958
        df_att['pitch_deg'] = df_att['pitch'] * 57.2958
        df_att['yaw_deg'] = df_att['yaw'] * 57.2958
        
        # Convert quaternion if available
        if 'q' in df_target.columns:
            def quat_to_euler(q):
                if len(q) >= 4:
                    w, x, y, z = q[0], q[1], q[2], q[3]
                    roll = np.arctan2(2*(w*x + y*z), 1 - 2*(x*x + y*y))
                    pitch = np.arcsin(np.clip(2*(w*y - z*x), -1, 1))
                    yaw = np.arctan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))
                    return roll * 57.2958, pitch * 57.2958, yaw * 57.2958
                return 0, 0, 0
            
            euler = df_target['q'].apply(quat_to_euler)
            df_target['roll_sp'] = euler.apply(lambda x: x[0])
            df_target['pitch_sp'] = euler.apply(lambda x: x[1])
            df_target['yaw_sp'] = euler.apply(lambda x: x[2])
        
        # Plot
        fig, axes = plt.subplots(3, 1, figsize=(15, 10))
        
        axes[0].plot(df_att['time'], df_att['roll_deg'], 'b-', label='Actual')
        axes[0].plot(df_target['time'], df_target['roll_sp'], 'r--', label='Setpoint')
        axes[0].set_ylabel('Roll (°)')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        axes[1].plot(df_att['time'], df_att['pitch_deg'], 'b-', label='Actual')
        axes[1].plot(df_target['time'], df_target['pitch_sp'], 'r--', label='Setpoint')
        axes[1].set_ylabel('Pitch (°)')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        axes[2].plot(df_att['time'], df_att['yaw_deg'], 'b-', label='Actual')
        axes[2].plot(df_target['time'], df_target['yaw_sp'], 'r--', label='Setpoint')
        axes[2].set_ylabel('Yaw (°)')
        axes[2].set_xlabel('Time (s)')
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)
        
        plt.suptitle(f'Drone {sys_id} - Attitude Tracking')
        plt.tight_layout()
        plt.savefig(f'{output_dir}/drone_{sys_id}_attitude.png', dpi=300)
        plt.show()
        plt.close()


def plot_altitude_vs_setpoint(df_data, output_dir='tlog_analysis'):
    """
    Compare actual altitude with setpoint from POSITION_TARGET_LOCAL_NED
    """
    Path(output_dir).mkdir(exist_ok=True)
    for sys_id, data in df_data.items():
        if 'GLOBAL_POSITION_INT' not in data or 'POSITION_TARGET_LOCAL_NED' not in data:
            continue
        df_act = data['GLOBAL_POSITION_INT']
        df_sp = data['POSITION_TARGET_LOCAL_NED']
        t_act = df_act['timestamp'] - df_act['timestamp'].iloc[0]
        t_sp = df_sp['timestamp'] - df_sp['timestamp'].iloc[0]
        alt_act = df_act['relative_alt'] / 1000.0          # mm -> m, up positive
        alt_sp = -df_sp['z']                               # NED z (down) -> up
        mask = alt_sp != alt_sp.shift()          # True for first value and every change
        t_sp, alt_sp = t_sp[mask], alt_sp[mask]  # filter both series
        

        plt.figure(figsize=(12,6))
        plt.plot(t_act, alt_act, label='Actual Altitude', lw=2)
        plt.plot(t_sp, alt_sp, '--', label='Setpoint', lw=2)
        plt.xlabel('Time (s)'); plt.ylabel('Altitude (m)')
        plt.title(f'Drone {sys_id} - Altitude Tracking')
        plt.legend(); plt.grid(True, alpha=0.3)
        plt.savefig(f'{output_dir}/drone_{sys_id}_altitude_tracking.png', dpi=300)
        plt.show(); plt.close()


def export_to_csv(df_data, output_dir='tlog_analysis'):
    """
    Export CSV for each drone
    """
    for sys_id, data in df_data.items():
        drone_dir = f'{output_dir}/drone_{sys_id}/csv'
        Path(drone_dir).mkdir(parents=True, exist_ok=True)
        
        for msg_type, df in data.items():
            csv_path = f'{drone_dir}/{msg_type}.csv'
            df.to_csv(csv_path, index=False)
        
        print(f"Exported CSV files for Drone {sys_id}")


def plot_servo_output_raw(df_data, output_dir='tlog_analysis'):
    """
    Plot SERVO_OUTPUT_RAW for each drone
    Channels 1 to 8 are displayed separately
    """
    Path(output_dir).mkdir(exist_ok=True)

    for sys_id, data in df_data.items():
        if 'SERVO_OUTPUT_RAW' not in data:
            print(f"Drone {sys_id}: No SERVO_OUTPUT_RAW data found, skipping.")
            continue

        df = data['SERVO_OUTPUT_RAW'].copy()
        time = df['timestamp'] - df['timestamp'].iloc[0]

        # Find existing channel columns
        servo_cols = [c for c in df.columns if c.startswith('servo') and c.endswith('_raw')]
        if not servo_cols:
            print(f"Drone {sys_id}: No servo channel columns found.")
            continue

        n_channels = len(servo_cols)
        n_cols = 2
        n_rows = (n_channels + 1) // n_cols

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, n_rows * 3))
        axes = np.array(axes).flatten()

        colors = plt.cm.tab10.colors

        for i, col in enumerate(sorted(servo_cols)):
            ch_num = col.replace('servo', '').replace('_raw', '')
            axes[i].plot(time, df[col], color=colors[i % len(colors)], linewidth=1.5)
            axes[i].set_title(f'Channel {ch_num}', fontsize=11)
            axes[i].set_ylabel('PWM (µs)', fontsize=10)
            axes[i].set_xlabel('Time (s)', fontsize=10)
            axes[i].set_ylim(800, 2200)          # standard PWM range
            axes[i].axhline(1500, color='gray', linestyle='--', linewidth=0.8, alpha=0.6)
            axes[i].grid(True, alpha=0.3)

        # Hide extra axes
        for j in range(i + 1, len(axes)):
            axes[j].set_visible(False)

        plt.suptitle(f'Drone {sys_id} - Servo Output RAW', fontsize=14)
        plt.tight_layout()
        plt.savefig(f'{output_dir}/drone_{sys_id}_servo_output_raw.png', dpi=300, bbox_inches='tight')
        plt.show()
        plt.close()
        print(f"Drone {sys_id}: servo_output_raw plot saved.")


# Main execution
if __name__ == "__main__":
    # Path to TLOG file
    tlog_file = "08-24 12-29 dare-h-garm.tlog"
    
    # Read and process
    drone_data = parse_tlog_multi_drone(tlog_file)
    df_data = convert_to_dataframes(drone_data)
    
    # Display information
    print("\n=== Summary ===")
    for sys_id, data in df_data.items():
        print(f"\nDrone {sys_id}:")
        for msg_type, df in data.items():
            print(f"  - {msg_type}: {len(df)} messages")
    
    # ## ## Plot comparison graphs
    plot_local_position_tracking(df_data)
    calculate_xtrack_error_meters(df_data)

    # ## ## Plot individual graphs for each drone
    # for sys_id in df_data.keys():
    #     plot_individual_drone(df_data, sys_id)
    # plot_servo_output_raw(df_data)
    # Export CSV
    export_to_csv(df_data)
    
    print("\n✅ Analysis complete! Check 'tlog_analysis' folder.")