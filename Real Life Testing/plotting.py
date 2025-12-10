import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.spatial.transform import Rotation as R

def parse_vector(s):
    """Parses string '[x y z]' to numpy array."""
    s = str(s).strip().replace('[', '').replace(']', '')
    return np.array([float(x) for x in s.split() if x])

def analyze_full_project(filename='circle_path.csv'):
    print(f"Processing {filename}...")
    
    # 1. Load and Parse Data
    try:
        df = pd.read_csv(filename)
    except FileNotFoundError:
        print(f"Error: {filename} not found.")
        return

    # Extract columns
    time = df['time'].values
    des_pos = np.stack(df['des_pos'].apply(parse_vector).values)
    curr_pos = np.stack(df['curr_pos'].apply(parse_vector).values)
    
    # Attempt to load velocity and quaternion if they exist
    has_vel = 'des_vel' in df.columns and 'curr_vel' in df.columns
    has_quat = 'cur_quat' in df.columns # Note: CSV header says 'cur_quat'

    if has_vel:
        des_vel = np.stack(df['des_vel'].apply(parse_vector).values)
        curr_vel = np.stack(df['curr_vel'].apply(parse_vector).values)
    
    # 2. Calculate RMSE Statistics
    error = des_pos - curr_pos
    rmse_per_axis = np.sqrt(np.mean(error**2, axis=0))
    total_rmse = np.sqrt(np.mean(np.linalg.norm(error, axis=1)**2))

    print("-" * 30)
    print("RMSE RESULTS")
    print("-" * 30)
    print(f"X Axis RMSE: {rmse_per_axis[0]:.4f} m")
    print(f"Y Axis RMSE: {rmse_per_axis[1]:.4f} m")
    print(f"Z Axis RMSE: {rmse_per_axis[2]:.4f} m")
    print(f"Total RMSE:  {total_rmse:.4f} m")
    print("-" * 30)

    # 3. Generate Visualizations
    
    # --- Plot 1: 3D Trajectory ---
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    ax.plot(des_pos[:,0], des_pos[:,1], des_pos[:,2], '--', label='Desired', color='orange', lw=2)
    ax.plot(curr_pos[:,0], curr_pos[:,1], curr_pos[:,2], '-', label='Current', color='blue', alpha=0.8)
    ax.set_xlabel('X [m]')
    ax.set_ylabel('Y [m]')
    ax.set_zlabel('Z [m]')
    ax.set_title('3D Trajectory Tracking')
    ax.legend()
    plt.savefig('trajectory_3d.png')
    plt.close()

    # --- Plot 2: XY Plane ---
    plt.figure(figsize=(8, 8))
    plt.plot(des_pos[:, 0], des_pos[:, 1], '--', label='Desired', color='orange', lw=2)
    plt.plot(curr_pos[:, 0], curr_pos[:, 1], '-', label='Current', color='blue')
    plt.xlabel('X [m]')
    plt.ylabel('Y [m]')
    plt.title('Top View (XY Plane)')
    plt.axis('equal')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()
    plt.savefig('trajectory_xy.png')
    plt.close()

    # --- Plot 3: Error Components ---
    plt.figure(figsize=(10, 6))
    plt.plot(time, error[:, 0], label='Error X')
    plt.plot(time, error[:, 1], label='Error Y')
    plt.plot(time, error[:, 2], label='Error Z')
    plt.xlabel('Time [s]')
    plt.ylabel('Error [m]')
    plt.title('Position Error vs Time')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()
    plt.savefig('error_components.png')
    plt.close()

    # --- Plot 4: Position vs Time (Separate Subplots) ---
    fig, axs = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
    labels = ['X', 'Y', 'Z']
    for i in range(3):
        axs[i].plot(time, des_pos[:, i], 'k--', label='Desired')
        axs[i].plot(time, curr_pos[:, i], 'b-', label='Current')
        axs[i].set_ylabel(f'Pos {labels[i]} [m]')
        axs[i].legend(loc='upper right')
        axs[i].grid(True, linestyle='--', alpha=0.5)
    axs[2].set_xlabel('Time [s]')
    plt.suptitle('Position Tracking Details')
    plt.savefig('position_plot.png')
    plt.close()

    # --- Plot 5: Velocity vs Time ---
    if has_vel:
        fig, axs = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
        for i in range(3):
            axs[i].plot(time, des_vel[:, i], 'k--', label='Desired')
            axs[i].plot(time, curr_vel[:, i], 'g-', label='Current')
            axs[i].set_ylabel(f'Vel {labels[i]} [m/s]')
            axs[i].legend(loc='upper right')
            axs[i].grid(True, linestyle='--', alpha=0.5)
        axs[2].set_xlabel('Time [s]')
        plt.suptitle('Velocity Tracking Details')
        plt.savefig('velocity_plot.png')
        plt.close()

    # --- Plot 6 & 7: Attitude and Rates (Calculated) ---
    if has_quat:
        # Convert Quat to Euler (Roll, Pitch, Yaw)
        curr_quat = np.stack(df['cur_quat'].apply(parse_vector).values)
        r = R.from_quat(curr_quat)
        euler = r.as_euler('xyz', degrees=True)
        
        # Calculate Angular Velocity (Numerical Differentiation)
        dt = np.diff(time)
        dt = np.insert(dt, 0, dt[0]) # Pad start
        # Protect against div by zero if time duplicates exist
        dt[dt == 0] = 1e-6 
        
        ang_vel = np.zeros_like(euler)
        for i in range(3):
            ang_vel[:, i] = np.gradient(euler[:, i], time)

        # Plot Attitude
        fig, axs = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
        att_labels = ['Roll', 'Pitch', 'Yaw']
        for i in range(3):
            axs[i].plot(time, euler[:, i], 'r-')
            axs[i].set_ylabel(f'{att_labels[i]} [deg]')
            axs[i].grid(True, linestyle='--', alpha=0.5)
        axs[2].set_xlabel('Time [s]')
        plt.suptitle('Attitude (Euler Angles)')
        plt.savefig('attitude_plot.png')
        plt.close()

        # Plot Angular Velocity
        fig, axs = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
        rate_labels = ['$\omega_x$', '$\omega_y$', '$\omega_z$']
        for i in range(3):
            axs[i].plot(time, ang_vel[:, i], 'm-')
            axs[i].set_ylabel(f'{rate_labels[i]} [deg/s]')
            axs[i].grid(True, linestyle='--', alpha=0.5)
        axs[2].set_xlabel('Time [s]')
        plt.suptitle('Estimated Angular Velocity')
        plt.savefig('angular_velocity_plot.png')
        plt.close()

    print("Analysis Complete. 7 Plots generated.")

if __name__ == "__main__":
    analyze_full_project('circle_path.csv')