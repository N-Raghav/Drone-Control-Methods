import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D 
import numpy as np
from circle import circle
from diamond import diamond

dt = 0.01
time_horizon = 15.0
time_steps = int(time_horizon / dt) + 1

pos_traj = np.zeros((time_steps, 3))
vel_traj = np.zeros((time_steps, 3))
acc_traj = np.zeros((time_steps, 3))

for i in range(time_steps):
    t = i * dt
    desired_state = circle(t, tf=time_horizon)
    pos_traj[i, :] = desired_state['pos']
    vel_traj[i, :] = desired_state['vel']
    acc_traj[i, :] = desired_state['acc']

time_array = np.linspace(0, time_horizon, time_steps)

plt.figure(figsize=(12, 8))

plt.subplot(3, 1, 1)
plt.plot(time_array, pos_traj[:, 0], label='X Position')
plt.plot(time_array, pos_traj[:, 1], label='Y Position')
plt.plot(time_array, pos_traj[:, 2], label='Z Position')
plt.title('Position vs Time')
plt.xlabel('Time (s)')
plt.ylabel('Position (m)')
plt.legend()
plt.grid()

plt.subplot(3, 1, 2)
plt.plot(time_array, vel_traj[:, 0], label='X Velocity')
plt.plot(time_array, vel_traj[:, 1], label='Y Velocity')
plt.plot(time_array, vel_traj[:, 2], label='Z Velocity')
plt.title('Velocity vs Time')
plt.xlabel('Time (s)')
plt.ylabel('Velocity (m/s)')
plt.legend()
plt.grid()



plt.subplot(3, 1, 3)
plt.plot(time_array, acc_traj[:, 0], label='X Acceleration')
plt.plot(time_array, acc_traj[:, 1], label='Y Acceleration')
plt.plot(time_array, acc_traj[:, 2], label='Z Acceleration')
plt.title('Acceleration vs Time')
plt.xlabel('Time (s)')
plt.ylabel('Acceleration (m/s²)')
plt.legend()
plt.grid()

plt.tight_layout()
plt.show()
    
        
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
ax.plot(pos_traj[:,0], pos_traj[:,1], pos_traj[:,2], label='Drone Trajectory')
ax.set_title('3D Drone Trajectory')
ax.set_xlabel('X Position (m)')
ax.set_ylabel('Y Position (m)')
ax.set_zlabel('Z Position (m)')
ax.legend()
plt.show()
    