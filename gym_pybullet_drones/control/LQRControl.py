import math
import numpy as np
import pybullet as p
from scipy.spatial.transform import Rotation
from scipy.linalg import solve_continuous_are

from gym_pybullet_drones.control.BaseControl import BaseControl
from gym_pybullet_drones.utils.enums import DroneModel

class LQRControl(BaseControl):
    """LQR control class for Crazyflies.

    Implements a Linear Quadratic Regulator (LQR) for trajectory tracking
    linearized around a hover condition.
    """

    ################################################################################

    def __init__(self,
                 drone_model: DroneModel,
                 g: float=9.8
                 ):
        """Init method.

        Parameters
        ----------
        drone_model : DroneModel
            The type of drone to control.
        g : float, optional
            The gravitational acceleration in m/s^2.
        """
        super().__init__(drone_model=drone_model, g=g)
        if self.DRONE_MODEL != DroneModel.CF2X and self.DRONE_MODEL != DroneModel.CF2P:
            print("[ERROR] in LQRControl.__init__(), LQRControl requires DroneModel.CF2X or DroneModel.CF2P")
            exit()

        self.g = g
        
        # Fetch physical parameters from URDF
        self.mass = self._getURDFParameter('m')
        self.Ixx = self._getURDFParameter('ixx')
        self.Iyy = self._getURDFParameter('iyy')
        self.Izz = self._getURDFParameter('izz')

        # Compute LQR Gain
        self.K = self._compute_lqr_gain()

        # Constants for Motor Mixing (Matches DSLPIDControl)
        self.PWM2RPM_SCALE = 0.2685
        self.PWM2RPM_CONST = 4070.3
        self.MIN_PWM = 20000
        self.MAX_PWM = 65535
        
        if self.DRONE_MODEL == DroneModel.CF2X:
            self.MIXER_MATRIX = np.array([ 
                                    [-.5, -.5, -1],
                                    [-.5,  .5,  1],
                                    [.5, .5, -1],
                                    [.5, -.5,  1]
                                    ])
        elif self.DRONE_MODEL == DroneModel.CF2P:
            self.MIXER_MATRIX = np.array([
                                    [0, -1,  -1],
                                    [+1, 0, 1],
                                    [0,  1,  -1],
                                    [-1, 0, 1]
                                    ])
        self.reset()

    ################################################################################

    def reset(self):
        """Resets the controller."""
        super().reset()
        
    ################################################################################

    def _compute_lqr_gain(self):
        """Linearlizes dynamics and computes the LQR Gain Matrix K."""
        
        # --- 1. Linearize Dynamics (x_dot = Ax + Bu) ---
        # State Vector x: [x, y, z, vx, vy, vz, phi, theta, psi, p, q, r] (12x1)
        # Input Vector u: [Total_Thrust_Diff, Tau_x, Tau_y, Tau_z] (4x1)
        
        A = np.zeros((12, 12))
        B = np.zeros((12, 4))

        # Position Dynamics: p_dot = v
        A[0, 3] = 1
        A[1, 4] = 1
        A[2, 5] = 1

        # Velocity Dynamics (Linearized around hover)
        # x_ddot = g * theta
        # y_ddot = -g * phi
        # z_ddot = u1 / m (linearized deviation)
        A[3, 7] = self.g
        A[4, 6] = -self.g
        
        # B Matrix for velocity (Thrust input acts on z_ddot)
        B[5, 0] = 1 / self.mass

        # Orientation Dynamics (Small angle approximation)
        # Euler rate ~= Body rate
        A[6, 9] = 1
        A[7, 10] = 1
        A[8, 11] = 1

        # Angular Velocity Dynamics (I * omega_dot = Tau)
        # p_dot = Tau_x / Ixx
        # q_dot = Tau_y / Iyy
        # r_dot = Tau_z / Izz
        B[9, 1] = 1 / self.Ixx
        B[10, 2] = 1 / self.Iyy
        B[11, 3] = 1 / self.Izz

        # --- 2. Define Weights Q and R ---
        # Adjust these weights to tune performance
        # Q penalizes state error, R penalizes control effort
        
        Q = np.identity(12)
        
        # Position weights (High to ensure good tracking)
        Q[0,0] = 800000   # x
        Q[1,1] = 800000  # y                
        Q[2,2] = 100000   # z
        
        # Velocity weights
        Q[3,3] = 2000    # vx
        Q[4,4] = 10000    # vy
        Q[5,5] = 200   # vz
        
        # Attitude weights (Medium to keep it stable but allow tilting)
        Q[6,6] = 4000   # phi
        Q[7,7] = 4000    # theta
        Q[8,8] = 4000   # psi
        
        # Angular rate weights
        Q[9,9] = 100    # p
        Q[10,10] = 100   # q
        Q[11,11] = 100  # r

        R = np.identity(4)
        # Thrust penalty
        R[0,0] = 100.0
        # Torque penalties
        R[1,1] = 100.0
        R[2,2] = 100.0
        R[3,3] = 100.0

        # --- 3. Solve Riccati Equation ---
        P = solve_continuous_are(A, B, Q, R)

        # --- 4. Compute K ---
        # K = inv(R) * B.T * P
        K = np.linalg.inv(R) @ B.T @ P
        
        print("LQR Gain Computed.")
        return K

    ################################################################################

    def computeControl(self,
                       control_timestep,
                       cur_pos,
                       cur_quat,
                       cur_vel,
                       cur_ang_vel,
                       target_pos,
                       target_rpy=np.zeros(3),
                       target_vel=np.zeros(3),
                       target_rpy_rates=np.zeros(3),
                       target_acc=np.zeros(3)
                       ):
        """Computes the LQR control action (RPMs)."""
        self.control_counter += 1

        # --- 1. Prepare State Vectors ---
        
        # Current State
        cur_rpy = Rotation.from_quat(cur_quat).as_euler('xyz', degrees=False)
        x_cur = np.hstack([cur_pos, cur_vel, cur_rpy, cur_ang_vel]) # Shape (12,)
        
        # Desired State
        # Note: LQR linear tracking usually assumes small angles (0) for the reference 
        # unless we explicitly solve for the feedforward roll/pitch. 
        # Standard hover-linearization sets target roll/pitch to 0.
        x_des = np.hstack([target_pos, target_vel, target_rpy, target_rpy_rates]) # Shape (12,)
        
        # --- 2. Calculate Control Input ---
        # u = u_ff - K * (x - x_des)
        # Feedforward: We need to counteract gravity (mg)
        
        u_ff = np.array([self.mass * self.g, 0, 0, 0])
        
        # State Error
        state_error = x_cur - x_des
        
        # Handle Angle Wrapping for Yaw (critical for continuous rotation)
        state_error[8] = (state_error[8] + np.pi) % (2 * np.pi) - np.pi
        
        # Compute Control Input (u is [Thrust_force, Torque_x, Torque_y, Torque_z])
        u_opt = u_ff - (self.K @ state_error)
        
        # --- 3. Mixing and Output ---
        
        thrust_force = u_opt[0]
        target_torques = u_opt[1:] # [Tx, Ty, Tz]
        
        # Clip torques for safety (optional, similar to PID)
        target_torques = np.clip(target_torques, -3200, 3200) # Values based on PID tuning
        
        # Convert to PWM
        # PWM = thrust + mixer * torques
        # Note: MIXER_MATRIX maps torques to motor differences
        # We need to map Force (Newtons) -> PWM_base first? 
        # No, the code uses PWM units. We need to convert Force -> PWM.
        
        # In DSLPID: thrust_pwm = (sqrt(force/k) - const)/scale
        # But here we do mixing in PWM space.
        
        # Convert total thrust force to equivalent PWM units (approximate)
        # Using the inverse of the formula in DSLPID
        # force = k * (scale * pwm + const)^2
        # pwm = (sqrt(force / k) - const) / scale
        
        # NOTE: self.KF is defined in BaseControl (usually 3.16e-10)
        # We assume 4 rotors share the load roughly equally for the conversion
        # This conversion is non-linear. The LQR outputs FORCE.
        
        if thrust_force < 0:
            thrust_force = 0
            
        # Calculate base PWM from total thrust
        # 4 * KF * RPM^2 = Thrust
        # RPM = scale * PWM + const
        # So: PWM = (sqrt(Thrust / (4*KF)) - const) / scale
        
        pwm_base = (math.sqrt(thrust_force / (4 * self.KF)) - self.PWM2RPM_CONST) / self.PWM2RPM_SCALE
        
        # The mixer matrix in DSLPID assumes `pwm = T_base + M * tau`.
        # However, M * tau in DSLPID mixes PWM units directly? 
        # Let's look at DSLPID lines 270: `pwm = thrust + np.dot(self.MIXER_MATRIX, target_torques)`
        # In DSLPID, `thrust` passed to `_dslPIDAttitudeControl` IS in PWM units.
        # But `target_torques` calculated there seem to be in PWM-diff units (gains are very high).
        
        # LQR outputs physical torques (N*m). We need to convert N*m to PWM difference.
        # This is tricky without a direct torque->PWM constant. 
        # A common approximation is that Torque ~ PWM_diff.
        # We will apply a scaling factor to the LQR torque output to match PWM magnitude.
        # Or, ideally, we assume the LQR 'R' matrix handles the scaling.
        # Given the DSLPID gains (Kp_att ~ 100,000), the conversion factor is large.
        
        # Heuristic: Simple scaling to map N*m to PWM-diff. 
        # Based on typical Crazyflie parameters:
        # Max torque ~ 10^-2 Nm. Max PWM diff ~ 60000. Ratio ~ 6e6.
        # We will leave the raw output and rely on the large Mixer + R tuning.
        # However, strictly physically: Torque = k_m * RPM^2. 
        # We will apply a scaling factor `TORQUE_2_PWM_CONSTANT`.
        
        TORQUE_2_PWM_CONSTANT = 7000 # Tunable parameter to map Nm to PWM steps
        
        pwm_mix = pwm_base + np.dot(self.MIXER_MATRIX, target_torques * TORQUE_2_PWM_CONSTANT)
        
        # Clip to motor limits
        pwm_out = np.clip(pwm_mix, self.MIN_PWM, self.MAX_PWM)

        # Convert back to RPM for the simulation
        rpm_out = self.PWM2RPM_SCALE * pwm_out + self.PWM2RPM_CONST
        
        # Return expected tuple: (rpm, pos_error, yaw_error/debug)
        # The third return value in DSLPID is "computed_target_rpy". 
        # We can just return the target RPY for logging.
        return rpm_out, state_error[0:3], target_rpy