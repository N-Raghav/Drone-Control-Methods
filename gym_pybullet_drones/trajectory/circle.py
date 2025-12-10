import numpy as np

def polynomial_trajectory(t, tf, p0, v0, a0, pf, vf, af):
    """
    Compute a 5th-degree polynomial segment given full boundary conditions.
    """
    M = np.array([
        [1, 0, 0, 0,     0,      0],
        [0, 1, 0, 0,     0,      0],
        [0, 0, 2, 0,     0,      0],
        [1, tf, tf**2, tf**3, tf**4, tf**5],
        [0, 1, 2*tf, 3*(tf**2), 4*(tf**3), 5*(tf**4)],
        [0, 0, 2, 6*tf, 12*(tf**2), 20*(tf**3)]
    ], dtype=float)

    b = np.array([p0, v0, a0, pf, vf, af], dtype=float)
    a = np.linalg.solve(M, b)

    a0, a1, a2, a3, a4, a5 = a

    pos = a0 + a1*t + a2*t**2 + a3*t**3 + a4*t**4 + a5*t**5
    vel = a1 + 2*a2*t + 3*a3*t**2 + 4*a4*t**3 + 5*a5*t**4
    acc = 2*a2 + 6*a3*t + 12*a4*t**2 + 20*a5*t**3

    return pos, vel, acc


def circle(t, tf=15):
    T1 = 5.0   
    T2 = 5.0  
    T3 = 5.0     

    r0 = np.array([0.0, 0.0, 0.5])
    r1 = np.array([1.0, 0.0, 1.0])

    R = 1.0
    zd = 1.0

    # --------------------------
    # PHASE 1: 0–5 seconds
    # --------------------------
    if 0 <= t <= T1:
        x, vx, ax = polynomial_trajectory(t, T1, 0.0, 0.0, 0.0,1.0, 0.0, 0.0)
        y, vy, ay = polynomial_trajectory(t, T1, 0.0, 0.0, 0.0,0.0, 0.0, 0.0)
        z, vz, az = polynomial_trajectory(t, T1, 0.5, 0.0, 0.0,1.0, 0.0, 0.0)
        yaw=0.0
        yawdot=0.0


    # --------------------------
    # PHASE 2: 5–10 seconds
    # --------------------------
    elif T1 < t <= T1 + T2:
        tau = t - T1                
        theta_0 = 0.0
        theta_f = 2*np.pi    # one full circle
        theta, thetadot, thetaddot = polynomial_trajectory(tau, T2,
                                                   theta_0, 0.0, 0.0,
                                                   theta_f, 0.0, 0.0)
        x = R * np.cos(theta)
        y = R * np.sin(theta)
        z = zd

        vx = -R * np.sin(theta) * thetadot
        vy =  R * np.cos(theta) * thetadot
        vz = 0.0

        ax = -R * (np.cos(theta) * thetadot**2 + np.sin(theta) * thetaddot)
        ay = -R * (np.sin(theta) * thetadot**2 - np.cos(theta) * thetaddot)
        az = 0.0

        yaw = theta + np.pi/2.0
        yawdot = thetadot



    # --------------------------
    # PHASE 3: 10–15 seconds
    # Polynomial back to start
    # --------------------------
    elif T1 + T2 < t <= tf:
        tau = t - (T1 + T2)
        x, vx, ax = polynomial_trajectory(tau, T3, 1.0, 0.0, 0.0,0.0, 0.0, 0.0)
        y, vy, ay = polynomial_trajectory(tau, T3, 0.0, 0.0, 0.0,0.0, 0.0, 0.0)
        z, vz, az = polynomial_trajectory(tau, T3, 1.0, 0.0, 0.0,0.5, 0.0, 0.0)
        yaw=0.0
        yawdot=0.0
        
    else:
        x, y, z = r0
        vx = vy = vz = 0
        ax = ay = az = 0
        yaw = 0.0
        yawdot = 0.0

    # Combined outputs
    pos = np.array([x, y, z])
    vel = np.array([vx, vy, vz])
    acc = np.array([ax, ay, az])

    desired_state = {
        "pos": np.array([x, y, z]),
        "vel": np.array([vx, vy, vz]),
        "acc": np.array([ax, ay, az]),
        "jerk": np.zeros(3),
        "yaw": yaw,
        "yawdot": yawdot,
    }

    return desired_state
