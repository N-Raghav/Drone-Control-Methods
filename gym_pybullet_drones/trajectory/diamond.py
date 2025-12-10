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


def diamond(t, tf=8):
    """
    Generate the desired state of a drone following a diamond-shaped trajectory.

    The function computes the drone's position, velocity, and acceleration at
    any given time 't' while following a diamond-shaped trajectory.

    Parameters:
        t (float): Current time (in seconds).
        tfinal (float): Total trajectory duration.

    Returns:
        desired_state (dict):
            - 'pos'   (np.ndarray, shape (3,)): Desired position [x, y, z].
            - 'vel'   (np.ndarray, shape (3,)): Desired velocity [vx, vy, vz].
            - 'acc'   (np.ndarray, shape (3,)): Desired acceleration [ax, ay, az].
            - 'jerk'  (np.ndarray, shape (3,)): Desired jerk (set to zero).
            - 'yaw'   (float): Desired yaw angle (set to zero).
            - 'yawdot' (float): Desired yaw rate (set to zero).
    """
    """
    Write your code here.
    """
    # Time segments
    T1 = 2
    T2 = 2
    T3 = 2
    T4 = 2
    tf = 8.0
    if t < 0.0:
        t = 0.0
    if t > tf:
        t = tf

    # --------------------------------------------------------
    # X AXIS — 1 polynomial for entire motion (0 → 8 seconds)
    # --------------------------------------------------------
    
    x, vx, ax = polynomial_trajectory(t, tf,0.0, 0.0, 0.0,1.0, 0.0, 0.0)  
    

    # --------------------------------------------------------
    # Y-Z DIAMOND VERTICES
    # --------------------------------------------------------
    u = 1.0 / np.sqrt(2)
    P0 = np.array([ 0.0, 0.15 ])
    P1 = np.array([  u ,  u  ])
    P2 = np.array([ 0.0, 2*u ])
    P3 = np.array([ -u ,  u  ])
    P4 = np.array([ 0.0, 0.15 ])

    # --------------------------------------------------------
    # SEGMENT 1 (0–2 sec):  P0 → P1
    # --------------------------------------------------------
    if 0 <= t < 2:
        tau = t
        start, end = P0, P1

    # --------------------------------------------------------
    # SEGMENT 2 (2–4 sec): P1 → P2
    # --------------------------------------------------------
    elif 2 <= t < 4:
        tau = t - 2
        start, end = P1, P2

    # --------------------------------------------------------
    # SEGMENT 3 (4–6 sec): P2 → P3
    # --------------------------------------------------------
    elif 4 <= t < 6:
        tau = t - 4
        start, end = P2, P3

    # --------------------------------------------------------
    # SEGMENT 4 (6–8 sec): P3 → P4
    # --------------------------------------------------------
    elif 6 <= t <= 8:
        tau = t - 6
        start, end = P3, P4

    else:
        # After tf, hover at P4
        y, z = P4
        vy = vz = ay = az = 0
        pos = np.array([x, y, z])
        vel = np.array([vx, vy, vz])
        acc = np.array([ax, ay, az])
        

    # --------------------------------------------------------
    y, vy, ay = polynomial_trajectory(tau, 2.0,
                             start[0], 0.0, 0.0,
                             end[0],   0.0, 0.0)

    z, vz, az = polynomial_trajectory(tau, 2.0,
                             start[1], 0.0, 0.0,
                             end[1],   0.0, 0.0)

    pos = np.array([x, y, z])
    vel = np.array([vx, vy, vz])
    acc = np.array([ax, ay, az])

    desired_state = {
        'pos': pos,
        'vel': vel,
        'acc': acc,
        'jerk': np.array([0, 0, 0]),
        'yaw': 0,
        'yawdot': 0
    }

    return desired_state