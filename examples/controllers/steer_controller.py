"""
Simple path-tracking controllers: PD on the centerline, Stanley on the centerline or raceline
"""

from typing import Any

import numpy as np

from examples.controllers.base import Controller
from train.config.env_config import get_drift_test_config

# Path-tracking controller
FRENET_N_GAIN = 1.0  # Lateral deviation gain
FRENET_U_GAIN = 0.5  # Heading error gain

# Stability controller gains
BETA_GAIN = 1.0  # Sideslip angle gain
R_GAIN = 0.5  # Yaw rate gain

# StanleyController arguments for each create_controller Stanley type.
# k: cross-track gain, k_soft: velocity softening constant [m/s], k_heading: heading error gain
STANLEY_PRESETS = {
    # Centerline, constant speed: the recovery baseline
    "stanley": {"k": 0.1, "k_soft": 0.1, "k_heading": 1.0},
    # Raceline, following the raceline velocity profile
    "stanley_race": {
        "k": 2.0,
        "k_soft": 0.1,
        "k_heading": 2.0,
        "frenet_reference": "raceline",
    },
}

# Raceline speed tracking constants
RACELINE_VX_N_POINTS = 15  # Velocity samples ahead (15 x 0.4m = 6.0m preview)
RACELINE_VX_DS = 0.4  # Spacing between velocity samples [m]
A_BRAKE = 5.0  # Deceleration assumed by the braking envelope [m/s^2], below a_max = 7.36
SPEED_SCALE = 0.5  # Derate the optimizer's profile toward the STD tire model's real limits

TARGET_SPEED = 1.5  # m/s

# config constants
LOOKAHEAD_N_POINTS = 10
LOOKAHEAD_DS = 0.3
OBS_TYPE = "drift_real"

# obs indices for state extraction
LINEAR_VEL_X_I = 0
FRENET_U_I = 2
FRENET_N_I = 3
R_I = 4
BETA_I = 5


class PDSteerController(Controller):
    """
    Path tracking controller.

    This controller minimized lateral deviation and heading error to track a path.
    """

    def __init__(
        self, Kn: float = FRENET_N_GAIN, Ku: float = FRENET_U_GAIN, target_speed: float = TARGET_SPEED, map: str = "IMS"
    ):
        self.Kn = Kn
        self.Ku = Ku
        self.target_speed = target_speed
        self.map = map

    def get_action(self, obs: np.ndarray) -> np.ndarray:
        frenet_u = obs[FRENET_U_I]
        frenet_n = obs[FRENET_N_I]
        steering_angle = self.compute_steering(frenet_n, frenet_u)
        action = np.array([[steering_angle, self.target_speed]], dtype=np.float32)

        return action

    def get_env_config(self) -> dict[str, Any]:
        return get_config(map=self.map)

    def compute_steering(self, frenet_n, frenet_u):
        steering_angle = -self.Kn * frenet_n - self.Ku * frenet_u
        return steering_angle


class PDStabilityController(Controller):
    """
    Pure Stability Controller for Vehicle Recovery

    This controller directly minimizes beta (sideslip angle) and r (yaw rate)
    to stabilize the vehicle.
    """

    def __init__(
        self, Kbeta: float = BETA_GAIN, Kr: float = R_GAIN, target_speed: float = TARGET_SPEED, map: str = "IMS"
    ):
        """
        Initialize the stability controller.

        Args:
            Kbeta: Gain for sideslip angle correction
            Kr: Gain for yaw rate correction
            target_speed: Constant target speed [m/s]
            map: Map name for environment configuration
        """
        self.Kbeta = Kbeta
        self.Kr = Kr
        self.target_speed = target_speed
        self.map = map

    def get_action(self, obs: np.ndarray) -> np.ndarray:
        beta = obs[BETA_I]
        r = obs[R_I]
        steering_angle = self.compute_steering(beta, r)
        action = np.array([[steering_angle, self.target_speed]], dtype=np.float32)

        return action

    def get_env_config(self) -> dict[str, Any]:
        return get_config(map=self.map)

    def compute_steering(self, beta: float, r: float) -> float:
        steering_angle = -self.Kbeta * beta - self.Kr * r
        return steering_angle


class StanleyController(Controller):
    """
    Stanley path tracking controller with speed-adaptive cross-track error correction.

    Developed at Stanford University, this controller combines heading error
    with speed-adaptive cross-track error correction, for aggressive low-speed corrections
    and gentle high-speed corrections:
        δ = k_heading * θ_e + arctan(k * e / (|v| + k_soft))

    By default it tracks the centerline at constant ``target_speed``. With
    ``frenet_reference="raceline"`` it tracks the raceline instead, and follows the raceline's
    precomputed velocity profile (the ``raceline_vxs`` observation) in place of target_speed.
    STANLEY_PRESETS holds the named variants.

    Tuning:
    - Heading error correction (k_heading): How aggressively to align with path
    - Cross-track correction (k): How aggressively to correct lateral deviation
    - Braking envelope (a_brake): How early to start slowing for upcoming corners
    - Profile derating (speed_scale): How much of the optimizer's profile the tires can hold
    """

    def __init__(
        self,
        k: float,
        k_soft: float,
        k_heading: float,
        target_speed: float = TARGET_SPEED,
        map: str = "IMS",
        frenet_reference: str = "centerline",
        a_brake: float = A_BRAKE,
        speed_scale: float = SPEED_SCALE,
        raceline_vx_n_points: int = RACELINE_VX_N_POINTS,
        raceline_vx_ds: float = RACELINE_VX_DS,
    ):
        """
        Initialize the Stanley controller.

        Args:
            k: Cross-track gain
            k_soft: Velocity softening constant [m/s]
            k_heading: Heading error gain
            target_speed: Constant target speed [m/s], used when tracking the centerline
            map: Map name for environment configuration
            frenet_reference: Line to track, "centerline" or "raceline". "raceline" also tracks the
                raceline velocity profile instead of target_speed
            a_brake: Deceleration assumed by the braking envelope [m/s^2]
            speed_scale: Multiplier applied to the raceline profile
            raceline_vx_n_points: Velocity samples ahead in the observation
            raceline_vx_ds: Spacing between velocity samples [m]
        """
        self.k = k
        self.k_soft = k_soft
        self.k_heading = k_heading
        self.target_speed = target_speed
        self.map = map
        self.frenet_reference = frenet_reference
        self.a_brake = a_brake
        self.speed_scale = speed_scale
        self.raceline_vx_n_points = raceline_vx_n_points
        self.raceline_vx_ds = raceline_vx_ds

    def get_action(self, obs: np.ndarray) -> np.ndarray:
        vx = obs[LINEAR_VEL_X_I]
        heading_error = obs[FRENET_U_I]
        cross_track_error = obs[FRENET_N_I]
        steering_angle = self.compute_steering(vx, heading_error, cross_track_error)
        speed = self.compute_speed(obs)
        action = np.array([[steering_angle, speed]], dtype=np.float32)

        return action

    def get_env_config(self) -> dict[str, Any]:
        return get_config(
            obs_type="drift_real_vref" if self.frenet_reference == "raceline" else OBS_TYPE,
            map=self.map,
            frenet_reference=self.frenet_reference,
            raceline_vx_n_points=self.raceline_vx_n_points,
            raceline_vx_ds=self.raceline_vx_ds,
        )

    def compute_speed(self, obs: np.ndarray) -> float:
        """
        Compute the commanded speed for this step.

        The raceline velocity window is the tail of the drift_real_vref observation.
        """
        if self.frenet_reference != "raceline":
            return self.target_speed

        return self.compute_reference_speed(obs[-self.raceline_vx_n_points :])

    def compute_reference_speed(self, velocity_window: np.ndarray) -> float:
        """
        Reduce the raceline velocity window to a single speed command.

        Taking window[0] alone would brake too late: the profile drops faster than the car can
        decelerate, so the reference must already be low enough to reach every point ahead. The
        braking envelope enforces exactly that:

            v_ref = min_i sqrt(v_i^2 + 2 * a_brake * s_i)

        where s_i is the distance to sample i. A point that is slow but far away relaxes to a high
        bound; a point that is slow and near dominates the minimum.

        No cos(beta) correction is applied. The raceline's vx_mps is a path speed, and under
        'speed' control the sim's inner P controller compares the command against the STD state's
        total velocity magnitude (v_x = v*cos(beta), v_y = v*sin(beta)) - already the same
        quantity. The correction would be needed under 'accl' control, where the error would be
        computed here against the body-frame linear_vel_x.
        """
        distances = np.arange(len(velocity_window), dtype=np.float64) * self.raceline_vx_ds
        feasible = np.sqrt(np.square(velocity_window, dtype=np.float64) + 2.0 * self.a_brake * distances)

        return float(self.speed_scale * np.min(feasible))

    def compute_steering(self, vx: float, heading_error: float, cross_track_error: float) -> float:
        """
        Compute Stanley steering control law
        """
        # Independent heading error correction
        heading_term = self.k_heading * heading_error

        # Speed-adaptive cross-track correction with natural saturation
        cross_track_term = np.arctan(self.k * cross_track_error / (abs(vx) + self.k_soft))

        # Combine with separate gains
        steering_angle = -heading_term - cross_track_term

        return steering_angle


def get_config(
    obs_type=OBS_TYPE,
    lookahead_n_points=LOOKAHEAD_N_POINTS,
    lookahead_ds=LOOKAHEAD_DS,
    map="Drift",
    frenet_reference="centerline",
    raceline_vx_n_points=RACELINE_VX_N_POINTS,
    raceline_vx_ds=RACELINE_VX_DS,
):
    """
    Helper function to create steering controlelrs

    frenet_reference selects the path to track by setting which line frenet_u/frenet_n are
    measured against. "raceline" requires a map that ships a <map>_raceline.csv.

    raceline_vx_n_points/raceline_vx_ds size the raceline velocity window, which only the
    "drift_real_vref" observation type includes.
    """
    config = get_drift_test_config()
    config["map"] = map
    config["control_input"] = ["speed", "steering_angle"]
    config["observation_config"] = {"type": obs_type, "frenet_reference": frenet_reference}
    config["normalize_act"] = False
    config["normalize_obs"] = False
    config["predictive_collision"] = False
    config["wall_deflection"] = False
    config["render_lookahead_curvatures"] = True
    config["render_track_lines"] = True
    config["debug_frenet_projection"] = False
    config["lookahead_n_points"] = lookahead_n_points
    config["lookahead_ds"] = lookahead_ds
    config["raceline_vx_n_points"] = raceline_vx_n_points
    config["raceline_vx_ds"] = raceline_vx_ds
    config["record_obs_min_max"] = False
    config["render_arc_length_annotations"] = True
    config["track_direction"] = "normal"
    return config
