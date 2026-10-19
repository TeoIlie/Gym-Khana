import numpy as np

from ..track import Raceline, Track

# Reset option columns in array order, also the dict-form keys. KS rows use the first 5, ST/STP/STD the first 7,
# and STD with wheel speeds all 9.
RESET_COLUMNS = {
    "poses": ("x", "y", "yaw"),
    "states": ("x", "y", "delta", "v", "yaw", "yaw_rate", "slip_angle", "omega_f", "omega_r"),
    "frenet_states": ("s", "ey", "delta", "v", "ephi", "yaw_rate", "slip_angle", "omega_f", "omega_r"),
}

# Dict-form keys with no natural zero; all others default to 0
RESET_REQUIRED = {
    "poses": {"x", "y", "yaw"},
    "states": {"x", "y", "yaw"},
    "frenet_states": {"s"},
}

# Columns of a states / frenet_states row that hold the pose: x, y, yaw / s, ey, ephi
POSE_COLUMNS = [0, 1, 4]


def sample_around_waypoint(
    reference_line: Raceline,
    waypoint_id: int,
    n_agents: int,
    min_dist: float,
    max_dist: float,
    move_laterally: bool = True,
) -> np.ndarray:
    """
    Compute n poses around a given waypoint in the track.
    It iteratively samples the next agent within a distance range from the previous one.

    Args:
        - track: the track object
        - waypoint_id: the id of the first waypoint from which start the sampling
        - n_agents: the number of agents
        - min_dist: the minimum distance between two consecutive agents
        - max_dist: the maximum distance between two consecutive agents
        - move_laterally: if True, the agents are sampled on the left/right of the track centerline
    """
    current_wp_id = waypoint_id
    n_waypoints = reference_line.n

    poses = []
    rnd_sign = (
        np.random.choice([-1.0, 1.0]) if move_laterally else 0.0
    )  # random sign to sample lateral position (left/right)
    for i in range(n_agents):
        # compute pose from current wp_id
        wp = [
            reference_line.xs[current_wp_id],
            reference_line.ys[current_wp_id],
        ]
        next_wp_id = (current_wp_id + 1) % n_waypoints
        next_wp = [
            reference_line.xs[next_wp_id],
            reference_line.ys[next_wp_id],
        ]
        theta = np.arctan2(next_wp[1] - wp[1], next_wp[0] - wp[0])

        x, y = wp[0], wp[1]
        if n_agents > 1:
            lat_offset = rnd_sign * (-1.0) ** i * (1.0 / n_agents)
            x += lat_offset * np.cos(theta + np.pi / 2)
            y += lat_offset * np.sin(theta + np.pi / 2)

        pose = np.array([x, y, theta])
        poses.append(pose)
        # find id of next waypoint which has mind <= dist <= maxd
        first_id, interval_len = (
            None,
            None,
        )  # first wp id with dist > mind, len of the interval btw first/last wp
        pnt_id = current_wp_id  # moving pointer to scan the next waypoints
        dist = 0.0
        while dist <= max_dist:
            # sanity check
            if pnt_id > n_waypoints - 1:
                pnt_id = 0
            # increment distance
            x_diff = reference_line.xs[pnt_id] - reference_line.xs[pnt_id - 1]
            y_diff = reference_line.ys[pnt_id] - reference_line.ys[pnt_id - 1]
            dist = dist + np.linalg.norm([y_diff, x_diff])  # approx distance by summing linear segments
            # look for sampling interval
            if first_id is None and dist >= min_dist:  # not found first id yet
                first_id = pnt_id
                interval_len = 0
            if first_id is not None and dist <= max_dist:  # found first id, increment interval length
                interval_len += 1
            pnt_id += 1
        # sample next waypoint
        current_wp_id = (first_id + np.random.randint(0, interval_len + 1)) % (n_waypoints)

    return np.array(poses)


def sample_around_pose(
    pose: np.ndarray,
    n_agents: int,
    min_dist: float,
    max_dist: float,
) -> np.ndarray:
    """
    Compute n poses around a given pose.
    It iteratively samples the next agent within a distance range from the previous one.
    Note: no guarantee that the agents are on the track nor that they are not colliding with the environment.

    Args:
        - pose: the initial pose
        - n_agents: the number of agents
        - min_dist: the minimum distance between two consecutive agents
        - max_dist: the maximum distance between two consecutive agents
    """
    current_pose = pose

    poses = []
    for i in range(n_agents):
        x, y, theta = current_pose
        pose = np.array([x, y, theta])
        poses.append(pose)
        # sample next pose
        dist = np.random.uniform(min_dist, max_dist)
        theta = np.random.uniform(-np.pi, np.pi)
        x += dist * np.cos(theta)
        y += dist * np.sin(theta)
        current_pose = np.array([x, y, theta])

    return np.array(poses)


def frenet_to_states(track: Track, frenet_states: np.ndarray) -> np.ndarray:
    """Convert a ``frenet_states`` array to a ``states`` array.

    Args:
        track: Track whose active centerline is the Frenet frame.
        frenet_states: ``(num_agents, n)`` array with columns ``RESET_COLUMNS["frenet_states"]``. ``s`` wraps to
            one lap; ``ey`` is positive to the left.

    Returns:
        A copy with the ``POSE_COLUMNS`` converted from ``s, ey, ephi`` to ``x, y, yaw``.
    """
    states = np.array(frenet_states, dtype=float)  # copy, so the input is not mutated
    length = track.centerline.spline.s[-1]
    for row in states:
        s, ey, ephi = row[POSE_COLUMNS]
        # calc_position does not wrap s, so fold it into one lap
        row[POSE_COLUMNS] = track.frenet_to_cartesian(s % length, ey=ey, ephi=ephi)
    return states


def reset_dict_to_array(option: str, values: dict, widths: tuple[int, ...], num_agents: int) -> np.ndarray:
    """Convert a reset option's dict form to a ``(num_agents, width)`` array.

    Missing columns are 0. The width is the narrowest of ``widths`` covering the given keys, so leaving out
    ``omega_f, omega_r`` gives a 7-wide row whose wheel speeds STD derives from ``v``.

    Args:
        option: ``"poses"``, ``"states"``, or ``"frenet_states"``.
        values: Column name to a scalar (shared by all agents) or ``num_agents`` values.
        widths: Row widths the model accepts.
        num_agents: Number of rows.

    Raises:
        ValueError: On unknown, missing, or unsupported keys, half-given wheel speeds, or a wrong-length value.
    """
    columns = RESET_COLUMNS[option]
    index = {name: i for i, name in enumerate(columns)}
    unknown = values.keys() - index.keys()
    if unknown:
        raise ValueError(f"Unknown '{option}' keys {sorted(unknown)}; valid keys are {list(columns)}.")
    missing = RESET_REQUIRED[option] - values.keys()
    if missing:
        raise ValueError(f"'{option}' needs {sorted(missing)}; other keys default to 0. Valid keys: {list(columns)}.")
    if ("omega_f" in values) != ("omega_r" in values):
        raise ValueError(f"'{option}' needs omega_f and omega_r together, or neither to derive them from v.")

    min_width = max(index[key] for key in values) + 1
    width = min((w for w in widths if w >= min_width), default=None)
    if width is None:
        too_wide = [key for key in values if index[key] >= max(widths)]
        raise ValueError(f"'{option}' keys {too_wide} are not supported by this model (row widths {widths}).")

    array = np.zeros((num_agents, width))
    for key, value in values.items():
        try:
            array[:, index[key]] = value  # broadcasts a scalar, length-checks a sequence
        except (ValueError, TypeError) as ex:
            raise ValueError(
                f"'{option}' key {key!r} must be a scalar or have num_agents={num_agents} values, got {value!r}."
            ) from ex
    return array
