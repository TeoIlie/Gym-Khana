import numpy as np

from ..track import Track


def frenet_state(
    track: Track,
    s: float,
    ey: float = 0.0,
    ephi: float = 0.0,
    v: float = 0.0,
    r: float = 0.0,
    beta: float = 0.0,
    delta: float = 0.0,
) -> np.ndarray:
    """Build a full-state reset row from a Frenet pose on the track centerline.

    Args:
        track: Track whose active centerline defines the Frenet frame.
        s: Arc length (m), wrapped to one lap.
        ey: Lateral offset (m), positive to the left.
        ephi: Heading offset from the track heading (rad).
        v: Speed (m/s).
        r: Yaw rate (rad/s).
        beta: Sideslip angle (rad).
        delta: Steering angle (rad).

    Returns:
        ``[x, y, delta, v, yaw, yaw_rate, slip_angle]``, the ST/STP/STD reset row.
    """
    # the spline's position lookup does not wrap
    s = s % track.centerline.spline.s[-1]
    x, y, yaw = track.frenet_to_cartesian(s, ey=ey, ephi=ephi)
    return np.array([x, y, delta, v, yaw, r, beta])


def reset_at_state(
    env,
    s: float | None = None,
    ey: float = 0.0,
    ephi: float = 0.0,
    v: float = 0.0,
    r: float = 0.0,
    beta: float = 0.0,
    delta: float = 0.0,
    seed: int | None = None,
):
    """Reset a single-agent env with the vehicle at a Frenet pose and dynamic state.

    Example: ``reset_at_state(env, s=0.0, v=4.0)`` for a race start, or
    ``reset_at_state(env, v=4.0, r=2.0, beta=0.5)`` for a recovery start.

    Args:
        env: Gym-Khana env, wrapped or unwrapped.
        s: Arc length (m). Required in race mode; defaults to ``recovery_s_init`` in recover mode.
        ey, ephi, v, r, beta, delta: See :func:`frenet_state`.
        seed: Forwarded to ``env.reset``.

    Returns:
        ``(obs, info)`` from ``env.reset``.

    Raises:
        ValueError: If the env, model, track direction, or ``s`` is unsupported.
    """
    uw = env.unwrapped
    if uw.num_agents != 1:
        raise ValueError(f"reset_at_state supports single-agent envs only, got num_agents={uw.num_agents}.")
    # raises its own error for MB
    if 7 not in uw.model.user_state_lens():
        raise ValueError(
            f"reset_at_state supports the ST, STP, and STD models, got {uw.model.name}. For KS, call "
            "env.reset(options={'states': ...}) with a 5-wide [x, y, delta, v, yaw] row."
        )
    if uw.track_direction_config == "random":
        key = "recovery_track_direction" if uw.training_mode == "recover" else "track_direction"
        raise ValueError(
            f"reset_at_state needs a fixed track direction, but {key}='random' is re-drawn on every reset. "
            f"Set {key} to 'normal' or 'reverse' in the env config."
        )

    if uw.training_mode == "recover":
        if s is None:
            s = uw.recovery_s_init
        elif s % uw.track.centerline.spline.s[-1] >= uw.recovery_s_max:
            raise ValueError(
                f"s={s} is past recovery_s_max={uw.recovery_s_max}, so the recovery episode would be truncated "
                "on its first step."
            )
    elif s is None:
        raise ValueError("reset_at_state needs s in race mode; it defaults to recovery_s_init only in recover mode.")

    state = frenet_state(uw.track, s, ey=ey, ephi=ephi, v=v, r=r, beta=beta, delta=delta)
    return env.reset(seed=seed, options={"states": state[None, :]})
