"""Human hand biomechanics model for ArcCreate tablet play in isotropic (nx, ny) coordinates.

Coordinate conventions (1.0 unit == 1 lane width):
- Right-hand outward sign s = +1.0 (x increases laterally toward pinky side);
  Left-hand outward sign s = -1.0 (x decreases laterally toward pinky side).
- Thumb angle ``beta_in`` is measured downward from index finger, positive medially (inward):
  Left thumb theta_down in [-45 deg, +90 deg] and Right thumb theta_down in [-90 deg, +45 deg]
  both map symmetrically to ``beta_in in [-45 deg, +90 deg]``.
- Middle finger angle ``alpha_out`` is measured upward from index finger, positive laterally (outward):
  0 deg = straight above index (awkward), < 0 deg = crossed inward (unacceptable),
  +20 deg = ideal sky-over-ground sweet spot, +90 deg = horizontal side-by-side chord.
"""

from __future__ import annotations

import math
from typing import Literal

from aff_hand_analyzer.models import FingerId, HandSide

THUMB_FINGERS: tuple[FingerId, ...] = (FingerId.L0, FingerId.R0)
PRIMARY_FINGERS: tuple[FingerId, ...] = (FingerId.L1, FingerId.R1)
MIDDLE_FINGERS: tuple[FingerId, ...] = (FingerId.L2, FingerId.R2)
RING_FINGERS: tuple[FingerId, ...] = (FingerId.L3, FingerId.R3)
AUX_FINGERS_PRIMARY: tuple[FingerId, ...] = (FingerId.L0, FingerId.R0, FingerId.L2, FingerId.R2)
AUX_FINGERS_ALL: tuple[FingerId, ...] = (
    FingerId.L0,
    FingerId.R0,
    FingerId.L2,
    FingerId.R2,
    FingerId.L3,
    FingerId.R3,
)

_RAD_TO_DEG = 180.0 / math.pi
_hypot = math.hypot
_atan2 = math.atan2


def hand_sign(hand: HandSide) -> float:
    """Return lateral outward sign: -1.0 for Left, +1.0 for Right."""
    return -1.0 if hand == HandSide.L else 1.0


def thumb_down_angle_deg(
    hand: HandSide,
    index_xy: tuple[float, float],
    thumb_xy: tuple[float, float],
) -> float:
    """Return inward-positive downward angle (deg) from index to thumb."""
    s = hand_sign(hand)
    dx = thumb_xy[0] - index_xy[0]
    dy = thumb_xy[1] - index_xy[1]
    return _atan2(-s * dx, max(-dy, 1e-4)) * _RAD_TO_DEG


def middle_up_angle_deg(
    hand: HandSide,
    index_xy: tuple[float, float],
    middle_xy: tuple[float, float],
) -> float:
    """Return outward-positive upward angle (deg) from index to middle finger."""
    s = hand_sign(hand)
    dx = middle_xy[0] - index_xy[0]
    dy = middle_xy[1] - index_xy[1]
    return _atan2(s * dx, dy) * _RAD_TO_DEG


def evaluate_same_hand_pair(
    hand: HandSide,
    f_a: FingerId,
    pos_a: tuple[float, float],
    f_b: FingerId,
    pos_b: tuple[float, float],
    *,
    simultaneous: bool,
    dt_ms: int,
    weight: float,
) -> float:
    """Compute biomechanical discomfort/violation cost for two fingers on the same hand."""
    ra = f_a.role_index
    rb = f_b.role_index
    if ra == rb:
        return 0.0
    if ra > rb:
        ra, rb = rb, ra
        pos_a, pos_b = pos_b, pos_a

    if simultaneous:
        scale = 1.0
    elif dt_ms > 140:
        return 0.0
    else:
        scale = 1.0 - dt_ms / 180.0
        if scale < 0.25:
            scale = 0.25

    s = hand_sign(hand)
    pen = 0.0

    if ra == 0 and rb == 1:
        # Thumb (0) -- Index (1)
        x0, y0 = pos_a
        x1, y1 = pos_b
        dx = x0 - x1
        dy = y0 - y1
        d = _hypot(dx, dy)
        in_dx = -s * dx

        if dy > 0.12:
            pen += weight * (28.0 + 30.0 * dy)
        elif dy > -0.32:
            if y1 >= 0.60 and in_dx >= 0.50:
                # Sky-plane inward thumb reach while index is high in the sky (e.g. holding sky arc)
                pen += weight * (1.2 + 4.0 * max(0.0, dy) + 1.0 * max(0.0, in_dx - 1.0))
            elif dy <= -0.20 and in_dx >= 0.50:
                # Ground hold thumb inward of low-sky (y=0.24) index note (distinctly vertically offset)
                pen += weight * (3.5 + 10.0 * max(0.0, dy + 0.32))
            else:
                # Horizontal or near-horizontal ground/low-plane thumb-index: strongly prefer index+middle (1-2)
                pen += weight * (14.0 + 24.0 * (dy + 0.32))

        beta_in = _atan2(in_dx, max(-dy, 1e-4)) * _RAD_TO_DEG
        if beta_in < -45.0:
            ex_a = -45.0 - beta_in
            if ex_a <= 7.0:
                # Smooth transition across -45..-52 deg (still inside thumb_index pinch envelope)
                pen += weight * (0.15 * ex_a + 0.06 * ex_a * ex_a)
            else:
                ex_hi = ex_a - 7.0
                pen += weight * (4.0 + 0.65 * ex_hi + 0.03 * ex_hi * ex_hi)

        if d < 0.65:
            gap = 0.65 - d
            pen += weight * (8.0 + 24.0 * gap + 30.0 * gap * gap)
        elif d > 2.35:
            ex_d = d - 2.35
            pen += weight * (2.5 * ex_d + 4.0 * ex_d * ex_d)

    elif ra == 1 and rb == 2:
        # Index (1) -- Middle (2)
        x1, y1 = pos_a
        x2, y2 = pos_b
        dx = x2 - x1
        dy = y2 - y1
        if (not simultaneous) and abs(dx) <= 0.15 and abs(dy) <= 0.15:
            # Edge-tapping allowance for sequential 1-2 trills on the same brick
            out_dx = 0.56
            eff_dy = 0.0
            d = 0.56
        else:
            out_dx = s * dx
            eff_dy = dy
            d = _hypot(dx, dy)

        alpha_out = _atan2(out_dx, eff_dy) * _RAD_TO_DEG
        upper_lim = 124.0 if (not simultaneous and out_dx >= 0.65) else 95.0
        if alpha_out < 0.0:
            pen += weight * (24.0 + 1.4 * (-alpha_out))
        elif alpha_out < 12.0:
            pen += weight * (7.5 * (((12.0 - alpha_out) / 12.0) ** 1.5))
        elif alpha_out > upper_lim:
            ex_a = alpha_out - upper_lim
            pen += weight * (0.45 * ex_a + 0.015 * ex_a * ex_a)

        if d < 0.48:
            pen += weight * (10.0 + 25.0 * (0.48 - d))
        elif d > 1.65:
            ex_d = d - 1.65
            pen += weight * (3.0 * ex_d + 5.5 * ex_d * ex_d)

    elif ra == 1 and rb == 3:
        # Index (1) -- Ring (3)
        x1, y1 = pos_a
        x3, y3 = pos_b
        dx = x3 - x1
        dy = y3 - y1
        out_dx = s * dx
        d = _hypot(dx, dy)
        alpha_out = _atan2(out_dx, dy) * _RAD_TO_DEG
        if alpha_out < 0.0:
            pen += weight * (30.0 + 1.5 * (-alpha_out))
        elif alpha_out < 20.0:
            pen += weight * (9.0 * (((20.0 - alpha_out) / 20.0) ** 1.5))
        elif alpha_out > 105.0:
            ex_a = alpha_out - 105.0
            pen += weight * (0.50 * ex_a + 0.018 * ex_a * ex_a)

        if d < 0.80:
            pen += weight * (8.0 + 20.0 * (0.80 - d))
        elif d > 2.35:
            ex_d = d - 2.35
            pen += weight * (3.5 * ex_d + 6.0 * ex_d * ex_d)

    elif ra == 2 and rb == 3:
        # Middle (2) -- Ring (3)
        x2, y2 = pos_a
        x3, y3 = pos_b
        out_dx = s * (x3 - x2)
        dy = y3 - y2
        d = _hypot(x3 - x2, dy)
        if out_dx < 0.25:
            pen += weight * (22.0 + 26.0 * (0.25 - out_dx))
        if dy > 0.25:
            pen += weight * (10.0 + 18.0 * (dy - 0.25))
        if d < 0.40:
            pen += weight * (8.0 + 20.0 * (0.40 - d))
        elif d > 1.45:
            ex_d = d - 1.45
            pen += weight * (3.5 * ex_d + 6.0 * ex_d * ex_d)

    else:
        # Thumb (0) -- Middle (2) or Ring (3)
        x0, y0 = pos_a
        xo, yo = pos_b
        dy = y0 - yo
        in_dx = s * (xo - x0)  # positive when outer finger is outward of thumb
        d = _hypot(xo - x0, yo - y0)
        if y0 > yo + 0.05:
            pen += weight * (28.0 + 30.0 * (y0 - yo))
        elif dy > -0.20:
            if rb == 2 and in_dx >= 0.70:
                # Relaxed horizontal ground splay: thumb inward (lane 2/3) + middle outward (lane 1/4)
                pen += weight * (1.2 + 4.0 * max(0.0, dy))
            else:
                pen += weight * (8.0 + 18.0 * (dy + 0.20))
        if in_dx < -0.45:
            pen += weight * (16.0 + 18.0 * (-0.45 - in_dx))
        if d < 0.75:
            pen += weight * (8.0 + 22.0 * (0.75 - d))
        elif d > 2.75:
            ex_d = d - 2.75
            pen += weight * (2.5 * ex_d + 4.0 * ex_d * ex_d)

    return pen * scale


def is_valid_same_hand_pinch(
    hand: HandSide,
    low_xy: tuple[float, float],
    high_xy: tuple[float, float],
    pair_kind: Literal["thumb_index", "index_middle"],
) -> bool:
    """Fast feasibility check for a 2-finger same-hand chord pinch."""
    dx = high_xy[0] - low_xy[0]
    dy = high_xy[1] - low_xy[1]
    dist = _hypot(dx, dy)
    if pair_kind == "thumb_index":
        if low_xy[1] > high_xy[1] - 0.35:
            return False
        if not (0.60 <= dist <= 2.75):
            return False
        beta_in = thumb_down_angle_deg(hand, high_xy, low_xy)
        return -52.0 <= beta_in <= 95.0
    # index_middle: low_xy is index (1), high_xy is middle (2)
    if not (0.48 <= dist <= 1.80):
        return False
    alpha_out = middle_up_angle_deg(hand, low_xy, high_xy)
    return 8.0 <= alpha_out <= 98.0
