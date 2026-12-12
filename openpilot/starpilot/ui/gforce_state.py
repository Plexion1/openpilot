"""Display-only acceleration readings: how hard the car is speeding up, braking and turning.

Longitudinal acceleration is the car's own filtered aEgo. Lateral acceleration is
curvature x speed squared, using controlsd's vehicle-model curvature from the
measured steering angle. Both come from messages the UI already receives, and the
caller must qualify them for freshness and drive identity. Nothing here feeds back
into planning or control.
"""

from collections import deque
from dataclasses import dataclass
import math
from typing import Any


STANDARD_GRAVITY = 9.80665
FULL_SCALE_G = 0.6  # the outer ring; ordinary driving rarely leaves it
RINGS_G = (0.2, 0.4, 0.6)
# Far beyond what tires can deliver; anything larger is a bad sample, not a reading.
MAX_PLAUSIBLE_MPS2 = 20.0
FILTER_TAU_S = 0.15
TRAIL_NS = 1_500_000_000
TRAIL_SPACING_NS = 50_000_000
# A gap this long (paused replay, a stalled UI) restarts the filter instead of smearing across it.
MAX_STEP_NS = 500_000_000
# Peaks start once the car is really moving, so creeping and parking do not count.
PEAK_MIN_SPEED_MPS = 2.0

GENTLE_G, FIRM_G, HARSH_G = 0.15, 0.30, 0.45
GENTLE_RGB, FIRM_RGB, HARSH_RGB = (64, 220, 120), (255, 176, 32), (240, 56, 48)


def _finite(value: Any) -> float | None:
  return float(value) if (type(value) is int or type(value) is float) and math.isfinite(value) else None


@dataclass(frozen=True)
class GForceSample:
  longitudinal_mps2: float  # positive while speeding up
  lateral_mps2: float  # positive toward the left, the way the car is turning
  speed_mps: float


def observe_gforce(car_state: Any, controls_state: Any) -> GForceSample | None:
  """Inputs must already satisfy transport freshness and current-drive checks."""
  if (car_state is None or controls_state is None or getattr(car_state, "canValid", None) is not True or
      getattr(car_state, "canTimeout", None) is not False):
    return None
  acceleration = _finite(getattr(car_state, "aEgo", None))
  speed = _finite(getattr(car_state, "vEgo", None))
  curvature = _finite(getattr(controls_state, "curvature", None))
  if acceleration is None or speed is None or curvature is None or speed < 0:
    return None
  lateral = curvature * speed * speed
  if not math.isfinite(lateral) or abs(acceleration) > MAX_PLAUSIBLE_MPS2 or abs(lateral) > MAX_PLAUSIBLE_MPS2:
    return None
  return GForceSample(acceleration, lateral, speed)


@dataclass(frozen=True)
class GForceView:
  longitudinal_g: float
  lateral_g: float
  # Oldest first: (longitudinal g, lateral g, age from 0 = now to 1 = about to fade out).
  trail: tuple[tuple[float, float, float], ...] = ()
  peak_accel_g: float = 0.0
  peak_brake_g: float = 0.0
  peak_lateral_g: float = 0.0

  def __post_init__(self) -> None:
    values = (self.longitudinal_g, self.lateral_g, self.peak_accel_g, self.peak_brake_g, self.peak_lateral_g,
              *(value for point in self.trail for value in point))
    if any(type(value) not in (int, float) or not math.isfinite(value) for value in values):
      raise ValueError("G-force readings must be finite")
    if min(self.peak_accel_g, self.peak_brake_g, self.peak_lateral_g) < 0:
      raise ValueError("G-force peaks must be nonnegative")
    if any(len(point) != 3 or not 0 <= point[2] <= 1 for point in self.trail):
      raise ValueError("G-force trail ages must be normalized")

  @property
  def total_g(self) -> float:
    return math.hypot(self.longitudinal_g, self.lateral_g)


# A representative mid-corner sample for layout previews; it never reaches a live drive.
PREVIEW_VIEW = GForceView(
  longitudinal_g=-0.12, lateral_g=0.21,
  trail=tuple((-0.12 * step / 8, 0.21 * step / 8, 1 - step / 8) for step in range(8)),
  peak_accel_g=0.24, peak_brake_g=0.31, peak_lateral_g=0.27)


class GForceTracker:
  """Smooths samples and keeps a short trail and drive-scoped peaks for one display."""

  def __init__(self) -> None:
    self.reset()

  def reset(self) -> None:
    self._drive_key: tuple[int, int] | None = None
    self._last_ns: int | None = None
    self._longitudinal = 0.0
    self._lateral = 0.0
    self._filtered = False
    self._trail: deque[tuple[int, float, float]] = deque()
    self._peaks = [0.0, 0.0, 0.0]

  def step(self, sample: GForceSample | None, *, now_ns: int, drive_key: tuple[int, int] | None,
           enabled: bool) -> GForceView | None:
    if not enabled or drive_key is None or (self._last_ns is not None and now_ns < self._last_ns):
      self.reset()
      return None
    if drive_key != self._drive_key:
      self.reset()
      self._drive_key = drive_key
    if sample is None:
      # Keep peaks, but never show a stale point as if it were current.
      self._filtered = False
      self._trail.clear()
      self._last_ns = now_ns
      return None
    longitudinal, lateral = sample.longitudinal_mps2 / STANDARD_GRAVITY, sample.lateral_mps2 / STANDARD_GRAVITY
    if not self._filtered or self._last_ns is None or now_ns - self._last_ns > MAX_STEP_NS:
      self._longitudinal, self._lateral, self._filtered = longitudinal, lateral, True
    else:
      alpha = 1 - math.exp(-(now_ns - self._last_ns) / 1e9 / FILTER_TAU_S)
      self._longitudinal += (longitudinal - self._longitudinal) * alpha
      self._lateral += (lateral - self._lateral) * alpha
    self._last_ns = now_ns
    if not self._trail or now_ns - self._trail[-1][0] >= TRAIL_SPACING_NS:
      self._trail.append((now_ns, self._longitudinal, self._lateral))
    while self._trail and now_ns - self._trail[0][0] > TRAIL_NS:
      self._trail.popleft()
    if sample.speed_mps >= PEAK_MIN_SPEED_MPS:
      self._peaks[0] = max(self._peaks[0], self._longitudinal)
      self._peaks[1] = max(self._peaks[1], -self._longitudinal)
      self._peaks[2] = max(self._peaks[2], abs(self._lateral))
    trail = tuple((lon, lat, (now_ns - stamp) / TRAIL_NS) for stamp, lon, lat in self._trail)
    return GForceView(self._longitudinal, self._lateral, trail, *self._peaks)


def intensity_rgb(total_g: float) -> tuple[int, int, int]:
  """Green while gentle, amber when firm, red when harsh."""
  if total_g <= GENTLE_G:
    return GENTLE_RGB
  if total_g <= FIRM_G:
    start, end, amount = GENTLE_RGB, FIRM_RGB, (total_g - GENTLE_G) / (FIRM_G - GENTLE_G)
  elif total_g <= HARSH_G:
    start, end, amount = FIRM_RGB, HARSH_RGB, (total_g - FIRM_G) / (HARSH_G - FIRM_G)
  else:
    return HARSH_RGB
  red, green, blue = (round(a + amount * (b - a)) for a, b in zip(start, end, strict=True))
  return red, green, blue
