"""Driving model confidence for the Large UI confidence widget.

Confidence is the stock measure the Small UI's ball uses: the chance the model
expects neither a steering override nor a brake disengagement in its horizon,
(1 - max brakeDisengageProbs) * (1 - max steerOverrideProbs). The widget also
shows both halves, so a driver can see whether steering or braking is the doubt.
Display only: nothing here feeds back into planning or control.
"""

from collections import deque
from dataclasses import dataclass
import math
from typing import Any

CONFIDENT = 0.5  # the stock ball's thresholds, so both UIs agree
CAUTIOUS = 0.2
FILTER_TAU_S = 0.25
HISTORY_NS = 12_000_000_000
HISTORY_SPACING_NS = 250_000_000
MAX_STEP_NS = 500_000_000

CONFIDENT_RGB = (0, 232, 150)
CAUTIOUS_RGB = (255, 170, 0)
UNSURE_RGB = (255, 48, 64)


@dataclass(frozen=True)
class ConfidenceSample:
  steer: float  # 1 - the largest predicted steering override probability
  brake: float  # 1 - the largest predicted brake disengagement probability


def _certainty(values: Any) -> float | None:
  probabilities = [float(value) for value in values]
  if not probabilities or any(not math.isfinite(value) or not 0 <= value <= 1 for value in probabilities):
    return None
  return 1 - max(probabilities)


def observe_confidence(model: Any | None) -> ConfidenceSample | None:
  """One modelV2 frame's confidence halves, or None when the frame carries no usable prediction."""
  if model is None:
    return None
  try:
    predictions = model.meta.disengagePredictions
    steer, brake = _certainty(predictions.steerOverrideProbs), _certainty(predictions.brakeDisengageProbs)
  except (AttributeError, TypeError, ValueError, OverflowError):
    return None
  return None if steer is None or brake is None else ConfidenceSample(steer, brake)


def _fraction(value: Any) -> bool:
  return type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1


@dataclass(frozen=True)
class ConfidenceView:
  steer: float
  brake: float
  history: tuple[float, ...] = ()  # overall confidence, oldest first, one point per HISTORY_SPACING_NS

  def __post_init__(self) -> None:
    if not all(_fraction(value) for value in (self.steer, self.brake, *self.history)):
      raise ValueError("Confidence values must be fractions")

  @property
  def overall(self) -> float:
    return self.steer * self.brake


# A representative engaged reading for layout previews; it never reaches a live drive.
PREVIEW_VIEW = ConfidenceView(
  steer=0.93, brake=0.92,
  history=tuple(round(min(0.97, 0.80 + 0.12 * math.sin(step / 5) + (-0.38 if 30 <= step <= 33 else 0)), 3) for step in range(48)))


class ConfidenceTracker:
  """Smooths model confidence and keeps a short history for one display."""

  def __init__(self) -> None:
    self.reset()

  def reset(self) -> None:
    self._drive_key: tuple[int, int] | None = None
    self._last_ns: int | None = None
    self._steer = self._brake = 1.0
    self._filtered = False
    self._history: deque[tuple[int, float]] = deque()

  def step(self, sample: ConfidenceSample | None, *, now_ns: int, drive_key: tuple[int, int] | None,
           enabled: bool) -> ConfidenceView | None:
    if not enabled or drive_key is None or (self._last_ns is not None and now_ns < self._last_ns):
      self.reset()
      return None
    if drive_key != self._drive_key:
      self.reset()
      self._drive_key = drive_key
    if sample is None:
      # A stale or invalid model frame shows nothing rather than an old reading.
      self._filtered = False
      self._history.clear()
      self._last_ns = now_ns
      return None
    if not self._filtered or self._last_ns is None or now_ns - self._last_ns > MAX_STEP_NS:
      self._steer, self._brake, self._filtered = sample.steer, sample.brake, True
    else:
      alpha = 1 - math.exp(-(now_ns - self._last_ns) / 1e9 / FILTER_TAU_S)
      self._steer += (sample.steer - self._steer) * alpha
      self._brake += (sample.brake - self._brake) * alpha
    self._last_ns = now_ns
    if not self._history or now_ns - self._history[-1][0] >= HISTORY_SPACING_NS:
      self._history.append((now_ns, self._steer * self._brake))
    while self._history and now_ns - self._history[0][0] > HISTORY_NS:
      self._history.popleft()
    return ConfidenceView(self._steer, self._brake, tuple(value for _, value in self._history))


def level_rgb(value: float) -> tuple[int, int, int]:
  return CONFIDENT_RGB if value > CONFIDENT else CAUTIOUS_RGB if value > CAUTIOUS else UNSURE_RGB


def level_label(value: float) -> str:
  return "CONFIDENT" if value > CONFIDENT else "CAUTIOUS" if value > CAUTIOUS else "UNSURE"
