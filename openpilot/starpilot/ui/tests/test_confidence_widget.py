"""Model confidence widget: observation, tracking, presentation, registry, snapshot and native rendering."""

import copy
import io
import json
import math
from dataclasses import replace
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest

from openpilot.starpilot.ui.confidence_state import (CAUTIOUS_RGB, CONFIDENT_RGB, HISTORY_NS, MAX_STEP_NS, PREVIEW_VIEW, UNSURE_RGB,
                                                     ConfidenceSample, ConfidenceTracker, ConfidenceView, level_label, level_rgb,
                                                     observe_confidence)
from openpilot.starpilot.ui.onroad_customization import (ANCHOR_SHIFT, CONFIDENCE_WIDGET, DEFAULT_WIDGET_ORDER, NATIVE_ONLY_WIDGETS,
                                                         OPTIONAL_WIDGETS, PROFILES, RUNTIME_PREVIEW_WIDGETS, customization_metadata,
                                                         default_document, validate_document)

MS = 1_000_000
DRIVE = (1, 1)


def model(brake=(0.05, 0.1), steer=(0.02, 0.08)):
  return NS(meta=NS(disengagePredictions=NS(brakeDisengageProbs=list(brake), steerOverrideProbs=list(steer))))


class TestObservation:
  def test_halves_are_one_minus_the_worst_predicted_probability(self):
    sample = observe_confidence(model())
    assert sample is not None and (sample.steer, sample.brake) == pytest.approx((0.92, 0.9))

  def test_overall_matches_the_stock_ball(self):
    from openpilot.starpilot.ui.runtime_snapshot import _model_confidence
    message = model(brake=(0.3, 0.1), steer=(0.2,))
    sample = observe_confidence(message)
    assert sample is not None
    assert ConfidenceView(sample.steer, sample.brake).overall == pytest.approx(_model_confidence(message))

  @pytest.mark.parametrize('message', [
    None, NS(), NS(meta=NS()), model(brake=()), model(steer=()), model(brake=(math.nan,)), model(steer=(1.5,)),
    model(brake=(-0.1,)), model(steer=('x',)),
  ])
  def test_missing_or_invalid_predictions_show_nothing(self, message):
    assert observe_confidence(message) is None


STEADY = ConfidenceSample(0.9, 0.9)


class TestTracker:
  def step(self, tracker, ns, sample=STEADY, drive=DRIVE, enabled=True):
    return tracker.step(sample, now_ns=ns, drive_key=drive, enabled=enabled)

  def test_first_sample_is_immediate_then_smoothed(self):
    tracker = ConfidenceTracker()
    first = self.step(tracker, 0)
    assert first is not None and first.overall == pytest.approx(0.81)
    view = self.step(tracker, 50 * MS, ConfidenceSample(0.1, 0.9))
    assert view is not None and 0.1 < view.steer < 0.9

  def test_history_is_spaced_bounded_and_oldest_first(self):
    tracker = ConfidenceTracker()
    view = None
    for index in range(200):
      view = self.step(tracker, index * 100 * MS, ConfidenceSample(1.0 if index < 150 else 0.2, 1.0))
    assert view is not None
    assert 40 <= len(view.history) <= HISTORY_NS // (250 * MS) + 1
    assert view.history[0] == pytest.approx(1.0) and view.history[-1] < 0.5

  def test_stale_model_hides_the_reading_and_history(self):
    tracker = ConfidenceTracker()
    self.step(tracker, 0)
    assert self.step(tracker, 50 * MS, None) is None
    view = self.step(tracker, 100 * MS, ConfidenceSample(0.5, 0.5))
    assert view is not None and view.history == (pytest.approx(0.25),)

  def test_disabled_new_drive_and_backwards_time_reset(self):
    tracker = ConfidenceTracker()
    self.step(tracker, 0)
    assert self.step(tracker, 50 * MS, enabled=False) is None
    assert self.step(tracker, 100 * MS, drive=None) is None
    self.step(tracker, 200 * MS, ConfidenceSample(0.2, 1.0))
    restarted = self.step(tracker, 250 * MS, ConfidenceSample(1.0, 1.0), drive=(1, 2))
    assert restarted is not None and restarted.steer == 1.0 and len(restarted.history) == 1
    assert self.step(tracker, 100 * MS) is None

  def test_long_gap_restarts_the_filter(self):
    tracker = ConfidenceTracker()
    self.step(tracker, 0, ConfidenceSample(0.1, 0.1))
    view = self.step(tracker, MAX_STEP_NS + 1, ConfidenceSample(0.9, 0.9))
    assert view is not None and view.steer == 0.9


class TestPresentation:
  def test_levels_use_the_stock_thresholds(self):
    assert level_rgb(0.9) == CONFIDENT_RGB and level_label(0.9) == "CONFIDENT"
    assert level_rgb(0.5) == CAUTIOUS_RGB and level_label(0.3) == "CAUTIOUS"
    assert level_rgb(0.2) == UNSURE_RGB and level_label(0.0) == "UNSURE"

  def test_mode_follows_engagement_and_override(self):
    from openpilot.starpilot.ui.onroad_confidence import confidence_mode, percent_text
    assert confidence_mode(NS(model_confidence_overriding=True, model_confidence_engaged=True, lateral_active=True)) == "override"
    assert confidence_mode(NS(model_confidence_overriding=False, model_confidence_engaged=False, lateral_active=True)) == "engaged"
    assert confidence_mode(NS(model_confidence_overriding=False, model_confidence_engaged=False, lateral_active=False)) == "standby"
    assert percent_text(0.855) == "86%" and percent_text(1.0) == "100%"

  @pytest.mark.parametrize('fields', [{'steer': 1.1}, {'brake': -0.1}, {'steer': math.nan}, {'history': (0.5, 2.0)},
                                      {'history': (True,)}])
  def test_view_rejects_invalid_values(self, fields):
    with pytest.raises(ValueError):
      replace(ConfidenceView(0.9, 0.9), **fields)

  def test_onroad_state_accepts_only_a_view(self):
    from openpilot.starpilot.ui.onroad_state import OnroadState, SpeedLimitObservation
    state = OnroadState(engaged=True, camera_available=False, speed_mps=10., cruise_kph=None,
                        speed_limit=SpeedLimitObservation(), confidence=PREVIEW_VIEW)
    assert state.confidence is PREVIEW_VIEW
    with pytest.raises(ValueError):
      replace(state, confidence=0.9)  # type: ignore[arg-type]

  def test_preview_sample_is_valid_and_shows_a_dip(self):
    assert isinstance(PREVIEW_VIEW, ConfidenceView) and PREVIEW_VIEW.overall > 0.5
    assert len(PREVIEW_VIEW.history) == 48 and min(PREVIEW_VIEW.history) < 0.5 < max(PREVIEW_VIEW.history)


class TestRegistry:
  def test_large_only_optional_centered_and_off_by_default(self):
    assert CONFIDENCE_WIDGET in PROFILES['large']['widgets'] and CONFIDENCE_WIDGET not in PROFILES['compact']['widgets']
    assert CONFIDENCE_WIDGET in OPTIONAL_WIDGETS and CONFIDENCE_WIDGET in DEFAULT_WIDGET_ORDER['large']
    assert CONFIDENCE_WIDGET in RUNTIME_PREVIEW_WIDGETS['large'] and ANCHOR_SHIFT[CONFIDENCE_WIDGET] == .5
    assert default_document()['layouts']['large'][CONFIDENCE_WIDGET]['enabled'] is False
    assert customization_metadata()['profiles']['large']['widgets'][CONFIDENCE_WIDGET]['note']

  def test_documents_saved_before_the_widget_gain_it_turned_off(self):
    document = default_document()
    del document['layouts']['large'][CONFIDENCE_WIDGET]
    migrated = validate_document(copy.deepcopy(document))
    assert migrated['layouts']['large'][CONFIDENCE_WIDGET]['enabled'] is False

  def test_starport_projection_leaves_it_on_the_comma_screen(self):
    from openpilot.starpilot.system.starport.projection_layout import layout_metadata_for_viewport
    metadata = layout_metadata_for_viewport((1920, 1080))
    assert CONFIDENCE_WIDGET in NATIVE_ONLY_WIDGETS
    assert CONFIDENCE_WIDGET not in metadata['widgets'] and CONFIDENCE_WIDGET not in metadata['widgetOrder']
    assert CONFIDENCE_WIDGET not in metadata['runtimePreviewWidgets']


class TestSnapshot:
  def build(self, enabled, profile='large', message=None):
    from openpilot.starpilot.ui.runtime_snapshot import RuntimeSnapshotAdapter
    from openpilot.starpilot.ui.shell import ShellMode
    from openpilot.starpilot.ui.tests.test_runtime_snapshot import NOW, ui_fake
    ui = ui_fake()
    ui.sm.put('modelV2', model() if message is None else message)
    document = default_document()
    document['layouts']['large'][CONFIDENCE_WIDGET]['enabled'] = enabled
    with patch('openpilot.starpilot.ui.runtime_snapshot.read_customization', return_value=document):
      return RuntimeSnapshotAdapter(ui).build(ShellMode.ONROAD, now_ns=NOW, stopped_timer_profile=profile).onroad

  def test_enabled_large_widget_reads_the_model(self):
    view = self.build(True).confidence
    assert view is not None and view.steer == pytest.approx(0.92) and view.brake == pytest.approx(0.9)

  def test_disabled_compact_or_invalid_model_carry_nothing(self):
    assert self.build(False).confidence is None
    assert self.build(True, profile='compact').confidence is None
    assert self.build(True, message=model(brake=(math.nan,))).confidence is None


def test_native_widget_draws_inside_its_box_in_every_mode():
  from PIL import Image
  from openpilot.starpilot.ui.layout_preview_renderer import _Canvas, sample_state
  from openpilot.starpilot.ui.presentation import Profile
  from openpilot.starpilot.ui.raylib import rl

  document = default_document()
  document['layouts']['large'][CONFIDENCE_WIDGET].update(enabled=True, x=600, y=300)
  document = validate_document(document)
  own_window = not rl.is_window_ready()
  if own_window:
    rl.init_window(128, 128, 'Model confidence')
  canvas = _Canvas(Profile.LARGE)
  try:
    sprites = {}
    base = sample_state('engaged', document)
    cases = {
      'engaged': replace(base, confidence=PREVIEW_VIEW, model_confidence_engaged=True, model_confidence_overriding=False),
      'unsure': replace(base, confidence=ConfidenceView(0.3, 0.4, (0.9, 0.5, 0.12)), model_confidence_engaged=True,
                        model_confidence_overriding=False),
      'standby': replace(base, confidence=PREVIEW_VIEW, model_confidence_engaged=False, model_confidence_overriding=False,
                         lateral_active=False),
      'empty': replace(base, confidence=None),
    }
    for name, state in cases.items():
      png = canvas.render_widget_art(state, document['layouts']['large'])
      with Image.open(io.BytesIO(png)) as image:
        tile = json.loads(image.info['starpilot-widget-art'])['sprites'][CONFIDENCE_WIDGET]
        assert tile['visible'] and (tile['width'], tile['height']) == (420, 126)
        crop = image.crop((tile['x'], tile['y'], tile['x'] + tile['width'], tile['y'] + tile['height'])).convert('RGBA')
        sprites[name] = crop.tobytes()
    assert len(set(sprites.values())) == len(sprites)
    hidden = replace(base, confidence=PREVIEW_VIEW, customization=default_document())
    png = canvas.render_widget_art(hidden, hidden.customization['layouts']['large'])
    with Image.open(io.BytesIO(png)) as image:
      assert json.loads(image.info['starpilot-widget-art'])['sprites'][CONFIDENCE_WIDGET]['visible'] is False
  finally:
    canvas.close()
    if own_window:
      rl.close_window()
