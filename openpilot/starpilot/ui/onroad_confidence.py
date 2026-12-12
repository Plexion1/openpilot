"""Model confidence widget for the Large UI: an orb, a short history and its steer and brake halves."""

from typing import Any

from openpilot.starpilot.ui.raylib import rl

from openpilot.starpilot.ui.confidence_state import CAUTIOUS, CONFIDENT, level_label, level_rgb
from openpilot.starpilot.ui.onroad_customization import CONFIDENCE_WIDGET, placement, rgba, widget_size
from openpilot.starpilot.ui.onroad_widget_style import draw_widget_frame
from openpilot.starpilot.ui.presentation import FontRole

STANDBY_RGB = (128, 132, 142)
OVERRIDE_RGB = (232, 232, 236)


def percent_text(value: float) -> str:
  return f"{round(value * 100)}%"


def confidence_mode(state: Any) -> str:
  """What the orb means right now; only an engaged drive is colored by confidence."""
  if state.model_confidence_overriding:
    return "override"
  return "engaged" if state.model_confidence_engaged or state.lateral_active else "standby"


def render_confidence(fonts: Any, state: Any, x_shift: float = 0) -> None:
  profile = fonts.profile
  position = placement(state.customization, profile, CONFIDENCE_WIDGET)
  width, height = widget_size(state.customization, profile, CONFIDENCE_WIDGET)
  x, y = position["x"] + x_shift, position["y"]
  view = state.confidence
  draw_widget_frame(rl.Rectangle(x, y, width, height), state.customization, profile, CONFIDENCE_WIDGET)
  text = rl.Color(*rgba(state.customization, "text", profile, CONFIDENCE_WIDGET))
  muted = rl.Color(text.r, text.g, text.b, min(text.a, 150))

  orb_x, orb_y, orb_radius = x + 58, y + 50, 30
  if view is None:
    rl.draw_ring(rl.Vector2(orb_x, orb_y), orb_radius - 3, orb_radius, 0, 360, 48, rl.Color(*STANDBY_RGB, 160))
    fonts.draw("No data", FontRole.SEMI_BOLD, 30, x + 118, y + 32, muted)
    return

  mode = confidence_mode(state)
  overall = view.overall
  rgb = level_rgb(overall) if mode == "engaged" else OVERRIDE_RGB if mode == "override" else STANDBY_RGB
  label = level_label(overall) if mode == "engaged" else mode.upper()
  rl.draw_circle_v(rl.Vector2(orb_x, orb_y), orb_radius + 6, rl.Color(*rgb, 48))
  rl.draw_circle_v(rl.Vector2(orb_x, orb_y), orb_radius, rl.Color(*rgb, 255))
  rl.draw_ring(rl.Vector2(orb_x, orb_y), orb_radius - 2, orb_radius + 1, 0, 360, 48, rl.Color(255, 255, 255, 110))
  measured = fonts.measure(label, FontRole.SEMI_BOLD, 15)
  fonts.draw(label, FontRole.SEMI_BOLD, 15, orb_x - measured.width / 2, y + 92, rl.Color(*rgb, text.a))

  left = x + 118
  fonts.draw(percent_text(overall), FontRole.SEMI_BOLD, 44, left, y + 14, text)

  # Recent history, with the stock thresholds as faint guides.
  graph_left, graph_right, graph_top, graph_bottom = x + 236, x + width - 18, y + 20, y + 66
  span = graph_bottom - graph_top
  for threshold in (CONFIDENT, CAUTIOUS):
    guide_y = graph_bottom - threshold * span
    rl.draw_line_ex(rl.Vector2(graph_left, guide_y), rl.Vector2(graph_right, guide_y), 1, rl.Color(255, 255, 255, 40))
  history = view.history
  if len(history) > 1:
    step = (graph_right - graph_left) / (len(history) - 1)
    for index in range(1, len(history)):
      a, b = history[index - 1], history[index]
      color = rl.Color(*(level_rgb(min(a, b)) if mode == "engaged" else rgb), 230)
      rl.draw_line_ex(rl.Vector2(graph_left + (index - 1) * step, graph_bottom - a * span),
                      rl.Vector2(graph_left + index * step, graph_bottom - b * span), 3, color)

  # Which half is the doubt: the chance of no steering override, and of no brake disengagement.
  column = (x + width - 18 - left) / 2
  for index, (name, value) in enumerate((("STEER", view.steer), ("BRAKE", view.brake))):
    column_x = left + index * column
    fonts.draw(name, FontRole.SEMI_BOLD, 15, column_x, y + 80, muted)
    shown = percent_text(value)
    shown_width = fonts.measure(shown, FontRole.SEMI_BOLD, 20).width
    value_rgb = level_rgb(value) if mode == "engaged" else rgb
    fonts.draw(shown, FontRole.SEMI_BOLD, 20, column_x + column - 16 - shown_width, y + 76, rl.Color(*value_rgb, text.a))
    bar = rl.Rectangle(column_x, y + 104, column - 16, 6)
    rl.draw_rectangle_rounded(bar, 1, 6, rl.Color(255, 255, 255, 36))
    if value > 0:
      rl.draw_rectangle_rounded(rl.Rectangle(bar.x, bar.y, bar.width * value, bar.height), 1, 6, rl.Color(*value_rgb, 220))
