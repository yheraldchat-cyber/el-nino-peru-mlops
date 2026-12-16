from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DesignTokens:
    """Tokens semánticos de diseño para la interfaz Streamlit (cero valores mágicos)."""

    color_bg_card: str = "#111A2E"
    color_primary: str = "#38BDF8"
    color_danger: str = "#EF4444"
    color_warning: str = "#F59E0B"
    color_success: str = "#10B981"
    color_neutral: str = "#64748B"
    color_text_muted: str = "#94A3B8"
    table_max_height_px: int = 340
    map_fig_width: float = 5.5
    map_fig_height: float = 6.2


TOKENS = DesignTokens()

ALERT_STYLE_MAP: dict[str, tuple[str, str]] = {
    "ALERTA_ROJA": (TOKENS.color_danger, "ALERTA ROJA"),
    "VIGILANCIA": (TOKENS.color_warning, "VIGILANCIA"),
    "NORMAL": (TOKENS.color_success, "NORMAL"),
}
