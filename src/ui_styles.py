"""Modern responsive theme, typography, animations, and custom UI components."""

from __future__ import annotations

import streamlit as st


def apply_custom_theme(dark_mode: bool = False) -> None:
    """Inject modern SaaS-grade CSS with crisp Light/Dark mode support and animations."""
    if dark_mode:
        bg_main = "#090d16"
        bg_sidebar = "#0f172a"
        bg_card = "rgba(30, 41, 59, 0.78)"
        bg_card_solid = "#1e293b"
        border_col = "rgba(148, 163, 184, 0.18)"
        text_primary = "#f1f5f9"
        text_muted = "#94a3b8"
        accent = "#38bdf8"
        accent_2 = "#818cf8"
        accent_soft = "rgba(56, 189, 248, 0.14)"
        nav_hover = "rgba(56, 189, 248, 0.10)"
        shadow = "0 8px 24px rgba(0, 0, 0, 0.32)"
    else:
        bg_main = "#f1f5f9"
        bg_sidebar = "#ffffff"
        bg_card = "rgba(255, 255, 255, 0.92)"
        bg_card_solid = "#ffffff"
        border_col = "rgba(15, 23, 42, 0.09)"
        text_primary = "#0f172a"
        text_muted = "#475569"
        accent = "#2563eb"
        accent_2 = "#7c3aed"
        accent_soft = "rgba(37, 99, 235, 0.09)"
        nav_hover = "rgba(37, 99, 235, 0.07)"
        shadow = "0 6px 20px rgba(15, 23, 42, 0.06)"

    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {{
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        }}

        #MainMenu {{visibility: hidden;}}
        footer {{visibility: hidden;}}

        @keyframes fadeInUp {{
            from {{
                opacity: 0;
                transform: translateY(8px);
            }}
            to {{
                opacity: 1;
                transform: translateY(0);
            }}
        }}

        @keyframes pulseGlow {{
            0%, 100% {{ box-shadow: 0 0 0 0 rgba(34, 197, 94, 0.45); }}
            50% {{ box-shadow: 0 0 0 6px rgba(34, 197, 94, 0); }}
        }}

        .stApp {{
            background: radial-gradient(circle at top right, {accent_soft}, transparent 42%), {bg_main};
            color: {text_primary};
        }}

        .block-container {{
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            animation: fadeInUp 0.28s ease-out;
        }}

        /* Sidebar styling */
        section[data-testid="stSidebar"] {{
            background-color: {bg_sidebar};
            border-right: 1px solid {border_col};
        }}
        section[data-testid="stSidebar"] * {{
            color: {text_primary};
        }}

        /* Turn sidebar radio group into sleek SaaS navigation pills */
        section[data-testid="stSidebar"] [role="radiogroup"] {{
            gap: 0.3rem;
        }}
        section[data-testid="stSidebar"] [role="radiogroup"] label {{
            background: transparent;
            border: 1px solid transparent;
            border-radius: 10px;
            padding: 0.52rem 0.78rem;
            margin: 0;
            transition: all 0.18s ease;
            cursor: pointer;
            width: 100%;
        }}
        section[data-testid="stSidebar"] [role="radiogroup"] label:hover {{
            background: {nav_hover};
            border-color: {border_col};
            transform: translateX(3px);
        }}
        section[data-testid="stSidebar"] [role="radiogroup"] label[data-checked="true"],
        section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {{
            background: linear-gradient(90deg, {accent_soft}, transparent);
            border-color: {accent};
            border-left: 4px solid {accent};
            font-weight: 700;
        }}
        /* Hide radio circle dots inside sidebar nav */
        section[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child {{
            display: none;
        }}

        /* Hero Banner */
        .app-hero {{
            background: linear-gradient(135deg, {accent_soft}, {bg_card});
            backdrop-filter: blur(10px);
            border: 1px solid {border_col};
            border-radius: 16px;
            padding: 1.35rem 1.65rem;
            margin-bottom: 1.25rem;
            box-shadow: {shadow};
            position: relative;
            overflow: hidden;
            animation: fadeInUp 0.32s ease-out;
        }}
        .app-hero::after {{
            content: "";
            position: absolute;
            top: 0; left: 0; right: 0;
            height: 3px;
            background: linear-gradient(90deg, {accent}, {accent_2});
        }}
        .app-hero h1 {{
            margin: 0 0 0.3rem 0;
            font-size: 1.6rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            color: {text_primary};
        }}
        .app-hero p {{
            margin: 0;
            font-size: 0.93rem;
            color: {text_muted};
        }}

        /* KPI Cards */
        .kpi-card {{
            background: {bg_card};
            backdrop-filter: blur(8px);
            border: 1px solid {border_col};
            border-radius: 14px;
            padding: 1.05rem 1.15rem;
            box-shadow: {shadow};
            transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
            margin-bottom: 0.75rem;
        }}
        .kpi-card:hover {{
            transform: translateY(-3px);
            border-color: {accent};
        }}
        .kpi-label {{
            font-size: 0.74rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: {text_muted};
            margin-bottom: 0.3rem;
        }}
        .kpi-value {{
            font-size: 1.65rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            color: {text_primary};
            line-height: 1.15;
        }}
        .kpi-sub {{
            font-size: 0.79rem;
            color: {text_muted};
            margin-top: 0.3rem;
        }}

        /* Result Verdict Banner */
        .verdict-card {{
            border-radius: 16px;
            padding: 1.25rem 1.4rem;
            border: 1px solid {border_col};
            box-shadow: {shadow};
            animation: fadeInUp 0.25s ease-out;
            margin-bottom: 0.9rem;
        }}
        .verdict-placed {{
            background: linear-gradient(135deg, rgba(22, 163, 74, 0.16), {bg_card_solid});
            border-left: 5px solid #16a34a;
        }}
        .verdict-not-placed {{
            background: linear-gradient(135deg, rgba(220, 38, 38, 0.16), {bg_card_solid});
            border-left: 5px solid #dc2626;
        }}
        .verdict-title {{
            font-size: 1.45rem;
            font-weight: 800;
            margin: 0 0 0.25rem 0;
            color: {text_primary};
        }}
        .verdict-sub {{
            font-size: 0.92rem;
            color: {text_muted};
            margin: 0;
        }}

        .live-dot {{
            display: inline-block;
            width: 9px;
            height: 9px;
            border-radius: 50%;
            background: #22c55e;
            margin-right: 6px;
            animation: pulseGlow 2s infinite;
        }}

        .badge-high, .badge-medium, .badge-low {{
            display: inline-block;
            padding: 0.18rem 0.6rem;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 700;
        }}
        .badge-high {{
            background: rgba(220, 38, 38, 0.16);
            color: #ef4444;
        }}
        .badge-medium {{
            background: rgba(217, 119, 6, 0.18);
            color: #f59e0b;
        }}
        .badge-low {{
            background: rgba(22, 163, 74, 0.16);
            color: #22c55e;
        }}

        .arch-box {{
            background-color: {bg_card};
            border: 1px solid {border_col};
            border-left: 4px solid {accent};
            border-radius: 12px;
            padding: 0.85rem 1.05rem;
            margin-bottom: 0.6rem;
            color: {text_primary};
            transition: transform 0.16s ease;
        }}
        .arch-box:hover {{
            transform: translateX(4px);
        }}
        .arch-box strong {{
            color: {accent};
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, subtitle: str = "") -> None:
    """Render an elevated, responsive KPI summary card."""
    sub_html = f'<div class="kpi-sub">{subtitle}</div>' if subtitle else ""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_hero(title: str, subtitle: str, badge: str = "") -> None:
    """Render a modern gradient hero banner."""
    badge_html = (
        f'<div style="font-size:0.75rem;font-weight:700;margin-bottom:0.35rem;opacity:0.9;">{badge}</div>'
        if badge
        else ""
    )
    st.markdown(
        f"""
        <div class="app-hero">
            {badge_html}
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
