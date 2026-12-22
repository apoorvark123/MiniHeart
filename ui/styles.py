"""Theme-aware styling and reusable HTML visual components for HeartSoundAI.

Color tokens, fonts, and radii live primarily in `.streamlit/config.toml`.
This module adds subtle glassmorphism, rounded cards, hover transitions,
premium hero/result banners, and the visual ML workflow diagram explicitly
requested in the design specification.
"""

from __future__ import annotations

import html
from dataclasses import dataclass

import streamlit as st


@dataclass(frozen=True)
class ThemePalette:
    is_dark: bool
    canvas: str
    card_bg: str
    card_border: str
    card_border_hover: str
    card_shadow: str
    card_shadow_hover: str
    text_primary: str
    text_secondary: str
    text_muted: str
    accent: str
    accent_soft: str
    accent_text: str
    pill_bg: str
    pill_border: str
    hero_glow: str
    hero_bg: str
    normal_bg: str
    normal_border: str
    normal_accent: str
    normal_text: str
    abnormal_bg: str
    abnormal_border: str
    abnormal_accent: str
    abnormal_text: str
    disclaimer_bg: str
    disclaimer_border: str
    chart_grid: str
    chart_axis: str
    heatmap_low: str
    heatmap_mid: str
    heatmap_high: str


def get_palette() -> ThemePalette:
    """Return theme-matched design tokens based on the active Streamlit theme."""
    is_dark = (st.context.theme.type or "light") == "dark"
    if is_dark:
        return ThemePalette(
            is_dark=True,
            canvas="#111815",
            card_bg="rgba(25, 36, 31, 0.82)",
            card_border="rgba(116, 198, 157, 0.14)",
            card_border_hover="rgba(116, 198, 157, 0.36)",
            card_shadow="0 10px 28px -18px rgba(0, 0, 0, 0.55)",
            card_shadow_hover="0 16px 34px -18px rgba(0, 0, 0, 0.72)",
            text_primary="#EDF2EE",
            text_secondary="#B8C8BF",
            text_muted="#8FA398",
            accent="#52B788",
            accent_soft="rgba(82, 183, 136, 0.15)",
            accent_text="#95D5B2",
            pill_bg="rgba(64, 145, 108, 0.16)",
            pill_border="rgba(116, 198, 157, 0.28)",
            hero_glow="rgba(82, 183, 136, 0.14)",
            hero_bg="linear-gradient(135deg, rgba(24, 37, 31, 0.94) 0%, rgba(19, 29, 25, 0.90) 100%)",
            normal_bg="rgba(22, 51, 39, 0.78)",
            normal_border="rgba(82, 183, 136, 0.40)",
            normal_accent="#52B788",
            normal_text="#B7E4C7",
            abnormal_bg="rgba(56, 29, 26, 0.80)",
            abnormal_border="rgba(229, 107, 111, 0.42)",
            abnormal_accent="#E56B6F",
            abnormal_text="#FAD2CF",
            disclaimer_bg="rgba(30, 43, 37, 0.75)",
            disclaimer_border="rgba(149, 213, 178, 0.16)",
            chart_grid="rgba(184, 200, 191, 0.12)",
            chart_axis="#9BB0A5",
            heatmap_low="#182620",
            heatmap_mid="#2D6A4F",
            heatmap_high="#95D5B2",
        )

    return ThemePalette(
        is_dark=False,
        canvas="#FAF7F2",
        card_bg="rgba(255, 253, 249, 0.86)",
        card_border="rgba(27, 67, 50, 0.11)",
        card_border_hover="rgba(45, 106, 79, 0.34)",
        card_shadow="0 10px 28px -18px rgba(27, 67, 50, 0.16)",
        card_shadow_hover="0 18px 36px -20px rgba(27, 67, 50, 0.24)",
        text_primary="#18241E",
        text_secondary="#3F5147",
        text_muted="#5E6E66",
        accent="#1B4332",
        accent_soft="rgba(45, 106, 79, 0.09)",
        accent_text="#1F5A41",
        pill_bg="rgba(45, 106, 79, 0.08)",
        pill_border="rgba(27, 67, 50, 0.16)",
        hero_glow="rgba(64, 145, 108, 0.14)",
        hero_bg="linear-gradient(135deg, rgba(255, 253, 249, 0.96) 0%, rgba(242, 237, 228, 0.88) 100%)",
        normal_bg="rgba(232, 245, 237, 0.88)",
        normal_border="rgba(31, 110, 74, 0.30)",
        normal_accent="#1F6E4A",
        normal_text="#145336",
        abnormal_bg="rgba(253, 238, 236, 0.90)",
        abnormal_border="rgba(180, 35, 24, 0.28)",
        abnormal_accent="#B42318",
        abnormal_text="#8A1C13",
        disclaimer_bg="rgba(245, 240, 231, 0.85)",
        disclaimer_border="rgba(27, 67, 50, 0.10)",
        chart_grid="rgba(27, 67, 50, 0.09)",
        chart_axis="#4E6057",
        heatmap_low="#F4EFE6",
        heatmap_mid="#52B788",
        heatmap_high="#1B4332",
    )


def inject_global_styles() -> None:
    """Inject refined, non-destructive glassmorphism and micro-interaction CSS."""
    p = get_palette()
    st.html(
        f"""
        <style>
        .hs-hero {{
            position: relative;
            overflow: hidden;
            border-radius: 20px;
            padding: 2rem 2.25rem;
            background: {p.hero_bg};
            border: 1px solid {p.card_border};
            box-shadow: {p.card_shadow};
            backdrop-filter: blur(12px);
            -webkit-backdrop-filter: blur(12px);
            margin-bottom: 1.25rem;
        }}
        .hs-hero::after {{
            content: "";
            position: absolute;
            right: -60px;
            top: -80px;
            width: 300px;
            height: 300px;
            border-radius: 999px;
            background: radial-gradient(circle, {p.hero_glow} 0%, transparent 68%);
            pointer-events: none;
        }}
        .hs-eyebrow {{
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            padding: 0.28rem 0.78rem;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 600;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: {p.accent_text};
            background: {p.pill_bg};
            border: 1px solid {p.pill_border};
            margin-bottom: 0.9rem;
        }}
        .hs-dot {{
            width: 7px;
            height: 7px;
            border-radius: 999px;
            background: {p.accent};
            display: inline-block;
        }}
        .hs-hero-title {{
            font-family: 'Fraunces', Georgia, serif;
            font-size: clamp(2rem, 4vw, 2.75rem);
            line-height: 1.08;
            font-weight: 600;
            color: {p.text_primary};
            margin: 0 0 0.35rem 0;
            letter-spacing: -0.02em;
        }}
        .hs-hero-subtitle {{
            font-size: clamp(1.05rem, 1.8vw, 1.24rem);
            font-weight: 600;
            color: {p.accent_text};
            margin: 0 0 0.5rem 0;
        }}
        .hs-hero-desc {{
            font-size: 0.98rem;
            line-height: 1.55;
            color: {p.text_secondary};
            max-width: 640px;
            margin: 0;
        }}

        /* KPI cards */
        .hs-kpi-grid {{
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 1rem;
            margin: 0.75rem 0 1.35rem 0;
        }}
        @media (max-width: 1024px) {{
            .hs-kpi-grid {{
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }}
        }}
        @media (max-width: 560px) {{
            .hs-kpi-grid {{
                grid-template-columns: 1fr;
            }}
            .hs-hero {{
                padding: 1.4rem 1.25rem;
            }}
        }}
        .hs-kpi-card {{
            border-radius: 16px;
            padding: 1.2rem 1.25rem;
            background: {p.card_bg};
            border: 1px solid {p.card_border};
            box-shadow: {p.card_shadow};
            backdrop-filter: blur(10px);
            -webkit-backdrop-filter: blur(10px);
            transition: transform 0.22s ease, border-color 0.22s ease, box-shadow 0.22s ease;
            height: 100%;
            box-sizing: border-box;
        }}
        .hs-kpi-card:hover {{
            transform: translateY(-3px);
            border-color: {p.card_border_hover};
            box-shadow: {p.card_shadow_hover};
        }}
        .hs-kpi-top {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 0.85rem;
        }}
        .hs-kpi-label {{
            font-size: 0.79rem;
            font-weight: 600;
            letter-spacing: 0.03em;
            text-transform: uppercase;
            color: {p.text_muted};
        }}
        .hs-kpi-icon {{
            width: 34px;
            height: 34px;
            border-radius: 10px;
            background: {p.accent_soft};
            color: {p.accent_text};
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 1rem;
        }}
        .hs-kpi-value {{
            font-family: 'Fraunces', Georgia, serif;
            font-size: 1.72rem;
            line-height: 1.15;
            font-weight: 600;
            color: {p.text_primary};
            margin-bottom: 0.3rem;
            letter-spacing: -0.015em;
        }}
        .hs-kpi-value-compact {{
            font-family: 'Instrument Sans', sans-serif;
            font-size: 1.28rem;
            line-height: 1.28;
            font-weight: 700;
            color: {p.text_primary};
            margin-bottom: 0.3rem;
        }}
        .hs-kpi-sub {{
            font-size: 0.82rem;
            color: {p.text_muted};
            line-height: 1.4;
        }}

        /* Section glass card */
        .hs-glass-card {{
            border-radius: 16px;
            padding: 1.25rem 1.35rem;
            background: {p.card_bg};
            border: 1px solid {p.card_border};
            box-shadow: {p.card_shadow};
            backdrop-filter: blur(10px);
            -webkit-backdrop-filter: blur(10px);
            transition: border-color 0.2s ease, box-shadow 0.2s ease;
        }}
        .hs-glass-card:hover {{
            border-color: {p.card_border_hover};
        }}

        /* Recording metadata chips */
        .hs-meta-grid {{
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.75rem;
            margin: 0.8rem 0 0.5rem 0;
        }}
        @media (max-width: 780px) {{
            .hs-meta-grid {{
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }}
        }}
        .hs-meta-item {{
            border-radius: 12px;
            padding: 0.75rem 0.9rem;
            background: {p.card_bg};
            border: 1px solid {p.card_border};
        }}
        .hs-meta-k {{
            font-size: 0.72rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: {p.text_muted};
            margin-bottom: 0.2rem;
        }}
        .hs-meta-v {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.90rem;
            font-weight: 500;
            color: {p.text_primary};
            overflow: hidden;
            text-overflow: ellipsis;
            white-space: nowrap;
        }}

        /* Premium prediction result banner */
        .hs-result-card {{
            border-radius: 18px;
            padding: 1.65rem 1.75rem;
            margin: 0.6rem 0 1rem 0;
            box-shadow: {p.card_shadow};
            transition: transform 0.2s ease;
        }}
        .hs-result-card.normal {{
            background: {p.normal_bg};
            border: 1.5px solid {p.normal_border};
        }}
        .hs-result-card.abnormal {{
            background: {p.abnormal_bg};
            border: 1.5px solid {p.abnormal_border};
        }}
        .hs-status-pill {{
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            padding: 0.26rem 0.72rem;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 700;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            margin-bottom: 0.7rem;
        }}
        .hs-status-pill.normal {{
            background: rgba(31, 110, 74, 0.14);
            color: {p.normal_text};
        }}
        .hs-status-pill.abnormal {{
            background: rgba(180, 35, 24, 0.14);
            color: {p.abnormal_text};
        }}
        .hs-status-dot {{
            width: 8px;
            height: 8px;
            border-radius: 999px;
            display: inline-block;
        }}
        .hs-status-dot.normal {{
            background: {p.normal_accent};
            box-shadow: 0 0 0 4px rgba(31, 110, 74, 0.18);
        }}
        .hs-status-dot.abnormal {{
            background: {p.abnormal_accent};
            box-shadow: 0 0 0 4px rgba(180, 35, 24, 0.18);
        }}
        .hs-result-title {{
            font-family: 'Fraunces', Georgia, serif;
            font-size: clamp(1.55rem, 2.8vw, 2.1rem);
            font-weight: 600;
            margin: 0 0 0.3rem 0;
            line-height: 1.15;
        }}
        .hs-result-title.normal {{ color: {p.normal_text}; }}
        .hs-result-title.abnormal {{ color: {p.abnormal_text}; }}
        .hs-result-desc {{
            font-size: 0.94rem;
            color: {p.text_secondary};
            margin: 0 0 1.05rem 0;
            line-height: 1.5;
        }}
        .hs-result-stats {{
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0.75rem;
        }}
        @media (max-width: 640px) {{
            .hs-result-stats {{
                grid-template-columns: 1fr;
            }}
        }}
        .hs-result-stat {{
            border-radius: 12px;
            padding: 0.8rem 0.95rem;
            background: {p.card_bg};
            border: 1px solid {p.card_border};
        }}
        .hs-result-stat-label {{
            font-size: 0.73rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: {p.text_muted};
            margin-bottom: 0.22rem;
        }}
        .hs-result-stat-value {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 1.25rem;
            font-weight: 600;
            color: {p.text_primary};
        }}

        /* Workflow pipeline */
        .hs-pipeline {{
            display: grid;
            grid-template-columns: repeat(5, minmax(0, 1fr));
            gap: 0.7rem;
            margin: 0.85rem 0 1.1rem 0;
            align-items: stretch;
        }}
        @media (max-width: 1024px) {{
            .hs-pipeline {{
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }}
        }}
        @media (max-width: 560px) {{
            .hs-pipeline {{
                grid-template-columns: 1fr;
            }}
        }}
        .hs-step-card {{
            position: relative;
            border-radius: 15px;
            padding: 1.05rem 1rem;
            background: {p.card_bg};
            border: 1px solid {p.card_border};
            box-shadow: {p.card_shadow};
            transition: transform 0.2s ease, border-color 0.2s ease;
        }}
        .hs-step-card:hover {{
            transform: translateY(-2px);
            border-color: {p.card_border_hover};
        }}
        .hs-step-num {{
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 24px;
            height: 24px;
            border-radius: 999px;
            background: {p.accent_soft};
            color: {p.accent_text};
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.74rem;
            font-weight: 600;
            margin-bottom: 0.55rem;
        }}
        .hs-step-title {{
            font-size: 0.92rem;
            font-weight: 700;
            color: {p.text_primary};
            margin-bottom: 0.25rem;
            line-height: 1.25;
        }}
        .hs-step-desc {{
            font-size: 0.80rem;
            color: {p.text_muted};
            line-height: 1.42;
        }}

        /* Technology cards */
        .hs-tech-grid {{
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.8rem;
            margin: 0.6rem 0 1.2rem 0;
        }}
        @media (max-width: 960px) {{
            .hs-tech-grid {{
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }}
        }}
        @media (max-width: 520px) {{
            .hs-tech-grid {{
                grid-template-columns: 1fr;
            }}
        }}
        .hs-tech-card {{
            border-radius: 14px;
            padding: 1rem 1.05rem;
            background: {p.card_bg};
            border: 1px solid {p.card_border};
            box-shadow: {p.card_shadow};
            transition: transform 0.2s ease, border-color 0.2s ease;
        }}
        .hs-tech-card:hover {{
            transform: translateY(-2px);
            border-color: {p.card_border_hover};
        }}
        .hs-tech-name {{
            font-size: 0.95rem;
            font-weight: 700;
            color: {p.text_primary};
            margin-bottom: 0.22rem;
        }}
        .hs-tech-desc {{
            font-size: 0.81rem;
            color: {p.text_muted};
            line-height: 1.4;
        }}

        /* Subtle upload card cue */
        .hs-upload-hint {{
            border-radius: 14px;
            padding: 0.85rem 1.05rem;
            background: {p.disclaimer_bg};
            border: 1px solid {p.disclaimer_border};
            font-size: 0.84rem;
            color: {p.text_secondary};
            line-height: 1.45;
            margin-top: 0.45rem;
        }}

        /* Sidebar brand footer */
        .hs-sidebar-footer {{
            border-top: 1px solid {p.card_border};
            padding-top: 0.85rem;
            margin-top: 1.25rem;
            font-size: 0.78rem;
            color: {p.text_muted};
            line-height: 1.45;
        }}
        .hs-sidebar-footer strong {{
            color: {p.text_primary};
            font-weight: 600;
        }}

        /* Primary CTA polish using keyed selectors */
        .st-key-btn_analyze button,
        .st-key-btn_hero_analyze button {{
            transition: transform 0.18s ease, box-shadow 0.18s ease;
            box-shadow: 0 8px 20px -12px rgba(27, 67, 50, 0.55);
        }}
        .st-key-btn_analyze button:hover,
        .st-key-btn_hero_analyze button:hover {{
            transform: translateY(-1px);
            box-shadow: 0 12px 24px -12px rgba(27, 67, 50, 0.65);
        }}
        </style>
        """
    )


def render_hero(eyebrow: str, title: str, subtitle: str, description: str) -> None:
    """Render the signature editorial healthcare AI hero banner."""
    st.html(
        f"""
        <div class="hs-hero">
            <div class="hs-eyebrow"><span class="hs-dot"></span>{html.escape(eyebrow)}</div>
            <h1 class="hs-hero-title">{html.escape(title)}</h1>
            <p class="hs-hero-subtitle">{html.escape(subtitle)}</p>
            <p class="hs-hero-desc">{html.escape(description)}</p>
        </div>
        """
    )


def render_kpi_cards(cards: list[dict[str, str]]) -> None:
    """Render a responsive 4-column row of glassmorphic KPI cards.

    Each item expects keys: label, value, sub, icon, and optional compact (bool).
    """
    items_html = []
    for card in cards:
        val_cls = "hs-kpi-value-compact" if card.get("compact") else "hs-kpi-value"
        items_html.append(
            f"""
            <div class="hs-kpi-card">
                <div class="hs-kpi-top">
                    <span class="hs-kpi-label">{html.escape(card['label'])}</span>
                    <span class="hs-kpi-icon" aria-hidden="true">{html.escape(card['icon'])}</span>
                </div>
                <div class="{val_cls}">{html.escape(card['value'])}</div>
                <div class="hs-kpi-sub">{html.escape(card['sub'])}</div>
            </div>
            """
        )
    st.html(f'<div class="hs-kpi-grid">{"".join(items_html)}</div>')


def render_metadata_strip(items: list[tuple[str, str]]) -> None:
    """Render a clean 4-column strip of recording metadata chips."""
    chips = "".join(
        f"""
        <div class="hs-meta-item">
            <div class="hs-meta-k">{html.escape(k)}</div>
            <div class="hs-meta-v" title="{html.escape(v)}">{html.escape(v)}</div>
        </div>
        """
        for k, v in items
    )
    st.html(f'<div class="hs-meta-grid">{chips}</div>')


def render_result_card(
    *,
    label: str,
    abnormal_probability: float,
    predicted_class_probability: float,
    threshold: float,
) -> None:
    """Render the large premium prediction result card for Normal or Abnormal."""
    is_abnormal = label == "Abnormal"
    variant = "abnormal" if is_abnormal else "normal"
    headline = "Abnormal Heart Sound" if is_abnormal else "Normal Heart Sound"
    status_text = "Flagged above threshold" if is_abnormal else "Within normal range"
    description = (
        "The CNN model assigned an abnormality probability at or above the active classification threshold. "
        "This output is an experimental screening score, not a clinical diagnosis."
        if is_abnormal
        else "The CNN model assigned an abnormality probability below the active classification threshold. "
        "This output is an experimental screening score, not a guarantee of cardiac health."
    )

    st.html(
        f"""
        <div class="hs-result-card {variant}" role="status" aria-live="polite">
            <div class="hs-status-pill {variant}">
                <span class="hs-status-dot {variant}" aria-hidden="true"></span>
                {html.escape(status_text)}
            </div>
            <h2 class="hs-result-title {variant}">{html.escape(headline)}</h2>
            <p class="hs-result-desc">{html.escape(description)}</p>
            <div class="hs-result-stats">
                <div class="hs-result-stat">
                    <div class="hs-result-stat-label">Predicted category</div>
                    <div class="hs-result-stat-value">{html.escape(label)}</div>
                </div>
                <div class="hs-result-stat">
                    <div class="hs-result-stat-label">Abnormality probability</div>
                    <div class="hs-result-stat-value">{abnormal_probability:.2%}</div>
                </div>
                <div class="hs-result-stat">
                    <div class="hs-result-stat-label">Classification threshold</div>
                    <div class="hs-result-stat-value">{threshold:.3f}</div>
                </div>
            </div>
            <div class="hs-upload-hint" style="margin-top:0.85rem;">
                <strong>Model score for predicted class ({html.escape(label)}):</strong>
                {predicted_class_probability:.2%} &nbsp;&middot;&nbsp;
                Probability reflects raw sigmoid output from the trained CNN, not diagnostic certainty.
            </div>
        </div>
        """
    )


def render_pipeline_steps(steps: list[tuple[str, str, str]]) -> None:
    """Render the 5-stage ML workflow diagram."""
    cards = "".join(
        f"""
        <div class="hs-step-card">
            <div class="hs-step-num">{idx:02d}</div>
            <div class="hs-step-title">{html.escape(title)}</div>
            <div class="hs-step-desc">{html.escape(desc)}</div>
        </div>
        """
        for idx, (title, desc, _tag) in enumerate(steps, start=1)
    )
    st.html(f'<div class="hs-pipeline">{cards}</div>')


def render_tech_grid(technologies: list[tuple[str, str, str]]) -> None:
    """Render the project technology stack cards."""
    cards = "".join(
        f"""
        <div class="hs-tech-card">
            <div class="hs-tech-name">{html.escape(name)}</div>
            <div class="hs-tech-desc">{html.escape(desc)}</div>
        </div>
        """
        for name, desc, _icon in technologies
    )
    st.html(f'<div class="hs-tech-grid">{cards}</div>')
