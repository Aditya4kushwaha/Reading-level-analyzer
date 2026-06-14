"""
app.py - Reading Level Analyzer  ·  Main Streamlit Application
Run with:  streamlit run app.py
"""

import json
import os
import datetime
import io
from typing import Optional

import streamlit as st
from dotenv import load_dotenv

from analyzer import ReadingLevelAnalyzer
from utils import compute_text_statistics, extract_text_from_pdf, flesch_ease_label

# ---------------------------------------------------------------------------
# Page configuration (must be first Streamlit call)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Reading Level Analyzer",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

load_dotenv()

# ---------------------------------------------------------------------------
# Custom CSS – dark-mode friendly palette
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    /* ── global ── */
    .main { padding-top: 1rem; }
    h1, h2, h3 { font-family: 'Segoe UI', sans-serif; }

    /* ── level badges ── */
    .badge-easy     { background:#16a34a; color:#fff; padding:6px 18px; border-radius:20px; font-weight:700; font-size:1.1rem; display:inline-block; }
    .badge-medium   { background:#d97706; color:#fff; padding:6px 18px; border-radius:20px; font-weight:700; font-size:1.1rem; display:inline-block; }
    .badge-advanced { background:#dc2626; color:#fff; padding:6px 18px; border-radius:20px; font-weight:700; font-size:1.1rem; display:inline-block; }

    /* ── stat cards ── */
    .stat-card {
        background: rgba(255,255,255,.06);
        border: 1px solid rgba(255,255,255,.12);
        border-radius: 10px;
        padding: 14px 18px;
        text-align: center;
        margin-bottom: 10px;
    }
    .stat-card .label { font-size:.8rem; color:#9ca3af; margin-bottom:4px; }
    .stat-card .value { font-size:1.4rem; font-weight:700; }

    /* ── suggestion cards ── */
    .suggestion {
        background: rgba(59,130,246,.08);
        border-left: 4px solid #3b82f6;
        border-radius: 0 8px 8px 0;
        padding: 10px 14px;
        margin-bottom: 8px;
        font-size:.95rem;
    }

    /* ── history entry ── */
    .hist-entry {
        background: rgba(255,255,255,.04);
        border-radius: 8px;
        padding: 10px 14px;
        margin-bottom: 8px;
        font-size:.88rem;
    }

    /* ── info banner ── */
    .info-banner {
        background: rgba(59,130,246,.1);
        border: 1px solid rgba(59,130,246,.3);
        border-radius: 8px;
        padding: 12px 16px;
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Session state initialisation
# ---------------------------------------------------------------------------
def _init_state():
    defaults = {
        "history":          [],
        "last_result":      None,
        "last_stats":       None,
        "last_text":        "",
        "api_valid":        None,
        "api_error":        "",
        "compare_result_a": None,
        "compare_result_b": None,
        "compare_stats_a":  None,
        "compare_stats_b":  None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_analyzer() -> ReadingLevelAnalyzer:
    api_key = os.getenv("GOOGLE_API_KEY", "")
    return ReadingLevelAnalyzer(api_key=api_key)


def _badge_html(level: str) -> str:
    css_class = f"badge-{level.lower()}"
    icons = {"Easy": "🟢", "Medium": "🟡", "Advanced": "🔴"}
    return f'<span class="{css_class}">{icons.get(level,"📖")} {level}</span>'


def _render_stat_card(label: str, value) -> str:
    return f"""
    <div class="stat-card">
      <div class="label">{label}</div>
      <div class="value">{value}</div>
    </div>"""


def _render_gauge(confidence: int, level: str) -> str:
    """SVG gauge / difficulty meter."""
    colors = {"Easy": "#16a34a", "Medium": "#d97706", "Advanced": "#dc2626"}
    color  = colors.get(level, "#6b7280")

    # arc parameters
    radius  = 80
    cx, cy  = 100, 100
    stroke  = 14
    angle   = confidence / 100 * 180  # 0-180 degrees

    import math
    def arc_point(deg):
        rad = math.radians(180 - deg)
        return cx + radius * math.cos(rad), cy - radius * math.sin(rad)

    ex, ey = arc_point(angle)
    large  = 1 if angle > 90 else 0

    return f"""
    <svg viewBox="0 0 200 120" xmlns="http://www.w3.org/2000/svg" style="width:100%;max-width:280px;">
      <!-- background arc -->
      <path d="M {cx-radius},{cy} A {radius},{radius} 0 0 1 {cx+radius},{cy}"
            fill="none" stroke="#374151" stroke-width="{stroke}" stroke-linecap="round"/>
      <!-- foreground arc -->
      <path d="M {cx-radius},{cy} A {radius},{radius} 0 0 1 {ex:.2f},{ey:.2f}"
            fill="none" stroke="{color}" stroke-width="{stroke}" stroke-linecap="round"/>
      <!-- centre label -->
      <text x="{cx}" y="{cy+4}" text-anchor="middle" font-size="22" font-weight="700" fill="{color}">{confidence}%</text>
      <text x="{cx}" y="{cy+22}" text-anchor="middle" font-size="11" fill="#9ca3af">Confidence</text>
      <!-- ticks -->
      <text x="{cx-radius-4}" y="{cy+5}" text-anchor="end" font-size="9" fill="#6b7280">0</text>
      <text x="{cx+radius+4}" y="{cy+5}" text-anchor="start" font-size="9" fill="#6b7280">100</text>
    </svg>"""


def _render_results(result: dict, stats: dict, text: str, container=None):
    """Render a full analysis result panel."""
    ctx = container or st

    level      = result["level"]
    confidence = result["confidence"]
    reason     = result["reason"]
    suggestions = result.get("suggestions", [])

    # ── header row ──
    col_badge, col_gauge = ctx.columns([1, 1])
    with col_badge:
        ctx.markdown("### Reading Level")
        ctx.markdown(_badge_html(level), unsafe_allow_html=True)
        ctx.markdown(f"**Confidence:** {confidence}%")
        ctx.progress(confidence / 100)

    with col_gauge:
        ctx.markdown("### Difficulty Meter")
        ctx.markdown(_render_gauge(confidence, level), unsafe_allow_html=True)

    ctx.divider()

    # ── text statistics ──
    ctx.markdown("### 📊 Text Statistics")
    stat_keys_row1 = ["Word Count", "Character Count", "Sentence Count", "Avg Sentence Length"]
    stat_keys_row2 = ["Flesch Reading Ease", "Flesch-Kincaid Grade", "Gunning Fog Index", "Vocabulary Richness"]

    cols = ctx.columns(4)
    for col, key in zip(cols, stat_keys_row1):
        with col:
            val = stats.get(key, "—")
            ctx.markdown(_render_stat_card(key, val), unsafe_allow_html=True)

    cols = ctx.columns(4)
    for col, key in zip(cols, stat_keys_row2):
        with col:
            val = stats.get(key, "—")
            # Add label for Flesch ease
            if key == "Flesch Reading Ease" and isinstance(val, (int, float)):
                label_str = flesch_ease_label(val)
                val = f"{val} <br><small style='color:#9ca3af'>{label_str}</small>"
            ctx.markdown(_render_stat_card(key, val), unsafe_allow_html=True)

    # extra stats in expander
    with ctx.expander("📋 Full Statistics"):
        cols2 = ctx.columns(3)
        all_keys = list(stats.keys())
        per_col  = (len(all_keys) + 2) // 3
        for i, col in enumerate(cols2):
            for key in all_keys[i*per_col:(i+1)*per_col]:
                col.metric(key, stats[key])

    ctx.divider()

    # ── AI explanation ──
    ctx.markdown("### 🧠 AI Explanation")
    ctx.info(reason)

    # ── suggestions ──
    if suggestions:
        ctx.markdown("### 💡 Suggestions to Simplify")
        for i, s in enumerate(suggestions, 1):
            ctx.markdown(
                f'<div class="suggestion"><strong>{i}.</strong> {s}</div>',
                unsafe_allow_html=True,
            )

    # ── download report ──
    ctx.divider()
    ctx.markdown("### ⬇️ Download Report")
    report_json = _build_report_json(result, stats, text)
    ctx.download_button(
        label="Download JSON Report",
        data=json.dumps(report_json, indent=2),
        file_name=f"reading_analysis_{datetime.datetime.now():%Y%m%d_%H%M%S}.json",
        mime="application/json",
    )

    # text report
    ctx.download_button(
        label="Download Text Report",
        data=_build_text_report(result, stats),
        file_name=f"reading_analysis_{datetime.datetime.now():%Y%m%d_%H%M%S}.txt",
        mime="text/plain",
    )


def _build_report_json(result: dict, stats: dict, text: str) -> dict:
    return {
        "generated_at": datetime.datetime.now().isoformat(),
        "analysis":     result,
        "statistics":   {k: str(v) for k, v in stats.items()},
        "text_preview": text[:500] + ("…" if len(text) > 500 else ""),
    }


def _build_text_report(result: dict, stats: dict) -> str:
    lines = [
        "=" * 60,
        "         READING LEVEL ANALYSIS REPORT",
        "=" * 60,
        f"Generated: {datetime.datetime.now():%Y-%m-%d %H:%M:%S}",
        "",
        f"Reading Level : {result['level']}",
        f"Confidence    : {result['confidence']}%",
        "",
        "── Explanation ──",
        result['reason'],
        "",
        "── Text Statistics ──",
    ]
    for k, v in stats.items():
        lines.append(f"  {k:<30} {v}")
    lines += ["", "── Suggestions ──"]
    for i, s in enumerate(result.get("suggestions", []), 1):
        lines.append(f"  {i}. {s}")
    lines += ["", "=" * 60]
    return "\n".join(lines)


def _add_to_history(text: str, result: dict):
    entry = {
        "timestamp": datetime.datetime.now().strftime("%H:%M:%S"),
        "level":     result["level"],
        "confidence":result["confidence"],
        "preview":   text[:80].replace("\n", " ") + ("…" if len(text) > 80 else ""),
    }
    st.session_state.history.insert(0, entry)
    if len(st.session_state.history) > 20:
        st.session_state.history = st.session_state.history[:20]


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

def render_sidebar():
    with st.sidebar:
        st.markdown("# 📚 Reading Level\nAnalyzer")
        st.divider()

        # API status
        st.markdown("### 🔑 API Status")
        api_key = os.getenv("GOOGLE_API_KEY", "")
        if not api_key or api_key == "your_api_key":
            st.error("❌ API key not set")
            st.caption("Add GOOGLE_API_KEY to your .env file.")
        else:
            if st.session_state.api_valid is None:
                if st.button("✅ Verify API Key"):
                    with st.spinner("Checking…"):
                        ok, err = _get_analyzer().validate_api_key()
                        st.session_state.api_valid = ok
                        st.session_state.api_error = err
                        st.rerun()
            elif st.session_state.api_valid:
                st.success("✅ API key is valid")
            else:
                st.error(f"❌ {st.session_state.api_error}")
                if st.button("Re-check"):
                    st.session_state.api_valid = None
                    st.rerun()

        st.divider()

        # About
        st.markdown("### ℹ️ About")
        st.markdown("""
**Reading Level Analyzer** uses Google Gemini (via LangChain) to classify text difficulty as **Easy**, **Medium**, or **Advanced**.

**Features:**
- AI classification + confidence
- 15+ readability statistics
- Suggestions to simplify text
- Text & PDF input
- Side-by-side comparison
- Analysis history
- Downloadable reports

**Powered by:**
- 🤖 Google Gemini 1.5 Flash
- 🔗 LangChain
- 📊 textstat / NLTK
        """)

        st.divider()

        # History
        if st.session_state.history:
            st.markdown("### 🕒 History")
            for entry in st.session_state.history[:8]:
                icons = {"Easy": "🟢", "Medium": "🟡", "Advanced": "🔴"}
                st.markdown(
                    f'<div class="hist-entry">'
                    f'{icons.get(entry["level"],"📖")} <strong>{entry["level"]}</strong> '
                    f'({entry["confidence"]}%)<br>'
                    f'<small style="color:#9ca3af">{entry["timestamp"]}</small><br>'
                    f'<small>{entry["preview"]}</small>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
            if st.button("🗑️ Clear History"):
                st.session_state.history = []
                st.rerun()


# ---------------------------------------------------------------------------
# Tab 1 – Single Text Analysis
# ---------------------------------------------------------------------------

def tab_analyze():
    st.markdown("## 🔍 Analyze Text")
    st.markdown(
        '<div class="info-banner">Paste text below or upload a <b>.txt</b> / <b>.pdf</b> file. '
        'Minimum 10 words required.</div>',
        unsafe_allow_html=True,
    )

    # File upload
    uploaded = st.file_uploader(
        "Upload a file (optional)",
        type=["txt", "pdf"],
        help="Supports .txt and .pdf files",
    )

    file_text = ""
    if uploaded:
        if uploaded.name.endswith(".pdf"):
            with st.spinner("Extracting PDF text…"):
                try:
                    file_text = extract_text_from_pdf(uploaded.read())
                    st.success(f"✅ PDF extracted — {len(file_text.split())} words")
                except RuntimeError as exc:
                    st.error(f"PDF extraction failed: {exc}")
        else:
            file_text = uploaded.read().decode("utf-8", errors="replace")
            st.success(f"✅ File loaded — {len(file_text.split())} words")

    # Text area – pre-fill from file if available
    text_input = st.text_area(
        "Paste or type your text here",
        value=file_text,
        height=260,
        placeholder="Enter at least 10 words of text to analyse…",
    )

    # Live word / char count
    wc = len(text_input.split()) if text_input.strip() else 0
    cc = len(text_input)
    col_wc, col_cc, _ = st.columns([1, 1, 4])
    col_wc.caption(f"📝 Words: **{wc}**")
    col_cc.caption(f"🔤 Characters: **{cc}**")

    # Analyse button
    btn_col, _ = st.columns([1, 3])
    with btn_col:
        analyse_btn = st.button("🚀 Analyse Text", type="primary", use_container_width=True)

    if analyse_btn:
        if not text_input.strip():
            st.warning("⚠️ Please enter some text before analysing.")
            return

        analyzer = _get_analyzer()
        api_key  = os.getenv("GOOGLE_API_KEY", "")
        if not api_key or api_key == "your_api_key":
            st.error("❌ Please set your GOOGLE_API_KEY in the .env file.")
            return

        with st.spinner("🤖 Analysing with Gemini AI…"):
            try:
                result = analyzer.analyze(text_input)
                stats  = compute_text_statistics(text_input)

                st.session_state.last_result = result
                st.session_state.last_stats  = stats
                st.session_state.last_text   = text_input
                _add_to_history(text_input, result)
                st.success("✅ Analysis complete!")

            except ValueError as exc:
                st.warning(f"⚠️ {exc}")
                return
            except RuntimeError as exc:
                st.error(f"❌ {exc}")
                return

    # Render results if available
    if st.session_state.last_result:
        st.divider()
        _render_results(
            st.session_state.last_result,
            st.session_state.last_stats,
            st.session_state.last_text,
        )


# ---------------------------------------------------------------------------
# Tab 2 – Compare Texts
# ---------------------------------------------------------------------------

def tab_compare():
    st.markdown("## ⚖️ Compare Two Texts")
    st.markdown(
        '<div class="info-banner">Enter two texts to analyse and compare their reading levels side-by-side.</div>',
        unsafe_allow_html=True,
    )

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("#### Text A")
        text_a = st.text_area("Text A", height=220, key="cmp_a", label_visibility="collapsed",
                              placeholder="Paste Text A here…")
        wc_a = len(text_a.split()) if text_a.strip() else 0
        st.caption(f"Words: **{wc_a}**")

    with col_b:
        st.markdown("#### Text B")
        text_b = st.text_area("Text B", height=220, key="cmp_b", label_visibility="collapsed",
                              placeholder="Paste Text B here…")
        wc_b = len(text_b.split()) if text_b.strip() else 0
        st.caption(f"Words: **{wc_b}**")

    btn_col, _ = st.columns([1, 3])
    with btn_col:
        compare_btn = st.button("🔄 Compare Texts", type="primary", use_container_width=True)

    if compare_btn:
        if not text_a.strip() or not text_b.strip():
            st.warning("⚠️ Please provide both texts.")
            return

        analyzer = _get_analyzer()
        api_key  = os.getenv("GOOGLE_API_KEY", "")
        if not api_key or api_key == "your_api_key":
            st.error("❌ Please set your GOOGLE_API_KEY in the .env file.")
            return

        with st.spinner("🤖 Comparing with Gemini AI…"):
            try:
                cmp = analyzer.compare(text_a, text_b)
                st.session_state.compare_result_a = cmp.get("text_a", {})
                st.session_state.compare_result_b = cmp.get("text_b", {})
                st.session_state.compare_stats_a  = compute_text_statistics(text_a)
                st.session_state.compare_stats_b  = compute_text_statistics(text_b)
                st.session_state["compare_summary"] = cmp.get("comparison_summary", "")
                st.success("✅ Comparison complete!")
            except (ValueError, RuntimeError) as exc:
                st.error(f"❌ {exc}")
                return

    # Show results
    if st.session_state.compare_result_a and st.session_state.compare_result_b:
        st.divider()
        summary = st.session_state.get("compare_summary", "")
        if summary:
            st.markdown("### 📋 Comparison Summary")
            st.info(summary)
            st.divider()

        col_a, col_b = st.columns(2)

        with col_a:
            st.markdown("### 📄 Text A Results")
            r = st.session_state.compare_result_a
            s = st.session_state.compare_stats_a
            st.markdown(_badge_html(r["level"]), unsafe_allow_html=True)
            st.progress(r["confidence"] / 100)
            st.caption(f"Confidence: {r['confidence']}%")
            st.info(r["reason"])
            st.metric("Words", s.get("Word Count", "—"))
            st.metric("Flesch Ease", s.get("Flesch Reading Ease", "—"))

        with col_b:
            st.markdown("### 📄 Text B Results")
            r = st.session_state.compare_result_b
            s = st.session_state.compare_stats_b
            st.markdown(_badge_html(r["level"]), unsafe_allow_html=True)
            st.progress(r["confidence"] / 100)
            st.caption(f"Confidence: {r['confidence']}%")
            st.info(r["reason"])
            st.metric("Words", s.get("Word Count", "—"))
            st.metric("Flesch Ease", s.get("Flesch Reading Ease", "—"))


# ---------------------------------------------------------------------------
# Tab 3 – Analysis History
# ---------------------------------------------------------------------------

def tab_history():
    st.markdown("## 🕒 Analysis History")
    if not st.session_state.history:
        st.info("No analyses yet. Head to the **Analyze** tab to get started!")
        return

    st.markdown(f"**{len(st.session_state.history)}** analyses recorded this session.")

    level_icons = {"Easy": "🟢", "Medium": "🟡", "Advanced": "🔴"}
    for i, entry in enumerate(st.session_state.history):
        icon = level_icons.get(entry["level"], "📖")
        with st.expander(
            f"{icon} [{entry['timestamp']}] {entry['level']} ({entry['confidence']}%) — {entry['preview']}",
            expanded=(i == 0),
        ):
            st.markdown(f"**Level:** {entry['level']}")
            st.markdown(f"**Confidence:** {entry['confidence']}%")
            st.caption(f"Analysed at {entry['timestamp']}")
            st.text(entry['preview'])

    if st.button("🗑️ Clear All History"):
        st.session_state.history = []
        st.rerun()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    render_sidebar()

    st.markdown("# 📚 Reading Level Analyzer")
    st.markdown("*Powered by Google Gemini · LangChain · textstat*")
    st.divider()

    tab1, tab2, tab3 = st.tabs(["🔍 Analyze", "⚖️ Compare", "🕒 History"])

    with tab1:
        tab_analyze()

    with tab2:
        tab_compare()

    with tab3:
        tab_history()


if __name__ == "__main__":
    main()
