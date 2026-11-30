"""
Head-to-Head Comparator View — Side-by-Side Product / Opinion Showdown.
"""

import pandas as pd
import streamlit as st

from lingualens.comparator import compare_texts
from ui.theme import sentiment_badge_html


def render_compare(engine, palette: dict):
    st.title("Head-to-Head Comparator")
    st.caption("Compare two products, competitors, or multilingual reviews aspect-by-aspect.")

    with st.container(border=True):
        c1, c2 = st.columns(2)
        with c1:
            label_a = st.text_input("Entity / Source A Label", value="Phone Alpha", key="cmp_lbl_a")
            text_a = st.text_area(
                "Review or Feedback A",
                value="The camera is brilliant and the display is very bright, though the price is slightly expensive.",
                height=130,
                key="cmp_txt_a",
            )
        with c2:
            label_b = st.text_input("Entity / Source B Label", value="Phone Beta", key="cmp_lbl_b")
            text_b = st.text_area(
                "Review or Feedback B",
                value="Battery backup is awesome and price is affordable, but camera quality is blurry and software is laggy.",
                height=130,
                key="cmp_txt_b",
            )

        targets = st.text_input(
            "Shared Stance Targets (comma-separated)",
            value="camera, battery, price",
            key="cmp_targets",
        )

        run_cmp = st.button("Compare Side-by-Side", type="primary", use_container_width=True)

    if run_cmp:
        cmp_res = compare_texts(
            text_a,
            text_b,
            label_a=label_a.strip() or "Source A",
            label_b=label_b.strip() or "Source B",
            targets=targets or None,
            engine=engine,
        )
        st.session_state.cmp_result = cmp_res

    cmp_res = st.session_state.get("cmp_result")
    if not cmp_res:
        return

    res_a = cmp_res["result_a"]
    res_b = cmp_res["result_b"]
    deltas = cmp_res["deltas"]

    st.divider()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Overall Advantage", cmp_res["overall_advantage"])
    m2.metric(f"{cmp_res['label_a']} Aspect Wins", cmp_res["wins_a"])
    m3.metric(f"{cmp_res['label_b']} Aspect Wins", cmp_res["wins_b"])
    m4.metric("Valence Delta (B − A)", f"{deltas['valence']:+.3f}")

    col_a, col_b = st.columns(2)
    with col_a:
        with st.container(border=True):
            st.markdown(f"### {cmp_res['label_a']}")
            st.markdown(sentiment_badge_html(res_a["overall_sentiment"], palette), unsafe_allow_html=True)
            st.caption(f"Language: {res_a['language_info']['display']} | Emotion: {res_a['affect']['primary_emotion']}")
            st.write(f"Valence: **{res_a['valence']:.2f}** | Arousal: **{res_a['arousal']:.2f}**")
    with col_b:
        with st.container(border=True):
            st.markdown(f"### {cmp_res['label_b']}")
            st.markdown(sentiment_badge_html(res_b["overall_sentiment"], palette), unsafe_allow_html=True)
            st.caption(f"Language: {res_b['language_info']['display']} | Emotion: {res_b['affect']['primary_emotion']}")
            st.write(f"Valence: **{res_b['valence']:.2f}** | Arousal: **{res_b['arousal']:.2f}**")

    st.subheader("Aspect-by-Aspect Showdown Matrix")
    if cmp_res["aspect_matrix"]:
        st.dataframe(pd.DataFrame(cmp_res["aspect_matrix"]), use_container_width=True, hide_index=True)
    else:
        st.info("No overlapping or explicit aspects extracted from either text.")
