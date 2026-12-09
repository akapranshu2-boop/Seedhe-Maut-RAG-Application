
import streamlit as st


question = st.text_input(
    "What do you want to understand?"
)

selected_lyric = st.text_area(
    "Selected lyric (optional)"
)

if st.button("Break Down the Bars"):

    if question.strip() or selected_lyric.strip():

        with st.spinner("Breaking down the bars..."):

            def bar_breakdown_ai(question, selected_lyric):
                ...

            answer, sources = bar_breakdown_ai(
                question=question or "Explain this lyric.",
                selected_lyric=selected_lyric or None
            )

        st.markdown("### AI Interpretation")
        st.write(answer)

        st.markdown("### Retrieved Sources")

        for _, row in sources.iterrows():
            st.markdown(f"**{row['title']}**")
            st.caption(
                f"{row['start_timestamp']} - "
                f"{row['end_timestamp']}"
            )
            st.write(row["text"])
  