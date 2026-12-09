
import streamlit as st


query = st.text_input("Search lyrics")

mode = st.radio(
    "Search type",
    ["Keyword", "Semantic"],
    horizontal=True
)

if st.button("Explore timestamps"):
    def find_timestamp_matches(query, mode, top_k):
        ...

    results = find_timestamp_matches(
        query,
        mode=mode,
        top_k=20
    )

    if results.empty:
        st.info("No matching lyrics found.")
    else:
        for _, row in results.iterrows():
            st.markdown(f"### {row['title']}")
            st.write(
                f"{row['start_timestamp']} - "
                f"{row['end_timestamp']}"
            )
            st.write(row["text"])
  