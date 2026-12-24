import os
import streamlit as st
from matcher import match, read_pdf

st.set_page_config(page_title="Resume–Job Matcher", layout="wide")
st.title("Resume–Job Matcher")
st.caption("A screening aid, not a hiring decision. Text is sent to the Anthropic API.")

def get_input(label, col):
    with col:
        pdf = st.file_uploader(f"{label} PDF", type="pdf", key=label)
        text = st.text_area(f"…or paste the {label.lower()}", height=250)
    return read_pdf(pdf.getvalue()) if pdf else text

left, right = st.columns(2)
try:
    resume, job = get_input("Resume", left), get_input("Job description", right)
    if st.button("Match", type="primary"):
        if not os.getenv("ANTHROPIC_API_KEY"):
            st.error("Add ANTHROPIC_API_KEY to .env")
        else:
            with st.spinner("Matching…"):
                res = match(resume, job)
            a, b, c, d = st.columns(4)
            a.metric("Score", f"{res['score']}%")
            b.metric("Verified-only score", f"{res['verified_score']}%")
            c.metric("Time", f"{res['seconds']}s")
            d.metric("LLM tokens", res["tokens"])
            bad = sum(not r["verified"] for r in res["rows"])
            if bad:
                st.warning(f"{bad} quote(s) not found in the resume. Check them by hand.")
            st.dataframe(res["rows"], use_container_width=True)
            with st.expander("Redacted resume (what the matcher saw)"):
                st.text(res["redacted_resume"])
except Exception as e:
    st.error(str(e))
