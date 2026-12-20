import joblib
import pandas as pd
import streamlit as st

import project_utils as U

st.set_page_config(page_title="Banking Support Intent Router", page_icon="🏦", layout="centered")


@st.cache_resource(show_spinner="Loading model ...")
def load_bundle(path="banking_router_model.joblib"):
    return joblib.load(path)


try:
    bundle = load_bundle()
except Exception:
    st.error("The model file 'banking_router_model.joblib' could not be loaded. Keep it in the same folder as app.py (and use the versions in requirements.txt).")
    st.stop()

EXAMPLES = [
    "I still haven't received my new card, it has been two weeks",
    "Why was I charged twice for the same payment?",
    "I think someone stole my card, please block it",
    "My transfer to my friend has not arrived yet",
    "What is the exchange rate you use?",
    "The top up I made is still pending",
    "Can you recommend a good pizza place nearby?",
]

st.title("🏦 Banking Support Intent Router")
st.caption("Paste a customer message → get the predicted intent, the team to route it to, and the words that drove the decision.")

with st.sidebar:
    st.header("About this model")
    m = bundle["metrics"]
    st.write(f"**Model:** {bundle['selected_model']} on `{bundle['feature_kind']}` features")
    st.write(f"**Test accuracy:** {m['test_accuracy']:.1%}  \n**Test macro-F1:** {m['test_macro_f1']:.3f}  \n**Team-level accuracy:** {m['team_accuracy']:.1%}")
    st.write(f"**Abstain threshold:** {bundle['threshold']:.2f}")
    st.info("Decision support only. A human agent should review low-confidence and urgent (fraud / security) cases. "
            "English only; trained on the public BANKING77 dataset (CC BY 4.0, PolyAI).")


def _use_example():
    if st.session_state.example != "—":
        st.session_state.msg = st.session_state.example


st.selectbox("Try an example (optional)", ["—"] + EXAMPLES, key="example", on_change=_use_example)
text = st.text_area("Customer message", key="msg", height=110, max_chars=U.MAX_CHARS,
                    placeholder="e.g. I still haven't received my new card")

if st.button("Route this message", type="primary"):
    clean, errors, warns = U.validate_query(text)
    for w in warns:
        st.warning(w)
    if errors:
        for e in errors:
            st.error(e)
        st.stop()

    try:
        res = U.predict_with_abstain(bundle, clean)
    except Exception:
        st.error("Something went wrong while analysing this message. Please rephrase it and try again.")
        st.stop()

    score_label = "Confidence (calibrated probability)" if bundle["score_kind"].startswith("calibrated") else "Model score (not a calibrated probability)"

    if res["abstain"]:
        st.warning(f"🤷 **Not sure — route to: {U.OTHER_TEAM}**  \nReason: {res['reason']}.")
        st.caption(f"Closest intent (for reference only): {U.pretty(res['intent'])}")
    else:
        st.success(f"**Route to: {res['team']}**")
        if res["team"] in U.HIGH_PRIORITY_TEAMS:
            st.error("⚠️ High priority: possible fraud / security issue.")
        c1, c2 = st.columns(2)
        c1.metric("Predicted intent", U.pretty(res["intent"]))
        c2.metric(score_label, f"{res['confidence']:.0%}")
        st.write("**Suggested action:** " + U.TEAM_ACTIONS[res["team"]])

    st.subheader("Top 3 candidate intents")
    st.dataframe(pd.DataFrame([(U.pretty(n), f"{s:.0%}") for n, s in res["top3"]], columns=["intent", "score"]), hide_index=True)

    st.subheader("Why? (LIME explanation)")
    try:
        with st.spinner("Explaining ..."):
            idx, weights = U.explain_text(bundle, clean)
        st.markdown(U.highlight_html(clean, weights), unsafe_allow_html=True)
        st.caption("Green words push towards the intent shown above, red words push against it. "
                   "Explanations are approximations and show association, not causation.")
        if weights:
            st.bar_chart(pd.DataFrame(weights, columns=["word", "influence"]).set_index("word"))
    except Exception:
        st.info("An explanation could not be generated for this message.")
