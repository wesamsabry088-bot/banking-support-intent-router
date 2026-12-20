# Banking Support Intent Router

Maps a customer's banking message to one of 77 intents (BANKING77), routes it to one of 5 support teams, shows a suggested action
and highlights the words that drove the decision. Unknown or ambiguous messages are sent to "Other / Human agent".

## Live Demo

Try the deployed application here:

[Banking Support Intent Router](https://banking-support-intent-router-68ak5r7ucks5ffku5bagsr.streamlit.app/)

## Files
| File | Purpose |
|---|---|
| `banking_router_model.joblib` | complete fitted pipeline (TF-IDF + classifier + calibration) with label names, threshold and vocabulary |
| `project_utils.py` | shared helpers: label cleaning, input validation, routing table, abstain logic, LIME helpers |
| `app.py` | Streamlit application |
| `requirements.txt` | exact package versions used for training (the saved model needs the same scikit-learn version) |
| `Banking77_Intent_Router.ipynb` | full workflow: data, cleaning, EDA, models, evaluation, XAI |

## Run locally
```bash
python -m venv venv && source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
Open http://localhost:8501

## Deploy online (Streamlit Community Cloud, free)
1. Put `app.py`, `project_utils.py`, `banking_router_model.joblib`, `requirements.txt` in a public GitHub repository.
2. Go to https://share.streamlit.io → *New app* → choose the repo, branch and `app.py` → *Deploy*.

## Data
BANKING77 — Casanueva et al. (2020), *Efficient Intent Detection with Dual Sentence Encoders*, https://arxiv.org/abs/2003.04807 ·
https://huggingface.co/datasets/PolyAI/banking77 · License CC BY 4.0.

## Limitations
English only · decision support, not an automatic decision-maker · trained on crowd-written single-domain data · the abstain threshold is a safety net, not a guarantee.
