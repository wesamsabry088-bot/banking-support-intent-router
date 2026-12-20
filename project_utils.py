"""Shared helpers for the Banking Support Intent Router (notebook + Streamlit app)."""
import html
import re

import numpy as np

SEED = 42
MIN_CHARS = 3
MAX_CHARS = 500          # BANKING77's longest message is 433 characters

# ---------------------------------------------------------------- text / labels
def clean_label(name):
    """'Refund_not_showing_up' -> 'refund_not_showing_up'; 'reverted_card_payment?' -> 'reverted_card_payment'."""
    return re.sub(r"[^a-z0-9_]+", "", str(name).strip().lower().replace(" ", "_"))


def normalize_text(s):
    s = "" if s is None else str(s)
    return re.sub(r"\s+", " ", s).strip()


LENGTH_FEATURE_NAMES = ["char_len", "word_len", "n_digits", "has_question_mark"]


def length_features(texts):
    """Simple count features (used only if validation shows they help)."""
    rows = []
    for t in texts:
        t = str(t)
        rows.append([len(t), len(t.split()), sum(c.isdigit() for c in t), int("?" in t)])
    return np.array(rows, dtype=float)


def length_feature_names_out(transformer, input_features=None):
    return np.array(LENGTH_FEATURE_NAMES, dtype=object)


# ---------------------------------------------------------------- routing (our own design: 5 teams)
TEAM_MAP = {
    "activate_my_card": "Cards & ATM", "age_limit": "Account & Fees",
    "apple_pay_or_google_pay": "Cards & ATM", "atm_support": "Cards & ATM",
    "automatic_top_up": "Transfers & Top-ups", "balance_not_updated_after_bank_transfer": "Transfers & Top-ups",
    "balance_not_updated_after_cheque_or_cash_deposit": "Transfers & Top-ups", "beneficiary_not_allowed": "Transfers & Top-ups",
    "cancel_transfer": "Transfers & Top-ups", "card_about_to_expire": "Cards & ATM",
    "card_acceptance": "Cards & ATM", "card_arrival": "Cards & ATM",
    "card_delivery_estimate": "Cards & ATM", "card_linking": "Cards & ATM",
    "card_not_working": "Cards & ATM", "card_payment_fee_charged": "Payments & Refunds",
    "card_payment_not_recognised": "Security & Fraud", "card_payment_wrong_exchange_rate": "Account & Fees",
    "card_swallowed": "Cards & ATM", "cash_withdrawal_charge": "Cards & ATM",
    "cash_withdrawal_not_recognised": "Security & Fraud", "change_pin": "Cards & ATM",
    "compromised_card": "Security & Fraud", "contactless_not_working": "Cards & ATM",
    "country_support": "Account & Fees", "declined_card_payment": "Payments & Refunds",
    "declined_cash_withdrawal": "Cards & ATM", "declined_transfer": "Transfers & Top-ups",
    "direct_debit_payment_not_recognised": "Security & Fraud", "disposable_card_limits": "Cards & ATM",
    "edit_personal_details": "Account & Fees", "exchange_charge": "Account & Fees",
    "exchange_rate": "Account & Fees", "exchange_via_app": "Account & Fees",
    "extra_charge_on_statement": "Account & Fees", "failed_transfer": "Transfers & Top-ups",
    "fiat_currency_support": "Account & Fees", "get_disposable_virtual_card": "Cards & ATM",
    "get_physical_card": "Cards & ATM", "getting_spare_card": "Cards & ATM",
    "getting_virtual_card": "Cards & ATM", "lost_or_stolen_card": "Security & Fraud",
    "lost_or_stolen_phone": "Security & Fraud", "order_physical_card": "Cards & ATM",
    "passcode_forgotten": "Account & Fees", "pending_card_payment": "Payments & Refunds",
    "pending_cash_withdrawal": "Cards & ATM", "pending_top_up": "Transfers & Top-ups",
    "pending_transfer": "Transfers & Top-ups", "pin_blocked": "Cards & ATM",
    "receiving_money": "Transfers & Top-ups", "refund_not_showing_up": "Payments & Refunds",
    "request_refund": "Payments & Refunds", "reverted_card_payment": "Payments & Refunds",
    "supported_cards_and_currencies": "Account & Fees", "terminate_account": "Account & Fees",
    "top_up_by_bank_transfer_charge": "Transfers & Top-ups", "top_up_by_card_charge": "Transfers & Top-ups",
    "top_up_by_cash_or_cheque": "Transfers & Top-ups", "top_up_failed": "Transfers & Top-ups",
    "top_up_limits": "Transfers & Top-ups", "top_up_reverted": "Transfers & Top-ups",
    "topping_up_by_card": "Transfers & Top-ups", "transaction_charged_twice": "Payments & Refunds",
    "transfer_fee_charged": "Transfers & Top-ups", "transfer_into_account": "Transfers & Top-ups",
    "transfer_not_received_by_recipient": "Transfers & Top-ups", "transfer_timing": "Transfers & Top-ups",
    "unable_to_verify_identity": "Account & Fees", "verify_my_identity": "Account & Fees",
    "verify_source_of_funds": "Account & Fees", "verify_top_up": "Transfers & Top-ups",
    "virtual_card_not_working": "Cards & ATM", "visa_or_mastercard": "Cards & ATM",
    "why_verify_identity": "Account & Fees", "wrong_amount_of_cash_received": "Cards & ATM",
    "wrong_exchange_rate_for_cash_withdrawal": "Account & Fees",
}

TEAM_ACTIONS = {
    "Cards & ATM": "Check card status / tracking, help with activation, PIN, digital wallets, ATM issues or ordering a card.",
    "Payments & Refunds": "Review the card payment (declined, pending, duplicated, reverted) and start a refund or dispute if needed.",
    "Security & Fraud": "URGENT: help freeze or replace the card, secure the account and review unrecognised transactions.",
    "Transfers & Top-ups": "Check transfer or top-up status, fees and limits; trace the payment if it is late or missing.",
    "Account & Fees": "Help with identity verification, personal details, account settings, exchange rates or unexpected fees.",
}
HIGH_PRIORITY_TEAMS = {"Security & Fraud"}
OTHER_TEAM = "Other / Human agent"


def pretty(intent):
    return intent.replace("_", " ")


# ---------------------------------------------------------------- input validation (used by the app)
def validate_query(text):
    """Return (clean_text, errors, warnings). Never raises."""
    errors, warns = [], []
    if text is None or not str(text).strip():
        return "", ["The message is empty. Please type what the customer wrote."], warns
    clean = normalize_text(text)
    if len(clean) < MIN_CHARS:
        errors.append(f"The message is too short (minimum {MIN_CHARS} characters).")
    if len(clean) > MAX_CHARS:
        errors.append(f"The message is too long ({len(clean)} characters; maximum {MAX_CHARS}).")
    letters = re.findall(r"[^\W\d_]", clean)
    if not letters:
        errors.append("The message must contain letters, not only numbers or symbols.")
    else:
        non_ascii = sum(1 for ch in letters if ord(ch) > 127)
        if non_ascii / len(letters) > 0.3:
            errors.append("This model understands English only. Please write the message in English.")
    if not errors and len(clean.split()) < 2:
        warns.append("Very short message: the model may not be confident and may send it to a human agent.")
    return clean, errors, warns


# ---------------------------------------------------------------- scores / abstain
def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def get_scores(model, X):
    """Class probabilities if the model has them, else a softmax of the decision scores (then they are only *scores*)."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)
    return softmax(model.decision_function(X))


def predict_with_abstain(bundle, clean_text):
    model, names, thr = bundle["model"], bundle["label_names"], bundle["threshold"]
    tokens = re.findall(r"\w+", clean_text.lower())
    known = [t for t in tokens if t in bundle["vocab"]]
    scores = get_scores(model, [clean_text])[0]
    order = np.argsort(scores)[::-1][:3]
    top3 = [(names[i], float(scores[i])) for i in order]
    intent, conf = top3[0]
    reason = None
    if not known:
        reason = "none of the words were seen in the training data"
    elif conf < thr:
        reason = f"confidence {conf:.2f} is below the threshold {thr:.2f}"
    team = OTHER_TEAM if reason else TEAM_MAP.get(intent, OTHER_TEAM)
    return {"intent": intent, "confidence": conf, "top3": top3, "abstain": reason is not None,
            "reason": reason, "team": team, "closest_team": TEAM_MAP.get(intent, OTHER_TEAM)}


# ---------------------------------------------------------------- explanations (LIME)
def explain_text(bundle, clean_text, num_features=8, num_samples=500, seed=SEED):
    """LIME explanation for the model's top class. Returns (class_index, [(word, weight), ...])."""
    from lime.lime_text import LimeTextExplainer
    model = bundle["model"]
    explainer = LimeTextExplainer(class_names=list(bundle["label_names"]), random_state=seed)
    idx = int(np.argmax(get_scores(model, [clean_text])[0]))
    exp = explainer.explain_instance(clean_text, lambda x: get_scores(model, list(x)),
                                     num_features=num_features, num_samples=num_samples, labels=[idx])
    return idx, exp.as_list(label=idx)


def highlight_html(text, weights):
    """Colour the words of `text`: green = pushes towards the predicted intent, red = pushes away."""
    w = {k.lower(): v for k, v in dict(weights).items()}
    mx = max([abs(v) for v in w.values()] + [1e-9])
    out = []
    for tok in re.split(r"(\W+)", text):
        v = w.get(tok.lower())
        if v is None or not tok.strip():
            out.append(html.escape(tok))
        else:
            a = 0.15 + 0.6 * abs(v) / mx
            col = f"rgba(0,150,60,{a:.2f})" if v > 0 else f"rgba(210,40,40,{a:.2f})"
            out.append(f'<span style="background:{col};padding:1px 4px;border-radius:4px">{html.escape(tok)}</span>')
    return "".join(out)

