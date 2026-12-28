"""Hotel Revenue Manager: deposit advisor.

Run:  double-click run_app.bat (or, from this folder: streamlit run app.py)
Needs models/deposit_model.joblib, written by the last cell of hotel_deposit.ipynb.
The app re-implements nothing: it loads the notebook's pipeline, cutoff and booking groups.
"""
from datetime import date, timedelta
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

HERE = Path(__file__).parent
MODEL_FILE = HERE / "models" / "deposit_model.joblib"
FIGURES = HERE.parent / "figures"  # written by the notebook, in the project folder

st.set_page_config(page_title="Deposit advisor", page_icon="🏨", layout="wide")


@st.cache_resource
def load_bundle():
    return joblib.load(MODEL_FILE)


if not MODEL_FILE.exists():
    st.error("Model file not found. Run `hotel_deposit.ipynb` from top to bottom first: its last cell "
             "saves `gui/models/deposit_model.joblib`.")
    st.stop()

B = load_bundle()
FEATURES = B["categorical"] + B["numeric"]
ADDON_NAMES = {c: c.removeprefix("addon_").replace("_", " ").capitalize() for c in B["addons"]}


# ---------- scoring: the notebook's model and cutoff ----------
def score(bookings: pd.DataFrame) -> pd.DataFrame:
    """Add risk, expected room-nights lost and the deposit decision to a table of bookings."""
    out = bookings.copy()
    out["risk"] = B["model"].predict_proba(out[FEATURES])[:, 1]
    out["expected_nights_lost"] = out.risk * out.nights if B["by_nights"] else out.risk
    out["has_deposit"] = out.deposit_type != "No deposit"
    out["ask_deposit"] = ~out.has_deposit & (out.expected_nights_lost >= B["cutoff"])
    return out


def booking_group(row: pd.Series) -> int:
    """Nearest k-means group of the flagged bookings (section 7)."""
    x = row.copy()
    x["total_guests"] = x.adults + x.children
    X = np.log1p(pd.DataFrame([x[B["cluster_features"]]]).astype(float))
    return int(B["cluster_model"].predict(B["cluster_scaler"].transform(X))[0])


def drivers(row: pd.DataFrame, top: int = 4):
    """What pushes this booking's risk up or down: weight x value in the logistic model.
    Returns None for models without weights (e.g. a decision tree)."""
    pre, clf = B["model"][:-1], B["model"][-1]
    if not hasattr(clf, "coef_"):
        return None
    x = pre.transform(row[FEATURES])
    x = x.toarray()[0] if hasattr(x, "toarray") else np.asarray(x)[0]
    names = [n.split("__", 1)[1] for n in pre.get_feature_names_out()]
    effect = pd.Series(x * clf.coef_[0], index=names)
    effect = effect[effect != 0].sort_values()
    return effect.tail(top)[::-1], effect.head(top)


LABELS = {"lead_time": "Lead time (days)", "adr_egp": "Room rate (EGP)", "n_addons": "Add-ons",
          "guest_years": "Years as a guest", "prev_bookings": "Earlier bookings",
          "prev_cancellations": "Earlier cancellations", "arrival_month": "Arrival month"}


def nice(name: str, booking: pd.Series) -> str:
    """'booking_channel_Online travel agency' -> 'Booking channel: Online travel agency', 'nights' -> 'Nights: 3'."""
    for c in B["categorical"]:
        if name.startswith(c + "_"):
            return f"{c.replace('_', ' ').capitalize()}: {name[len(c) + 1:]}"
    if name in ADDON_NAMES:
        return f"{ADDON_NAMES[name]}: {'yes' if booking[name] else 'no'}"
    return f"{LABELS.get(name, name.replace('_', ' ').capitalize())}: {booking[name]:g}"


# ---------- guest history, same rule as the notebook (only what was known when booking) ----------
def guest_facts(guest_id: str, booked: pd.Timestamp) -> dict:
    g = B["guests"][B["guests"].guest_id == guest_id]
    past = g[g.booking_date < booked]
    known = past[past.reservation_status_date < booked]
    last = g.iloc[-1]
    return {"country_region": last.country_region, "age": float(last.age), "customer_type": last.customer_type,
            "loyalty_tier": last.loyalty_tier, "prev_bookings": len(past), "prev_cancellations": int(known.cancelled.sum()),
            "guest_years": max((booked - last.registration_date).days / 365.25, 0) if pd.notna(last.registration_date) else 0.0}


def pick(label, column, default, key=None):
    options = B["choices"][column]
    return st.selectbox(label, options, index=options.index(default) if default in options else 0, key=key)


# ---------- page ----------
st.title("🏨 Deposit advisor")
st.caption(f"Model: **{B['policy']}** · a booking is asked for a deposit when it falls in the riskiest 10% "
           "of bookings (only bookings with no deposit yet).")

tab_one, tab_file, tab_policy = st.tabs(["New booking", "Score a file", "Policy and results"])

with tab_one:
    left, right = st.columns([1.1, 1])
    with left:
        st.subheader("Booking")
        c1, c2 = st.columns(2)
        booked = c1.date_input("Booking date", date.today())
        arrival = c2.date_input("Arrival date", date.today() + timedelta(days=30), min_value=booked)
        c1, c2, c3 = st.columns(3)
        hotel = pick("Hotel", "hotel", "City")
        nights = c1.number_input("Nights", 1, 60, 3)
        adults = c2.number_input("Adults", 1, 10, 2)
        children = c3.number_input("Children", 0, 10, 0)
        c1, c2 = st.columns(2)
        with c1:
            room = pick("Room type", "room_type", "Standard")
            channel = pick("Booking channel", "booking_channel", "Online travel agency")
        with c2:
            meal = pick("Meal plan", "meal_plan", "Breakfast")
            deposit = pick("Deposit already taken", "deposit_type", "No deposit")
        c1, c2 = st.columns(2)
        adr = c1.number_input("Room rate per night (EGP)", 1, 100_000, int(B["medians"].adr_egp), step=100)
        requests = c2.number_input("Special requests", 0, 10, 0)
        addons = st.multiselect("Add-ons", list(ADDON_NAMES), format_func=ADDON_NAMES.get)

        st.subheader("Guest")
        guest_ids = ["New guest"] + sorted(B["guests"].guest_id.unique())
        guest = st.selectbox("Guest", guest_ids, help="Pick a known guest to fill in their profile and history.")
        known = guest_facts(guest, pd.Timestamp(booked)) if guest != "New guest" else {}
        c1, c2 = st.columns(2)
        with c1:
            tier = pick("Loyalty tier", "loyalty_tier", known.get("loyalty_tier", "Standard"), key=f"tier{guest}")
            ctype = pick("Customer type", "customer_type", known.get("customer_type", "Transient"), key=f"type{guest}")
            age = st.number_input("Age", 18, 100, int(known.get("age", B["medians"].age)), key=f"age{guest}")
        with c2:
            country = pick("Country / region", "country_region", known.get("country_region", "Egypt"), key=f"cty{guest}")
            prev_b = st.number_input("Earlier bookings", 0, 50, known.get("prev_bookings", 0), key=f"pb{guest}")
            prev_c = st.number_input("Earlier cancellations", 0, 50, known.get("prev_cancellations", 0), key=f"pc{guest}")
        years = known.get("guest_years", 0.0)

    booking = pd.DataFrame([{
        "hotel": hotel, "room_type": room, "meal_plan": meal, "booking_channel": channel, "deposit_type": deposit,
        "country_region": country, "customer_type": ctype, "loyalty_tier": tier,
        "lead_time": (arrival - booked).days, "nights": nights, "adults": adults, "children": children,
        "adr_egp": adr, "special_requests": requests, "arrival_month": arrival.month, "age": age,
        "guest_years": years, "prev_bookings": prev_b, "prev_cancellations": min(prev_c, prev_b),
        "n_addons": len(addons), **{a: int(a in addons) for a in B["addons"]},
    }])
    r = score(booking).iloc[0]

    with right:
        st.subheader("Decision")
        if r.ask_deposit:
            st.error("### Ask for a deposit")
            st.write(B["cluster_advice"][booking_group(r)])
        elif r.has_deposit:
            st.success("### No extra deposit needed")
            st.write(f"This booking already has a **{deposit.lower()}** deposit.")
        else:
            st.success("### No deposit needed")
            st.write("This booking is not among the riskiest 10%.")

        c1, c2, c3 = st.columns(3)
        c1.metric("Cancellation risk", f"{r.risk:.0%}", f"{(r.risk - B['base_rate']) * 100:+.0f} pts vs average",
                  delta_color="inverse")
        c2.metric("Expected room-nights lost", f"{r.risk * nights:.1f}")
        c3.metric("Lead time", f"{r.lead_time} days")
        cut = B["cutoff"]
        st.progress(min(r.expected_nights_lost / (2 * cut), 1.0),
                    text=f"Score {r.expected_nights_lost:.2f} · deposit from {cut:.2f}")

        d = drivers(booking)
        if d is not None:
            up, down = d
            st.markdown("**Why?** What moves this booking's risk the most:")
            c1, c2 = st.columns(2)
            c1.markdown("🔺 Raises risk\n" + "".join(f"\n- {nice(n, r)}" for n, v in up.items() if v > 0))
            c2.markdown("🔻 Lowers risk\n" + "".join(f"\n- {nice(n, r)}" for n, v in down.items() if v < 0))

with tab_file:
    st.write("Upload new bookings (CSV or Excel) with the model's columns. Each one gets its risk and the decision.")
    template = pd.DataFrame(columns=FEATURES)
    st.download_button("Download an empty template", template.to_csv(index=False), "bookings_template.csv", "text/csv")
    file = st.file_uploader("Bookings file", type=["csv", "xlsx"])
    if file:
        data = pd.read_csv(file) if file.name.endswith(".csv") else pd.read_excel(file)
        missing = [c for c in FEATURES if c not in data.columns]
        if missing:
            st.error("Missing columns: " + ", ".join(missing))
        else:
            out = score(data).sort_values("expected_nights_lost", ascending=False)
            c1, c2, c3 = st.columns(3)
            c1.metric("Bookings", len(out))
            c2.metric("Ask for a deposit", f"{out.ask_deposit.sum()} ({out.ask_deposit.mean():.0%})")
            c3.metric("Expected room-nights lost", f"{(out.risk * out.nights).sum():,.0f}")
            shown = ["ask_deposit", "risk", "expected_nights_lost"] + [c for c in data.columns if c not in ("risk",)]
            st.dataframe(out[shown].style.format({"risk": "{:.0%}", "expected_nights_lost": "{:.2f}"}), hide_index=True)
            st.download_button("Download results", out.to_csv(index=False), "bookings_scored.csv", "text/csv")

with tab_policy:
    v = B["policy_value"]
    ours = v.loc[B["policy"]]
    c1, c2, c3 = st.columns(3)
    c1.metric("Net value per year (test bookings)", f"EGP {ours['net value / year (EGP)'] / 1e6:.2f} M")
    c2.metric("Room-nights saved per year", f"{ours['room-nights saved / year']:,.0f}")
    c3.metric("Room-nights lost (guests who walk away)", f"{ours['room-nights lost / year']:,.0f}")
    st.caption("Brief's assumptions: EGP 6,800 per room-night, a deposit prevents half the cancellations "
               "among flagged bookings, 5% of flagged guests book elsewhere.")

    c1, c2 = st.columns(2)
    c1.markdown("**Value of each policy on the test bookings (asking 10%)**")
    c1.caption("The policy was chosen on the training bookings only; these test values are the honest check.")
    table = v.assign(**{"net value / year (EGP)": v["net value / year (EGP)"] / 1e6}).rename(
        columns={"net value / year (EGP)": "net EGP M / year", "room-nights saved / year": "nights saved",
                 "room-nights lost / year": "nights lost"})
    c1.dataframe(table.style.format({"nights saved": "{:,.0f}", "nights lost": "{:,.0f}", "net EGP M / year": "{:.2f}"}))
    c2.markdown("**Ranking quality on the test bookings**")
    c2.dataframe(B["model_results"].style.format({"ROC AUC": "{:.3f}", "cancellations caught by top 10%": "{:.1%}",
                                                  "lift vs random": "{:.2f}x"}))
    st.markdown("**Two kinds of bookings get a deposit request**")
    for col, (c, g) in zip(st.columns(len(B["cluster_profile"])), B["cluster_profile"].iterrows()):
        with col.container(border=True):
            st.markdown(f"**{B['cluster_advice'][c]}**")
            st.write(f"{g.bookings:.0f} flagged bookings · {g.cancel_rate:.0%} cancel · median {g.lead_time:.0f} days "
                     f"ahead · {g.nights:.0f} nights · {g.resort_share:.0%} Resort · {g.ota_share:.0%} online agencies")

    pictures = sorted(FIGURES.glob("*.png"))
    for row in range(0, len(pictures), 2):
        for col, pic in zip(st.columns(2), pictures[row:row + 2]):
            col.image(str(pic))
