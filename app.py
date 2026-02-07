import streamlit as st
import pandas as pd
import numpy as np
import joblib
from datetime import datetime


st.set_page_config(
    page_title="Used Car Price Predictor",
    layout="centered",
    initial_sidebar_state="expanded"
)


st.markdown(
    """
    <style>
      /* App background */
      .stApp {
        background: radial-gradient(1200px 600px at 20% 0%, rgba(99,102,241,0.14), transparent 60%),
                    radial-gradient(1000px 500px at 80% 0%, rgba(16,185,129,0.12), transparent 55%),
                    linear-gradient(180deg, rgba(2,6,23,1), rgba(2,6,23,1));
      }

      /* Reduce top padding a bit */
      .block-container { padding-top: 1.2rem; padding-bottom: 2rem; }

      /* Global text color */
      html, body, [class*="css"]  { color: rgba(255,255,255,0.92); }

      /* Title (Hero) styling - dark glass */
      .hero {
        padding: 1.25rem 1.25rem;
        border: 1px solid rgba(255,255,255,0.10);
        border-radius: 18px;
        background: rgba(15, 23, 42, 0.55);
        box-shadow: 0 10px 30px rgba(0,0,0,0.35);
        margin-bottom: 1rem;
        backdrop-filter: blur(8px);
      }
      .hero h1 { margin: 0; font-size: 1.9rem; color: rgba(255,255,255,0.96); }
      .hero p { margin: 0.35rem 0 0 0; color: rgba(255,255,255,0.70); }

      /* Card container - dark glass */
      .card {
        border: 1px solid rgba(255,255,255,0.10);
        border-radius: 18px;
        background: rgba(15, 23, 42, 0.45);
        padding: 1.1rem 1.1rem;
        box-shadow: 0 10px 24px rgba(0,0,0,0.30);
        backdrop-filter: blur(8px);
        margin: 0.6rem 0 1rem 0;
      }

      /* Remove "ash" tab bar and repaint it to dark glass */
      .stTabs [data-baseweb="tab-list"]{
        background: rgba(15, 23, 42, 0.45) !important;
        border: 1px solid rgba(255,255,255,0.10) !important;
        border-radius: 18px !important;
        padding: 0.35rem 0.35rem !important;
        box-shadow: 0 10px 24px rgba(0,0,0,0.25) !important;
        backdrop-filter: blur(8px) !important;
      }

      /* Tab underline/divider line */
      .stTabs [data-baseweb="tab-border"]{
        background: rgba(255,255,255,0.08) !important;
      }

      /* Tabs text colors */
      .stTabs [data-baseweb="tab"]{
        color: rgba(255,255,255,0.75) !important;
        border-radius: 14px !important;
      }
      .stTabs [aria-selected="true"]{
        color: rgba(255,255,255,0.96) !important;
        background: rgba(99,102,241,0.18) !important; /* subtle accent */
      }

      /* Fix random ash containers Streamlit sometimes renders */
      div[data-testid="stContainer"],
      div[data-testid="stHorizontalBlock"],
      div[data-testid="stVerticalBlock"]{
        background: transparent !important;
        box-shadow: none !important;
      }

      /* Buttons */
      div.stButton > button {
        border-radius: 12px;
        padding: 0.6rem 1rem;
        border: 1px solid rgba(255,255,255,0.14);
        font-weight: 700;
        background: rgba(15, 23, 42, 0.45);
        color: rgba(255,255,255,0.92);
        box-shadow: none;
      }
      div.stButton > button:hover{
        border: 1px solid rgba(255,255,255,0.22);
        background: rgba(99,102,241,0.16);
      }

      /* Inputs - repaint ash to dark glass */
      div[data-baseweb="select"] > div,
      input, textarea {
        border-radius: 12px !important;
        background: rgba(15, 23, 42, 0.45) !important;
        border: 1px solid rgba(255,255,255,0.12) !important;
        color: rgba(255,255,255,0.92) !important;
        box-shadow: none !important;
      }

      /* Dropdown menu */
      ul[role="listbox"]{
        background: rgba(2,6,23,0.98) !important;
        border: 1px solid rgba(255,255,255,0.10) !important;
      }

      /* Labels */
      label, .stMarkdown, .stText, .stCaption {
        color: rgba(255,255,255,0.88) !important;
      }

      /* Success / Error / Info boxes */
      .stAlert {
        border-radius: 14px;
        border: 1px solid rgba(255,255,255,0.12);
        background: rgba(15, 23, 42, 0.55);
      }
    </style>
    """,
    unsafe_allow_html=True
)


@st.cache_resource
def load_bundle():
    b = joblib.load("used_car_price_lgb_log_with_choices.joblib")
    return b["pipeline"], b["columns"], b.get("choices", {})

model, cols, choices = load_bundle()


def nice_label(col: str) -> str:
    return col.replace("_", " ").strip().title()

def cast_text(v: str):
    v = str(v).strip()
    if v == "":
        return None
    try:
        return int(v)
    except:
        pass
    try:
        return float(v)
    except:
        return v

def format_money(x: float) -> str:
    return f"{x:,.2f}"


NUMERIC_COLS = {"model_year", "mileage"}  


NUMERIC_DEFAULTS = {
    "model_year": 2015,
    "mileage": 60000,
}

NUMERIC_MIN = {
    "model_year": 1980,
    "mileage": 0,
}

NUMERIC_STEP = {
    "model_year": 1,
    "mileage": 1000,
}


with st.sidebar:
    st.markdown("### ⚙️ Settings")
    show_raw = st.toggle("Show raw input row (debug)", value=False)
    show_preview = st.toggle("Show CSV preview table", value=True)
    st.markdown("---")
    st.markdown(
        "#### ℹ️ Tips\n"
        "- Use **Single Prediction** for one car.\n"
        "- Use **Batch Prediction** to upload a CSV.\n"
        "- Ensure your CSV has the **same columns** as training.\n"
    )
    st.caption(f"Build: {datetime.now().strftime('%Y-%m-%d')}")


st.markdown(
    """
    <div class="hero">
      <h1>🚗 Used Car Price Predictor</h1>
      <p>Enter vehicle details to estimate a fair market price using a trained ML model.</p>
    </div>
    """,
    unsafe_allow_html=True
)

tab1, tab2 = st.tabs(["✨ Single Prediction", "📄 Batch Prediction (CSV)"])


with tab1:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("Vehicle Details")

    inputs = {}

    left, right = st.columns(2, gap="large")

    mid = (len(cols) + 1) // 2
    left_cols = cols[:mid]
    right_cols = cols[mid:]

    def render_fields(col_list, container):
        with container:
            for c in col_list:
                label = nice_label(c)
                if c in choices:
                    inputs[c] = st.selectbox(label, options=choices[c], index=0)
                else:
                    if c in NUMERIC_COLS:
                        inputs[c] = st.number_input(
                            label,
                            value=int(NUMERIC_DEFAULTS.get(c, 0)),
                            min_value=int(NUMERIC_MIN.get(c, 0)),
                            step=int(NUMERIC_STEP.get(c, 1)),
                        )
                    else:
                        inputs[c] = st.text_input(label, "")

    render_fields(left_cols, left)
    render_fields(right_cols, right)

    st.markdown("</div>", unsafe_allow_html=True)

    colA, colB = st.columns([1, 1])
    with colA:
        predict_clicked = st.button("🚀 Predict Price", use_container_width=True)
    with colB:
        st.button("🧹 Clear (refresh page)", use_container_width=True)

    if predict_clicked:
        row = {}
        for c in cols:
            if c in choices:
                row[c] = inputs[c]
            else:
                if c in NUMERIC_COLS:
                    row[c] = inputs[c]
                else:
                    row[c] = cast_text(inputs[c])

        df = pd.DataFrame([row], columns=cols)

        pred_log = model.predict(df)
        pred_price = float(np.expm1(pred_log)[0])

        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("Result")
        st.metric(label="Estimated Price", value=format_money(pred_price))
        st.caption("Note: This is a model estimate based on training data patterns; real prices vary by condition, region, and negotiation.")
        if show_raw:
            st.write("Raw input row:")
            st.dataframe(df, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)


with tab2:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("Upload CSV")

    st.caption("If your file includes an `id` column, it will be preserved in the output.")

    uploaded = st.file_uploader("Choose a CSV file", type=["csv"])

    if uploaded is not None:
        df_in = pd.read_csv(uploaded)
        df_in.columns = df_in.columns.str.strip()

        ids = None
        if "id" in df_in.columns:
            ids = df_in["id"].copy()
            df_in = df_in.drop(columns=["id"])

        missing = [c for c in cols if c not in df_in.columns]
        if missing:
            st.error(f"Missing columns in uploaded file: {missing}")
        else:
            df_in = df_in.reindex(columns=cols)

            preds_log = model.predict(df_in)
            preds = np.expm1(preds_log)

            out = df_in.copy()
            if ids is not None:
                out.insert(0, "id", ids)

            out["predicted_price"] = preds

            if show_preview:
                st.markdown("#### Preview")
                st.dataframe(out.head(20), use_container_width=True)

            st.download_button(
                "⬇️ Download predictions CSV",
                out.to_csv(index=False).encode("utf-8"),
                file_name="predictions.csv",
                mime="text/csv",
                use_container_width=True
            )

    st.markdown("</div>", unsafe_allow_html=True)
