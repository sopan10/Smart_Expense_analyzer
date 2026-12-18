
from pathlib import Path
from datetime import date
import subprocess
import sys

import joblib
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt


# ==================================================
# 1. APPLICATION CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Smart Expense Analyzer",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="expanded"
)

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "processed"
DATA_FILE = DATA_DIR / "expenses.csv"
MODEL_FILE = PROJECT_DIR / "models" / "expense_model.joblib"
TRAIN_SCRIPT = PROJECT_DIR / "src" / "ml" / "train_model.py"

DATA_DIR.mkdir(parents=True, exist_ok=True)

CATEGORIES = [
    "Food",
    "Travel",
    "Shopping",
    "Education",
    "Bills",
    "Healthcare",
    "Entertainment",
    "Groceries",
    "Other"
]

PAYMENT_METHODS = [
    "Cash",
    "UPI",
    "Debit Card",
    "Credit Card",
    "Net Banking",
    "Other"
]

COLUMNS = [
    "Date",
    "Amount",
    "Category",
    "Payment Method",
    "Description"
]


# ==================================================
# 2. PROFESSIONAL ACADEMIC THEME
# ==================================================


st.markdown("""
<style>
/* Main app background */
.stApp {
    background:
        radial-gradient(ellipse at top left, rgba(37, 99, 235, 0.15), transparent 38%),
        linear-gradient(135deg, #080D19 0%, #101827 55%, #0A1220 100%);
    color: #E5EDF9;
}

/* Main content spacing */
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1400px;
}



/* Keep Streamlit header controls visible */
header[data-testid="stHeader"] {
    display: flex !important;
    visibility: visible !important;
    height: auto !important;
    background: transparent !important;
}

/* Keep toolbar and Deploy controls visible */
[data-testid="stToolbar"] {
    display: flex !important;
    visibility: visible !important;
    opacity: 1 !important;
}

/* Hide only the Main Menu and footer */
#MainMenu,
footer {
    visibility: hidden !important;
}

/* Keep dashboard content compact */
.block-container {
    padding-top: 1.5rem !important;
}


#MainMenu,
footer {
    display: none !important;
}

/* Remove extra space left by the header */
.block-container {
    padding-top: 1.5rem !important;
}


/* Main headings */
h1, h2, h3 {
    color: #F1F5F9 !important;
    letter-spacing: -0.5px;
}

h1 {
    font-weight: 800 !important;
}

h2, h3 {
    font-weight: 700 !important;
}

/* Gradient title text */
.dashboard-title {
    font-size: clamp(2rem, 4vw, 3.2rem);
    font-weight: 850;
    letter-spacing: -1.5px;
    line-height: 1.15;
    margin: 0 0 8px 0;
    background: linear-gradient(90deg, #FFFFFF, #60A5FA, #22D3EE);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.dashboard-subtitle {
    color: #94A3B8;
    font-size: 1rem;
    margin-bottom: 28px;
}

/* Metric cards */
[data-testid="stMetric"] {
    background: linear-gradient(145deg, #172338, #101A2B);
    border: 1px solid rgba(96, 165, 250, 0.22);
    border-radius: 18px;
    padding: 20px 22px;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.18);
    transition: transform 0.2s ease, border-color 0.2s ease;
}

[data-testid="stMetric"]:hover {
    transform: translateY(-3px);
    border-color: #38BDF8;
}

[data-testid="stMetricLabel"] {
    color: #9CAFC8 !important;
}

[data-testid="stMetricValue"] {
    color: #F8FAFC !important;
    font-weight: 800 !important;
}

/* Inputs */
.stTextInput input,
.stNumberInput input,
.stDateInput input,
.stSelectbox div[data-baseweb="select"],
.stTextArea textarea {
    background-color: #111C2E !important;
    color: #F1F5F9 !important;
    border-radius: 10px !important;
    border-color: #2A3B54 !important;
}

/* Labels */
.stTextInput label,
.stNumberInput label,
.stDateInput label,
.stSelectbox label,
.stTextArea label,
.stRadio label {
    color: #CBD5E1 !important;
}

/* Buttons */
.stButton > button,
.stDownloadButton > button,
.stFormSubmitButton > button {
    background: linear-gradient(100deg, #2563EB, #0891B2);
    color: white !important;
    border: none;
    border-radius: 10px;
    padding: 0.55rem 1.15rem;
    font-weight: 700;
    transition: all 0.2s ease;
}

.stButton > button:hover,
.stDownloadButton > button:hover,
.stFormSubmitButton > button:hover {
    background: linear-gradient(100deg, #3B82F6, #06B6D4);
    box-shadow: 0 5px 18px rgba(14, 165, 233, 0.25);
    transform: translateY(-1px);
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0D1728, #0A1020);
    border-right: 1px solid rgba(96, 165, 250, 0.15);
}

section[data-testid="stSidebar"] * {
    color: #DCE7F7;
}

/* Data table */
[data-testid="stDataFrame"],
[data-testid="stTable"] {
    border: 1px solid #24344A;
    border-radius: 12px;
    overflow: hidden;
}

/* Tabs */
.stTabs [data-baseweb="tab"] {
    color: #9CAFC8;
    font-weight: 600;
}

.stTabs [aria-selected="true"] {
    color: #60A5FA !important;
}

/* Section separators */
hr {
    border-color: rgba(148, 163, 184, 0.18);
    margin: 1.5rem 0;
}

/* Info and success messages */
[data-testid="stAlert"] {
    border-radius: 12px;
}

/* Footer */
.custom-footer {
    color: #71839D;
    text-align: center;
    padding: 20px 0 5px;
    font-size: 0.85rem;
}
</style>
""", unsafe_allow_html=True)


# ==================================================
# 3. DATA LOADING AND SAVING
# ==================================================

def load_expenses():
    """Load and validate expense records from the CSV."""

    if not DATA_FILE.exists() or DATA_FILE.stat().st_size == 0:
        return pd.DataFrame(columns=COLUMNS)

    try:
        df = pd.read_csv(DATA_FILE)
    except (pd.errors.EmptyDataError, pd.errors.ParserError):
        return pd.DataFrame(columns=COLUMNS)

    for column in COLUMNS:
        if column not in df.columns:
            df[column] = ""

    df = df[COLUMNS].copy()

    df["Date"] = pd.to_datetime(
        df["Date"].astype(str).str.strip(),
        format="mixed",
        errors="coerce"
    )

    df["Amount"] = pd.to_numeric(
        df["Amount"],
        errors="coerce"
    )

    df["Category"] = df["Category"].fillna("").astype(str).str.strip()
    df["Payment Method"] = (
        df["Payment Method"].fillna("").astype(str).str.strip()
    )
    df["Description"] = df["Description"].fillna("").astype(str)

    df = df.dropna(subset=["Date", "Amount"])
    df = df[df["Amount"] > 0]

    return df.reset_index(drop=True)


def save_expense(expense):
    """Append a new expense without deleting existing records."""

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    new_row = pd.DataFrame([expense], columns=COLUMNS)

    if DATA_FILE.exists() and DATA_FILE.stat().st_size > 0:
        try:
            existing = pd.read_csv(DATA_FILE)
        except (pd.errors.EmptyDataError, pd.errors.ParserError):
            existing = pd.DataFrame(columns=COLUMNS)

        for column in COLUMNS:
            if column not in existing.columns:
                existing[column] = ""

        existing = existing[COLUMNS]

        updated = pd.concat(
            [existing, new_row],
            ignore_index=True
        )
    else:
        updated = new_row

    updated.to_csv(DATA_FILE, index=False)


# ==================================================
# 4. APPLICATION HEADER
# ==================================================


st.markdown(
    '<div class="dashboard-title">Smart Expense Analyzer</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="dashboard-subtitle">'
    'Track spending. Discover patterns. Make smarter financial decisions.'
    '</div>',
    unsafe_allow_html=True
)

st.divider()

# ==================================================
# 5. SIDEBAR: ADD EXPENSE
# ==================================================

st.sidebar.title("SMART EXPENSE ANALYZER")
st.sidebar.caption("ACADEMIC PROJECT | ROLL NO. 56009")
st.sidebar.divider()
st.sidebar.subheader("Add a New Expense")

with st.sidebar.form("expense_form", clear_on_submit=True):

    expense_date = st.date_input(
        "Expense Date",
        value=date.today()
    )

    amount = st.number_input(
        "Amount (₹)",
        min_value=0.01,
        value=100.0,
        step=50.0,
        format="%.2f"
    )

    category = st.selectbox(
        "Category",
        CATEGORIES
    )

    payment_method = st.selectbox(
        "Payment Method",
        PAYMENT_METHODS
    )

    description = st.text_input(
        "Description",
        placeholder="Example: Lunch or bus ticket"
    )

    submitted = st.form_submit_button(
        "Save Expense",
        use_container_width=True
    )


if submitted:
    new_expense = {
        "Date": expense_date.isoformat(),
        "Amount": amount,
        "Category": category,
        "Payment Method": payment_method,
        "Description": description.strip()
    }

    save_expense(new_expense)
    st.sidebar.success("Expense saved successfully.")
    st.rerun()


# Always load the latest saved records.
expenses = load_expenses()


# ==================================================
# 6. DASHBOARD
# ==================================================

st.header("Expense Dashboard")
st.caption(
    "Monitor spending, compare expenses and review your financial activity."
)

if expenses.empty:
    st.info(
        "No expenses recorded yet. Add your first expense using "
        "the form in the left sidebar."
    )

    filtered = expenses.copy()

else:
    expenses["Month"] = expenses["Date"].dt.to_period("M")

    available_months = sorted(
        expenses["Month"].dropna().unique(),
        reverse=True
    )

    month_options = ["All Months"] + [
        str(month) for month in available_months
    ]

    selected_month = st.selectbox(
        "Reporting Period",
        month_options
    )

    if selected_month == "All Months":
        filtered = expenses.copy()
    else:
        filtered = expenses[
            expenses["Month"].astype(str) == selected_month
        ].copy()

    # Summary metrics
    total_spent = filtered["Amount"].sum()
    total_transactions = len(filtered)

    average_expense = (
        total_spent / total_transactions
        if total_transactions else 0
    )

    highest_expense = (
        filtered["Amount"].max()
        if total_transactions else 0
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Spent", f"₹{total_spent:,.2f}")
    col2.metric("Transactions", f"{total_transactions:,}")
    col3.metric("Average Expense", f"₹{average_expense:,.2f}")
    col4.metric("Highest Expense", f"₹{highest_expense:,.2f}")

    st.divider()

    # Charts
    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        st.subheader("Spending by Category")

        category_totals = (
            filtered.groupby("Category")["Amount"]
            .sum()
            .sort_values(ascending=False)
        )

        if not category_totals.empty:
            fig, ax = plt.subplots(figsize=(7, 5))

            category_totals.plot(kind="bar", ax=ax)

            ax.set_xlabel("Expense Category")
            ax.set_ylabel("Amount (₹)")
            ax.set_title("Category-wise Spending")
            ax.tick_params(axis="x", rotation=35)

            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.info("No category data available.")

    with chart_col2:
        st.subheader("Daily Spending")

        daily_totals = (
            filtered.groupby(filtered["Date"].dt.date)["Amount"]
            .sum()
            .sort_index()
        )

        if not daily_totals.empty:
            st.line_chart(daily_totals)
        else:
            st.info("No daily spending data available.")

    st.divider()

    # Spending insight
    st.subheader("Spending Insights")

    if total_spent > 0:
        category_totals = filtered.groupby("Category")["Amount"].sum()

        top_category = category_totals.idxmax()
        top_amount = category_totals.max()
        percentage = (top_amount / total_spent) * 100

        st.info(
            f"Your highest-spending category is **{top_category}**, "
            f"with ₹{top_amount:,.2f} spent. This represents "
            f"{percentage:.1f}% of spending in the selected period."
        )


# ==================================================
# 7. EXPENSE HISTORY
# ==================================================

st.divider()
st.header("Expense History")
st.caption("All saved expense records, regardless of the selected month.")

if expenses.empty:
    st.info("No expense records are available.")
else:
    history = expenses[COLUMNS].copy()

    history["Date"] = pd.to_datetime(
        history["Date"],
        errors="coerce"
    )
    history["Amount"] = pd.to_numeric(
        history["Amount"],
        errors="coerce"
    )

    history = history.dropna(subset=["Date", "Amount"])

    history = history.sort_values(
        "Date",
        ascending=False
    ).reset_index(drop=True)

    history["Date"] = history["Date"].dt.strftime("%Y-%m-%d")

    st.caption(f"Saved records: {len(history)}")

    st.dataframe(
        history,
        use_container_width=True,
        hide_index=True
    )

    csv_data = history.to_csv(index=False).encode("utf-8-sig")

    st.download_button(
        label="Download Expense Report",
        data=csv_data,
        file_name="smart_expense_report.csv",
        mime="text/csv",
        key="download_expense_report"
    )


# ==================================================
# 8. MACHINE LEARNING PREDICTION
# ==================================================

st.divider()
st.header("Machine Learning-Based Expense Prediction")

st.write(
    "Estimate an expense amount using your trained "
    "Random Forest regression model."
)

st.caption(
    "Inputs: expense category, payment method and day of the week."
)


def train_model_from_app():
    """Run the existing training script and show its result."""

    if not TRAIN_SCRIPT.exists():
        st.error(f"Training script not found: {TRAIN_SCRIPT}")
        return False

    with st.spinner("Training model using your expense data..."):
        try:
            result = subprocess.run(
                [sys.executable, str(TRAIN_SCRIPT)],
                cwd=str(PROJECT_DIR),
                capture_output=True,
                text=True,
                timeout=120
            )
        except subprocess.TimeoutExpired:
            st.error("Training took too long. Try again.")
            return False
        except OSError as error:
            st.error(f"Could not start model training: {error}")
            return False

    if result.stdout:
        st.code(result.stdout)

    if result.returncode == 0 and MODEL_FILE.exists():
        st.success("Model training completed successfully.")
        return True

    st.error("Model training did not complete successfully.")

    if result.stderr:
        st.code(result.stderr)

    return False


if not MODEL_FILE.exists():
    st.warning("The trained model has not been found.")

    if st.button("Train Machine Learning Model"):
        if train_model_from_app():
            st.rerun()

else:
    st.success("Trained model is available.")

    saved_categories = (
        expenses["Category"].dropna().astype(str).unique().tolist()
        if not expenses.empty else []
    )

    saved_methods = (
        expenses["Payment Method"]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
        if not expenses.empty else []
    )

    prediction_categories = sorted(
        set(CATEGORIES) | set(saved_categories)
    )

    prediction_methods = sorted(
        set(PAYMENT_METHODS) | set(saved_methods)
    )

    with st.form("ml_prediction_form"):
        pred_category = st.selectbox(
            "Expense Category",
            prediction_categories
        )

        pred_method = st.selectbox(
            "Payment Method",
            prediction_methods
        )

        pred_day = st.selectbox(
            "Day of the Week",
            [
                "Monday",
                "Tuesday",
                "Wednesday",
                "Thursday",
                "Friday",
                "Saturday",
                "Sunday"
            ]
        )

        predict_clicked = st.form_submit_button(
            "Predict Expense",
            use_container_width=True
        )

    if predict_clicked:
        try:
            model = joblib.load(MODEL_FILE)

            prediction_input = pd.DataFrame([{
                "Category": pred_category,
                "Payment Method": pred_method,
                "Day": pred_day
            }])

            predicted_amount = float(
                model.predict(prediction_input)[0]
            )

            st.subheader("Prediction Result")

            result_col1, result_col2 = st.columns([1, 2])

            with result_col1:
                st.metric(
                    "Estimated Expense",
                    f"₹{max(0, predicted_amount):,.2f}"
                )

            with result_col2:
                st.write("Prediction details")
                st.write(f"Category: {pred_category}")
                st.write(f"Payment Method: {pred_method}")
                st.write(f"Day: {pred_day}")

            st.caption(
                "This is a model-based estimate, not a guaranteed "
                "future expense. Results may be unreliable with a "
                "small training dataset."
            )

        except (OSError, ValueError, TypeError, KeyError) as error:
            st.error(f"Could not generate prediction: {error}")
        except Exception as error:
            st.error(f"Unexpected prediction error: {error}")

    st.divider()

    if st.button("Retrain Model with Latest Expenses"):
        if train_model_from_app():
            st.success("The saved model has been updated.")
            st.rerun()


# ==================================================
# 9. ACADEMIC FOOTER
# ==================================================

st.markdown("""
<div class="academic-footer">
    <strong>Smart Expense Analyzer</strong><br>
    B.Sc. Data Science Academic Project<br>
    Student: Sopan Sonawane | Roll Number: 56009<br>
    Python · Streamlit · Pandas · Matplotlib · Scikit-learn
</div>
""", unsafe_allow_html=True)
