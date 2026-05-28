import streamlit as st
import pandas as pd
from scipy.stats import ks_2samp
import matplotlib.pyplot as plt
with st.sidebar:
    st.header("⚙️ Project Info")

    st.write("""
    This system compares two datasets and detects
    statistical drift using KS-Test.
    """)

    st.write("### Features")
    st.write("✅ CSV Upload")
    st.write("✅ Drift Detection")
    st.write("✅ Risk Analysis")
    st.write("✅ Distribution Visualization")

st.set_page_config(
    page_title="Model Drift Detector",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Model Drift Detection System")

st.markdown("""
Compare old and new datasets to detect statistical drift
and monitor potential ML model degradation.
""")

st.divider()

old_file = st.file_uploader("Upload Old Dataset", type=["csv"])
new_file = st.file_uploader("Upload New Dataset", type=["csv"])

if old_file is not None and new_file is not None:

    old_df = pd.read_csv(old_file)
    new_df = pd.read_csv(new_file)

    st.subheader("📂 OLD Dataset Preview")
    st.dataframe(old_df.head())

    st.subheader("📂 New Dataset Preview")
    st.dataframe(new_df.head())

    st.success("Datasets uploaded successfully!")
    st.subheader("📊 Distribution Comparison")

    old_columns = set(old_df.columns)
    new_columns = set(new_df.columns)

    common_columns = old_columns.intersection(new_columns)
    missing_in_new = old_columns - new_columns
    missing_in_old = new_columns - old_columns

    st.write("Common Columns:", list(common_columns))

    if missing_in_new:
        st.error(f"Missing in New Dataset: {list(missing_in_new)}")

    if missing_in_old:
        st.error(f"Missing in Old Dataset: {list(missing_in_old)}")

    if not missing_in_new and not missing_in_old:
        st.success("Both datasets have matching columns!")
    st.subheader("📈 Drift Detection Results")

    results = []

    for column in common_columns:

        if pd.api.types.is_numeric_dtype(old_df[column]):

            old_data = old_df[column].dropna()
            new_data = new_df[column].dropna()

            statistic, p_value = ks_2samp(old_data, new_data)

            drift_detected = p_value < 0.05

            explanation = (
                "Distribution changed significantly"
                if drift_detected
                else "No major statistical difference"
            )

            results.append({
                "Column": column,
                "Drift Detected": "Yes" if drift_detected else "No",
                "Drift Score": round(statistic, 3),
                "P-Value": round(p_value, 5),
                "Explanation": explanation
            })

    results_df = pd.DataFrame(results)

    st.dataframe(results_df)
    st.dataframe(results_df)
    drift_count = results_df[results_df["Drift Detected"] == "Yes"].shape[0]

    total_columns = len(results_df)

    drift_percentage = (drift_count / total_columns) * 100

    st.subheader("📊 Overall Summary")

    st.write(f"Total Columns Checked: {total_columns}")
    st.write(f"Drifted Columns: {drift_count}")
    st.write(f"Drift Percentage: {drift_percentage:.2f}%")

    if drift_percentage == 0:
        st.success(" ⚠️ Overall Risk: LOW")

    elif drift_percentage < 50:
        st.warning(" ⚠️ Overall Risk: MEDIUM")

    else:
        st.error(" ⚠️ Overall Risk: HIGH")

    st.subheader(" 📊 Distribution Comparison")

    selected_column = st.selectbox(
        "Select a column to visualize",
        list(common_columns)
    )

    if pd.api.types.is_numeric_dtype(old_df[selected_column]):

        fig, ax = plt.subplots()

        ax.hist(
            old_df[selected_column].dropna(),
            alpha=0.5,
            label="Old Dataset",
            color="blue"
        )

        ax.hist(
            new_df[selected_column].dropna(),
            alpha=0.5,
            label="New Dataset",
            color="orange"
        )
        
        ax.set_title(f"Distribution of {selected_column}")
        ax.legend()

        st.pyplot(fig)

        