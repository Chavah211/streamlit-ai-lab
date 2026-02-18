import streamlit as st
import pandas as pd
from sklearn import datasets
import matplotlib.pyplot as plt

# Load Iris dataset from scikit-learn
@st.cache_data

def load_data():
    iris = datasets.load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df["target"] = iris.target
    df["target_name"] = pd.Categorical.from_codes(iris.target, iris.target_names)
    return df


def main():
    st.title("Iris Dataset Explorer")

    # Load and display data
    df = load_data()
    st.subheader("First few rows of the dataset")
    st.dataframe(df.head())

    # Show summary statistics
    st.subheader("Summary statistics")
    st.write(df.describe())

    # User selects numeric columns for plots
    st.subheader("Visualization")
    numeric_cols = df.select_dtypes(include="number").columns.tolist()

    selected_cols = st.multiselect("Select numeric columns for analysis", numeric_cols, default=numeric_cols)

    if selected_cols:
        # Histogram
        st.markdown("### Histograms")
        for col in selected_cols:
            fig, ax = plt.subplots()
            ax.hist(df[col], bins=20, color="skyblue", edgecolor="black")
            ax.set_xlabel(col)
            ax.set_ylabel("Frequency")
            ax.set_title(f"Histogram of {col}")
            st.pyplot(fig)

        # Scatter plot for two selected features if at least two columns
        if len(selected_cols) >= 2:
            st.markdown("### Scatter Plot")
            x_col = st.selectbox("X axis", selected_cols, index=0)
            y_col = st.selectbox("Y axis", selected_cols, index=1)
            fig2, ax2 = plt.subplots()
            ax2.scatter(df[x_col], df[y_col], c=df["target"], cmap="viridis", edgecolor="k")
            ax2.set_xlabel(x_col)
            ax2.set_ylabel(y_col)
            ax2.set_title(f"Scatter plot of {y_col} vs {x_col}")
            st.pyplot(fig2)
    else:
        st.info("Please select at least one numeric column to generate plots.")


if __name__ == "__main__":
    main()
