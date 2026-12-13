
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import seaborn as sns
import folium
from streamlit_folium import st_folium
import os

# -----------------------------------
# PROJECT PATHS
# -----------------------------------


PROJECT_PATH = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(PROJECT_PATH, "Processed_Data")
VISUALIZATION_PATH = os.path.join(PROJECT_PATH, "Visualizations")


# -----------------------------------
# PAGE CONFIGURATION
# -----------------------------------

st.set_page_config(
    page_title="Lending Club Loan Analysis",
    page_icon="📊",
    layout="wide"
)

# -----------------------------------
# DASHBOARD TITLE
# -----------------------------------

st.title("Lending Club Loan Default Analysis")
st.subheader("Interactive Data Visualization and Machine Learning Dashboard")

st.markdown("""
This dashboard presents an analysis of Lending Club loan data
from 2007–2011, including data exploration, feature engineering,
machine learning, and loan default prediction.
""")

st.divider()

# -----------------------------------
# LOAD CLEANED DATASET
# -----------------------------------

@st.cache_data
def load_data():
    return pd.read_csv(
        os.path.join(DATA_PATH, "loan_cleaned_dataset.csv")
    )

df = load_data()

# -----------------------------------
# BASIC DATASET INFORMATION
# -----------------------------------

st.header("Dataset Overview")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Total Loans", f"{len(df):,}")

with col2:
    st.metric(
        "Fully Paid Loans",
        f"{(df['loan_default'] == 0).sum():,}"
    )

with col3:
    st.metric(
        "Charged-Off Loans",
        f"{(df['loan_default'] == 1).sum():,}"
    )

st.subheader("Cleaned Dataset Preview")

st.dataframe(df.head(10), use_container_width=True)

st.caption("Data source: Kaggle Lending Club Loan Dataset (2007–2011)")


# -----------------------------------
# VISUALIZATION 1: LOAN STATUS DISTRIBUTION
# -----------------------------------

st.divider()

st.header("1. Loan Status Distribution")

loan_status_counts = df["loan_default"].value_counts().sort_index()

loan_status_data = pd.DataFrame({
    "Loan Status": ["Fully Paid", "Charged Off"],
    "Number of Loans": [
        loan_status_counts.get(0, 0),
        loan_status_counts.get(1, 0)
    ]
})

fig1 = px.bar(
    loan_status_data,
    x="Loan Status",
    y="Number of Loans",
    color="Loan Status",
    text="Number of Loans",
    title="Distribution of Fully Paid and Charged-Off Loans"
)

fig1.update_layout(
    showlegend=False,
    xaxis_title="Loan Status",
    yaxis_title="Number of Loans"
)

st.plotly_chart(fig1, use_container_width=True)



# -----------------------------------
# VISUALIZATION 2: LOAN STATUS SCATTER PLOT
# -----------------------------------

st.divider()

st.header("2. Loan Status Scatter Plot")

scatter_data = df.sample(
    n=min(2000, len(df)),
    random_state=42
).copy()

scatter_data["Loan Status"] = scatter_data["loan_default"].map({
    0: "Fully Paid",
    1: "Charged Off"
})

# Add small random vertical jitter
import numpy as np

np.random.seed(42)

scatter_data["Jittered Status"] = (
    scatter_data["loan_default"]
    + np.random.uniform(-0.12, 0.12, len(scatter_data))
)

fig2 = px.scatter(
    scatter_data,
    x=scatter_data.index,
    y="Jittered Status",
    color="Loan Status",
    title="Loan Status Distribution with Jitter",
    labels={
        "index": "Loan Record",
        "Jittered Status": "Loan Status",
    },
    opacity=0.55
)

fig2.update_yaxes(
    tickmode="array",
    tickvals=[0, 1],
    ticktext=["Fully Paid (0)", "Charged Off (1)"],
    range=[-0.25, 1.25]
)

fig2.update_traces(marker=dict(size=6))

st.plotly_chart(fig2, use_container_width=True)


# -----------------------------------
# VISUALIZATION 3: LOAN STATUS PIE CHART
# -----------------------------------

st.divider()

st.header("3. Loan Status Proportion")

pie_data = df["loan_default"].value_counts().sort_index()

fig3 = px.pie(
    names=["Fully Paid", "Charged Off"],
    values=[
        pie_data.get(0, 0),
        pie_data.get(1, 0)
    ],
    title="Percentage of Fully Paid and Charged-Off Loans",
    hole=0.35
)

fig3.update_traces(
    textposition="inside",
    textinfo="label+percent",
    hovertemplate="%{label}<br>Loans: %{value:,}<br>Percentage: %{percent}<extra></extra>"
)

st.plotly_chart(fig3, use_container_width=True)



# -----------------------------------
# VISUALIZATION 4: CONFUSION MATRIX
# -----------------------------------

st.divider()

st.header("4. Final Model Confusion Matrix")

confusion_path = os.path.join(
    DATA_PATH,
    "final_confusion_matrix.csv"
)

confusion_df = pd.read_csv(confusion_path, index_col=0)

fig4 = px.imshow(
    confusion_df.values,
    text_auto=True,
    color_continuous_scale="Blues",
    x=["Predicted Fully Paid", "Predicted Charged Off"],
    y=["Actual Fully Paid", "Actual Charged Off"],
    title="Logistic Regression - Test Confusion Matrix",
    labels={
        "x": "Predicted Loan Status",
        "y": "Actual Loan Status",
        "color": "Number of Loans"
    }
)

st.plotly_chart(fig4, use_container_width=True)


# -----------------------------------
# VISUALIZATION 5: SUPERVISED MODEL COMPARISON
# -----------------------------------

st.divider()

st.header("5. Supervised Machine Learning Model Comparison")

model_path = os.path.join(
    DATA_PATH,
    "supervised_model_comparison.csv"
)

model_df = pd.read_csv(model_path)

st.subheader("Model Performance Metrics")

st.dataframe(model_df, use_container_width=True)


# Convert model comparison data into long format
metric_columns = [
    col for col in model_df.columns
    if col != "Model"
]

model_plot_df = model_df.melt(
    id_vars="Model",
    value_vars=metric_columns,
    var_name="Evaluation Metric",
    value_name="Score"
)


fig5 = px.bar(
    model_plot_df,
    x="Model",
    y="Score",
    color="Evaluation Metric",
    barmode="group",
    title="Comparison of Five Supervised Learning Models",
    labels={
        "Score": "Performance Score",
        "Model": "Machine Learning Model"
    },
    height=550,
    color_discrete_sequence=[
        "#2563EB",
        "#14B8A6",
        "#F59E0B",
        "#8B5CF6",
        "#64748B",
        "#0F766E"
    ]
)


fig5.update_layout(
    yaxis_range=[0, 1],
    legend_title="Evaluation Metrics",
    xaxis_tickangle=-20,
    plot_bgcolor="rgba(0,0,0,0)",
    paper_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Arial", size=13)
)

fig5.update_traces(
    marker_line_width=0
)

st.plotly_chart(fig5, use_container_width=True)


# -----------------------------------
# VISUALIZATION 6: K-MEANS CLUSTER DISTRIBUTION
# -----------------------------------

st.divider()

st.header("6. K-Means Loan Clustering")

kmeans_path = os.path.join(
    DATA_PATH,
    "kmeans_cluster_analysis.csv"
)

kmeans_df = pd.read_csv(kmeans_path)

cluster_counts = (
    kmeans_df["Cluster"]
    .value_counts()
    .sort_index()
    .reset_index()
)

cluster_counts.columns = ["Cluster", "Number of Loans"]

fig6 = px.bar(
    cluster_counts,
    x="Cluster",
    y="Number of Loans",
    color="Cluster",
    text="Number of Loans",
    title="Distribution of Loans Across Four K-Means Clusters",
    color_discrete_sequence=[
        "#2563EB",
        "#14B8A6",
        "#F59E0B",
        "#8B5CF6"
    ]
)

fig6.update_layout(
    xaxis_title="Cluster",
    yaxis_title="Number of Loans",
    showlegend=False,
    plot_bgcolor="rgba(0,0,0,0)",
    paper_bgcolor="rgba(0,0,0,0)"
)

st.plotly_chart(fig6, use_container_width=True)


# -----------------------------------
# VISUALIZATION 7: K-MEANS DEFAULT RATE COMPARISON
# -----------------------------------

st.divider()

st.header("7. Loan Default Rate Across K-Means Clusters")

default_rate_path = os.path.join(
    DATA_PATH,
    "kmeans_default_rates.csv"
)

default_rate_df = pd.read_csv(default_rate_path)

fig7 = px.bar(
    default_rate_df,
    x="Cluster",
    y="Default_Rate_Percentage",
    color="Cluster",
    text="Default_Rate_Percentage",
    title="Default Rate Comparison Across K-Means Clusters",
    color_discrete_sequence=[
        "#2563EB",
        "#14B8A6",
        "#F59E0B",
        "#8B5CF6"
    ]
)

fig7.update_traces(
    texttemplate="%{text:.2f}%",
    textposition="outside"
)

fig7.update_layout(
    xaxis_title="K-Means Cluster",
    yaxis_title="Default Rate (%)",
    yaxis_range=[0, 30],
    showlegend=False,
    plot_bgcolor="rgba(0,0,0,0)",
    paper_bgcolor="rgba(0,0,0,0)"
)

st.plotly_chart(fig7, use_container_width=True)


# -----------------------------------
# VISUALIZATION 8: SELECTKBEST FEATURE SCORES
# -----------------------------------

st.divider()

st.header("8. Top 20 Features Selected by SelectKBest")

from sklearn.feature_selection import f_classif

selected_features_path = os.path.join(
    DATA_PATH,
    "X_train_selected.csv"
)

y_train_path = os.path.join(
    DATA_PATH,
    "y_train.csv"
)

selected_X = pd.read_csv(selected_features_path)
selected_y = pd.read_csv(y_train_path).squeeze()

feature_scores, feature_pvalues = f_classif(
    selected_X,
    selected_y
)

feature_score_df = pd.DataFrame({
    "Feature": selected_X.columns,
    "F_Score": feature_scores
})

top_features = feature_score_df.nlargest(
    20, "F_Score"
).sort_values("F_Score", ascending=True)

fig8 = px.bar(
    top_features,
    x="F_Score",
    y="Feature",
    orientation="h",
    color="F_Score",
    color_continuous_scale=[
        "#14B8A6",
        "#2563EB",
        "#8B5CF6"
    ],
    title="Top 20 Features Based on SelectKBest F-Scores",
    height=650
)

fig8.update_layout(
    xaxis_title="F-Score",
    yaxis_title="Feature",
    plot_bgcolor="rgba(0,0,0,0)",
    paper_bgcolor="rgba(0,0,0,0)"
)

st.plotly_chart(fig8, use_container_width=True)


# -----------------------------------
# VISUALIZATION 9: PCA EXPLAINED VARIANCE
# -----------------------------------

st.divider()

st.header("9. PCA Explained Variance Analysis")

pca_path = os.path.join(
    DATA_PATH,
    "pca_explained_variance.csv"
)

pca_df = pd.read_csv(pca_path)

fig9 = go.Figure()

# Individual explained variance
fig9.add_trace(
    go.Bar(
        x=pca_df["Principal_Component"],
        y=pca_df["Explained_Variance_Ratio"] * 100,
        name="Individual Variance",
        marker_color="#2563EB"
    )
)

# Cumulative explained variance
fig9.add_trace(
    go.Scatter(
        x=pca_df["Principal_Component"],
        y=pca_df["Cumulative_Explained_Variance"] * 100,
        name="Cumulative Variance",
        mode="lines",
        line=dict(color="#14B8A6", width=3),
        yaxis="y2"
    )
)

# 90% reference line
fig9.add_hline(
    y=90,
    line_dash="dash",
    line_color="#F59E0B",
    annotation_text="90% Variance Threshold",
    yref="y2"
)

fig9.update_layout(
    title="Individual and Cumulative PCA Explained Variance",
    xaxis_title="Principal Components",
    yaxis=dict(
        title="Individual Explained Variance (%)"
    ),
    yaxis2=dict(
        title="Cumulative Explained Variance (%)",
        overlaying="y",
        side="right",
        range=[0, 100]
    ),
    legend_title="Variance Type",
    plot_bgcolor="rgba(0,0,0,0)",
    paper_bgcolor="rgba(0,0,0,0)",
    height=600
)

st.plotly_chart(fig9, use_container_width=True)

st.info(
    "The final PCA model retained 57 principal components "
    "and explained approximately 90.53% of the total variance."
)



# -----------------------------------
# VISUALIZATION 10: U.S. STATE-WISE LOAN DEFAULT MAP
# -----------------------------------

st.divider()

st.header("10. U.S. State-Wise Loan Default Analysis")

# Calculate state-wise loan statistics
state_data = (
    df.groupby("addr_state")
    .agg(
        Total_Loans=("loan_default", "count"),
        Defaulted_Loans=("loan_default", "sum")
    )
    .reset_index()
)

state_data["Default_Rate"] = (
    state_data["Defaulted_Loans"]
    / state_data["Total_Loans"]
    * 100
)

# Create interactive U.S. map
fig10 = px.choropleth(
    state_data,
    locations="addr_state",
    locationmode="USA-states",
    color="Default_Rate",
    scope="usa",
    color_continuous_scale=[
        "#14B8A6",
        "#2563EB",
        "#F59E0B",
        "#8B5CF6"
    ],
    hover_name="addr_state",
    hover_data={
        "Total_Loans": True,
        "Defaulted_Loans": True,
        "Default_Rate": ":.2f",
        "addr_state": False
    },
    labels={
        "Default_Rate": "Default Rate (%)",
        "Total_Loans": "Total Loans",
        "Defaulted_Loans": "Defaulted Loans"
    },
    title="Loan Default Rate Across U.S. States"
)

fig10.update_layout(
    geo=dict(
        showland=True,
        landcolor="rgba(0,0,0,0)",
        showlakes=True,
        lakecolor="rgba(0,0,0,0)",
        bgcolor="rgba(0,0,0,0)"
    ),
    paper_bgcolor="rgba(0,0,0,0)",
    height=650
)

st.plotly_chart(fig10, use_container_width=True)

st.caption(
    "State-wise default rates are calculated as "
    "defaulted loans divided by total loans in each state."
)


# -----------------------------------
# VISUALIZATION 11: OPENSTREETMAP
# -----------------------------------

st.divider()

st.header("11. Geographical Loan Default Map")

st.markdown("""
Explore the geographical distribution of loan defaults across
the United States using an interactive map with roads,
highways and geographical labels.
""")

# Convert state abbreviations into full state names
state_name_map = {
    "AL": "Alabama", "AK": "Alaska", "AZ": "Arizona",
    "AR": "Arkansas", "CA": "California", "CO": "Colorado",
    "CT": "Connecticut", "DE": "Delaware", "FL": "Florida",
    "GA": "Georgia", "HI": "Hawaii", "ID": "Idaho",
    "IL": "Illinois", "IN": "Indiana", "IA": "Iowa",
    "KS": "Kansas", "KY": "Kentucky", "LA": "Louisiana",
    "ME": "Maine", "MD": "Maryland", "MA": "Massachusetts",
    "MI": "Michigan", "MN": "Minnesota", "MS": "Mississippi",
    "MO": "Missouri", "MT": "Montana", "NE": "Nebraska",
    "NV": "Nevada", "NH": "New Hampshire", "NJ": "New Jersey",
    "NM": "New Mexico", "NY": "New York", "NC": "North Carolina",
    "ND": "North Dakota", "OH": "Ohio", "OK": "Oklahoma",
    "OR": "Oregon", "PA": "Pennsylvania", "RI": "Rhode Island",
    "SC": "South Carolina", "SD": "South Dakota", "TN": "Tennessee",
    "TX": "Texas", "UT": "Utah", "VT": "Vermont",
    "VA": "Virginia", "WA": "Washington", "WV": "West Virginia",
    "WI": "Wisconsin", "WY": "Wyoming",
    "DC": "District of Columbia"
}

map_data = state_data.copy()

map_data["State"] = map_data["addr_state"].map(state_name_map)

# Remove any state that could not be mapped
map_data = map_data.dropna(subset=["State"])

# Create OpenStreetMap
usa_map = folium.Map(
    location=[39.5, -98.35],
    zoom_start=4,
    tiles="OpenStreetMap"
)

# Add state-wise default-rate colouring
folium.Choropleth(
    geo_data="https://raw.githubusercontent.com/PublicaMundi/MappingAPI/master/data/geojson/us-states.json",
    data=map_data,
    columns=["State", "Default_Rate"],
    key_on="feature.properties.name",
    fill_color="YlOrRd",
    fill_opacity=0.55,
    line_opacity=0.6,
    legend_name="Loan Default Rate (%)",
    name="State-wise Default Rate"
).add_to(usa_map)

# Add layer controls
folium.LayerControl().add_to(usa_map)

# Display map inside Streamlit
st_folium(
    usa_map,
    width=None,
    height=650,
    returned_objects=[]
)

st.caption(
    "Map colours represent state-wise loan default rates. "
    "OpenStreetMap provides the underlying geographical details."
)


# -----------------------------------
# FINAL MODEL PERFORMANCE SUMMARY
# -----------------------------------

st.divider()

st.header("Final Model Performance Summary")

st.markdown("""
The selected Logistic Regression model was evaluated
on the untouched test dataset containing 7,716 loans.
""")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Accuracy", "66.41%")

with col2:
    st.metric("Precision", "24.59%")

with col3:
    st.metric("Recall", "63.11%")

col4, col5, col6 = st.columns(3)

with col4:
    st.metric("F1-Score", "35.39%")

with col5:
    st.metric("ROC-AUC", "70.98%")

with col6:
    st.metric("PR-AUC", "28.75%")

st.caption(
    "Final test results of the selected Logistic Regression model."
)
