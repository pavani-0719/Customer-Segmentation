
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Customer Intelligence | Segmentation",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #0b1120, #111827);
    color: #f8fafc;
}

[data-testid="stSidebar"] {
    background: #111827;
    border-right: 1px solid #273449;
}

[data-testid="stSidebar"] * {
    color: #e2e8f0;
}

.main-title {
    font-size: 36px;
    font-weight: 800;
    color: #f8fafc;
    margin-bottom: 5px;
}

.subtitle {
    color: #94a3b8;
    font-size: 15px;
    margin-bottom: 25px;
}

.metric-card {
    background: linear-gradient(135deg, #1e293b, #25344d);
    padding: 22px;
    border-radius: 14px;
    border: 1px solid #334155;
    min-height: 125px;
}

.metric-label {
    color: #94a3b8;
    font-size: 14px;
}

.metric-value {
    color: #ffffff;
    font-size: 30px;
    font-weight: 800;
    margin-top: 8px;
}

.section-title {
    color: #f1f5f9;
    font-size: 22px;
    font-weight: 700;
    margin-top: 20px;
    margin-bottom: 15px;
}

.info-card {
    background: #1e293b;
    border: 1px solid #334155;
    padding: 18px;
    border-radius: 12px;
    margin-bottom: 12px;
}

.segment-name {
    color: #60a5fa;
    font-size: 18px;
    font-weight: 700;
}

.prediction-box {
    background: linear-gradient(135deg, #1d4ed8, #6d28d9);
    padding: 25px;
    border-radius: 16px;
    text-align: center;
    color: white;
}

div.stButton > button {
    background: linear-gradient(90deg, #2563eb, #7c3aed);
    color: white;
    border: none;
    border-radius: 9px;
    padding: 10px 20px;
    font-weight: 700;
    width: 100%;
}

div.stButton > button:hover {
    background: linear-gradient(90deg, #1d4ed8, #6d28d9);
    color: white;
    border: none;
}

div[data-testid="stMetric"] {
    background: #1e293b;
    border: 1px solid #334155;
    padding: 15px;
    border-radius: 12px;
}

div[data-testid="stMetricLabel"] {
    color: #94a3b8;
}

div[data-testid="stMetricValue"] {
    color: white;
}

hr {
    border-color: #334155;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# LOAD MODEL AND DATA
# ==========================================

@st.cache_resource
def load_model():
    return joblib.load("kmeans_model.pkl")


@st.cache_data
def load_data():
    return pd.read_csv("clustered_customers.csv")


kmeans = load_model()
df = load_data()


# ==========================================
# CLUSTER INFORMATION
# ==========================================

cluster_names = {
    0: "Average Customers",
    1: "Premium Customers",
    2: "Enthusiastic Spenders",
    3: "Careful Spenders",
    4: "Low-Income, Low-Spending Customers"
}

cluster_colors = {
    0: "#3B82F6",
    1: "#22C55E",
    2: "#EAB308",
    3: "#EF4444",
    4: "#A78BFA"
}


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.markdown("# 🛍️ SHOPINSIGHT")

    st.caption("CUSTOMER INTELLIGENCE PLATFORM")

    st.divider()

    page = st.radio(
        "MAIN MENU",
        [
            "🏠 Dashboard",
            "🔮 Customer Prediction",
            "👥 Customer Segments",
            "📊 Customer Data"
        ]
    )

    st.divider()

    st.markdown("### About Project")

    st.write(
        "An intelligent customer segmentation "
        "system powered by K-Means clustering."
    )

    st.caption("Machine Learning | Python | Streamlit")


# ==========================================
# DASHBOARD
# ==========================================

if page == "🏠 Dashboard":

    st.markdown(
        '<div class="main-title">Customer Intelligence Dashboard</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Understand customer behaviour, '
        'discover valuable segments and explore purchasing patterns.</div>',
        unsafe_allow_html=True
    )

    total_customers = len(df)

    total_clusters = df["Cluster"].nunique()

    avg_income = df["Annual Income (k$)"].mean()

    avg_spending = df["Spending Score (1-100)"].mean()

    # TOP METRIC CARDS

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.metric("Total Customers", total_customers)

    with c2:
        st.metric("Customer Segments", total_clusters)

    with c3:
        st.metric("Average Income", f"${avg_income:.1f}k")

    with c4:
        st.metric("Average Spending", f"{avg_spending:.1f}/100")

    st.divider()

    # CHART SECTION

    left, right = st.columns(2)

    with left:

        st.markdown(
            '<div class="section-title">Customer Distribution</div>',
            unsafe_allow_html=True
        )

        counts = df["Cluster"].value_counts().sort_index()

        fig, ax = plt.subplots(figsize=(8, 5))

        fig.patch.set_facecolor("#1e293b")
        ax.set_facecolor("#1e293b")

        ax.pie(
            counts.values,
            labels=[
                f"Cluster {i}" for i in counts.index
            ],
            autopct="%1.1f%%",
            startangle=90,
            colors=[
                cluster_colors[i] for i in counts.index
            ],
            textprops={"color": "white", "fontsize": 10}
        )

        ax.set_title(
            "Customer Segments",
            color="white",
            fontsize=15
        )

        st.pyplot(fig)
        plt.close(fig)

    with right:

        st.markdown(
            '<div class="section-title">Income vs Spending</div>',
            unsafe_allow_html=True
        )

        fig, ax = plt.subplots(figsize=(8, 5))

        fig.patch.set_facecolor("#1e293b")
        ax.set_facecolor("#1e293b")

        for i in range(5):

            cluster_data = df[df["Cluster"] == i]

            ax.scatter(
                cluster_data["Annual Income (k$)"],
                cluster_data["Spending Score (1-100)"],
                color=cluster_colors[i],
                label=f"Cluster {i}",
                s=45,
                alpha=0.85
            )

        ax.scatter(
            kmeans.cluster_centers_[:, 0],
            kmeans.cluster_centers_[:, 1],
            color="white",
            marker="X",
            s=180,
            label="Centroids"
        )

        ax.set_xlabel("Annual Income (k$)", color="white")
        ax.set_ylabel("Spending Score", color="white")
        ax.tick_params(colors="white")
        ax.legend(facecolor="#1e293b", labelcolor="white")

        st.pyplot(fig)
        plt.close(fig)

    st.divider()

    # SEGMENT SUMMARY

    st.markdown(
        '<div class="section-title">Customer Segment Overview</div>',
        unsafe_allow_html=True
    )

    for i in range(5):

        segment = df[df["Cluster"] == i]

        with st.expander(
            f"Cluster {i} — {cluster_names[i]}"
        ):

            a, b, c = st.columns(3)

            a.metric("Customers", len(segment))

            b.metric(
                "Average Income",
                f"${segment['Annual Income (k$)'].mean():.2f}k"
            )

            c.metric(
                "Spending Score",
                f"{segment['Spending Score (1-100)'].mean():.2f}"
            )


# ==========================================
# CUSTOMER PREDICTION
# ==========================================

elif page == "🔮 Customer Prediction":

    st.markdown(
        '<div class="main-title">Customer Segment Prediction</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Enter customer details and discover '
        'their predicted purchasing behaviour group.</div>',
        unsafe_allow_html=True
    )

    st.markdown("### Customer Information")

    col1, col2 = st.columns(2)

    with col1:

        income = st.slider(
            "Annual Income ($1000s)",
            min_value=15,
            max_value=140,
            value=50
        )

    with col2:

        spending = st.slider(
            "Spending Score",
            min_value=1,
            max_value=100,
            value=50
        )

    st.info(
        "The prediction uses annual income and spending score, "
        "the same two features used to train the K-Means model."
    )

    if st.button("✨ Predict Customer Segment"):

        input_data = pd.DataFrame(
            [[income, spending]],
            columns=[
                "Annual Income (k$)",
                "Spending Score (1-100)"
            ]
        )

        prediction = int(kmeans.predict(input_data)[0])

        st.divider()

        st.markdown(
            f"""
            <div class="prediction-box">
                <h3>Prediction Successful!</h3>
                <h1>Cluster {prediction}</h1>
                <h2>{cluster_names[prediction]}</h2>
                <p>Customer segment identified using K-Means.</p>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.write("")

        st.markdown("### Customer Details")

        a, b = st.columns(2)

        a.metric("Annual Income", f"${income},000")

        b.metric("Spending Score", f"{spending}/100")

        st.markdown("### Similar Cluster Customers")

        segment = df[df["Cluster"] == prediction]

        st.write(
            f"This cluster contains {len(segment)} customers "
            "from the original dataset."
        )

        st.dataframe(
            segment.head(10),
            use_container_width=True
        )


# ==========================================
# CUSTOMER SEGMENTS
# ==========================================

elif page == "👥 Customer Segments":

    st.markdown(
        '<div class="main-title">Customer Segments</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Explore the five customer groups '
        'identified by the K-Means algorithm.</div>',
        unsafe_allow_html=True
    )

    selected_cluster = st.selectbox(
        "Select Customer Cluster",
        options=list(range(5)),
        format_func=lambda x: f"Cluster {x} - {cluster_names[x]}"
    )

    segment = df[df["Cluster"] == selected_cluster]

    st.markdown(
        f"## {cluster_names[selected_cluster]}"
    )

    a, b, c = st.columns(3)

    a.metric("Total Customers", len(segment))

    b.metric(
        "Average Income",
        f"${segment['Annual Income (k$)'].mean():.2f}k"
    )

    c.metric(
        "Average Spending",
        f"{segment['Spending Score (1-100)'].mean():.2f}"
    )

    st.divider()

    st.subheader("Cluster Visualization")

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.scatter(
        df["Annual Income (k$)"],
        df["Spending Score (1-100)"],
        color="#94a3b8",
        alpha=0.2,
        label="Other customers"
    )

    ax.scatter(
        segment["Annual Income (k$)"],
        segment["Spending Score (1-100)"],
        color=cluster_colors[selected_cluster],
        s=80,
        label=cluster_names[selected_cluster]
    )

    ax.set_xlabel("Annual Income (k$)")
    ax.set_ylabel("Spending Score")
    ax.legend()

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Customers in this Segment")

    st.dataframe(segment, use_container_width=True)


# ==========================================
# CUSTOMER DATA
# ==========================================

elif page == "📊 Customer Data":

    st.markdown(
        '<div class="main-title">Customer Database</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">View, filter and download '
        'the complete segmented customer dataset.</div>',
        unsafe_allow_html=True
    )

    selected = st.selectbox(
        "Filter by Cluster",
        ["All Clusters", 0, 1, 2, 3, 4]
    )

    if selected == "All Clusters":
        display_df = df
    else:
        display_df = df[df["Cluster"] == selected]

    st.write(f"Showing {len(display_df)} customers")

    st.dataframe(
        display_df,
        use_container_width=True,
        height=400
    )

    csv = display_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        "⬇️ Download Customer Data",
        data=csv,
        file_name="customer_segmentation_data.csv",
        mime="text/csv"
    )


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.markdown(
    """
    <div style="text-align:center;color:#94a3b8;padding:15px;">
        <b>SHOPINSIGHT</b><br>
        Customer Segmentation using K-Means Clustering<br>
        Built with Python, Scikit-learn and Streamlit
    </div>
    """,
    unsafe_allow_html=True
)
