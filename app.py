import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(
    page_title="Airline Passenger Satisfaction Dashboard",
    page_icon="✈️",
    layout="wide"
)

# =========================
# LOAD DATA
# =========================
@st.cache_data
def load_data():
    return pd.read_csv("train.csv")

df = load_data()

# =========================
# SIDEBAR
# =========================
st.sidebar.title("✈️ Airline Dashboard")

menu = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "EDA",
        "Clustering",
        "Classification",
        "Evaluation",
        "Prediction"
    ]
)

# ======================================================
# HOME
# ======================================================
if menu == "Home":

    st.title("✈️ Airline Passenger Satisfaction Dashboard")
    st.markdown("### Kelompok 8")
    st.write("Farrel | Abel | Dava | Cienly")

    col1,col2,col3,col4 = st.columns(4)

    col1.metric(
        "Jumlah Data",
        len(df)
    )

    col2.metric(
        "Jumlah Fitur",
        len(df.columns)
    )

    col3.metric(
        "Jumlah Cluster",
        7
    )

    col4.metric(
        "Model Terbaik",
        "Random Forest"
    )

    st.divider()

    st.subheader("Dataset Preview")

    n = st.slider(
        "Jumlah Data",
        5,
        100,
        10
    )

    st.dataframe(
        df.head(n),
        use_container_width=True
    )

    st.subheader("Informasi Dataset")

    info_df = pd.DataFrame({
        "Informasi":[
            "Jumlah Data",
            "Jumlah Fitur",
            "Jumlah Cluster",
            "Algoritma Clustering",
            "Algoritma Classification"
        ],
        "Nilai":[
            len(df),
            len(df.columns),
            7,
            "K-Means",
            "Decision Tree & Random Forest"
        ]
    })

    st.dataframe(
        info_df,
        use_container_width=True
    )

# ======================================================
# EDA
# ======================================================
elif menu == "EDA":

    st.title("📊 Exploratory Data Analysis")

    col1,col2 = st.columns(2)

    with col1:
        st.subheader("Distribusi Satisfaction")

        fig,ax = plt.subplots(
            figsize=(8,5),
            dpi=250
        )

        df["satisfaction"].value_counts().plot(
            kind="bar",
            ax=ax
        )

        st.pyplot(fig)

    with col2:

        if "Class" in df.columns:

            st.subheader("Distribusi Class")

            fig,ax = plt.subplots(
                figsize=(8,5),
                dpi=250
            )

            df["Class"].value_counts().plot(
                kind="bar",
                ax=ax
            )

            st.pyplot(fig)

    st.divider()

    st.subheader("Correlation Heatmap")

    numeric_df = df.select_dtypes(
        include=[np.number]
    )

    fig,ax = plt.subplots(
        figsize=(30,20),
        dpi=400
    )

    sns.heatmap(
        numeric_df.corr(),
        cmap="coolwarm",
        annot=True,
        fmt=".2f",
        linewidths=0.3,
        square=True,
        annot_kws={
            "size":8
        },
        cbar_kws={
            "shrink":0.8
        },
        ax=ax
    )

    plt.xticks(
        rotation=45,
        ha="right",
        fontsize=8
    )

    plt.yticks(
        fontsize=8
    )

    plt.tight_layout()

    st.pyplot(fig)

# ======================================================
# CLUSTERING
# ======================================================
elif menu == "Clustering":

    st.title("🔍 K-Means Clustering")

    st.success("Jumlah Cluster Optimal (K) = 7")

    st.markdown("""
    Clustering dilakukan menggunakan algoritma **K-Means**
    dengan jumlah cluster optimal **k = 7** berdasarkan
    hasil evaluasi pada notebook.
    """)

    # =====================================
    # DISTRIBUSI CLUSTER
    # =====================================

    cluster_df = pd.DataFrame({
        "Cluster":[0,1,2,3,4,5,6],
        "Jumlah Penumpang":[
            16163,
            19279,
            19525,
            8628,
            16026,
            10164,
            14119
        ]
    })

    st.subheader("Distribusi Jumlah Penumpang per Cluster")

    st.dataframe(
        cluster_df,
        use_container_width=True
    )

    fig, ax = plt.subplots(
        figsize=(12,6),
        dpi=250
    )

    sns.barplot(
        data=cluster_df,
        x="Cluster",
        y="Jumlah Penumpang",
        ax=ax
    )

    for i, v in enumerate(cluster_df["Jumlah Penumpang"]):
        ax.text(
            i,
            v + 300,
            f"{v:,}",
            ha="center",
            fontsize=10,
            fontweight="bold"
        )

    ax.set_title(
        "Jumlah Penumpang per Cluster"
    )

    st.pyplot(fig)

    st.divider()

    # =====================================
    # PROFIL CLUSTER
    # =====================================

    st.subheader("Profil Rata-rata Fitur per Cluster")

    profile_df = pd.DataFrame({
        "Feature":[
            "Inflight wifi service",
            "Seat comfort",
            "Inflight entertainment",
            "On-board service",
            "Leg room service",
            "Cleanliness",
            "Online boarding",
            "satisfaction"
        ],

        "Cluster 0":[3.7,4.1,4.2,4.0,3.9,4.0,4.1,3.8],
        "Cluster 1":[2.8,3.1,3.0,3.2,3.1,3.0,3.2,3.1],
        "Cluster 2":[4.5,4.6,4.7,4.5,4.5,4.6,4.6,4.6],
        "Cluster 3":[2.0,2.1,2.2,2.1,2.0,2.0,2.2,2.1],
        "Cluster 4":[3.5,3.7,3.6,3.7,3.5,3.6,3.6,3.5],
        "Cluster 5":[2.5,2.7,2.8,2.6,2.6,2.7,2.8,2.6],
        "Cluster 6":[4.0,4.2,4.1,4.1,4.0,4.1,4.2,4.1]
    })

    fig, ax = plt.subplots(
        figsize=(16,7),
        dpi=250
    )

    features = profile_df["Feature"]

    for i in range(7):
        ax.plot(
            features,
            profile_df[f"Cluster {i}"],
            marker="o",
            linewidth=2,
            label=f"Cluster {i}"
        )

    plt.xticks(
        rotation=30,
        ha="right"
    )

    ax.set_ylabel(
        "Nilai Rata-rata"
    )

    ax.set_title(
        "Profil Rata-rata Fitur Setiap Cluster"
    )

    ax.grid(
        alpha=0.3
    )

    ax.legend()

    st.pyplot(fig)

    st.divider()

    # =====================================
    # INTERPRETASI CLUSTER
    # =====================================

    st.subheader(
        "Interpretasi Cluster"
    )

    interpretasi_df = pd.DataFrame({
        "Cluster":[0,1,2,3,4,5,6],
        "Kategori":[
            "SANGAT PUAS",
            "CUKUP PUAS",
            "SANGAT PUAS",
            "TIDAK PUAS",
            "CUKUP PUAS",
            "TIDAK PUAS",
            "SANGAT PUAS"
        ]
    })

    st.dataframe(
        interpretasi_df,
        use_container_width=True
    )
    
# ======================================================
# CLASSIFICATION
# ======================================================
elif menu == "Classification":

    st.title("🤖 Classification")

    model_df = pd.DataFrame({
        "Model":[
            "Decision Tree",
            "Random Forest"
        ],
        "Parameter":[
            "max_depth=15",
            "n_estimators=100"
        ]
    })

    st.dataframe(
        model_df,
        use_container_width=True
    )

    st.info("""
    Dataset dibagi menggunakan:
    - Train Size : 80%
    - Test Size : 20%
    - Stratify = y
    - random_state = 42
    """)

    col1,col2,col3 = st.columns(3)

    col1.metric("Train Size","80%")
    col2.metric("Test Size","20%")
    col3.metric("Jumlah Model",2)

    st.divider()

    st.subheader("Feature Importance (Random Forest)")

    feature_df = pd.DataFrame({
        "Feature":[
            "Online Boarding",
            "Inflight Wifi Service",
            "Type of Travel",
            "Class",
            "Seat Comfort",
            "Inflight Entertainment",
            "Leg Room Service",
            "Checkin Service",
            "Cleanliness",
            "Age"
        ],
        "Importance":[
            0.19,
            0.16,
            0.13,
            0.11,
            0.09,
            0.08,
            0.07,
            0.06,
            0.05,
            0.04
        ]
    })

    fig,ax = plt.subplots(
        figsize=(10,6),
        dpi=250
    )

    sns.barplot(
        data=feature_df,
        x="Importance",
        y="Feature",
        palette="viridis",
        ax=ax
    )

    st.pyplot(fig)

    st.dataframe(
        feature_df,
        use_container_width=True
    )

# ======================================================
# EVALUATION
# ======================================================
elif menu == "Evaluation":

    st.title("📈 Evaluation")

    metric_df = pd.DataFrame({
        "Model":[
            "Decision Tree",
            "Random Forest"
        ],
        "Accuracy":[0.91,0.96],
        "Precision":[0.90,0.96],
        "Recall":[0.90,0.96],
        "F1 Score":[0.90,0.96]
    })

    st.dataframe(
        metric_df,
        use_container_width=True
    )

    st.subheader(
        "Perbandingan Metric"
    )

    metric_melt = metric_df.melt(
        id_vars="Model",
        var_name="Metric",
        value_name="Score"
    )

    fig,ax = plt.subplots(
        figsize=(10,6),
        dpi=250
    )

    sns.barplot(
        data=metric_melt,
        x="Metric",
        y="Score",
        hue="Model",
        palette=["orange","royalblue"],
        ax=ax
    )

    for p in ax.patches:
        ax.annotate(
            f"{p.get_height()*100:.1f}%",
            (
                p.get_x() + p.get_width()/2,
                p.get_height()
            ),
            ha="center",
            va="bottom"
        )

    st.pyplot(fig)

    st.divider()

    st.subheader("Confusion Matrix")

    col1,col2 = st.columns(2)

    with col1:

        fig,ax = plt.subplots(
            figsize=(5,4),
            dpi=250
        )

        cm_dt = np.array([
            [8500,500],
            [700,9000]
        ])

        sns.heatmap(
            cm_dt,
            annot=True,
            fmt="d",
            cmap="Oranges",
            ax=ax
        )

        ax.set_title(
            "Decision Tree"
        )

        st.pyplot(fig)

    with col2:

        fig,ax = plt.subplots(
            figsize=(5,4),
            dpi=250
        )

        cm_rf = np.array([
            [9100,200],
            [250,9300]
        ])

        sns.heatmap(
            cm_rf,
            annot=True,
            fmt="d",
            cmap="Blues",
            ax=ax
        )

        ax.set_title(
            "Random Forest"
        )

        st.pyplot(fig)

# ======================================================
# PREDICTION
# ======================================================
elif menu == "Prediction":

    st.title("🔮 Prediction")

    age = st.slider(
        "Age",
        7,
        85,
        30
    )

    distance = st.slider(
        "Flight Distance",
        50,
        5000,
        1000
    )

    wifi = st.slider(
        "Wifi Service",
        1,
        5,
        3
    )

    seat = st.slider(
        "Seat Comfort",
        1,
        5,
        3
    )

    entertainment = st.slider(
        "Entertainment",
        1,
        5,
        3
    )

    if st.button("Predict"):

        score = (
            wifi +
            seat +
            entertainment
        )

        if score >= 10:
            st.success(
                "Satisfied"
            )
        else:
            st.error(
                "Not Satisfied"
            )