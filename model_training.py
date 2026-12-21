
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.cluster import KMeans

# --------------------------------
# STEP 1: LOAD DATASET
# --------------------------------

df = pd.read_csv("Mall_Customers.csv")

print("Dataset loaded successfully!")

# --------------------------------
# STEP 2: SELECT FEATURES
# --------------------------------

X = df[["Annual Income (k$)", "Spending Score (1-100)"]]

# --------------------------------
# STEP 3: CREATE K-MEANS MODEL
# --------------------------------

kmeans = KMeans(
    n_clusters=5,
    init="k-means++",
    random_state=42,
    n_init=10
)

# --------------------------------
# STEP 4: TRAIN MODEL
# --------------------------------

df["Cluster"] = kmeans.fit_predict(X)

print("\nCUSTOMER CLUSTER COUNTS:")
print(df["Cluster"].value_counts().sort_index())

# --------------------------------
# STEP 5: DISPLAY CLUSTER CENTERS
# --------------------------------

print("\nCLUSTER CENTERS:")
print(kmeans.cluster_centers_)

# --------------------------------
# STEP 6: VISUALIZE CLUSTERS
# --------------------------------

plt.figure(figsize=(10, 7))

colors = ["red", "blue", "green", "orange", "purple"]

for i in range(5):

    cluster_data = df[df["Cluster"] == i]

    plt.scatter(
        cluster_data["Annual Income (k$)"],
        cluster_data["Spending Score (1-100)"],
        color=colors[i],
        label=f"Cluster {i}"
    )

# Plot cluster centers
plt.scatter(
    kmeans.cluster_centers_[:, 0],
    kmeans.cluster_centers_[:, 1],
    color="black",
    marker="X",
    s=200,
    label="Centroids"
)

plt.title("Customer Segmentation using K-Means")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig("customer_clusters.png")
plt.show()

# --------------------------------
# STEP 7: SAVE CLUSTERED DATASET
# --------------------------------

df.to_csv("clustered_customers.csv", index=False)

print("\nClustered dataset saved successfully!")

# --------------------------------
# STEP 8: SAVE TRAINED MODEL
# --------------------------------

joblib.dump(kmeans, "kmeans_model.pkl")

print("K-Means model saved successfully!")

print("\nALL TASKS COMPLETED SUCCESSFULLY!")
