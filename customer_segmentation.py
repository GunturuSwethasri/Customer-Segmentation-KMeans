import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans

# Load the dataset
df = pd.read_csv("Mall_Customers.csv")

# Display first 5 rows
print("\nFirst 5 Customer Records:")
print(df.head())

# Display dataset information
print("\nDataset Information:")
print(df.info())

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Display statistical summary
print("\nStatistical Summary:")
print(df.describe())
# Exploratory Data Analysis

# Gender distribution
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x="Gender")
plt.title("Customer Distribution by Gender")
plt.show()

# Age distribution
plt.figure(figsize=(7, 4))
sns.histplot(df["Age"], bins=15, kde=True)
plt.title("Customer Age Distribution")
plt.xlabel("Age")
plt.show()

# Annual income distribution
plt.figure(figsize=(7, 4))
sns.histplot(df["Annual Income (k$)"], bins=15, kde=True)
plt.title("Annual Income Distribution")
plt.xlabel("Annual Income (k$)")
plt.show()

# Spending score distribution
plt.figure(figsize=(7, 4))
sns.histplot(df["Spending Score (1-100)"], bins=15, kde=True)
plt.title("Spending Score Distribution")
plt.xlabel("Spending Score")
plt.show()
# Feature Selection

X = df[["Annual Income (k$)", "Spending Score (1-100)"]]

print("\nSelected Features:")
print(X.head())

# Elbow Method

wcss = []

for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, init="k-means++",
                    random_state=42, n_init=10)
    kmeans.fit(X)
    wcss.append(kmeans.inertia_)

plt.figure(figsize=(8, 5))
plt.plot(range(1, 11), wcss, marker="o")
plt.title("Elbow Method")
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.show()

# Apply K-Means Clustering

kmeans = KMeans(
    n_clusters=5,
    init="k-means++",
    random_state=42,
    n_init=10
)

df["Cluster"] = kmeans.fit_predict(X)

print("\nCustomer Cluster Assignments:")
print(df[["CustomerID", "Annual Income (k$)",
          "Spending Score (1-100)", "Cluster"]].head(10))

print("\nNumber of Customers in Each Cluster:")
print(df["Cluster"].value_counts().sort_index())

# Visualize Customer Segments

plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=df,
    x="Annual Income (k$)",
    y="Spending Score (1-100)",
    hue="Cluster",
    palette="Set1",
    s=100
)

plt.scatter(
    kmeans.cluster_centers_[:, 0],
    kmeans.cluster_centers_[:, 1],
    s=250,
    c="black",
    marker="X",
    label="Centroids"
)

plt.title("Customer Segmentation using K-Means")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.legend()
plt.show()
# Customer Segment Analysis

cluster_analysis = df.groupby("Cluster").agg({
    "Age": "mean",
    "Annual Income (k$)": "mean",
    "Spending Score (1-100)": "mean",
    "CustomerID": "count"
})

cluster_analysis = cluster_analysis.rename(
    columns={"CustomerID": "Number of Customers"}
)

print("\nCustomer Segment Analysis:")
print(cluster_analysis.round(2))


# ==========================================
# CUSTOMER SEGMENT BUSINESS INSIGHTS
# ==========================================

print("\n========== CUSTOMER SEGMENT INSIGHTS ==========")

for cluster in sorted(df["Cluster"].unique()):

    segment = df[df["Cluster"] == cluster]

    avg_age = segment["Age"].mean()
    avg_income = segment["Annual Income (k$)"].mean()
    avg_spending = segment["Spending Score (1-100)"].mean()
    count = len(segment)

    print(f"\nCluster {cluster}")
    print(f"Number of Customers: {count}")
    print(f"Average Age: {avg_age:.2f}")
    print(f"Average Annual Income: {avg_income:.2f} k$")
    print(f"Average Spending Score: {avg_spending:.2f}")

    if avg_income >= 70 and avg_spending >= 60:
        print("Business Insight: High-income, high-spending customers.")
        print("Recommendation: Offer premium loyalty benefits.")

    elif avg_income >= 70 and avg_spending < 40:
        print("Business Insight: High-income, low-spending customers.")
        print("Recommendation: Introduce personalized promotions.")

    elif avg_income < 40 and avg_spending >= 60:
        print("Business Insight: Low-income, high-spending customers.")
        print("Recommendation: Provide attractive value deals.")

    elif avg_income < 40 and avg_spending < 40:
        print("Business Insight: Low-income, low-spending customers.")
        print("Recommendation: Offer budget-friendly promotions.")

    else:
        print("Business Insight: Moderate-income, moderate-spending customers.")
        print("Recommendation: Encourage engagement through loyalty programs.")

print("\n========== ANALYSIS COMPLETED ==========")


# Correlation Heatmap

plt.figure(figsize=(8, 5))

correlation = df[
    ["Age", "Annual Income (k$)", "Spending Score (1-100)"]
].corr()

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Customer Data Correlation Heatmap")
plt.tight_layout()
plt.show()

# Customer Segment Distribution

plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="Cluster",
    hue="Cluster",
    palette="Set2",
    legend=False
)

plt.title("Number of Customers in Each Segment")
plt.xlabel("Customer Segment")
plt.ylabel("Number of Customers")

plt.tight_layout()
plt.show()

# ==========================================
# FINAL CUSTOMER SEGMENTATION DASHBOARD
# ==========================================

fig, axes = plt.subplots(
    4, 2,
    figsize=(20, 30),
    layout="constrained"
)

# 1. Gender Distribution
sns.countplot(data=df, x="Gender", ax=axes[0, 0])
axes[0, 0].set_title("Gender Distribution")

# 2. Age Distribution
sns.histplot(data=df, x="Age", bins=15, kde=True, ax=axes[0, 1])
axes[0, 1].set_title("Age Distribution")

# 3. Annual Income Distribution
sns.histplot(data=df, x="Annual Income (k$)", bins=15,
             kde=True, ax=axes[1, 0])
axes[1, 0].set_title("Annual Income Distribution")

# 4. Spending Score Distribution
sns.histplot(data=df, x="Spending Score (1-100)", bins=15,
             kde=True, ax=axes[1, 1])
axes[1, 1].set_title("Spending Score Distribution")

# 5. Elbow Method
axes[2, 0].plot(range(1, 11), wcss, marker="o")
axes[2, 0].set_title("Elbow Method")
axes[2, 0].set_xlabel("Number of Clusters")
axes[2, 0].set_ylabel("WCSS")

# 6. Customer Clusters
sns.scatterplot(
    data=df,
    x="Annual Income (k$)",
    y="Spending Score (1-100)",
    hue="Cluster",
    palette="Set1",
    s=60,
    ax=axes[2, 1]
)

axes[2, 1].scatter(
    kmeans.cluster_centers_[:, 0],
    kmeans.cluster_centers_[:, 1],
    c="black",
    marker="X",
    s=150,
    label="Centroids"
)

axes[2, 1].set_title("Customer Segmentation")

axes[2, 1].legend(
    title="Cluster",
    loc="upper left",
    bbox_to_anchor=(1.01, 1),
    fontsize=8
)


# 7. Correlation Heatmap

correlation = df[
    ["Age", "Annual Income (k$)", "Spending Score (1-100)"]
].corr()

# Shorter labels for better readability
correlation.columns = ["Age", "Income", "Spending"]
correlation.index = ["Age", "Income", "Spending"]

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    ax=axes[3, 0],
    annot_kws={"size": 11}
)

axes[3, 0].set_title("Correlation Heatmap")
axes[3, 0].tick_params(axis="y", rotation=0)


# 8. Customer Segment Distribution
sns.countplot(
    data=df,
    x="Cluster",
    hue="Cluster",
    palette="Set2",
    legend=False,
    ax=axes[3, 1]
)
axes[3, 1].set_title("Customers in Each Segment")

fig.suptitle(
    "CUSTOMER SEGMENTATION ANALYSIS",
    fontsize=24,
    fontweight="bold"
)
for ax in axes.flat:
    ax.title.set_fontsize(14)
    ax.xaxis.label.set_size(11)
    ax.yaxis.label.set_size(11)
    ax.tick_params(axis="both", labelsize=10)
plt.savefig(
    "Customer_Segmentation_Dashboard.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
# Save customer segmentation results
df.to_csv("Customer_Segmentation_Results.csv", index=False)

print("\nSegmentation results saved successfully!")