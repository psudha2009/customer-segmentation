# customer_segmentation_bar.py

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# -----------------------------
# Step 1: Load dataset
# -----------------------------
data = pd.read_csv("Mall_Customers.csv")
print("Dataset preview:")
print(data.head())

# -----------------------------
# Step 2: Select features
# -----------------------------
X = data[['Annual Income (k$)', 'Spending Score (1-100)']]

# -----------------------------
# Step 3: Scale data
# -----------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# -----------------------------
# Step 4: Apply K-Means
# -----------------------------
kmeans = KMeans(n_clusters=5, random_state=42)
clusters = kmeans.fit_predict(X_scaled)

# Add cluster labels to dataset
data['Cluster'] = clusters

# -----------------------------
# Step 5: Bar Graph of Cluster Counts
# -----------------------------
cluster_counts = data['Cluster'].value_counts().sort_index()

plt.figure(figsize=(8,6))
cluster_counts.plot(kind='bar', color='skyblue', edgecolor='black')
plt.title("Number of Customers in Each Cluster")
plt.xlabel("Cluster")
plt.ylabel("Number of Customers")
plt.xticks(rotation=0)
plt.show()