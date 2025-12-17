import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# -------------------------------
# App Title
# -------------------------------
st.title("📊 K-Means Clustering Demo")
st.write("Clustering students based on Maths & Science marks")

# -------------------------------
# Dataset
# -------------------------------
X = np.array([
    [40, 45],
    [42, 43],
    [38, 40],
    [75, 78],
    [80, 82],
    [78, 76],
    [90, 92],
    [88, 89],
    [92, 94]
])

st.subheader("Student Marks Data")
st.write("Columns: Maths Marks, Science Marks")
st.dataframe(X)

# -------------------------------
# Number of clusters
# -------------------------------
k = st.slider("Select number of clusters (k)", min_value=2, max_value=6, value=5)

# -------------------------------
# K-Means Model
# -------------------------------
kmeans_model = KMeans(n_clusters=k, random_state=0)
kmeans_model.fit(X)
labels = kmeans_model.labels_

st.subheader("Cluster Labels")
st.write(labels)

# -------------------------------
# Visualization
# -------------------------------
st.subheader("📈 Cluster Visualization")

fig, ax = plt.subplots()

ax.scatter(X[:, 0], X[:, 1], c=labels)
ax.scatter(
    kmeans_model.cluster_centers_[:, 0],
    kmeans_model.cluster_centers_[:, 1],
    marker='X',
    s=200
)

ax.set_xlabel("Maths Marks")
ax.set_ylabel("Science Marks")
ax.set_title("K-Means Clustering")

st.pyplot(fig)
