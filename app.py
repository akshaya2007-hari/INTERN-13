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
k = st.slider("Select number of clusters (k)"
