# -----------------------------------------
# Segmentación de clientes en retail con PCA + K-means
# -----------------------------------------

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

# Cargar datos (ejemplo)
# df = pd.read_csv("clientes_retail.csv")

# Para ejemplo: dataset sintético
from sklearn.datasets import make_blobs
X, y = make_blobs(n_samples=500, centers=4, n_features=8, random_state=42)
df = pd.DataFrame(X, columns=[
    "edad", "ingreso", "gasto", "frecuencia", 
    "satisfaccion", "categorias", "pago", "fidelidad"
])

# 1. Escalado
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df)

# 2. PCA (2 componentes)
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

print("Varianza explicada por PCA:", pca.explained_variance_ratio_)

# 3. Método del codo para K
inertia = []
K_range = range(2, 10)

for k in K_range:
    km = KMeans(n_clusters=k, random_state=42)
    km.fit(X_scaled)
    inertia.append(km.inertia_)

plt.plot(K_range, inertia, marker="o")
plt.title("Método del Codo")
plt.xlabel("Número de clusters")
plt.ylabel("Inertia")
plt.show()

# 4. K-means con k=4 (ejemplo)
k = 4
kmeans = KMeans(n_clusters=k, random_state=42)
clusters = kmeans.fit_predict(X_scaled)

df["cluster"] = clusters

# 5. Visualización PCA + clusters
plt.figure(figsize=(8, 6))
plt.scatter(X_pca[:,0], X_pca[:,1], c=clusters)
plt.title("Clusters de clientes (PCA)")
plt.xlabel("Componente principal 1")
plt.ylabel("Componente principal 2")
plt.show()

# Guardar resultados
df.to_csv("clientes_segmentados.csv", index=False)
