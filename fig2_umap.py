import numpy as np, pandas as pd, matplotlib.pyplot as plt, umap
from sklearn.cluster import KMeans

df = pd.read_pickle("feats/torgo.wavlm.pkl")
df = df[df.split == "train"].sort_values(["audio", "min"]).copy()
g = df.groupby("audio").phone
for k in (-2, -1, 1, 2):
    df[f"c{k}"] = g.shift(-k).fillna("(...)")
ah = df[df.phone == "AH"]
X = np.stack(ah.feat.tolist())
emb = umap.UMAP(metric="cosine", random_state=0).fit_transform(X)
km = KMeans(n_clusters=10, random_state=0).fit(X)

plt.figure(figsize=(9, 7))
plt.scatter(emb[:, 0], emb[:, 1], s=5, c=km.labels_, cmap="tab10", alpha=.6)
for center in km.cluster_centers_:
    idx = np.argsort(np.linalg.norm(X - center, axis=1))[:4]
    ctx = "\n".join(f"{a} {b} AH {c} {d}" for a, b, c, d in
                    ah[["c-2", "c-1", "c1", "c2"]].iloc[idx].itertuples(index=False))
    plt.annotate(ctx, emb[idx].mean(0), fontsize=6, bbox=dict(boxstyle="round", fc="w", alpha=.85))
plt.title("/AH/ in TORGO healthy, WavLM-Large last layer (toy)")
plt.savefig("fig2_umap_AH.png", dpi=200, bbox_inches="tight")