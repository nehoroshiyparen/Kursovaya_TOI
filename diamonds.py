"""Полный анализ Diamonds. Таблицы CSV и рисунки сохраняются в results/."""
import os
os.environ.setdefault("NUMBA_NUM_THREADS", "1")
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, dendrogram, cut_tree
from sklearn.cluster import KMeans, DBSCAN
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.manifold import TSNE, trustworthiness
from sklearn.metrics import (silhouette_score, davies_bouldin_score, calinski_harabasz_score,
                             mean_absolute_error, root_mean_squared_error, r2_score)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from umap import UMAP
from pacmap import PaCMAP

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
SEED = 26
GRADES = {"cut": ["Fair", "Good", "Very Good", "Premium", "Ideal"],
          "color": list("JIHGFED"), "clarity": "I1 SI2 SI1 VS2 VS1 VVS2 VVS1 IF".split()}
FEATURES = ["carat", "cut", "color", "clarity", "depth", "table"]

def prepare():
    raw = pd.read_csv(ROOT/"data/diamonds.csv", index_col=0)
    # Отсеиваем нулевые размеры и строки с пропущенными параметрами.
    clean = raw.dropna().loc[lambda t: (t[["x","y","z"]] > 0).all(axis=1)].copy()
    f = clean[FEATURES].copy()
    for col, levels in GRADES.items():
        f[col] = pd.Categorical(f[col], categories=levels, ordered=True).codes
        assert (f[col] >= 0).all()
    return raw, clean, f

def spearman_matrix(clean, encoded):
    # Ранги категорий уже заданы в prepare(): большее число означает лучшую оценку.
    values = clean.copy()
    for col in GRADES:
        values[col] = encoded[col]
    order = ["carat", "cut", "color", "clarity", "depth", "table", "x", "y", "z", "price"]
    corr = values[order].corr(method="spearman")
    corr.to_csv(OUT / "spearman.csv", index_label="feature")

    fig, ax = plt.subplots(figsize=(8, 4.25), layout="constrained")
    heat = ax.imshow(corr, vmin=-1, vmax=1, cmap="RdBu_r", aspect="auto")
    ax.set_xticks(range(len(order)), order)
    ax.set_yticks(range(len(order)), order)
    ax.tick_params(length=0)
    for row in range(len(order)):
        for col in range(len(order)):
            rho = corr.iat[row, col]
            color = "white" if abs(rho) > .62 else "#17202a"
            label = f"{rho:.2f}".replace(".", ",").replace("-0,00", "0,00")
            ax.text(col, row, label, ha="center", va="center", color=color, fontsize=10)
    fig.colorbar(heat, ax=ax, shrink=.83, label="Коэффициент Спирмена ρ")
    fig.savefig(OUT / "spearman.png", dpi=210)
    plt.close(fig)


def projections(x, prices):
    # Для 2400 объектов можно найти точных соседей без приближённого индекса.
    near = NearestNeighbors(n_neighbors=12).fit(x).kneighbors(return_distance=False)
    pairs = np.column_stack((np.repeat(np.arange(len(x)), 12), near.ravel())).astype("int32")
    models = {"PCA": PCA(2), "t-SNE": TSNE(perplexity=35, random_state=SEED, max_iter=1000),
              "UMAP": UMAP(n_neighbors=20, min_dist=0.15, random_state=SEED, n_jobs=1),
              "PaCMAP": PaCMAP(n_neighbors=12, pair_neighbors=pairs, MN_ratio=0.5, FP_ratio=2, random_state=SEED)}
    fig, axes = plt.subplots(2, 2, figsize=(8, 6), layout="constrained")
    scores = {}
    for (name, model), ax in zip(models.items(), axes.flat):
        coords = model.fit_transform(x)
        scores[name] = float(trustworthiness(x, coords, n_neighbors=10))
        sc = ax.scatter(*coords.T, c=prices, s=5, cmap="viridis", edgecolors="none")
        ax.set_title(f"{name}   ·   T = {scores[name]:.3f}")
        if name == "PCA":
            ax.set(xlabel="Первая главная компонента", ylabel="Вторая главная компонента")
        else:
            ax.set(xlabel=f"Координата 1 ({name})", ylabel=f"Координата 2 ({name})")
        ax.locator_params(axis="both", nbins=4)
        ax.tick_params(labelsize=8)
    fig.colorbar(sc, ax=axes, label="Цена, долл. США", shrink=.85)
    fig.savefig(OUT/"projections.png", dpi=170)
    return scores

def clustering(x):
    # Все четыре метода получают одни и те же объекты в шестимерном пространстве.
    km = KMeans(3, random_state=SEED, n_init=20).fit(x)
    gm = GaussianMixture(3, random_state=SEED, n_init=5, reg_covar=1e-5).fit(x)
    tree = linkage(x, method="ward")
    micro = KMeans(70, random_state=SEED, n_init=10).fit(x)
    centers = micro.cluster_centers_
    dist = NearestNeighbors(n_neighbors=4).fit(centers).kneighbors(centers)[0][:,-1]
    eps = float(np.quantile(dist, .40))
    # Проверяем чувствительность гибрида к радиусу до интерпретации меток.
    sweep = []
    for q in [.15, .25, .40, .55, .70]:
        r = float(np.quantile(dist, q))
        trial = DBSCAN(eps=r, min_samples=4).fit_predict(centers)[micro.labels_]
        sweep.append(dict(quantile=q, eps=r, groups=len(set(trial)-{-1}), coverage=np.mean(trial>=0)))
    pd.DataFrame(sweep).to_csv(OUT/"density_sweep.csv", index=False)
    density = DBSCAN(eps=eps, min_samples=4).fit_predict(centers)
    labels = {"K-means": km.labels_, "GMC": gm.predict(x), "Ward": cut_tree(tree, n_clusters=3).ravel(),
              "KM-DBSCAN": density[micro.labels_]}
    metrics = []
    for name, lab in labels.items():
        keep = lab >= 0
        groups = len(np.unique(lab[keep]))
        row = dict(method=name, groups=groups, coverage=keep.mean())
        if 1 < groups < keep.sum():
            row.update(silhouette=silhouette_score(x[keep],lab[keep]),
                       db=davies_bouldin_score(x[keep],lab[keep]),
                       ch=calinski_harabasz_score(x[keep],lab[keep]))
        metrics.append(row)
    pd.DataFrame(metrics).to_csv(OUT/"clusters.csv", index=False)
    fig, ax = plt.subplots(figsize=(8,3.8), layout="constrained")
    dendrogram(tree, truncate_mode="lastp", p=16, ax=ax, leaf_rotation=60)
    ax.set(xlabel="Узлы дерева (число камней в скобках)", ylabel="Расстояние Уорда")
    fig.savefig(OUT/"ward.png", dpi=170)
    return eps

def prediction(f, d):
    # Все строки с одинаковыми девятью исходными измерениями идут в одну часть.
    group = pd.util.hash_pandas_object(d.drop(columns="price"), index=False).to_numpy()
    train, test = next(GroupShuffleSplit(n_splits=1, test_size=.20, random_state=SEED).split(f, groups=group))
    model = RandomForestRegressor(n_estimators=140, min_samples_leaf=3, random_state=SEED, n_jobs=2)
    model.fit(f.iloc[train], d.price.iloc[train])
    actual = d.price.iloc[test]
    pred = model.predict(f.iloc[test])
    importance = permutation_importance(model, f.iloc[test], actual, scoring="neg_mean_absolute_error",
                                        n_repeats=5, random_state=SEED, n_jobs=1)
    imp = pd.Series(importance.importances_mean, index=FEATURES).sort_values(ascending=False)
    imp.to_csv(OUT/"importance.csv", header=["delta_MAE"])
    fig, axes = plt.subplots(1,2,figsize=(8,3.5), layout="constrained")
    imp.sort_values().plot.barh(ax=axes[0], color="#246478")
    axes[0].set_xlabel("Прирост MAE, долл.")
    axes[1].hexbin(actual,pred,gridsize=42, bins="log", cmap="viridis",mincnt=1)
    axes[1].plot([0,19000],[0,19000],ls="--",color="#a84929")
    axes[1].set(xlabel="Фактическая цена, долл.",ylabel="Прогноз, долл.")
    fig.savefig(OUT/"model.png", dpi=170)
    # Процентный остаток сопоставим для дешёвых и дорогих образцов.
    audit = d.iloc[test].copy()
    audit["pred"] = pred
    audit["diff"] = audit.price-pred
    audit["relative"] = audit["diff"]/pred
    low, high = audit.relative.quantile([.01,.99])
    audit["flag"] = np.select([audit.relative <= low,audit.relative >= high],["ниже","выше"],default="обычно")
    audit.sort_values("relative").to_csv(OUT/"price_audit.csv",index_label="id")
    return dict(train=len(train),test=len(test),mae=mean_absolute_error(actual,pred),
                rmse=root_mean_squared_error(actual,pred),r2=r2_score(actual,pred),
                baseline=mean_absolute_error(actual,np.full(len(test),d.price.iloc[train].median())),
                low=low,high=high)

def main():
    raw,d,f = prepare()
    x = StandardScaler().fit_transform(f)
    idx = np.random.default_rng(SEED).choice(len(d),2400,replace=False)
    info = dict(raw=len(raw),clean=len(d),missing=int(raw.isna().any(axis=1).sum()),
                repeated=int(d.duplicated().sum()), price_median=float(d.price.median()),
                rho=float(d.carat.corr(d.price, method="spearman")))
    fig, axes = plt.subplots(1,2,figsize=(8,3.5), layout="constrained")
    axes[0].hist(d.price, bins=45, color="#286c76")
    axes[0].set(xlabel="Цена, долл.",ylabel="Количество камней")
    axes[1].hexbin(d.carat,d.price,gridsize=50,bins="log",cmap="viridis",mincnt=1)
    axes[1].set(xlabel="Масса, карат",ylabel="Цена, долл.")
    fig.savefig(OUT/"overview.png", dpi=170)
    spearman_matrix(d, f)
    info["trust"] = projections(x[idx],d.price.iloc[idx])
    info["eps"] = clustering(x[idx])
    # Для итоговых профилей заново обучаем K-means на всех пригодных записях.
    lab = KMeans(3,n_init=20,random_state=SEED).fit_predict(x)
    names = d.groupby(lab).price.median().sort_values().index
    lookup = dict(zip(names,["Эконом","Средний","Премиум"]))
    d = d.assign(cluster_price=pd.Series(lab,index=d.index).map(lookup))
    summary = d.groupby("cluster_price").agg(n=("price","size"),mass=("carat","median"),
                q1=("price",lambda a:a.quantile(.25)),median=("price","median"),
                q3=("price",lambda a:a.quantile(.75)),cut=("cut",lambda a:a.mode()[0]),
                color=("color",lambda a:a.mode()[0]),clarity=("clarity",lambda a:a.mode()[0]))
    summary.sort_values("median").to_csv(OUT/"segments.csv")
    d[["cluster_price"]].to_csv(OUT/"assignments.csv",index_label="id")
    # Редкость сочетания категорий оценивается отдельно от ценовой ошибки.
    rare = d.groupby(["cut","color","clarity"]).price.agg(["size","median"]).sort_values("size")
    rare.to_csv(OUT/"combinations.csv")
    info["model"] = prediction(f,d.drop(columns="cluster_price"))
    (OUT/"summary.json").write_text(json.dumps(info,ensure_ascii=False,indent=2))

if __name__ == "__main__":
    main()
