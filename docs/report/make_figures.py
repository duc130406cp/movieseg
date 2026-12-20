"""Vẽ lại các hình cho báo cáo và slide từ models/artifacts/ và results/.

Chạy từ thư mục gốc repo:
    python docs/report/make_figures.py

PDF -> docs/report/figures/, PNG -> docs/slides/figures/.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "models" / "artifacts"
RES = ROOT / "results"
OUT_PDF = ROOT / "docs" / "report" / "figures"
OUT_PNG = ROOT / "docs" / "slides" / "figures"
OUT_PDF.mkdir(parents=True, exist_ok=True)
OUT_PNG.mkdir(parents=True, exist_ok=True)

NAVY, BLUE, RED, GREY, TEAL, GOLD = "#00346F", "#538CD5", "#FF544F", "#8A97A6", "#2A9D8F", "#E9A23B"
CLUSTER_COLORS = [BLUE, RED, NAVY, GOLD, TEAL]
MODEL_NAMES = {
    "baseline": "Baseline",
    "most_popular": "MostPop",
    "itemcf": "Item-CF",
    "global_mf": "Global MF",
    "cluster_aware_mf": "Cluster-Aware MF",
    "cluster_bias_mf": "ClusterBias MF",
    "cluster_popularity": "ClusterPop",
    "ncf": "NCF",
}
CLUSTER_NAMES = {0: "#0 Action/Sci-Fi", 1: "#1 Horror", 2: "#2 Đa thể loại", 3: "#3 Comedy/Romance", 4: "#4 Drama"}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.axisbelow": True,
})


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save(fig, name, pdf=True, png=True, **layout):
    """Ghi PDF cho báo cáo và/hoặc PNG cho slide; layout truyền vào tight_layout (vd. w_pad)."""
    fig.tight_layout(**layout)
    if pdf:
        fig.savefig(OUT_PDF / f"{name}.pdf")
    if png:
        fig.savefig(OUT_PNG / f"{name}.png", dpi=200)
    plt.close(fig)


def rating_distribution():
    eda = load_json(ART / "eda_stats.json")
    d = pd.DataFrame(eda["rating_distribution"])
    fig, ax = plt.subplots(figsize=(6, 3.2))
    bars = ax.bar(d["stars"].astype(str) + "★", d["percentage"], color=[GREY, GREY, BLUE, NAVY, NAVY])
    ax.bar_label(bars, labels=[f"{p:.1f}%" for p in d["percentage"]], padding=2, fontsize=9)
    ax.set_ylabel("Tỷ lệ lượt đánh giá (%)")
    ax.set_title("Phân phối điểm đánh giá (tập train, 699.288 lượt)")
    ax.set_ylim(0, d["percentage"].max() * 1.18)
    save(fig, "rating_distribution")


def top_genres():
    eda = load_json(ART / "eda_stats.json")
    d = pd.DataFrame(eda["top_genres"]).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.barh(d["genre"], d["count"] / 1000, color=NAVY)
    ax.set_xlabel("Số lượt đánh giá (nghìn)")
    ax.set_title("10 thể loại được đánh giá nhiều nhất (tập train)")
    save(fig, "top_genres", png=False)


def k_selection():
    r = load_json(ART / "rq1_clustering.json")
    d = pd.DataFrame(r["k_selection_kmeans"])
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.3))
    ax = axes[0]
    ax.plot(d["k"], d["silhouette"], "o-", color=NAVY, label="Silhouette")
    ax.set_xlabel("Số cụm k")
    ax.set_ylabel("Silhouette")
    ax2 = ax.twinx()
    ax2.plot(d["k"], d["davies_bouldin"], "s--", color=RED, label="Davies-Bouldin")
    ax2.set_ylabel("Davies-Bouldin (thấp hơn tốt hơn)")
    ax2.spines["right"].set_visible(True)
    ax2.grid(False)
    ax.axvline(5, color=GREY, ls=":", lw=1)
    lines = ax.get_lines()[:1] + ax2.get_lines()
    ax.legend(lines, [l.get_label() for l in lines], loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=8)
    ax.set_title("Chỉ số nội tại theo k")
    ax = axes[1]
    ax.plot(d["k"], d["min_cluster_share"] * 100, "o-", color=TEAL, label="Cụm nhỏ nhất (% user)")
    ax.set_xlabel("Số cụm k")
    ax.set_ylabel("Cụm nhỏ nhất (% user)")
    ax3 = ax.twinx()
    ax3.plot(d["k"], d["mean_ari_10_seeds"], "^--", color=GOLD, label="ARI 10 seed (n_init=10)")
    ax3.set_ylabel("ARI trung bình")
    ax3.set_ylim(0.4, 1.05)
    ax3.spines["right"].set_visible(True)
    ax3.grid(False)
    ax.axvline(5, color=GREY, ls=":", lw=1)
    lines = ax.get_lines()[:1] + ax3.get_lines()
    ax.legend(lines, [l.get_label() for l in lines], loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=8)
    ax.set_title("Kích thước và độ ổn định cụm")
    save(fig, "k_selection", w_pad=3.0)


def pca_explained_variance():
    """Tỷ lệ phương sai của PC1, PC2 trên hồ sơ L1 của toàn bộ user (cùng cách src/generate_v1_extras.py)."""
    import sys

    from sklearn.decomposition import PCA

    sys.path.insert(0, str(ROOT))
    from src.preprocessing import build_user_genre_matrix

    train = pd.read_parquet(ROOT / "data" / "processed" / "train.parquet")
    movies = pd.read_parquet(ART / "movies_meta.parquet")
    genre_matrix = build_user_genre_matrix(train, movies, normalize="l1")
    return PCA(n_components=2, random_state=42).fit(genre_matrix.values).explained_variance_ratio_


def pca_clusters():
    d = pd.read_parquet(ART / "cluster_pca_sample.parquet")
    var = pca_explained_variance()
    fig, ax = plt.subplots(figsize=(6, 4.2))
    for c in sorted(d["cluster"].unique()):
        s = d[d["cluster"] == c]
        ax.scatter(s["pca_x"], s["pca_y"], s=10, alpha=0.7, color=CLUSTER_COLORS[c], label=CLUSTER_NAMES[c])
    ax.set_xlabel(f"PC1 ({var[0] * 100:.1f}% phương sai)")
    ax.set_ylabel(f"PC2 ({var[1] * 100:.1f}% phương sai)")
    ax.set_title("Hồ sơ thể loại người dùng trên PCA 2D (mẫu 744 user)")
    ax.legend(fontsize=8, markerscale=2, loc="best")
    save(fig, "pca_clusters")


def model_comparison():
    m = load_json(ART / "metrics.json")["models"]
    # barh vẽ phần tử đầu ở dưới cùng: sắp tăng dần theo NDCG@10 để thanh tốt nhất nằm trên cùng.
    order = sorted(MODEL_NAMES, key=lambda k: m[k]["NDCG@10"]["mean"])
    names = [MODEL_NAMES[k] for k in order]
    ndcg = [m[k]["NDCG@10"]["mean"] for k in order]
    ndcg_sd = [m[k]["NDCG@10"]["std"] for k in order]
    cov = [m[k]["coverage"]["mean"] * 100 for k in order]
    model_colors = {"baseline": GREY, "itemcf": GREY, "ncf": GREY, "cluster_aware_mf": BLUE,
                    "cluster_bias_mf": BLUE, "global_mf": NAVY, "most_popular": GOLD, "cluster_popularity": RED}
    colors = [model_colors[k] for k in order]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    ax = axes[0]
    bars = ax.barh(names, ndcg, xerr=ndcg_sd, color=colors, capsize=2)
    ax.bar_label(bars, labels=[f"{v:.4f}" for v in ndcg], padding=3, fontsize=8)
    ax.set_xlabel("NDCG@10 (trung bình 3 seed)")
    ax.set_xlim(0, max(ndcg) * 1.25)
    ax.set_title("Chất lượng xếp hạng")
    ax = axes[1]
    bars = ax.barh(names, cov, color=colors)
    ax.bar_label(bars, labels=[f"{v:.1f}%" for v in cov], padding=3, fontsize=8)
    ax.set_xlabel("Độ bao phủ danh mục (%)")
    ax.set_xlim(0, 100)
    ax.set_title("Độ bao phủ")
    save(fig, "model_comparison")


def by_cluster():
    d = pd.read_csv(RES / "by_cluster.csv")
    models = ["global_mf", "cluster_aware_mf", "most_popular", "cluster_popularity"]
    colors = [NAVY, BLUE, GOLD, RED]
    piv = d.pivot_table(index="cluster", columns="model", values="NDCG@10_mean")[models]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    w = 0.2
    x = range(len(piv))
    for i, (mdl, col) in enumerate(zip(models, colors)):
        ax.bar([xi + (i - 1.5) * w for xi in x], piv[mdl], width=w, color=col, label=MODEL_NAMES[mdl])
    ax.set_xticks(list(x))
    ax.set_xticklabels([CLUSTER_NAMES[c] for c in piv.index], fontsize=9)
    ax.set_ylabel("NDCG@10")
    ax.set_title("NDCG@10 theo cụm người dùng")
    ax.legend(fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.15))
    save(fig, "by_cluster_ndcg")


def by_activity():
    d = pd.read_csv(RES / "by_activity.csv")
    models = ["global_mf", "cluster_aware_mf", "itemcf", "ncf", "most_popular", "cluster_popularity"]
    colors = [NAVY, BLUE, GREY, TEAL, GOLD, RED]
    piv = d.pivot_table(index="activity", columns="model", values="NDCG@10_mean").loc[["low", "mid", "high"], models]
    fig, ax = plt.subplots(figsize=(8, 3.3))
    w = 0.13
    for i, (mdl, col) in enumerate(zip(models, colors)):
        ax.bar([xi + (i - 2.5) * w for xi in range(3)], piv[mdl], width=w, color=col, label=MODEL_NAMES[mdl])
    ax.set_xticks(range(3))
    ax.set_xticklabels(["Ít (14–40 lượt)", "Vừa (41–109 lượt)", "Nhiều (>109 lượt)"])
    ax.set_ylabel("NDCG@10")
    ax.set_title("NDCG@10 theo mức hoạt động của người dùng")
    ax.legend(fontsize=8, ncol=3)
    save(fig, "by_activity_ndcg")


def cold_start():
    d = pd.read_csv(RES / "cold_start.csv")
    methods = ["most_popular", "cluster_profile", "cluster_popularity", "personal_profile", "blend_profile"]
    labels = {"most_popular": "MostPop", "cluster_profile": "Hồ sơ cụm", "cluster_popularity": "Phổ biến trong cụm",
              "personal_profile": "Hồ sơ cá nhân", "blend_profile": "Trộn cá nhân + cụm"}
    colors = [GOLD, BLUE, RED, NAVY, TEAL]
    fig, ax = plt.subplots(figsize=(7, 3.9))
    for mth, col in zip(methods, colors):
        s = d[d["method"] == mth].sort_values("n")
        ax.errorbar(s["n"], s["NDCG@10_mean"], yerr=s["NDCG@10_std"], marker="o", color=col, label=labels[mth], capsize=2)
    ax.set_xticks([3, 5, 10])
    ax.set_xlabel("Số phim người dùng mới chọn (n)")
    ax.set_ylabel("NDCG@10")
    ax.set_title("Người dùng mới (858 user cold-start)")
    # Legend đặt dưới khung để không che các đường.
    ax.legend(fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False)
    save(fig, "cold_start")


def new_movies():
    d = pd.read_csv(RES / "new_movies.csv")
    d = d[d["split"] == "test"]
    order = ["global_profile", "random", "cluster_profile", "personal_profile"]
    labels = {"global_profile": "Hồ sơ toàn cục", "random": "Ngẫu nhiên", "cluster_profile": "Hồ sơ cụm",
              "personal_profile": "Hồ sơ cá nhân"}
    d = d.set_index("method").loc[order]
    fig, ax = plt.subplots(figsize=(6, 3.0))
    bars = ax.bar([labels[m] for m in order], d["NDCG@10_mean"], yerr=d["NDCG@10_std"], color=[GREY, GREY, BLUE, NAVY], capsize=3)
    ax.bar_label(bars, labels=[f"{v:.4f}" for v in d["NDCG@10_mean"]], padding=3, fontsize=9)
    ax.set_ylabel("NDCG@10")
    ax.set_ylim(0, d["NDCG@10_mean"].max() * 1.25)
    ax.set_title("Gợi ý 156 phim mới năm 2000 (2.284 user test)")
    save(fig, "new_movies")


def mmr_tradeoff():
    d = pd.read_csv(RES / "mmr_tradeoff.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.3))
    for ax, mdl, col in zip(axes, ["cluster_popularity", "global_mf"], [RED, NAVY]):
        s = d[d["model"] == mdl].sort_values("mmr_lambda", ascending=False)
        ax.plot(s["diversity"], s["NDCG@10"], "o-", color=col)
        # Nhãn λ=1.00 đặt dưới-phải để không đè lên đường; các nhãn khác đặt trên-phải.
        offsets = {1.0: (5, -11), 0.75: (4, 4), 0.55: (4, 4), 0.5: (-8, 7)}
        for _, row in s[s["mmr_lambda"].isin(list(offsets))].iterrows():
            ax.annotate(f"λ={row['mmr_lambda']:.2f}", (row["diversity"], row["NDCG@10"]), fontsize=7,
                        textcoords="offset points", xytext=offsets[row["mmr_lambda"]])
        ax.margins(x=0.08, y=0.12)
        ax.set_xlabel("Độ đa dạng (ILD)")
        ax.set_ylabel("NDCG@10")
        ax.set_title(MODEL_NAMES[mdl])
    fig.suptitle("Đánh đổi độ chính xác – độ đa dạng khi bật MMR (seed 0)", fontsize=11)
    save(fig, "mmr_tradeoff")


if __name__ == "__main__":
    for fn in [rating_distribution, top_genres, k_selection, pca_clusters, model_comparison,
               by_cluster, by_activity, cold_start, new_movies, mmr_tradeoff]:
        fn()
        print("ok", fn.__name__)
