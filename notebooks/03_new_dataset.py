# /// script
# requires-python = ">=3.9"
# dependencies = [
#     "marimo",
#     "numpy",
#     "scipy",
#     "scikit-learn",
#     "matplotlib",
#     "pandas",
#     "wandb",
#     "psutil",
# ]
# ///
import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    mo.md(
        r"""
        # 03 — Đánh giá Khả năng Tổng quát hóa trên Bộ dữ liệu Mới (Ngoài Bài báo Gốc)

        **Phụ trách notebook:** Phạm Trần Anh Quân (MSSV: `24127226`).  
        Để kiểm chứng SpectACl và các biến thể đề xuất ngoài phạm vi tác giả đã thử nghiệm, notebook này đánh giá sâu trên **2 bộ dữ liệu mới mang hai chế độ cấu trúc bổ sung nhau**:
        1. **Fashion-MNIST (10k)** ($m = 10{,}000, n = 784, r = 10$): Ảnh trang phục $28\times 28$ — kiểm tra trực tiếp giả thuyết từ Hình 6 của bài báo rằng `SpectACl` chưa chuẩn hóa có xu hướng gom cụm theo **hình khối/mật độ điểm ảnh** thay vì lớp ngữ nghĩa, và xem `SpectACl(N)` / `SNN-Split` có khắc phục được không.
        2. **Cora Citation Network** ($m = 2{,}708, n = 1{,}433, r = 7$): Mạng trích dẫn khoa học có **đồng thời cấu trúc đồ thị trích dẫn $W$ và đặc trưng văn bản $X$** — cho phép kiểm chứng trực tiếp 3 chế độ: (i) thuần đồ thị $W$, (ii) thuần đặc trưng $X$, và (iii) hợp nhất đồ thị $W_{\text{cite}} + W_{\text{snn}}(X)$.
        """
    )
    return (mo,)


@app.cell
def _():
    import sys
    import time
    from pathlib import Path

    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    if not (PROJECT_ROOT / "src" / "model.py").exists():
        # Opened as a single file (e.g. "Fork and run" on Molab): fetch the public
        # repository once so that `src/` (our implementation) can be imported.
        import io
        import tempfile
        import urllib.request
        import zipfile

        _repo_dir = Path(tempfile.gettempdir()) / "clustering-main"
        if not (_repo_dir / "src" / "model.py").exists():
            _url = "https://github.com/NGUYEN-CUONG-ENTROPY/clustering/archive/refs/heads/main.zip"
            with urllib.request.urlopen(_url, timeout=300) as _resp:
                zipfile.ZipFile(io.BytesIO(_resp.read())).extractall(tempfile.gettempdir())
        PROJECT_ROOT = _repo_dir
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from scipy.optimize import linear_sum_assignment
    from scipy.sparse.csgraph import connected_components
    from sklearn.cluster import DBSCAN, SpectralClustering

    from src.data import load_cora, load_fashion_mnist
    from src.metrics import evaluate_clustering
    from src.model import (
        RobustSpectralClustering,
        SpectACl,
        build_knn_graph,
        estimate_epsilon,
    )
    from src.model_extensions import AdaptiveSpectACl, build_snn_graph
    from src.utils import (
        WandBTracker,
        save_figure,
        save_results_json,
        set_global_seed,
        setup_ieee_plot_style,
    )

    SEED = 42
    set_global_seed(SEED)
    setup_ieee_plot_style()

    FIG_DIR = PROJECT_ROOT / "report" / "figures"
    RES_DIR = PROJECT_ROOT / "results"
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)

    tracker = WandBTracker(project="spectacl-clustering-repro")
    return (
        AdaptiveSpectACl,
        DBSCAN,
        FIG_DIR,
        RES_DIR,
        RobustSpectralClustering,
        SEED,
        SpectACl,
        SpectralClustering,
        build_knn_graph,
        build_snn_graph,
        connected_components,
        estimate_epsilon,
        evaluate_clustering,
        linear_sum_assignment,
        load_cora,
        load_fashion_mnist,
        np,
        pd,
        plt,
        save_figure,
        save_results_json,
        time,
        tracker,
    )


@app.cell
def _(mo):
    mo.md(r"""
    ## Phần 3A — Bộ dữ liệu Mới 1: Fashion-MNIST (10k)

    Đánh giá 8 phương pháp (`SpectACl`, `SpectACl(N)`, `SC`, `DBSCAN`, `RSC`, `Split-SpectACl(N)`, `Power-SpectACl(N, p=1.5)`, `SNN-Split (a=0.25, p=1.0)`) với đầy đủ 7 độ đo (**ACC, F1, NMI, ARI, Silhouette, DBI, CHI**) và phân tích định tính ma trận nhầm lẫn + hình ảnh đại diện cụm.
    """)


@app.cell
def _(
    AdaptiveSpectACl,
    DBSCAN,
    FIG_DIR,
    RobustSpectralClustering,
    SEED,
    SpectACl,
    SpectralClustering,
    build_knn_graph,
    estimate_epsilon,
    evaluate_clustering,
    linear_sum_assignment,
    load_fashion_mnist,
    mo,
    np,
    pd,
    plt,
    save_figure,
    time,
    tracker,
):
    _ds_f = load_fashion_mnist(n_samples=10000, random_state=SEED)
    assert _ds_f.X is not None and _ds_f.class_names is not None
    _X_f, _y_f, _r_f = _ds_f.X, _ds_f.y, _ds_f.n_clusters

    _W_knn_f = build_knn_graph(_X_f, n_neighbors=10, symmetrize="average")
    _f_preds = {}
    _f_rows = []

    def _run_f(name, fn):
        t0 = time.perf_counter()
        yp = fn()
        dt = time.perf_counter() - t0
        ev = evaluate_clustering(_y_f, yp, X=_X_f, silhouette_sample_size=3000, random_state=SEED)
        _f_preds[name] = yp
        _f_rows.append(
            {
                "Algorithm": name,
                "ACC": ev["ACC"],
                "F1": ev["F1"],
                "NMI": ev["NMI"],
                "ARI": ev["ARI"],
                "Silhouette": ev.get("Silhouette", float("nan")),
                "DBI": ev.get("DBI", float("nan")),
                "CHI": ev.get("CHI", float("nan")),
                "Runtime_s": dt,
            }
        )
        tracker.log_run(
            run_name=f"new_fmnist_{name}",
            config={"experiment": "03_new_dataset", "dataset": "Fashion-MNIST-10k", "algorithm": name, "seed": SEED},
            metrics={
                "ACC": ev["ACC"],
                "F1": ev["F1"],
                "NMI": ev["NMI"],
                "ARI": ev["ARI"],
                "Silhouette": ev.get("Silhouette", float("nan")),
                "Runtime_s": dt,
            },
            group="03_new_dataset",
            tags=["new_dataset", "Fashion-MNIST", name],
        )
        return yp

    _sp_f = SpectACl(n_clusters=_r_f, d=50, normalize=False, affinity="epsilon", random_state=SEED)
    _run_f("SpectACl", lambda: _sp_f.fit_predict(_X_f))
    _run_f("SpectACl(N)", lambda: SpectACl(n_clusters=_r_f, d=50, normalize=True, affinity="knn", n_neighbors=10, random_state=SEED).fit_predict(_X_f))
    _run_f("SC", lambda: SpectralClustering(n_clusters=_r_f, affinity="precomputed", random_state=SEED, n_init=10).fit_predict(_W_knn_f))
    _eps_f = _sp_f.eps_ if _sp_f.eps_ is not None else estimate_epsilon(_X_f, min_neighbors=10)
    _run_f("DBSCAN", lambda: DBSCAN(eps=_eps_f, min_samples=10, n_jobs=-1).fit_predict(_X_f))
    _run_f("RSC", lambda: RobustSpectralClustering(n_clusters=_r_f, random_state=SEED).fit_predict(_X_f))
    _run_f("Split-SpectACl(N)", lambda: AdaptiveSpectACl(n_clusters=_r_f, d=50, affinity="knn", alpha=0.5, projection="split", power_p=0.5, random_state=SEED).fit_predict(_X_f))
    _run_f("Power-SpectACl(N, p=1.5)", lambda: AdaptiveSpectACl(n_clusters=_r_f, d=50, affinity="knn", alpha=0.5, projection="abs", power_p=1.5, random_state=SEED).fit_predict(_X_f))
    _run_f("SNN-Split (a=0.25, p=1.0)", lambda: AdaptiveSpectACl(n_clusters=_r_f, d=50, affinity="snn", n_neighbors=20, alpha=0.25, projection="split", power_p=1.0, random_state=SEED).fit_predict(_X_f))

    fmnist_df = pd.DataFrame(_f_rows)

    # Plot Figure 10: Left = Metric comparison bar chart; Right = Qualitative cluster examples of SpectACl vs SNN-Split
    _fig10 = plt.figure(figsize=(7.16, 3.3))
    _gs = _fig10.add_gridspec(1, 2, width_ratios=[1.25, 1.0], wspace=0.35)
    _ax_bar = _fig10.add_subplot(_gs[0, 0])

    _algs_plot = fmnist_df["Algorithm"].tolist()
    _y_pos = np.arange(len(_algs_plot))
    _h = 0.25
    _ax_bar.barh(_y_pos - _h, fmnist_df["ACC"], height=_h, label="ACC", color="#0072B2")
    _ax_bar.barh(_y_pos, fmnist_df["NMI"], height=_h, label="NMI", color="#D55E00")
    _ax_bar.barh(_y_pos + _h, fmnist_df["ARI"], height=_h, label="ARI", color="#009E73")
    _ax_bar.set_yticks(_y_pos)
    _ax_bar.set_yticklabels(_algs_plot, fontsize=7.5)
    _ax_bar.invert_yaxis()
    _ax_bar.set_xlabel("Giá trị độ đo")
    _ax_bar.set_xlim(0, 0.80)
    _ax_bar.set_title("(a) So sánh độ đo trên Fashion-MNIST (10k)", fontsize=8.5)
    # legend below the axis so it does not hide the last bars
    _ax_bar.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, fontsize=7.5, frameon=False)

    # Right panel: Hungarian-aligned confusion heatmap of SpectACl(N) vs unnormalized SpectACl
    _ax_hm = _fig10.add_subplot(_gs[0, 1])
    _yp_best = _f_preds["SNN-Split (a=0.25, p=1.0)"]
    _C = np.zeros((_r_f, _r_f), dtype=np.int64)
    for _t, _p in zip(_y_f, _yp_best):
        _C[_p, _t] += 1
    _ri, _ci = linear_sum_assignment(-_C)
    # Reorder rows to align clusters with true classes 0..9
    _inv_order = np.argsort(_ci)
    _C_aligned = _C[_ri[_inv_order], :]
    _C_norm = _C_aligned / np.maximum(_C_aligned.sum(axis=1, keepdims=True), 1)
    _im = _ax_hm.imshow(_C_norm, cmap="Blues", vmin=0, vmax=1)
    _short_names = ["T-sh", "Trou", "Pull", "Dres", "Coat", "Sand", "Shrt", "Snkr", "Bag", "Boot"]
    _ax_hm.set_xticks(range(10))
    _ax_hm.set_xticklabels(_short_names, rotation=45, ha="right", fontsize=7)
    _ax_hm.set_yticks(range(10))
    _ax_hm.set_yticklabels([f"C{i}" for i in range(10)], fontsize=7)
    _ax_hm.set_title("(b) Ma trận đối khớp cụm SNN-Split", fontsize=8.5)
    _fig10.colorbar(_im, ax=_ax_hm, fraction=0.046, pad=0.04)
    save_figure(_fig10, FIG_DIR / "fig10_fashion_mnist_analysis")
    plt.close(_fig10)

    # Also save qualitative montage of 3 unnormalized SpectACl clusters on Fashion-MNIST
    _yp_sp = _f_preds["SpectACl"]
    _purities = []
    for _c in np.unique(_yp_sp):
        _idx = np.flatnonzero(_yp_sp == _c)
        if len(_idx) >= 20:
            _cnt = np.bincount(_y_f[_idx])
            _purities.append((_c, float(np.max(_cnt) / len(_idx)), int(np.argmax(_cnt)), len(_idx)))
    _purities.sort(key=lambda t: t[1])
    _chosen_f = [_purities[-1][0], _purities[len(_purities) // 2][0], _purities[0][0]]
    _fig10b, _axes10b = plt.subplots(3, 6, figsize=(4.2, 2.2))
    _rng10 = np.random.default_rng(SEED)
    for _ri_p, _c in enumerate(_chosen_f):
        _idx = np.flatnonzero(_yp_sp == _c)
        _samp = _rng10.choice(_idx, size=min(6, len(_idx)), replace=False)
        for _cj_p, _pt in enumerate(_samp):
            _ax = _axes10b[_ri_p, _cj_p]
            _ax.imshow(_X_f[_pt].reshape(28, 28), cmap="gray_r")
            _ax.set_xticks([])
            _ax.set_yticks([])
            if _cj_p == 0:
                _ax.set_ylabel(rf"$Y_{{\cdot,{_c}}}$", fontsize=8.5)
    _fig10b.tight_layout(pad=0.2)
    save_figure(_fig10b, FIG_DIR / "fig10b_fashion_mnist_styles")
    plt.close(_fig10b)

    fmnist_meta = _ds_f.metadata
    mo.vstack([mo.md("### Kết quả trên Fashion-MNIST (10k)"), fmnist_df.round(4)])
    return fmnist_df, fmnist_meta


@app.cell
def _(mo):
    mo.md(r"""
    ## Phần 3B — Bộ dữ liệu Mới 2: Cora Citation Network ($m = 2{,}708, r = 7$)

    Khảo sát SpectACl và các cải tiến trên **3 chế độ biểu diễn đồ thị**:
    1. **Thuần đồ thị trích dẫn ($W_{\text{cite}}$):** Tương tự SNAP, dùng trực tiếp ma trận kề thưa không trọng số (chứa nhiều thành phần liên thông rời rạc).
    2. **Thuần đặc trưng văn bản ($X \in \{0,1\}^{2708 \times 1433}$):** Xây dựng đồ thị $\epsilon$, $k$-NN, hoặc SNN trên không gian túi từ chiều cao.
    3. **Hợp nhất Đồ thị + Đặc trưng ($W_{\text{hybrid}} = W_{\text{cite}} + 0.5\,W_{\text{snn}}(X)$):** Khai thác đồng thời cấu trúc trích dẫn và tương đồng nội dung.
    """)


@app.cell
def _(
    AdaptiveSpectACl,
    DBSCAN,
    FIG_DIR,
    RES_DIR,
    SEED,
    SpectACl,
    SpectralClustering,
    build_knn_graph,
    build_snn_graph,
    connected_components,
    estimate_epsilon,
    evaluate_clustering,
    fmnist_df,
    fmnist_meta,
    load_cora,
    mo,
    np,
    pd,
    plt,
    save_figure,
    save_results_json,
    time,
    tracker,
):
    _ds_cora = load_cora()
    assert _ds_cora.X is not None and _ds_cora.W is not None
    _X_c, _W_c, _y_c, _r_c = _ds_cora.X, _ds_cora.W, _ds_cora.y, _ds_cora.n_clusters

    _n_cc, _cc_lbl = connected_components(_W_c, directed=False)
    _cc_sizes = np.sort(np.bincount(_cc_lbl))[::-1]
    _deg_c = np.asarray(_W_c.sum(axis=1)).ravel()
    cora_graph_stats = {
        "nodes": int(_W_c.shape[0]),
        "undirected_edges": int(_W_c.nnz // 2),
        "n_connected_components": int(_n_cc),
        "largest_cc_size": int(_cc_sizes[0]),
        "largest_cc_ratio": round(float(_cc_sizes[0] / _W_c.shape[0]), 4),
        "mean_degree": round(float(np.mean(_deg_c)), 3),
        "max_degree": int(np.max(_deg_c)),
        "metadata": _ds_cora.metadata,
    }

    # Build hybrid graph: normalized citation graph + SNN feature graph
    _W_snn_x = build_snn_graph(_X_c, n_neighbors=20, min_shared=1, jaccard=True)
    _W_hybrid = (_W_c + 0.5 * _W_snn_x).tocsr()

    _cora_rows = []

    def _run_cora(regime, name, fn, W_eval=None):
        t0 = time.perf_counter()
        yp = fn()
        dt = time.perf_counter() - t0
        ev = evaluate_clustering(_y_c, yp, X=None, W=W_eval, random_state=SEED)
        _cora_rows.append(
            {
                "Regime": regime,
                "Algorithm": name,
                "ACC": ev["ACC"],
                "F1": ev["F1"],
                "NMI": ev["NMI"],
                "ARI": ev["ARI"],
                "AvgDensity": ev.get("AvgDensity", float("nan")),
                "Runtime_s": dt,
            }
        )
        tracker.log_run(
            run_name=f"new_cora_{regime}_{name}",
            config={"experiment": "03_new_dataset", "dataset": "Cora", "regime": regime, "algorithm": name, "seed": SEED},
            metrics={"ACC": ev["ACC"], "F1": ev["F1"], "NMI": ev["NMI"], "ARI": ev["ARI"], "Runtime_s": dt},
            group="03_new_dataset",
            tags=["new_dataset", "Cora", regime],
        )

    # Regime 1: Graph-only (native citation graph W)
    _run_cora("Graph-only", "SpectACl", lambda: SpectACl(n_clusters=_r_c, d=50, normalize=False, affinity="precomputed", random_state=SEED).fit_predict(_W_c), _W_c)
    _run_cora("Graph-only", "SpectACl(N)", lambda: SpectACl(n_clusters=_r_c, d=50, normalize=True, affinity="precomputed", random_state=SEED).fit_predict(_W_c), _W_c)
    _run_cora("Graph-only", "SC", lambda: SpectralClustering(n_clusters=_r_c, affinity="precomputed", random_state=SEED, n_init=10).fit_predict(_W_c), _W_c)
    _run_cora("Graph-only", "Split-SpectACl", lambda: AdaptiveSpectACl(n_clusters=_r_c, d=50, affinity="precomputed", alpha=0.0, projection="split", random_state=SEED).fit_predict(_W_c), _W_c)
    _run_cora("Graph-only", "Frac-SpectACl (a=0.25)", lambda: AdaptiveSpectACl(n_clusters=_r_c, d=50, affinity="precomputed", alpha=0.25, projection="abs", random_state=SEED).fit_predict(_W_c), _W_c)
    _run_cora("Graph-only", "Power-SpectACl(N, p=2.0)", lambda: AdaptiveSpectACl(n_clusters=_r_c, d=50, affinity="precomputed", alpha=0.5, projection="abs", power_p=2.0, random_state=SEED).fit_predict(_W_c), _W_c)

    # Regime 2: Feature-only (bag-of-words X, cosine/euclidean k-NN & SNN)
    _W_knn_cx = build_knn_graph(_X_c, n_neighbors=10, symmetrize="average")
    _sp_cx = SpectACl(n_clusters=_r_c, d=50, normalize=False, affinity="epsilon", random_state=SEED)
    _run_cora("Feature-only", "SpectACl (eps)", lambda: _sp_cx.fit_predict(_X_c))
    _run_cora("Feature-only", "SpectACl(N) (k-NN)", lambda: SpectACl(n_clusters=_r_c, d=50, normalize=True, affinity="knn", n_neighbors=10, random_state=SEED).fit_predict(_X_c))
    _run_cora("Feature-only", "SC (k-NN)", lambda: SpectralClustering(n_clusters=_r_c, affinity="precomputed", random_state=SEED, n_init=10).fit_predict(_W_knn_cx))
    _eps_cx = _sp_cx.eps_ if _sp_cx.eps_ is not None else estimate_epsilon(_X_c, min_neighbors=10)
    _run_cora("Feature-only", "DBSCAN", lambda: DBSCAN(eps=_eps_cx, min_samples=10, n_jobs=-1).fit_predict(_X_c))
    _run_cora("Feature-only", "SNN-Split (a=0.25, p=1.0)", lambda: AdaptiveSpectACl(n_clusters=_r_c, d=50, affinity="snn", n_neighbors=20, alpha=0.25, projection="split", power_p=1.0, random_state=SEED).fit_predict(_X_c))

    # Regime 3: Hybrid (Citation Graph + SNN Feature Graph)
    _run_cora("Hybrid (W+X)", "Hybrid SpectACl (a=0.25)", lambda: AdaptiveSpectACl(n_clusters=_r_c, d=50, affinity="precomputed", alpha=0.25, projection="abs", power_p=1.0, random_state=SEED).fit_predict(_W_hybrid), _W_hybrid)
    _run_cora("Hybrid (W+X)", "Hybrid Split (a=0.25, p=1.5)", lambda: AdaptiveSpectACl(n_clusters=_r_c, d=50, affinity="precomputed", alpha=0.25, projection="split", power_p=1.5, random_state=SEED).fit_predict(_W_hybrid), _W_hybrid)
    _run_cora("Hybrid (W+X)", "Hybrid Power(N, p=2.0)", lambda: AdaptiveSpectACl(n_clusters=_r_c, d=50, affinity="precomputed", alpha=0.5, projection="abs", power_p=2.0, random_state=SEED).fit_predict(_W_hybrid), _W_hybrid)

    cora_df = pd.DataFrame(_cora_rows)

    # Plot Figure 11: Cora comparative results across all 3 regimes
    _fig11, _ax11 = plt.subplots(figsize=(7.16, 3.2))
    _labels11 = [f"[{r['Regime'].split()[0]}] {r['Algorithm']}" for _, r in cora_df.iterrows()]
    _y11 = np.arange(len(_labels11))
    _h11 = 0.26
    _ax11.barh(_y11 - _h11, cora_df["ACC"], height=_h11, label="ACC", color="#0072B2")
    _ax11.barh(_y11, cora_df["NMI"], height=_h11, label="NMI", color="#D55E00")
    _ax11.barh(_y11 + _h11, cora_df["ARI"], height=_h11, label="ARI", color="#009E73")
    _ax11.set_yticks(_y11)
    _ax11.set_yticklabels(_labels11, fontsize=7.5)
    _ax11.invert_yaxis()
    _ax11.set_xlabel("Giá trị độ đo")
    _ax11.set_xlim(0, 0.80)
    _ax11.set_title("Đánh giá trên Cora Citation Network qua 3 chế độ (Đồ thị, Đặc trưng, Hợp nhất)", fontsize=9)
    _ax11.legend(loc="lower right", fontsize=8)
    _fig11.tight_layout()
    save_figure(_fig11, FIG_DIR / "fig11_cora_analysis")
    plt.close(_fig11)

    save_results_json(
        {
            "fashion_mnist_metadata": fmnist_meta,
            "fashion_mnist_results": fmnist_df.to_dict(orient="records"),
            "cora_graph_stats": cora_graph_stats,
            "cora_results": cora_df.to_dict(orient="records"),
        },
        RES_DIR / "03_new_dataset.json",
    )

    mo.vstack(
        [
            mo.md(
                f"### Thống kê cấu trúc đồ thị Cora: {cora_graph_stats['nodes']} đỉnh, {cora_graph_stats['undirected_edges']} cạnh vô hướng, {cora_graph_stats['n_connected_components']} thành phần liên thông (thành phần lớn nhất chiếm {cora_graph_stats['largest_cc_ratio']*100:.1f}%)."
            ),
            cora_df.round(4),
        ]
    )


if __name__ == "__main__":
    app.run()
