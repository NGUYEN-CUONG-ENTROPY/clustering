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
        # 01 — Tái hiện Thực nghiệm Chính & Phân tích Sai lệch (SpectACl, AAAI-19)

        **Bài báo gốc:** *The SpectACl of Nonconvex Clustering: A Spectral Approach to Density-Based Clustering* (Hess, Duivesteijn, Honysz, & Morik, AAAI 2019).  
        **Phụ trách notebook:** Nguyễn Tiến Cường (MSSV: `24127337`).  
        **Phạm vi tái hiện (Core Scope):**
        - Toàn bộ thực nghiệm tổng hợp (Hình 1–5): `two moons`, `two circles`, `three blobs` ($m = 1500$, 5 hạt giống ngẫu nhiên mỗi mức nhiễu).
        - Toàn bộ bộ dữ liệu thực tế `Pulsar` ($17{,}898$), `Sloan` ($10{,}000$), `MNIST` ($60{,}000 \times 784$) và `SNAP Email-EU-core` ($1{,}005$), đúng kích thước ở Bảng 1 của bài báo.
        - **MNIST đủ 60.000 ảnh như Bảng 1 của bài báo.** Đồ thị $\epsilon$ của 60k ảnh có khoảng $4.5 \times 10^7$ phần tử khác 0; khi đo bằng `psutil`, SpectACl dùng tối đa khoảng 0,7 GB RAM và mất khoảng 5–6 phút trên máy của nhóm (i5-6200U). Ablation 5 (notebook 02) đo chi phí này theo kích thước $m$.
        - Báo cáo 4 độ đo có nhãn (**ACC, Macro F-measure, NMI, ARI**, kèm AMI đã hiệu chỉnh ngẫu nhiên) cùng độ đo nội tại (**Silhouette, DBI**) và **độ lệch tương đối** so với Bảng 2 của bài báo.
        - Quy ước: phân rã trị riêng cắt cụt lấy $d$ trị riêng có **trị tuyệt đối lớn nhất** (`eig_which="LM"`), đúng định nghĩa ở Mục 2 của bài báo; biến thể `LA` (lớn nhất theo đại số) được báo cáo trong phần chẩn đoán sai lệch.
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
    from sklearn.cluster import DBSCAN, SpectralClustering

    from src.data import (
        generate_synthetic_dataset,
        load_mnist,
        load_pulsar,
        load_sloan,
        load_snap_email_eu,
    )
    from src.metrics import (
        clustering_f_measure,
        compute_relative_deviation,
        evaluate_clustering,
    )
    from src.model import (
        RobustSpectralClustering,
        SpectACl,
        build_knn_graph,
        epsilon_for_target_density,
        estimate_epsilon,
        rayleigh_quotient,
    )
    from src.utils import (
        IEEE_COLORS,
        WandBTracker,
        available_ram_gb,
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
        DBSCAN,
        FIG_DIR,
        IEEE_COLORS,
        RES_DIR,
        RobustSpectralClustering,
        SEED,
        SpectACl,
        SpectralClustering,
        available_ram_gb,
        build_knn_graph,
        clustering_f_measure,
        compute_relative_deviation,
        epsilon_for_target_density,
        estimate_epsilon,
        evaluate_clustering,
        generate_synthetic_dataset,
        load_mnist,
        load_pulsar,
        load_sloan,
        load_snap_email_eu,
        np,
        pd,
        plt,
        rayleigh_quotient,
        save_figure,
        save_results_json,
        time,
        tracker,
    )


@app.cell
def _(mo):
    mo.md(r"""
    ## Phần 1A — Minh họa Bệnh lý Hai Vòng tròn Đồng tâm (Hình 1) & Vector riêng Chiếu (Hình 2)

    Kiểm chứng trực quan động lực của SpectACl trên dữ liệu *two circles* ($m = 1500$, `noise = 0.1`):
    1. **Spectral Clustering (SC)** cắt đôi cả hai vòng tròn do nhạy với các cầu nhiễu theo nguyên lý *minimum cut*.
    2. **DBSCAN** nhạy cực mạnh với tham số `minPts` khi hai cụm có mật độ khác nhau (vòng trong dày hơn vòng ngoài).
    3. **SpectACl** tách chính xác hai vòng tròn nhờ tối đa hóa mật độ trung bình và chiếu không âm $u_j = |v_j|$.
    4. Đồng thời kiểm chứng bằng số **Nhận xét 1 (Observation 1):** $\delta(|v_k|, W) \ge |\lambda_k|$.
    """)


@app.cell
def _(
    DBSCAN,
    FIG_DIR,
    SEED,
    SpectACl,
    SpectralClustering,
    build_knn_graph,
    clustering_f_measure,
    estimate_epsilon,
    generate_synthetic_dataset,
    mo,
    np,
    pd,
    plt,
    rayleigh_quotient,
    save_figure,
):
    _ds_circles = generate_synthetic_dataset("circles", n_samples=1500, noise=0.10, random_state=SEED)
    assert _ds_circles.X is not None
    _X_c = _ds_circles.X
    _y_c = _ds_circles.y

    _W_knn_c = build_knn_graph(_X_c, n_neighbors=10, symmetrize="average")
    _y_sc = SpectralClustering(
        n_clusters=2, affinity="precomputed", random_state=SEED, n_init=10
    ).fit_predict(_W_knn_c)

    _eps_c = estimate_epsilon(_X_c, min_neighbors=10, quantile=0.90)
    # Use a radius where minPts=25 vs 26 exhibits the paper's sharp phase transition
    _eps_db = estimate_epsilon(_X_c, min_neighbors=25, quantile=0.80)
    _y_db25 = DBSCAN(eps=_eps_db, min_samples=25).fit_predict(_X_c)
    _y_db26 = DBSCAN(eps=_eps_db, min_samples=26).fit_predict(_X_c)

    _sp_c = SpectACl(n_clusters=2, d=50, normalize=False, random_state=SEED).fit(_X_c)
    _y_sp = _sp_c.labels_
    assert _y_sp is not None

    # Figure 1: Two circles pathology
    _fig1, _axes1 = plt.subplots(1, 4, figsize=(7.16, 1.95))
    _panels = [
        ("SC", _y_sc),
        ("DBSCAN (minPts=25)", _y_db25),
        ("DBSCAN (minPts=26)", _y_db26),
        ("SpectACl", _y_sp),
    ]
    _palette = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]
    for _ax, (_title, _pred) in zip(_axes1, _panels):
        _f1_val = clustering_f_measure(_y_c, _pred)
        for _lbl in np.unique(_pred):
            _mask = _pred == _lbl
            _color = "#888888" if _lbl < 0 else _palette[int(_lbl) % len(_palette)]
            _ax.scatter(_X_c[_mask, 0], _X_c[_mask, 1], s=3.5, c=_color, alpha=0.8, linewidths=0)
        _ax.set_title(f"{_title}\n($F = {_f1_val:.3f}$)", fontsize=8.5)
        _ax.set_xticks([])
        _ax.set_yticks([])
        _ax.set_aspect("equal")
    _fig1.tight_layout(pad=0.4)
    save_figure(_fig1, FIG_DIR / "fig1_two_circles_pathology")
    plt.close(_fig1)

    # Figure 2: Every 5th projected eigenvector & Observation 1 numerical check
    assert _sp_c.eigenvalues_ is not None and _sp_c.eigenvectors_ is not None and _sp_c.adjacency_ is not None
    _eig_indices = [0, 5, 10, 15, 20, 25, 30, 35]
    _fig2, _axes2 = plt.subplots(2, 4, figsize=(7.16, 3.6))
    _obs1_rows = []
    for _ax, _idx in zip(_axes2.ravel(), _eig_indices):
        _lam = float(_sp_c.eigenvalues_[_idx])
        _u = np.abs(_sp_c.eigenvectors_[:, _idx])
        _delta_u = rayleigh_quotient(_u, _sp_c.adjacency_)
        _obs1_rows.append(
            {
                "k": _idx + 1,
                "lambda_k": round(_lam, 3),
                "delta(|v_k|, W)": round(_delta_u, 3),
                "margin": round(_delta_u - abs(_lam), 3),
                "Obs1_holds": bool(_delta_u >= abs(_lam) - 1e-6),
            }
        )
        _sizes = 1.0 + 18.0 * (_u / (np.max(_u) + 1e-12))
        _ax.scatter(_X_c[:, 0], _X_c[:, 1], s=_sizes, c="#2C4875", alpha=0.75, linewidths=0)
        _ax.set_title(rf"$\lambda_{{{_idx + 1}}} = {_lam:.1f}$", fontsize=8.5)
        _ax.set_xticks([])
        _ax.set_yticks([])
        _ax.set_aspect("equal")
    _fig2.tight_layout(pad=0.45)
    save_figure(_fig2, FIG_DIR / "fig2_projected_eigenvectors")
    plt.close(_fig2)

    obs1_df = pd.DataFrame(_obs1_rows)
    fig1_summary = {
        "SC_F1": clustering_f_measure(_y_c, _y_sc),
        "DBSCAN_25_F1": clustering_f_measure(_y_c, _y_db25),
        "DBSCAN_26_F1": clustering_f_measure(_y_c, _y_db26),
        "SpectACl_F1": clustering_f_measure(_y_c, _y_sp),
        "eps_90pct": float(_eps_c),
    }
    mo.vstack([mo.md("### Kiểm chứng số cho Nhận xét 1 (Observation 1)"), obs1_df])
    return fig1_summary, obs1_df


@app.cell
def _(mo):
    mo.md(r"""
    ## Phần 1B — Độ nhạy với Nhiễu trên Dữ liệu Tổng hợp (Hình 3 & Hình 4)

    Tái hiện thực nghiệm Section 4.1: chạy 5 thuật toán (`SpectACl`, `SpectACl(N)`, `RSC`, `SC`, `DBSCAN`) trên 3 hình dạng (`moons`, `circles`, `blobs`, $m = 1500$) với mức nhiễu tăng từ `0.00` đến `0.25`, mỗi cấu hình lặp qua **5 hạt giống ngẫu nhiên** (`0..4`).
    """)


@app.cell
def _(
    DBSCAN,
    FIG_DIR,
    IEEE_COLORS,
    RobustSpectralClustering,
    SpectACl,
    SpectralClustering,
    build_knn_graph,
    estimate_epsilon,
    evaluate_clustering,
    generate_synthetic_dataset,
    mo,
    np,
    pd,
    plt,
    save_figure,
    tracker,
):
    _shapes = ["moons", "circles", "blobs"]
    _shape_titles = {"moons": "Two Moons", "circles": "Two Circles", "blobs": "Three Blobs"}
    _noise_levels = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25]
    _seeds = [0, 1, 2, 3, 4]
    _algos = ["SpectACl", "SpectACl(N)", "RSC", "SC", "DBSCAN"]

    _records = []
    _vis_cache = {}

    for _shape in _shapes:
        for _noise in _noise_levels:
            for _s in _seeds:
                _ds = generate_synthetic_dataset(
                    _shape, n_samples=1500, noise=_noise, random_state=_s
                )
                assert _ds.X is not None
                _X, _y, _r = _ds.X, _ds.y, _ds.n_clusters

                _sp = SpectACl(n_clusters=_r, d=50, normalize=False, random_state=_s)
                _y_sp = _sp.fit_predict(_X)

                _spn = SpectACl(n_clusters=_r, d=50, normalize=True, random_state=_s)
                _y_spn = _spn.fit_predict(_X)

                _W_knn = build_knn_graph(_X, n_neighbors=10, symmetrize="average")
                _y_sc = SpectralClustering(
                    n_clusters=_r, affinity="precomputed", random_state=_s, n_init=10
                ).fit_predict(_W_knn)

                # RSC with the defaults of its authors (nn=15, theta=20, m=0.5, L_rw)
                _y_rsc = RobustSpectralClustering(n_clusters=_r, random_state=_s).fit_predict(_X)

                _eps_s = _sp.eps_ if _sp.eps_ is not None else estimate_epsilon(_X, min_neighbors=10)
                _y_db = DBSCAN(eps=_eps_s, min_samples=10).fit_predict(_X)

                _preds = {
                    "SpectACl": _y_sp,
                    "SpectACl(N)": _y_spn,
                    "RSC": _y_rsc,
                    "SC": _y_sc,
                    "DBSCAN": _y_db,
                }
                for _alg, _yp in _preds.items():
                    _m = evaluate_clustering(_y, _yp)
                    _records.append(
                        {
                            "shape": _shape,
                            "noise": _noise,
                            "seed": _s,
                            "algorithm": _alg,
                            "F1": _m["F1"],
                            "ACC": _m["ACC"],
                            "NMI": _m["NMI"],
                            "ARI": _m["ARI"],
                        }
                    )
                if _noise == 0.10 and _s == 0:
                    _vis_cache[_shape] = (_X, _y, _preds)

    synthetic_df = pd.DataFrame(_records)

    # Plot Figure 3: Noise sensitivity curves (mean +/- std F-measure)
    _fig3, _axes3 = plt.subplots(1, 3, figsize=(7.16, 2.35), sharey=True)
    _markers = {"SpectACl": "o", "SpectACl(N)": "s", "RSC": "^", "SC": "x", "DBSCAN": "D"}
    _lstyles = {"SpectACl": "-", "SpectACl(N)": "-", "RSC": "--", "SC": ":", "DBSCAN": "-."}
    for _ax, _shape in zip(_axes3, _shapes):
        _sub = synthetic_df[synthetic_df["shape"] == _shape]
        for _alg in _algos:
            _agg = (
                _sub[_sub["algorithm"] == _alg]
                .groupby("noise")["F1"]
                .agg(["mean", "std"])
                .reset_index()
            )
            _ax.errorbar(
                _agg["noise"],
                _agg["mean"],
                yerr=_agg["std"],
                label=_alg,
                color=IEEE_COLORS[_alg],
                marker=_markers[_alg],
                linestyle=_lstyles[_alg],
                capsize=2.5,
                linewidth=1.4,
            )
        _ax.set_title(_shape_titles[_shape])
        _ax.set_xlabel("Mức nhiễu (noise)")
        _ax.set_ylim(-0.02, 1.06)
        _ax.set_xlim(-0.01, 0.26)
    _axes3[0].set_ylabel("F-measure (Macro)")
    _handles, _labels = _axes3[0].get_legend_handles_labels()
    _fig3.legend(_handles, _labels, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.06), frameon=True)
    _fig3.tight_layout(rect=(0, 0.06, 1, 1))
    save_figure(_fig3, FIG_DIR / "fig3_noise_sensitivity")
    plt.close(_fig3)

    # Plot Figure 4: 3x5 cluster visualizations at noise = 0.10
    _fig4, _axes4 = plt.subplots(3, 5, figsize=(7.16, 4.2))
    _pal4 = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00"]
    for _row_i, _shape in enumerate(_shapes):
        _X_v, _y_v, _preds_v = _vis_cache[_shape]
        for _col_j, _alg in enumerate(_algos):
            _ax = _axes4[_row_i, _col_j]
            _yp = _preds_v[_alg]
            for _lbl in np.unique(_yp):
                _mask = _yp == _lbl
                _col = "#999999" if _lbl < 0 else _pal4[int(_lbl) % len(_pal4)]
                _ax.scatter(_X_v[_mask, 0], _X_v[_mask, 1], s=2.2, c=_col, alpha=0.8, linewidths=0)
            if _row_i == 0:
                _ax.set_title(_alg, fontsize=8.5)
            if _col_j == 0:
                _ax.set_ylabel(_shape_titles[_shape], fontsize=8.5)
            _ax.set_xticks([])
            _ax.set_yticks([])
            _ax.set_aspect("equal")
    _fig4.tight_layout(pad=0.35)
    save_figure(_fig4, FIG_DIR / "fig4_synthetic_clusters")
    plt.close(_fig4)

    # Log noise=0.10 synthetic summaries to W&B
    _syn_n01 = (
        synthetic_df[synthetic_df["noise"] == 0.10]
        .groupby(["shape", "algorithm"])[["F1", "ACC", "NMI", "ARI"]]
        .mean()
        .reset_index()
    )
    for _, _row in _syn_n01.iterrows():
        tracker.log_run(
            run_name=f"main_syn_{_row['shape']}_{_row['algorithm']}_n0.10",
            config={
                "experiment": "01_main_synthetic",
                "dataset": f"synthetic_{_row['shape']}",
                "noise": 0.10,
                "algorithm": _row["algorithm"],
                "d": 50,
                "k": 10,
                "seeds": "0..4",
            },
            metrics={
                "F1": float(_row["F1"]),
                "ACC": float(_row["ACC"]),
                "NMI": float(_row["NMI"]),
                "ARI": float(_row["ARI"]),
            },
            group="01_main_experiments",
            tags=["synthetic", _row["shape"], _row["algorithm"]],
        )

    mo.vstack([mo.md("### Tổng hợp kết quả trung bình trên dữ liệu tổng hợp tại `noise = 0.10` (5 seeds)"), _syn_n01.round(4)])
    return (synthetic_df,)


@app.cell
def _(mo):
    mo.md(r"""
    ## Phần 1C — Độ nhạy Tham số ($\epsilon$, $k$, $d$) (Hình 5)

    Khảo sát độ nhạy của `SpectACl` theo bán kính $\epsilon \in [0.1, 1.0]$, của `SpectACl(N)` theo số láng giềng $k \in [5, 100]$, và của cả hai phiên bản theo số chiều nhúng $d \in [5, 150]$ tại `noise = 0.10` (trung bình trên 3 seeds). Đồng thời kiểm tra phổ trị riêng đuôi của `SpectACl(N)` trên *two circles*.
    """)


@app.cell
def _(
    FIG_DIR,
    SpectACl,
    clustering_f_measure,
    generate_synthetic_dataset,
    mo,
    np,
    pd,
    plt,
    save_figure,
):
    _shapes = ["moons", "circles", "blobs"]
    _shape_colors = {"moons": "#CC79A7", "circles": "#0072B2", "blobs": "#009E73"}
    _shape_markers = {"moons": "o", "circles": "s", "blobs": "^"}
    _seeds_p = [0, 1, 2]

    _eps_grid = [0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.80, 0.95]
    _k_grid = [5, 10, 20, 40, 60, 80, 100]
    _d_grid = [5, 10, 25, 50, 75, 100, 125, 150]

    _param_rows = []
    for _shape in _shapes:
        _datasets = [
            generate_synthetic_dataset(_shape, n_samples=1500, noise=0.10, random_state=_s)
            for _s in _seeds_p
        ]
        # 1. Sweep eps for SpectACl
        for _eps in _eps_grid:
            _scores = [
                clustering_f_measure(
                    _d.y,
                    SpectACl(n_clusters=_d.n_clusters, d=50, normalize=False, eps=_eps, random_state=_s).fit_predict(_d.X),
                )
                for _s, _d in zip(_seeds_p, _datasets)
            ]
            _param_rows.append(
                {"sweep": "eps", "model": "SpectACl", "shape": _shape, "value": _eps, "mean": float(np.mean(_scores)), "std": float(np.std(_scores))}
            )
        # 2. Sweep k for SpectACl(N)
        for _k in _k_grid:
            _scores = [
                clustering_f_measure(
                    _d.y,
                    SpectACl(n_clusters=_d.n_clusters, d=50, normalize=True, n_neighbors=_k, random_state=_s).fit_predict(_d.X),
                )
                for _s, _d in zip(_seeds_p, _datasets)
            ]
            _param_rows.append(
                {"sweep": "k", "model": "SpectACl(N)", "shape": _shape, "value": _k, "mean": float(np.mean(_scores)), "std": float(np.std(_scores))}
            )
        # 3. Sweep d for SpectACl and SpectACl(N) (compute eigendecomposition once at max(d_grid) and slice)
        for _norm, _mname in [(False, "SpectACl"), (True, "SpectACl(N)")]:
            _fitted_max = [
                SpectACl(n_clusters=_d.n_clusters, d=max(_d_grid), normalize=_norm, random_state=_s).fit(_d.X)
                for _s, _d in zip(_seeds_p, _datasets)
            ]
            from sklearn.cluster import KMeans as _KM

            for _dval in _d_grid:
                _scores = []
                for _s, _d, _fm in zip(_seeds_p, _datasets, _fitted_max):
                    assert _fm.eigenvalues_ is not None and _fm.eigenvectors_ is not None
                    _U_sub = np.abs(_fm.eigenvectors_[:, :_dval]) * np.sqrt(np.abs(_fm.eigenvalues_[:_dval]))[np.newaxis, :]
                    _yp_sub = _KM(n_clusters=_d.n_clusters, n_init=10, random_state=_s).fit_predict(_U_sub)
                    _scores.append(clustering_f_measure(_d.y, _yp_sub))
                _param_rows.append(
                    {"sweep": "d", "model": _mname, "shape": _shape, "value": _dval, "mean": float(np.mean(_scores)), "std": float(np.std(_scores))}
                )

    param_sens_df = pd.DataFrame(_param_rows)

    # Check trailing eigenvalues of normalized SpectACl on Two Circles
    _ds_c0 = generate_synthetic_dataset("circles", n_samples=1500, noise=0.10, random_state=0)
    _spn_c0 = SpectACl(n_clusters=2, d=50, normalize=True, random_state=0).fit(_ds_c0.X)
    assert _spn_c0.eigenvalues_ is not None
    trailing_norm_eigs = {
        "lambda_1": float(_spn_c0.eigenvalues_[0]),
        "lambda_31": float(_spn_c0.eigenvalues_[30]),
        "lambda_50": float(_spn_c0.eigenvalues_[49]),
        "range_last_20": [float(np.min(_spn_c0.eigenvalues_[30:])), float(np.max(_spn_c0.eigenvalues_[30:]))],
    }

    # Plot Figure 5 (2x2 grid)
    _fig5, _axes5 = plt.subplots(2, 2, figsize=(7.16, 4.4), sharey=True)
    _plot_specs = [
        (_axes5[0, 0], "eps", "SpectACl", r"Bán kính $\epsilon$ (SpectACl)"),
        (_axes5[0, 1], "k", "SpectACl(N)", r"Số láng giềng $k$ (SpectACl(N))"),
        (_axes5[1, 0], "d", "SpectACl", r"Số chiều nhúng $d$ (SpectACl)"),
        (_axes5[1, 1], "d", "SpectACl(N)", r"Số chiều nhúng $d$ (SpectACl(N))"),
    ]
    for _ax, _sw, _mn, _xlabel in _plot_specs:
        _sub = param_sens_df[(param_sens_df["sweep"] == _sw) & (param_sens_df["model"] == _mn)]
        for _shape in _shapes:
            _s = _sub[_sub["shape"] == _shape]
            _ax.errorbar(
                _s["value"],
                _s["mean"],
                yerr=_s["std"],
                label=_shape,
                color=_shape_colors[_shape],
                marker=_shape_markers[_shape],
                capsize=2.5,
            )
        _ax.set_xlabel(_xlabel)
        _ax.set_ylim(-0.02, 1.06)
    _axes5[0, 0].set_ylabel("F-measure (Macro)")
    _axes5[1, 0].set_ylabel("F-measure (Macro)")
    _h5, _l5 = _axes5[0, 0].get_legend_handles_labels()
    _fig5.legend(_h5, _l5, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02), frameon=True)
    _fig5.tight_layout(rect=(0, 0.05, 1, 1))
    save_figure(_fig5, FIG_DIR / "fig5_parameter_sensitivity")
    plt.close(_fig5)

    _lo, _hi = trailing_norm_eigs["range_last_20"]
    _agree = _lo >= 0.40 - 1e-9 and _hi <= 0.54 + 1e-9
    mo.md(
        f"""**Kiểm tra một khẳng định của bài báo.** Mục 4.1 viết rằng với `SpectACl(N)` trên Two Circles, 19 trong 50 vector riêng đầu có trị riêng trong `[0.40, 0.54]`.
        Số đo của chúng tôi (cùng $m = 1500$, `noise = 0.1`, $k = 10$): $\\lambda_1 = {trailing_norm_eigs['lambda_1']:.3f}$, $\\lambda_{{31}} = {trailing_norm_eigs['lambda_31']:.3f}$, $\\lambda_{{50}} = {trailing_norm_eigs['lambda_50']:.3f}$; 20 trị riêng cuối nằm trong **[{_lo:.3f}, {_hi:.3f}]**.
        {"Kết quả khớp với bài báo." if _agree else "Kết quả **không khớp** với bài báo: phổ của đồ thị 10-NN chuẩn hóa trên 1500 điểm giảm rất chậm, nên 50 trị riêng lớn nhất đều gần 1. Khoảng `[0.40, 0.54]` chỉ có thể xuất hiện với đồ thị thưa hơn nhiều hoặc một cách chuẩn hóa khác mà bài báo không mô tả; chúng tôi giữ nguyên số đo và không dùng khẳng định này làm luận cứ."}"""
    )
    return (trailing_norm_eigs,)


@app.cell
def _(mo):
    mo.md(r"""
    ## Phần 1D — Thực nghiệm trên Dữ liệu Thực tế (Bảng 1, Bảng 2 & Hình 6)

    Đánh giá 5 thuật toán trên 4 bộ dữ liệu thực tế (`Pulsar`, `Sloan`, `MNIST` [đủ 60k ảnh], `SNAP Email-EU-core`), đối chiếu NMI với Bảng 2 của bài báo, tính độ lệch tương đối và tái hiện Hình 6 (phong cách chữ viết tay trên MNIST).

    Tiền xử lý: `Pulsar` và `Sloan` được chuẩn hóa `StandardScaler` (bài báo không nói rõ; phần chẩn đoán bên dưới thử cả dữ liệu thô và `MinMaxScaler`), MNIST chia pixel cho 255, SNAP là đồ thị vô hướng nhị phân. Không dùng UMAP hay thư viện tiền xử lý ngoài danh sách cho phép.
    Các baseline: DBSCAN dùng cùng $\epsilon$ với SpectACl và `minPts = 10`; SC là `sklearn.cluster.SpectralClustering` trên đồ thị 10-NN; RSC là bản tự cài đặt theo mô tả thuật toán của Bojchevski et al. (KDD 2017) với tham số mặc định của tác giả RSC, đúng như bài báo ghi "default values".
    """)


@app.cell
def _(
    DBSCAN,
    FIG_DIR,
    RES_DIR,
    RobustSpectralClustering,
    SEED,
    SpectACl,
    SpectralClustering,
    available_ram_gb,
    build_knn_graph,
    compute_relative_deviation,
    epsilon_for_target_density,
    estimate_epsilon,
    evaluate_clustering,
    fig1_summary,
    load_mnist,
    load_pulsar,
    load_sloan,
    load_snap_email_eu,
    mo,
    np,
    obs1_df,
    pd,
    plt,
    save_figure,
    save_results_json,
    synthetic_df,
    time,
    tracker,
    trailing_norm_eigs,
):
    PAPER_TABLE2_NMI = {
        ("Pulsar", "SpectACl"): 0.151,
        ("Pulsar", "SpectACl(N)"): 0.005,
        ("Pulsar", "DBSCAN"): 0.001,
        ("Pulsar", "SC"): 0.025,
        ("Pulsar", "RSC"): 0.026,
        ("Sloan", "SpectACl"): 0.224,
        ("Sloan", "SpectACl(N)"): 0.071,
        ("Sloan", "DBSCAN"): 0.320,
        ("Sloan", "SC"): 0.098,
        ("Sloan", "RSC"): 0.027,
        # Paper values for MNIST are for the full 60k training set (Table 1).
        ("MNIST", "SpectACl"): 0.339,
        ("MNIST", "SpectACl(N)"): 0.756,
        ("MNIST", "DBSCAN"): 0.005,
        ("MNIST", "SC"): 0.753,
        ("MNIST", "RSC"): 0.740,
        ("SNAP", "SpectACl"): 0.232,
        ("SNAP", "SpectACl(N)"): 0.104,
        ("SNAP", "SC"): 0.240,
    }

    # The paper's text (Sec. 4.2) also gives two F-measures on Sloan.
    PAPER_SLOAN_F = {("Sloan", "SpectACl"): 0.52, ("Sloan", "DBSCAN"): 0.09}

    PAPER_TABLE1_MU = {"Pulsar": (0.11, 0.08), "Sloan": (0.09, 0.07), "MNIST": (0.05, 0.06), "SNAP": (0.05, 0.06)}

    # Paper setting (Table 1): all 60 000 MNIST training images.
    MNIST_N = 60000
    print(f"Available RAM before the real-data runs: {available_ram_gb():.2f} GB")

    _real_datasets = [
        load_pulsar(),
        load_sloan(),
        load_mnist(n_samples=MNIST_N, random_state=SEED),
        load_snap_email_eu(),
    ]

    _real_rows = []
    _ds_stats = []
    _mnist_sp_labels = None
    _mnist_X = None
    _mnist_y = None

    for _ds in _real_datasets:
        _is_graph = _ds.X is None
        _m = _ds.W.shape[0] if _is_graph else _ds.X.shape[0]
        _n = None if _is_graph else _ds.X.shape[1]
        _r = _ds.n_clusters

        # 1. SpectACl (unnormalized)
        _t0 = time.perf_counter()
        if _is_graph:
            _sp = SpectACl(n_clusters=_r, d=50, normalize=False, affinity="precomputed", random_state=SEED)
            _yp_sp = _sp.fit_predict(_ds.W)
            _deg_ratio = np.asarray(_ds.W.sum(axis=1)).ravel() / _m
        else:
            _sp = SpectACl(n_clusters=_r, d=50, normalize=False, affinity="epsilon", random_state=SEED)
            _yp_sp = _sp.fit_predict(_ds.X)
            assert _sp.adjacency_ is not None
            _deg_ratio = np.asarray(_sp.adjacency_.sum(axis=1)).ravel() / _m
        _t_sp = time.perf_counter() - _t0

        _ds_stats.append(
            {
                "Dataset": _ds.name,
                "m": _m,
                "n": "-" if _n is None else _n,
                "r": _r,
                "mu_mean": round(float(np.mean(_deg_ratio)), 4),
                "mu_std": round(float(np.std(_deg_ratio)), 4),
                "paper_mu": "{:.2f}±{:.2f}".format(*PAPER_TABLE1_MU[_ds.name.split(" ")[0]]),
                "eps": None if _sp.eps_ is None else round(float(_sp.eps_), 4),
                "metadata": _ds.metadata,
            }
        )

        if _ds.name.startswith("MNIST"):
            _mnist_sp_labels = _yp_sp
            _mnist_X = _ds.X
            _mnist_y = _ds.y

        # 2. SpectACl(N)
        _t0 = time.perf_counter()
        if _is_graph:
            _spn = SpectACl(n_clusters=_r, d=50, normalize=True, affinity="precomputed", random_state=SEED)
            _yp_spn = _spn.fit_predict(_ds.W)
        else:
            _spn = SpectACl(n_clusters=_r, d=50, normalize=True, affinity="knn", n_neighbors=10, random_state=SEED)
            _yp_spn = _spn.fit_predict(_ds.X)
        _t_spn = time.perf_counter() - _t0

        # 3. Spectral Clustering (SC)
        _t0 = time.perf_counter()
        if _is_graph:
            _W_sc = _ds.W
        else:
            _W_sc = build_knn_graph(_ds.X, n_neighbors=10, symmetrize="average")
        # ARPACK's shift-invert mode factorises the 60k x 60k Laplacian (> 3 GB of RAM
        # and > 20 min here), so the large MNIST graph uses LOBPCG for the same
        # eigenproblem. Both solvers give the same NMI on Sloan (0.2249).
        _yp_sc = SpectralClustering(
            n_clusters=_r,
            affinity="precomputed",
            random_state=SEED,
            n_init=10,
            eigen_solver="lobpcg" if _m > 20000 else "arpack",
        ).fit_predict(_W_sc)
        _t_sc = time.perf_counter() - _t0

        _algo_outputs = [
            ("SpectACl", _yp_sp, _t_sp, _sp.adjacency_),
            ("SpectACl(N)", _yp_spn, _t_spn, _spn.adjacency_),
            ("SC", _yp_sc, _t_sc, _W_sc),
        ]

        if not _is_graph:
            # 4. DBSCAN (same eps as SpectACl, minPts=10)
            _t0 = time.perf_counter()
            _eps_db = _sp.eps_ if _sp.eps_ is not None else estimate_epsilon(_ds.X, min_neighbors=10)
            _yp_db = DBSCAN(eps=_eps_db, min_samples=10, n_jobs=-1).fit_predict(_ds.X)
            _t_db = time.perf_counter() - _t0
            _algo_outputs.append(("DBSCAN", _yp_db, _t_db, _sp.adjacency_))

            # 5. RSC
            _t0 = time.perf_counter()
            _yp_rsc = RobustSpectralClustering(n_clusters=_r, random_state=SEED).fit_predict(_ds.X)
            _t_rsc = time.perf_counter() - _t0
            _algo_outputs.append(("RSC", _yp_rsc, _t_rsc, _W_sc))

        for _alg, _yp, _runtime, _W_eval in _algo_outputs:
            _metrics = evaluate_clustering(
                _ds.y,
                _yp,
                X=_ds.X,
                W=_W_eval,
                silhouette_sample_size=3000,
                random_state=SEED,
            )
            _paper_nmi = PAPER_TABLE2_NMI.get((_ds.name.split(" ")[0], _alg), float("nan"))
            _rel_dev = compute_relative_deviation(_metrics["NMI"], _paper_nmi)
            _paper_f = PAPER_SLOAN_F.get((_ds.name.split(" ")[0], _alg), float("nan"))
            _rel_dev_f = compute_relative_deviation(_metrics["F1"], _paper_f)
            _row = {
                "Dataset": _ds.name,
                "Algorithm": _alg,
                "ACC": _metrics["ACC"],
                "F1": _metrics["F1"],
                "NMI": _metrics["NMI"],
                "NMI_geom": _metrics["NMI_geom"],
                "ARI": _metrics["ARI"],
                "AMI": _metrics["AMI"],
                "Paper_NMI": _paper_nmi,
                "Rel_Dev_Pct": _rel_dev,
                "Paper_F": _paper_f,
                "Rel_Dev_F_Pct": _rel_dev_f,
                "Silhouette": _metrics.get("Silhouette", float("nan")),
                "DBI": _metrics.get("DBI", float("nan")),
                "AvgDensity": _metrics.get("AvgDensity", float("nan")),
                "Runtime_s": _runtime,
            }
            _real_rows.append(_row)
            tracker.log_run(
                run_name=f"main_real_{_ds.name}_{_alg}",
                config={
                    "experiment": "01_main_real",
                    "dataset": _ds.name,
                    "algorithm": _alg,
                    "d": 50,
                    "k": 10,
                    "seed": SEED,
                },
                metrics={
                    "ACC": _metrics["ACC"],
                    "F1": _metrics["F1"],
                    "NMI": _metrics["NMI"],
                    "ARI": _metrics["ARI"],
                    "AMI": _metrics["AMI"],
                    "Paper_NMI": _paper_nmi,
                    "Rel_Dev_Pct": _rel_dev,
                    "Paper_F": _paper_f,
                    "Rel_Dev_F_Pct": _rel_dev_f,
                    "Runtime_s": _runtime,
                },
                group="01_main_experiments",
                tags=["real_world", _ds.name, _alg],
            )

    real_results_df = pd.DataFrame(_real_rows)
    ds_stats_df = pd.DataFrame(_ds_stats)

    # Plot Figure 6: Qualitative MNIST handwriting styles discovered by unnormalized SpectACl
    if _mnist_sp_labels is not None and _mnist_X is not None and _mnist_y is not None:
        # Pick 3 interesting clusters: one pure (high purity) and two mixed-digit style clusters
        _cluster_purities = []
        for _c in np.unique(_mnist_sp_labels):
            _idx_c = np.flatnonzero(_mnist_sp_labels == _c)
            if len(_idx_c) >= 20:
                _counts = np.bincount(_mnist_y[_idx_c])
                _purity = float(np.max(_counts) / len(_idx_c))
                _cluster_purities.append((_c, _purity, len(_idx_c)))
        _cluster_purities.sort(key=lambda x: x[1])
        # Select two mixed-style clusters (lowest/mid purity) and one pure cluster (highest purity)
        _chosen_clusters = [
            _cluster_purities[-1][0],
            _cluster_purities[len(_cluster_purities) // 2][0],
            _cluster_purities[0][0],
        ]
        _fig6, _axes6 = plt.subplots(3, 6, figsize=(4.2, 2.2))
        _rng6 = np.random.default_rng(SEED)
        for _r_i, _c in enumerate(_chosen_clusters):
            _idx_c = np.flatnonzero(_mnist_sp_labels == _c)
            _sample_idx = _rng6.choice(_idx_c, size=min(6, len(_idx_c)), replace=False)
            for _c_j, _pt in enumerate(_sample_idx):
                _ax = _axes6[_r_i, _c_j]
                _ax.imshow(_mnist_X[_pt].reshape(28, 28), cmap="gray_r")
                _ax.set_xticks([])
                _ax.set_yticks([])
                if _c_j == 0:
                    _ax.set_ylabel(rf"$Y_{{\cdot,{_c}}}$", fontsize=8.5)
        _fig6.tight_layout(pad=0.2)
        save_figure(_fig6, FIG_DIR / "fig6_mnist_styles")
        plt.close(_fig6)

    # ------------------------------------------------------------------
    # Discrepancy diagnostics.
    # (D1) "mu fingerprint": Table 1 of the paper gives mu = mean_j |N_eps(j)| / m.
    #      We compare it with the mu of our graphs under three preprocessings.
    # (D2) density-matched epsilon: radius whose graph has the paper's mu.
    # (D3) LM vs LA eigenvalue selection.
    # ------------------------------------------------------------------
    def _nmi(_y, _p):
        return round(float(evaluate_clustering(_y, _p)["NMI"]), 4)

    _disc_rows = []
    for _dname, _loader in [("Pulsar", load_pulsar), ("Sloan", load_sloan)]:
        _pmu = PAPER_TABLE1_MU[_dname][0]
        for _sc in ["none", "standard", "minmax"]:
            _ds_d = _loader(scale=_sc)
            _X_d, _y_d, _r_d = _ds_d.X, _ds_d.y, _ds_d.n_clusters
            # epsilon-independent baselines on the same preprocessing
            _nmi_spn = _nmi(_y_d, SpectACl(n_clusters=_r_d, d=50, normalize=True, random_state=SEED).fit_predict(_X_d))
            _nmi_sc = _nmi(
                _y_d,
                SpectralClustering(n_clusters=_r_d, affinity="precomputed", random_state=SEED, n_init=10).fit_predict(
                    build_knn_graph(_X_d, n_neighbors=10)
                ),
            )
            for _rule in ["heuristic", "mu-matched"]:
                _eps_d = (
                    estimate_epsilon(_X_d)
                    if _rule == "heuristic"
                    else epsilon_for_target_density(_X_d, target_mu=_pmu, random_state=SEED)
                )
                _m_lm = SpectACl(n_clusters=_r_d, d=50, eps=_eps_d, eig_which="LM", random_state=SEED).fit(_X_d)
                _mu_d = np.asarray(_m_lm.adjacency_.sum(axis=1)).ravel() / len(_X_d)
                _row_d = {
                    "Dataset": _dname,
                    "Scale": _sc,
                    "eps_rule": _rule,
                    "eps": round(float(_eps_d), 4),
                    "mu": f"{_mu_d.mean():.3f}±{_mu_d.std():.3f}",
                    "paper_mu": "{:.2f}±{:.2f}".format(*PAPER_TABLE1_MU[_dname]),
                    "SpectACl_LM": _nmi(_y_d, _m_lm.labels_),
                    "SpectACl_LA": (
                        _nmi(_y_d, SpectACl(n_clusters=_r_d, d=50, eps=_eps_d, eig_which="LA", random_state=SEED).fit_predict(_X_d))
                        if _rule == "heuristic"
                        else float("nan")
                    ),
                    "DBSCAN": _nmi(_y_d, DBSCAN(eps=_eps_d, min_samples=10, n_jobs=-1).fit_predict(_X_d)),
                    "SpectACl(N)": _nmi_spn,
                    "SC": _nmi_sc,
                }
                del _m_lm
                _disc_rows.append(_row_d)
    _disc_rows.append(
        {"Dataset": "Pulsar", "Scale": "paper", "eps_rule": "Table 2", "SpectACl_LM": 0.151, "DBSCAN": 0.001, "SpectACl(N)": 0.005, "SC": 0.025}
    )
    _disc_rows.append(
        {"Dataset": "Sloan", "Scale": "paper", "eps_rule": "Table 2", "SpectACl_LM": 0.224, "DBSCAN": 0.320, "SpectACl(N)": 0.071, "SC": 0.098}
    )
    discrepancy_df = pd.DataFrame(_disc_rows)

    # (D4) SNAP: graph construction variants and chance level.
    _snap_rows = []
    for _w in ["binary", "count"]:
        for _sl in [False, True]:
            _g = load_snap_email_eu(weighting=_w, self_loops=_sl)
            _wdeg = np.asarray(_g.W.sum(axis=1)).ravel() / _g.W.shape[0]
            _row_s = {
                "W": "max(A,A^T)" if _w == "binary" else "A+A^T",
                "self_loops": _sl,
                "mu (weighted)": f"{_wdeg.mean():.4f}±{_wdeg.std():.4f}",
            }
            for _alg_name, _est in [
                ("SpectACl", SpectACl(n_clusters=_g.n_clusters, d=50, affinity="precomputed", random_state=SEED)),
                ("SpectACl(N)", SpectACl(n_clusters=_g.n_clusters, d=50, normalize=True, affinity="precomputed", random_state=SEED)),
                ("SC", SpectralClustering(n_clusters=_g.n_clusters, affinity="precomputed", random_state=SEED, n_init=10)),
            ]:
                _ev_s = evaluate_clustering(_g.y, _est.fit_predict(_g.W))
                _row_s[f"{_alg_name} NMI"] = round(_ev_s["NMI"], 4)
                _row_s[f"{_alg_name} AMI"] = round(_ev_s["AMI"], 4)
            _snap_rows.append(_row_s)
    _g = load_snap_email_eu()
    _rng_chance = np.random.default_rng(SEED)
    _chance = [
        evaluate_clustering(_g.y, _rng_chance.integers(0, _g.n_clusters, len(_g.y)))["NMI"] for _ in range(20)
    ]
    _snap_rows.append(
        {"W": "random 42-cluster partition (20 draws)", "SpectACl NMI": round(float(np.mean(_chance)), 4), "SpectACl AMI": 0.0}
    )
    _snap_rows.append({"W": "paper (Table 2)", "mu (weighted)": "0.05±0.06", "SpectACl NMI": 0.232, "SpectACl(N) NMI": 0.104, "SC NMI": 0.240})
    snap_variants_df = pd.DataFrame(_snap_rows)

    # Log the deviation diagnostics to W&B too, so every number in the report's
    # deviation tables can be traced to a run.
    for _row_d in _disc_rows:
        if _row_d["Scale"] == "paper":
            continue
        tracker.log_run(
            run_name=f"disc_{_row_d['Dataset']}_{_row_d['Scale']}_{_row_d['eps_rule']}",
            config={
                "experiment": "01_discrepancy",
                "dataset": _row_d["Dataset"],
                "scaling": _row_d["Scale"],
                "eps_rule": _row_d["eps_rule"],
                "eps": _row_d["eps"],
                "mu": _row_d["mu"],
                "d": 50,
                "seed": SEED,
            },
            metrics={
                _k: float(_row_d[_k])
                for _k in ["SpectACl_LM", "SpectACl_LA", "DBSCAN", "SpectACl(N)", "SC"]
                if _row_d.get(_k) is not None and not np.isnan(_row_d[_k])
            },
            group="01_main_experiments",
            tags=["discrepancy", _row_d["Dataset"]],
        )
    for _row_s in _snap_rows[:4]:
        tracker.log_run(
            run_name=f"snap_W={_row_s['W']}_selfloops={_row_s['self_loops']}",
            config={"experiment": "01_snap_variants", "W": _row_s["W"], "self_loops": _row_s["self_loops"], "d": 50, "seed": SEED},
            metrics={_k: float(_v) for _k, _v in _row_s.items() if _k.endswith(("NMI", "AMI"))},
            group="01_main_experiments",
            tags=["discrepancy", "SNAP"],
        )

    # Save full experiment bundle for Report.pdf
    save_results_json(
        {
            "fig1_summary": fig1_summary,
            "obs1_verification": obs1_df.to_dict(orient="records"),
            "synthetic_summary_noise010": (
                synthetic_df[synthetic_df["noise"] == 0.10]
                .groupby(["shape", "algorithm"])[["F1", "ACC", "NMI", "ARI"]]
                .agg(["mean", "std"])
                .to_dict()
            ),
            "synthetic_noise_curves": (
                synthetic_df.groupby(["shape", "algorithm", "noise"])["F1"]
                .agg(["mean", "std"])
                .reset_index()
                .to_dict(orient="records")
            ),
            "trailing_norm_eigs": trailing_norm_eigs,
            "dataset_stats": _ds_stats,
            "real_world_results": real_results_df.to_dict(orient="records"),
            "discrepancy_diagnostics": discrepancy_df.to_dict(orient="records"),
            "snap_variants": snap_variants_df.to_dict(orient="records"),
            "mnist_n": MNIST_N,
        },
        RES_DIR / "01_main_experiments.json",
    )

    mo.vstack(
        [
            mo.md("### Bảng 1: Đặc trưng các bộ dữ liệu thực tế"),
            ds_stats_df.drop(columns=["metadata"]),
            mo.md("### Bảng 2: So sánh kết quả tái hiện với bài báo gốc và độ lệch tương đối (NMI, `average_method='arithmetic'`)"),
            real_results_df[
                ["Dataset", "Algorithm", "ACC", "F1", "NMI", "Paper_NMI", "Rel_Dev_Pct", "ARI", "AMI", "Runtime_s"]
            ].round(4),
            mo.md(
                r"""### Chẩn đoán sai lệch trên Pulsar và Sloan
                Mỗi dòng: một cách tiền xử lý (`none` = dữ liệu thô) và một quy tắc chọn $\epsilon$: `heuristic` (90% điểm có ≥ 10 láng giềng, như bài báo mô tả) hoặc `mu-matched` (bán kính để đồ thị có đúng $\mu$ của Bảng 1). Cột `mu` so sánh với `paper_mu`; các cột còn lại là NMI. Dòng `paper` là Bảng 2 của bài báo."""
            ),
            discrepancy_df,
            mo.md(
                r"""### Chẩn đoán sai lệch trên SNAP
                Bốn cách dựng ma trận kề từ danh sách cạnh có hướng $A$. Chỉ $W = A + A^\top$ (giữ khuyên) cho $\mu = 0.0506$, khớp $0.05 \pm 0.06$ của Bảng 1. Dòng "random" là NMI của phân hoạch ngẫu nhiên 42 cụm: với $r = 42$, NMI ngẫu nhiên đã ≈ 0.20 nên AMI mới phản ánh chất lượng thật."""
            ),
            snap_variants_df,
        ]
    )


if __name__ == "__main__":
    app.run()
