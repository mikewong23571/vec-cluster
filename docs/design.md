# vec-cluster：通用向量嗅探与聚类 CLI（Typer + Rich + uv）

这份文档包含：

- 工具定位与脚本契约（输入/输出/默认行为/约束）
- 安装与依赖（uv + pyproject.toml）
- 使用示例（inspect / auto / hac / kmeans / dbscan）
- **完整脚本源码**（Typer + Rich，按最佳实践组织）

> 设计目标：面向轻量用户。
> - `inspect` 先嗅探数据给 insights 与可复制命令建议
> - `auto` 默认按建议直接聚类
> - `hac/kmeans/dbscan` 专家模式可精确控制

---

## 1. 脚本契约（Contract）

### 1.1 输入格式

支持：

- `*.csv`
- `*.parquet`
- `*.jsonl`（每行一个 JSON 对象）

**必须包含 ID 列**（默认列名 `id`，可用 `--id-col` 指定）。

除 ID 列外，其余列都被视为特征列（features），需满足：

- 可转换为数值（float）。
- 若存在不可解析值：
  - 默认 **非严格模式**：不可解析 → 记为缺失 → 用 `0.0` 填充，并在 `inspect` 报告中提示。
  - 严格模式 `--strict`：遇到不可解析值直接报错。

**缺失值处理**：默认填 `0.0`。

**ID 唯一性**：
- 默认会检查 ID 是否唯一；不唯一会报错并展示重复示例。

### 1.2 预处理（Preprocess）

默认：
- 对所有特征列使用 `StandardScaler` 标准化（`mean=0, std=1`）。
  - 这样可避免 `file_count` 这类大尺度列碾压比例特征。
- 可用 `--no-scale` 关闭标准化。

可选：
- `--drop-allzero`：丢弃全 0 列
- `--drop-constant`：丢弃近似常量列（标准差 < `--constant-threshold`）

### 1.3 距离与聚类方法

默认距离：
- cosine（余弦）

支持方法：

- HAC（层次聚类）：`average linkage + cosine`
  - 需要提供 `--threshold` 或 `--k`（二选一）
- KMeans：需提供 `--k`
- DBSCAN：需提供 `--eps`、`--min-samples`
  - 输出中 `cluster=-1` 表示离群点（outlier）

### 1.4 输出格式

主输出：一张表，仅包含两列：

- `<id-col>`：ID
- `cluster`：簇编号（int；DBSCAN 中 `-1` 为离群）

输出格式由 `--out-format` 控制：

- `csv`（默认）
- `parquet`
- `jsonl`

可选输出：`--report-out` 生成聚类报告（JSON）：

- 每个 cluster 的 size
- 代表样本（medoid：簇内到其他点平均距离最小的 ID）
- Top 特征（该簇均值相对全局均值的差异 Top-N）

### 1.5 帮助信息（Help）要求

- `vec-cluster -h`：展示全局契约（输入/输出/默认行为/子命令概览）
- `vec-cluster inspect -h`：inspect 专属说明
- `vec-cluster hac -h`：HAC 专属说明（k/threshold 规则、阈值含义）
- `vec-cluster dbscan -h`：DBSCAN 专属说明（eps/min-samples、-1 语义）

---

## 2. 安装与依赖（uv 管理）

### 2.1 pyproject.toml

在项目根目录创建 `pyproject.toml`：

```toml
[project]
name = "vec-cluster"
version = "0.2.0"
description = "Inspect and cluster generic vector features for entities"
requires-python = ">=3.10"
dependencies = [
  "typer>=0.12.0",
  "rich>=13.7.0",
  "pandas>=2.0.0",
  "numpy>=1.24.0",
  "scikit-learn>=1.3.0",
  "pyarrow>=15.0.0",
]

[project.scripts]
vec-cluster = "vec_cluster.cli:app"

[tool.uv]
dev-dependencies = [
  "ruff>=0.6.0",
  "mypy>=1.7.0",
]
```

### 2.2 使用 uv 安装

```bash
uv venv
uv sync
```

运行：

```bash
uv run vec-cluster -h
```

---

## 3. 使用示例

假设你的特征文件是 `features.csv`，ID 列叫 `id`。

### 3.1 先嗅探（强烈推荐）

```bash
uv run vec-cluster inspect features.csv
```

会输出：
- 数据健康检查
- 距离分布分位数
- 建议的 HAC threshold（tight/medium/loose）
- 建议的 DBSCAN eps（可选）
- 可复制的命令建议

### 3.2 一键自动聚类

```bash
uv run vec-cluster auto features.csv
```

默认：
- 使用 HAC
- threshold 取 inspect 的 `medium`
- 输出 `clusters.csv`
- 输出 `report.json`

### 3.3 HAC（阈值切树）

```bash
uv run vec-cluster hac features.csv --threshold 0.35 --out clusters.csv
```

### 3.4 KMeans

```bash
uv run vec-cluster kmeans features.csv --k 12 --out clusters.csv
```

### 3.5 DBSCAN（自动找簇 + 离群）

```bash
uv run vec-cluster dbscan features.csv --eps 0.22 --min-samples 3 --out clusters.csv
```

---

## 4. 项目结构（推荐）

```
vec_cluster/
  __init__.py
  cli.py
```

---

## 5. 完整脚本源码（vec_cluster/cli.py）

> 说明：该脚本遵循最佳实践：
> - 子命令分离（inspect/auto/hac/kmeans/dbscan）
> - 统一的数据加载/校验/预处理
> - Rich 输出（表格 + 高亮错误）
> - 详尽 help/epilog（含契约、输出字段、方法约束、DBSCAN -1 语义）

```python
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import typer
from rich.console import Console
from rich.table import Table
from rich.text import Text
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.preprocessing import StandardScaler

# -----------------------------
# Global help / contract
# -----------------------------

APP_HELP = """Inspect and cluster generic vector features for entities.

Contract (Input)
- Supported formats: .csv, .parquet, .jsonl (one JSON object per line)
- Must include an ID column (default: 'id', configurable via --id-col)
- All other columns are treated as numeric features
  - default: non-numeric -> NaN -> filled with 0.0 (warned in inspect)
  - --strict: fail fast on any non-numeric value
- ID values must be unique (otherwise the tool will error)

Contract (Preprocess)
- Default: StandardScaler on all feature columns (recommended)
  - disable via --no-scale
- Optional cleanup:
  - --drop-allzero: drop all-zero columns
  - --drop-constant: drop near-constant columns (std < --constant-threshold)

Contract (Output)
- Primary output table columns:
  - <id-col>
  - cluster (int)
    - DBSCAN: cluster = -1 means outlier
- Output formats: csv (default), parquet, jsonl
- Optional: --report-out to write a JSON cluster report

Commands
- inspect: sniff data health, distance distribution, and suggest parameters
- auto: run a recommended default clustering (HAC + suggested threshold)
- hac: hierarchical clustering (average linkage, cosine distance)
- kmeans: k-means clustering
- dbscan: DBSCAN clustering (cosine distance)
"""

EPILOG = """Examples
  vec-cluster inspect features.csv
  vec-cluster auto features.csv
  vec-cluster hac features.csv --threshold 0.35
  vec-cluster kmeans features.csv --k 12
  vec-cluster dbscan features.csv --eps 0.22 --min-samples 3
"""

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help=APP_HELP,
    epilog=EPILOG,
)

console = Console()


# -----------------------------
# Data model
# -----------------------------

@dataclass(frozen=True)
class FeatureTable:
    df: pd.DataFrame
    id_col: str
    feature_cols: List[str]
    ids: List[str]
    X_raw: np.ndarray  # numeric features before scaling
    X: np.ndarray      # processed features (maybe scaled)


# -----------------------------
# IO helpers
# -----------------------------

def load_table(path: Path) -> pd.DataFrame:
    ext = path.suffix.lower()
    if ext == ".csv":
        return pd.read_csv(path)
    if ext == ".parquet":
        return pd.read_parquet(path)
    if ext == ".jsonl":
        rows: List[Dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rows.append(json.loads(line))
        return pd.DataFrame(rows)
    raise typer.BadParameter("Unsupported file type. Use .csv, .parquet, or .jsonl")


def write_table(df: pd.DataFrame, path: Path, out_format: str) -> None:
    out_format = out_format.lower()
    if out_format == "csv":
        df.to_csv(path, index=False, encoding="utf-8")
        return
    if out_format == "parquet":
        df.to_parquet(path, index=False)
        return
    if out_format == "jsonl":
        with path.open("w", encoding="utf-8") as f:
            for _, row in df.iterrows():
                f.write(json.dumps(row.to_dict(), ensure_ascii=False) + "\n")
        return
    raise typer.BadParameter("--out-format must be one of: csv, parquet, jsonl")


# -----------------------------
# Validation & preprocessing
# -----------------------------

def ensure_unique_ids(ids: List[str], *, max_examples: int = 10) -> None:
    s = pd.Series(ids)
    dup = s[s.duplicated(keep=False)]
    if not dup.empty:
        examples = dup.head(max_examples).tolist()
        msg = "Duplicate IDs detected (showing examples): " + ", ".join(map(str, examples))
        raise typer.BadParameter(msg)


def coerce_numeric_features(
    df: pd.DataFrame,
    feature_cols: List[str],
    *,
    strict: bool,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Return numeric feature df + a dict of non-numeric counts per column."""
    Xdf = df[feature_cols].copy()
    non_numeric_counts: Dict[str, int] = {}

    for c in feature_cols:
        if strict:
            try:
                Xdf[c] = pd.to_numeric(Xdf[c], errors="raise")
                non_numeric_counts[c] = 0
            except Exception as e:
                raise typer.BadParameter(f"Non-numeric values in column '{c}': {e}") from e
        else:
            before_na = Xdf[c].isna().sum()
            Xdf[c] = pd.to_numeric(Xdf[c], errors="coerce")
            after_na = Xdf[c].isna().sum()
            non_numeric_counts[c] = int(after_na - before_na)

    return Xdf, non_numeric_counts


def drop_allzero_columns(Xdf: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    dropped = [c for c in Xdf.columns if (Xdf[c] == 0).all()]
    if dropped:
        Xdf = Xdf.drop(columns=dropped)
    return Xdf, dropped


def drop_constant_columns(Xdf: pd.DataFrame, *, std_threshold: float) -> Tuple[pd.DataFrame, List[str]]:
    stds = Xdf.std(axis=0, ddof=0)
    dropped = stds[stds < std_threshold].index.tolist()
    if dropped:
        Xdf = Xdf.drop(columns=dropped)
    return Xdf, dropped


def prepare_feature_table(
    df: pd.DataFrame,
    *,
    id_col: str,
    strict: bool,
    scale: bool,
    drop_allzero: bool,
    drop_constant: bool,
    constant_threshold: float,
) -> Tuple[FeatureTable, Dict[str, Any]]:
    """Parse, validate, and preprocess features.

    Returns:
      - FeatureTable (with X_raw and processed X)
      - meta dict (warnings, dropped columns, etc.)
    """
    if id_col not in df.columns:
        raise typer.BadParameter(f"Missing ID column: {id_col}")

    ids = df[id_col].astype(str).tolist()
    ensure_unique_ids(ids)

    feature_cols = [c for c in df.columns if c != id_col]
    if not feature_cols:
        raise typer.BadParameter("No feature columns found (only ID column present).")

    Xdf, non_numeric_counts = coerce_numeric_features(df, feature_cols, strict=strict)

    # Fill NaNs with 0
    na_count_total = int(Xdf.isna().sum().sum())
    Xdf = Xdf.fillna(0.0)

    dropped_allzero: List[str] = []
    dropped_constant: List[str] = []

    if drop_allzero:
        Xdf, dropped_allzero = drop_allzero_columns(Xdf)

    if drop_constant:
        Xdf, dropped_constant = drop_constant_columns(Xdf, std_threshold=constant_threshold)

    if Xdf.shape[1] == 0:
        raise typer.BadParameter("All feature columns were dropped; check your input.")

    X_raw = Xdf.values.astype(float)
    X = X_raw

    if scale:
        scaler = StandardScaler()
        X = scaler.fit_transform(X_raw)

    ft = FeatureTable(
        df=df,
        id_col=id_col,
        feature_cols=Xdf.columns.tolist(),
        ids=ids,
        X_raw=X_raw,
        X=X,
    )

    meta: Dict[str, Any] = {
        "n_rows": int(df.shape[0]),
        "n_features_in": int(len(feature_cols)),
        "n_features_used": int(Xdf.shape[1]),
        "na_count_total": na_count_total,
        "non_numeric_counts": non_numeric_counts,
        "dropped_allzero": dropped_allzero,
        "dropped_constant": dropped_constant,
        "scaled": bool(scale),
    }
    return ft, meta


# -----------------------------
# Distance sniffing (cosine)
# -----------------------------

def cosine_distance_matrix(X: np.ndarray) -> np.ndarray:
    """Compute full pairwise cosine distance matrix for small N."""
    # Normalize rows
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    Xn = X / norms
    sim = Xn @ Xn.T
    # Numerical safety
    sim = np.clip(sim, -1.0, 1.0)
    dist = 1.0 - sim
    return dist


def upper_triangle_values(dist: np.ndarray) -> np.ndarray:
    n = dist.shape[0]
    triu = dist[np.triu_indices(n, k=1)]
    return triu


def percentile_dict(vals: np.ndarray, ps: Iterable[int]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for p in ps:
        out[f"p{p}"] = float(np.percentile(vals, p))
    return out


def suggest_hac_thresholds(dist_vals: np.ndarray) -> Dict[str, float]:
    # Heuristic: pick thresholds from distribution
    # tight: around p20
    # medium: around p35
    # loose: around p50
    return {
        "tight": float(np.percentile(dist_vals, 20)),
        "medium": float(np.percentile(dist_vals, 35)),
        "loose": float(np.percentile(dist_vals, 50)),
    }


# -----------------------------
# Clustering methods
# -----------------------------

def run_hac(X: np.ndarray, *, k: Optional[int], threshold: Optional[float]) -> np.ndarray:
    if k is None and threshold is None:
        raise typer.BadParameter("HAC requires either --k or --threshold")

    kwargs: Dict[str, Any] = {"linkage": "average"}
    try:
        kwargs["metric"] = "cosine"  # sklearn >= 1.2
    except Exception:
        kwargs["affinity"] = "cosine"  # older

    if k is not None:
        model = AgglomerativeClustering(n_clusters=k, **kwargs)
    else:
        model = AgglomerativeClustering(n_clusters=None, distance_threshold=threshold, **kwargs)

    return model.fit_predict(X)


def run_kmeans(X: np.ndarray, *, k: int, seed: int) -> np.ndarray:
    model = KMeans(n_clusters=k, n_init="auto", random_state=seed)
    return model.fit_predict(X)


def run_dbscan(X: np.ndarray, *, eps: float, min_samples: int) -> np.ndarray:
    model = DBSCAN(metric="cosine", eps=eps, min_samples=min_samples)
    return model.fit_predict(X)


# -----------------------------
# Reporting helpers
# -----------------------------

def compute_medoid_ids(ids: List[str], dist: np.ndarray, labels: np.ndarray) -> Dict[int, str]:
    """Return medoid ID per cluster (excluding DBSCAN outliers -1)."""
    medoids: Dict[int, str] = {}
    for c in sorted(set(labels.tolist())):
        if c == -1:
            continue
        idx = np.where(labels == c)[0]
        if len(idx) == 1:
            medoids[c] = ids[idx[0]]
            continue
        sub = dist[np.ix_(idx, idx)]
        # average distance to others
        avg = sub.mean(axis=1)
        medoids[c] = ids[idx[int(np.argmin(avg))]]
    return medoids


def top_feature_deltas(
    X: np.ndarray,
    labels: np.ndarray,
    feature_cols: List[str],
    *,
    top_n: int,
) -> Dict[int, List[Dict[str, float]]]:
    """Top-N features by (cluster_mean - global_mean) absolute magnitude."""
    deltas: Dict[int, List[Dict[str, float]]] = {}
    global_mean = X.mean(axis=0)

    for c in sorted(set(labels.tolist())):
        if c == -1:
            continue
        idx = np.where(labels == c)[0]
        cm = X[idx].mean(axis=0)
        d = cm - global_mean
        order = np.argsort(np.abs(d))[::-1][:top_n]
        deltas[c] = [
            {"feature": feature_cols[i], "delta": float(d[i]), "cluster_mean": float(cm[i]), "global_mean": float(global_mean[i])}
            for i in order
        ]

    return deltas


def build_report(
    ft: FeatureTable,
    labels: np.ndarray,
    *,
    dist: Optional[np.ndarray],
    top_n: int,
) -> Dict[str, Any]:
    ids = ft.ids
    clusters = sorted(set(labels.tolist()))

    medoids: Dict[int, str] = {}
    if dist is not None:
        medoids = compute_medoid_ids(ids, dist, labels)

    deltas = top_feature_deltas(ft.X, labels, ft.feature_cols, top_n=top_n)

    items: List[Dict[str, Any]] = []
    for c in clusters:
        idx = np.where(labels == c)[0]
        entry: Dict[str, Any] = {
            "cluster": int(c),
            "size": int(len(idx)),
        }
        if c == -1:
            entry["note"] = "DBSCAN outliers"
        else:
            if c in medoids:
                entry["medoid_id"] = medoids[c]
            entry["top_feature_deltas"] = deltas.get(c, [])
        items.append(entry)

    return {
        "n_items": int(len(ids)),
        "n_clusters": int(len([c for c in clusters if c != -1])),
        "has_outliers": bool(-1 in clusters),
        "clusters": items,
    }


def print_inspect_tables(meta: Dict[str, Any], dist_vals: np.ndarray) -> None:
    # Health
    t1 = Table(title="Data Health")
    t1.add_column("Metric")
    t1.add_column("Value", justify="right")

    t1.add_row("rows", str(meta["n_rows"]))
    t1.add_row("features (input)", str(meta["n_features_in"]))
    t1.add_row("features (used)", str(meta["n_features_used"]))
    t1.add_row("scaled", str(meta["scaled"]))
    t1.add_row("NaNs filled", str(meta["na_count_total"]))

    dropped = []
    if meta.get("dropped_allzero"):
        dropped.append(f"allzero={len(meta['dropped_allzero'])}")
    if meta.get("dropped_constant"):
        dropped.append(f"constant={len(meta['dropped_constant'])}")
    t1.add_row("dropped cols", ", ".join(dropped) if dropped else "0")

    console.print(t1)

    # Non-numeric summary
    nn = meta.get("non_numeric_counts", {})
    nn_total = sum(int(v) for v in nn.values())
    if nn_total > 0:
        tnn = Table(title="Non-numeric Values (coerced to 0.0)")
        tnn.add_column("Column")
        tnn.add_column("Count", justify="right")
        # show top 10
        items = sorted(nn.items(), key=lambda kv: kv[1], reverse=True)
        for c, cnt in items[:10]:
            if cnt > 0:
                tnn.add_row(str(c), str(cnt))
        console.print(tnn)

    # Distance stats
    stats = percentile_dict(dist_vals, [1, 5, 10, 25, 50, 75, 90, 95, 99])
    t2 = Table(title="Cosine Distance Distribution (upper triangle)")
    t2.add_column("Percentile")
    t2.add_column("Value", justify="right")
    for k in ["p1", "p5", "p10", "p25", "p50", "p75", "p90", "p95", "p99"]:
        t2.add_row(k, f"{stats[k]:.4f}")
    console.print(t2)


def print_suggestions(dist_vals: np.ndarray) -> Dict[str, float]:
    sugg = suggest_hac_thresholds(dist_vals)

    t = Table(title="Suggested HAC thresholds (cosine distance)")
    t.add_column("Mode")
    t.add_column("threshold", justify="right")
    t.add_column("Meaning")

    t.add_row("tight", f"{sugg['tight']:.4f}", "more clusters, stricter")
    t.add_row("medium", f"{sugg['medium']:.4f}", "balanced")
    t.add_row("loose", f"{sugg['loose']:.4f}", "fewer clusters, looser")

    console.print(t)

    console.print(
        Text(
            "Copy/paste: vec-cluster hac <file> --threshold "
            + f"{sugg['medium']:.4f}",
            style="bold green",
        )
    )
    return sugg


# -----------------------------
# Common options
# -----------------------------

def common_options_help() -> str:
    return """Common options

--id-col TEXT
  Name of the ID column. Default: id

--strict
  Fail fast on any non-numeric feature value.

--no-scale
  Disable StandardScaler. Not recommended when feature scales differ.

--drop-allzero
  Drop all-zero feature columns.

--drop-constant
  Drop near-constant columns (std < --constant-threshold).

--constant-threshold FLOAT
  Threshold for near-constant detection (default: 1e-12).

--out PATH
  Output path for clusters.

--out-format [csv|parquet|jsonl]
  Output format for clusters. Default: csv.

--report-out PATH
  Write a JSON report with per-cluster summary.

--report-top-n INT
  Number of top feature deltas per cluster in the report.
"""


# -----------------------------
# Commands
# -----------------------------

@app.command(help="Sniff data health, distance distribution, and suggest parameters.\n\n" + common_options_help())
def inspect(
    input: Path = typer.Argument(..., exists=True, readable=True, help="Input features file (.csv/.parquet/.jsonl)"),
    id_col: str = typer.Option("id", help="ID column name"),
    strict: bool = typer.Option(False, help="Fail on non-numeric feature values"),
    no_scale: bool = typer.Option(False, help="Disable StandardScaler"),
    drop_allzero: bool = typer.Option(True, help="Drop all-zero feature columns"),
    drop_constant: bool = typer.Option(False, help="Drop near-constant columns"),
    constant_threshold: float = typer.Option(1e-12, help="Std threshold for near-constant columns"),
    json_out: Optional[Path] = typer.Option(None, help="Write inspect report JSON to this path"),
):
    df = load_table(input)
    ft, meta = prepare_feature_table(
        df,
        id_col=id_col,
        strict=strict,
        scale=not no_scale,
        drop_allzero=drop_allzero,
        drop_constant=drop_constant,
        constant_threshold=constant_threshold,
    )

    dist = cosine_distance_matrix(ft.X)
    vals = upper_triangle_values(dist)

    print_inspect_tables(meta, vals)
    sugg = print_suggestions(vals)

    if json_out is not None:
        payload = {
            "meta": meta,
            "distance_percentiles": percentile_dict(vals, [1, 5, 10, 25, 50, 75, 90, 95, 99]),
            "hac_threshold_suggestions": sugg,
        }
        json_out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        console.print(f"Wrote {json_out}")


@app.command(help="Auto cluster using a recommended default (HAC + suggested medium threshold).\n\n" + common_options_help())
def auto(
    input: Path = typer.Argument(..., exists=True, readable=True, help="Input features file (.csv/.parquet/.jsonl)"),
    id_col: str = typer.Option("id", help="ID column name"),
    strict: bool = typer.Option(False, help="Fail on non-numeric feature values"),
    no_scale: bool = typer.Option(False, help="Disable StandardScaler"),
    drop_allzero: bool = typer.Option(True, help="Drop all-zero feature columns"),
    drop_constant: bool = typer.Option(False, help="Drop near-constant columns"),
    constant_threshold: float = typer.Option(1e-12, help="Std threshold for near-constant columns"),
    out: Path = typer.Option(Path("clusters.csv"), help="Output path"),
    out_format: str = typer.Option("csv", help="csv|parquet|jsonl"),
    report_out: Path = typer.Option(Path("report.json"), help="Cluster report output path (JSON)"),
    report_top_n: int = typer.Option(8, help="Top-N feature deltas per cluster"),
):
    df = load_table(input)
    ft, meta = prepare_feature_table(
        df,
        id_col=id_col,
        strict=strict,
        scale=not no_scale,
        drop_allzero=drop_allzero,
        drop_constant=drop_constant,
        constant_threshold=constant_threshold,
    )

    # Suggest threshold from distance distribution
    dist = cosine_distance_matrix(ft.X)
    vals = upper_triangle_values(dist)
    thresh = suggest_hac_thresholds(vals)["medium"]

    labels = run_hac(ft.X, k=None, threshold=thresh)

    out_df = pd.DataFrame({id_col: ft.ids, "cluster": labels.astype(int)})
    write_table(out_df, out, out_format)

    report = build_report(ft, labels, dist=dist, top_n=report_top_n)
    report_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    n_clusters = len([c for c in set(labels.tolist()) if c != -1])
    console.print(f"Wrote {out} ({n_clusters} clusters)")
    console.print(f"Wrote {report_out}")
    console.print(Text(f"Auto used HAC threshold={thresh:.4f}", style="bold green"))


@app.command(help="Hierarchical clustering (average linkage, cosine distance).\nRequires either --k or --threshold.\n\n" + common_options_help())
def hac(
    input: Path = typer.Argument(..., exists=True, readable=True, help="Input features file (.csv/.parquet/.jsonl)"),
    id_col: str = typer.Option("id", help="ID column name"),
    strict: bool = typer.Option(False, help="Fail on non-numeric feature values"),
    no_scale: bool = typer.Option(False, help="Disable StandardScaler"),
    drop_allzero: bool = typer.Option(True, help="Drop all-zero feature columns"),
    drop_constant: bool = typer.Option(False, help="Drop near-constant columns"),
    constant_threshold: float = typer.Option(1e-12, help="Std threshold for near-constant columns"),
    k: Optional[int] = typer.Option(None, help="Number of clusters"),
    threshold: Optional[float] = typer.Option(None, help="Distance threshold (cosine). Smaller => more clusters."),
    out: Path = typer.Option(Path("clusters.csv"), help="Output path"),
    out_format: str = typer.Option("csv", help="csv|parquet|jsonl"),
    report_out: Optional[Path] = typer.Option(None, help="Write cluster report JSON"),
    report_top_n: int = typer.Option(8, help="Top-N feature deltas per cluster"),
):
    df = load_table(input)
    ft, _ = prepare_feature_table(
        df,
        id_col=id_col,
        strict=strict,
        scale=not no_scale,
        drop_allzero=drop_allzero,
        drop_constant=drop_constant,
        constant_threshold=constant_threshold,
    )

    labels = run_hac(ft.X, k=k, threshold=threshold)

    out_df = pd.DataFrame({id_col: ft.ids, "cluster": labels.astype(int)})
    write_table(out_df, out, out_format)

    n_clusters = len([c for c in set(labels.tolist()) if c != -1])
    console.print(f"Wrote {out} ({n_clusters} clusters)")

    if report_out is not None:
        dist = cosine_distance_matrix(ft.X)
        report = build_report(ft, labels, dist=dist, top_n=report_top_n)
        report_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        console.print(f"Wrote {report_out}")


@app.command(help="KMeans clustering. Requires --k.\n\n" + common_options_help())
def kmeans(
    input: Path = typer.Argument(..., exists=True, readable=True, help="Input features file (.csv/.parquet/.jsonl)"),
    id_col: str = typer.Option("id", help="ID column name"),
    strict: bool = typer.Option(False, help="Fail on non-numeric feature values"),
    no_scale: bool = typer.Option(False, help="Disable StandardScaler"),
    drop_allzero: bool = typer.Option(True, help="Drop all-zero feature columns"),
    drop_constant: bool = typer.Option(False, help="Drop near-constant columns"),
    constant_threshold: float = typer.Option(1e-12, help="Std threshold for near-constant columns"),
    k: int = typer.Option(..., help="Number of clusters"),
    seed: int = typer.Option(42, help="Random seed"),
    out: Path = typer.Option(Path("clusters.csv"), help="Output path"),
    out_format: str = typer.Option("csv", help="csv|parquet|jsonl"),
    report_out: Optional[Path] = typer.Option(None, help="Write cluster report JSON"),
    report_top_n: int = typer.Option(8, help="Top-N feature deltas per cluster"),
):
    df = load_table(input)
    ft, _ = prepare_feature_table(
        df,
        id_col=id_col,
        strict=strict,
        scale=not no_scale,
        drop_allzero=drop_allzero,
        drop_constant=drop_constant,
        constant_threshold=constant_threshold,
    )

    labels = run_kmeans(ft.X, k=k, seed=seed)

    out_df = pd.DataFrame({id_col: ft.ids, "cluster": labels.astype(int)})
    write_table(out_df, out, out_format)

    n_clusters = len(set(labels.tolist()))
    console.print(f"Wrote {out} ({n_clusters} clusters)")

    if report_out is not None:
        dist = cosine_distance_matrix(ft.X)
        report = build_report(ft, labels, dist=dist, top_n=report_top_n)
        report_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        console.print(f"Wrote {report_out}")


@app.command(help="DBSCAN clustering (cosine distance).\nNote: cluster=-1 means outlier.\n\n" + common_options_help())
def dbscan(
    input: Path = typer.Argument(..., exists=True, readable=True, help="Input features file (.csv/.parquet/.jsonl)"),
    id_col: str = typer.Option("id", help="ID column name"),
    strict: bool = typer.Option(False, help="Fail on non-numeric feature values"),
    no_scale: bool = typer.Option(False, help="Disable StandardScaler"),
    drop_allzero: bool = typer.Option(True, help="Drop all-zero feature columns"),
    drop_constant: bool = typer.Option(False, help="Drop near-constant columns"),
    constant_threshold: float = typer.Option(1e-12, help="Std threshold for near-constant columns"),
    eps: float = typer.Option(0.25, help="Neighborhood radius (cosine distance). Smaller => stricter."),
    min_samples: int = typer.Option(3, help="Min samples to form a core point"),
    out: Path = typer.Option(Path("clusters.csv"), help="Output path"),
    out_format: str = typer.Option("csv", help="csv|parquet|jsonl"),
    report_out: Optional[Path] = typer.Option(None, help="Write cluster report JSON"),
    report_top_n: int = typer.Option(8, help="Top-N feature deltas per cluster"),
):
    df = load_table(input)
    ft, _ = prepare_feature_table(
        df,
        id_col=id_col,
        strict=strict,
        scale=not no_scale,
        drop_allzero=drop_allzero,
        drop_constant=drop_constant,
        constant_threshold=constant_threshold,
    )

    labels = run_dbscan(ft.X, eps=eps, min_samples=min_samples)

    out_df = pd.DataFrame({id_col: ft.ids, "cluster": labels.astype(int)})
    write_table(out_df, out, out_format)

    clusters = set(labels.tolist())
    n_clusters = len([c for c in clusters if c != -1])
    n_outliers = int(np.sum(labels == -1))
    console.print(f"Wrote {out} ({n_clusters} clusters; outliers={n_outliers})")

    if report_out is not None:
        dist = cosine_distance_matrix(ft.X)
        report = build_report(ft, labels, dist=dist, top_n=report_top_n)
        report_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        console.print(f"Wrote {report_out}")


if __name__ == "__main__":
    app()
```

---

## 6. 轻量用户优化点（工具默认做了什么）

- `inspect` 给出数据健康检查与参数建议（阈值/命令可复制）
- `auto` 免思考：直接用建议的 `medium threshold` 跑 HAC
- 默认开启标准化（避免尺度问题）
- 默认丢弃全 0 列（减少噪声与不必要维度）
- 默认输出聚类结果 + 报告（便于你给 cluster 命名为框架）

---

## 7. 常见问题

### Q1：为什么默认 cosine？
特征通常是占比/指纹/计数的混合；cosine 更关注“形状相似”，不容易被规模放大。

### Q2：DBSCAN 的 -1 是什么？
离群点（outlier），即不属于任何密度簇。

### Q3：159 个向量会不会慢？
不会。主要耗时在读写文件；距离矩阵计算对 159 规模也很轻。

---

如果你希望把 `inspect` 的建议进一步升级为：
- 估算不同 threshold 下的簇数量（快速试跑）
- 输出更完整的 markdown 报告
也可以在此基础上继续增强。

