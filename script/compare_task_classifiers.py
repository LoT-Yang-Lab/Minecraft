"""使用认知成本区间内稳定的结构标签，比较五组特征的监督分类效果。"""

import argparse
from collections import Counter
import copy
import csv
import hashlib
import json
import time
from importlib.metadata import version
from itertools import combinations
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from cognitivemap.task import DeliveryEnv
from cognitivemap.task.optimal import CLASSES, SEQUENCE_INDICES, TYPE_MASKS


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data/maps/rooms_center_001"
KINDS = CLASSES
GROUPS = {
    "aggregate3": "3维均值",
    "relations9": "9维分量",
    "aggregate3_player6": "3维均值＋6维起点",
    "relations9_player6": "9维分量＋6维起点",
    "full21": "21维全距离",
}


MODELS = {"logistic": "逻辑回归", "svm": "普通RBF-SVM", "mlp": "小型MLP"}
MLP_PARAMS = dict(hidden_layer_sizes=(64, 32), activation="relu", solver="adam", alpha=0.001,
                  batch_size=128, learning_rate_init=0.001, shuffle=True, early_stopping=False)


def build_features(frame, env):
    """九分量精确分解三个聚簇度；其余组补充起点及不匹配AB关系。"""
    points = ("player", "A1", "A2", "A3", "B1", "B2", "B3")
    cells = {tuple(cell): i for i, cell in enumerate(env.cells)}
    positions = {
        name: np.asarray([cells[int(row[f"{name}_row"]), int(row[f"{name}_col"])] for row in frame])
        for name in points
    }
    scale = env.distances.max()
    paired = [(f"A{i}", f"B{i}") for i in range(1, 4)]
    aa = list(combinations(points[1:4], 2))
    bb = list(combinations(points[4:7], 2))
    player = [("player", goal) for goal in points[1:]]
    unmatched = [(f"A{i}", f"B{j}") for i in range(1, 4) for j in range(1, 4) if i != j]
    pairs = paired + aa + bb + player + unmatched
    values = np.column_stack([
        (scale - env.distances[positions[a], positions[b]]) / (scale - 1) for a, b in pairs
    ])
    relations, start = values[:, :9], values[:, 9:15]
    aggregate = np.column_stack([relations[:, 3:6].mean(1), relations[:, 6:9].mean(1), relations[:, :3].mean(1)])
    names = [f"{a}_{b}" for a, b in pairs]
    features = {
        "aggregate3": aggregate,
        "relations9": relations,
        "aggregate3_player6": np.column_stack([aggregate, start]),
        "relations9_player6": values[:, :15],
        "full21": values,
    }
    columns = {
        "aggregate3": ["CA", "CB", "CP"],
        "relations9": names[:9],
        "aggregate3_player6": ["CA", "CB", "CP", *names[9:15]],
        "relations9_player6": names[:15],
        "full21": names,
    }
    return features, columns



def check_distance_features(values, columns, labels, scale, step_cost=0.1, cost_range=(0.0, 0.1)):
    """只复核全局最优结构的区间稳定性；不核验SR执行一致性或收益优势。"""
    points = ("player", "A1", "A2", "A3", "B1", "B2", "B3")
    distances = np.zeros((len(values), 7, 7), dtype=np.int64)
    restored = np.rint(scale - (scale - 1) * values).astype(np.int64)
    for i, name in enumerate(columns):
        a, b = (points.index(point) for point in name.split("_"))
        distances[:, a, b] = distances[:, b, a] = restored[:, i]
    routes = SEQUENCE_INDICES + 1
    moves = distances[:, 0, routes[:, 0]] + distances[:, routes[:, :-1], routes[:, 1:]].sum(axis=-1)
    steps = np.column_stack([moves[:, TYPE_MASKS[kind]].min(axis=1) + 6 for kind in KINDS])
    for cognitive_cost in cost_range:
        costs = step_cost * steps + cognitive_cost * np.asarray([3, 2, 6])
        best = np.isclose(costs, costs.min(axis=1, keepdims=True), rtol=0, atol=1e-10)
        np.testing.assert_array_equal(best.sum(axis=1), np.ones(len(values), dtype=int))
        np.testing.assert_array_equal(best.argmax(axis=1), labels)
    return {"tasks": len(values), "mismatches": 0, "interval_stable_classes": len(values),
            "step_cost": step_cost, "cost_range": list(cost_range)}


def fit_mlp(x, labels, seed, max_epochs=500, patience=40):
    """只用训练样本更新；用外部验证准确率及交叉熵选择检查点。"""
    model = MLPClassifier(random_state=seed, **MLP_PARAMS)
    best_key, best_epoch, best_model = None, 0, None
    history = []
    for epoch in range(1, max_epochs + 1):
        model.partial_fit(x["train"], labels["train"], classes=np.arange(3))
        probs = model.predict_proba(x["validation"])
        correct = int(np.sum(probs.argmax(axis=1) == labels["validation"]))
        loss = float(log_loss(labels["validation"], probs, labels=np.arange(3)))
        history.append({"epoch": epoch, "training_loss": float(model.loss_),
                        "validation_correct": correct, "validation_accuracy": correct / len(labels["validation"]),
                        "validation_cross_entropy": loss})
        key = (-correct, loss)
        if best_key is None or key < best_key:
            best_key, best_epoch, best_model = key, epoch, copy.deepcopy(model)
        if epoch - best_epoch >= patience:
            break
    return best_model, {"best_epoch": best_epoch, "epochs_run": epoch}, history


def score_predictions(scores, labels):
    """三类列顺序固定；并列最大值均分，混淆矩阵按真实类归一化。"""
    best = np.isclose(scores, scores.max(axis=1, keepdims=True), rtol=0, atol=1e-10)
    probs = best / best.sum(axis=1, keepdims=True)
    confusion = np.asarray([probs[labels == i].mean(axis=0) for i in range(3)])
    return {
        "accuracy": float(probs[np.arange(len(labels)), labels].mean()),
        **{f"{kind}_accuracy": float(confusion[i, i]) for i, kind in enumerate(KINDS)},
    }, confusion


def validate_dataset(dataset, split):
    """分类只使用唯一任务，且三类等量、占位布局不跨集合。"""
    parts = ("train", "validation", "test")
    if any(row["split"] not in parts for row in dataset):
        raise ValueError("分类任务包含未知split")
    if len({int(row["task_id"]) for row in dataset}) != len(dataset):
        raise ValueError("分类任务task_id重复；不能将block重复题作为独立样本")
    layout_sets = {part: set(map(int, split[f"{part}_layout_ids"])) for part in parts}
    if any(layout_sets[a] & layout_sets[b] for a, b in combinations(parts, 2)):
        raise ValueError("占位布局不能跨split")
    frames = {part: [row for row in dataset if row["split"] == part] for part in parts}
    for part, rows in frames.items():
        counts = Counter(row["class"] for row in rows)
        if set(counts) != set(KINDS) or len(set(counts.values())) != 1:
            raise ValueError(f"{part}必须包含等量的Package、Batch、Free任务")
        if not {int(row["layout_id"]) for row in rows} <= layout_sets[part]:
            raise ValueError(f"{part}任务布局与split.json归属不一致")
    return frames


def plot_comparison(summary, confusions, history, protocol, figure_dir):
    """使用同一色标比较准确率；最佳配置与学习曲线只由验证集选择。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    plt.rcParams.update({"font.family": "Noto Sans CJK JP", "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False})
    figure_dir = Path(figure_dir)
    figure_dir.mkdir(parents=True, exist_ok=True)

    def save(fig, name):
        for suffix in ("png", "svg"):
            fig.savefig(figure_dir / f"{name}.{suffix}", dpi=160, bbox_inches="tight")
        plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), layout="constrained")
    for ax, part in zip(axes, ("train", "validation", "test")):
        rows = [[next(r for r in summary if r["group"] == group and r["model"] == model and r["split"] == part)
                 for model in MODELS] for group in GROUPS]
        values = np.asarray([[r["accuracy_mean"] for r in row] for row in rows])
        im = ax.imshow(values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        for i, j in np.ndindex(values.shape):
            row = rows[i][j]
            label = f"{values[i, j]:.1%}"
            if row["runs"] > 1:
                label += f"\n±{row['accuracy_std']:.1%}"
            ax.text(j, i, label, ha="center", va="center",
                    color="white" if values[i, j] > 0.65 else "#0f172a")
        ax.set_xticks(range(len(MODELS)), MODELS.values())
        ax.set_yticks(range(len(GROUPS)), GROUPS.values())
        title = {"train": "训练集", "validation": "验证集", "test": "测试集"}[part]
        ax.set_title(f"{title} · {protocol['task_counts'][part]:,}任务")
        ax.tick_params(length=0)
    fig.suptitle("五组格子距离特征：三类任务的监督分类", fontsize=15)
    fig.colorbar(im, ax=axes, shrink=0.8, format=PercentFormatter(1), label="分类准确率")
    lower, upper = protocol["cost_range"]
    source_rule = ("全局区间稳定＋固定SR执行一致" if protocol["execution_filter"]
                   else "全局区间稳定；历史来源未声明SR执行一致性筛选")
    fig.text(0.5, -0.01,
             "三类等量；占位布局不跨集合；输入不含最优序列或成本优势；随机分类基线33.3%\n"
             f"{source_rule}；分类数据来自基础池，未按20%优势筛选\n"
             f"每动作成本{protocol['step_cost']:g}，认知成本c∈[{lower:g}, {upper:g}]；MLP：三个种子均值±样本标准差（非置信区间）\n"
             "MLP只用验证集选epoch；普通SVM未加入编号对称核；这些结果是特征诊断，不是RL成绩",
             ha="center", va="top", fontsize=10, color="#475569")
    save(fig, "feature_accuracy")

    chosen = protocol["chosen"]
    matrix = np.asarray([[next(r["fraction_mean"] for r in confusions
                               if r["group"] == chosen["group"] and r["model"] == chosen["model"]
                               and r["split"] == "test" and r["true"] == true and r["predicted"] == predicted)
                          for predicted in KINDS] for true in KINDS])
    fig, ax = plt.subplots(figsize=(6.5, 5.5), layout="constrained")
    im = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
    for i, j in np.ndindex(matrix.shape):
        ax.text(j, i, f"{matrix[i, j]:.1%}", ha="center", va="center",
                color="white" if matrix[i, j] > 0.65 else "#0f172a")
    ax.set_xticks(range(3), ("Package", "Batch", "Free"))
    ax.set_yticks(range(3), ("Package", "Batch", "Free"))
    ax.set_xlabel("预测类别")
    ax.set_ylabel("真实类别")
    ax.set_title(f"验证集选出的最佳方案 · 测试集混淆矩阵\n{GROUPS[chosen['group']]} / {MODELS[chosen['model']]}")
    fig.colorbar(im, ax=ax, shrink=0.8, format=PercentFormatter(1))
    count = protocol["task_counts"]["test"] // 3
    footnote = f"每真实类别{count}任务；按行归一化；列顺序Package、Batch、Free"
    if chosen["model"] == "mlp":
        footnote += "\n三个种子的混淆矩阵均值；不是模型集成"
    fig.text(0.5, -0.01, footnote, ha="center", va="top", fontsize=10, color="#475569")
    save(fig, "best_confusion")

    group = protocol["best_mlp"]["group"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), layout="constrained")
    for seed, color in zip((0, 1, 2), ("#2563eb", "#b7791f", "#be185d")):
        trace = [row for row in history if row["group"] == group and row["seed"] == seed]
        checkpoint = next(row["best_epoch"] for row in protocol["selected"]
                          if row["group"] == group and row["model"] == "mlp" and row["seed"] == seed)
        for ax, key in zip(axes, ("training_loss", "validation_accuracy")):
            ax.plot([row["epoch"] for row in trace], [row[key] for row in trace],
                    label=f"种子{seed}", color=color)
            ax.scatter(checkpoint, trace[checkpoint - 1][key], color=color, marker="x", s=65, zorder=3)
            ax.set_xlabel("Epoch")
            ax.grid(alpha=0.15)
    axes[0].set(title="训练损失（含L2项）", ylabel="训练损失")
    axes[1].set(title="外部验证集准确率", ylabel="分类准确率", ylim=(0, 1))
    axes[1].axhline(1 / 3, color="#64748b", linestyle="--", label="随机基线33.3%")
    axes[1].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1].legend(fontsize=9)
    fig.suptitle(f"验证集选出的MLP特征组 · {GROUPS[group]}", fontsize=14)
    fig.text(0.5, -0.01, "×标记各随机种子的验证最优checkpoint；每条线为单次训练，不代表置信区间；测试集不参与选择",
             ha="center", va="top", fontsize=10, color="#475569")
    save(fig, "mlp_learning")


def run_comparison(data_dir=BASE / "task_classification/datasets",
                   output_dir=BASE / "task_classification/models", figure_dir=None):
    """共用结构数据和五组输入；全部检查点锁定后统一计算测试分数。"""
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    data_summary = json.loads((data_dir / "summary.json").read_text(encoding="utf-8"))
    step_cost, cost_range = data_summary["step_cost"], tuple(data_summary["cost_range"])
    source_dataset_kind = data_summary.get("source_dataset_kind", "base")
    if source_dataset_kind != "base":
        raise ValueError("监督分类比较须使用基础池数据")
    execution_filter = data_summary.get("execution_filter", "execution_rule" in data_summary)
    figures = Path(figure_dir) if figure_dir else BASE.parents[2] / "figures/task_classification"
    output_dir.mkdir(parents=True, exist_ok=True)
    with (data_dir / "dataset.csv").open(newline="", encoding="utf-8") as file:
        dataset = list(csv.DictReader(file))
    split = json.loads((data_dir / "split.json").read_text(encoding="utf-8"))
    frames = validate_dataset(dataset, split)
    env = DeliveryEnv(data_dir / "grid_layout.json", frames["train"][0])
    built = {part: build_features(rows, env) for part, rows in frames.items()}
    labels = {part: np.asarray([KINDS.index(row["class"]) for row in rows]) for part, rows in frames.items()}
    checks = {part: check_distance_features(built[part][0]["full21"], built[part][1]["full21"],
                                           labels[part], int(env.distances.max()), step_cost, cost_range) for part in frames}
    paths = [data_dir / name for name in ("dataset.csv", "train.csv", "validation.csv", "test.csv", "summary.json", "grid_layout.json", "split.json")]
    protocol = {
        "status": "protocol_locked", "data_dir": str(data_dir.resolve()), "classes": list(KINDS),
        "source_dataset_kind": source_dataset_kind, "execution_filter": execution_filter,
        "source_pool_description": data_summary.get("source_pool_description", data_summary.get("label_rule", "")),
        "task_counts": {part: len(rows) for part, rows in frames.items()},
        "target": "90条合法顺序互斥分为Package6/Batch36/Free48；全局认知成本区间全部最优顺序同类"
                  + ("；固定SR执行一致" if execution_filter else "；历史来源未声明SR执行一致性筛选"),
        "step_cost": step_cost, "cost_range": list(cost_range),
        "groups": {group: {"label": GROUPS[group], "dimension": len(names), "columns": names}
                   for group, names in built["train"][1].items()},
        "feature_rule": "固定格子地图直径L；c=(L-d)/(L-1)，仅由目标和起点的格子BFS距离计算",
        "scale": int(env.distances.max()), "full21_label_check": checks,
        "full21_label_check_scope": "仅复核全局最优结构的区间稳定性；不核验SR执行一致性或收益优势",
        "models": {"logistic": {"C": 1.0, "max_iter": 3000, "solver": "lbfgs"},
                   "svm": {"C": 10.0, "gamma": "scale", "kernel": "rbf", "break_ties": True, "decision_function_shape": "ovr"},
                   "mlp": {**MLP_PARAMS, "seeds": [0, 1, 2], "max_epochs": 500, "patience": 40}},
        "preprocessing": "各特征组StandardScaler仅拟合train，所有模型共享该组Scaler",
        "selection": "配置预先固定；MLP逐epoch按外部validation准确率优先、交叉熵其次选检查点；全部锁定后才评test",
        "scope": "完整外围房间占位与配对布局生成格子任务，不按房间中心类别预筛选；每房至多一个目标、player固定中心；分类数据来自基础池，未按20%优势筛选；划分和模型比较属探索性监督诊断，不是RL成绩；21维规则核验仅覆盖全局区间稳定阶段，不是学习成绩",
        "input_sha256": {str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths},
        "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "versions": {name: version(name) for name in ("numpy", "scikit-learn", "joblib")},
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    fitted, history, selected = [], [], []
    snapshots = {}
    started = time.perf_counter()
    for group in GROUPS:
        scaler = StandardScaler().fit(built["train"][0][group])
        x = {part: scaler.transform(built[part][0][group]) for part in frames}
        for name in MODELS:
            for seed in (0, 1, 2) if name == "mlp" else (0,):
                if name == "mlp":
                    model, checkpoint, trace = fit_mlp(x, labels, seed)
                    history.extend({"group": group, "seed": seed, **row} for row in trace)
                else:
                    model = (LogisticRegression(**protocol["models"]["logistic"]) if name == "logistic"
                             else SVC(**protocol["models"]["svm"]))
                    model.fit(x["train"], labels["train"])
                    checkpoint = {"best_epoch": "", "epochs_run": ""}
                np.testing.assert_array_equal(model.classes_, np.arange(3))
                fitted.append((group, name, seed, model, x, checkpoint))
                selected.append({"group": group, "model": name, "seed": seed, **checkpoint})
                snapshots[group, name, seed] = {"scaler": scaler, "model": model, "columns": built["train"][1][group]}
        print(f"已锁定 {GROUPS[group]} 的全部模型；用时{time.perf_counter()-started:.1f}秒", flush=True)
    protocol.update(status="validation_locked", selected=selected)
    summary_path.write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    joblib.dump(snapshots, output_dir / "models.joblib", compress=3)

    metrics, confusion_rows, predictions = [], [], []
    for group, name, seed, model, x, checkpoint in fitted:
        for part in frames:
            scores = model.decision_function(x[part]) if name == "svm" else model.predict_proba(x[part])
            values, confusion = score_predictions(scores, labels[part])
            metrics.append({"group": group, "model": name, "seed": seed, "split": part,
                            "dimension": len(built["train"][1][group]), "tasks": len(scores), "errors": len(scores) * (1 - values["accuracy"]), **checkpoint, **values})
            confusion_rows.extend({"group": group, "model": name, "seed": seed, "split": part,
                                   "true": KINDS[i], "predicted": KINDS[j], "fraction": float(confusion[i, j])}
                                  for i, j in np.ndindex(3, 3))
            predictions.extend({"group": group, "model": name, "seed": seed, "split": part,
                                "task_id": row["task_id"], "true": row["class"],
                                **{f"score_{kind}": float(score[i]) for i, kind in enumerate(KINDS)}}
                               for row, score in zip(frames[part], scores))
    summary, confusions = [], []
    for group in GROUPS:
        for name in MODELS:
            for part in frames:
                rows = [r for r in metrics if r["group"] == group and r["model"] == name and r["split"] == part]
                summary.append({"group": group, "model": name, "split": part, "runs": len(rows),
                                **{f"{key}_{suffix}": float(fn([r[key] for r in rows]))
                                   for key in ("accuracy", "package_accuracy", "batch_accuracy", "free_accuracy")
                                   for suffix, fn in (("mean", np.mean), ("std", lambda a: np.std(a, ddof=1) if len(a) > 1 else 0.0))}})
                for true in KINDS:
                    for predicted in KINDS:
                        values = [r["fraction"] for r in confusion_rows if r["group"] == group and r["model"] == name
                                  and r["split"] == part and r["true"] == true and r["predicted"] == predicted]
                        confusions.append({"group": group, "model": name, "split": part, "true": true,
                                           "predicted": predicted, "fraction_mean": float(np.mean(values))})
    for filename, rows in (("metrics.csv", metrics), ("comparison.csv", summary), ("confusion.csv", confusion_rows),
                           ("predictions.csv", predictions), ("history.csv", history)):
        with (output_dir / filename).open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    ranking = sorted([r for r in summary if r["split"] == "validation"],
                     key=lambda r: (-r["accuracy_mean"], protocol["groups"][r["group"]]["dimension"]))
    protocol.update(status="complete", validation_ranking=ranking, chosen=ranking[0],
                    best_mlp=next(row for row in ranking if row["model"] == "mlp"),
                    figure_dir=str(figures.resolve()),
                    elapsed_seconds=time.perf_counter() - started)
    summary_path.write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    plot_comparison(summary, confusions, history, protocol, figures)
    for row in summary:
        if row["split"] == "test":
            print(f"{GROUPS[row['group']]} / {MODELS[row['model']]}：{row['accuracy_mean']:.2%}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=BASE / "task_classification/datasets")
    parser.add_argument("--output-dir", type=Path, default=BASE / "task_classification/models")
    parser.add_argument("--figure-dir", type=Path)
    args = parser.parse_args()
    run_comparison(args.data_dir, args.output_dir, args.figure_dir)


if __name__ == "__main__":
    main()
