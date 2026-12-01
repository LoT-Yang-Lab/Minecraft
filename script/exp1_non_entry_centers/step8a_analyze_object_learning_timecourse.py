"""在相同的训练题序上，分别汇总 Object 的决策前 Q 概率与三种 agent 的实际取送行为。"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import norm, t

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from script.exp1_non_entry_centers.step8b_plot_object_learning_timecourse import plot_timecourses
from script.exp1_non_entry_centers.step7_three_agent_sequences import ensure_sequences
from script.exp1_non_entry_centers.step6a_train_object_lambda_learning import (
    ALPHA, BETA, BLOCK_SIZE, FIGURE, ORDERS, OUTPUT, REPEATS, SEED, train_order,
)

RATES = (ALPHA, 0.2, 0.3)
PATTERNS = ("Package", "Batch", "Mixed")


def wilson_interval(rate, n):
    """同一时点的每次独立重复贡献一个是否选中的观测。"""
    z = norm.ppf(.975)
    center = (rate + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(rate * (1 - rate) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return (center - half).clip(lower=0), (center + half).clip(upper=1)


def summarize_trials(trials):
    """每种顺序分别汇总，每个 λ、trial 中每个独立 repeat 贡献一次决策。"""
    trials["picked_package"] = trials["program"].eq("Package")
    stats = trials.groupby(["lambda", "trial", "block", "advantage_band"], as_index=False).agg(
        n_repeats=("repeat", "size"), choice_rate=("picked_package", "mean"),
        p_before=("p_package_before", "mean"), p_se=("p_package_before", "sem"),
        p_after=("p_package_after", "mean"),
    )
    n = stats["n_repeats"]
    if not n.eq(REPEATS).all() or len(stats) != 11 * len(ORDERS["negative_first"]) * BLOCK_SIZE:
        raise ValueError("每个 λ 的 54 个 trial 应各含 200 次独立决策")

    # 实际选择是二项观测，用 Wilson 区间。模型概率是在各自 Q 上先做 softmax，再求均值。
    stats["choice_low"], stats["choice_high"] = wilson_interval(stats["choice_rate"], n)
    q_margin = t.ppf(.975, n - 1) * stats.pop("p_se")
    stats["p_before_low"] = (stats["p_before"] - q_margin).clip(lower=0)
    stats["p_before_high"] = (stats["p_before"] + q_margin).clip(upper=1)
    return stats


def summarize_sequences(trials, output):
    """按同一具体任务和同一局号配对。固定执行可复用，Location 的结果逐局读取。"""
    layout = ["lambda", "delivery_pair_layout_id"]
    trial_key = ["alpha", "order", "lambda", "repeat", "trial", "delivery_pair_layout_id"]
    fixed = pd.read_csv(output / "fixed_sequences.csv.gz")
    location = pd.read_csv(output / "location_trials.csv.gz", usecols=[*trial_key, "pattern"])
    fixed_object = fixed.loc[fixed["condition"].isin(["Package", "Batch"])].rename(
        columns={"condition": "program", "pattern": "Object", "n_steps": "fixed_steps", "reward": "fixed_reward"})
    rows = trials.merge(fixed_object[[*layout, "program", "Object", "fixed_steps", "fixed_reward"]],
                        on=[*layout, "program"], how="left", validate="many_to_one")
    # 确定性束搜索和导航下，同题同程序应当复现训练时的动作数、回报和实际行为类别。
    np.testing.assert_array_equal(rows["n_steps"], rows["fixed_steps"])
    np.testing.assert_allclose(rows["reward"], rows["fixed_reward"], rtol=0, atol=1e-10)
    if not rows["Object"].equals(rows["program"]):
        raise ValueError("Object 的实际取送类别与所选程序不一致")
    basic = fixed.loc[fixed["condition"] == "Basic", [*layout, "pattern"]].rename(columns={"pattern": "Basic"})
    rows = rows.merge(basic, on=layout, how="left", validate="many_to_one")
    rows = rows.merge(location.rename(columns={"pattern": "Location"}), on=trial_key,
                      how="outer", validate="one_to_one", indicator=True)
    if not rows["_merge"].eq("both").all():
        raise ValueError("Location 的实际题序与 Object 的逐局记录不一致")

    keys = ["alpha", "lambda", "order", "trial", "block", "advantage_band"]
    summaries = []
    for agent in ("Basic", "Object", "Location"):
        if not rows[agent].isin(PATTERNS).all():
            raise ValueError(f"{agent} 存在未归类的序列")
        counts = rows.groupby([*keys, agent]).size().unstack(fill_value=0).reindex(columns=PATTERNS, fill_value=0)
        if not counts.sum(axis=1).eq(REPEATS).all():
            raise ValueError(f"{agent} 同一训练时点的三类计数应合计 {REPEATS}")
        stats = counts.reset_index().melt(id_vars=keys, var_name="pattern", value_name="count")
        stats["agent"] = agent
        stats["n_repeats"] = REPEATS
        stats["rate"] = stats["count"] / REPEATS
        stats["ci_low"], stats["ci_high"] = wilson_interval(stats["rate"], REPEATS)
        summaries.append(stats)
    return pd.concat(summaries, ignore_index=True)


def analyze(workers):
    output = OUTPUT / "learning_rates"
    output.mkdir(parents=True, exist_ok=True)
    summaries = []
    observed_trials = []
    for order, bands in ORDERS.items():
        reference = None
        for alpha in RATES:
            if alpha == ALPHA:
                directory = OUTPUT if order == "negative_first" else OUTPUT / order
            else:
                directory = output / f"alpha_{str(alpha).replace('.', 'p')}" / order
                if not (directory / "settings.json").is_file():
                    train_order(workers, order, directory, alpha=alpha)

            settings = json.loads((directory / "settings.json").read_text(encoding="utf-8"))
            expected = dict(alpha=alpha, blocks=list(bands), block_size=BLOCK_SIZE, repeats=REPEATS,
                            seed=SEED, beta=BETA, beam_width=1, fixed_ties=True, initial_q=[0, 0])
            if any(settings[key] != value for key, value in expected.items()):
                raise ValueError(f"{directory} 的实验条件与待比较条件不一致")
            trials = pd.read_csv(directory / "trials.csv.gz").sort_values(["lambda", "repeat", "trial"])
            schedule = trials[["lambda", "repeat", "trial", "block", "advantage_band", "delivery_pair_layout_id"]]
            if reference is None:
                reference = schedule.reset_index(drop=True)
                if reference.duplicated(["lambda", "repeat", "trial"]).any():
                    raise ValueError("同一 repeat 下的 trial 重复")
            elif not schedule.reset_index(drop=True).equals(reference):
                raise ValueError("不同学习率的题目或题序不一致")

            block = (trials["trial"].to_numpy() - 1) // BLOCK_SIZE
            if (not np.array_equal(block + 1, trials["block"]) or
                    not np.array_equal(np.asarray(bands)[block], trials["advantage_band"])):
                raise ValueError("逐局数据与预定训练顺序不一致")
            if not trials["program"].isin(["Package", "Batch"]).all():
                raise ValueError("记录中包含未知的程序选择")
            predicted = expit(BETA * (trials["q_package_before"] - trials["q_batch_before"]))
            np.testing.assert_allclose(predicted, trials["p_package_before"], rtol=0, atol=1e-12)
            part = summarize_trials(trials)
            part.insert(0, "order", order)
            part.insert(0, "alpha", alpha)
            summaries.append(part)
            columns = [*schedule.columns, "program", "n_steps", "reward"]
            observed_trials.append(trials[columns].assign(order=order, alpha=alpha))

    table = output / "timecourse.csv"
    pd.concat(summaries, ignore_index=True).to_csv(table, index=False)
    ensure_sequences(workers)
    behaviors = output / "actual_sequence_timecourse.csv"
    summarize_sequences(pd.concat(observed_trials, ignore_index=True), output).to_csv(behaviors, index=False)
    plot_timecourses(table, behaviors, FIGURE.parent / "learning_rates")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=32)
    analyze(parser.parse_args().workers)
