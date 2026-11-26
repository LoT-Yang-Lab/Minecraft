"""第七步：每个训练检查点复用同一批独立盘面，在环境中记录首次成功取件区域。"""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from cognitivemap.agents import BasicAgent, LocationAgent, ObjectAgent
from cognitivemap.environment import DeliveryEnv
from script.organization_experiment.audit import first_edge_probabilities
from script.organization_experiment.common import POSITIONS, load_world, make_problem, parse_beam_width
from script.spatial_experiment.step1_screen_tasks import DATA_DIR, REGIONS

SEED = 2026112607
# 初态及每五局测一次；另测 R2、R3 首局反馈后的即时变化。
BLOCK_ENDS = (30, 60, 90)
CHECKPOINTS = tuple(sorted(set(range(0, BLOCK_ENDS[-1] + 1, 5)) | {end + 1 for end in BLOCK_ENDS[:-1]}))
MODELS = {"Basic": BasicAgent, "Object": ObjectAgent, "Location": LocationAgent}
Q_COLUMNS = {"Basic": [], "Object": ["q_package_after", "q_batch_after"],
             "Location": ["q_r1_after", "q_r2_after", "q_r3_after"]}


def choose_probes(data_dir, selection, n=30, seed=SEED):
    """先随机抽互异的留出房间布局，再在每个布局中随机抽一题；抽样不读取最优类别和优势。"""
    trials = pd.read_csv(data_dir / "region_trials.csv.gz")
    # 两种模板中只有 Matched 能保证每个区域各有一个初始可取物品。
    eligible = trials.loc[
        trials.template.eq("Matched")
        & trials.optimal_sequence_count.eq(1)
        & ~trials.layout_id.isin(selection.layout_id)
    ]
    layouts = np.sort(eligible.layout_id.unique())
    if not 1 <= n <= len(layouts):
        raise ValueError("探针数量须在留出房间布局数的范围内")
    rng = np.random.default_rng(np.random.SeedSequence([seed, 0]))
    draw = rng.choice(layouts, size=n, replace=False)
    by_layout = eligible.groupby("layout_id")
    rows = [by_layout.get_group(layout).sort_values("task_id").iloc[rng.integers(len(by_layout.indices[layout]))]
            for layout in draw]
    probes = pd.DataFrame(rows).reset_index(drop=True)[
        ["task_id", "layout_id", *POSITIONS, "template", "template_region", "optimal_sequence_count"]
    ]
    probes.insert(0, "probe", np.arange(1, n + 1))
    world, start = load_world()
    mdp = BasicAgent(world).representation.mdp
    for i, row in enumerate(probes.itertuples()):
        pickups = [row.A1, row.A2, row.A3]
        zones = [world.room_regions[world.cell_rooms[cell]] for cell in pickups]
        if set(zones) != set(REGIONS):
            raise AssertionError("固定测试题开局须在三个区域均有可取物品")
        # B=1 时 Basic 和两个 Object 程序比较相同的首取片段。记录所有最低成本并列者。
        costs = {zone: mdp.expected_cost(start, cell, step_cost=0.1, item_cost=0, load=0, interaction_steps=1)
                 for zone, cell in zip(zones, pickups)}
        cheapest = [r for r in REGIONS if np.isclose(costs[r], min(costs.values()), rtol=1e-12, atol=0)]
        probes.loc[i, "lowest_cost_regions"] = "|".join(cheapest)
        for r in REGIONS:
            probes.loc[i, f"pickup_cost_{r}"] = costs[r]
            probes.loc[i, f"conflict_{r}"] = r not in cheapest
            probes.loc[i, f"p_min_{r}"] = (r in cheapest) / len(cheapest)
    return probes


def first_pickup(agent, env, problem):
    """只在环境反馈证实被取物品从地面进入背包时结束该次测量，返回实际首取记录。"""
    env.reset(problem)
    agent.reset(problem)
    while True:
        action = agent.act(env.state)
        next_state, _, _, info = env.step(action)
        agent.observe(info["record"])
        if action.kind == "PICKUP":
            if next_state["progress"][action.item] != 1:
                raise AssertionError("物品进度未证实成功取件")
            cell = next_state["player_pos"]
            return action.item, cell, env.map.room_regions[env.map.cell_rooms[cell]], len(env.history)


def first_region_kernels(probes, beam_width):
    """在三种认知图中分别积分首边的并列选择。输出数组按题单行、R1–R3 排列。"""
    world, start_cell = load_world()
    planners = {"Basic": BasicAgent(world, beam_width=beam_width),
                "Object": ObjectAgent(world, beam_width=beam_width)}
    kernels = {name: np.zeros((len(probes), len(REGIONS))) for name in ("Basic", *ObjectAgent.PROGRAMS)}
    for i, row in enumerate(probes.itertuples()):
        problem = make_problem(row, start_cell)
        state = problem.initial_state
        items = sorted(state["progress"])
        start = (tuple(state["progress"][item] for item in items), start_cell)
        required = [(items.index(item), stage) for item, stage in problem.goal.items()]
        for program in kernels:
            planner = planners["Basic" if program == "Basic" else "Object"]
            planner.reset(problem)
            if program == "Basic":
                graph = planner.build_cognitive_map(state)
            else:
                graph = planner.build_cognitive_map(state, schema=program)
            goals = {node for node in graph if all(node[0][k] == stage for k, stage in required)}
            for (_, _, successor, _), p in first_edge_probabilities(graph, start, goals, beam_width):
                region = world.room_regions[world.cell_rooms[successor[1]]]
                kernels[program][i, REGIONS.index(region)] += p
    for probabilities in kernels.values():
        np.testing.assert_allclose(probabilities.sum(axis=1), 1)
        if beam_width == 1:
            np.testing.assert_allclose(probabilities, probes[[f"p_min_{r}" for r in REGIONS]])
    return kernels


def evaluate_repeat(inputs, *, beam_width=1, kernels=None):
    """复制一次训练的局末 Q。测试随机数独立于训练，每个检查点只读冻结状态。"""
    repeat, history, probes, seed = inputs
    world, start = load_world()
    problems = [make_problem(row, start) for row in probes.itertuples()]
    keys = list(probes.itertuples())
    observations, rates = [], []
    with threadpool_limits(limits=1, user_api="blas"):
        if kernels is None:
            kernels = first_region_kernels(probes, beam_width)
        env = DeliveryEnv(world, step_cost=0.1, item_cost=0.0)
        for model_index, (name, model_type) in enumerate(MODELS.items()):
            agent = model_type(world, beam_width=beam_width, step_cost=0.1, item_cost=0.0)
            if name != "Basic":
                agent.beta = 1.0
            for t in CHECKPOINTS:
                q = history[name, t]
                if name != "Basic":
                    agent.q[:] = q
                agent.rng = np.random.default_rng(np.random.SeedSequence([seed, 1, repeat, t, model_index]))
                expected = np.zeros(3)
                hits = np.zeros(3, dtype=int)
                for i, (row, problem) in enumerate(zip(keys, problems)):
                    item, cell, picked_region, steps = first_pickup(agent, env, problem)
                    region_index = REGIONS.index(picked_region)
                    if name == "Location":
                        call = agent.selections[0]
                        if tuple(call["available"]) != REGIONS or call["selected"] != picked_region:
                            raise AssertionError("三区共同 probe 的实际首取须属于本次开局调用区域")
                        expected += call["probabilities"]
                        program = call["selected"]
                    else:
                        if name == "Object":
                            program = agent.selection["selected"]
                            # 用两个程序各自的首取分布求混合期望。实测值另按实际取件计数。
                            for schema, p in zip(agent.PROGRAMS, agent.selection["probabilities"]):
                                expected += p * kernels[schema][i]
                            supported = kernels[program][i, region_index] > 0
                        else:
                            program = ""
                            expected += kernels["Basic"][i]
                            supported = kernels["Basic"][i, region_index] > 0
                        if not supported:
                            raise AssertionError(f"{name} 真实首取落在相应搜索图的零概率区域")
                    hits[region_index] += 1
                    observations.append((repeat, t, name, row.task_id, row.probe, program,
                                         item, cell, picked_region, steps))
                if name != "Basic":
                    np.testing.assert_array_equal(agent.q, q)
                for j, region in enumerate(REGIONS):
                    rates.append((repeat, t, name, region, len(keys), hits[j], hits[j] / len(keys),
                                  expected[j] / len(keys)))
    return observations, rates


def evaluate(output, probes, workers=16, seed=SEED, beam_width=1):
    """在真实执行的每个训练重复上取 0 局和各指定局末状态，输出个体记录和逐检查点频率。"""
    train = pd.read_csv(output / "training_trials.csv")
    manifest = json.loads((output / "training_manifest.json").read_text())
    for field, expected in {"beam_width": beam_width, "step_cost": 0.1, "item_cost": 0.0, "beta": 1.0}.items():
        if manifest[field] != expected:
            raise ValueError(f"本探针核验要求训练参数 {field}={expected}")
    work = []
    for repeat, group in train.groupby("repeat"):
        by_trial = group.set_index(["agent", "trial"], verify_integrity=True)
        history = {}
        for name, columns in Q_COLUMNS.items():
            history[name, 0] = np.zeros(len(columns))
            for trial in CHECKPOINTS[1:]:
                values = by_trial.loc[(name, trial), columns].to_numpy(dtype=float)
                if not np.isfinite(values).all():
                    raise ValueError(f"重复 {repeat} 第 {trial} 局缺少 {name} 的局末状态")
                history[name, trial] = values
        work.append((repeat, history, probes, seed))
    # 搜索图只依赖盘面和束宽，整批探针可以共用三种程序逐题的精确首取概率。
    with threadpool_limits(limits=1, user_api="blas"):
        kernels = first_region_kernels(probes, beam_width)
    runner = partial(evaluate_repeat, kernels=kernels, beam_width=beam_width)
    with ProcessPoolExecutor(max_workers=min(workers, len(work))) as pool:
        results = list(pool.map(runner, work))
    observations = pd.DataFrame.from_records(
        (r for obs, _ in results for r in obs),
        columns=["repeat", "trial", "agent", "task_id", "probe", "program",
                 "first_item", "first_cell", "first_region", "steps_to_pickup"],
    )
    rates = pd.DataFrame.from_records(
        (r for _, rr in results for r in rr),
        columns=["repeat", "trial", "agent", "region", "n_probes", "first_count", "first_rate", "expected_rate"],
    )
    groups = rates.groupby(["repeat", "trial", "agent"])
    np.testing.assert_allclose(groups[["first_rate", "expected_rate"]].sum(), 1)
    if len(observations) != len(work) * len(CHECKPOINTS) * len(MODELS) * len(probes):
        raise AssertionError("缺少逐题首取记录")
    observations.to_csv(output / "probe_observations.csv.gz", index=False)
    rates.to_csv(output / "probe_rates.csv", index=False)
    kernel_rows = []
    for program, probabilities in kernels.items():
        frame = pd.DataFrame(probabilities, columns=REGIONS)
        frame.insert(0, "program", program)
        frame.insert(0, "task_id", probes.task_id.to_numpy())
        kernel_rows.append(frame)
    pd.concat(kernel_rows, ignore_index=True).to_csv(output / "probe_first_region_kernels.csv", index=False)
    notes = dict(
        seed=seed, probes=len(probes), checkpoints=CHECKPOINTS, repeats=len(work), beam_width=beam_width,
        selection="限定匹配取送模板和全局唯一最优取送顺序，排除全部90道选题的房间布局。"
                  "在剩余布局中等概率不放回抽样，各布局均匀抽一道合格题。"
                  "每区各有一件可取物品；抽样独立于路线标签、Q 与实测行为。",
        measured="每次重复和检查点重用相同盘面并复制模型Q；三区均可选，从中心空背包起步，在首个真实成功取件处停止，不结算学习。",
        expected="每个固定程序按当前束宽的搜索图计算首取分布：宽度1在最低首边中均分，不限宽在最低总成本的完整路径中均分。"
                 "Object 按两个整局程序的开局概率加权；Location 使用开局可选三区的 softmax。",
        conflict="冲突表示此前偏好区不在该盘面最低预期首取片段的区域中；并列最低均计为一致。",
    )
    (output / "probe_manifest.json").write_text(json.dumps(notes, ensure_ascii=False, indent=2) + "\n")
    return rates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--beam-width", type=parse_beam_width, default=1, metavar="{1,unlimited}")
    parser.add_argument("--output-dir", type=Path, help="默认与所选搜索宽度的训练结果目录相同")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--n-probes", type=int, default=30)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--prepare-only", action="store_true", help="仅锁定和保存探针题单，不读取训练结果")
    args = parser.parse_args()
    if args.output_dir is None:
        args.output_dir = DATA_DIR / "experiment"
        if args.beam_width is None:
            args.output_dir = args.output_dir / "unlimited"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    selection = pd.read_csv(DATA_DIR / "advantage_6/selected_30_per_region.csv")
    with threadpool_limits(limits=1, user_api="blas"):
        probes = choose_probes(DATA_DIR, selection, n=args.n_probes, seed=args.seed)
    probes.to_csv(args.output_dir / "probe_tasks.csv", index=False)
    conflicts = "、".join(str(int(probes[f"conflict_{r}"].sum())) for r in REGIONS)
    print(f"固定 {len(probes)} 个独立盘面。R1、R2、R3 冲突题数分别为 {conflicts}。", flush=True)
    if not args.prepare_only:
        rates = evaluate(args.output_dir, probes, args.workers, args.seed, args.beam_width)
        print(rates.loc[rates.trial.isin([0, *BLOCK_ENDS])].groupby(["agent", "trial", "region"]).first_rate.mean())


if __name__ == "__main__":
    main()
