"""步骤1：同一任务固定 Package 与 Batch，比较最优、束宽1和束宽10。

每种程序分别实际运行三局；最优基线使用不剪枝搜索，并独立核对完整图的
最小成本。图上的高亮路径从真实交互恢复，不能把开局计划当作已执行路径。
两种程序都以一次CollectItem或DeliverItem为搜索边，每次交互后重新规划。
每种程序输出完整搜索图，以及初始任务、B=1与B=10真实轨迹三列图；
批量进度认知图由步骤6独立生成。
"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

import numpy as np
from matplotlib import pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from cognitivemap.agents import ObjectAgent
from cognitivemap.environment import DEFAULT_MAP_PATH, DeliveryEnv, Problem, RoomMap
from cognitivemap.environment.visualization import plot_delivery
from script.basic_agent.step1_example import example_state, plot_search_graph


def run_task(env, agent, learn=False, verbose=False):
    """逐步真实执行一局，分别保存开局计划和终局反馈，不替环境推演状态。"""
    agent.reset(env.problem)
    initial_plan = None
    while not env.terminated:
        previous_decisions = len(agent.decisions)
        action = agent.act(env.state)
        if not env.history:
            initial_plan = agent.planning
        if verbose and len(agent.decisions) != previous_decisions:
            decision = agent.decisions[-1]
            selected = decision["selected"]
            print(
                f"{agent.schema}: {selected['program']}({selected['item']})，"
                f"物理段成本={selected['cost']:.3f}，重新搜索={decision['replanned']}"
            )
            if decision["replanned"]:
                print(
                    "完整计划：",
                    " → ".join(f"{program}({item})" for program, item, _, _ in agent.planning["path"]),
                )
        _, _, _, info = env.step(action)
        record = info["record"]
        agent.observe(record)
        if verbose:
            print(f"t={record.index + 1:02d}: {action}；reward={record.reward:+.3f}")
    return dict(initial_plan=initial_plan, settlement=agent.finish_trial(learn=learn))


def recover_search_path(graph, start, goals, history):
    """将每次真实取送交互匹配到运行图中的一条C/D边，恢复已执行路径。

    两种程序都保留取件和送件中间态，因此每次交互都必须有对应边，不跳过
    Pickup或把C/D合成一边。搜索图仅识别已有行为，不提供新的经验动作。
    """
    path = []
    node = start
    for record in history:
        if record.action.kind not in ("PICKUP", "DELIVER"):
            continue
        items = sorted(record.next_state["progress"])
        target = (
            tuple(record.next_state["progress"][item] for item in items),
            record.next_state["player_pos"],
        )
        program = "CollectItem" if record.action.kind == "PICKUP" else "DeliverItem"
        matching = [
            edge for edge in graph[node] if edge[0] == program and edge[1] == record.action.item and edge[2] == target
        ]
        if matching:
            path.append(matching[0])
            node = target
            continue
        raise ValueError("真实取送序列不属于当前程序的搜索图")
    if node not in goals:
        raise ValueError("实际执行没有到达当前程序的任务目标")
    return path


def compare_program(room_map, problem, schema, args, beam_width):
    """固定一个程序，完成三种搜索的真实对照，并写出同题日志和两张示例图。"""
    # 1. 建图及不剪枝评估只读任务和SR，不消耗真实执行Agent的随机流。
    evaluator = ObjectAgent(
        room_map,
        gamma=args.gamma,
        arrival_reward=args.arrival_reward,
        step_cost=args.step_cost,
        item_cost=args.item_cost,
        seed=args.seed,
    )
    evaluator.reset(problem)
    graph = evaluator.build_cognitive_map(problem.initial_state, schema=schema)
    items = sorted(problem.initial_state["progress"])
    start = (
        tuple(problem.initial_state["progress"][item] for item in items),
        problem.initial_state["player_pos"],
    )
    goals = set()
    for node in graph:
        if all(node[0][items.index(item)] == stage for item, stage in problem.goal.items()):
            goals.add(node)
    optimum = evaluator.search(graph, start, goals, beam_width=None)
    node_ids = {node: f"{''.join(map(str, node[0]))}@{node[1]}" for node in graph}

    # 2. 本实验干预的是顶层程序，而非学习规则。使用公开Q参数设置足够大
    # 的有限logit差，使浮点softmax准确为指定程序概率1；每局独立初始化。
    initial_q = np.zeros(2)
    initial_q[ObjectAgent.PROGRAMS.index(schema)] = 1000.0 / args.beta
    widths = [None, 1, 10]
    if beam_width not in widths:
        widths.append(beam_width)
    runs = {}
    paths = {}
    runtime_paths = {}
    for width in widths:
        env = DeliveryEnv(room_map, step_cost=args.step_cost, item_cost=args.item_cost)
        env.reset(problem)
        agent = ObjectAgent(
            room_map,
            gamma=args.gamma,
            arrival_reward=args.arrival_reward,
            alpha=args.alpha,
            beta=args.beta,
            seed=args.seed,
            step_cost=args.step_cost,
            item_cost=args.item_cost,
            beam_width=width,
        )
        agent.q[:] = initial_q
        probabilities = agent.program_probabilities()
        if probabilities[ObjectAgent.PROGRAMS.index(schema)] != 1.0:
            raise ValueError("本次固定程序的参数未产生确定的顶层选择")
        result = run_task(env, agent, learn=args.learn, verbose=args.verbose)
        if agent.schema != schema:
            raise ValueError("实际执行的程序与实验固定程序不一致")
        path = recover_search_path(graph, start, goals, env.history)
        name = "optimal" if width is None else f"beam_{width}"
        initial_plan = result["initial_plan"] or dict(path=[], cost=0.0)
        runtime_paths[name] = path
        paths[name] = dict(
            beam_width=width,
            nodes=[node_ids[start], *(node_ids[edge[2]] for edge in path)],
            actions=[f"{program}({item})" for program, item, _, _ in path],
            events=[
                f"{record.action.kind}({record.action.item})"
                for record in env.history
                if record.action.kind in ("PICKUP", "DELIVER")
            ],
            expected_cost=sum(edge[3] for edge in path),
            realized_cost=env.total_cost,
            physical_steps=len(env.history),
            initial_actions=[f"{program}({item})" for program, item, _, _ in initial_plan["path"]],
            initial_expected_cost=initial_plan["cost"],
        )
        runs[width] = (env, agent, result)
    if not np.isclose(paths["optimal"]["expected_cost"], optimum["cost"], rtol=1e-12, atol=0):
        raise ValueError("不剪枝真实执行的宏路径未达到本程序约束内最优成本")

    # 3. 两个程序各有独立子目录；同题配置与全部真实步骤保留在data，
    # 图只写入figures。最优指本程序约束内的最优，不跨程序混用比较基线。
    data_dir = args.data_dir / schema.lower()
    figure_dir = args.figure_dir / schema.lower()
    figure_dir.mkdir(parents=True, exist_ok=True)
    primary_env, primary_agent, primary_result = runs[beam_width]
    primary_env.save(data_dir)
    selected_name = "optimal" if beam_width is None else f"beam_{beam_width}"
    paths["agent"] = dict(paths[selected_name])
    paths["same_path"] = runtime_paths["optimal"] == runtime_paths[selected_name]
    parameters = dict(
        schema=schema,
        program_control="fixed",
        initial_q=initial_q.tolist(),
        alpha=args.alpha,
        beta=args.beta,
        gamma=args.gamma,
        arrival_reward=args.arrival_reward,
        seed=args.seed,
        step_cost=args.step_cost,
        item_cost=args.item_cost,
        beam_width=beam_width,
        learning=args.learn,
        search_algorithm="layer_synchronous_beam",
    )
    payloads = {
        "agent_trace.json": dict(
            agent="Object-oriented",
            parameters=parameters,
            selection=primary_agent.selection,
            decisions=primary_agent.decisions,
            action_schemas=primary_agent.action_schemas,
            learning=primary_result["settlement"],
            q_after=primary_agent.q.tolist(),
        ),
        "search_graph.json": dict(
            task=problem.name,
            schema=schema,
            parameters=parameters,
            minimum_expected_cost=optimum["cost"],
            start=node_ids[start],
            goals=[node_ids[node] for node in graph if node in goals],
            nodes=[dict(id=node_ids[node], progress=node[0], player_pos=node[1]) for node in graph],
            edges=[
                dict(
                    source=node_ids[source],
                    target=node_ids[target],
                    program=program,
                    item=item,
                    cost=cost,
                )
                for source, edges in graph.items()
                for program, item, target, cost in edges
            ],
            paths=paths,
        ),
        "comparison_trials.json": dict(
            task=problem.to_dict(),
            parameters=parameters,
            runs=[
                dict(
                    beam_width=width,
                    schema=schema,
                    terminated=run_env.terminated,
                    total_cost=run_env.total_cost,
                    total_reward=run_env.total_reward,
                    initial_plan=result["initial_plan"],
                    steps=[asdict(record) for record in run_env.history],
                    selection=run_agent.selection,
                    decisions=run_agent.decisions,
                    action_schemas=run_agent.action_schemas,
                )
                for width, (run_env, run_agent, result) in runs.items()
            ],
        ),
    }
    for name, payload in payloads.items():
        (data_dir / name).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # 4. 搜索图保留三条完成的宏路径；轨迹图并排比较B=1、B=10的真实步骤。
    # CLI指定束宽仍决定主日志；展示对照固定读取runs中的两个独立环境。
    label = f"{schema} · {problem.name} · seed {args.seed}"
    plot_search_graph(graph, start, goals, figure_dir, runtime_paths, label)
    figure = plot_delivery(runs[1][0], agent_label=label, comparison_env=runs[10][0])
    figure.savefig(
        figure_dir / "task_trajectory.png",
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(figure)
    print(f"{schema}：{len(graph)}节点、{sum(len(edges) for edges in graph.values())}边")
    for name in ("optimal", "beam_1", "beam_10"):
        print(f"  {name}: {paths[name]['physical_steps']}步，实际成本{paths[name]['realized_cost']:.3f}")
    print(f"  图片：{figure_dir}；原始数据：{data_dir}")
    return payloads["search_graph.json"]


def main():
    """同一个Problem分别固定两种程序，输出各自的搜索图与实际轨迹。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", type=Path, default=DEFAULT_MAP_PATH)
    parser.add_argument("--problem", type=Path, help="自定义任务；默认与Basic共用不对称示例")
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--gamma", type=float, default=0.9)
    parser.add_argument("--arrival-reward", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--step-cost", type=float, default=0.1)
    parser.add_argument("--item-cost", type=float, default=0.0)
    parser.add_argument("--beam-width", default="1", help="主轨迹束宽；额外固定比较1、10和all")
    parser.add_argument(
        "--learn",
        action="store_true",
        help="可选展示一次终局更新；默认所有对照均不学习",
    )
    parser.add_argument("--verbose", action="store_true", help="显示每次重规划和物理动作")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/object_agent/example")
    parser.add_argument("--figure-dir", type=Path, default=ROOT / "figures/object_agent")
    args = parser.parse_args()
    try:
        beam_width = None if args.beam_width.lower() == "all" else int(args.beam_width)
    except ValueError:
        parser.error("--beam-width必须为正整数或all")
    if beam_width is not None and beam_width < 1:
        parser.error("--beam-width必须为正整数或all")
    if not np.isfinite(args.beta) or args.beta <= 0 or not np.isfinite(1000.0 / args.beta):
        parser.error("固定程序对照需要有限的正beta，且1000/beta为有限值")
    room_map = RoomMap(json.loads(args.layout.read_text(encoding="utf-8")))
    if args.problem:
        problem = Problem.from_file(args.problem)
    else:
        problem = Problem(example_state(room_map), name="asymmetric-example")
    for schema in ObjectAgent.PROGRAMS:
        compare_program(room_map, problem, schema, args, beam_width)


if __name__ == "__main__":
    main()
