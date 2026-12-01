"""步骤1：用固定参数执行一个 Basic 示例，查看选择、轨迹和真实收益。

本文件可以独立运行：默认使用下方内置的不对称单例，也可通过 --problem
读取其他任务。创建环境与 Agent，执行到全部送达，保存真实日志，
绘制同一任务的完整带权搜索图，以及初始布局、B=1和B=10真实轨迹三列图；
不依赖步骤2至步骤6。
Basic 没有程序 Q，也不学习参数。每次交互前先构建带 SR 成本的位置状态
邻接表，按累计成本搜索到目标，再只执行计划首段；交互后重新规划。
主运行默认束宽 B=1，可用 --beam-width all 关闭剪枝；同时在同一任务上
真实执行 B=1、B=10，并将两种实际序列与全局最优序列画在同一图中。

批量认知地图分析则需先生成任务，依赖顺序为3→2→4→5→6。
"""

import argparse
from dataclasses import asdict
from html import escape
import json
from pathlib import Path
import shutil
import subprocess
import sys

from matplotlib import pyplot as plt

# 默认路径相对于项目确定，在编辑器中直接点击运行也能找到示例数据。
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from cognitivemap.agents import BasicAgent
from cognitivemap.environment import DEFAULT_MAP_PATH, DeliveryEnv, Problem, RoomMap
from cognitivemap.environment.visualization import plot_delivery


def example_state(room_map):
    """按房间和房内行优先下标布置 Basic 与 Object 共用的不对称任务。"""
    cells = room_map.room_cells
    return {
        "player_pos": cells["L0"][4],
        "item_positions": {"a": cells["L9"][5], "b": cells["L3"][2], "c": cells["L8"][4]},
        "target_positions": {"goala": cells["L7"][1], "goalb": cells["L6"][5], "goalc": cells["L4"][2]},
        "progress": dict.fromkeys("abc", 0),
    }


def run_task(env, agent, show_plan=True):
    """执行到终止，返回真实取送事件与开局计划，供核对重规划的影响。

    调用前必须通过 env.reset(problem) 开始新任务，不支持从已有历史中途接管。
    此处重置 Agent 的目标、阶段和决策记录；agent.act 绑定内部 schema 并返回
    物理动作，env.step 推进真实状态、记录成本与奖励并判断任务是否完成。
    """
    agent.reset(env.problem)
    initial_plan = None
    while not env.terminated:
        action = agent.act(env.state)
        if not env.history:
            # act 已经规划，但尚未改变环境；展示第一次搜索得到的完整序列。
            # 后续每次交互都按真实反馈重新搜索，不承诺执行此处展示的后续边。
            initial_plan = agent.planning
            if show_plan:
                print("初始计划：", " → ".join(f"{program}({item})" for program, item, _, _ in initial_plan["path"]))
                print(f"初始计划期望成本：{initial_plan['cost']:.3f}")
        _, _, _, info = env.step(action)
        agent.observe(info["record"])
    agent.finish_trial(learn=False)
    return dict(
        events=[record.action for record in env.history if record.action.kind in ("PICKUP", "DELIVER")],
        initial_plan=initial_plan,
    )


def plot_search_graph(graph, start, goals, figure_dir, paths, task_label):
    """只绘制本次示例的完整搜索图，并在边上标出成本与三种路径。

    图直接读取 Agent 的带权邻接表，不按束宽删边或重新计算成本。
    最优、B=1、B=10分别使用绿、紫红、深蓝；共用边采用多色并行线。
    task_label 与布局轨迹图共用，明确两张图的任务及随机种子一致。
    """
    dot = shutil.which("dot")
    if dot is None:
        raise RuntimeError("绘制搜索图需要 Graphviz 的 dot 可执行程序，请安装 Graphviz 并加入 PATH")
    names = ("optimal", "beam_1", "beam_10")
    captions = dict(optimal="Optimal", beam_1="B=1", beam_10="B=10")
    colors = dict(optimal="#009E73", beam_1="#CC3674", beam_10="#1C3F8A")
    # 三种Agent的运行搜索边均为单次取件或交付，用同一套符号标注。
    symbols = {"CollectItem": "C", "DeliverItem": "D"}
    descriptions = {"CollectItem": "CollectItem", "DeliverItem": "DeliverItem"}
    programs = {edge[0] for edges in graph.values() for edge in edges}
    legend = " · ".join(
        f"{symbol}: {descriptions[program]}" for program, symbol in symbols.items() if program in programs
    )
    totals = {name: sum(edge[3] for edge in paths[name]) for name in names}
    owners = {}
    for name in names:
        source = start
        for program, item, target, _ in paths[name]:
            owners.setdefault((source, program, item, target), []).append(name)
            source = target
    ordered = sorted(graph, key=lambda node: (sum(node[0]), node[0], node[1]))
    identifiers = {node: f"n{index}" for index, node in enumerate(ordered)}
    edge_count = sum(map(len, graph.values()))
    lines = [
        "digraph Search {",
        'graph [rankdir=BT, bgcolor="white", splines=true, overlap=false,',
        "       nodesep=0.34, ranksep=1.05, pad=0.18, margin=0, dpi=180,",
        '       outputorder=edgesfirst, fontname="DejaVu Sans", labelloc=t,',
        '       label=<<TABLE BORDER="0" CELLBORDER="0" CELLSPACING="0" CELLPADDING="4">',
        f'<TR><TD COLSPAN="3"><FONT POINT-SIZE="18">{escape(task_label)} · search graph</FONT></TD></TR>',
        f'<TR><TD COLSPAN="3"><FONT POINT-SIZE="10">{len(graph)} states · {edge_count} actions · SR expected cost</FONT></TD></TR>',
        "<TR>"
        + "".join(
            f'<TD><FONT COLOR="{colors[name]}" POINT-SIZE="12">{captions[name]}: {totals[name]:.2f}</FONT></TD>'
            for name in names
        )
        + "</TR>",
        f'<TR><TD COLSPAN="3"><FONT POINT-SIZE="9">Parallel colours: shared action · {escape(legend)}</FONT></TD></TR>',
        "</TABLE>>];",
        'node [shape=box, style="rounded,filled", fillcolor="white", color="#737B85",',
        '      fontname="DejaVu Sans", fontsize=10, margin="0.10,0.065", penwidth=0.75];',
        'edge [fontname="DejaVu Sans", fontsize=9, arrowsize=0.60, penwidth=0.65];',
    ]
    for node in ordered:
        progress, position = node
        label = "".join(map(str, progress)) + f"\np{position}"
        attributes = [f"label={json.dumps(label)}"]
        if node == start:
            attributes.extend(['fillcolor="#EDF2F6"', 'color="#4B5B69"', "penwidth=1.35"])
        elif node in goals:
            attributes.extend(['fillcolor="#F2F5ED"', 'color="#69764E"', "penwidth=1.15", "peripheries=2"])
        lines.append(f'{identifiers[node]} [{", ".join(attributes)}];')
    for rank in sorted({sum(node[0]) for node in graph}):
        members = " ".join(identifiers[node] for node in ordered if sum(node[0]) == rank)
        lines.append(f"{{rank=same; {members};}}")
    for source, edges in graph.items():
        for program, item, target, cost in edges:
            selected = owners.get((source, program, item, target), [])
            edge_color = ":".join(colors[name] for name in selected) if selected else "#B9C0C8"
            label_color = "#27313B" if selected else "#7B838C"
            width = 2.0 if selected else 0.65
            symbol = symbols[program]
            label = f"{symbol}({item}) {cost:.2f}"
            # 高亮成本标签使用白底，避免并行路径线穿过数字。
            dot_label = json.dumps(label)
            if selected:
                dot_label = (
                    '<<TABLE BORDER="0" CELLBORDER="0" CELLSPACING="0" CELLPADDING="2">'
                    f'<TR><TD BGCOLOR="white"><B>{escape(label)}</B></TD></TR></TABLE>>'
                )
            lines.append(
                f"{identifiers[source]} -> {identifiers[target]} "
                f'[label={dot_label}, color="{edge_color}", fontcolor="{label_color}", penwidth={width}];'
            )
    lines.append("}")
    path = figure_dir / "example_search_graph.png"
    subprocess.run([dot, "-Tpng", "-o", str(path)], input="\n".join(lines), text=True, check=True, capture_output=True)


def main():
    """执行主示例与两种束宽对照，保存真实日志及三路径对比图。"""
    # 固定默认值使直接点击即可复现；命令行参数用于明确改变示例条件。
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", type=Path, default=DEFAULT_MAP_PATH)
    parser.add_argument("--problem", type=Path, help="自定义任务文件；省略时使用本脚本内置的不对称单例")
    parser.add_argument("--step-cost", type=float, default=0.1)
    parser.add_argument("--item-cost", type=float, default=0.0)
    parser.add_argument("--gamma", type=float, default=0.9)
    parser.add_argument("--arrival-reward", type=float, default=1.0)
    parser.add_argument("--beam-width", default="1", help="每层保留的候选路径数；all 表示逐层不剪枝")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/basic_agent/example")
    parser.add_argument("--figure-dir", type=Path, default=ROOT / "figures/basic_agent")
    args = parser.parse_args()
    try:
        beam_width = None if args.beam_width.lower() == "all" else int(args.beam_width)
    except ValueError:
        parser.error("--beam-width 必须为正整数或 all")
    if beam_width is not None and beam_width < 1:
        parser.error("--beam-width 必须为正整数或 all")

    # RoomMap 描述固定空间；Problem 读取本局初态、完成目标与物品配对。
    room_map = RoomMap(json.loads(args.layout.read_text(encoding="utf-8")))
    if args.problem:
        problem = Problem.from_file(args.problem)
    else:
        problem = Problem(example_state(room_map), name="asymmetric-example")
    env = DeliveryEnv(room_map, step_cost=args.step_cost, item_cost=args.item_cost)
    env.reset(problem)
    agent = BasicAgent(
        room_map,
        gamma=args.gamma,
        arrival_reward=args.arrival_reward,
        seed=args.seed,
        step_cost=args.step_cost,
        item_cost=args.item_cost,
        beam_width=beam_width,
    )
    result = run_task(env, agent)
    events = result["events"]
    # 保存并绘制初态的完整可达图；它包含所有合法分支，束宽只影响搜索候选。
    graph = agent.build_cognitive_map(problem.initial_state)
    items = sorted(problem.initial_state["progress"])
    start = (tuple(problem.initial_state["progress"][item] for item in items), problem.initial_state["player_pos"])
    goals = {node for node in graph if all(node[0][items.index(item)] == stage for item, stage in problem.goal.items())}
    node_ids = {node: f"{''.join(map(str, node[0]))}@{node[1]}" for node in graph}
    # 独立评估器逐层穷举有限任务图，只读同一图的成本，不消耗执行 Agent 的随机流。
    evaluator = BasicAgent(
        room_map,
        gamma=args.gamma,
        arrival_reward=args.arrival_reward,
        seed=args.seed,
        step_cost=args.step_cost,
        item_cost=args.item_cost,
    )
    optimum = evaluator.search(graph, start, goals, beam_width=None)
    # 同题、同成本、同种子分别执行 B=1 与 B=10；主运行可直接复用，不重复采集。
    runs = {beam_width: (env, agent, result)}
    for width in (1, 10):
        if width in runs:
            continue
        comparison_env = DeliveryEnv(room_map, step_cost=args.step_cost, item_cost=args.item_cost)
        comparison_env.reset(problem)
        comparison_agent = BasicAgent(
            room_map,
            gamma=args.gamma,
            arrival_reward=args.arrival_reward,
            seed=args.seed,
            step_cost=args.step_cost,
            item_cost=args.item_cost,
            beam_width=width,
        )
        runs[width] = (comparison_env, comparison_agent, run_task(comparison_env, comparison_agent, show_plan=False))
    runtime_paths = {"optimal": optimum["path"]}
    paths = {}
    # 宏路径只从真实成功交互恢复，不把开局搜索结果当作已经执行的序列。
    for width, (run_env, _, run_result) in runs.items():
        name = f"beam_{width}" if width is not None else "beam_all"
        path, node = [], start
        for record in run_env.history:
            if record.action.kind not in ("PICKUP", "DELIVER"):
                continue
            program = "CollectItem" if record.action.kind == "PICKUP" else "DeliverItem"
            target = (tuple(record.next_state["progress"][item] for item in items), record.next_state["player_pos"])
            edge = next(edge for edge in graph[node] if edge[:3] == (program, record.action.item, target))
            path.append(edge)
            node = target
        runtime_paths[name] = path
        initial_plan = run_result["initial_plan"] or dict(path=[], cost=0.0)
        paths[name] = dict(
            nodes=[node_ids[start], *(node_ids[edge[2]] for edge in path)],
            actions=[f"{program}({item})" for program, item, _, _ in path],
            expected_cost=sum(edge[3] for edge in path),
            realized_cost=run_env.total_cost,
            physical_steps=len(run_env.history),
            initial_actions=[f"{program}({item})" for program, item, _, _ in initial_plan["path"]],
            initial_expected_cost=initial_plan["cost"],
        )
    paths["optimal"] = dict(
        nodes=[node_ids[start], *(node_ids[edge[2]] for edge in optimum["path"])],
        actions=[f"{program}({item})" for program, item, _, _ in optimum["path"]],
        expected_cost=optimum["cost"],
    )
    selected_name = f"beam_{beam_width}" if beam_width is not None else "beam_all"
    paths["agent"] = dict(paths[selected_name], beam_width=beam_width)
    paths["same_path"] = runtime_paths["optimal"] == runtime_paths[selected_name]
    # 环境日志是实际执行的依据；决策日志另外说明“为什么选择这个目标”。
    env.save(args.data_dir)
    (args.data_dir / "comparison_trials.json").write_text(
        json.dumps(
            {
                "task": problem.to_dict(),
                "parameters": {
                    "gamma": args.gamma,
                    "arrival_reward": args.arrival_reward,
                    "step_cost": args.step_cost,
                    "item_cost": args.item_cost,
                    "seed": args.seed,
                    "search_algorithm": "layer_synchronous_beam",
                },
                "runs": [
                    {
                        "beam_width": width,
                        "terminated": runs[width][0].terminated,
                        "total_cost": runs[width][0].total_cost,
                        "total_reward": runs[width][0].total_reward,
                        "steps": [asdict(record) for record in runs[width][0].history],
                        "decisions": runs[width][1].decisions,
                        "action_schemas": runs[width][1].action_schemas,
                    }
                    for width in (1, 10)
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (args.data_dir / "search_graph.json").write_text(
        json.dumps(
            {
                "task": problem.name,
                "parameters": {
                    "gamma": args.gamma,
                    "arrival_reward": args.arrival_reward,
                    "seed": args.seed,
                    "step_cost": args.step_cost,
                    "item_cost": args.item_cost,
                    "beam_width": beam_width,
                    "search_algorithm": "layer_synchronous_beam",
                },
                "start": node_ids[start],
                "goals": [node_ids[node] for node in graph if node in goals],
                "nodes": [dict(id=node_ids[node], progress=node[0], player_pos=node[1]) for node in graph],
                "edges": [
                    dict(source=node_ids[node], target=node_ids[target], program=program, item=item, cost=cost)
                    for node, edges in graph.items()
                    for program, item, target, cost in edges
                ],
                "paths": paths,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    # 决策日志独立于环境轨迹：记录实际执行的首边及其候选成本。
    (args.data_dir / "agent_trace.json").write_text(
        json.dumps(
            {
                "agent": "Basic",
                "parameters": {
                    "gamma": args.gamma,
                    "arrival_reward": args.arrival_reward,
                    "seed": args.seed,
                    "beam_width": beam_width,
                    "search_algorithm": "layer_synchronous_beam",
                    "tie_rtol": 1e-12,
                    "tie_atol": 0.0,
                },
                "decisions": agent.decisions,
                "action_schemas": agent.action_schemas,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    # 图固定比较同一任务的两种束宽；CLI主运行仍单独保存在环境日志中。
    # 两列轨迹直接读取各自已执行的环境，不用开局计划重建物理路线。
    task_label = f"Basic · {problem.name} · seed {args.seed}"
    figure = plot_delivery(runs[1][0], agent_label=task_label, comparison_env=runs[10][0])
    args.figure_dir.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.figure_dir / "task_trajectory.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    plot_search_graph(
        graph,
        start,
        goals,
        args.figure_dir,
        {name: runtime_paths[name] for name in ("optimal", "beam_1", "beam_10")},
        task_label,
    )

    # 本例的每次成功取送产生1单位奖励；导航到达奖励仅供 SR 内部选动作。
    print(
        f"地图：{len(room_map.room_cells)}个房间，{len(room_map.cells)}个格，{len(room_map.layout['doors'])}对一步门传送"
    )
    print("程序：", " → ".join(f"{d['selected']['program']}({d['selected']['item']})" for d in agent.decisions))
    print("事件：", " → ".join(str(event) for event in events))
    print(f"进度：{env.progress}；完成：{env.terminated}；物理步数：{len(env.history)}")
    print(f"总成本：{env.total_cost:.3f}；外部收益：{env.total_reward:.3f} = {len(events)} − 总成本")
    print(f"任务配置与完整轨迹：{args.data_dir}")
    print(f"任务与轨迹图：{args.figure_dir / 'task_trajectory.png'}")
    print(f"完整搜索图：{len(graph)}节点、{sum(map(len, graph.values()))}边；每条边已标注SR成本")
    print(
        f"最优路径SR成本：{paths['optimal']['expected_cost']:.3f}；"
        f"B=1实际路径SR成本：{paths['beam_1']['expected_cost']:.3f}；"
        f"B=10实际路径SR成本：{paths['beam_10']['expected_cost']:.3f}"
    )
    print(f"真实步数：B=1为{paths['beam_1']['physical_steps']}步；B=10为{paths['beam_10']['physical_steps']}步")
    print(f"搜索图：{args.figure_dir / 'example_search_graph.png'}")


if __name__ == "__main__":
    main()
