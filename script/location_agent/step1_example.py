"""第1步：用固定参数演示 LocationAgent 完成一题，适合先阅读执行过程。

默认使用内置的房间承诺例子：R1 的 L1、L3 开局同时有工作，先清空 L1。
三个区域 Q 从零开始，演示不学习；--problem 可读取其他任务。
--learn开启成功终局的区域收益更新；所有实际动作、区域调用与内部选择分别保存。
--beam-width控制区域内搜索的束宽，默认1，none表示不剪枝；--no-plot仅保存数据。
绘图时额外独立执行同题B=1和B=10，三列显示初始任务与两条真实轨迹。

输入为地图 JSON、单题 Problem JSON 和命令行参数；输出为逐步打印、真实执行日志、
Agent 内部记录、task_trajectory.png 和当前任务的双尺度认知图 cognitive_map.png。
此例独立于第2～6步的批量认知地图分析，不生成批量任务或批量理论文件。
"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle

# 从脚本位置找到项目根目录，使“直接点击运行”和在项目根目录运行得到相同的默认路径。
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from cognitivemap.agents import LocationAgent
from cognitivemap.environment import DeliveryEnv, Problem, RoomMap
from cognitivemap.environment.visualization import plot_delivery
from script.basic_agent.step6_plot import COLLECT, DELIVER, STYLE, _positions
from script.location_agent.step2_theory import build_regional_call_map
from script.location_agent.step3_generate_tasks import parse_beam_width
from script.object_agent.step6_plot import BACKGROUND, _basic_graph, _draw_graph

EXAMPLE = ROOT / "data/maps/rooms_pddl_001"
# 保持房间承诺示例的语义：a、b 和 goala 在 L1，c 在同区的 L3。
# 这里的格子编号对应新的固定布局，玩家从 L0 中心开始。
EXAMPLE_STATE = {
    "player_pos": 34,
    "item_positions": {"a": 24, "b": 19, "c": 13},
    "target_positions": {"goala": 20, "goalb": 82, "goalc": 40},
    "progress": {"a": 0, "b": 0, "c": 0},
}


def run_task(env, agent, learn=False, verbose=True):
    """执行到任务完成，返回终局结算与逐次搜索记录，并打印三个尺度的执行过程。

    agent.act 负责决定下一次物理动作，env.step 才真正改变环境并计算奖励。
    区域/房间的内部选择记录只用来解释行为，不代替环境的实际执行记录。
    reset 清空上一局的执行上下文；是否更新已有 Q 由最终的 learn 参数控制。
    verbose只控制打印，对照运行关闭打印后仍保存同样的真实执行和搜索记录。
    """
    agent.reset(env.problem)
    searches = []
    while not env.terminated:
        # 一次 act 可能新选区域、新选取送目标，也可能只是继续朝已有目标移动。
        # 比较记录长度，只在发生新选择时打印，避免每个移动步重复输出相同决策。
        previous_selections, previous_decisions = len(agent.selections), len(agent.decisions)
        action = agent.act(env.state)
        if verbose and len(agent.selections) != previous_selections:
            selection = agent.selections[-1]
            probabilities = "，".join(
                f"{region}={probability:.3f}" for region, probability in zip(agent.PROGRAMS, selection["probabilities"])
            )
            print(f"\n区域Q：{selection['q']}；可用区域：{selection['available']}")
            print(f"区域概率：{probabilities}；选择：{selection['selected']}")
        if len(agent.decisions) != previous_decisions:
            searches.append(dict(step=len(env.history), region=agent.region, room=agent.room, **agent.planning))
            if verbose:
                decision = agent.decisions[-1]
                selected = decision["selected"]
                candidates = "；".join(
                    f"{candidate['room']}:{candidate['program']}({candidate['item']})={candidate['cost']:.3f}"
                    for candidate in decision["candidates"]
                )
                print(f"候选期望成本：{candidates}")
                print(
                    f"选择：{selected['program']}({selected['item']})，"
                    f"目标{selected['room']}:c{selected['target']}；当前区域={agent.region}"
                )
                print(
                    "区域内计划：",
                    " → ".join(f"{program}({item})" for program, item, _, _ in agent.planning["path"]),
                    f"；累计期望成本={agent.planning['cost']:.3f}",
                )
        # 环境每次只推进一个物理步。即使 Navigate 尚未完成，本步成本也立即计入 reward。
        _, reward, _, info = env.step(action)
        record = info["record"]
        agent.observe(record)
        if verbose:
            position, next_position = record.state["player_pos"], record.next_state["player_pos"]
            before_room, after_room = env.map.cell_rooms[position], env.map.cell_rooms[next_position]
            completed = (
                f"；完成{action.kind}({action.item})"
                if record.state["progress"] != record.next_state["progress"]
                else ""
            )
            print(
                f"t={record.index + 1:02d}  {before_room}:c{position} "
                f"--{action.kind}--> {after_room}:c{next_position}  "
                f"进度={''.join(map(str, env.progress))}，当前区域={agent.region}，"
                f"reward={reward:+.3f}{completed}"
            )
    # 最终step后显式结算，关闭最后一次区域调用并保留其完整步骤区间。
    settlement = agent.finish_trial(learn=learn)
    return settlement, searches


def plot_example(env, agent, comparison_env, comparison_agent):
    """在初始任务、B=1与B=10三列上分别标注首次区域和房间，不重算路径。

    轮廓来自固定地图，首次区域和房间来自本次真实记录，读取其他任务时
    也不会硬编码为 R1/L1。首次房间以成功交互为准，不把途经房间算作承诺。
    env与comparison_env分别来自B=1、B=10，初态面板沿用B=1的首次工作标注。
    """
    figure = plot_delivery(env, agent_label="Location", comparison_env=comparison_env)
    # 只处理前三个地图面板；后面的事件时间线不能叠加房间与区域边框。
    trials = ((env, agent), (env, agent), (comparison_env, comparison_agent))
    for ax, (run_env, run_agent) in zip(figure.axes[:3], trials):
        first_region = run_agent.region_calls[0]["region"]
        first_interaction = next(record for record in run_env.history if record.action.kind in ("PICKUP", "DELIVER"))
        first_room = run_env.map.cell_rooms[first_interaction.next_state["player_pos"]]
        # 给三个房间组成的区域画轻量外框，突出开局选中的区域。
        for region, rooms in run_env.map.layout["regions"].items():
            rows, cols = zip(*(run_env.map.layout["rooms"][room] for room in rooms))
            color = "#009E73" if region == first_region else "#a5adb2"
            ax.add_patch(
                Rectangle(
                    (min(cols) - 1.85, min(rows) - 1.85),
                    max(cols) - min(cols) + 3.7,
                    max(rows) - min(rows) + 3.7,
                    fill=False,
                    edgecolor=color,
                    linewidth=0.75,
                    linestyle=(0, (4, 3)),
                    zorder=0.5,
                )
            )
            ax.text(max(cols) + 1.5, min(rows) - 2.45, region, color=color, fontsize=7.5, ha="right")

        # 只强调第一个真正执行取送的房间；房间标签复用原位置，避免增加说明框。
        row, col = run_env.map.layout["rooms"][first_room]
        ax.add_patch(
            Rectangle(
                (col - 1.5, row - 1.5),
                3,
                3,
                facecolor="#e6f3ee",
                edgecolor="#009E73",
                linewidth=1.0,
                zorder=1.5,
            )
        )
        for label in ax.texts:
            if label.get_text() == first_room:
                label.set_text(f"{first_room} · first")
                label.set_color("#009E73")
    return figure


def plot_cognitive_map(cognitive_map):
    """三列展示当前任务的取送、动作区域与区域调用理论图。

    左、中图共用完整基础图与合法边，只分别按取送动作、目标所属区域着色；
    右图把完整 WorkInRegion 调用作为边。三图都只在显示时合并进度，
    位置、区域及调用来源仍保存在导出数据中，图中不赋唯一成本或概率。
    """
    interactions = cognitive_map["interaction_projection"]
    projection = cognitive_map["projection"]
    colors = {"R1": "#009E73", "R2": "#0072B2", "R3": "#E69F00"}
    basic_nodes, basic_edges = _basic_graph()
    basic_positions = _positions(basic_nodes, basic_edges)
    active_edges = {(edge["source"], edge["target"]) for edge in interactions["edges"]}
    region_edge_colors = {(edge["source"], edge["target"]): colors[edge["region"]] for edge in interactions["edges"]}

    # 1. 区域图按调用边界的总进度分层。层间等距只用于排版，不表示真实
    # 成本或单次交互次数；与左图同为由下至上的进度增加方向。
    layers = {}
    for progress in sorted(projection["nodes"], reverse=True):
        layers.setdefault(sum(map(int, progress)), []).append(progress)
    positions = {}
    for depth, rank in enumerate(sorted(layers)):
        nodes = layers[rank]
        for index, progress in enumerate(nodes):
            positions[progress] = (2.5 * (index - (len(nodes) - 1) / 2), depth * 2.0)

    with plt.rc_context(STYLE):
        figure, axes = plt.subplots(1, 3, figsize=(16, 6.6), gridspec_kw={"width_ratios": [1.5, 1.5, 1.0]})
        figure.subplots_adjust(left=0.025, right=0.98, top=0.86, bottom=0.13, wspace=0.18)
        figure.text(0.5, 0.98, "Location · Theory", ha="center", va="top", fontsize=11)

        # 2. 左、中图严格使用同一背景、节点、坐标和活跃边。左图按动作
        # 类型着色；中图只替换活跃边颜色，区域归属取自本题的交互目标。
        panel_titles = ("a  Collect / Deliver", "b  Action regions")
        panel_colors = (None, region_edge_colors)
        for column in range(2):
            ax = axes[column]
            _draw_graph(ax, basic_nodes, basic_edges, basic_positions, active_edges, edge_colors=panel_colors[column])
            ax.set_title(panel_titles[column], loc="left", fontsize=10, pad=23)
            ax.text(
                0.5,
                1.025,
                f"Active: {len(interactions['nodes'])} nodes · {len(active_edges)} edges",
                transform=ax.transAxes,
                ha="center",
                fontsize=8,
                color="#555555",
            )
            if column == 0:
                handles = [
                    Line2D([], [], color=COLLECT, linewidth=1, label="Collect"),
                    Line2D([], [], color=DELIVER, linewidth=1, label="Deliver"),
                ]
            else:
                handles = [Line2D([], [], color=color, linewidth=1, label=region) for region, color in colors.items()]
            handles.append(Line2D([], [], color=BACKGROUND, linewidth=1, label="Basic actions"))
            ax.legend(
                handles=handles,
                loc="upper center",
                bbox_to_anchor=(0.5, -0.045),
                ncol=len(handles),
                frameon=False,
                fontsize=8,
            )

        # 3. 右图每条箭头跨越一次完整区域调用，全部合法边等宽实线，
        # 用区域颜色和标签表示调用身份，不把单次实际选择当成理论约束。
        ax = axes[2]
        for edge in projection["edges"]:
            source = positions[edge["source"]]
            target = positions[edge["target"]]
            dx, dy = target[0] - source[0], target[1] - source[1]
            length = (dx * dx + dy * dy) ** 0.5
            start = (source[0] + 0.29 * dx / length, source[1] + 0.29 * dy / length)
            end = (target[0] - 0.30 * dx / length, target[1] - 0.30 * dy / length)
            color = colors[edge["region"]]
            ax.add_patch(
                FancyArrowPatch(
                    start,
                    end,
                    arrowstyle="-|>",
                    mutation_scale=10,
                    linewidth=1.15,
                    color=color,
                    shrinkA=0,
                    shrinkB=0,
                    gid=f"{edge['source']}->{edge['target']}:{edge['region']}",
                )
            )
            label_offset = -0.28 if source[0] + target[0] < 0 else 0.28
            ax.text(
                (source[0] + target[0]) / 2 + label_offset,
                (source[1] + target[1]) / 2,
                edge["region"],
                ha="center",
                va="center",
                color=color,
                fontsize=8,
            )

        for progress, position in positions.items():
            ax.add_patch(Circle(position, radius=0.26, facecolor="white", edgecolor="#333333", linewidth=0.8, zorder=3))
            ax.text(*position, progress, ha="center", va="center", fontsize=8, zorder=4)
        xs, ys = zip(*positions.values())
        ax.set_xlim(min(xs) - 0.55, max(xs) + 0.55)
        ax.set_ylim(min(ys) - 0.45, max(ys) + 0.45)
        ax.set_aspect("equal")
        ax.set_axis_off()
        ax.set_title("c  Regional calls", loc="left", fontsize=10, pad=23)
        ax.text(
            0.5,
            1.025,
            f"{len(positions)} nodes · {len(projection['edges'])} edges",
            transform=ax.transAxes,
            ha="center",
            fontsize=8,
            color="#555555",
        )
    return figure


def main():
    """加载一题、构建环境与 Agent、执行并分别保存环境事实和内部决策解释。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", type=Path, default=EXAMPLE / "grid_layout.json")
    parser.add_argument("--problem", type=Path, help="读取其他任务；默认运行内置的房间承诺例子")
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--gamma", type=float, default=0.9)
    parser.add_argument("--arrival-reward", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--step-cost", type=float, default=0.1)
    parser.add_argument("--item-cost", type=float, default=0.0)
    parser.add_argument("--beam-width", type=parse_beam_width, default=1, help="搜索束宽，默认1；none表示不剪枝")
    parser.add_argument("--learn", action="store_true", help="成功完成后更新本局使用过的区域Q；默认不学习")
    parser.add_argument("--no-plot", action="store_true", help="仅运行并保存数据，不生成轨迹图或双尺度认知图")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/location_delivery_run")
    parser.add_argument("--figure-dir", type=Path, default=ROOT / "figures/location_agent")
    args = parser.parse_args()

    # RoomMap 是固定空间；Problem 提供本题配对、物品位置和目标。
    room_map = RoomMap(json.loads(args.layout.read_text(encoding="utf-8")))
    env = DeliveryEnv(
        room_map,
        step_cost=args.step_cost,
        item_cost=args.item_cost,
    )
    if args.problem is None:
        problem = Problem(EXAMPLE_STATE, name="room-commitment-example")
    else:
        problem = Problem.from_file(args.problem)
    env.reset(problem)
    # 两种束宽使用同一份参数，但各自创建 Agent、随机流和空间缓存。
    agent_parameters = {
        "gamma": args.gamma,
        "arrival_reward": args.arrival_reward,
        "alpha": args.alpha,
        "beta": args.beta,
        "seed": args.seed,
        "step_cost": args.step_cost,
        "item_cost": args.item_cost,
    }
    agent = LocationAgent(room_map, beam_width=args.beam_width, **agent_parameters)
    # 同时保存默认值和实际使用值，后续看图或复查日志时无需猜测当时的运行参数。
    parameters = {
        "alpha": args.alpha,
        "beta": args.beta,
        "gamma": args.gamma,
        "arrival_reward": args.arrival_reward,
        "seed": args.seed,
        "beam_width": args.beam_width,
        "search_algorithm": "layer_synchronous_beam",
        "initial_q": agent.q.tolist(),
        "step_cost": args.step_cost,
        "item_cost": args.item_cost,
        "learning": args.learn,
    }
    print("固定参数：", json.dumps(parameters, ensure_ascii=False))
    learning, searches = run_task(env, agent, learn=args.learn)
    # 环境日志记录真正发生的动作/状态/反馈；agent_trace 另外记录区域与目标选择过程。
    env.save(args.data_dir)
    (args.data_dir / "agent_trace.json").write_text(
        json.dumps(
            {
                "agent": "Location-oriented",
                "program_order": list(agent.PROGRAMS),
                "parameters": parameters,
                "selections": agent.selections,
                "decisions": agent.decisions,
                "searches": searches,
                "region_calls": agent.region_calls,
                "action_schemas": agent.action_schemas,
                "learning": learning,
                "q_after": agent.q.tolist(),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    # 单任务理论图由全部合法区域内展开构成；观察边只读取这次实际调用。
    # 建图不采样、不改变已执行轨迹，--no-plot 也保留可检查的图数据。
    cognitive_map = build_regional_call_map(agent)
    (args.data_dir / "region_cognitive_map.json").write_text(
        json.dumps(cognitive_map, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    # 三列轨迹只比较固定B=1/B=10；CLI主束宽仍决定前面单独保存的日志与认知图。
    # --no-plot仅运行主束宽，不为未请求的图额外执行对照。
    if not args.no_plot:
        runs = {args.beam_width: (env, agent, learning, searches)}
        for width in (1, 10):
            if width in runs:
                continue
            comparison_env = DeliveryEnv(room_map, step_cost=args.step_cost, item_cost=args.item_cost)
            comparison_env.reset(problem)
            comparison_agent = LocationAgent(room_map, beam_width=width, **agent_parameters)
            # 对照从主运行开局的Q开始，绝不继承主运行终局学习后的Q。
            comparison_agent.q[:] = parameters["initial_q"]
            settlement, comparison_searches = run_task(
                comparison_env, comparison_agent, learn=args.learn, verbose=False
            )
            runs[width] = (comparison_env, comparison_agent, settlement, comparison_searches)

        # 保存真实物理步骤及各自搜索、区域调用；后续重画不需要再执行Agent。
        comparison_trials = {
            "task": problem.to_dict(),
            "parameters": {key: value for key, value in parameters.items() if key != "beam_width"},
            "primary_beam_width": args.beam_width,
            "runs": [
                {
                    "beam_width": width,
                    "terminated": runs[width][0].terminated,
                    "total_cost": runs[width][0].total_cost,
                    "total_reward": runs[width][0].total_reward,
                    "steps": [asdict(record) for record in runs[width][0].history],
                    "selections": runs[width][1].selections,
                    "decisions": runs[width][1].decisions,
                    "region_calls": runs[width][1].region_calls,
                    "action_schemas": runs[width][1].action_schemas,
                    "learning": runs[width][2],
                    "searches": runs[width][3],
                    "q_after": runs[width][1].q.tolist(),
                }
                for width in (1, 10)
            ],
        }
        (args.data_dir / "comparison_trials.json").write_text(
            json.dumps(comparison_trials, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        figure = plot_example(runs[1][0], runs[1][1], runs[10][0], runs[10][1])
        args.figure_dir.mkdir(parents=True, exist_ok=True)
        figure.savefig(args.figure_dir / "task_trajectory.png", dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(figure)
        figure = plot_cognitive_map(cognitive_map)
        figure.savefig(args.figure_dir / "cognitive_map.png", dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(figure)

    # 最后分别概括“取送事件顺序”和“区域调用顺序”，两者不是同一种时间尺度。
    events = [
        f"{record.action.kind}({record.action.item})"
        for record in env.history
        if record.state["progress"] != record.next_state["progress"]
    ]
    print("\n实际取送序列：", " → ".join(str(event) for event in events))
    print("区域调用顺序：", " → ".join(call["region"] for call in agent.region_calls))
    print(f"进度：{env.progress}；完成：{env.terminated}；物理步数：{len(env.history)}")
    print(f"总成本：{env.total_cost:.3f}；真实收益：{env.total_reward:.3f}")
    print(f"区域累计收益：{learning['returns']}")
    print(f"终局学习：{'开启' if args.learn else '关闭'}；Q：{learning['q_before']} → {learning['q_after']}")
    print(f"任务与完整记录：{args.data_dir}")
    if not args.no_plot:
        print(f"初始任务和实际轨迹：{args.figure_dir / 'task_trajectory.png'}")
        print(f"当前任务的双尺度认知图：{args.figure_dir / 'cognitive_map.png'}")


if __name__ == "__main__":
    main()
