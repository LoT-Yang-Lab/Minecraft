"""取送组织实验共用的地图、任务构造与外部行为分类。"""

import hashlib
import json
from pathlib import Path

from cognitivemap.environment import Problem, RoomMap


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "organization_experiment"
SCREENING_DIR = ROOT / "data" / "task_screening"
CATEGORIES = ("Package", "Batch", "Mixed")
POSITIONS = ("A1", "A2", "A3", "B1", "B2", "B3")


def parse_beam_width(value):
    """命令行接受 1 或 unlimited；Agent 用 None 表示枚举完整可行路径。"""
    if value == "1":
        return 1
    if value == "unlimited":
        return None
    raise ValueError("搜索宽度可选 1 或 unlimited")


def width_data_dir(beam_width):
    """宽度 1 沿用原实验目录；不限宽的结果单独保存，便于逐题配对比较。"""
    if beam_width is None:
        return DATA_DIR / "unlimited"
    if beam_width == 1:
        return DATA_DIR
    raise ValueError("当前实验比较宽度 1 和不限宽两种条件")


def load_world():
    """复用筛选题库的格子编号和玩家起点；更换地图后禁止沿用旧题号。"""
    manifest = json.loads((SCREENING_DIR / "manifest.json").read_text(encoding="utf-8"))
    map_bytes = (ROOT / manifest["map"]).read_bytes()
    if hashlib.sha256(map_bytes).hexdigest() != manifest["map_sha256"]:
        raise ValueError("固定地图已更改，当前题库的格子编号与实验地图不再可核对。")
    return RoomMap(json.loads(map_bytes)), int(manifest["start_cell"])


def make_problem(row, start_cell):
    """Ai 是物品取件格，Bi 是同一件物品的目的地；每次开局从空背包开始。"""
    items = ("a", "b", "c")
    state = dict(
        player_pos=int(start_cell),
        progress={item: 0 for item in items},
        item_positions={item: int(getattr(row, f"A{i}")) for i, item in enumerate(items, 1)},
        target_positions={f"goal{item}": int(getattr(row, f"B{i}")) for i, item in enumerate(items, 1)},
    )
    return Problem(state, name=f"task_{row.task_id}")


def pattern(events):
    """按真实的六次成功交互分类，先检查每件货物取和送的身份与顺序。"""
    collected, delivered, order = set(), set(), []
    for kind, item in events:
        if kind == "PICKUP" and item not in collected:
            collected.add(item)
            order.append("C")
        elif kind == "DELIVER" and item in collected and item not in delivered:
            delivered.add(item)
            order.append("D")
        else:
            raise ValueError(f"不合法的取送交互 {kind}({item})")
    if len(order) != 6 or len(delivered) != 3:
        raise ValueError("三件货物须各取送一次，才能给完整行为序列分类。")
    return {"CDCDCD": "Package", "CCCDDD": "Batch"}.get("".join(order), "Mixed")
