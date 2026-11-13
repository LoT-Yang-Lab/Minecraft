import csv
import json
from pathlib import Path

import pytest

from cognitivemap.legacy_agent import SRController
from cognitivemap.task import DeliveryEnv


@pytest.fixture(scope="session")
def small_layout(tmp_path_factory):
    """独立的单房间地图，避免算法测试依赖历史任务集。"""
    path = tmp_path_factory.mktemp("agent_map") / "grid_layout.json"
    path.write_text(json.dumps({
        "size": [5, 5], "rooms": {"L1": [2, 2]}, "corridors": [],
    }))
    return path


@pytest.fixture
def small_env(small_layout):
    positions = {
        "player": (2, 2), "A1": (1, 1), "A2": (1, 3), "A3": (3, 1),
        "B1": (1, 2), "B2": (2, 3), "B3": (3, 3),
    }
    task = {f"{name}_{axis}": value for name, pos in positions.items()
            for axis, value in zip(("row", "col"), pos)}
    return DeliveryEnv(small_layout, task)


@pytest.fixture(scope="session")
def current_task():
    folder = Path(__file__).resolve().parents[1] / "data/maps/rooms_center_001"
    with (folder / "structure_tasks/package.csv").open() as file:
        task = next(csv.DictReader(file))
    return folder / "grid_layout.json", task


@pytest.fixture
def current_env(current_task):
    return DeliveryEnv(*current_task)


@pytest.fixture(scope="session")
def legacy_sr(current_task):
    env = DeliveryEnv(*current_task)
    sr = SRController()
    sr.reset(env.neighbors)
    return sr
