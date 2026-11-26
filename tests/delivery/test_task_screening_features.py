"""检查不同优势独立提取，且每题保留配对、母表行号和一致的距离定义。"""

import hashlib
import json

import numpy as np

from script.task_screening.step1_generate_tasks import MAP_PATH
from script.task_screening.step2_task_features import extract_features, squared_distances


def test_extract_features_by_advantage_and_preserve_pairings(tmp_path):
    manifest = {"map": str(MAP_PATH), "map_sha256": hashlib.sha256(MAP_PATH.read_bytes()).hexdigest(), "start_cell": 34}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    task = [41, 62, 63, 83, 61, 22]
    renamed = [62, 41, 63, 61, 83, 22]
    np.savez(tmp_path / "tasks.npz", positions=[task, [64, 57, 5, 75, 81, 78], renamed],
             min_actions=[[29, 31, 30], [38, 29, 32], [29, 31, 30]],
             layout_ids=[0, 1, 0], labels=[0, 1, 0], steps_saved=[1, 3, 1])

    for advantage in (1, 3):
        extract_features(tmp_path, advantage)
    with np.load(tmp_path / "advantage_1/package.npz") as data:
        np.testing.assert_array_equal(data["task_ids"], [0, 2])
        for feature in ("room_hops", "cell_steps"):
            vectors = data[feature]
            assert vectors.shape == (2, 21)
            np.testing.assert_array_equal(squared_distances(vectors, vectors), np.zeros((2, 2)))
    with np.load(tmp_path / "advantage_3/batch.npz") as data:
        np.testing.assert_array_equal(data["task_ids"], [1])
    with np.load(tmp_path / "advantage_3/package.npz") as data:
        assert data["task_ids"].size == 0
        assert data["cell_steps"].shape == (0, 21)
