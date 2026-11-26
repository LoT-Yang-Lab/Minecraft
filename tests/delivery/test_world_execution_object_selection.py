"""检验 Object 行为筛选、收益并列和严格阈值边界。"""

import csv
import json
import sqlite3

from script.world_executions.conditions import CONDITIONS
from script.world_executions.step2_select_object_tasks import select_tasks


def test_strict_margin_and_all_seven_mixed(tmp_path):
    database = tmp_path / "runs.sqlite3"
    orders = {"Package": "AaBbCc", "Batch": "ABCabc", "Mixed": "ABabCc"}
    with sqlite3.connect(database) as db:
        db.executescript("""
            CREATE TABLE worlds(world_id, p_a, p_b, p_c, d_a, d_b, d_c);
            CREATE TABLE metadata(key, value);
            CREATE TABLE executions(world_id, condition, completed, n_steps, total_reward);
            CREATE TABLE trajectories(world_id, condition, trace);
        """)
        db.execute("INSERT INTO metadata VALUES ('agent_parameters', ?)",
                   (json.dumps({"step_cost": 0.1, "item_cost": 0}),))
        for wid in range(5):
            db.execute("INSERT INTO worlds VALUES (?, 'L1','L4','L7','L2','L5','L8')", (wid,))
            for g in CONDITIONS:
                label = g if g in ("Package", "Batch") else "Mixed"
                if wid == 3 and g == "321":
                    label = "Batch"
                events = [{"item": ch.lower(), "action": "PICKUP" if ch.isupper() else "DELIVER"}
                          for ch in orders[label]]
                steps = 30 if g == "Package" else 33
                if wid == 1 and g == "Batch":
                    steps = 27
                if wid == 2 and g == "Basic":
                    steps = 30
                # 人为产生数学上并列、原始浮点数却略有高低的情形。
                reward = 6 - steps * 0.1 + (1e-14 if g == "Package" else 0)
                completed = int(not (wid == 4 and g == "213"))
                db.execute("INSERT INTO executions VALUES (?,?,?,?,?)", (wid, g, completed, steps, reward))
                db.execute("INSERT INTO trajectories VALUES (?,?,?)", (wid, g, json.dumps({"interactions": events})))
    output = tmp_path / "selected"
    assert select_tasks(database, output, 0) == {"Package": 1, "Batch": 1}
    for name, wid in (("package", "0"), ("batch", "1")):
        with (output / f"{name}_tasks.csv").open() as handle:
            rows = list(csv.DictReader(handle))
        assert [row["world_id"] for row in rows] == [wid]
    assert select_tasks(database, output, 0.3) == {"Package": 0, "Batch": 0}
