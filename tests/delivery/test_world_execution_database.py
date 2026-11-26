"""验证九条件采集入口在截断试次上也保存完整的前缀，而不会将它计为达标。"""

import json
import sqlite3

from script.world_executions.conditions import CONDITIONS
from script.world_executions.step1_run import generate


def test_database_keeps_all_nine_prefixes(tmp_path):
    database = generate(tmp_path / "sample.sqlite3", workers=1, max_steps=1, limit_worlds=1)
    with sqlite3.connect(database) as conn:
        rows = conn.execute("""
            SELECT condition, completed, stop_reason, n_steps, total_cost, total_reward, trace
            FROM executions JOIN trajectories USING (world_id, condition)
            WHERE world_id = 0
        """).fetchall()
        assert {row[0] for row in rows} == set(CONDITIONS)
        for _, completed, reason, count, cost, reward, encoded in rows:
            trace = json.loads(encoded)
            assert (completed, reason, count, cost, reward) == (0, "step_limit", 1, 0.1, -0.1)
            assert len(trace["states"]) == 2 and len(trace["steps"]) == 1
            assert trace["states"][0] == [34, 0, 0, 0]
