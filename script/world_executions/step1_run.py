"""执行固定布局的九种静态条件，以 SQLite 保存可复查的逐步轨迹。"""

import argparse
from functools import partial
import hashlib
import json
from multiprocessing import Pool
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory

from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from cognitivemap.environment import DeliveryEnv
from script.world_executions.conditions import CONDITIONS, make_agents
from script.world_executions.recording import STATE_COLUMNS, STEP_COLUMNS, record_trial
from script.world_executions.worlds import MAP_PATH, PLACEMENT_SEED, enumerate_worlds, load_map, make_problem

DATA = ROOT / "data" / "world_executions"
PARAMS = dict(step_cost=0.1, item_cost=0.0, gamma=0.9, arrival_reward=1.0)
SUMMARY = ("world_id", "condition", "completed", "stop_reason", "n_steps", "total_cost", "total_reward")


def simulate_batch(worlds, max_steps):
    """每批独立运行。Agent 在批内复用空间缓存，每个布局和条件均重新开局。"""
    room_map = load_map()
    env = DeliveryEnv(room_map, step_cost=PARAMS["step_cost"], item_cost=PARAMS["item_cost"])
    agents = make_agents(room_map, **PARAMS)
    summaries, traces = [], []
    for world in worlds:
        problem = make_problem(world, room_map)
        for condition in CONDITIONS:
            record = record_trial(env, agents[condition], problem, world_id=world.world_id,
                                  condition=condition, max_steps=max_steps)
            summaries.append(tuple(record.pop(key) for key in SUMMARY))
            traces.append((world.world_id, condition, json.dumps(record, separators=(",", ":"), allow_nan=False)))
    return summaries, traces


def generate(output, workers, max_steps, limit_worlds=None, max_per_room=1):
    """工作进程只模拟；主进程写临时数据库，所有布局均有九条记录后再发布。"""
    if workers < 1 or max_steps < 1:
        raise ValueError("进程数、步数上限须为正数")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    room_map = load_map()
    worlds = list(enumerate_worlds(room_map, max_per_room))
    if limit_worlds is not None and not 1 <= limit_worlds <= len(worlds):
        raise ValueError(f"布局数量须在 1 至 {len(worlds)} 之间")
    worlds = worlds[:limit_worlds]
    batch_size = 36
    batches = [worlds[i:i + batch_size] for i in range(0, len(worlds), batch_size)]
    metadata = dict(schema_version=2, placement_seed=PLACEMENT_SEED, placement_rule="singleton_center_shared_room_sample_without_replacement", max_per_room=max_per_room, endpoints_per_region=2, world_count=len(worlds), conditions=list(CONDITIONS),
                    map_file=str(MAP_PATH.relative_to(ROOT)), map_sha256=hashlib.sha256(MAP_PATH.read_bytes()).hexdigest(),
                    map=room_map.layout, room_centers={r: int(room_map.cell_ids[tuple(xy)])
                                                       for r, xy in room_map.layout["rooms"].items()},
                    agent_parameters=PARAMS, beam_width=1, learning=False, max_steps=max_steps,
                    state_columns=STATE_COLUMNS, step_columns=STEP_COLUMNS, item_order=["a", "b", "c"],
                    direction_order=["UP", "DOWN", "LEFT", "RIGHT"])
    with TemporaryDirectory(dir=output.parent) as tmp:
        database = Path(tmp) / "runs.sqlite3"
        conn = sqlite3.connect(database)
        try:
            conn.executescript("""
                CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE worlds (world_id INTEGER PRIMARY KEY, p_a TEXT, p_b TEXT, p_c TEXT,
                                     d_a TEXT, d_b TEXT, d_c TEXT, cell_p_a INTEGER NOT NULL, cell_p_b INTEGER NOT NULL,
                                     cell_p_c INTEGER NOT NULL, cell_d_a INTEGER NOT NULL, cell_d_b INTEGER NOT NULL, cell_d_c INTEGER NOT NULL);
                CREATE TABLE executions (world_id INTEGER, condition TEXT, completed INTEGER NOT NULL,
                                         stop_reason TEXT, n_steps INTEGER NOT NULL, total_cost REAL NOT NULL,
                                         total_reward REAL NOT NULL, PRIMARY KEY(world_id, condition))
                                         WITHOUT ROWID;
                CREATE TABLE trajectories (world_id INTEGER, condition TEXT, trace TEXT NOT NULL,
                                           PRIMARY KEY(world_id, condition)) WITHOUT ROWID;
            """)
            conn.executemany("INSERT INTO metadata VALUES (?,?)",
                             ((k, json.dumps(v, ensure_ascii=False)) for k, v in metadata.items()))
            conn.executemany("INSERT INTO worlds VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                             ((w.world_id, *w.rooms, *w.cells) for w in worlds))
            run = partial(simulate_batch, max_steps=max_steps)
            with threadpool_limits(limits=1), Pool(min(workers, len(batches))) as pool:
                for number, (rows, traces) in enumerate(pool.imap(run, batches), 1):
                    conn.executemany("INSERT INTO executions VALUES (?,?,?,?,?,?,?)", rows)
                    conn.executemany("INSERT INTO trajectories VALUES (?,?,?)", traces)
                    if number % 30 == 0 or number == len(batches):
                        conn.commit()
                        print(f"已保存 {min(number * batch_size, len(worlds)):,}/{len(worlds):,} 个布局。", flush=True)
            expected = len(worlds) * len(CONDITIONS)
            for table in ("executions", "trajectories"):
                if conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] != expected:
                    raise RuntimeError(f"{table} 的记录数与设计不符")
        finally:
            conn.close()
        database.replace(output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--max-steps", type=int, default=512, help="单次执行步数上限，到达上限时保存未完成前缀")
    parser.add_argument("--limit-worlds", type=int, help="按稳定布局编号只运行前 N 个，用于小规模复现")
    parser.add_argument("--max-per-room", type=int, choices=(1, 2), default=1)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    default_name = "runs.sqlite3" if args.limit_worlds is None else f"first_{args.limit_worlds}_worlds.sqlite3"
    directory = DATA if args.max_per_room == 1 else DATA / "per_region_2_max_per_room_2"
    print(generate(args.output or directory / default_name, args.workers, args.max_steps, args.limit_worlds, args.max_per_room))
