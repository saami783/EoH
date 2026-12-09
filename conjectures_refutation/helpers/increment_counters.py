import json
from pathlib import Path
from filelock import FileLock

JSON_FILE = Path("counter.json")
lock = FileLock("counter.json.lock")  # type: ignore


def _increment(key: str):
    with lock.acquire(timeout=10):
        data = json.loads(JSON_FILE.read_text(encoding="utf-8"))

        data[key] = data.get(key, 0) + 1

        JSON_FILE.write_text(json.dumps(data, indent=4), encoding="utf-8")


def increment_counter_graph_generation():
    _increment("total_graphs_generated")


def increment_counter_mutations():
    _increment("total_graphs_muted")


def add_counters(graphs_generated: int, graphs_muted: int):
    if graphs_generated == 0 and graphs_muted == 0:
        return
    with lock.acquire(timeout=10):
        data = json.loads(JSON_FILE.read_text(encoding="utf-8"))
        data["total_graphs_generated"] = data.get("total_graphs_generated", 0) + graphs_generated
        data["total_graphs_muted"] = data.get("total_graphs_muted", 0) + graphs_muted
        JSON_FILE.write_text(json.dumps(data, indent=4), encoding="utf-8")