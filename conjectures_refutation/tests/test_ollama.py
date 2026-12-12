"""Benchmark Ollama latency with prompts and concurrency similar to EoH."""

import argparse
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from httpx import TimeoutException
from ollama import Client


TEST_DIR = Path(__file__).resolve().parent
PROBLEM_DIR = TEST_DIR.parent
PROJECT_ROOT = PROBLEM_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT / "eoh" / "src"))
sys.path.insert(0, str(PROBLEM_DIR))


def _build_eoh_prompts() -> dict[str, str]:
    """Build the real EoH initialization and one-parent mutation prompts."""
    from eoh.eoh.evolution import Evolution
    from eoh.problem import _detect_template_kind, _extract_import_lines
    from prob import ConjectureRefutation

    task = ConjectureRefutation(
        min_order=3,
        max_order=9,
        beam_width=5,
        max_steps=15,
        timeout=30,
        cpu=1,
        conjecture_score_function_path=str(PROBLEM_DIR / "input/connexes/conjecture_2.py"),
        score_function_name="conjecture_2",
        used_counterexamples_db=False,
        subclass="connected",
    )

    prompt_builder = Evolution.__new__(Evolution)
    prompt_builder.task = task.task_description
    prompt_builder.template = task.template_program
    prompt_builder._template_kind = _detect_template_kind(task.template_program)
    prompt_builder._template_import_prefix = _extract_import_lines(task.template_program)

    parent = {
        "algorithm": "Rank candidate graphs using the conjecture score and graph invariants.",
        "code": task.template_program,
    }
    return {
        "initial (i1)": prompt_builder._build_prompt("i1"),
        "evolution (m1)": prompt_builder._build_prompt("m1", parent),
    }


def _summarize(durations: list[float], total_wall: float, request_count: int) -> None:
    print(f"    requêtes             : {request_count}")
    print(f"    latence moyenne      : {statistics.mean(durations):.2f} s")
    print(f"    latence médiane      : {statistics.median(durations):.2f} s")
    print(f"    latence min / max    : {min(durations):.2f} / {max(durations):.2f} s")
    print(f"    durée totale         : {total_wall:.2f} s")
    print(f"    débit                : {request_count / total_wall:.3f} requête/s")


def _run_sequential(call, prompt: str, count: int) -> tuple[list[float], float]:
    durations = []
    start_all = time.perf_counter()
    for index in range(count):
        duration = call(prompt)
        durations.append(duration)
        print(f"    séquentiel {index + 1}/{count} : {duration:.2f} s")
    return durations, time.perf_counter() - start_all


def _run_parallel(call, prompt: str, count: int, concurrency: int) -> tuple[list[float], float]:
    durations = []
    start_all = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        for offset in range(0, count, concurrency):
            batch_size = min(concurrency, count - offset)
            start_barrier = threading.Barrier(batch_size)

            def timed_request():
                start_barrier.wait()
                return call(prompt)

            futures = [executor.submit(timed_request) for _ in range(batch_size)]
            batch_durations = [future.result() for future in futures]
            durations.extend(batch_durations)
            batch_number = offset // concurrency + 1
            print(
                f"    parallèle {batch_number}: "
                f"latences {', '.join(f'{duration:.2f} s' for duration in batch_durations)}"
            )
    return durations, time.perf_counter() - start_all


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare Ollama request latency sequentially and concurrently using EoH prompts."
    )
    parser.add_argument("--host", default="http://192.168.1.45:11434/")
    parser.add_argument("--model", default="qwen4-35b:ud-q4_k_m")
    parser.add_argument("--requests", type=int, default=10, help="Measured requests per mode and prompt.")
    parser.add_argument("--concurrency", type=int, default=2, help="Simultaneous requests in the parallel run.")
    parser.add_argument("--warmup", type=int, default=1, help="Unmeasured requests per prompt before timing.")
    parser.add_argument(
        "--request-timeout", "--timeout", dest="request_timeout", type=float, default=180.0,
        help="HTTP client timeout in seconds (default: 180).",
    )
    parser.add_argument("--temperature", type=float, default=0.8)
    args = parser.parse_args()

    if args.requests <= 0 or args.concurrency <= 0 or args.warmup < 0 or args.request_timeout <= 0:
        parser.error("requests, concurrency and timeout must be positive; warmup cannot be negative")

    thread_local = threading.local()

    def call(prompt: str) -> float:
        client = getattr(thread_local, "client", None)
        if client is None:
            client = Client(host=args.host, timeout=args.request_timeout)
            thread_local.client = client

        start = time.perf_counter()
        response = client.chat(
            model=args.model,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": args.temperature},
        )
        duration = time.perf_counter() - start
        if not response.message.content:
            raise RuntimeError("Ollama returned an empty response")
        return duration

    prompts = _build_eoh_prompts()
    print(f"Modèle : {args.model}")
    print(f"Serveur : {args.host}")
    print(f"Concurrence mesurée : {args.concurrency}")
    print(f"Prompts EoH : {len(prompts)} (initialisation et évolution)")

    for prompt_name, prompt in prompts.items():
        print(f"\n--- {prompt_name} ({len(prompt)} caractères) ---")
        for index in range(args.warmup):
            duration = call(prompt)
            print(f"    échauffement {index + 1}/{args.warmup} : {duration:.2f} s")

        sequential, sequential_wall = _run_sequential(call, prompt, args.requests)
        parallel, parallel_wall = _run_parallel(call, prompt, args.requests, args.concurrency)

        print("  Résumé séquentiel")
        _summarize(sequential, sequential_wall, args.requests)
        print("  Résumé parallèle")
        _summarize(parallel, parallel_wall, args.requests)
        print(f"  Accélération de débit : {sequential_wall / parallel_wall:.2f}×")


if __name__ == "__main__":
    try:
        main()
    except TimeoutException as exc:
        print(
            "[ERREUR] Ollama n'a pas terminé la requête avant le délai HTTP. "
            "Tu peux réessayer avec --request-timeout 600."
        )
        raise SystemExit(2) from exc
