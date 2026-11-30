import argparse
import csv
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd

from games.board import Board
from agents.mcts_agent import MCTSAgent
from agents.random_agent import RandomAgent
from agents.alphabeta_agent import AlphaBetaAgent


def play_task(task):
    c, iterations, game, size, win_length, opponent, seed = task

    game_seed = seed + game
    mcts_player = 1 if game % 2 == 0 else -1

    board = Board(size, win_length)

    mcts = MCTSAgent(
        iterations=iterations,
        c=c,
        candidate_radius=1,
        seed=game_seed + 2
    )

    if opponent == "optimal":
        other = AlphaBetaAgent(depth=9)
    else:
        other = RandomAgent(seed=game_seed + 1)

    start = time.perf_counter()
    mcts_time = 0.0
    mcts_moves = 0
    tree_nodes = 0

    while not board.is_terminal():
        if board.current_player == mcts_player:
            t = time.perf_counter()
            move = mcts.choose_move(board)
            mcts_time += time.perf_counter() - t
            mcts_moves += 1
            tree_nodes += mcts.last_result["tree_nodes"]
        else:
            move = other.choose_move(board)

        if move is None or not board.play(*move):
            raise RuntimeError(f"Invalid move: {move}")

    if board.winner == mcts_player:
        outcome = "win"
    elif board.winner == 0:
        outcome = "draw"
    else:
        outcome = "loss"

    return {
        "c": c,
        "iterations": iterations,
        "game": game,
        "board_size": size,
        "win_length": win_length,
        "opponent": opponent,
        "mcts_first": mcts_player == 1,
        "seed": game_seed,
        "outcome": outcome,
        "moves": len(board.history),
        "elapsed_sec": time.perf_counter() - start,
        "mcts_moves": mcts_moves,
        "mcts_time_sec": mcts_time,
        "tree_nodes": tree_nodes
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--board-size", type=int, default=15)
    parser.add_argument("--win-length", type=int, default=5)
    parser.add_argument("--games-per-config", type=int, default=2)
    parser.add_argument("--iterations", type=int, nargs="+", default=[100])
    parser.add_argument("--c-values", type=float, nargs="+",
                        default=[0.5, 1.0, 1.4, 2.0])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--opponent", choices=["random", "optimal"],
                        default="random")
    parser.add_argument("--tag", default="pilot")

    args = parser.parse_args()

    if args.games_per_config < 2 or args.games_per_config % 2:
        parser.error("Number of games must be positive and even")

    if args.opponent == "optimal" and (
        args.board_size, args.win_length
    ) != (3, 3):
        parser.error("Optimal opponent requires a 3x3 board")

    stem = (
        f"mcts_{args.board_size}x{args.board_size}_"
        f"k{args.win_length}_{args.opponent}_"
        f"{args.seed}_{args.tag}"
    )

    raw_path = Path("results/raw_data") / f"{stem}.csv"
    summary_path = Path("results/summary") / f"{stem}.csv"

    raw_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    completed = set()

    if raw_path.exists() and raw_path.stat().st_size > 0:
        previous = pd.read_csv(raw_path)

        completed = {
            (float(r.c), int(r.iterations), int(r.game))
            for r in previous.itertuples()
        }

    tasks = []

    for c in sorted(set(args.c_values)):
        for iterations in sorted(set(args.iterations)):
            for game in range(args.games_per_config):

                if (c, iterations, game) in completed:
                    continue

                tasks.append((
                    c, iterations, game,
                    args.board_size, args.win_length,
                    args.opponent, args.seed
                ))

    print("Completed games:", len(completed))
    print("Pending games:", len(tasks))
    print("Workers:", args.workers)

    start = time.perf_counter()

    if tasks:
        with open(raw_path, "a", newline="", encoding="utf-8") as output:

            writer = None

            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                futures = [pool.submit(play_task, task) for task in tasks]

                for i, future in enumerate(as_completed(futures), 1):
                    row = future.result()

                    if writer is None:
                        writer = csv.DictWriter(
                            output,
                            fieldnames=list(row.keys())
                        )

                        if output.tell() == 0:
                            writer.writeheader()

                    writer.writerow(row)
                    output.flush()

                    print(
                        f"[{i}/{len(tasks)}] "
                        f"c={row['c']} "
                        f"I={row['iterations']} "
                        f"Game={row['game'] + 1} "
                        f"{row['outcome'].upper()} "
                        f"{row['elapsed_sec']:.2f}s",
                        flush=True
                    )

    df = pd.read_csv(raw_path)

    df = df[
        df["c"].isin(args.c_values)
        & df["iterations"].isin(args.iterations)
        & (df["game"] < args.games_per_config)
    ].copy()

    df["mcts_time_per_move"] = (
        df["mcts_time_sec"] / df["mcts_moves"]
    )

    summary = (
        df.groupby(["c", "iterations"])
        .agg(
            games=("outcome", "count"),
            wins=("outcome", lambda x: (x == "win").sum()),
            draws=("outcome", lambda x: (x == "draw").sum()),
            losses=("outcome", lambda x: (x == "loss").sum()),
            avg_game_time=("elapsed_sec", "mean"),
            avg_mcts_time_per_move=("mcts_time_per_move", "mean"),
            avg_tree_nodes=("tree_nodes", "mean")
        )
        .reset_index()
    )

    summary["win_rate"] = summary["wins"] / summary["games"]
    summary["draw_rate"] = summary["draws"] / summary["games"]
    summary["loss_rate"] = summary["losses"] / summary["games"]
    summary["score_rate"] = (
        summary["wins"] + 0.5 * summary["draws"]
    ) / summary["games"]

    summary.to_csv(summary_path, index=False)

    print(summary.to_string(index=False))
    print("Wall clock time:", round(time.perf_counter() - start, 2))
    print("Raw data:", raw_path)
    print("Summary:", summary_path)


if __name__ == "__main__":
    main()
