
import random

from games.board import Board
from algorithms.move_generation import generate_candidate_moves

from algorithms.rollout import (
    _combined_pattern_scores as optimized
)

from experiments.rollout_reference_opt2 import (
    _combined_pattern_scores as reference
)


def main():

    checked = 0

    for seed in range(50):

        rng = random.Random(seed)
        board = Board(15, 5)

        move_count = rng.randint(1, 100)

        for _ in range(move_count):

            if board.is_terminal():
                break

            move = rng.choice(board.legal_moves())
            board.play(*move)

        if board.is_terminal():
            continue

        moves = generate_candidate_moves(
            board, radius=1
        )

        for row, col in moves:

            for player in (1, -1):

                old_result = reference(
                    board, row, col, player
                )

                new_result = optimized(
                    board, row, col, player
                )

                if old_result != new_result:
                    raise AssertionError(
                        f"Mismatch at seed={seed}, "
                        f"move={(row, col)}, "
                        f"player={player}, "
                        f"old={old_result}, "
                        f"new={new_result}"
                    )

                checked += 1

    print("OPT3 EQUIVALENCE: PASSED")
    print("Checked evaluations:", checked)


if __name__ == "__main__":
    main()
