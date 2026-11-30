
import math

from algorithms.evaluation import evaluate, WIN_SCORE
from algorithms.move_generation import generate_candidate_moves


def alpha_beta_search(board, depth=2, candidate_radius=1):
    """
    Minimax with Alpha-Beta pruning.

    Returns:
        score
        move
        nodes
        leaves
        cutoffs
    """

    if depth < 1:
        raise ValueError("Depth must be at least 1")

    root_player = board.current_player

    stats = {
        "nodes": 0,
        "leaves": 0,
        "cutoffs": 0
    }

    def search(remaining_depth, alpha, beta):

        stats["nodes"] += 1

        # Terminal state
        if board.winner != 0:
            stats["leaves"] += 1

            if board.winner == root_player:
                return WIN_SCORE + remaining_depth, None

            return -WIN_SCORE - remaining_depth, None

        if board.is_full():
            stats["leaves"] += 1
            return 0, None

        # Depth limit
        if remaining_depth == 0:
            stats["leaves"] += 1
            return evaluate(board, root_player), None

        moves = generate_candidate_moves(
            board,
            radius=candidate_radius
        )

        if not moves:
            stats["leaves"] += 1
            return evaluate(board, root_player), None

        maximizing = board.current_player == root_player

        best_move = None

        if maximizing:

            best_score = -math.inf

            for row, col in moves:

                board.play(row, col)

                score, _ = search(
                    remaining_depth - 1,
                    alpha,
                    beta
                )

                board.undo()

                if score > best_score:
                    best_score = score
                    best_move = (row, col)

                alpha = max(alpha, best_score)

                # Alpha-Beta pruning
                if beta <= alpha:
                    stats["cutoffs"] += 1
                    break

        else:

            best_score = math.inf

            for row, col in moves:

                board.play(row, col)

                score, _ = search(
                    remaining_depth - 1,
                    alpha,
                    beta
                )

                board.undo()

                if score < best_score:
                    best_score = score
                    best_move = (row, col)

                beta = min(beta, best_score)

                # Alpha-Beta pruning
                if beta <= alpha:
                    stats["cutoffs"] += 1
                    break

        return best_score, best_move

    score, move = search(
        depth,
        -math.inf,
        math.inf
    )

    return {
        "score": score,
        "move": move,
        "nodes": stats["nodes"],
        "leaves": stats["leaves"],
        "cutoffs": stats["cutoffs"]
    }
