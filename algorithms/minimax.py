
import math

from algorithms.evaluation import evaluate, WIN_SCORE
from algorithms.move_generation import generate_candidate_moves


def minimax_search(board, depth=2, candidate_radius=1):
    """
    Minimax search with depth limitation.

    Returns:
        score: Best evaluation score.
        move: Best move (row, col).
        nodes: Total visited nodes.
        leaves: Number of evaluated leaf nodes.
    """

    if depth < 1:
        raise ValueError("Depth must be at least 1")

    root_player = board.current_player

    stats = {
        "nodes": 0,
        "leaves": 0
    }

    def search(remaining_depth):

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

        # Depth limit reached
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

        if maximizing:
            best_score = -math.inf
        else:
            best_score = math.inf

        best_move = None

        for move in moves:

            row, col = move

            board.play(row, col)

            score, _ = search(remaining_depth - 1)

            board.undo()

            if maximizing:

                if score > best_score:
                    best_score = score
                    best_move = move

            else:

                if score < best_score:
                    best_score = score
                    best_move = move

        return best_score, best_move

    score, move = search(depth)

    return {
        "score": score,
        "move": move,
        "nodes": stats["nodes"],
        "leaves": stats["leaves"]
    }
