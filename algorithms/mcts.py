
import math
import random

from algorithms.rollout import (
    random_rollout,
    heuristic_rollout
)
from algorithms.move_generation import generate_candidate_moves


class MCTSNode:
    """
    A node in the Monte Carlo Search Tree.

    wins: accumulated reward from the perspective
    of the player who made the move leading to this node.
    """

    def __init__(
        self,
        state,
        parent=None,
        move=None,
        player_just_moved=None,
        candidate_radius=1
    ):
        self.state = state
        self.parent = parent
        self.move = move

        self.player_just_moved = player_just_moved

        self.children = []
        self.visits = 0
        self.wins = 0.0

        self.untried_moves = generate_candidate_moves(
            state,
            radius=candidate_radius
        )


def uct_value(child, parent_visits, c=1.4):
    """
    Calculate UCT value of a child node.
    """

    if c < 0:
        raise ValueError("UCT constant must be non-negative")

    if child.visits == 0:
        return math.inf

    exploitation = child.wins / child.visits

    exploration = c * math.sqrt(
        math.log(parent_visits) / child.visits
    )

    return exploitation + exploration


# def random_rollout(state, rng, candidate_radius=1):
#     """
#     Simulate a random game until terminal state.

#     Returns the winner:
#         1  : Player X
#         -1 : Player O
#         0  : Draw
#     """

#     while not state.is_terminal():

#         moves = generate_candidate_moves(
#             state,
#             radius=candidate_radius
#         )

#         if not moves:
#             moves = state.legal_moves()

#         if not moves:
#             break

#         move = rng.choice(moves)

#         state.play(*move)

#     return state.winner


def mcts_search(
    board,
    iterations=1000,
    c=1.4,
    candidate_radius=1,
    seed=None,
    rollout_policy="random"
):
    """
    Monte Carlo Tree Search with UCT.

    Final move is selected using the highest visit count N.
    """

    if iterations < 1:
        raise ValueError("Iterations must be at least 1")

    if c < 0:
        raise ValueError("UCT constant must be non-negative")

    if candidate_radius < 0:
        raise ValueError("Radius must be non-negative")

    if rollout_policy not in ("random", "heuristic"):
        raise ValueError(
            "rollout_policy must be 'random' or 'heuristic'"
        )

    rng = random.Random(seed)

    if board.is_terminal():
        return {
            "move": None,
            "root_visits": 0,
            "tree_nodes": 1,
            "root_stats": [],
            "iterations": 0
        }

    root_player = board.current_player

    root = MCTSNode(
        state=board.clone(),
        player_just_moved=root_player,
        candidate_radius=candidate_radius
    )

    tree_nodes = 1

    rollout_fn = (
        random_rollout
        if rollout_policy == "random"
        else heuristic_rollout
    )

    for _ in range(iterations):

        node = root

        # 1. SELECTION
        while (
            not node.state.is_terminal()
            and not node.untried_moves
            and node.children
        ):

            node = max(
                node.children,
                key=lambda child: uct_value(
                    child,
                    node.visits,
                    c
                )
            )

        # 2. EXPANSION
        if not node.state.is_terminal() and node.untried_moves:

            move = rng.choice(node.untried_moves)
            node.untried_moves.remove(move)

            new_state = node.state.clone()

            player_moved = new_state.current_player

            new_state.play(*move)

            child = MCTSNode(
                state=new_state,
                parent=node,
                move=move,
                player_just_moved=player_moved,
                candidate_radius=candidate_radius
            )

            node.children.append(child)

            node = child
            tree_nodes += 1

        # 3. SIMULATION
        rollout_state = node.state.clone()

        winner = rollout_fn(
            rollout_state,
            rng,
            candidate_radius
        )

        # 4. BACKPROPAGATION
        current = node

        while current is not None:

            current.visits += 1

            if winner == 0:
                current.wins += 0.5

            elif winner == current.player_just_moved:
                current.wins += 1.0

            current = current.parent

    # Select final move using highest visit count
    if not root.children:
        best_move = None
    else:
        best_child = max(
            root.children,
            key=lambda child: child.visits
        )

        best_move = best_child.move

    # Collect W, N, W/N for analysis
    root_stats = []

    for child in root.children:

        win_rate = (
            child.wins / child.visits
            if child.visits > 0
            else 0.0
        )

        root_stats.append({
            "move": child.move,
            "wins": child.wins,
            "visits": child.visits,
            "win_rate": win_rate
        })

    return {
        "move": best_move,
        "root_visits": root.visits,
        "tree_nodes": tree_nodes,
        "root_stats": root_stats,
        "iterations": iterations
    }
