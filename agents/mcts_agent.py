
import random

from algorithms.mcts import mcts_search


class MCTSAgent:

    def __init__(
        self,
        iterations=1000,
        c=1.4,
        candidate_radius=1,
        seed=None,
        rollout_policy="random"
    ):

        if rollout_policy not in ("random", "heuristic"):
            raise ValueError(
                "rollout_policy must be 'random' or 'heuristic'"
            )

        self.iterations = iterations
        self.c = c
        self.candidate_radius = candidate_radius
        self.rollout_policy = rollout_policy

        self.rng = random.Random(seed)
        self.last_result = {}

    def choose_move(self, board):

        search_seed = self.rng.randrange(2**32)

        self.last_result = mcts_search(
            board,
            iterations=self.iterations,
            c=self.c,
            candidate_radius=self.candidate_radius,
            seed=search_seed,
            rollout_policy=self.rollout_policy
        )

        return self.last_result["move"]
