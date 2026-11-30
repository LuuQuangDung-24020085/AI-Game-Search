
import random

from algorithms.mcts import mcts_search


class MCTSAgent:

    def __init__(
        self,
        iterations=1000,
        c=1.4,
        candidate_radius=1,
        seed=None
    ):

        self.iterations = iterations
        self.c = c
        self.candidate_radius = candidate_radius

        self.rng = random.Random(seed)
        self.last_result = {}

    def choose_move(self, board):

        search_seed = self.rng.randrange(2**32)

        self.last_result = mcts_search(
            board,
            iterations=self.iterations,
            c=self.c,
            candidate_radius=self.candidate_radius,
            seed=search_seed
        )

        return self.last_result["move"]
