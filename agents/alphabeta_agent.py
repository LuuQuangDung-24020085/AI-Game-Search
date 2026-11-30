
from algorithms.alpha_beta import alpha_beta_search


class AlphaBetaAgent:

    def __init__(self, depth=2, candidate_radius=1):

        self.depth = depth
        self.candidate_radius = candidate_radius

        self.last_stats = {}
        self.last_score = None

    def choose_move(self, board):

        result = alpha_beta_search(
            board,
            depth=self.depth,
            candidate_radius=self.candidate_radius
        )

        self.last_stats = {
            "nodes": result["nodes"],
            "leaves": result["leaves"],
            "cutoffs": result["cutoffs"]
        }

        self.last_score = result["score"]

        return result["move"]
