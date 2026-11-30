
import pandas as pd

from games.board import Board
from algorithms.minimax import minimax_search
from algorithms.alpha_beta import alpha_beta_search


board = Board(15, 5)

moves = [
    (7, 7),
    (7, 8),
    (8, 8),
    (6, 7)
]

for move in moves:
    board.play(*move)

results = []

for depth in [1, 2, 3]:

    minimax_result = minimax_search(
        board,
        depth=depth,
        candidate_radius=1
    )

    alpha_beta_result = alpha_beta_search(
        board,
        depth=depth,
        candidate_radius=1
    )

    reduction = (
        1 - alpha_beta_result["nodes"]
        / minimax_result["nodes"]
    ) * 100

    results.append({
        "Depth": depth,
        "Minimax Nodes": minimax_result["nodes"],
        "AlphaBeta Nodes": alpha_beta_result["nodes"],
        "Minimax Score": minimax_result["score"],
        "AlphaBeta Score": alpha_beta_result["score"],
        "Cutoffs": alpha_beta_result["cutoffs"],
        "Reduction (%)": round(reduction, 2)
    })

df = pd.DataFrame(results)

print("\nMINIMAX VS ALPHA-BETA")
print(df.to_string(index=False))

df.to_csv(
    "results/minimax_vs_alphabeta.csv",
    index=False
)

print("\nResults saved successfully!")
