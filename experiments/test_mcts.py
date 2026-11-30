
from games.board import Board
from agents.mcts_agent import MCTSAgent


board = Board(15, 5)

# Create a test position
moves = [
    (7, 7),
    (7, 8),
    (8, 8),
    (6, 7),
    (8, 7),
    (6, 8)
]

for move in moves:
    board.play(*move)

print("CURRENT BOARD")
board.display()

agent = MCTSAgent(
    iterations=100,
    c=1.4,
    candidate_radius=1,
    seed=42
)

best_move = agent.choose_move(board)

print("\nMCTS RESULTS")
print("Best move:", best_move)

result = agent.last_result

print("Iterations:", result["iterations"])
print("Root visits:", result["root_visits"])
print("Tree nodes:", result["tree_nodes"])

print("\nROOT CHILD STATISTICS")
print("Move\t\tW\tN\tW/N")

for child in sorted(
    result["root_stats"],
    key=lambda x: x["visits"],
    reverse=True
):
    print(
        f"{child['move']}\t"
        f"{child['wins']:.2f}\t"
        f"{child['visits']}\t"
        f"{child['win_rate']:.4f}"
    )
