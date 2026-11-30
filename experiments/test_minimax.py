
from games.board import Board
from algorithms.minimax import minimax_search


board = Board(15, 5)

# Create an initial position
board.play(7, 7)
board.play(7, 8)
board.play(8, 8)
board.play(6, 7)

print("Current board:")
board.display()

print("\nMINIMAX EXPERIMENT")

for depth in [1, 2, 3]:

    result = minimax_search(
        board,
        depth=depth,
        candidate_radius=1
    )

    print(f"\nDepth: {depth}")
    print("Best move:", result["move"])
    print("Evaluation:", result["score"])
    print("Visited nodes:", result["nodes"])
    print("Leaf nodes:", result["leaves"])
