
class Board:
    """
    Environment for a Five-in-a-Row game.

    0  : Empty cell
    1  : Player X
    -1 : Player O
    """

    def __init__(self, size=15, win_length=5):
        self.size = size
        self.win_length = win_length

        if size <= 0 or not (1 <= win_length <= size):
            raise ValueError("Invalid board configuration")

        self.board = [
            [0 for _ in range(size)]
            for _ in range(size)
        ]

        self.current_player = 1
        self.winner = 0
        self.history = []

    # Check whether the game has ended
    def is_terminal(self):
        return (
            self.winner != 0
            or len(self.history) == self.size ** 2
        )

    # Check whether the board is full
    def is_full(self):
        return len(self.history) == self.size ** 2

    # Generate all legal moves
    def legal_moves(self):
        if self.is_terminal():
            return []

        return [
            (r, c)
            for r in range(self.size)
            for c in range(self.size)
            if self.board[r][c] == 0
        ]

    # Make a move
    def play(self, row, col):
        if self.is_terminal():
            return False

        if not (0 <= row < self.size and
                0 <= col < self.size):
            return False

        if self.board[row][col] != 0:
            return False

        player = self.current_player

        self.board[row][col] = player
        self.history.append((row, col))

        if self.check_win(row, col):
            self.winner = player

        self.current_player = -player

        return True

    # Undo the last move
    def undo(self):
        if not self.history:
            return

        row, col = self.history.pop()

        player = self.board[row][col]

        self.board[row][col] = 0
        self.current_player = player
        self.winner = 0

    # Check whether the last move wins
    def check_win(self, row, col):
        player = self.board[row][col]

        if player == 0:
            return False

        directions = [
            (0, 1),    # Horizontal
            (1, 0),    # Vertical
            (1, 1),    # Main diagonal
            (1, -1)    # Anti diagonal
        ]

        for dr, dc in directions:
            count = 1

            # Check both directions
            for sign in (1, -1):
                r = row + sign * dr
                c = col + sign * dc

                while (
                    0 <= r < self.size
                    and 0 <= c < self.size
                    and self.board[r][c] == player
                ):
                    count += 1
                    r += sign * dr
                    c += sign * dc

            if count >= self.win_length:
                return True

        return False

    # Create an independent copy of the board
    def clone(self):
        new_board = Board(self.size, self.win_length)

        new_board.board = [
            row.copy() for row in self.board
        ]

        new_board.current_player = self.current_player
        new_board.winner = self.winner
        new_board.history = self.history.copy()

        return new_board

    # Display the board
    def display(self):
        symbols = {
            0: ".",
            1: "X",
            -1: "O"
        }

        print("   " + " ".join(
            f"{c:2}" for c in range(self.size)
        ))

        for r, row in enumerate(self.board):
            print(
                f"{r:2} "
                + " ".join(symbols[cell] for cell in row)
            )
