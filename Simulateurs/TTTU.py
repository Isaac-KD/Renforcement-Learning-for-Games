# --- START OF FILE TTTU.py ---

from abc import ABC, abstractmethod # Added ABC for AbstractSimulator base
import random
from typing import List, Any, Tuple, Optional, Dict # Added Dict
from Simulateurs.AbstractSimulator import AbstractSimulator,GameInterface

# --- Define AbstractSimulator and GameInterface (assuming they might not be provided) ---
# If these are provided elsewhere, remove these definitions.-


class TicTacToeUltimate(AbstractSimulator):
    # No agent needed in __init__ for the simulator itself
    def __init__(self):
        self.win_masks = [
            0b111000000, 0b000111000, 0b000000111,  # Rows
            0b100100100, 0b010010010, 0b001001001,  # Cols
            0b100010001, 0b001010100                # Diags
        ]
        # Ensure reset is called to initialize all attributes
        self.reset()

    def reset(self) -> Any:
        """ Resets the game to the initial state. Returns the initial state representation."""
        # Global board state (1 bit per board: 0=ongoing, 1=finished)
        self.game_state_global = 0
        # Global board ownership (1 bit per board for each player)
        self.player_1_mask_global = 0
        self.player_2_mask_global = 0
        # Detailed board state (81 bits, 1=occupied, 0=empty) - For checking empty cells easily
        self.game_state = 0
        # Detailed player moves (81 bits per player, 1=player moved here)
        self.player_1_mask = 0
        self.player_2_mask = 0
        # Current player (1 or 2)
        self.current_player = 1
        # Index of the next board to play in (-1 means any unfinished board)
        self.next_board_idx = -1
        # Game status
        self.game_over = False
        self.winner = 0     # 0: ongoing, 1: P1 wins, 2: P2 wins, 3: Draw
        return self.get_state()

    def get_state(self) -> Any:
        """
        Returns a representation of the current game state suitable for Q-learning (hashable).
        Returns a tuple: (board_state_int, next_board_idx, current_player).
        Including current_player makes the state fully self-contained for Q-learning.
        """
        # This packing seems fine, but relies on the specific use case.
        # Alternative: return (self.player_1_mask, self.player_2_mask, self.next_board_idx, self.current_player)
        # Let's keep the original bit-packing state for now.
        state = 0
        for i in range(9):
            for j in range(9):
                index = i * 9 + j
                p1_bit = (self.player_1_mask >> index) & 1
                p2_bit = (self.player_2_mask >> index) & 1
                cell_state = (p2_bit << 1) | p1_bit # 0=empty, 1=p1, 2=p2
                state |= (cell_state << (index * 2)) # Pack 2 bits per cell

        # Return a hashable tuple representing the full state needed for decision making
        return (state, self.next_board_idx, self.current_player)


    # --- Internal helper methods ---
    def _get_local_masks(self, board_idx: int) -> Tuple[int, int, int]:
        """ Calculates the 9-bit local masks for a given board index. """
        start_index = (board_idx // 3) * 27 + (board_idx % 3) * 3
        local_p1_mask = 0
        local_p2_mask = 0
        local_game_state = 0 # Represents occupied cells within the local board
        for i in range(3):
            for j in range(3):
                global_index = start_index + i * 9 + j
                local_index = i * 3 + j
                if (self.player_1_mask >> global_index) & 1:
                    local_p1_mask |= (1 << local_index)
                if (self.player_2_mask >> global_index) & 1:
                    local_p2_mask |= (1 << local_index)
                # Build local game state from the main game state (occupied cells)
                if (self.game_state >> global_index) & 1:
                    local_game_state |= (1 << local_index)
        return local_p1_mask, local_p2_mask, local_game_state

    def _check_local_win(self, board_idx: int, player: int) -> bool:
        """ Checks if the player has won the specified local board. """
        p1_mask, p2_mask, _ = self._get_local_masks(board_idx)
        player_mask = p1_mask if player == 1 else p2_mask
        return any((player_mask & mask) == mask for mask in self.win_masks)

    def _is_local_board_full(self, board_idx: int) -> bool:
        """ Checks if the specified local board is full (all 9 cells occupied). """
        _, _, local_game_state = self._get_local_masks(board_idx)
        return local_game_state == 0b111111111 # 9 bits set

    def _is_local_board_finished(self, board_idx: int) -> bool:
        """ Checks if the specified local board is marked as finished (won or drawn) on the global board. """
        # --- Enhancement 1 Applied ---
        if board_idx < 0 or board_idx > 8: # Check boundaries
            return False # Invalid index cannot be finished
        return bool((self.game_state_global >> board_idx) & 1)

    def _update_global_board(self, board_idx: int):
        """ Updates the global board state if the local board was just finished. """
        if self._is_local_board_finished(board_idx):
            return # Already decided

        won_by_p1 = self._check_local_win(board_idx, 1)
        won_by_p2 = self._check_local_win(board_idx, 2)
        is_full = self._is_local_board_full(board_idx)

        if won_by_p1:
            self.player_1_mask_global |= (1 << board_idx)
            self.game_state_global |= (1 << board_idx) # Mark as finished
        elif won_by_p2:
            self.player_2_mask_global |= (1 << board_idx)
            self.game_state_global |= (1 << board_idx) # Mark as finished
        elif is_full:
            # No winner, but board is full -> local draw
            self.game_state_global |= (1 << board_idx) # Mark as finished (draw)

    def get_cell(self, action: Tuple[int, int]) -> int:
        """ Returns the state of a cell (0: empty, 1: P1, 2: P2). """
        row, col = action
        index = row * 9 + col
        if (self.player_1_mask >> index) & 1:
            return 1
        elif (self.player_2_mask >> index) & 1:
            return 2
        return 0

    # --- Method Signature Adaptations for AbstractSimulator ---

    def get_legal_actions(self, state: Any = None) -> List[Tuple[int, int]]:
        """
        Returns a list of valid (row, col) tuples for the current player.
        Ignores the 'state' argument as it uses the internal state self.* attributes.
        """
        if self.game_over:
            return []

        legal_actions = []
        # Determine if play is restricted to a specific board
        must_play_specific_board = (self.next_board_idx != -1 and
                                   not self._is_local_board_finished(self.next_board_idx))

        if must_play_specific_board:
            # Play is restricted to the specific board
            board_idx = self.next_board_idx
            board_row_start = (board_idx // 3) * 3
            board_col_start = (board_idx % 3) * 3
            for r_local in range(3):
                for c_local in range(3):
                    row, col = board_row_start + r_local, board_col_start + c_local
                    index = row * 9 + col
                    # Check if cell is empty (using the detailed game_state mask)
                    if not ((self.game_state >> index) & 1):
                        legal_actions.append((row, col))
            # If the restricted board had no empty cells (should be caught by _is_local_board_finished),
            # this loop yields nothing. The logic correctly requires a move in that board if specified and not finished.
            # If it *was* finished, must_play_specific_board is false, and we go to the 'else' block.
        else:
            # Play is allowed in ANY non-finished board
            for board_idx in range(9):
                if not self._is_local_board_finished(board_idx):
                    board_row_start = (board_idx // 3) * 3
                    board_col_start = (board_idx % 3) * 3
                    for r_local in range(3):
                        for c_local in range(3):
                            row, col = board_row_start + r_local, board_col_start + c_local
                            index = row * 9 + col
                            # Check if cell is empty
                            if not ((self.game_state >> index) & 1):
                                legal_actions.append((row, col))

        return legal_actions


    def take_action(self, action: Tuple[int, int], player: Optional[Any] = None) -> Any:
        """
        Applies the action for the current player. Updates state, checks for
        wins/draws, sets the next board, and switches the player.
        Returns the new state representation (consistent with get_state).
        The 'player' argument is IGNORED; the method uses self.current_player.
        """
        # Player argument check - kept for context, but commented out print
        if player is not None and player != self.current_player:
             # This might happen if the calling code provides the player argument,
             # but the internal logic strictly follows self.current_player.
             # Proceeding with self.current_player is the intended design here.
             # print(f"Warning: take_action called for player {player} but current player is {self.current_player}. Proceeding with current player.")
             pass

        if self.game_over:
            # If game is already over, no action can be taken. Return current state.
            return self.get_state()

        # Validate the action using the definitive list of legal actions
        # This check is crucial before modifying the state.
        legal_actions = self.get_legal_actions() # Recalculate based on current state
        if action not in legal_actions:
            # This indicates an error in the calling code (e.g., agent chose invalid move)
            print(f"Error: Illegal move {action} attempted by player {self.current_player}.")
            print(f"Legal moves: {legal_actions}")
            print(f"Current state: Next board={self.next_board_idx}, Global State={bin(self.game_state_global)}")
            self.display()
            # Option 1: Raise an error
            # raise ValueError(f"Illegal move {action} attempted by player {self.current_player}")
            # Option 2: Return current state (less disruptive, but hides the error source)
            return self.get_state()
            # Option 3: Set game_over (like in step()), potentially penalizing current player? Risky.

        # --- Action is valid, proceed to update state ---
        row, col = action
        index = row * 9 + col
        active_player = self.current_player
        board_idx = (row // 3) * 3 + (col // 3) # The board where the move was made

        # 1. Update detailed player masks and the overall game state mask
        if active_player == 1:
            self.player_1_mask |= (1 << index)
        else: # Player 2
            self.player_2_mask |= (1 << index)
        self.game_state |= (1 << index) # Mark cell as occupied

        # 2. Check if this move finished the local board & update global state if it did
        self._update_global_board(board_idx)

        # 3. Check for global win AFTER updating the global board
        if self.check_global_win(1):
            self.game_over = True
            self.winner = 1
        elif self.check_global_win(2):
            self.game_over = True
            self.winner = 2
        else:
            # 4. Check for global draw (all global boards decided, no winner)
            # This happens if the global state mask has all 9 bits set.
            if self.game_state_global == 0b111111111:
                 self.game_over = True
                 self.winner = 3 # Use 3 for draw

        # 5. Determine the next board index (only if game is not over yet)
        if not self.game_over:
            local_row = row % 3
            local_col = col % 3
            next_board_candidate = local_row * 3 + local_col

            # If the board pointed to by the move is already finished, the player can play anywhere
            if self._is_local_board_finished(next_board_candidate):
                self.next_board_idx = -1 # Play anywhere
            else:
                self.next_board_idx = next_board_candidate # Must play here

            # 6. Switch player
            self.current_player = 3 - active_player # Switch between 1 and 2

            # 7. Check for Draw by no legal moves for the *next* player
            # This occurs if the board isn't full globally, but the next player is trapped.
            # Recalculate legal actions for the player whose turn it now is.
            if not self.get_legal_actions():
                 self.game_over = True
                 self.winner = 3 # Draw because next player has no moves

        # Return the new state representation
        return self.get_state()


    def check_global_win(self, player: int) -> bool:
        """ Checks if the given player has won the global board """
        player_mask = self.player_1_mask_global if player == 1 else self.player_2_mask_global
        return any((player_mask & mask) == mask for mask in self.win_masks)


    def victory(self, player: Any) -> bool:
        """
        Determines if the game is finished and won by the specified player.
        Adheres to AbstractSimulator. Player should be 1 or 2.
        """
        return self.game_over and self.winner == player

    def is_draw(self) -> bool:
        """ Checks if the game ended in a draw. """
        return self.game_over and self.winner == 3


    def step(self, action: Tuple[int, int]) -> Tuple[Any, float, bool]:
        """
        Executes an action for the *current* player using take_action.
        Returns the standard RL tuple: (next_state, reward, done).
        Adheres to AbstractSimulator.
        """
        if self.game_over:
             # Should not happen if called correctly, but handle defensively
             print("Warning: step() called on a finished game.")
             # Return terminal state, 0 reward, done=True
             return self.get_state(), 0.0, True

        initial_player = self.current_player
        current_state_tuple = self.get_state() # Get state representation before action

        # Check for illegal move *before* calling take_action
        # This allows assigning a penalty specific to the step function context
        legal_actions = self.get_legal_actions()
        if action not in legal_actions:
            print(f"ERROR: Illegal action {action} passed to step for player {initial_player}. Legal: {legal_actions}")
            # Penalize and end the episode for the agent that made an illegal move.
            # Return the state *before* the illegal move attempt.
            return current_state_tuple, -10.0, True # Severe penalty, episode done

        # --- Action is legal, proceed ---
        # take_action updates the internal state (self.* attributes)
        # and returns the new state representation
        next_state_tuple = self.take_action(action) # Player arg is ignored

        # Determine reward based on the outcome *after* the action
        done = self.game_over
        reward = 0.0

        if done:
            if self.winner == initial_player:
                reward = 1.0  # Player who just moved won
            elif self.winner == 3: # Draw
                reward = 0.0 # Neutral reward for draw (can be tuned)
            elif self.winner == (3 - initial_player): # The other player won
                reward = -1.0 # Player who just moved lost
            # else: winner is 0 - should not happen if done is True
        else:
            # Optional: Small negative reward for each step to encourage faster wins
            # reward = -0.01
            pass

        return next_state_tuple, reward, done


    # --- Display methods (unchanged, useful for debugging/visualization) ---
    def display_global(self):
        """ Displays the state of the global 3x3 board """
        print("Global Board:")
        symbols = {0: ".", 1: "X", 2: "O", 3: "#"} # Use '#' for drawn boards
        for r in range(3):
            row_str = []
            for c in range(3):
                idx = r * 3 + c
                is_finished = (self.game_state_global >> idx) & 1
                is_p1_win = (self.player_1_mask_global >> idx) & 1
                is_p2_win = (self.player_2_mask_global >> idx) & 1

                if is_p1_win:
                    row_str.append(symbols[1])
                elif is_p2_win:
                    row_str.append(symbols[2])
                elif is_finished: # If finished but not won by P1 or P2, it's a draw
                    row_str.append(symbols[3])
                else: # Not finished
                    row_str.append(symbols[0])
            print(" ".join(row_str))
        print("-" * 6)

    def display(self):
        """ Displays the full 9x9 grid """
        print("\nFull Board:")
        symbols = {0: ".", 1: "X", 2: "O"}
        highlight_board = -1
        if not self.game_over:
             # Determine the board to highlight
             if self.next_board_idx != -1:
                 # Check if the required next board is actually finished (shouldn't happen with correct logic, but safe)
                 if not self._is_local_board_finished(self.next_board_idx):
                     highlight_board = self.next_board_idx
                     print(f"Player {self.current_player}'s turn. Must play in board {self.next_board_idx} (*)")
                 else: # Should ideally not be reachable if logic is correct
                     print(f"Player {self.current_player}'s turn. Target board {self.next_board_idx} is finished. Can play anywhere.")
             else:
                 print(f"Player {self.current_player}'s turn. Can play in any unfinished board.")

        for i in range(9): # Global Row
            if i > 0 and i % 3 == 0:
                print("-" * (11 + 4 + 5)) # Adjusted separator width
            row_str = []
            for j in range(9): # Global Col
                 if j > 0 and j % 3 == 0:
                    row_str.append("| ") # Grid separator vertical
                 # Add highlight for the next playable board
                 current_board_idx = (i // 3) * 3 + (j // 3)
                 marker = symbols[self.get_cell((i, j))]
                 # Highlight if this cell is in the target board OR if any board is allowed (-1)
                 # Only highlight empty cells in allowed boards
                 is_in_target = (highlight_board != -1 and current_board_idx == highlight_board)
                 is_any_allowed = (highlight_board == -1 and not self._is_local_board_finished(current_board_idx))

                 if self.get_cell((i, j)) == 0 and (is_in_target or is_any_allowed):
                     marker += "*" # Mark potential moves
                 else:
                     marker += " " # Add space for alignment
                 row_str.append(marker)
            print(" ".join(row_str))

        self.display_global()
        if self.game_over:
            outcome = f"Winner: Player {self.winner}" if self.winner in [1, 2] else "Draw" if self.winner == 3 else "Ongoing?"
            print(f"Game Over! Result: {outcome}")
        print("="*20)


# --- Play function (Corrected) ---
def play(player1_agent, player2_agent, display=True):
    """
    Plays a game between two agents.
    Assumes agents have EITHER a 'joue(legal_actions, old_pos)' method OR a
    'choose_action(state, legal_actions)' method.
    """
    game = TicTacToeUltimate()
    game.reset()
    agents = {1: player1_agent, 2: player2_agent}
    oldpos = (-1,-1) # Last move position, potentially useful for some agents

    while not game.game_over:
        current_player_id = game.current_player
        current_agent = agents[current_player_id]
        current_state_for_agent = game.get_state() # State tuple for Q-learning like agents
        legal_actions = game.get_legal_actions()   # List of valid (row, col) tuples

        if not legal_actions:
            # This should ideally be caught by the game logic setting game_over,
            # but handle defensively here as well.
            if not game.game_over:
                # print("Warning: No legal actions but game not marked over by simulator. Declaring draw.")
                game.game_over = True
                game.winner = 3 # Declare draw
            break # Exit the loop

        # --- Agent Interaction ---
        action = None
        try:
            if hasattr(current_agent, 'joue'):
                 # --- Bug 1 Corrected ---
                 action = current_agent.joue(legal_actions, oldpos) # Pass the list of actions
            elif hasattr(current_agent, 'choose_action'):
                 # Assumes choose_action is like QLearningAgent's method
                 action = current_agent.choose_action(current_state_for_agent, legal_actions)
            else:
                 print(f"Error: Agent {current_player_id} ({type(current_agent).__name__}) has no recognized decision method ('joue' or 'choose_action'). Choosing random.")
                 action = random.choice(legal_actions) # Fallback

            # --- Action Validation ---
            if action is None or action not in legal_actions:
                 print(f"Warning: Agent {current_player_id} provided illegal move {action} (Not in {legal_actions}). Choosing random.")
                 action = random.choice(legal_actions) # Fallback choice

        except Exception as e:
            print(f"Error during agent {current_player_id}'s turn: {e}")
            print("Choosing random action.")
            if not legal_actions: # Should not happen if check above works, but safety first
                 if not game.game_over: game.game_over = True; game.winner = 3
                 break
            action = random.choice(legal_actions)


        # --- Take Action ---
        # take_action internally updates the game state, player, next_board, checks win/draw
        game.take_action(action) # No player argument needed
        oldpos = action # Store the action taken as the new oldpos

        if display:
            print(f"\nPlayer {current_player_id} played {action}")
            game.display()
            # input("Press Enter to continue...") # Optional pause for debugging

    # Game finished
    if display:
        print("="*20)
        print("GAME OVER!")
        # Final state is already displayed inside display() if game_over is true
        # game.display() # Display final state one last time if not done by loop's end
        if game.winner == 1:
            print("Player 1 (X) wins!")
        elif game.winner == 2:
            print("Player 2 (O) wins!")
        elif game.winner == 3:
            print("It's a draw!")
        else:
            # Should not happen if winner is always 1, 2, or 3 on game_over
            print(f"Game ended inconclusively (Winner code: {game.winner}).")

    return game.winner # Return 1, 2, or 3


# --- Interface Implementation (Corrected) ---
class InterfarceTTTU(GameInterface):
    def __init__(self):
            self.game = TicTacToeUltimate()

    def get_legal_actions(self) -> List[Tuple[int, int]]: # Added type hint
            return self.game.get_legal_actions()

    def is_terminal(self) -> bool:
            """Vérifie si l'état est terminal (fin de partie)."""
            return self.game.game_over

    # --- Bug 2 Corrected ---
    def get_winner(self) -> Optional[int]:
            """
            Returns the winner (1 or 2), 3 for a draw, or None if the game is not finished.
            """
            if self.game.game_over:
                return self.game.winner # Returns 1, 2, or 3 (draw)
            else:
                return None

    # --- Bug 3 Corrected ---
    def take_action(self, action: Tuple[int, int]): # Added type hint
            """Applique une action pour le joueur courant et retourne l'objet interface."""
            # The player argument is removed as take_action uses the internal current_player
            self.game.take_action(action)
            return self # Return self for potential chaining


# --- Example Usage (Corrected Agent Signatures) ---
if __name__ == "__main__":
    class JRandom():
        def __init__(self,name):
            self.name = name

        # --- Enhancement 2 Applied ---
        def joue(self, legal_actions: List[Tuple[int, int]], oldpos=None): # Corrected param name
            # Basic random agent ignores oldpos
            return random.choice(legal_actions)

    class JMan():
        def __init__(self,name):
            self.name= name

        # --- Enhancement 2 Applied ---
        def joue(self, legal_actions: List[Tuple[int, int]], oldpos=None): # Corrected param name
            print(f"Legal moves: {legal_actions}")
            while True:
                try:
                    move_str = input(f"Player {self.name}, enter move (row col): ")
                    action = tuple(map(int, move_str.split()))
                    if action in legal_actions:
                        return action
                    else:
                        print("Invalid move. Choose from the legal moves list.")
                except Exception as e:
                    print(f"Invalid input format. Use 'row col'. Error: {e}")


    # Test the play function
    j1 = JRandom("Randy")
    j2 = JRandom("Bobby")
    j_human = JMan("Human")

    results: Dict[int, int] = {1: 0, 2: 0, 3: 0, 0:0} # P1 wins, P2 wins, Draws, Errors/Inconclusive
    num_games = 100

    print(f"Playing {num_games} games between two random agents...")
    for i in range(num_games):
        # Agents passed to play have the 'joue' method with the corrected signature
        winner = play(j1, j2, display=False)
        if winner in results:
             results[winner] += 1
        else:
             results[0] += 1 # Count unexpected winner codes
        if (i+1)%10 == 0: print(f"Game {i+1}/{num_games} complete.")

    print("\n--- Results ---")
    total_reported = results[1] + results[2] + results[3]
    if total_reported == 0: total_reported = 1 # Avoid division by zero
    print(f"Player 1 Wins: {results[1]} ({(results[1]/num_games)*100:.1f}%)")
    print(f"Player 2 Wins: {results[2]} ({(results[2]/num_games)*100:.1f}%)")
    print(f"Draws:         {results[3]} ({(results[3]/num_games)*100:.1f}%)")
    if results[0] > 0:
        print(f"Errors/Other:  {results[0]}") # Should be 0 if play function returns correctly

    # Example of one visualized game
    print("\n--- Playing one visualized game (Random vs Random) ---")
    play(j1, j2, display=True)

    # Example of playing against human
    # print("\n--- Playing Human vs Random ---")
    # play(j_human, j2, display=True)

# --- END OF FILE TTTU.py ---