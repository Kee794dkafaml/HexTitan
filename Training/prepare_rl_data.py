"""
HexTitan - RL Self-Play Data Preparation

Converts selfplay_data.jsonl to Numpy Memmap tensors for RL training.

Input format (per line):
    {
        "game_id": int,
        "winner": 1|2,
        "primary_player": 0|1|2,        # optional; 0 keeps all samples
        "opening_moves": [int, ...],   # optional forced-opening prefix
        "moves": [int, ...],           # searched moves after the prefix
        "policies": [[121 floats], ...]
    }

Output memmap files in ./data/processed/rl_memmap/:
    - x.dat:    (N, 3, 11, 11) float32 - Board state tensors
    - pi.dat:   (N, 121)        float32 - MCTS policy distributions (soft targets)
    - v.dat:    (N,)            float32 - Value targets (+1/-1)
    - meta.npz: Metadata with sample count
"""

import os
import json
import numpy as np
import time

# =============================================================================
# Configuration
# =============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_FILE = os.path.join(os.path.dirname(BASE_DIR), "selfplay_data.jsonl")
OUTPUT_DIR = os.path.join(BASE_DIR, "data", "processed", "rl_memmap")
BOARD_SIZE = 11
NUM_ACTIONS = BOARD_SIZE * BOARD_SIZE  # 121


# =============================================================================
# Board State Reconstruction
# =============================================================================
def resolve_primary_player(game):
    """Return the actor role whose samples should be kept for this game."""
    try:
        return int(game.get('primary_player') or 0)
    except (TypeError, ValueError):
        return 0


def current_player_after_moves(move_count):
    """Return the side to move after `move_count` plies (1 = Red, 2 = Blue)."""
    return 1 if move_count % 2 == 0 else 2


def should_keep_sample(primary_player, current_player):
    """Keep only the actor's own samples unless the game is legacy/unlabeled."""
    return primary_player == 0 or primary_player == current_player


def reconstruct_board(moves_so_far, board_size=11):
    """
    Reconstruct the board state after a sequence of integer moves.

    Args:
        moves_so_far: List of integer move indices (0-120)
        board_size: Board size (11)

    Returns:
        board: (board_size, board_size) int8 array, 0=empty, 1=Red, 2=Blue
        current_player: 1 (Red) or 2 (Blue), whose turn it is next
    """
    board = np.zeros((board_size, board_size), dtype=np.int8)
    current_player = 1  # Red goes first

    for move in moves_so_far:
        row = move // board_size
        col = move % board_size
        board[row, col] = current_player
        current_player = 3 - current_player  # Toggle 1 <-> 2

    return board, current_player


def get_canonical_tensor(board, current_player, board_size=11):
    """
    Generate canonical perspective tensor.

    The network always sees the board from the perspective of the player
    trying to connect top-to-bottom (Red's natural direction).

    For Red (player 1): tensor = [my_stones, opp_stones, ones], no transpose
    For Blue (player 2): tensor = [my_stones.T, opp_stones.T, ones], transposed

    Args:
        board: (11, 11) int8 array
        current_player: 1 (Red) or 2 (Blue)
        board_size: Board size

    Returns:
        tensor: (3, 11, 11) float32 array
        is_transposed: bool
    """
    p1_stones = (board == 1).astype(np.float32)
    p2_stones = (board == 2).astype(np.float32)

    if current_player == 1:
        # Red's turn: already connecting top-bottom, no transform needed
        tensor = np.stack([
            p1_stones,  # Ch0: My stones (Red)
            p2_stones,  # Ch1: Opponent's stones (Blue)
            np.ones((board_size, board_size), dtype=np.float32)  # Ch2: Color plane
        ])
        return tensor, False
    else:
        # Blue's turn: transpose to convert left-right goal to top-bottom
        tensor = np.stack([
            p2_stones.T,  # Ch0: My stones (Blue, transposed)
            p1_stones.T,  # Ch1: Opponent's stones (Red, transposed)
            np.ones((board_size, board_size), dtype=np.float32)  # Ch2: Color plane
        ])
        return tensor, True


# =============================================================================
# Policy Transformation
# =============================================================================
def transform_policy(policy, is_transposed, board_size=11):
    """
    Transform policy vector to match canonical perspective.

    When the board is transposed (Blue's turn), the policy vector
    must also be transposed: reshape (121,) -> (11,11), .T, flatten.

    Args:
        policy: (121,) float32 array - MCTS search distribution
        is_transposed: Whether board was transposed
        board_size: Board size

    Returns:
        (121,) float32 array - transformed policy
    """
    if not is_transposed:
        return policy

    # Reshape to 2D grid, transpose spatial axes, flatten back
    return policy.reshape(board_size, board_size).T.flatten()


def augment_rotation_180(tensor, policy):
    """
    Apply 180-degree rotation augmentation (Hex center symmetry).

    Args:
        tensor: (3, 11, 11) float32 board tensor
        policy: (121,) float32 policy vector

    Returns:
        aug_tensor: (3, 11, 11) rotated tensor
        aug_policy: (121,) rotated policy
    """
    # Rotate tensor 180 degrees in spatial dimensions
    aug_tensor = np.rot90(tensor, k=2, axes=(1, 2)).copy()

    # Rotate policy: (r,c) -> (10-r, 10-c) reverses the flat index order
    aug_policy = policy[::-1].copy()

    return aug_tensor, aug_policy


# =============================================================================
# Two-Pass Processing
# =============================================================================
def count_total_samples(input_file):
    """
    First pass: count total samples for memmap pre-allocation.
    Each move position generates 2 samples (original + 180-degree augmentation).
    """
    total = 0
    num_games = 0

    with open(input_file, 'r', encoding='utf-8') as f:
        for line in f:
            game = json.loads(line)
            opening_moves = game.get('opening_moves', [])
            moves = game['moves']
            primary_player = resolve_primary_player(game)

            for step_idx in range(len(moves)):
                current_player = current_player_after_moves(
                    len(opening_moves) + step_idx
                )
                if should_keep_sample(primary_player, current_player):
                    total += 2  # Original + augmentation
            num_games += 1

    return total, num_games


def process_and_write(input_file, x_mm, pi_mm, v_mm):
    """
    Second pass: process games and write directly to memmap arrays.
    """
    write_idx = 0
    games_processed = 0

    with open(input_file, 'r', encoding='utf-8') as f:
        for line in f:
            game = json.loads(line)
            opening_moves = game.get('opening_moves', [])
            moves = game['moves']
            policies = game['policies']
            winner = game['winner']
            primary_player = resolve_primary_player(game)

            for step_idx in range(len(moves)):
                current_player = current_player_after_moves(
                    len(opening_moves) + step_idx
                )
                if not should_keep_sample(primary_player, current_player):
                    continue

                # Reconstruct board state before this move
                board, current_player = reconstruct_board(
                    opening_moves + moves[:step_idx], BOARD_SIZE
                )

                # Get canonical tensor
                tensor, is_transposed = get_canonical_tensor(
                    board, current_player, BOARD_SIZE
                )

                # Transform policy to match canonical perspective
                policy = np.array(policies[step_idx], dtype=np.float32)
                policy = transform_policy(policy, is_transposed, BOARD_SIZE)

                # Value target: +1 if current player wins, -1 otherwise
                value = 1.0 if winner == current_player else -1.0

                # --- Write original sample ---
                x_mm[write_idx] = tensor
                pi_mm[write_idx] = policy
                v_mm[write_idx] = value
                write_idx += 1

                # --- Write 180-degree augmented sample ---
                aug_tensor, aug_policy = augment_rotation_180(tensor, policy)
                x_mm[write_idx] = aug_tensor
                pi_mm[write_idx] = aug_policy
                v_mm[write_idx] = value  # Value unchanged by rotation
                write_idx += 1

            games_processed += 1
            if games_processed % 500 == 0:
                print(
                    f"  Processed {games_processed} games "
                    f"({write_idx:,} samples written)"
                )

    return write_idx


# =============================================================================
# Main
# =============================================================================
def main():
    print("=" * 60)
    print("HexTitan - RL Self-Play Data Preparation")
    print("=" * 60)

    if not os.path.exists(INPUT_FILE):
        print(f"[ERROR] Input file not found: {INPUT_FILE}")
        return

    # Pass 1: Count samples
    print(f"\nPass 1: Counting samples from {INPUT_FILE}...")
    start = time.time()
    total_samples, num_games = count_total_samples(INPUT_FILE)
    print(f"  Games: {num_games:,}")
    print(f"  Total samples (with augmentation): {total_samples:,}")
    print(f"  Counting took {time.time() - start:.1f}s")

    # Estimate disk usage
    x_bytes = total_samples * 3 * BOARD_SIZE * BOARD_SIZE * 4
    pi_bytes = total_samples * NUM_ACTIONS * 4
    v_bytes = total_samples * 4
    total_gb = (x_bytes + pi_bytes + v_bytes) / (1024 ** 3)
    print(f"  Estimated disk usage: {total_gb:.2f} GB")

    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Pre-allocate memmap files
    print(f"\nCreating memmap files in {OUTPUT_DIR}...")

    x_mm = np.memmap(
        os.path.join(OUTPUT_DIR, "x.dat"),
        dtype=np.float32, mode='w+',
        shape=(total_samples, 3, BOARD_SIZE, BOARD_SIZE)
    )
    print(f"  x.dat: shape ({total_samples}, 3, {BOARD_SIZE}, {BOARD_SIZE}), float32")

    pi_mm = np.memmap(
        os.path.join(OUTPUT_DIR, "pi.dat"),
        dtype=np.float32, mode='w+',
        shape=(total_samples, NUM_ACTIONS)
    )
    print(f"  pi.dat: shape ({total_samples}, {NUM_ACTIONS}), float32")

    v_mm = np.memmap(
        os.path.join(OUTPUT_DIR, "v.dat"),
        dtype=np.float32, mode='w+',
        shape=(total_samples,)
    )
    print(f"  v.dat: shape ({total_samples},), float32")

    # Pass 2: Process and write
    print(f"\nPass 2: Processing games and writing to memmap...")
    start = time.time()
    samples_written = process_and_write(INPUT_FILE, x_mm, pi_mm, v_mm)
    elapsed = time.time() - start
    print(f"\n  Samples written: {samples_written:,}")
    print(f"  Processing took {elapsed:.1f}s")

    # Flush to disk
    print("\nFlushing to disk...")
    x_mm.flush()
    pi_mm.flush()
    v_mm.flush()

    # Save metadata
    meta_path = os.path.join(OUTPUT_DIR, "meta.npz")
    np.savez(meta_path, n_samples=samples_written)
    print(f"Metadata saved: {meta_path}")

    # Cleanup
    del x_mm, pi_mm, v_mm

    print("\n" + "=" * 60)
    print("RL data preparation complete!")
    print(f"  Output: {OUTPUT_DIR}")
    print(f"  Samples: {samples_written:,}")
    print("=" * 60)


if __name__ == "__main__":
    main()
