import random
from functools import cache
from statistics import mean

import matplotlib.pyplot as plt


# 一般只需要改这里。
BOARD_SIZES = [3, 4, 5, 6, 7, 8]
EXHAUSTIVE_UP_TO = 4
SAMPLES = 1000
SEED = 20261206


def make_board(n, number):
    """把棋盘编号转成 n 行。每个二进制位代表一个格子。"""
    tiles = []
    for _ in range(n * n):
        tiles.append("." if number % 2 else "#")
        number //= 2
    return ["".join(tiles[start:start + n]) for start in range(0, n * n, n)]


def segment_of_cell(board, row, col):
    """返回从这个白格能照亮的所有格子，包括它自己。"""
    visible = {(row, col)}
    n = len(board)
    for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        r, c = row + dr, col + dc
        while 0 <= r < n and 0 <= c < n and board[r][c] == ".":
            visible.add((r, c))
            r += dr
            c += dc
    return visible


def evaluate_board(board):
    """对一块棋盘返回 G_min、G_max、E_1、E_2。"""
    segment = {}
    for row, tiles in enumerate(board):
        for col, tile in enumerate(tiles):
            if tile == ".":
                segment[(row, col)] = segment_of_cell(board, row, col)

    @cache
    def greedy_moves(unlit):
        gains = {cell: len(segment[cell] & unlit) for cell in unlit}
        best_gain = max(gains.values(), default=0)
        if best_gain <= 1:
            return best_gain, []

        remaining = []
        for cell, gain in gains.items():
            if gain == best_gain:
                remaining.append(unlit - segment[cell])
        return best_gain, remaining

    @cache
    def search(unlit):
        best_gain, remaining = greedy_moves(unlit)

        # 如果每盏灯最多照亮一格，剩下的格子各需一盏灯。
        if best_gain <= 1:
            count = len(unlit)
            return count, count, count, count

        outcomes = [search(state) for state in remaining]
        gmin = 1 + min(result[0] for result in outcomes)
        gmax = 1 + max(result[1] for result in outcomes)

        # k=1 在当前所有并列格子中等概率选择。
        e1 = 1 + mean(result[2] for result in outcomes)

        # k=2 在当前并列格子中，保留下一步收益最高的选项。
        next_gains = [greedy_moves(state)[0] for state in remaining]
        best_next = max(next_gains)
        e2 = 1 + mean(
            result[3] for result, gain in zip(outcomes, next_gains)
            if gain == best_next
        )
        return gmin, gmax, e1, e2

    # frozenset 和 set 一样做集合运算，还可以用作缓存的键。
    result = search(frozenset(segment))
    greedy_moves.cache_clear()
    search.cache_clear()
    return result


def evaluate_size(n):
    last_board = 2 ** (n * n) - 1
    # 编号 0 是全黑棋盘，跳过。
    if n <= EXHAUSTIVE_UP_TO:
        count = last_board
        method = "exhaustive"
        board_numbers = range(1, last_board + 1)
    else:
        count = SAMPLES
        method = "sampled"
        rng = random.Random(SEED + n)
        board_numbers = (rng.randint(1, last_board) for _ in range(count))

    results = [evaluate_board(make_board(n, number)) for number in board_numbers]
    gmins, gmaxs, k1_steps, k2_steps = zip(*results)
    gmin, gmax = mean(gmins), mean(gmaxs)
    e1, e2 = mean(k1_steps), mean(k2_steps)

    gaps = (gmax - gmin, e2 - gmin, e1 - e2)
    print(f"n={n}, {count:,} boards ({method})")
    print(f"  G_min={gmin:.6f}, G_max={gmax:.6f}, E_1={e1:.6f}, E_2={e2:.6f}")
    print(
        f"  G_max - G_min={gaps[0]:.6f}, E_2 - G_min={gaps[1]:.6f}, "
        f"E_1 - E_2={gaps[2]:.6f}",
        flush=True,
    )
    return gaps


if __name__ == "__main__":
    results = [evaluate_size(n) for n in BOARD_SIZES]
    greedy_gap, lookahead_gap, bulbs_saved = zip(*results)

    plt.plot(BOARD_SIZES, greedy_gap, "o-", label=r"$G_{\max}-G_{\min}$")
    plt.plot(BOARD_SIZES, lookahead_gap, "s-", label=r"$E_2-G_{\min}$")
    plt.plot(BOARD_SIZES, bulbs_saved, "^-", label=r"$E_1-E_2$")
    plt.xlabel("Board size n")
    plt.ylabel("Mean difference in bulb count")
    plt.xticks(BOARD_SIZES)
    plt.legend()
    plt.tight_layout()
    plt.savefig("akari_gaps.pdf")
    plt.show()
