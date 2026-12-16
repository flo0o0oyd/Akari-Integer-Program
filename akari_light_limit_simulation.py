import random

import pulp


board_sizes = [5, 6]
samples = 1000
comparisons = [(2, 1), (3, 2), (4, 3), (3, 1), (4, 2)]
seed = 2026


def segment_of_cell(board, row, col):
    visible = {(row, col)}
    directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    for dr, dc in directions:
        r, c = row + dr, col + dc
        while 0 <= r < len(board) and 0 <= c < len(board[r]):
            if board[r][c] == "#":
                break
            visible.add((r, c))
            r += dr
            c += dc

    return visible


def ip_opt_range(segment, k):
    model = pulp.LpProblem("Akari", pulp.LpMinimize)
    x = pulp.LpVariable.dicts("bulb", list(segment), cat="Binary")
    model += pulp.lpSum(x.values())

    for u in segment:
        row, col = u
        within_range = [
            v for v in segment[u]
            if abs(v[0] - row) + abs(v[1] - col) <= k
        ]
        model += pulp.lpSum(x[v] for v in within_range) >= 1

        for v in within_range:
            if u < v:
                model += x[u] + x[v] <= 1

    solver = pulp.PULP_CBC_CMD(msg=False)
    status = model.solve(solver)
    if status != pulp.LpStatusOptimal:
        raise RuntimeError(f"CBC status: {pulp.LpStatus[status]}")

    return round(pulp.value(model.objective))


def run_simulation():
    rng = random.Random(seed)

    for n in board_sizes:
        # Each list counts decreases, ties, and increases in that order.
        counts = {pair: [0, 0, 0] for pair in comparisons}
        total = 0
        print(f"\nBoard size: {n} x {n}", flush=True)

        while total < samples:
            board = ["".join(rng.choices(".#", k=n)) for _ in range(n)]
            segment = {}
            for row in range(n):
                for col in range(n):
                    if board[row][col] == ".":
                        segment[(row, col)] = segment_of_cell(board, row, col)
            if not segment:
                continue

            opt = {}
            for k in range(1, 5):
                opt[k] = ip_opt_range(segment, k)

            for k_large, k_small in comparisons:
                change = opt[k_small] - opt[k_large]
                pair_counts = counts[k_large, k_small]
                if change < 0:
                    pair_counts[0] += 1
                elif change == 0:
                    pair_counts[1] += 1
                else:
                    pair_counts[2] += 1

            total += 1
            if total % 250 == 0:
                print(f"Completed {total}/{samples} boards", flush=True)

        print(f"Total boards: {total}")
        for k_large, k_small in comparisons:
            fewer, same, more = counts[k_large, k_small]
            print(
                f"{k_large} -> {k_small}: "
                f"decreased {fewer} ({fewer / total:.2%}), "
                f"unchanged {same}, increased {more}"
            )


if __name__ == "__main__":
    run_simulation()
