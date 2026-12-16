import pulp
import random
from statistics import mean
import matplotlib.pyplot as plt


def segment_of_cell(board, row, col):
    if not (0 <= row < len(board) and 0 <= col < len(board[row])):
        raise ValueError("Size issue")
    segment = {(row, col)}
    directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    for dr, dc in directions:
        r, c = row + dr, col + dc  # 从灯旁边的第一格开始
        while 0 <= r < len(board) and 0 <= c < len(board[r]):
            if board[r][c] == "#":
                break
            segment.add((r, c))
            r += dr
            c += dc
    return segment

def greedy_min(unlit, segment):
    if not unlit:
        return 0
    gain = {}
    for cell in unlit:
        gain[cell] = len(segment[cell] & unlit)

    best_gain = max(gain.values())
    best_cells = [cell for cell in unlit if gain[cell] == best_gain]

    best_counts = []

    for cell in best_cells:
        remaining = unlit - segment[cell]
        low = greedy_min(remaining, segment)
        best_counts.append(1 + low)
    return min(best_counts)

def greedy_max(unlit, segment):
    if not unlit:
        return 0
    gain = {}
    for cell in unlit:
        gain[cell] = len(segment[cell] & unlit)

    best_gain = max(gain.values())
    best_cells = [cell for cell in unlit if gain[cell] == best_gain]

    worst_counts = []

    for cell in best_cells:
        remaining = unlit - segment[cell]
        high = greedy_max(remaining, segment)
        worst_counts.append(1 + high)
    return max(worst_counts)

def kstep(unlit, segment, k=2):
    if k <= 0 or not unlit:
        return 0, []
    gain = {}
    for cell in unlit:
        gain[cell] = len(segment[cell] & unlit)
    best_gain = max(gain.values())
    best_cells = [cell for cell in unlit if gain[cell] == best_gain]
    if k == 1:
        return best_gain, best_cells
    scores = {}
    for cell in best_cells:
        remaining = unlit - segment[cell]
        future_gain, _ = kstep(remaining, segment, k - 1)
        scores[cell] = best_gain + future_gain
    best_score = max(scores.values())
    choices = [cell for cell in best_cells if scores[cell] == best_score]
    return best_score, choices

def greedy_mean(unlit, segment, k=1):
    if not unlit:
        return 0

    score, choices = kstep(unlit, segment, k)
    counts = []

    for cell in choices:
        remaining = unlit - segment[cell]
        count = 1 + greedy_mean(remaining, segment, k)
        counts.append(count)

    return sum(counts) / len(counts)


def ip_opt(segment):
    model = pulp.LpProblem("Akari", pulp.LpMinimize)
    x = pulp.LpVariable.dicts("bulb", list(segment), cat="Binary")
    model += pulp.lpSum(x.values())
    for u in segment:
        row, col = u
        H = [v for v in segment[u] if v[0] == row]
        V = [v for v in segment[u] if v[1] == col]
        if u == min(H):
            model += pulp.lpSum(x[v] for v in H) <= 1
        if u == min(V):
            model += pulp.lpSum(x[v] for v in V) <= 1
        model += pulp.lpSum(x[v] for v in segment[u]) >= 1
    status = model.solve(pulp.PULP_CBC_CMD(msg=False))
    if status != pulp.LpStatusOptimal:
        raise RuntimeError("Nothing found")

    return sum(x[u].value() > 0.5 for u in segment)



def analyze_board(board):
    segment = {}
    for row in range(len(board)):
        for col in range(len(board[row])):
            if board[row][col] == ".":
                segment[(row, col)] = segment_of_cell(board, row, col)

    opt = ip_opt(segment)
    g_min = greedy_min(set(segment), segment)
    g_max = greedy_max(set(segment), segment)
    return opt, g_min, g_max


sizes = [3, 4, 5, 6, 7]
samples = 100

greedy_gap = []
lookahead_gap = []
bulbs_saved = []

for n in sizes:
    rng = random.Random(2026)

    k1_steps = []
    k2_steps = []
    gmin_steps = []
    gmax_steps = []

    while len(k1_steps) < samples:
        board = ["".join(rng.choices(".#", k=n)) for _ in range(n)]

        segment = {}
        for row in range(n):
            for col in range(n):
                if board[row][col] == ".":
                    segment[(row, col)] = segment_of_cell(board, row, col)

        if not segment:
            continue

        unlit = set(segment)
        k1_steps.append(greedy_mean(unlit, segment, k=1))
        k2_steps.append(greedy_mean(unlit, segment, k=2))
        gmin_steps.append(greedy_min(unlit, segment))
        gmax_steps.append(greedy_max(unlit, segment))

    greedy_gap.append(mean(gmax_steps) - mean(gmin_steps))
    lookahead_gap.append(mean(k2_steps) - mean(gmin_steps))
    bulbs_saved.append(mean(k1_steps) - mean(k2_steps))

    print(f"n={n}, G_max - G_min={greedy_gap[-1]:.4f}, "
          f"E_2 - G_min={lookahead_gap[-1]:.4f}, E_1 - E_2={bulbs_saved[-1]:.4f}",
          flush=True)

plt.plot(sizes, greedy_gap, "o-", label=r"$G_{\max}-G_{\min}$")
plt.plot(sizes, lookahead_gap, "s-", label=r"$E_2-G_{\min}$")
plt.plot(sizes, bulbs_saved, "^-", label=r"$E_1-E_2$")
plt.xlabel("Board size n")
plt.ylabel("Mean difference in bulb count")
plt.xticks(sizes)
plt.legend()
plt.tight_layout()
plt.show()