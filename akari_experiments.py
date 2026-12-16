from functools import cache
import pulp
from itertools import product
import random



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

board = [
    "....#",
    "#....",
    "##...",
    "##...",
    "##...",
]

#print(sorted(segment_of_cell(board, 2, 2)))

segment = {}
for row in range(len(board)):
    for col in range(len(board[row])):
        if board[row][col] == ".":
            segment[(row, col)] = segment_of_cell(board, row, col)
unlit = set(segment)

# def greedy(segment):
#     unlit = set(segment)
#     bulbs = []

#     while unlit:
#         gain = {}
#         for cell in unlit:
#             gain[cell] = len(segment[cell] & unlit)

#         best_gain = max(gain.values())
#         best_cells = [cell for cell in unlit if gain[cell] == best_gain]
#         chosen = min(best_cells)

#         bulbs.append(chosen)
#         unlit = unlit - segment[chosen]

#     return bulbs
# bulbs = greedy(segment)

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

# print(g_min, g_max)

#One way to get global

# def global_opt(segment):
#     @cache
#     def search(unlit):
#         if not unlit:
#             return 0

#         best = len(unlit)
#         for cell in unlit:
#             remaining = unlit - segment[cell]
#             count = 1 + search(remaining)
#             best = min(best, count)

#         return best

#     return search(frozenset(segment))


# print(global_opt(segment))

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
    solver = pulp.PULP_CBC_CMD(msg=False)
    model.solve(solver)
    return round(pulp.value(model.objective))


def ip_opt_range(segment, k):
    model = pulp.LpProblem("Akari", pulp.LpMinimize)
    x = pulp.LpVariable.dicts("bulb", list(segment), cat="Binary")
    model += pulp.lpSum(x.values())
    for u in segment:
        row, col = u
        within_range = [ v for v in segment[u] if abs(v[0] - row) + abs(v[1] - col) <= k]
        model += pulp.lpSum(x[v] for v in within_range) >= 1
        for v in within_range:
            if u < v:
                model += x[u] + x[v] <= 1
    solver = pulp.PULP_CBC_CMD(msg=False)
    model.solve(solver)
    return round(pulp.value(model.objective))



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

n = 5
samples = 1000
k_large = 2
k_small = 1
rng = random.Random(2026)

total = 0
fewer = 0
same = 0
more = 0

while total < samples:
    board = ["".join(rng.choices(".#", k=n)) for _ in range(n)]

    segment = {}
    for row in range(n):
        for col in range(n):
            if board[row][col] == ".":
                segment[(row, col)] = segment_of_cell(board, row, col)

    if not segment:
        continue

    opt_large = ip_opt_range(segment, k_large)
    opt_small = ip_opt_range(segment, k_small)

    if opt_small < opt_large:
        fewer += 1
    elif opt_small == opt_large:
        same += 1
    else:
        more += 1

    total += 1

print(f"Range reduced from {k_large} to {k_small}")
print(f"OPT decreases: {fewer}/{total} ({fewer / total:.2%})")
print(f"OPT stays the same: {same}/{total} ({same / total:.2%})")
print(f"OPT increases: {more}/{total} ({more / total:.2%})")


# samples = 100
# rng = random.Random(2026)

# for n in [5, 6]:
#     total = 0
#     tie_matters = 0
#     greedy_misses_opt = 0

#     print(f"\nBoard size: {n} x {n}", flush=True)

#     while total < samples:
#         tiles = rng.choices(".#", k=n * n)
#         if "." not in tiles:
#             continue

#         board = []
#         for start in range(0, n * n, n):
#             board.append("".join(tiles[start:start + n]))

#         opt, g_min, g_max = analyze_board(board)
#         total += 1

#         if g_max > g_min:
#             tie_matters += 1
#         if g_min > opt:
#             greedy_misses_opt += 1

#         if total % 100 == 0:
#             print(f"Completed {total}/{samples} boards", flush=True)

#     print("Total boards:", total)
#     print("Tie-breaking affects the bulb count:", tie_matters)
#     print("Even the best greedy run misses OPT:", greedy_misses_opt)
#     print(f"Proportion that misses OPT: {greedy_misses_opt / total:.2%}")