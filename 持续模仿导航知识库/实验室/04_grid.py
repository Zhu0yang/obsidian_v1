"""实验四：四邻接栅格，广度优先搜索作专家；逐步动作查表模仿。"""
from collections import deque

MAP = ('.......', '...#...', '...#...', '...#...', '.......')
GOAL = (2, 6)
MOVES = ((0, 1), (-1, 0), (1, 0), (0, -1))

def step(p, a):
    return p[0]+a[0], p[1]+a[1]

def valid(p):
    r, c = p
    return 0 <= r < len(MAP) and 0 <= c < len(MAP[0]) and MAP[r][c] != '#'

def plan(start):
    queue = deque([(start, [])])
    seen = {start}
    while queue:
        p, actions = queue.popleft()
        if p == GOAL:
            return actions
        for a in MOVES:
            q = step(p, a)
            if valid(q) and q not in seen:
                seen.add(q)
                queue.append((q, actions+[a]))
    raise ValueError('unreachable')

def imitate(starts):
    policy = {}
    for p in starts:
        for a in plan(p):
            policy[p] = a
            p = step(p, a)
    return policy

def rollout(policy, start):
    p = start
    for n in range(21):
        if p == GOAL:
            return 'success', n
        if n == 20:
            return 'timeout', n
        q = step(p, policy.get(p, (0, 1)))  # 未见位置默认向右
        if not valid(q):
            return 'collision', n
        p = q

if __name__ == '__main__':
    for row in MAP:
        print(row)
    for starts in [[(2, 0)], [(2, 0), (4, 0)]]:
        student = imitate(starts)
        scores = []
        for x in [(2, 1), (3, 0), (4, 1), (1, 0)]:
            shortest = len(plan(x))  # 仅用于评分
            why, travelled = rollout(student, x)
            success = int(why == 'success')
            spl = success * shortest/max(shortest, travelled)
            scores.append((success, spl))
            print(x, why, 'shortest/actual:', shortest, travelled)
        sr, spl = [sum(col)/len(col) for col in zip(*scores)]
        print('demos:', len(starts), 'SR:', sr, 'SPL:', round(spl, 4))
        assert 0 <= spl <= sr <= 1
