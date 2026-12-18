"""实验二：用查表策略做 BC 与学生状态补标；演示盲区，不是原文复现。"""

def expert(x):
    return -1 if x > 0 else (1 if x < 0 else 0)

def rollout(policy, x, horizon=5):
    path = [x]
    for _ in range(horizon):
        if x == 0:
            break
        x += policy.get(x, 0)  # 没见过时保持
        path.append(x)
    return path

def main():
    data = {x: expert(x) for x in [-1, 0, 1]}
    policy = data.copy()
    for stage in range(3):
        paths = [rollout(policy, x) for x in (-3, -2, 2, 3)]
        score = sum(p[-1] == 0 for p in paths)
        print('stage', stage, 'success', score, '/4', 'from +3:', paths[-1])
        assert score == 2 * stage
        if stage < 2:
            # 训练集起点独立指定。测试轨迹不回写；这里只是相同状态空间的诊断。
            states = {s for x in (-2-stage, 2+stage) for s in rollout(policy, x)}
            for s in sorted(states - data.keys()):
                data[s] = expert(s)
            policy = data.copy()
    print('uncovered +4:', rollout(policy, 4))
    assert rollout(policy, 4)[-1] != 0

if __name__ == '__main__':
    main()
