"""实验三：同一线性学生按顺序学两种控制规律，评测更新前后闭环表现。"""
from random import Random
from statistics import mean

# 两个域有可辨认的线索 c，环境响应系数不同。目标 x=0，专家一步只消除一半偏差。
def gain(c):
    return 1.0 if c == -1 else 0.20

def features(x, c):
    return x, 0.5*c*x

def predict(w, x, c):
    f = features(x, c)
    return w[0]*f[0] + w[1]*f[1]

def demos(c):
    return [(x, c, -0.5*x/gain(c)) for x in (-1.0, -0.8, -0.6, 0.6, 0.8, 1.0)]

def train(w, batch, steps):
    for _ in range(steps):
        grad = [0.0, 0.0]
        for x, c, a in batch:
            error = predict(w, x, c) - a
            for j, f in enumerate(features(x, c)):
                grad[j] += 2*error*f / len(batch)
        for j in range(2):
            w[j] -= 0.3*grad[j]

def evaluate(w, c):
    errors = []
    for x in (-0.95, -0.75, -0.55, 0.55, 0.75, 0.95):
        for _ in range(5):
            x += gain(c)*predict(w, x, c)
        errors.append(abs(x))
    return mean(errors), mean(e <= 0.04 for e in errors)

def run(method, seed):
    w = [0.0, 0.0]
    a = demos(-1)
    train(w, a, 80)
    before = evaluate(w, -1)
    kept = {'seq': 0, 'replay': 2, 'all': 6}[method]
    memory = Random(seed).sample(a, kept)
    del a
    # 各法 80 次更新、每次 12 个样本；第二阶段新旧样本比例不全相同。
    b = demos(1)
    batch = b + (memory*(6//kept) if kept else b)
    train(w, batch, 80)
    return before, evaluate(w, -1), evaluate(w, 1)

if __name__ == '__main__':
    for method in ['seq', 'replay', 'all']:
        for seed in range(3):
            result = run(method, seed)
            print(method, seed, 'A1 A2 B2:', ' '.join(f'{e:.5f}/{sr:.2f}' for e, sr in result))
            assert all(0 <= sr <= 1 for e, sr in result)
    assert run('all', 0)[1][0] < run('seq', 0)[1][0]
