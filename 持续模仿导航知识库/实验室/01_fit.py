"""实验一：只用一个参数学习回到中线。没有第三方依赖。"""

def fit(lr, steps=5):
    data = [(-1, 1), (0, 0), (1, -1)]  # (位置, 专家动作)
    w = 0.0
    for step in range(steps + 1):
        loss = sum((w*x - a)**2 for x, a in data) / len(data)
        grad = sum(2*x*(w*x - a) for x, a in data) / len(data)
        print(f"{step}: w={w:7.3f}  MSE={loss:8.4f}  grad={grad:7.3f}")
        if step < steps:
            w -= lr * grad
    return w

if __name__ == '__main__':
    print('lr=0.5')
    w = fit(0.5)
    assert abs(w + 1) < 0.01
    print('lr=2.0')
    assert abs(fit(2.0) + 1) > 1
    print('x=2, raw prediction:', round(2*w, 3), 'physical limit: -1')
