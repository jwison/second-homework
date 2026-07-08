import numpy as np
import time

# ========== 练习1 ==========

# 1.1 矩阵乘法
print("1.1 矩阵乘法时间对比")
A = np.random.randn(1000, 2000)
B = np.random.randn(2000, 3000)

t0 = time.time()
C1 = np.dot(A, B)
print("np.dot:", time.time() - t0)

t0 = time.time()
C2 = A @ B
print("A @ B:", time.time() - t0)

t0 = time.time()
C3 = np.matmul(A, B)
print("np.matmul:", time.time() - t0)


# 1.2 内存布局
print("\n1.2 内存布局对求和速度的影响")
C = np.random.randn(1000, 1000)  # 默认 C 连续
F = np.asfortranarray(np.random.randn(1000, 1000))  # 转成 F 连续

t0 = time.time()
C.sum(axis=1)
print("C连续, 按行求和:", time.time() - t0)

t0 = time.time()
C.sum(axis=0)
print("C连续, 按列求和:", time.time() - t0)

t0 = time.time()
F.sum(axis=1)
print("F连续, 按行求和:", time.time() - t0)

t0 = time.time()
F.sum(axis=0)
print("F连续, 按列求和:", time.time() - t0)


# 1.3 减少临时内存
print("\n1.3 减少临时内存分配")
X = np.random.randn(500, 500)
res = np.empty_like(X)

t0 = time.time()
Y1 = X * X + 2 * X + 1
print("普通写法:", time.time() - t0)

t0 = time.time()
np.multiply(X, X, out=res)
np.multiply(2, X, out=res)   # 覆盖 res
np.add(res, 1, out=res)
print("复用内存写法:", time.time() - t0)


# ========== 练习2 ==========

# 2.1 对数收益率
print("\n2.1 对数收益率")
prices = np.array([100, 102, 105, 103, 107])
ret = np.log(prices[1:] / prices[:-1])
print("价格:", prices)
print("对数收益率:", ret)


# 2.2 移动平均
print("\n2.2 移动平均线")
np.random.seed(42)
prices = np.cumsum(np.random.randn(100) * 2) + 100

def ma_by_convolve(x, w):
    return np.convolve(x, np.ones(w)/w, mode='valid')

def ma_by_cumsum(x, w):
    s = np.cumsum(np.insert(x, 0, 0))
    return (s[w:] - s[:-w]) / w

ma5 = ma_by_convolve(prices, 5)
ma20 = ma_by_convolve(prices, 20)
print("5日均线(前10个):", ma5[:10])
print("20日均线(前10个):", ma20[:10])

t0 = time.time()
ma_by_convolve(prices, 5)
print("convolve 耗时:", time.time() - t0)

t0 = time.time()
ma_by_cumsum(prices, 5)
print("cumsum 耗时:", time.time() - t0)


# 2.3 风险分析
print("\n2.3 风险分析")
rets = np.random.randn(1000, 252) * 0.02
vol = np.std(rets, axis=1, ddof=1) * np.sqrt(252)
corr = np.corrcoef(rets)

print("平均年化波动率:", vol.mean())
print("波动率范围: [%.4f, %.4f]" % (vol.min(), vol.max()))
print("相关系数矩阵形状:", corr.shape)
print("前5只股票的相关系数矩阵:\n", corr[:5, :5])