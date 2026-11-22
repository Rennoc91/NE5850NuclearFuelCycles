import numpy as np
import random


def MC(f, N, low, high):
    total = 0
    for i in range(N):
        x = low + (high - low) * random.random()
        total += f(x)
    sum = (high - low) * total / N
    return sum


### Question 1
def fun(x):
    return 1 - np.exp(-x)


ans1 = MC(fun, 1000000, 1, 2)
print(ans1)


### Question 2
def fun1(x):
    return np.sin(x**2)


ans2 = MC(fun1, 1000000, 0, np.pi / 2)
print(ans2)

### Question 3


def mc_sqrt2(N):
    hits = 0
    for _ in range(N):
        u = 2 * random.random()  # u in [0, 2)
        if u * u <= 2:
            hits += 1
    return 2 * hits / N


ans3 = mc_sqrt2(1000000)
print(ans3)
