import numpy as np
import random
import matplotlib.pyplot as plt


def MC(f, N, low, high):
    total = 0
    for i in range(N):
        x = low + (high - low) * random.random()
        total += f(x)
    sum = (high - low) * total / N
    return sum


N = np.array([10, 100, 1000, 10000, 100000, 1000000])


### Question 1
def fun(x):
    return 1 - np.exp(-x)


ans1 = []

for n in N:
    y = MC(fun, n, 0, 1)
    ans1.append(y)

y = fun(N)
print(ans1)
plt.plot(N, ans1)
plt.savefig("problem1G")
plt.close()
plt.plot(N, y)
plt.savefig("problem1gx")
plt.close()


### Question 2
def fun1(x):
    return np.sin(x**2)


ans2 = []

for n in N:
    y = MC(fun1, n, 0, np.pi / 2)
    ans2.append(y)


print(ans2)
plt.plot(N, fun1(N))
plt.savefig("problem2gx.png")
plt.close()
plt.plot(N, ans2)
plt.savefig("problem2G")
plt.close()

### Question 3


def mc_sqrt2(N):
    hits = 0
    for _ in range(N):
        u = 2 * random.random()  # u in [0, 2)
        if u * u <= 2:
            hits += 1
    return 2 * hits / N


ans3 = []

for n in N:
    ans3.append(mc_sqrt2(n))

print(ans3)
plt.plot(N, ans3)
plt.savefig("probelm3G")
plt.close()
