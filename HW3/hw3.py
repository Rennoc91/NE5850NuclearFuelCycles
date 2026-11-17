import numpy as np
import matplotlib.pyplot as plt

## 2 SWU plot

xp = np.linspace(0.01,0.95,1000)
xf = 0.00711
xw = 0.002

def V(x):
    f = (1 - 2*x) * np.log((1 - x)/x)
    return f

def swup(x):
    f = V(x) + (x - xf)/(xf - xw)*V(xw) - (x - xw)/(xf - xw)*V(xf)
    return f

def swuf(x):
    f = swup(x) * (xf - xw) / (x - xw)
    return f

plt.plot(xp,swup(xp),label = 'SWU/P')
plt.yscale('log')
plt.xlabel('Enrichment')
# plt.ylabel('SWU/P')
# plt.savefig('SWUP.pdf')
# plt.show()

plt.plot(xp,swuf(xp),label = 'SWU/F')
#plt.yscale('log')
# plt.xlabel('Enrichment')
# plt.ylabel('SWU/F')
plt.legend()
#plt.savefig('Graph.pdf')
#plt.show()

N = 2

def f(A,B):
    f = A/B * (A**N - 1)/(B**N - 1) * (B**(N+1) - 1)/(A**(N+1) - 1)
    return f

print(f(5,.01))

print(1/.01)