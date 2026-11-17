from xs_lookup import get_xs
import numpy as np
import matplotlib.pyplot as plt
import sys

## Energy levels
E_th = 0.0253 #eV
E_f = 2e6 #eV

## U-235
nu_u235_th = get_xs("U235", "nu", E_th)   
xsf_u235_th = get_xs("U235", "fission", E_th)
xsa_u235_th = get_xs("U235", "absorption", E_th)
nu_u235_f = get_xs("U235", "nu", E_f)   
xsf_u235_f = get_xs("U235", "fission", E_f)
xsa_u235_f = get_xs("U235", "absorption", E_f)

## U-238
nu_u238_th = get_xs("U238", "nu", E_th)   
xsf_u238_th = get_xs("U238", "fission", E_th)
xsa_u238_th = get_xs("U238", "absorption", E_th)
nu_u238_f = get_xs("U238", "nu", E_f)   
xsf_u238_f = get_xs("U238", "fission", E_f)
xsa_u238_f = get_xs("U238", "absorption", E_f)

## Pu-239
nu_pu239_th = get_xs("Pu239", "nu", E_th)   
xsf_pu239_th = get_xs("Pu239", "fission", E_th)
xsa_pu239_th = get_xs("Pu239", "absorption", E_th)
nu_pu239_f = get_xs("Pu239", "nu", E_f)   
xsf_pu239_f = get_xs("Pu239", "fission", E_f)
xsa_pu239_f = get_xs("Pu239", "absorption", E_f)

## U-233
nu_u233_th = get_xs("U233", "nu", E_th)   
xsf_u233_th = get_xs("U233", "fission", E_th)
xsa_u233_th = get_xs("U233", "absorption", E_th)
nu_u233_f = get_xs("U233", "nu",E_f)   
xsf_u233_f = get_xs("U233", "fission", E_f)
xsa_u233_f = get_xs("U233", "absorption", E_f)

### Problem 1
# 1.1
print()
print('Problem 1')
print('1.1')
u235_per = .9
u238_per = .1

eta_th = (u235_per*nu_u235_th*xsf_u235_th + u238_per*nu_u238_th*xsf_u238_th) / (u235_per*xsa_u235_th + u235_per*xsa_u238_th)
eta_f = (u235_per*nu_u235_f*xsf_u235_f + u238_per*nu_u238_f*xsf_u238_f) / (u235_per*xsa_u235_f + u235_per*xsa_u238_f)
print(f'k_th: {eta_th:.5g} k_f: {eta_f:.5g}') 
print()
print(xsf_u238_th)
#print(xsf_u238_f)
# print(xsa_u233_f)
#print(xsa_u238_f)
# print(nu_u233_f)
print()
# 1.2
print('1.2')

eta_th = (nu_pu239_th*xsf_pu239_th) / (xsa_pu239_th)
eta_f = (nu_pu239_f*xsf_pu239_f) / (xsa_pu239_f)
print(f'k_th: {eta_th:.5g} k_f: {eta_f:.5g}')

# 1.3
print('1.3')
eta_th = (nu_u233_th*xsf_u233_th) / (xsa_u233_th)
eta_f = (nu_u233_f*xsf_u233_f) / (xsa_u233_f)
print(f'k_th: {eta_th:.5g} k_f: {eta_f:.5g}')

### Question 1 notes
# k = eta because there is no information on a moderator 
# which will make f = 1

### Problem 2
print()
print('Problem 2')
a = nu_u235_th * xsf_u235_th
b = nu_u238_th * xsf_u238_th
c = xsa_u235_th
d =xsa_u238_th

per = (d - b) / (a - b - c + d) * 100
print(f'Minimum U-235 percentage: {per:.3g}%')

### Problem 3
print()
print('Problem 3')

MWe = 1000e6 #W
eta = .35
MWt = MWe / eta #MW
eV_fission = 200e6 #eV
joule_eV = 1.60218e-19 #J/eV
atom_fission = 1.16
u235amu = 235.0439231 #g/mol
NA = 6.0221408e23 #atoms/mol

fission_day = MWt * 3600 * 24 / (eV_fission * joule_eV)
print(f'{MWt:.4g}')
print(f'Fissions per day: {fission_day:.5g}')

atom_day = fission_day * atom_fission
print(f'Atoms per day: {atom_day:.5g}')

g_day = atom_day * u235amu / NA
print(f'Grams of U235 per day: {g_day:.5}')

kW_day = 100 / (30*24)
kwth_day = kW_day / eta
fission_day = kwth_day * 3600 * 24 / (eV_fission * joule_eV)
atom_day = fission_day * atom_fission
g_day = atom_day * u235amu / NA
print(f'Grams of U235 per day: {g_day:.5}')
print(g_day * 100 / 1000)

cost_month = 100
month_day = 1/30
kg_cost = 1/100

kg_day = cost_month*month_day*kg_cost
print(f'Kg of U235 per day: {kg_day:.5g}')

### Problem 9
print()
print('Problem 9')
atomdensity_pu = 0.00395e24
atomdensity_na = 0.0234e24
A = 239
xss_na23_f = get_xs("Na23","scattering",E_f)
xsa_na23_f = get_xs("Na23","absorption",E_f)
xss_pu239_f = get_xs("Pu239","scattering",E_f)

Xss = (atomdensity_pu*xss_pu239_f + atomdensity_na*xss_na23_f) * 1e-24
Xsa = (atomdensity_pu*xsa_pu239_f + atomdensity_na*xsa_na23_f) * 1e-24
Xsf = atomdensity_pu*xsa_pu239_f * 1e-24
mu = 2/(3*A)

a = np.pi / (Xss * (1 - mu) * (nu_pu239_th * Xsf - Xsa))**(1/2)
print(f'Side length: {a:.4g} cm')

### Problem 10
print()
print('Problem 10')

## Part a
# Close to example 6.5
R = 50
V = 4/3 * np.pi * R**3
eta = 2.065
amu_u235 = 235.0439231

#h2o moderator
Dm = 0.16
Sigma_am = 0.0197
Ltm = 2.85
tao_m = 27
rho_h2o = 1 #g/cm^3
amu_h2o = 18.01
mass_h2o = rho_h2o * V

# graphite reflector
Dr = 0.84
Ltr = 59
Sigma_ar = 2.4e-4
tao_r = 368
ga = .978


N_w = rho_h2o * (6.022e23) / amu_h2o
N_h1 = 2 * N_w
N_o16 = N_w

xsa_h1_th = get_xs("H1","absorption",E_th)
xsa_o16_th = get_xs("O16","absorption",E_th)
xsa_h2o_th = 2*xsa_h1_th + xsa_o16_th

B = np.pi/R
print(B**2)
Z = (1 + B**2 * (Ltm**2 + tao_m)) / (eta - 1 - B**2 * tao_m)
print(Z)
mf = (Z * xsa_h2o_th * amu_u235) / (ga * xsa_u235_th * amu_h2o) * mass_h2o / 1000
print()
print(xsa_h2o_th)
print(xsa_u235_th)
print(mass_h2o/1000)


print(f'Mass of U235 without Graphite Reflector: {mf:.4g} kg')

## Part b
# Use example 6.7 from the book


RHS = 1 - Dr/Dm * (R/Ltr + 1)

def fun(x):
    y = x/np.tan(x*R) - RHS/R
    return y 

# x = np.linspace(0.01,.12,1000)
# plt.plot(x,fun(x))
# plt.axhline(y=0)
# plt.show()

def bisection (fn, x1, x2, maxError=1.e-6):
    f1,f2 = fn(x1),fn(x2)
    if f1*f2 > 0:
        sys.exit("ERROR: Wrong bounds in Bisection Method\nFunction values at x1 and x2 must have opposite sign")
    error = 1; i = 0	
    while error > maxError:
        x = 0.5*(x1+x2)
        fx = fn(x)
        error = abs((x-x2)/x)
        if f1*fx > 0:
            x1 = x
            f1 = fx
        else:
            x2 = x
            f2 = fx
    return x

B = bisection(fun,.05652,.05656)
Z = (1 + B**2 * Ltm**2) / (eta - 1)

print(B)
print(Z)
rho_f = rho_h2o * amu_u235 * xsa_h2o_th/N_w / (amu_h2o * xsa_u235_th * ga)

mf = (Z * xsa_h2o_th * amu_u235) / (ga * xsa_u235_th * amu_h2o) * mass_h2o / 1000
print(f'Mass of U235 with Graphite Reflector: {mf:.4g} kg')
