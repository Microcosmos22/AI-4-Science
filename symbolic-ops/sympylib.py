import sympy as sp

x = sp.symbols("x", real=True)
hbar, m, omega, E, alpha = sp.symbols("hbar m omega E alpha", positive=True, real=True)
C = sp.symbols("C", real=True)
Phi = sp.Function("Phi")
