# The1


import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
rng = np.random.default_rng(seed=42)
# ---------------------------------------------------------------
# PART A: Uniform[a,b] via Inverse Transform
# ---------------------------------------------------------------
def uniform_variate(a, b, n):
u = rng.random(n)
return a + (b - a) * u
a, b = 5, 15
x_unif = uniform_variate(a, b, 2000)
print(f"Uniform[{a},{b}]: sample mean={x_unif.mean():.4f} (theory {(a+b)/2:.4f}), "
f"sample var={x_unif.var():.4f} (theory {(b-a)**2/12:.4f})")
# ---------------------------------------------------------------
# PART B: Exponential via Inverse Transform
# ---------------------------------------------------------------
def exponential_variate(lam, n):
u = rng.random(n)
return -np.log(u) / lam
for lam in [0.5, 1, 2]:
x = exponential_variate(lam, 2000)
print(f"Exponential(lambda={lam}): sample mean={x.mean():.4f} (theory {1/lam:.4f}), "
f"sample var={x.var():.4f} (theory {1/lam**2:.4f})")
plt.figure(figsize=(5, 3.5))
plt.hist(x, bins=30, density=True, alpha=0.6, label="Simulated")
xs = np.linspace(0, x.max(), 200)
plt.plot(xs, lam * np.exp(-lam * xs), 'r-', label="Theoretical PDF")
plt.title(f"Exponential Variates (lambda={lam})"); plt.legend()
plt.tight_layout(); plt.savefig(f"exp_lambda_{lam}.png", dpi=120); plt.close()

def triangular_variate(a, b, c, n):
u = rng.random(n)
Fc = (c - a) / (b - a)
x = np.where(
u <= Fc,
a + np.sqrt(u * (b - a) * (c - a)),
b - np.sqrt((1 - u) * (b - a) * (b - c))
)
return x
a, b, c = 2, 10, 4
x_tri = triangular_variate(a, b, c, 2000)
theo_mean = (a + b + c) / 3
theo_var = (a**2 + b**2 + c**2 - a*b - a*c - b*c) / 18
print(f"Triangular({a},{b},{c}): sample mean={x_tri.mean():.4f} (theory {theo_mean:.4f}), "
f"sample var={x_tri.var():.4f} (theory {theo_var:.4f})")
plt.figure(figsize=(5, 3.5))
plt.hist(x_tri, bins=30, density=True, alpha=0.6, label="Simulated")
xs = np.linspace(a, b, 200)
pdf = np.where(xs < c, 2*(xs-a)/((b-a)*(c-a)), 2*(b-xs)/((b-a)*(b-c)))
plt.plot(xs, pdf, 'r-', label="Theoretical PDF")
plt.title(f"Triangular Variates ({a},{b},{c})"); plt.legend()
plt.tight_layout(); plt.savefig("triangular.png", dpi=120); plt.close()
# ---------------------------------------------------------------
# Chi-square test helper (binned sample vs. theoretical CDF)
# ---------------------------------------------------------------
def chi_square_test(sample, cdf_func, bins, alpha=0.05, m_params=0):
counts, edges = np.histogram(sample, bins=bins)
n = len(sample)
expected = n * np.diff([cdf_func(e) for e in edges])
chi2_stat = np.sum((counts - expected)**2 / expected)
dof = len(counts) - 1 - m_params
chi2_table = stats.chi2.ppf(1 - alpha, dof)
return chi2_stat, chi2_table, dof
