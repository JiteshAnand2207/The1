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


import numpy as np
from math import sqrt
def lcg(seed, a, c, m, N):
 X = np.empty(N, dtype = np.uint64)
 X[0] = seed % m
 for i in range(1,N):
 X[i] = (a* X[i-1] + c) % m
 return X
def freq_chi_square(R,k=10):
 N = len(R)
 counts, _ = np.histogram(R,bins=k, range=(0.0,1.0))
 expected = N / k
 chi2 = np.sum((counts - expected)**2/expected)
 return chi2, counts, expected
def ks_statistic(R):
 R_sorted = np.sort(R)
 N = len(R_sorted)
 i = np.arange(1,N+1)
 d_plus = np.max(i/N-R_sorted)
 d_minus = np.max(R_sorted - (i-1)/N)
 D = max(d_plus, d_minus)
 return D
def run_test(N, k=10, alpha=0.05):
 m, a, c, seed = 2**31, 1103515245, 12345, 123456789
 X = lcg(seed, a, c, m, N)
 R = X / float(m)
 chi2, counts, expected = freq_chi_square(R,k)
 df = k - 1
 chi2_crit = 16.919
 D = ks_statistic(R)
 D_alpha = 1.36/sqrt(N)
 print(f"\n--- N = {N} ---")
 print("Observed counts:", counts)
 print(f"Chi square = {chi2:.4f}, Critical = {chi2_crit}")
 print("Result:", "Accept" if chi2 <= chi2_crit else "Reject")
 print(f"K-S D = {D:.6f}, D_alpha = {D_alpha:.6f}")
 print("Result:", "Accept" if D <= D_alpha else "Reject")
for N in [100,1000,10000]:
 run_test(N)
