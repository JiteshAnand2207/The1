
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

rng = np.random.default_rng(seed=42)

# PART A: Uniform Distribution

def uniform_variate(a, b, n):
    u = rng.random(n)
    return a + (b - a) * u

a, b = 5, 15
x_unif = uniform_variate(a, b, 2000)

print(f"Uniform[{a},{b}]")
print("Sample mean:", x_unif.mean())
print("Theoretical mean:", (a+b)/2)
print("Sample variance:", x_unif.var())
print("Theoretical variance:", (b-a)**2/12)

# PART B: Exponential Distribution

def exponential_variate(lam, n):
    u = rng.random(n)
    return -np.log(u) / lam

for lam in [0.5, 1, 2]:
    x = exponential_variate(lam, 2000)

    print(f"\nExponential(lambda={lam})")
    print("Sample mean:", x.mean())
    print("Theoretical mean:", 1/lam)
    print("Sample variance:", x.var())
    print("Theoretical variance:", 1/lam**2)

    plt.figure(figsize=(5, 3.5))
    plt.hist(x, bins=30, density=True,
             alpha=0.6, label="Simulated")

    xs = np.linspace(0, x.max(), 200)
    plt.plot(xs, lam*np.exp(-lam*xs),
             'r-', label="Theoretical PDF")

    plt.title(f"Exponential (lambda={lam})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"exp_lambda_{lam}.png")
    plt.show()

# PART C: Triangular Distribution

def triangular_variate(a, b, c, n):
    u = rng.random(n)
    Fc = (c-a)/(b-a)

    x = np.where(
        u <= Fc,
        a + np.sqrt(u*(b-a)*(c-a)),
        b - np.sqrt((1-u)*(b-a)*(b-c))
    )
    return x

a, b, c = 2, 10, 4
x_tri = triangular_variate(a, b, c, 2000)

theo_mean = (a+b+c)/3
theo_var = (a*a+b*b+c*c-a*b-a*c-b*c)/18

print("\nTriangular Distribution")
print("Sample mean:", x_tri.mean())
print("Theoretical mean:", theo_mean)
print("Sample variance:", x_tri.var())
print("Theoretical variance:", theo_var)

plt.figure(figsize=(5, 3.5))
plt.hist(x_tri, bins=30, density=True,
         alpha=0.6, label="Simulated")

xs = np.linspace(a, b, 200)

pdf = np.where(
    xs < c,
    2*(xs-a)/((b-a)*(c-a)),
    2*(b-xs)/((b-a)*(b-c))
)

plt.plot(xs, pdf, 'r-', label="Theoretical PDF")
plt.title("Triangular Distribution")
plt.legend()
plt.tight_layout()
plt.savefig("triangular.png")
plt.show()

# PART D: Chi-square Test Helper

def chi_square_test(sample, cdf_func, bins,
                    alpha=0.05, m_params=0):
    counts, edges = np.histogram(sample, bins=bins)
    n = len(sample)

    expected = n*np.diff(
        [cdf_func(e) for e in edges]
    )

    chi2_stat = np.sum((counts-expected)**2/expected)
    dof = len(counts)-1-m_params
    chi2_table = stats.chi2.ppf(1-alpha, dof)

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
