# PQM — Posterior Quantile Metric (JAX)

A JAX implementation of the PQM two-sample test. Given samples from two
distributions, PQM tests the null hypothesis that both are drawn from the
same distribution using a Voronoi-tessellated chi-squared statistic.

> [!IMPORTANT]
> This is a heavily LLM-supported JAX adaptation of the original `pqm` package, which you can find on [github](https://github.com/Ciela-Institute/PQM/tree/main). The paper describing the motivation, maths and results can be found on the [arxiv](https://arxiv.org/abs/2402.04355). The original authors are: Pablo Lemos, Sammy Sharief, Nikolay Malkin, Salma Salhi, Connor Stone, Laurence Perreault-Levasseur, Yashar Hezaveh.

Note that the original implementation already uses GPU acceleration via PyTorch. However, installing PyTorch and JAX may be difficult on some machines. Therefore, this may be useful for users that work in a JAX environment and do not want to miss the GPU acceleration.

## Installation

```bash
pip install pqm_jax
```

## Quickstart

```python
import jax
import jax.numpy as jnp
from pqm_jax.pqm import pqm_pvalue, pqm_chi2

key = jax.random.PRNGKey(0)

x = jax.random.normal(key, shape=(1000, 10))
y = jax.random.normal(key, shape=(1000, 10))

# p-value close to 1 → samples are consistent with the same distribution
p = pqm_pvalue(key, x, y, num_refs=100)

# χ² statistic (dof = num_refs - 1)
chi2 = pqm_chi2(key, x, y, num_refs=100)
```

## Key arguments

| Argument | Default | Description |
|---|---|---|
| `num_refs` | `100` | Number of Voronoi reference points |
| `re_tessellation` | `None` | Repeat the test N times and return a list of statistics |
| `permute_tests` | `None` | Run a permutation test with N permutations |
| `z_score_norm` | `False` | Standardise samples before tessellation |
| `gauss_frac` | `0.0` | Fraction of references drawn from a fitted Gaussian |
| `metric` | `'euclidean'` | Distance metric for Voronoi assignment |

Supported metrics: `euclidean`, `cityblock`, `cosine`, `chebyshev`,
`canberra`, `correlation`.

## Re-tessellation

Because reference points are sampled randomly, a single run has high
variance. Running multiple re-tessellations and averaging is strongly
recommended:

```python
key = jax.random.PRNGKey(0)
p_values = pqm_pvalue(key, x, y, num_refs=100, re_tessellation=50)
print(f"mean p-value: {sum(p_values) / len(p_values):.3f}")
```

## Permutation test

To assess whether a result is significant beyond what random tessellation
alone would produce:

```python
key = jax.random.PRNGKey(0)
p_observed, p_permuted = pqm_pvalue(
    key, x, y, num_refs=100, permute_tests=200, re_tessellation=50
)
```

`p_observed` is the mean p-value on the original data; `p_permuted` is a
list of mean p-values on randomly shuffled data. Under the null hypothesis
`p_observed` should be indistinguishable from `p_permuted`.

## Notes

- All randomness is controlled through explicit JAX PRNG keys — pass
  different keys for independent runs.
- The first call for a given `(num_refs, metric)` pair triggers JIT
  compilation; subsequent calls with the same configuration are fast.
- A **small p-value** (e.g. < 0.05) gives evidence **against** the null
  hypothesis, i.e. the two samples likely come from different distributions.
