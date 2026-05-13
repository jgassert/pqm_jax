from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from tqdm import tqdm

__all__ = (
    "_mean_std_jax",
    "_get_pairwise_distances",
    "_sample_reference_indices_jax",
    "_compute_counts_jax",
    "_random_permutation",
    "permute_test",
)


# ---------------------------------------------------------------------------
# Statistics helpers
# ---------------------------------------------------------------------------

def _mean_std_jax(
    sample1: jnp.ndarray,
    sample2: jnp.ndarray,
):
    """Compute the mean and sample std of two samples combined, without
    concatenating them (saves memory for large inputs).

    Args:
        sample1: Samples from the first distribution, shape ``(N, *D)``.
        sample2: Samples from the second distribution, shape ``(M, *D)``.

    Returns:
        mean: Combined-sample mean, shape ``(*D,)``.
        std: Combined-sample standard deviation (ddof=1), shape ``(*D,)``.
    """
    n1 = sample1.shape[0]
    n2 = sample2.shape[0]

    mx = jnp.mean(sample1, axis=0)
    my = jnp.mean(sample2, axis=0)

    # Sample std (ddof=1) computed from first principles to stay JAX-native.
    sx = jnp.sqrt(jnp.sum((sample1 - mx) ** 2, axis=0) / (n1 - 1))
    sy = jnp.sqrt(jnp.sum((sample2 - my) ** 2, axis=0) / (n2 - 1))

    m = (n1 * mx + n2 * my) / (n1 + n2)
    s = jnp.sqrt(
        (
            (n1 - 1) * sx ** 2
            + (n2 - 1) * sy ** 2
            + n1 * n2 * (mx - my) ** 2 / (n1 + n2)
        )
        / (n1 + n2 - 1)
    )
    return m, s


# ---------------------------------------------------------------------------
# Distance helpers
# ---------------------------------------------------------------------------

_VALID_METRICS = ("euclidean", "cityblock", "cosine", "chebyshev", "canberra", "correlation")


def _get_pairwise_distances(metric: str):
    """Return a ``vmap``-ed pairwise distance function for the given metric.

    The returned callable accepts two arrays of shape ``(N, D)`` and
    ``(M, D)`` and returns a distance matrix of shape ``(N, M)``. It is
    safe to call inside a ``jax.jit``-compiled function when *metric* is
    treated as a static argument.

    Args:
        metric: Distance metric to use. One of ``'euclidean'``,
            ``'cityblock'``, ``'cosine'``, ``'chebyshev'``, ``'canberra'``,
            ``'correlation'``.

    Returns:
        pairwise_dist: Vmapped distance function with signature
            ``(x: (N, D), y: (M, D)) -> (N, M)``.

    Raises:
        ValueError: If *metric* is not one of the supported strings.
    """
    if metric == "euclidean":
        def _dist(a, b):
            return jnp.sqrt(jnp.sum((a - b) ** 2))

    elif metric == "cityblock":
        def _dist(a, b):
            return jnp.sum(jnp.abs(a - b))

    elif metric == "cosine":
        def _dist(a, b):
            denom = jnp.linalg.norm(a) * jnp.linalg.norm(b)
            # Convention: distance = 1 when either vector is zero.
            return 1.0 - jnp.dot(a, b) / jnp.where(denom == 0.0, 1.0, denom)

    elif metric == "chebyshev":
        def _dist(a, b):
            return jnp.max(jnp.abs(a - b))

    elif metric == "canberra":
        def _dist(a, b):
            num = jnp.abs(a - b)
            denom = jnp.abs(a) + jnp.abs(b)
            # Convention: 0/0 contributes 0 (matches scipy behaviour).
            return jnp.sum(jnp.where(denom == 0.0, 0.0, num / denom))

    elif metric == "correlation":
        def _dist(a, b):
            a_c = a - jnp.mean(a)
            b_c = b - jnp.mean(b)
            denom = jnp.linalg.norm(a_c) * jnp.linalg.norm(b_c)
            # Convention: distance = 1 when either vector is constant.
            return 1.0 - jnp.dot(a_c, b_c) / jnp.where(denom == 0.0, 1.0, denom)

    else:
        raise ValueError(
            f"Unknown metric '{metric}'. Must be one of: {_VALID_METRICS}."
        )

    # vmap over rows of the first array (axis 0) and rows of the second
    # array (axis 0), producing an (N, M) distance matrix.
    return jax.vmap(jax.vmap(_dist, (None, 0)), (0, None))


# ---------------------------------------------------------------------------
# Core JIT-compiled kernel
# ---------------------------------------------------------------------------

@partial(jax.jit, static_argnums=(3, 4))
def _compute_counts_jax(
    x_samples: jnp.ndarray,
    y_samples: jnp.ndarray,
    refs: jnp.ndarray,
    num_refs: int,
    metric: str,
):
    """Assign every sample to its nearest Voronoi reference and return
    per-cell counts for *x_samples* and *y_samples*. JIT-compiled for
    performance.

    ``num_refs`` and ``metric`` are declared static so that (a)
    ``jnp.bincount`` can infer the output length at compile time, and (b)
    the correct distance kernel is selected during tracing. JAX will
    re-compile for each unique ``(num_refs, metric)`` pair but caches the
    result, so the cost is paid once per configuration.

    Note:
        Because ``Nx`` and ``Ny`` are drawn from a multinomial distribution,
        the shapes of the remaining ``x_samples`` / ``y_samples`` vary
        slightly between calls. JAX will re-trace for each unique shape
        combination; after a short warm-up period the compiled versions are
        reused from XLA's cache.

    Args:
        x_samples: Samples from the first distribution, shape ``(N, D)``.
        y_samples: Samples from the second distribution, shape ``(M, D)``.
        refs: Voronoi reference points, shape ``(num_refs, D)``.
        num_refs: Total number of reference points. **Static** — used to fix
            the output shape of ``jnp.bincount`` at compile time.
        metric: Distance metric. **Static** — selects the distance kernel at
            trace time. One of ``'euclidean'``, ``'cityblock'``, ``'cosine'``,
            ``'chebyshev'``, ``'canberra'``, ``'correlation'``.

    Returns:
        counts_x: Per-cell sample counts for *x_samples*, shape
            ``(num_refs,)``.
        counts_y: Per-cell sample counts for *y_samples*, shape
            ``(num_refs,)``.
    """
    pairwise_dist = _get_pairwise_distances(metric)

    distances_x = pairwise_dist(x_samples, refs)  # (N, num_refs)
    distances_y = pairwise_dist(y_samples, refs)  # (M, num_refs)

    idx_x = jnp.argmin(distances_x, axis=1)
    idx_y = jnp.argmin(distances_y, axis=1)

    counts_x = jnp.bincount(idx_x, length=num_refs)
    counts_y = jnp.bincount(idx_y, length=num_refs)

    return counts_x, counts_y


# ---------------------------------------------------------------------------
# Reference-sampling helper
# ---------------------------------------------------------------------------

def _sample_reference_indices_jax(
    key: jax.Array,
    Nx: int,
    Ny: int,
    Ng: int,
    x_samples: jnp.ndarray,
    y_samples: jnp.ndarray,
):
    """Sample reference points from *x_samples*, *y_samples*, and optionally
    a Gaussian whose parameters are estimated from the remaining samples.

    Args:
        key: JAX PRNG key consumed by this call. Split into three sub-keys
            internally (one each for x, y, and Gaussian draws).
        Nx: Number of references drawn from *x_samples*.
        Ny: Number of references drawn from *y_samples*.
        Ng: Number of references drawn from a Gaussian fitted to the
            remaining combined sample. No Gaussian draw occurs when
            ``Ng == 0``.
        x_samples: Samples from the first distribution, shape ``(N, D)``.
        y_samples: Samples from the second distribution, shape ``(M, D)``.

    Returns:
        refs: Reference points, shape ``(Nx + Ny + Ng, D)``.
        x_samples: Remaining x samples with reference rows removed, shape
            ``(N - Nx, D)``.
        y_samples: Remaining y samples with reference rows removed, shape
            ``(M - Ny, D)``.
    """
    key_x, key_y, key_g = jax.random.split(key, 3)

    # Draw from x.
    x_perm = jax.random.permutation(key_x, x_samples.shape[0])
    xrefs = x_samples[x_perm[:Nx]]
    x_samples = x_samples[x_perm[Nx:]]

    # Draw from y.
    y_perm = jax.random.permutation(key_y, y_samples.shape[0])
    yrefs = y_samples[y_perm[:Ny]]
    y_samples = y_samples[y_perm[Ny:]]

    refs = jnp.concatenate([xrefs, yrefs], axis=0)

    # Optional Gaussian references (mean/std estimated from remaining samples).
    if Ng > 0:
        mean, std = _mean_std_jax(x_samples, y_samples)
        gauss_refs = mean + std * jax.random.normal(
            key_g, shape=(Ng,) + x_samples.shape[1:]
        )
        refs = jnp.concatenate([refs, gauss_refs], axis=0)

    return refs, x_samples, y_samples


# ---------------------------------------------------------------------------
# Permutation-test utilities
# ---------------------------------------------------------------------------

def _random_permutation(
    key: jax.Array,
    x: jnp.ndarray,
    y: jnp.ndarray,
):
    """Concatenate *x* and *y*, shuffle uniformly at random, then split back.

    Args:
        key: JAX PRNG key used for the shuffle.
        x: First array, shape ``(N, D)``.
        y: Second array, shape ``(M, D)``.

    Returns:
        x_shuffled: First ``N`` rows of the shuffled combined array, shape
            ``(N, D)``.
        y_shuffled: Remaining ``M`` rows of the shuffled combined array,
            shape ``(M, D)``.
    """
    combined = jnp.concatenate([x, y], axis=0)
    perm = jax.random.permutation(key, combined.shape[0])
    shuffled = combined[perm]
    return shuffled[: x.shape[0]], shuffled[x.shape[0] :]


def permute_test(
    key: jax.Array,
    f: callable,
    x: jnp.ndarray,
    y: jnp.ndarray,
    n_permute: int = 100,
    n_rerun: int = 100,
    measure=np.mean,
):
    """Permutation test for a two-sample statistic.

    Evaluates ``f`` on the original ``(x, y)`` pair (averaged over
    *n_rerun* independent re-tessellations), then repeats for *n_permute*
    random permutations of the combined sample. Under the null hypothesis
    that both samples come from the same distribution, the test statistic
    should be indistinguishable from the permuted values.

    Args:
        key: JAX PRNG key. Consumed and split internally so that every
            sub-run (original evaluation, each permutation, each re-run)
            receives an independent key.
        f: Two-sample statistic to evaluate. Must have the signature
            ``(key: jax.Array, x: jnp.ndarray, y: jnp.ndarray) -> float``.
        x: Samples from the first distribution.
        y: Samples from the second distribution.
        n_permute: Number of permuted datasets to evaluate. Default: ``100``.
        n_rerun: Number of re-tessellations per evaluation, used to reduce
            variance of the aggregated statistic. Default: ``100``.
        measure: Aggregation function applied to the *n_rerun* scalar outputs
            of ``f``. Default: ``np.mean``.

    Returns:
        test_stat: Aggregated statistic on the original ``(x, y)`` data.
        permute_stats: List of length *n_permute* containing the aggregated
            statistic for each permuted dataset.
    """
    # Evaluate on original data.
    key, *run_keys = jax.random.split(key, n_rerun + 1)
    test_stat = measure([f(k, x, y) for k in run_keys])

    # Permutation loop.
    permute_stats = []
    for _ in tqdm(range(n_permute)):
        key, perm_key = jax.random.split(key)
        x, y = _random_permutation(perm_key, x, y)
        key, *run_keys = jax.random.split(key, n_rerun + 1)
        permute_stats.append(measure([f(k, x, y) for k in run_keys]))

    return test_stat, permute_stats