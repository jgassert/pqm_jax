import warnings
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import chi2, chi2_contingency
from tqdm import tqdm

from .utils import (
    _compute_counts_jax,
    _mean_std_jax,
    _sample_reference_indices_jax,
    permute_test,
)

__all__ = ("pqm_chi2", "pqm_pvalue")


def _pqm_test(
    key: jax.Array,
    x_samples: jax.Array,
    y_samples: jax.Array,
    num_refs: int,
    z_score_norm: bool,
    x_frac: float | None,
    gauss_frac: float,
    metric: str = "euclidean",
) -> tuple:
    """Core PQM test. Tessellates the sample space with Voronoi cells defined
    by *num_refs* reference points and returns the result of a chi-squared
    contingency test on the per-cell counts of *x_samples* and *y_samples*.

    Note:
        Reference counts ``(Nx, Ny, Ng)`` are sampled from a multinomial, so
        their exact values vary between calls even for fixed *x_frac* and
        *gauss_frac*. On average ``Nx = x_frac * (1 - gauss_frac) * num_refs``,
        and so on. Using many re-tessellations is strongly recommended.

        The multinomial draw that allocates ``(Nx, Ny, Ng)`` is kept as a plain
        NumPy call because its output drives Python-level control flow (e.g.
        ``if Ng > 0``) and cannot be a traced JAX value.

    Args:
        key: JAX PRNG key. Consumed by reference sampling and (optionally)
            the Gaussian reference draw. Split internally; the caller does
            not need to split before passing.
        x_samples: Samples from the first distribution, shape ``(N, *D)``.
            Converted to a JAX array automatically if needed.
        y_samples: Samples from the second distribution, shape ``(M, *D)``.
            Converted to a JAX array automatically if needed.
        num_refs: Total number of Voronoi reference points.
        z_score_norm: If ``True``, standardise both sample sets using the
            mean and sample std of their union before tessellation.
        x_frac: Fraction of reference points drawn from *x_samples*. The
            remainder (after Gaussian allocation) comes from *y_samples*.
            Defaults to ``N / (N + M)`` when ``None``.
        gauss_frac: Fraction of reference points drawn from a Gaussian fitted
            to the combined sample. Ensures full support when the distribution
            is pathological. Default: ``0.0``.
        metric: Distance metric used for Voronoi assignment. One of
            ``'euclidean'`` (default), ``'cityblock'``, ``'cosine'``,
            ``'chebyshev'``, ``'canberra'``, ``'correlation'``.

    Returns:
        chi2_stat: Chi-squared statistic from
            ``scipy.stats.chi2_contingency``.
        p_value: Corresponding p-value.
        dof: Degrees of freedom (may be less than ``num_refs - 1`` when
            some Voronoi cells are empty; see ``pqm_chi2`` for how this is
            handled in the public API).
        expected: Expected counts array from
            ``scipy.stats.chi2_contingency``.

    Raises:
        ValueError: If ``num_refs`` is too large relative to the total sample
            size, if reference allocation is inconsistent, if there are
            insufficient samples to draw the requested number of references,
            or if only one Voronoi cell ends up populated.
    """
    x_samples = jnp.asarray(x_samples)
    y_samples = jnp.asarray(y_samples)

    nx = x_samples.shape[0]
    ny = y_samples.shape[0]

    # ------------------------------------------------------------------
    # Sanity checks
    # ------------------------------------------------------------------
    if (nx + ny) <= num_refs + 2:
        raise ValueError(
            f"num_refs must be strictly less than the total number of x/y "
            f"samples (ideally much less). Got num_refs={num_refs}, "
            f"nx+ny={nx + ny}."
        )
    if (nx + ny) < 2 * num_refs:
        warnings.warn(
            "The total number of samples is less than twice num_refs. "
            "Results will have high variance and/or be non-discriminating."
        )

    # ------------------------------------------------------------------
    # Optional z-score normalisation
    # ------------------------------------------------------------------
    if z_score_norm:
        mean, std = _mean_std_jax(x_samples, y_samples)
        x_samples = (x_samples - mean) / std
        y_samples = (y_samples - mean) / std

    # ------------------------------------------------------------------
    # Reference-count allocation via multinomial
    # ------------------------------------------------------------------
    if x_frac is None:
        x_frac = nx / (nx + ny)

    Nx, Ny, Ng = np.random.multinomial(
        num_refs,
        [x_frac * (1.0 - gauss_frac), (1.0 - x_frac) * (1.0 - gauss_frac), gauss_frac],
    )

    if Nx + Ny + Ng != num_refs:
        raise ValueError(
            f"Multinomial draw inconsistency: Nx={Nx} + Ny={Ny} + Ng={Ng} "
            f"!= num_refs={num_refs}."
        )
    if Nx >= nx - 2:
        raise ValueError(
            f"Cannot draw {Nx} references from x_samples with only {nx} rows."
        )
    if Ny >= ny - 2:
        raise ValueError(
            f"Cannot draw {Ny} references from y_samples with only {ny} rows."
        )

    # ------------------------------------------------------------------
    # Reference sampling and Voronoi counting
    # ------------------------------------------------------------------
    key, subkey = jax.random.split(key)
    refs, x_samples, y_samples = _sample_reference_indices_jax(
        subkey, Nx, Ny, Ng, x_samples, y_samples
    )

    counts_x, counts_y = _compute_counts_jax(x_samples, y_samples, refs, num_refs, metric)

    # Convert to NumPy for SciPy compatibility.
    counts_x = np.asarray(counts_x)
    counts_y = np.asarray(counts_y)

    # ------------------------------------------------------------------
    # Remove empty Voronoi cells (required by chi2_contingency)
    # ------------------------------------------------------------------
    filled = (counts_x > 0) | (counts_y > 0)
    counts_x = counts_x[filled]
    counts_y = counts_y[filled]

    n_filled = filled.sum()

    if n_filled == 1:
        raise ValueError(
            "Only one Voronoi cell contains samples; chi² cannot be computed. "
            "This typically indicates too few samples or a pathological "
            "distribution. Consider increasing nx and ny."
        )
    if n_filled < (num_refs // 2):
        warnings.warn(
            f"Only {n_filled} of {num_refs} Voronoi cells are occupied. "
            "Results may be unreliable. Consider increasing nx and ny."
        )

    contingency_table = np.stack([counts_x, counts_y])
    return chi2_contingency(contingency_table, correction=False)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def pqm_pvalue(
    key: jax.Array,
    x_samples: jax.Array,
    y_samples: jax.Array,
    num_refs: int = 100,
    re_tessellation: int | None = None,
    permute_tests: int | None = None,
    z_score_norm: bool = False,
    x_frac: float | None = None,
    gauss_frac: float = 0.0,
    metric: str = "euclidean",
):
    """PQM test — return the p-value under ``H₀: x_samples ~ y_samples``.

    Note:
        When using *x_frac* and *gauss_frac* the exact reference counts are
        multinomially distributed around the requested fractions. Many
        re-tessellations are recommended to reduce variance.

    Args:
        key: JAX PRNG key. For reproducible results pass a fixed key, e.g.
            ``jax.random.PRNGKey(0)``. For re-tessellated or permutation runs
            the key is split internally so every sub-run is independent.
        x_samples: Samples from the first distribution, shape ``(N, *D)``.
        y_samples: Samples from the second distribution, shape ``(M, *D)``.
        num_refs: Number of Voronoi reference points. Default: ``100``.
        re_tessellation: If given, the test is repeated this many times
            (each with a fresh key split from *key*) and a list of p-values
            is returned instead of a scalar.
        permute_tests: If given, perform a permutation test with this many
            permutations and return ``(test_stat, permute_stats)``. The
            *re_tessellation* argument (defaulting to ``100`` when ``None``)
            controls the number of re-tessellations used to average each
            statistic.
        z_score_norm: If ``True``, standardise samples before tessellation.
            Default: ``False``.
        x_frac: Fraction of references from *x_samples*. Defaults to
            ``N / (N + M)`` when ``None``.
        gauss_frac: Fraction of references from a fitted Gaussian.
            Default: ``0.0``.
        metric: Voronoi distance metric. One of ``'euclidean'`` (default),
            ``'cityblock'``, ``'cosine'``, ``'chebyshev'``, ``'canberra'``,
            ``'correlation'``.

    Returns:
        p_value: p-value of the chi-squared test (float). Returns a list of
            floats when *re_tessellation* is set, or a
            ``(float, list[float])`` tuple when *permute_tests* is set.
    """
    if permute_tests is not None:
        return permute_test(
            key,
            partial(
                pqm_pvalue,
                num_refs=num_refs,
                z_score_norm=z_score_norm,
                x_frac=x_frac,
                gauss_frac=gauss_frac,
                metric=metric,
            ),
            x_samples,
            y_samples,
            n_permute=permute_tests,
            n_rerun=re_tessellation if re_tessellation is not None else 100,
        )

    if re_tessellation is not None:
        keys = jax.random.split(key, re_tessellation)
        return [
            pqm_pvalue(
                k,
                x_samples,
                y_samples,
                num_refs=num_refs,
                z_score_norm=z_score_norm,
                x_frac=x_frac,
                gauss_frac=gauss_frac,
                metric=metric,
            )
            for k in tqdm(keys)
        ]

    _, p_value, _, _ = _pqm_test(
        key, x_samples, y_samples, num_refs, z_score_norm, x_frac, gauss_frac, metric
    )
    return float(p_value)


def pqm_chi2(
    key: jax.Array,
    x_samples: jax.Array,
    y_samples: jax.Array,
    num_refs: int = 100,
    re_tessellation: int | None = None,
    permute_tests: int | None = None,
    z_score_norm: bool = False,
    x_frac: float | None = None,
    gauss_frac: float = 0.0,
    metric: str = "euclidean",
):
    """PQM test — return the χ² statistic with ``dof = num_refs - 1``.

    Note:
        Empty Voronoi cells change the effective degrees of freedom of the
        contingency table returned by ``scipy.stats.chi2_contingency``. To
        keep the returned statistic always comparable at ``dof = num_refs - 1``
        the raw χ² is not returned directly; instead the p-value is first
        extracted and then inverted through the ``num_refs - 1`` chi-squared
        CDF. Users therefore never need to worry about varying dof.

        When using *x_frac* and *gauss_frac* the exact reference counts are
        multinomially distributed around the requested fractions. Many
        re-tessellations are recommended to reduce variance.

    Args:
        key: JAX PRNG key. For reproducible results pass a fixed key, e.g.
            ``jax.random.PRNGKey(0)``.
        x_samples: Samples from the first distribution, shape ``(N, *D)``.
        y_samples: Samples from the second distribution, shape ``(M, *D)``.
        num_refs: Number of Voronoi reference points. Default: ``100``.
        re_tessellation: If given, the test is repeated this many times and a
            list of χ² values is returned instead of a scalar.
        permute_tests: If given, perform a permutation test with this many
            permutations and return ``(test_stat, permute_stats)``.
        z_score_norm: If ``True``, standardise samples before tessellation.
            Default: ``False``.
        x_frac: Fraction of references from *x_samples*. Defaults to
            ``N / (N + M)`` when ``None``.
        gauss_frac: Fraction of references from a fitted Gaussian.
            Default: ``0.0``.
        metric: Voronoi distance metric. One of ``'euclidean'`` (default),
            ``'cityblock'``, ``'cosine'``, ``'chebyshev'``, ``'canberra'``,
            ``'correlation'``.

    Returns:
        chi2_stat: χ² statistic referenced to ``dof = num_refs - 1``
            (float). Returns a list of floats when *re_tessellation* is set,
            or a ``(float, list[float])`` tuple when *permute_tests* is set.
    """
    if permute_tests is not None:
        return permute_test(
            key,
            partial(
                pqm_chi2,
                num_refs=num_refs,
                z_score_norm=z_score_norm,
                x_frac=x_frac,
                gauss_frac=gauss_frac,
                metric=metric,
            ),
            x_samples,
            y_samples,
            n_permute=permute_tests,
            n_rerun=re_tessellation if re_tessellation is not None else 100,
        )

    if re_tessellation is not None:
        keys = jax.random.split(key, re_tessellation)
        return [
            pqm_chi2(
                k,
                x_samples,
                y_samples,
                num_refs=num_refs,
                z_score_norm=z_score_norm,
                x_frac=x_frac,
                gauss_frac=gauss_frac,
                metric=metric,
            )
            for k in tqdm(keys)
        ]

    _, p_value, _, _ = _pqm_test(
        key, x_samples, y_samples, num_refs, z_score_norm, x_frac, gauss_frac, metric
    )

    # Re-express under the canonical dof = num_refs - 1 (see Note above).
    chi2_stat = chi2.isf(p_value, num_refs - 1)
    return float(chi2_stat)