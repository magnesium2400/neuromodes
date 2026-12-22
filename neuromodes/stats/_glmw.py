from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Literal

import numpy as np
import scipy.stats as sps
from scipy.sparse import csc_matrix
from scipy.special import ndtri_exp

from neuromodes.stats import dotw, gramw, lstsqw
from neuromodes.validation import _check_n_verts, _process_mass_matrix

if TYPE_CHECKING:
    from numpy.typing import NDArray

AlternativeLiteral = Literal["two-sided", "greater", "less"]

# TODO check performace on unequal variance data (Welch's t-test/ANOVA)

def _glmw(
    design: NDArray, # (n_vertices, n_predictors)
    response: NDArray, # (n_vertices, n_data)
    contrast: NDArray, # (n_contrasts, n_predictors)
    mass: csc_matrix, # (n_vertices, n_vertices)
) -> tuple[NDArray, NDArray, int]:
    # 0. Input validation
    mass = _process_mass_matrix(mass, design.shape[0])
    n_verts = _check_n_verts(design=design, response=response, mass=mass)

    if design.ndim != 2:
        raise ValueError(f"Design matrix must be 2D. Received shape: {design.shape}.")
    if response.ndim != 2:
        raise ValueError(f"Response matrix must be 2D. Received shape: {response.shape}.")
    
    contrast = np.asarray(contrast)
    if contrast.ndim == 0:
        contrast = np.atleast_2d(contrast)
    if contrast.ndim != 2:
        raise ValueError(f"Contrast must be a 2D array or a scalar. Received shape: {contrast.shape}.")
    if contrast.shape[1] != design.shape[1]:
        raise ValueError(
            f"Contrast matrix must have the same number of columns as design matrix. "
            f"Received contrast shape: {contrast.shape}, design shape: {design.shape}."
        )

    # 1. Fit GLM. TODO Should probably return beta 
    beta, ssr, design_rank, _ = lstsqw(design, response, mass) # beta shape: (n_predictors, n_data)

    # handle rank-deficient design matrix by manually computing sum of squared residuals
    if ssr.size == 0:
        ssr = dotw(response - design @ beta, mass)
    
    # 2. Shared Data Metrics
    df = n_verts - design_rank
    if df <= 0:
        raise ValueError("Insufficient degrees of freedom for GLM, as design matrix has full row "
                         "rank.")
    sigma_sq = np.maximum(ssr, 0.0) / df
    
    # 3. Contrast Analysis
    A = gramw(design, mass=mass)                        # Shape: (n_predictors, n_predictors)
    B = np.linalg.lstsq(A, contrast.T, rcond=None)[0]   # Shape: (n_predictors, n_contrasts)

    # Reject inestimable contrasts that are not in the design matrix's column space
    # TODO: consider exposing tols?
    if not np.allclose(contrast.T, A @ B, atol=1e-8, rtol=1e-5):
        raise ValueError("Contrast is not estimable from the design matrix.")

    D = contrast @ beta                                 # Shape: (n_contrasts, n_data)
    V = np.linalg.lstsq(contrast @ B, D, rcond=None)[0] # Shape: (n_contrasts, n_data)

    Q = np.maximum(np.sum(D * V, axis=0), 0.0) / sigma_sq
    
    return Q, D, df  

# TODO P5 consider writing wrapper for ttest_1samp, f_oneway etc.
def _ttestw(
    design: NDArray, 
    response: NDArray, 
    contrast: NDArray, 
    mass: csc_matrix, 
    alternative: AlternativeLiteral = 'two-sided',
    return_pval: bool = True
) -> SimpleNamespace:
    """Weighted t-test for one or two samples."""

    if  np.atleast_2d(contrast).shape[0] != 1:
        raise ValueError(
            f"ttestw requires exactly 1 contrast (1 degree of freedom). "
            f"Received {contrast.shape[0]}. Use ftestw for multi-row contrasts."
        )

    Q, D, df = _glmw(design, response, contrast, mass)
    
    # Recover directional t-statistic: t = sign(D) * sqrt(Q)
    statistic = np.sign(D.flatten()) * np.sqrt(Q)

    if return_pval:
        match alternative:
            case 'two-sided':
                pvalue = 2 * sps.t.sf(np.abs(statistic), df=df)
            case 'greater':
                pvalue = sps.t.sf(statistic, df=df)
            case 'less':
                pvalue = sps.t.cdf(statistic, df=df)
            case _:
                raise ValueError(f"Invalid alternative: {alternative}. Expected 'two-sided', "
                                "'greater', or 'less'.")
    else:
        pvalue = None
       
    # return a SimpleNamespace for compatibility with sps.ttest_*
    # (sps returns a TTestResult object with statistic, pvalue, and df attributes)
    # we don't return a confidence_interval method (?yet)
    # TODO: consider returning a dataclass object for immutability / type safety / consistency with
    # mbm.FitResult / IDE autocompletion
    return SimpleNamespace(
        statistic=statistic, 
        pvalue=pvalue,
        df=df
    )

# TODO add tests for this
def _ztestw(
    design: NDArray, 
    response: NDArray, 
    contrast: NDArray, 
    mass: csc_matrix, 
    alternative: AlternativeLiteral = 'two-sided',
    return_pval: bool = True
) -> SimpleNamespace:
    """Weighted z-test derived from ttestw."""
    res = _ttestw(design, response, contrast, mass, alternative, return_pval)
    
    # Convert t-statistic to Z-score using probability integral transform
    p = sps.t.logsf(np.abs(res.statistic), df=res.df) # log p half
    statistic = np.sign(res.statistic) * -ndtri_exp(p)
    
    return statistic, res.pvalue

def _ftestw(
    design: NDArray, 
    response: NDArray, 
    contrast: NDArray, 
    mass: csc_matrix,
    return_pval: bool = True
) -> tuple[NDArray, NDArray]:
    """Weighted F-test for one-way ANOVA and ANCOVA."""
    Q, _, df = _glmw(design, response, contrast, mass)
    
    # Compute omnibus F-statistic: F = Q / rank(C)
    rank_C = np.linalg.matrix_rank(contrast)
    statistic = Q / rank_C
    pvalue = sps.f.sf(statistic, dfn=rank_C, dfd=df) if return_pval else None
    
    # same return as f_oneway
    return statistic, pvalue