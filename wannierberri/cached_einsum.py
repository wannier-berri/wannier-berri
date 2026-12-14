import numpy as np
import opt_einsum as oe
import logging
logger = logging.getLogger(__name__)


EINSUM_CACHE = {}
NAIVE_COST_THRESHOLD = 1e5   # tune on your machine


def einsum_knlc_klma_knmca(A, B):
    A_c = np.ascontiguousarray(A.transpose(3, 0, 1, 2))
    B_c = np.ascontiguousarray(B.transpose(3, 0, 1, 2))
    return (A_c[:, None] @ B_c[None]).transpose(2, 3, 4, 0, 1)


def einsum_kin_kija_kjm_knma(A, B, C):
    AT = A.swapaxes(1, 2)
    res = np.empty((AT.shape[0], AT.shape[1], C.shape[2], B.shape[3]), dtype=complex)
    for a in range(B.shape[3]):
        res[..., a] = AT @ np.ascontiguousarray(B[..., a]) @ C
    return res


def einsum_kin_kij000_kjm_knma(A, B, C):
    A_c = A.swapaxes(1, 2)

    nk, nb = A.shape[0], A.shape[2]
    res = np.empty((nk, nb, nb) + B.shape[3:], dtype=complex)
    for cart in np.ndindex(B.shape[3:]):
        res[..., *cart] = A_c @ np.ascontiguousarray(B[..., *cart]) @ C
    return res


def einsum_klpa_kpm_kmnb_klnab(A, B, C):
    A = np.ascontiguousarray(A.transpose(3, 0, 1, 2))
    B = np.ascontiguousarray(B)
    C = np.ascontiguousarray(C.transpose(3, 0, 1, 2))
    return (A[:, None] @ B[None] @ C).transpose(2, 3, 4, 0, 1)


def einsum_kl_klpa_kpnb_klnab(E, A, B):
    A = np.ascontiguousarray(A.transpose(3, 0, 1, 2))
    B = np.ascontiguousarray(B.transpose(3, 0, 1, 2))
    return E[:, :, None, None, None] * (A[:, None] @ B[None]).transpose(2, 3, 4, 0, 1)


def einsum_kn_klpa_kpnb_klnab(E, A, B):
    A = np.ascontiguousarray(A.transpose(3, 0, 1, 2))
    B = np.ascontiguousarray(B.transpose(3, 0, 1, 2))
    return E[:, None, :, None, None] * (A[:, None] @ B[None]).transpose(2, 3, 4, 0, 1)  # Optimization of cached_einsum('kn,klpa,kpnb->klnab', E, A, B)


def einsum_mlc_lnc_mnc(A, B):
    return np.asanyarray(A.transpose(2, 0, 1) @ np.ascontiguousarray(B.transpose(2, 0, 1))).transpose(1, 2, 0)


def einsum_mlc_lncd_mncd(A, B):
    return np.asanyarray(A.transpose(2, 0, 1)[:, None] @ np.ascontiguousarray(B.transpose(2, 3, 0, 1))).transpose(2, 3, 0, 1)


def einsum_mlcd_lnc_mncd(A, B):
    return np.asanyarray(np.ascontiguousarray(A.transpose(2, 3, 0, 1)) @ np.ascontiguousarray(B.transpose(2, 0, 1))[:, None]).transpose(2, 3, 0, 1)


def einsum_mpc_pld_lnc_mncd(A, B, C):
    return np.asanyarray(A.transpose(2, 0, 1)[:, None] @ np.ascontiguousarray(B.transpose(2, 0, 1)) @ np.ascontiguousarray(C.transpose(2, 0, 1))[:, None]).transpose(2, 3, 0, 1)


def einsum_klmsd_kmna_klnasd(A, B):
    A_c = np.ascontiguousarray(A.transpose(3, 4, 0, 1, 2))
    B_c = np.ascontiguousarray(B.transpose(3, 0, 1, 2))
    return (A_c[None, :, :] @ B_c[:, None, None]).transpose(3, 4, 5, 0, 1, 2)


def einsum_ji_bjl_blm_mb_bim(A, B, C, D):
    return (A.T @ B @ C) * D.T[:, None, :]


def einsum_ji_bjl_blm_bim(A, B, C):
    return A.T @ B @ C


optimized_einsum_dict = {
    'knlc,klma->knmca': einsum_knlc_klma_knmca,
    'knla,klmc->knmca': lambda A, B: einsum_knlc_klma_knmca(A, B).swapaxes(3, 4),
    'klpa,kpnb->klnab': einsum_knlc_klma_knmca,
    'klpa,kpm,kmnb->klnab': einsum_klpa_kpm_kmnb_klnab,
    'kl,klpa,kpnb->klnab': einsum_kl_klpa_kpnb_klnab,
    'kn,klpa,kpnb->klnab': einsum_kn_klpa_kpnb_klnab,
    'kin,kija,kjm->knma': einsum_kin_kija_kjm_knma,
    'kba,kbc...,kcd->kad...': einsum_kin_kij000_kjm_knma,
    "klms,kmna->klnas": lambda A, B: einsum_knlc_klma_knmca(A, B).swapaxes(3, 4),
    "klmsd,kmna->klnasd": einsum_klmsd_kmna_klnasd,
    'mlc,lnc->mnc': einsum_mlc_lnc_mnc,
    "mlc,lncd->mncd": einsum_mlc_lncd_mncd,
    "mlcd,lnc->mncd": einsum_mlcd_lnc_mncd,
    "mpc,pld,lnc->mncd": einsum_mpc_pld_lnc_mncd,
    'ji,bjl,blm,mb->bim': einsum_ji_bjl_blm_mb_bim,
    'ji,bjl,blm->bim': einsum_ji_bjl_blm_bim,
}


def cached_einsum(subscripts, *operands, optimize='greedy', use_dot=True, **kwargs):
    if use_dot and subscripts in optimized_einsum_dict:
        return optimized_einsum_dict[subscripts](*operands)

    shapes = tuple(op.shape for op in operands)
    key = (subscripts, shapes, optimize)
    fn = EINSUM_CACHE.get(key)
    if fn is None:
        _, info = oe.contract_path(subscripts, *shapes, shapes=True, optimize=optimize)
        if info.naive_cost < NAIVE_COST_THRESHOLD:
            logger.debug("Using np.einsum for %s with shapes %s (naive cost %s)", subscripts, shapes, info.naive_cost)
            fn = lambda *ops, **kw: np.einsum(subscripts, *ops, **kw)
        else:
            logger.debug("Using opt_einsum for %s with shapes %s (naive cost %s)", subscripts, shapes, info.naive_cost)
            fn = oe.contract_expression(subscripts, *shapes, optimize=optimize)
        EINSUM_CACHE[key] = fn
    return fn(*operands, **kwargs)
