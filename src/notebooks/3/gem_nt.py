#--------
# Modules
#--------
## Public modules
import numpy as np
from scipy.special import factorial2

## Private modules
from physconst import pi, hc, muac


#--------------------------------------------------
# Common GEM calculations, norm, and kinetic energy
#--------------------------------------------------
def get_nt(idxmx, nbmx, bmn, rho):
    """
    idxmx: int, size of matrices (2 * nbmx)
    nbmx: int, number of Gaussian basis functions
    bmn, rho: Gaussian range parameters
    
    Return values:
        nu: Gaussian range parameter (1.0 / b**2)
        Nfac: Gaussian normalization factor
        Nij: Norm matrix of size idxmx x idxmx
        Tij: Kinetic-energy matrix of size idxmx x idxmx
    """
    
    if idxmx != 2 * nbmx:
        raise ValueError("The S and D waves require idxmx = 2 * nbmx.")

    # Both channels use the same Gaussian ranges.
    b = bmn * rho**np.arange(nbmx)
    nu = 1.0 / b**2
    ell = np.array([0, 2])
    prefactor = np.sqrt(2.0**(ell + 2) / factorial2(2 * ell + 1, exact=True))
    Nfac = prefactor * ((2.0 * nu[:, None])**(2 * ell + 3) / pi)**0.25

    # Overlap and kinetic energy are diagonal in the channel index.
    nu_i = nu[:, None]
    nu_j = nu[None, :]
    nuij = nu_i + nu_j
    nu_prod = nu_i * nu_j
    beta = 2.0 * np.sqrt(nu_prod) / nuij
    N00 = beta**1.5
    N22 = beta**3.5
    coeff_T = hc**2 / muac * nu_prod / nuij
    T00 = 3.0 * coeff_T * N00
    T22 = 7.0 * coeff_T * N22

    zero = np.zeros_like(N00)
    Nij = np.block([[N00,  zero],
                    [zero, N22]])
    Tij = np.block([[T00,  zero],
                    [zero, T22]])

    # Keep the original ordering: all S-wave entries, then all D-wave entries.
    return np.tile(nu, 2), Nfac.T.ravel(), Nij, Tij
