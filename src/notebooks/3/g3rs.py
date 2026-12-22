#--------
# Modules
#--------
## Public modules
import numpy as np
import matplotlib.pyplot as plt

## Private modules
from physconst import pi
import gem_nt


#-----------------------------
# Parameters of G3RS potential
#-----------------------------
vc = np.array([-5.0, -230.0, 2000.0])
rc = np.array([2.5, 0.942, 0.447])
vt = np.array([-7.5, -67.5, 67.5])
rt = np.array([2.5, 1.2, 0.447])
    

#-----------------------------------
# Radial function of G3RS potential
#-----------------------------------
def g3rs_rad(r, v0, r0):
    r = np.asarray(r)[..., None]
    return np.sum(v0 * np.exp(-(r / r0)**2), axis=-1)


#----------------
# Plot G3RS 3E-1
#----------------
def plt_g3rs(irmx, rmx, dr):
    r_set = np.arange(irmx) * dr
    vpot = np.column_stack((g3rs_rad(r_set, vc, rc), g3rs_rad(r_set, vt, rt)))

    plt.figure(figsize=(16, 4.5))
    plt.subplot(1, 2, 1)
    plt.xlim([0.0, 3.0])
    plt.ylim([-100, 2000])
    plt.axhline(y=0, color="black", linestyle="--", linewidth=1)
    plt.plot(r_set, vpot[:, 0], linewidth=3, label="Central")
    plt.plot(r_set, vpot[:, 1], linewidth=3, label="Tensor")
    plt.title("G3RS 3E-1 potentials")
    plt.xlabel("r (fm)")
    plt.ylabel("$v(r)$ (MeV)")
    plt.tick_params(axis='both', direction='in')
    plt.legend()
    plt.subplots_adjust(wspace=0.3)

    plt.subplot(1, 2, 2)
    plt.xlim([0.0, 3.0])
    plt.ylim([-100, 100])
    plt.axhline(y=0, color="black", linestyle="--", linewidth=1)
    plt.plot(r_set, vpot[:, 0], linewidth=3, label="Central")
    plt.plot(r_set, vpot[:, 1], linewidth=3, label="Tensor")
    plt.title("G3RS 3E-1 potentials")
    plt.xlabel("r (fm)")
    plt.ylabel("$v(r)$ (MeV)")
    plt.tick_params(axis='both', direction='in')
    plt.legend()

    plt.show()


#------------------------
# Matrix elements of G3RS
#------------------------
def me_g3rs(idxmx, nbmx, bmn, rho):
    """
    idxmx: int, size of matrices (2 * nbmx)
    nbmx: int, number of Gaussian basis functions
    bmn, rho: Gaussian range parameters
    
    Return values:
        nu: Gaussian range parameter (1.0 / b**2)
        Nfac: Gaussian normalization factor
        Nij: Norm matrix of size idxmx x idxmx
        Hij: Hamiltonian matrix of size idxmx x idxmx
        V00, V22, V02: S-S, D-D, and S-D interaction blocks (row, column)
    """

    nu, Nfac, Nij, Tij = gem_nt.get_nt(idxmx, nbmx, bmn, rho)
    Nfac0, Nfac2 = np.split(Nfac, 2)
    nu_i = nu[:nbmx, None]
    nu_j = nu[None, :nbmx]
    nuij = nu_i + nu_j

    # Sum over the three Gaussians of each potential for every pair (i, j).
    alpha_c = nuij[:, :, None] + 1.0 / rc**2
    alpha_t = nuij[:, :, None] + 1.0 / rt**2
    wc00 = np.sqrt(pi) * (1 / 4)   * np.sum(vc * alpha_c**(-1.5), axis=-1)
    wc22 = np.sqrt(pi) * (15 / 16) * np.sum(vc * alpha_c**(-3.5), axis=-1)
    wt02 = np.sqrt(pi) * (3 / 8)   * np.sum(vt * alpha_t**(-2.5), axis=-1)
    wt22 = np.sqrt(pi) * (15 / 16) * np.sum(vt * alpha_t**(-3.5), axis=-1)

    V00 = np.outer(Nfac0, Nfac0) * wc00
    V02 = np.sqrt(8.0) * np.outer(Nfac0, Nfac2) * wt02
    V22 = np.outer(Nfac2, Nfac2) * (wc22 - 2.0 * wt22)
    Hij = Tij + np.block([[V00,   V02],
                          [V02.T, V22]])
    return nu, Nfac, Nij, Hij, V00, V22, V02
