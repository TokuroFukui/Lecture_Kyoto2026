#--------
# Modules
#--------
## Public modules
import numpy as np
import math
from scipy.integrate import quad_vec
from scipy.special import gamma, hyp1f1

## Private modules
from physconst import pi, hc, m_av
import gem_nt


#---------------------
# Get meson parameters
#---------------------
def get_mesoninfo(meson, meson_bundle):
    """
    Args:
        meson: string, a character from "pesrod"
    
    Returns:
        mass: float, meson mass
        gsq: float, coupling constant
        Lam: float, cutoff momentum
    """
    
    meson_param = meson_bundle["meson_param"]
    mass = meson_param[meson][0]
    gsq  = meson_param[meson][1]
    Lam  = meson_param[meson][2]
    
    return mass, gsq, Lam


#-----------------------------------------
# Radial distribution of pseudosclar meson
#-----------------------------------------
# def obep_rad_ps(meson, irmx, dr):
#     """
#     Args:
#         meson: string, a character from "pesrod"
#         irmx: int, number of radial points
#         dr: float, grid spacing
    
#     Returns:
#         vC: dictionary, central potential
#         vT: dictionary, tensor potential
#     """
    
#     vC = {}; vT = {}
#     mass, Lamm, Lamp = get_mesoninfo(meson)
#     Yk = lambda m, r: np.exp(-m * r) / (m * r)
#     fC = lambda m, r: hc * meson_param[meson][1] / 12.0 * m * (m / m_av)**2 * Yk(m, r)
#     fT = lambda m, r: hc * meson_param[meson][1] / 12.0 * m * (mass / m_av)**2 * Yk(m, r) * (1.0 + 3.0 / (m * r) + 3.0 / (m * r)**2)
#     for ir in range(irmx):
#         r = ir * dr + 1e-10
#         vC[(meson, 0, ir)] = fC(mass, r); vT[(meson, 0, ir)] = fT(mass, r)
#         vC[(meson, 1, ir)] = fC(Lamm, r); vT[(meson, 1, ir)] = fT(Lamm, r)
#         vC[(meson, 2, ir)] = fC(Lamp, r); vT[(meson, 2, ir)] = fT(Lamp, r)
    
#     return vC, vT


#----------
# Plot OBEP
#----------
# def plt_obep(irmx, rmx, dr):
#     """
#     Args:
#         irmx: int, number of radial points
#         rmx: float, maximum r
#         dr: float, grid spacing
#     """
    
#     for meson in meson_list:
#         if meson in ("p", "e"): # Pseudoscalar meson
#             vpsC, vpsT = obep_rad_ps(meson, irmx, dr)

#         # elif meson in ("s", "d"): # Scalar meson
        
#         # elif meson in ("r", "o"): # Vector meson
    
#     r_set = np.linspace(dr, rmx, irmx-1)
#     ffm, ffp = ff("p")
#     v_pC = [vpsC[("p", 0, i)] - ffm * vpsC[("p", 2, i)] + ffp * vpsC[("p", 1, i)] for i in range(1, irmx)]
#     v_pC0 = [vpsC[("p", 0, i)] for i in range(1, irmx)]
#     v_pCreg = [-ffm * vpsC[("p", 2, i)] + ffp * vpsC[("p", 1, i)] for i in range(1, irmx)]
#     v_pT = [vpsT[("p", 0, i)] - ffm * vpsT[("p", 2, i)] + ffp * vpsT[("p", 1, i)] for i in range(1, irmx)]
#     v_pT0 = [vpsT[("p", 0, i)] for i in range(1, irmx)]
#     v_pTreg = [-ffm * vpsT[("p", 2, i)] + ffp * vpsT[("p", 1, i)] for i in range(1, irmx)]
#     plt.figure(figsize=(16, 4.5))
#     plt.subplot(1, 2, 1)
#     plt.xlim([0.0, 2.0])
#     # plt.ylim([-100, 5])
#     # plt.ylim([,])
#     plt.axhline(y=0, color="black", linestyle="--", linewidth=1)
#     # plt.plot(r_set, vpsC_mass, linewidth=3, label="$V_{\mathrm{ps}}^{(\mathrm{C})}(m_\pi, r)$")
#     # plt.plot(r_set, vpsC_Lamm, linewidth=1, label="$V_{\mathrm{ps}}^{(\mathrm{C})}(\Lambda_{\pi-}, r)$")
#     # plt.plot(r_set, vpsC_Lamp, linewidth=1, label="$V_{\mathrm{ps}}^{(\mathrm{C})}(\Lambda_{\pi+}, r)$")
#     # plt.plot(r_set, vpsT_mass, linewidth=3, label="$V_{\mathrm{ps}}^{(\mathrm{T})}(m_\pi, r)$")
#     # plt.plot(r_set, vpsT_Lamm, linewidth=1, label="$V_{\mathrm{ps}}^{(\mathrm{T})}(\Lambda_{\pi-}, r)$")
#     # plt.plot(r_set, vpsT_Lamp, linewidth=1, label="$V_{\mathrm{ps}}^{(\mathrm{T})}(\Lambda_{\pi+}, r)$")
#     plt.plot(r_set, v_pC, linewidth=3, label="$V_{\mathrm{ps}}^{(\mathrm{C})}(r)$")
#     plt.plot(r_set, v_pC0, linewidth=3, label="$V_{\mathrm{ps}}^{(\mathrm{C})}(m_\pi, r)$")
#     plt.plot(r_set, v_pCreg, linewidth=3, label="$V_{\mathrm{ps}}^{(\mathrm{C;reg})}(r)$")
#     plt.title("OBEP")
#     plt.xlabel("r (fm)")
#     plt.ylabel("$v(r)$ (MeV)")
#     plt.tick_params(axis='both', direction='in')
#     plt.legend()
#     plt.subplots_adjust(wspace=0.3)

#     plt.subplot(1, 2, 2)
#     plt.xlim([0.0, 2.0])
#     # plt.ylim([-100, 100])
#     plt.axhline(y=0, color="black", linestyle="--", linewidth=1)
#     plt.plot(r_set, v_pT, linewidth=3, label="$V_{\mathrm{ps}}^{(\mathrm{T})}(r)$")
#     plt.plot(r_set, v_pT0, linewidth=3, label="$V_{\mathrm{ps}}^{(\mathrm{T})}(m_\pi, r)$")
#     plt.plot(r_set, v_pTreg, linewidth=3, label="$V_{\mathrm{ps}}^{(\mathrm{T;reg})}(r)$")
#     plt.title("OBEP")
#     plt.xlabel("r (fm)")
#     plt.ylabel("$v(r)$ (MeV)")
#     plt.tick_params(axis='both', direction='in')
#     plt.legend()

#     plt.show()


#-----------------------------
# Radial integration G_ij^(n)
# using numerical integration
#-----------------------------
def g_ninteg(m, nu, n):
    """Integrate G_n(m) for a scalar or a matrix of Gaussian exponents nu."""
    if n < 0:
        raise ValueError("An individual Yukawa moment requires n >= 0")

    # Choose r = scale*x so nu*r² + m*r = 1 at x=1. A fixed
    # absolute tolerance in fm^(n+1) loses precision for short Gaussians.
    scale = 2.0 / (m + np.hypot(m, 2.0 * np.sqrt(nu)))
    linear = m * scale
    quadratic = nu * scale**2
    # The integrand contains all basis pairs at the same quadrature point.
    def integrand(x):
        return x**n * np.exp(-x * (linear + quadratic * x))

    value, _ = quad_vec(integrand, 0.0, np.inf, epsabs=0.0, epsrel=1e-12, norm="max")
    return scale**(n + 1) * value


def gg1(mass, Lam, n, nu):
    return g_ninteg(mass, nu, n) - g_ninteg(Lam, nu, n)


def gg2(mass, Lam, n, nu):
    return mass * g_ninteg(mass, nu, n) - Lam * g_ninteg(Lam, nu, n)


class _RegulatedYukawa:
    """Gaussian moments of the coordinate-space operators in Machleidt A.20–A.28."""

    def __init__(self, mass, cutoff, nuij, split_cutoff):
        self.mass = mass
        self.cutoff = cutoff
        self.nuij = nuij
        self.split_cutoff = split_cutoff

    def moment(self, n, mass_power=0):
        """Regulate f(x) = x^mass_power * G_n(x), including its numerator."""
        m, cutoff, nu = self.mass, self.cutoff, self.nuij
        p = mass_power
        physical = m**p * g_ninteg(m, nu, n)
        if self.split_cutoff:
            # Eq. A.28: the same replacement applies to the whole potential.
            plus, minus = cutoff + 10.0 / hc, cutoff - 10.0 / hc
            denom = plus**2 - minus**2
            return (physical
                    + (minus**2 - m**2) / denom * plus**p * g_ninteg(plus, nu, n)
                    - (plus**2 - m**2) / denom * minus**p * g_ninteg(minus, nu, n))

        # Exact dipole form factor: f(m) - f(cutoff) + (cutoff²-m²) df/d(cutoff²).
        g = g_ninteg(cutoff, nu, n)
        derivative = p * cutoff**(p - 1) * g - cutoff**p * g_ninteg(cutoff, nu, n + 1)
        return physical - cutoff**p * g + (cutoff**2 - m**2) / (2 * cutoff) * derivative

    def mass_squared_yukawa(self, n, include_contact):
        """Central terms in Eqs. (4.13), (4.18), (4.24) and (4.25)."""
        # The approximation with two nearby cutoffs uses Eq. (4.53) directly.
        if include_contact and self.split_cutoff:
            return self.moment(n, 2)

        m, Lam = self.mass, self.cutoff
        J = self.moment(n)
        K_no_contact = 0.0  ### Exercise! See Eq. (B.131)
        if not include_contact:
            return K_no_contact

        # Add the finite-range contact term for the exact dipole form factor.
        G_next = g_ninteg(Lam, self.nuij, n + 1)
        delta_K = 0.0  ### Exercise! Use m, Lam and G_next. See Eq. (B.131).
        return K_no_contact + delta_K

    def velocity(self, l, nuj, nui=None):
        """Matrix element of {laplacian,U}, with one Laplacian on each Gaussian."""
        if nui is None:
            nui = self.nuij - nuj
        n = 2 * l + 1
        return (-2 * (2 * l + 3) * self.nuij * self.moment(n)
                + 4 * (nui**2 + nuj**2) * self.moment(n + 2))

    def spin_orbit(self, l):
        """Radial and angular factors of -m Z_1 L.S / 2 for J=S=1."""
        if l == 0:
            return 0.0
        radial = self.moment(2 * l - 1) + self.moment(2 * l, 1)
        return l * (l + 1) / (4 * m_av**2) * radial

    def tensor(self, li, lj):
        """Matrix element of the pseudoscalar tensor, including S_12 / 12."""
        if li == lj == 0:
            return 0.0
        lij = li + lj
        angular = -2.0 if li == lj else 2.0 * np.sqrt(2.0)
        radial = (3 * self.moment(lij - 1) + 3 * self.moment(lij, 1)
                  + self.moment(lij + 1, 2))
        return angular * radial / (12 * m_av**2)


def me_ps(mass, Lam, li, lj, nuij, *, include_contact=True, split_cutoff=False):
    """Pseudoscalar central and tensor matrix elements, without couplings."""
    yukawa = _RegulatedYukawa(mass, Lam, nuij, split_cutoff)
    central = 0.0
    if li == lj:
        central = yukawa.mass_squared_yukawa(2 * li + 1, include_contact) / (12 * m_av**2)
    return central, yukawa.tensor(li, lj)


def me_s(mass, Lam, l, nuij, nuj, *, nui=None, include_contact=True, split_cutoff=False):
    """Scalar central and spin-orbit matrix elements for equal l."""
    yukawa = _RegulatedYukawa(mass, Lam, nuij, split_cutoff)
    n = 2 * l + 1
    central = -yukawa.moment(n) + (yukawa.mass_squared_yukawa(n, include_contact)
                                   - yukawa.velocity(l, nuj, nui)) / (4 * m_av**2)
    return central, yukawa.spin_orbit(l)


def me_v(meson, mass, Lam, li, lj, nuij, nuj, meson_bundle, *, nui=None):
    """Vector central, spin-orbit and tensor matrix elements in the triplet."""
    kappa = meson_bundle["meson_param2"][meson][0]  # f_v/g_v
    yukawa = _RegulatedYukawa(mass, Lam, nuij, meson_bundle.get("split_cutoff", False))
    central = spin_orbit = 0.0
    if li == lj:
        n = 2 * li + 1
        mass_term = yukawa.mass_squared_yukawa(n, meson_bundle.get("include_contact", True))
        coeff = 2.0 / 3.0 + 5.0 * kappa / 6.0 + kappa**2 / 6.0
        central = (yukawa.moment(n) + coeff / m_av**2 * mass_term
                   - 3.0 / (4 * m_av**2) * yukawa.velocity(li, nuj, nui))
        spin_orbit = (3 + 4 * kappa) * yukawa.spin_orbit(li)
    tensor = -(1 + kappa)**2 * yukawa.tensor(li, lj)
    return central, spin_orbit, tensor


#------------------------
# Isospin matrix elements
#------------------------
def tautau(meson):
    """
    Args:
        meson: string, a character from "pesrod"
    """
    
    if meson in ("p", "d", "r"): # Isovector
        me = -3.0
    elif meson in ("e", "s", "o"): # Isoscalar
        me = 1.0
    else:
        me = 0.0
    
    return me


#------------------------------
# Matrix elements of each meson
#------------------------------
def me_pssv(meson, li, lj, nui, nuj, meson_bundle):
    """
    Args:
        meson: string, a character from "pesrod"
        li, lj: int, orbital angular momenta
        nui, nuj: scalar or broadcastable arrays of Gaussian exponents
    
    Returns:
        fac: float, factor for matrix elements
        wC, wSO, wT: matrix elements for central, spin-orbit, tensor forces
    """

    mass, gsq, Lam = get_mesoninfo(meson, meson_bundle)
    fac = gsq * tautau(meson)
    nuij = nui + nuj
        
    if meson in ("p", "e"): # Pseudoscalar meson
        wC, wT = me_ps(mass, Lam, li, lj, nuij,
                       include_contact=meson_bundle.get("include_contact", True),
                       split_cutoff=meson_bundle.get("split_cutoff", False))
        wSO = 0.0

    elif meson in ("s", "d"): # Scalar meson
        if li == lj:
            wC, wSO = me_s(mass, Lam, li, nuij, nuj, nui=nui,
                           include_contact=meson_bundle.get("include_contact", True),
                           split_cutoff=meson_bundle.get("split_cutoff", False))
        else:
            wC = wSO = 0.0
        wT = 0.0
        
    elif meson in ("r", "o"): # Vector meson
        wC, wSO, wT = me_v(meson, mass, Lam, li, lj, nuij, nuj, meson_bundle, nui=nui)
        
    else:
        raise ValueError(f"Unknown meson: {meson}")

    return fac, wC, wSO, wT


#------------------------
# Matrix elements of OBEP
#------------------------
def me_obep(idxmx, nbmx, bmn, rho, meson_bundle):
    """
    Args:
        idxmx: int, size of matrices (2 * nbmx)
        nbmx: int, number of Gaussian basis functions
        bmn, rho: float, Gaussian range parameters
        meson_bundle: mesons, couplings, cutoffs and two independent settings:
            include_contact: False removes the bare delta function first.
            split_cutoff: True approximates the dipole form factor using two nearby cutoffs.
    
    Return values:
        nu: array of Gaussian range parameters
        Nfac: array of normalization factors
        Nij: array of norm matrix elements
        Hij: array of Hamiltonian matrix elements
        V00, V22, V02: potential blocks (V02 has S rows and D columns)
    """

    meson_list = meson_bundle["meson_list"]
    include_contact = meson_bundle.get("include_contact", True)
    split_cutoff = meson_bundle.get("split_cutoff", False)
    if not isinstance(include_contact, (bool, np.bool_)):
        raise TypeError("include_contact must be True or False.")
    if not isinstance(split_cutoff, (bool, np.bool_)):
        raise TypeError("split_cutoff must be True or False.")
    print("Mesons included:", meson_list)
    print("Contact term:", "retained (Bonn)" if include_contact else "removed (Yamaguchi)")
    print("Dipole form factor:", "approximate (Eq. 4.52)" if split_cutoff else "exact")

    nu, Nfac, Nij, Tij = gem_nt.get_nt(idxmx, nbmx, bmn, rho)
    Nfac0, Nfac2 = np.split(Nfac, 2)
    nu_i = nu[:nbmx, None]
    nu_j = nu[None, :nbmx]

    def channel(li, lj):
        # Each meson has its own operators. Evaluate all (i, j) pairs at once.
        total = np.zeros((nbmx, nbmx))
        for meson in meson_list:
            fac, central, spin_orbit, tensor = me_pssv(
                meson, li, lj, nu_i, nu_j, meson_bundle)
            total += fac * (central + spin_orbit + tensor)
        return hc * total

    V00 = np.outer(Nfac0, Nfac0) * channel(0, 0)
    V02 = np.outer(Nfac0, Nfac2) * channel(0, 2)
    V22 = np.outer(Nfac2, Nfac2) * channel(2, 2)
    Hij = Tij + np.block([[V00,   V02],
                          [V02.T, V22]])
    return nu, Nfac, Nij, Hij, V00, V22, V02


#+-*/+-*/+-*/+-*/+-*/+-*/+-*/+-*/+-*/
#+-*/+-*/ Obsolete functions +-*/+-*/  
#+-*/+-*/+-*/+-*/+-*/+-*/+-*/+-*/+-*/
# Historical examples for Appendix E: the analytic sums below suffer from
# cancellation at large m/sqrt(nu). The Hamiltonian uses g_ninteg instead.
#--------------------------
# Kahan summation algorithm
#--------------------------
def kahan_sum(value, total, c):
    """
    Kahan summation algorithm

    Args:
        value: float, value to be added
        total: float, current sum
        c: float, compensation for lost bits
    
    Returns
        total: float, updated sum
        c: float, updated compensation
    """

    if abs(value) <= abs(total):
        tmp_sum = total + (value + c)
        c = (value + c) - (tmp_sum - total)
    else:
        tmp_sum = (total + c) + value
        c = (total + c) - (tmp_sum - value)
    total = tmp_sum

    return total, c


#-----------------
# Integration I_k
#-----------------
def ei_integ(nuij, gamma, k, xasy):
    """
    Args:
        nuij: float, Gaussian range parameter
        gamma: float, gamma = 0.5 * m / nuij
        k: int, power index
        xasy: float, assumed value for asymptotic expansion
    """
    
    x = np.sqrt(nuij) * gamma
    if x < xasy:
        gerfc = np.exp(x**2) * math.erfc(x)
    else:
        gerfc = (1.0 / x - 0.5 / x**3 + 0.75 / x**5 - 1.875 / x**7) / np.sqrt(pi) # Ignore O(x^{-9}) terms
        
    ei_k = 0.0
    if k == 0:
        ei_k = 0.5 * np.sqrt(pi / nuij) * gerfc

    elif k == 1:
        ei_k = 0.5 / nuij

    elif k == 2:
        ei_k = 0.25 * np.sqrt(pi / nuij**3) * gerfc \
            + 0.5 * gamma / nuij

    elif k == 3:
        ei_k = 0.5 * (x**2 + 1.0) / nuij**2

    elif k == 4:
        ei_k = 0.375 * np.sqrt(pi / nuij**5) * gerfc \
            + 0.25 * gamma * (2.0 * x**2 + 3.0) / nuij**2

    elif k == 5:
        ei_k = 0.5 * (x**2 * (x**2 + 2.0) + 2.0) / nuij**3

    elif k == 6:
        ei_k = 0.9375 * np.sqrt(pi / nuij**7) * gerfc \
            + 0.125 * gamma * (2.0 * x**2 * (2.0 * x**2 + 5.0) + 15.0) / nuij**3

    elif k == 7:
        ei_k = 0.5 * (x**2 * (x**2 * (x**2 + 3.0) + 6.0) + 6.0) / nuij**4
            
    return ei_k


#-----------------------------
# Radial integration G_ij^(n)
# using analytic formula
#-----------------------------
def g_integ(m, nuij, n):
    """

    .. math::

        \\int_0^\\infty dr\\, r^n e^{-nuij\\, r - m\\, r}
        
    Args:
        m: float, meson mass or cutoff momentum
        nuij: float, Gaussian range parameter
        n: int, power of r
    
    Returns:
        gijn1, gijn2, gijn3: float, radial integral
    """
    
    ## Normal summation
    gijn1 = 0.0; gijn2 = 0.0; gijn3 = 0.0
    if n > 0:       
        gamma = 0.5 * m / nuij
        xasy = 10.0 # Assumed for asymptotic expansion of erfc(x): exp(10**2) \sim 10^{43}
        gijn1 = 0.0
        for k in range(n + 1):
            gijn1 += math.comb(n, k) * (-gamma)**(n - k) * ei_integ(nuij, gamma, k, xasy)

        ## Kahan summation algorithm
        gijn2 = 0.0
        c = 0.0
        for k in range(n + 1):
            value_add = math.comb(n, k) * (-gamma)**(n - k) * ei_integ(nuij, gamma, k, xasy)
            gijn2, c = kahan_sum(value_add, gijn2, c)

        ## math.fsum
        value_list = np.array([
            math.comb(n, k) * (-gamma)**(n - k) * ei_integ(nuij, gamma, k, xasy)
            for k in range(n + 1)
        ])
        gijn3 = math.fsum(value_list)
        
        return gijn1, gijn2, gijn3

    
#-----------------------------
# Radial integration G_ij^(n)
# using special functions
#-----------------------------
def g_integ_sp(m, nuij, n):
    """

    .. math::

        \\int_0^\\infty dr\\, r^n e^{-nuij\\, r - m\\, r}

    Args:
        m: float, meson mass or cutoff momentum
        nuij: float, Gaussian range parameter
        n: int, power of r
    """
    
    gijn = 0.0
    if n > 0:
        fac1 = np.sqrt(pi) / gamma(n / 2 + 1)
        fac2 = np.sqrt(2.0 * pi) * m / (np.sqrt(2.0 * nuij) * gamma((n + 1) / 2))
        chfs = fac1 * hyp1f1((n + 1) / 2, 0.5, 0.25 * m**2 / nuij) \
             - fac2 * hyp1f1(n / 2 + 1, 1.5, 0.25 * m**2 / nuij)
        gijn = 1.0 / np.sqrt((4.0 * nuij))**(n+1) * gamma(n + 1) * chfs

    return gijn
