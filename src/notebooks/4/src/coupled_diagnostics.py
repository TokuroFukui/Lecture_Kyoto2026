"""Independent on-shell checks of the Gaussian NLO S-D model.

The three-form-factor solve is algebraically equivalent to the formulas
below. They expose the constraint linking D scattering to S-D mixing,
and remove the discrete off-shell C2 ambiguity during optimization audits.
The physical scattering solver remains partial_waves.NLOPartialWaveSolver.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares, differential_evolution

from partial_waves import _loop_moments, S_FACTOR, stapp_smatrix
from physconst import muac, hc
from effective_range import threshold_moments
from regulators import make_regulator


def gaussian_constants(cutoff):
    if not np.isfinite(cutoff) or cutoff <= 0:
        raise ValueError('cutoff must be finite and positive')
    a = 2.0 / float(cutoff)**2
    prefactor = 2 * muac / hc**2
    a0 = prefactor * np.sqrt(np.pi) / (4 * a**1.5)
    a1 = prefactor * 3 * np.sqrt(np.pi) / (8 * a**2.5)
    scale0 = prefactor * np.sqrt(np.pi) / (2 * np.sqrt(a))
    return a0, a1, scale0


class RegulatedSDModel:
    """Prepared equivalent on-shell model at fixed cutoff and momenta.

    Coordinates are (alpha*|I0(0)|, q=1/|1+C2*A0|, gamma*A0),
    where alpha=(C0-(C2^2+Csd^2)*A1)/(1+C2*A0)^2 and
    gamma=Csd/(1+C2*A0). Real finite LECs require q>0. The q->0
    boundary corresponds to divergent LECs, not an admissible finite fit.
    """

    def __init__(self, momenta, cutoff, exponent=2., *, regulator_kind="exponential"):
        self.k = np.asarray(momenta, dtype=float)
        self.cutoff = float(cutoff)
        regulator = make_regulator(cutoff, exponent, regulator_kind)
        if np.any(~np.isfinite(self.k)) or np.any(self.k < 0):
            raise ValueError("momenta must be finite and non-negative")
        if regulator_kind == "sharp" and np.any(self.k >= cutoff):
            raise ValueError("S-D diagnostics require k < Lambda for a sharp regulator")
        i0, i1, i2, _, _ = threshold_moments(cutoff, exponent, regulator_kind=regulator_kind)
        self.a0, self.a1, self.scale0 = -i1, -i2, -i0
        self.i0 = np.array([_loop_moments(float(k), self.cutoff, exponent, regulator_kind)[0] for k in self.k])
        self.u2 = regulator(self.k)**2

    def coordinates(self, lecs):
        c0, c2, d = np.asarray(lecs, dtype=float)
        b = 1+c2*self.a0
        if b == 0:
            raise ValueError('singular coordinate transformation: 1+C2*A0=0')
        return np.array([(c0-(c2*c2+d*d)*self.a1)/b**2*self.scale0,
                         1/abs(b), d/b*self.a0])

    def lecs(self, coordinates):
        x, q, g = np.asarray(coordinates, dtype=float)
        if q <= 0:
            raise ValueError('q must be positive for finite real LECs')
        alpha, gamma = x/self.scale0, g/self.a0
        # Two real LEC representations have identical on-shell scattering.
        choices = []
        for b in (1/q, -1/q):
            c2 = (b-1)/self.a0
            d = gamma*b
            c0 = alpha*b*b+(c2*c2+d*d)*self.a1
            choices.append(np.array([c0,c2,d]))
        return min(choices, key=lambda p: np.linalg.norm(p/[100,30,10]))

    def tmat(self, coordinates):
        x,q,g = coordinates
        alpha,gamma = x/self.scale0,g/self.a0
        beta = (1-q*q-g*g)/self.a0
        k2 = self.k*self.k
        denominator = 1-(alpha+beta*k2)*self.i0-gamma*gamma*k2*k2*self.i0*self.i0
        t = np.empty((len(self.k),2,2),complex)
        f = self.u2/denominator
        t[:,0,0] = f*(alpha+beta*k2+gamma*gamma*k2*k2*self.i0)
        t[:,0,1] = t[:,1,0] = f*gamma*k2
        t[:,1,1] = f*gamma*gamma*k2*k2*self.i0
        return t

    def angles_deg(self, coordinates, reference):
        s = np.eye(2)-2j*S_FACTOR*self.k[:,None,None]*self.tmat(coordinates)
        phases = .5*np.unwrap(np.angle(np.diagonal(s,axis1=1,axis2=2)),axis=0)
        phases += np.pi*np.rint((np.radians(reference)-phases[0])/np.pi)
        y = (-1j*np.exp(-1j*phases.sum(axis=1))*s[:,0,1]).real
        cosine = .5*(np.abs(s[:,0,0])+np.abs(s[:,1,1]))
        return np.degrees(np.column_stack((phases,.5*np.arctan2(y,cosine))))

    def inferred_tensor_ratio(self, stapp_angles_deg):
        """PWA-required Csd/(1+C2*A0); the NLO model needs a real constant.

        T_DD/T_SD = k^2 I0(k) Csd/(1+C2*A0).
        Values at zero k or zero mixing are undefined and returned as NaN.
        """
        radians = np.radians(stapp_angles_deg)
        s = stapp_smatrix(radians)
        denominator = s[:,0,1]*self.k**2*self.i0
        # Compute S_DD-1 without catastrophic cancellation at threshold.
        dd, eps = radians[:,1], radians[:,2]
        numerator = np.cos(2*eps)*np.expm1(2j*dd)-2*np.sin(eps)**2
        result = np.full(len(self.k),np.nan+1j*np.nan)
        keep = np.abs(denominator)>1e-30
        result[keep] = numerator[keep]/denominator[keep]
        return result


class GaussianSDModel(RegulatedSDModel):
    """Compatibility name for the original exponential n=2 diagnostic."""
    def __init__(self, momenta, cutoff):
        super().__init__(momenta, cutoff, 2., regulator_kind="exponential")


def audit_sd_fit(data, cutoff, seed_lecs, *, random_starts=24, seed=20261116,
                 weights=(1.,1.,1.), global_search=False, regulator_kind="exponential", exponent=2.):
    """Multistart audit in equivalent coordinates, optionally differential evolution.

    weights multiply residuals (their squares weight the least-squares sum).
    The default reproduces the unweighted original objective exactly.
    This finite search is evidence against missed minima, not a proof.
    """
    model = RegulatedSDModel(data.momenta_fm_inverse,cutoff,exponent,regulator_kind=regulator_kind)
    target = data.angles_deg[:,5:8]
    weights = np.asarray(weights,dtype=float)
    if (weights.shape != (3,) or not np.all(np.isfinite(weights))
            or np.any(weights<0) or not np.any(weights>0)):
        raise ValueError('weights must contain three non-negative values, at least one positive')
    if int(random_starts) != random_starts or random_starts < 0:
        raise ValueError('random_starts must be a non-negative integer')
    def residual(c):
        y = model.angles_deg(c,target[0,:2])
        r = y-target
        r[:,:2] = (r[:,:2]+90)%180-90
        return (r*weights).ravel()
    rng=np.random.default_rng(seed)
    starts=[model.coordinates(lecs) for lecs in seed_lecs]
    starts += [np.array([rng.uniform(-8,4),10**rng.uniform(-2,1),rng.uniform(-2,2)])
               for _ in range(random_starts)]
    de_info=None
    if global_search:
        de=differential_evolution(lambda c: np.dot(residual(c),residual(c)),
                                 [(-20,10),(1e-4,10),(-4,4)],seed=seed,
                                 maxiter=160,popsize=12,tol=1e-8,polish=False)
        starts.append(de.x)
        de_info=dict(cost_deg2=float(de.fun),nfev=int(de.nfev),success=bool(de.success),
                     message=str(de.message),bounds=[[-20,10],[1e-4,10],[-4,4]])
    candidates=[]
    for start in starts:
        start[1]=np.clip(start[1],1.0001e-5,99.999)
        fit=least_squares(residual,start,bounds=([-np.inf,1e-5,-np.inf],[np.inf,100,np.inf]),
                          method='trf',jac='2-point',loss='linear',
                          x_scale=1.,max_nfev=800,ftol=1e-11,xtol=1e-11,gtol=1e-9)
        candidates.append(dict(coordinates=fit.x.tolist(),cost_deg2=float(2*fit.cost),
                               success=bool(fit.success),nfev=int(fit.nfev),
                               optimality=float(fit.optimality),message=fit.message))
    good=[r for r in candidates if r['success'] and np.isfinite(r['cost_deg2'])]
    if not good:raise RuntimeError('no equivalent-coordinate audit converged')
    best=min(good,key=lambda r:r['cost_deg2'])
    coordinates=np.array(best['coordinates'])
    angles=model.angles_deg(coordinates,target[0,:2])
    finite_boundary=coordinates[1]<=1.1e-5 or coordinates[1]>=99.99
    return model.lecs(coordinates),angles,dict(
        best=best,random_starts=random_starts,seed=seed,weights=weights.tolist(),
        boundary_limited=bool(finite_boundary),candidates=candidates,
        differential_evolution=de_info,
    )
