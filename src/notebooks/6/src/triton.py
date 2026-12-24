"""Fit the pionless three-nucleon contact to 3H and solve its 3He mirror in GEM."""

import argparse
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve, cholesky, eigh, qr, solve_triangular
from scipy.linalg.lapack import dsygst

from basis import TWO_TZ, read_channels
from coordinate import matrices
from folding import strong_matrix
from potential import DEFAULT_LECS, load_potential
from threebody import threebody_legs


TRITON_BINDING_MEV = 8.481798
# For real radial legs b without the one-leg angular factor 4 pi, W = -X X^T.
CONTACT_SCALE = np.sqrt(3.0) * (4 * np.pi)


class Metric:
    """Common orthonormal coordinates for both mirrors, including redundant bases."""

    def __init__(self, overlap):
        self.lower = None
        self.transform = None
        self.rank = len(overlap)
        eps = self.rank * np.finfo(float).eps
        try:
            lower = cholesky(overlap, lower=True)
            if np.min(np.diag(lower)) ** 2 > eps * np.max(np.diag(overlap)):
                self.lower = lower
                return
        except np.linalg.LinAlgError:
            pass
        values, axes = eigh(overlap)
        tol = eps * np.max(np.abs(values))
        if values[0] < -tol:
            raise ValueError("overlap has a significant negative eigenvalue")
        keep = values > tol
        self.rank = int(np.count_nonzero(keep))
        if not self.rank:
            raise ValueError("the overlap has zero numerical rank")
        self.transform = axes[:, keep] / np.sqrt(values[keep])

    def operator(self, matrix):
        if self.lower is None:
            reduced = self.transform.T @ matrix @ self.transform
            return (reduced + reduced.T) / 2
        # DSYGST forms L^-1 H L^-T in its lower triangle without inverting L.
        reduced, info = dsygst(matrix, self.lower, lower=1)
        if info:
            raise RuntimeError(f"DSYGST failed with info={info}")
        return np.tril(reduced) + np.tril(reduced, -1).T

    def legs(self, matrix):
        if self.lower is None:
            return self.transform.T @ matrix
        return solve_triangular(self.lower, matrix, lower=True)

    def coefficients(self, vectors):
        if self.lower is None:
            return self.transform @ vectors
        return solve_triangular(self.lower, vectors, lower=True, trans="T")


def fit_ground_contact(base, scaled_legs, target_energy):
    """Fit the *lowest* eigenvalue of base - E0 X X^T to target_energy.

    Use the Schur complement on the range of X. Positivity on its orthogonal
    complement is necessary for the target to be an isolated ground state.
    The minimum of the remaining (at most two-dimensional) pencil gives E0.
    """
    if not np.isfinite(target_energy):
        raise ValueError("target energy must be finite")
    u, singular, _ = np.linalg.svd(scaled_legs, full_matrices=False)
    tol = max(scaled_legs.shape) * np.finfo(float).eps * singular[0]
    rank = int(np.count_nonzero(singular > tol))
    if not rank:
        raise ValueError("three-body contact vanishes in this basis; E0 cannot be fitted")
    # The first rank columns span all directions that the contact can move.
    rotation, _ = qr(u[:, :rank], mode="full")
    shifted = rotation.T @ base @ rotation
    shifted.flat[:: len(base) + 1] -= target_energy
    schur = shifted[:rank, :rank].copy()
    if rank < len(base):
        coupling = shifted[rank:, :rank]
        try:
            complement = shifted[rank:, rank:]
            factor = cho_factor(complement, lower=True)
            threshold = len(base) * np.finfo(float).eps * np.max(np.abs(np.diag(shifted)))
            if np.min(np.diag(factor[0])) ** 2 <= threshold:
                raise np.linalg.LinAlgError("unresolved null direction")
        except np.linalg.LinAlgError as exc:
            raise ValueError(
                "a state orthogonal to the contact is at or below the target; "
                "the ground-state fit is unreachable or nonunique in this basis"
            ) from exc
        schur -= coupling.T @ cho_solve(factor, coupling)
    active = rotation[:, :rank].T @ scaled_legs
    e0 = eigh((schur + schur.T) / 2, active @ active.T, eigvals_only=True)[0]
    return float(e0)


class Model:
    """Assemble common two- and three-body matrix elements once for the mirror pair."""

    def __init__(
        self,
        channels,
        potential,
        *,
        method="auto",
        npair=96,
        nspectator=96,
        three_cutoff=1.3,
        three_exponent=1.0,
        three_nk=None,
        three_nK=None,
    ):
        if method == "auto":
            method = "analytic" if potential.exponent == 2 else "numeric"
        if three_nk is None:
            three_nk = npair
        if three_nK is None:
            three_nK = nspectator
        self.metadata = dict(
            channels_json=json.dumps([asdict(c) for c in channels]),
            potential_json=json.dumps(asdict(potential)),
            method=method,  # v3 name for the two-body folding method
            two_body_method=method,
            three_body_method="eq_4_3_fixed_pair_quadrature",
            npair=npair,
            nspectator=nspectator,
            three_cutoff_fm_inverse=three_cutoff,
            three_exponent=three_exponent,
            three_nk=three_nk,
            three_nK=three_nK,
        )
        self.overlap, self.kinetic, self.coulomb = matrices(channels)
        self.nuclear = strong_matrix(channels, potential, method, npair, nspectator)
        self.b = threebody_legs(channels, three_cutoff, three_exponent, three_nk, three_nK)
        self.metric = Metric(self.overlap)
        self.triton_base = self.metric.operator(self.kinetic + self.nuclear)
        self.scaled_legs = self.metric.legs(CONTACT_SCALE * self.b)

    def solve(self, nucleus, e0, *, states=1, save_matrices=False):
        if nucleus not in TWO_TZ or not np.isfinite(e0):
            raise ValueError("expected 3H or 3He and a finite E0 in MeV fm^6")
        if not 1 <= states <= self.metric.rank:
            raise ValueError(f"states must be between 1 and overlap rank {self.metric.rank}")
        reduced = self.triton_base.copy()
        if nucleus == "3He":
            reduced += self.metric.operator(self.coulomb)
        if e0:
            reduced -= e0 * (self.scaled_legs @ self.scaled_legs.T)
        energies, reduced_vectors = eigh(reduced, subset_by_index=(0, states - 1))
        vectors = self.metric.coefficients(reduced_vectors)
        nvec = self.overlap @ vectors
        norm = (vectors * nvec).sum(axis=0)
        kinetic = self.kinetic @ vectors
        nuclear = self.nuclear @ vectors
        three = -e0 * CONTACT_SCALE**2 * (self.b @ (self.b.T @ vectors))
        coulomb = self.coulomb @ vectors if nucleus == "3He" else np.zeros_like(three)
        parts = (kinetic, nuclear, three, coulomb)
        hvec = sum(parts)
        difference = np.linalg.norm(hvec - energies * nvec, axis=0)
        scale = np.linalg.norm(hvec, axis=0) + abs(energies) * np.linalg.norm(nvec, axis=0)
        result = dict(
            **self.metadata,
            energy_mev=energies,
            binding_mev=-energies,
            coefficients=vectors,
            norm=norm,
            overlap_rank=self.metric.rank,
            expectation_mev=np.array([(vectors * part).sum(axis=0) / norm for part in parts]),
            components=["kinetic", "pionless_2N", "pionless_3N", "coulomb"],
            nucleus=nucleus,
            two_Tz=TWO_TZ[nucleus],
            neutron_two_tz=1,
            proton_two_tz=-1,
            e0_mev_fm6=e0,
            threebody_legs=self.b,
            relative_residual=difference / np.maximum(scale, np.finfo(float).tiny),
        )
        if save_matrices:
            result.update(
                overlap=self.overlap,
                kinetic_mev=self.kinetic,
                pionless_2N_mev=self.nuclear,
                pionless_3N_mev=-e0 * CONTACT_SCALE**2 * (self.b @ self.b.T),
                coulomb_mev=self.coulomb if nucleus == "3He" else np.zeros_like(self.coulomb),
            )
        return result

    def fit_mirrors(self, target_binding=TRITON_BINDING_MEV, *, states=1, save_matrices=False):
        if not np.isfinite(target_binding) or target_binding <= 0:
            raise ValueError("target binding must be finite and positive")
        e0 = fit_ground_contact(self.triton_base, self.scaled_legs, -target_binding)
        ground = self.solve("3H", e0, states=states, save_matrices=save_matrices)
        error = abs(ground["energy_mev"][0] + target_binding)
        if error > 1e-7:
            raise ArithmeticError(f"3H ground state misses the fit target by {error:.6g} MeV")
        mirror = self.solve("3He", e0, states=states, save_matrices=save_matrices)
        for result in (ground, mirror):
            result.update(e0_source="3H_fit", target_binding_mev=target_binding)
        return {"3H": ground, "3He": mirror}


def solve(channels, potential, *, nucleus="3H", e0=0.0, states=1, save_matrices=False, **options):
    """Single-nucleus entry point; e0=0 reproduces the v3 two-body Hamiltonian."""
    return Model(channels, potential, **options).solve(
        nucleus, e0, states=states, save_matrices=save_matrices
    )


def print_solution(result):
    print(f"{result['nucleus']}, E0 = {result['e0_mev_fm6']:.16g} MeV fm^6")
    for i, energy in enumerate(result["energy_mev"]):
        print(f"  E[{i}] = {energy:.10f} MeV, residual = {result['relative_residual'][i]:.2e}")
    for name, value in zip(result["components"], result["expectation_mev"][:, 0]):
        print(f"  <{name}> = {value:.10f} MeV")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lecs", type=Path, default=DEFAULT_LECS)
    parser.add_argument("--cutoff", type=float, help="override the fitted 2NF cutoff in fm^-1")
    parser.add_argument("--exponent", type=float, help="override the fitted 2NF exponent n")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--e0", type=float, help="use this E0 (MeV fm^6) for a single nucleus")
    mode.add_argument(
        "--target-binding",
        type=float,
        default=TRITON_BINDING_MEV,
        help="positive 3H binding energy in MeV for the mirror fit",
    )
    parser.add_argument("--nucleus", choices=TWO_TZ, help="single nucleus when --e0 is supplied")
    parser.add_argument("--three-cutoff", type=float, default=1.3, help="3NF cutoff in fm^-1")
    parser.add_argument("--three-exponent", type=float, default=1.0, help="3NF exponent nu3")
    parser.add_argument(
        "--method",
        choices=("auto", "numeric", "analytic"),
        default="auto",
        help="2NF folding (auto uses the analytic formula at n=2)",
    )
    parser.add_argument("--npair", type=int, default=96)
    parser.add_argument("--nspectator", type=int, default=96)
    parser.add_argument(
        "--three-nk",
        "--three-nradial",
        type=int,
        help="3NF hyperradius quadrature order (default --npair)",
    )
    parser.add_argument(
        "--three-nK",
        "--three-nangular",
        type=int,
        help="3NF hyperangle quadrature order (default --nspectator)",
    )
    parser.add_argument("--channels", type=int, choices=range(1, 19), default=18, metavar="1..18")
    parser.add_argument("--widths", type=int, help="use at most this many widths per coordinate")
    parser.add_argument("--states", type=int, default=1)
    parser.add_argument("--save-matrices", action="store_true")
    parser.add_argument("--output", type=Path, help="fit directory, or .npz file with --e0")
    args = parser.parse_args()
    if args.e0 is None and args.nucleus is not None:
        parser.error("--nucleus selects a single calculation and requires --e0 (0 for 2NF alone)")
    single = args.e0 is not None
    output = args.output or Path("results/solution.npz" if single else "results/fit")
    if not single and (output.suffix == ".npz" or output.is_file()):
        parser.error("the mirror fit writes to a directory, e.g. --output results/fit")
    if single and output.is_dir():
        parser.error("--e0 writes one .npz solution; give a file path")
    channels = read_channels()[: args.channels]
    if args.widths is not None:
        if args.widths < 1:
            parser.error("--widths must be positive")
        channels = [
            replace(c, nr=min(c.nr, args.widths), nR=min(c.nR, args.widths)) for c in channels
        ]
    potential = load_potential(args.lecs, args.cutoff, args.exponent)
    print(
        f"{sum(c.nr*c.nR for c in channels)} basis functions, "
        f"2NF Lambda={potential.cutoff:g} fm^-1, n={potential.exponent:g}; "
        f"3NF Lambda={args.three_cutoff:g} fm^-1, nu={args.three_exponent:g}",
        flush=True,
    )
    model = Model(
        channels,
        potential,
        method=args.method,
        npair=args.npair,
        nspectator=args.nspectator,
        three_cutoff=args.three_cutoff,
        three_exponent=args.three_exponent,
        three_nk=args.three_nk,
        three_nK=args.three_nK,
    )
    kwargs = dict(states=args.states, save_matrices=args.save_matrices)
    provenance = dict(
        lec_source=str(args.lecs.resolve()), lec_sha256=sha256(args.lecs.read_bytes()).hexdigest()
    )
    if single:
        nucleus = args.nucleus or "3H"
        results = {nucleus: model.solve(nucleus, args.e0, **kwargs)}
        results[nucleus]["e0_source"] = "supplied"
        output.parent.mkdir(parents=True, exist_ok=True)
    else:
        results = model.fit_mirrors(args.target_binding, **kwargs)
        output.mkdir(parents=True, exist_ok=True)
    for nucleus, result in results.items():
        print_solution(result)
        file = output if single else output / f"{nucleus}.npz"
        with file.open("wb") as stream:
            np.savez_compressed(stream, **result, **provenance)
        print(file)
    if not single:
        ground = results["3H"]
        report = dict(
            **provenance,
            target_binding_mev=args.target_binding,
            e0_mev_fm6=ground["e0_mev_fm6"],
            fit_error_mev=float(ground["binding_mev"][0] - args.target_binding),
            basis_dimension=len(model.overlap),
            overlap_rank=model.metric.rank,
            two_cutoff_fm_inverse=potential.cutoff,
            two_exponent=potential.exponent,
            method=model.metadata["method"],
            two_body_method=model.metadata["two_body_method"],
            three_body_method=model.metadata["three_body_method"],
            three_cutoff_fm_inverse=args.three_cutoff,
            three_exponent=args.three_exponent,
            three_nk=model.metadata["three_nk"],
            three_nK=model.metadata["three_nK"],
            nuclei={},
        )
        for nucleus, r in results.items():
            report["nuclei"][nucleus] = dict(
                energy_mev=float(r["energy_mev"][0]),
                binding_mev=float(r["binding_mev"][0]),
                norm=float(r["norm"][0]),
                relative_residual=float(r["relative_residual"][0]),
                expectation_mev=dict(zip(r["components"], map(float, r["expectation_mev"][:, 0]))),
                two_Tz=r["two_Tz"],
                wavefunction=f"{nucleus}.npz",
            )
        (output / "fit.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
