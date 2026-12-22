"""Shared calculations and plots for the coupled S- and D-wave examples."""

import numpy as np
import matplotlib.pyplot as plt


def eig_checks(A, B, eigvals, eigvecs):
    # Each column is the residual of one eigenpair.
    return np.linalg.norm(A @ eigvecs - eigvals * (B @ eigvecs), axis=0)


def wave_functions(nu, Nfac, c, r_set, k_set):
    # Both channels use the same Gaussian ranges. Columns correspond to S and D.
    ell = np.array([0, 2])
    nu_basis, _ = np.split(nu, 2)
    cS, cD = np.split(c, 2)
    Nfac0, Nfac2 = np.split(Nfac, 2)
    weights = np.column_stack((Nfac0 * cS, Nfac2 * cD))

    # Coordinate space
    r = r_set[:, None]
    wf = r**(ell + 1) * (np.exp(-nu_basis * r**2) @ weights)

    # Momentum space
    k = k_set[:, None]
    phase = (-1.0)**(ell // 2)
    weights_k = weights / (2.0 * nu_basis[:, None])**(ell + 1.5)
    wfmom = phase * k**(ell + 1) * (np.exp(-0.25 * k**2 / nu_basis) @ weights_k)

    # Fix the arbitrary overall sign once for both channels and both spaces.
    if wf[np.argmax(np.abs(wf[:, 0])), 0] < 0:
        wf *= -1
        wfmom *= -1
    return wf, wfmom


def plot_matrix(b, V, label, title):
    bi, bj = np.meshgrid(b, b, indexing="ij")
    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")
    surf = ax.plot_surface(bi, bj, V, cmap="viridis", alpha=0.6)
    ax.set_xlabel("$b_i$ (fm)", labelpad=3)
    ax.set_ylabel("$b_j$ (fm)", labelpad=3)
    ax.zaxis.set_rotate_label(False)
    fig.text(0.25, 0.75, label + " (MeV)", ha='center', va='center', fontsize=12)
    ticks = np.arange(0.0, b[-1] + 0.1, 5.0)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    z_min = np.floor(V.min() / 100) * 100
    z_max = np.ceil(V.max() / 100) * 100
    if z_min < z_max:
        ax.set_zlim(z_min, z_max)
        ax.set_zticks(np.linspace(z_min, z_max, num=5))
    ax.set_title(title)
    ax.view_init(elev=25, azim=230)
    fig.colorbar(surf, ax=ax, shrink=0.5, aspect=5)
    plt.show()


def plot_waves(r_set, k_set, wf, wfmom, title):
    fig, (ax_r, ax_k) = plt.subplots(1, 2, figsize=(16, 4.5))
    ax_r.plot(r_set, wf[:, 0], label="S ($l=0$)")
    ax_r.plot(r_set, wf[:, 1], label="D ($l=2$)")
    ax_r.set_xlim(0.0, 20.0)
    ax_r.set_xlabel("$r$ (fm)")
    ax_r.set_ylabel("$u_l(r)$ (fm$^{-1/2}$)")
    ax_r.set_title("Wave function in coordinate space\n" + title)
    ax_r.tick_params(direction="in")
    ax_r.legend()

    ax_k.axhline(y=0, color="black", linestyle="--", linewidth=1)
    ax_k.plot(k_set, wfmom[:, 0], label="S ($l=0$)")
    ax_k.plot(k_set, wfmom[:, 1], label="D ($l=2$)")
    ax_k.set_xlim(0.0, k_set[-1])
    ax_k.set_xlabel("$k$ (fm$^{-1}$)")
    ax_k.set_ylabel("$\\tilde u_l(k)$ (fm$^{1/2}$)")
    ax_k.set_title("Wave function in momentum space\n" + title)
    ax_k.tick_params(direction="in")
    ax_k.legend()
    fig.subplots_adjust(wspace=0.3)
    plt.show()
