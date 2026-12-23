"""Momentum-space normalization used by EFT-DFT v7 Appendices A-C."""

from physconst import pi


# Appendix A gives the two independent changes
#
#     NOC2 -> NOC1:  V -> V / (2 pi)^3
#     MEC2 -> MEC1:  V_l -> 4 pi V_l
#
# whose combined partial-wave factor is 4 pi/(2 pi)^3 = 1/(2 pi^2).
# Equivalently, the preceding LSPI versions used the radial measure
#
#     dp p^2 / (2 pi^2),
#
# obtained from d^3p/(2 pi)^3.  Appendix C instead uses NOC1 and MEC1,
# for which the partial-wave LS equation contains dp p^2.  Rescaling every
# partial-wave potential (and hence T matrix) by the inverse measure ratio
# leaves all scattering observables unchanged.
NOC2_TO_NOC1 = 1.0 / (2.0 * pi) ** 3
MEC2_TO_MEC1 = 4.0 * pi
LEGACY_TO_APPENDIX_C_PARTIAL_WAVE = NOC2_TO_NOC1 * MEC2_TO_MEC1
