# Interacting pion and kaon sectors

Examples for the meson-sector models in `include/CosmicEos/PionInteractionModels.h`
(`src/library/CosmicEos/PionInteractionModels.cpp`). Each model acts within one sector
(pi+, pi0, pi-, or K+, K0, anti-K0, K-), with its own parameters per sector; the rest of the
hadron list stays an ideal HRG. Bose condensation is handled explicitly: the equilibrium state is
the self-consistent solution (normal or condensed) with the largest pressure.

| class | interaction |
|---|---|
| `MesonSectorIdeal` | none |
| `MesonSectorEMM` | Thermal-FIST effective mass model with the ChPT field pressure |
| `MesonSectorScalarMeanField` | M_i^2 = m_i^2 - a sigma + b sigma^2 (Stashko et al., PRC 103, 065201) |
| `MesonSectorSkyrme` | U(n) = -A n + B n^2, mu_i^* = mu_i - U(n) (Kuznietsov et al., PRC 104, 055202) |
| `MesonSectorHybrid` | mu_i^* = mu_i - B n^2, m_i^* = m_i - A n_s |
| `MesonSectorScalarVector` | scalar (mass) channel plus Skyrme-like vector channel; linear or power-law mass term |
| `MesonSectorVDW` | quantum van der Waals gas with common a, b |
| `MesonSectorSkyrmePiK`, `MesonSectorScalarMeanFieldPiK`, `MesonSectorWaleckaPiK` | pion and kaon sectors with pi-K cross terms |

## Programs

- `example-PionChargeFluctuations`: chi2Q and chi4Q of the HRG with interacting pion/kaon sectors.
  Modes `test`, `bec`, `onset`, `curve`, and `serve <list> <T1,T2,...>` (reads model requests from
  stdin, one line each, and prints the susceptibilities, effective masses and mean fields; used for
  the least-squares fits). Run without arguments for the usage text.
- `example-HadronicMeanField`: a Skyrme-like mean field on other groups of hadrons (all mesons, all
  hadrons, baryons only, ...) with Thermal-FIST's real-gas model, to compare with the pion-only field.
- `example-NeutronStars-ClausiusCSHRG-mesons`: T = 0 beta-equilibrated Clausius CS-HRG matter with
  the lattice-fitted pi-/K- mean fields (condensation at the Maxwell point). Parameter files
  `NeutronStars-ClausiusCSHRG-mesons-{sky,em}-{Q,QS}.params`: Skyrme or effective-mass pi + K fits to
  chiQ, or to chiQ + chi2S.

## Data

- `input/list/PDG2016Plus`: PDG2016+ hadron list (see `SOURCE.txt`), used for the fits.
- `input/lqcd/4HEX-chiQ-2606.14491.dat`: continuum chi2Q, chi4Q (arXiv:2606.14491, Fig. 5).
- `input/lqcd/chi2S-chi11QS-HotQCD-2107.10011-WB-1112.4416.dat`: chi2S, chi11QS (HotQCD 2021, WB 2012).
- `input/lqcd/isospin-density-T0-*.dat`: T = 0 isospin density (Brandt et al. 2018; as in Stashko et al. 2021).
