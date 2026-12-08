#ifndef PIONINTERACTIONMODELS_H
#define PIONINTERACTIONMODELS_H

/*
 * Interacting meson sectors (pions pi+, pi0, pi-; kaons K+, K0, anti-K0, K-) for the hadron resonance gas.
 *
 * Three implementations of the interactions share one interface. Each acts within one sector (pion-pion or
 * kaon-kaon), with its own parameters for every sector:
 *
 *   MesonSectorEMM              : the existing Thermal-FIST effective mass model (EffectiveMassModel with the
 *                                 ChPT-matched field pressure EMMFieldPressureChPT(m_i, f)), one per species, exactly as in
 *                                 CosmicEoS::SetPionsInteracting() / SetKaonsInteracting()
 *                                 [Vovchenko et al., PRL 126, 012701 (2021); arXiv:2606.14491, Supplement].
 *   MesonSectorScalarMeanField  : phi^4-phi^6 mean-field model, M_i^2 = m_i^2 - a sigma + b sigma^2,
 *                                 sigma = <phi^2> summed over the species of the sector
 *                                 [Stashko et al., PRC 103, 065201 (2021), arXiv:2102.02567].
 *   MesonSectorSkyrme           : Skyrme-like mean field U(n) = -A n + B n^2 in the total density n of the sector,
 *                                 mu_i^* = mu_i - U(n)  [Kuznietsov et al., PRC 104, 055202 (2021), arXiv:2108.08140].
 *   MesonSectorHybrid           : hybrid model of the same paper: repulsion through the mean field B n^2 in the chemical
 *                                 potentials, mu_i^* = mu_i - B n^2, attraction through a common effective-mass shift,
 *                                 m_i^* = m_i - A n_s (n_s = scalar density of the sector); Eqs. (31)-(34) of the paper.
 *
 * Bose-Einstein condensation (BEC). Above the BEC line the species j with the largest mu_j - m_j^* condenses into the
 * zero-momentum state. Its in-medium energy at k = 0 then equals its chemical potential, which fixes the mean field;
 * the condensate density follows from the self-consistency condition:
 *   Skyrme   : mu_j - U(n) = m_j,              n = sum_i n_i^th + n_BC
 *   hybrid   : mu_j - B n^2 = m_j - A n_s,     n = sum_i n_i^th + n_BC,  n_s = sum_i n_s,i^th + n_BC
 *   scalar MF: M_j(sigma) = mu_j,              sigma = sum_i sigma_i^th + sigma_BC,  n_BC = mu_j sigma_BC
 *   EMM      : m_j^* = mu_j (EffectiveMassModel, unchanged)
 * Normal and condensed self-consistent solutions are all collected; the one with the largest pressure is the
 * equilibrium state (this also gives the first-order onsets of the attractive models).
 *
 * Chemical potentials: mu_i = q_i muQ (only electric charge is probed; mu_B = mu_S = 0).
 * Units: GeV for T, mu, masses; 1/fm^3 for densities; GeV/fm^3 for pressure.
 */

#include <vector>
#include <string>

#include "HRGBase/ThermalModelBase.h"
#include "CosmicEos/EffectiveMassModel.h"

namespace thermalfist {

  /// Base class: a set of meson species (degeneracy 1 each) at temperature T and electric charge chemical potential muQ
  class MesonSectorModel {
  public:
    struct Species {
      std::string name;
      long long pdg;
      double mass;   ///< vacuum mass [GeV]
      int charge;    ///< electric charge
    };

    /// pi+, pi0, pi-
    static std::vector<Species> Pions(double mpic = 0.13957039, double mpi0 = 0.1349768);
    /// K+, K0, anti-K0, K-
    static std::vector<Species> Kaons(double mkc = 0.493677, double mk0 = 0.497611);
    /// Species taken from a particle list (masses and charges from the list; pdg < 0 means antiparticle)
    static std::vector<Species> FromList(ThermalParticleSystem *TPS, const std::vector<long long> &pdgs);

    MesonSectorModel(const std::vector<Species> &species);
    virtual ~MesonSectorModel() {}
    virtual MesonSectorModel* clone() const = 0;
    virtual std::string Name() const = 0;

    int Size() const { return static_cast<int>(m_sp.size()); }
    const Species& GetSpecies(int i) const { return m_sp[i]; }

    /// Solves the model at given T and muQ [GeV]; returns false if no self-consistent solution is found
    virtual bool Solve(double T, double muQ) = 0;

    /// Pressure [GeV/fm^3] at the last solution
    virtual double Pressure() const = 0;

    /// Number density of species i [1/fm^3] at the last solution, including its condensate
    virtual double Density(int i) const = 0;

    /// Effective mass of species i [GeV] (vacuum mass if not modified)
    virtual double EffectiveMass(int i) const { return m_sp[i].mass; }

    /// Effective chemical potential of species i [GeV]
    virtual double EffectiveChemicalPotential(int i) const { return ChemicalPotential(i); }

    /// Model-specific mean field (sigma [GeV^2] or total density [1/fm^3]) for diagnostics
    virtual double MeanField() const { return 0.; }

    /// Factor multiplying chi_i^id(T, mu_i^*; m_i^*) in the muQ = 0 second-order susceptibility of species i (1 for mean-field models,
    /// 1/(1 + b N^*) for the van der Waals excluded volume)
    virtual double Chi2Scale() const { return 1.; }

    /// Is the last solution Bose condensed? Index of the condensed species (-1 if none) and its condensate density [1/fm^3]
    bool IsBEC() const { return m_condensed >= 0; }
    int CondensedSpecies() const { return m_condensed; }
    double CondensateDensity() const { return m_nBC; }

    /// Electric charge density sum_i q_i n_i [1/fm^3]
    double ChargeDensity() const;

    /// Chemical potential of species i at the current muQ
    double ChemicalPotential(int i) const { return m_sp[i].charge * m_muQ; }

    double Temperature() const { return m_T; }
    double ChargeChemicalPotential() const { return m_muQ; }

    /**
     * \brief Electric charge susceptibilities chi_n^Q = d^n (p/T^4)/d(muQ/T)^n at muQ = 0.
     *
     * n_Q/T^3 is odd in muhat = muQ/T: n_Q/T^3 = sum_{j=1..K} c_j muhat^(2j-1); the K coefficients are fixed exactly
     * from solutions at muhat = h, 2h, ..., Kh, giving chi_2 = c_1, chi_4 = 3! c_2, chi_6 = 5! c_3.
     * The Taylor expansion exists only in the normal phase: if any grid point is Bose condensed, h is reduced
     * (h, h/2, h/4, h/8); if the system is condensed already at muQ = 0, an exception is thrown.
     *
     * \return vector ret with ret[n-1] = chi_n^Q, n = 1..nmax (odd orders are zero)
     */
    std::vector<double> ChargeSusceptibilities(double T, int nmax = 4, double h = 0.08, int K = 5);

  protected:
    std::vector<Species> m_sp;
    double m_T, m_muQ;
    bool m_isSolved;
    int m_condensed;
    double m_nBC;
  };

  /// Non-interacting mesons (reference); no condensation (mu_i < m_i required)
  class MesonSectorIdeal : public MesonSectorModel {
  public:
    MesonSectorIdeal(const std::vector<Species> &species = Pions()) : MesonSectorModel(species) {}
    virtual MesonSectorModel* clone() const { return new MesonSectorIdeal(*this); }
    virtual std::string Name() const { return "ideal"; }
    virtual bool Solve(double T, double muQ);
    virtual double Pressure() const;
    virtual double Density(int i) const;
  };

  /// Existing Thermal-FIST effective mass model with ChPT field pressure, one EffectiveMassModel per species
  class MesonSectorEMM : public MesonSectorModel {
  public:
    MesonSectorEMM(double f = 0.133, const std::vector<Species> &species = Pions());
    MesonSectorEMM(const MesonSectorEMM &other);
    MesonSectorEMM& operator=(const MesonSectorEMM &other) = delete;
    virtual ~MesonSectorEMM();
    virtual MesonSectorModel* clone() const { return new MesonSectorEMM(*this); }
    virtual std::string Name() const { return "EMM-ChPT"; }
    void SetF(double f);
    double F() const { return m_f; }
    virtual bool Solve(double T, double muQ);
    virtual double Pressure() const;
    virtual double Density(int i) const;
    virtual double EffectiveMass(int i) const;
  private:
    void Build();
    double m_f;
    std::vector<EffectiveMassModel*> m_EMM;
  };

  /// Mean-field phi^4-phi^6 model: M_i^2 = m_i^2 - a sigma + b sigma^2  (Stashko et al. 2021)
  class MesonSectorScalarMeanField : public MesonSectorModel {
  public:
    /// a: dimensionless, b: [GeV^-2]; couplings g_i (default 1): M_i^2 = m_i^2 + g_i (-a sigma + b sigma^2),
    /// sigma = sum_i g_i n_s,i / M_i. One sector with pions and kaons and g_K != 0 = a shared pi-K scalar field.
    MesonSectorScalarMeanField(double a = 0., double b = 0., const std::vector<Species> &species = Pions(),
                               const std::vector<double> &couplings = std::vector<double>())
      : MesonSectorModel(species), m_a(a), m_b(b), m_sigma(0.), m_g(couplings) { if (m_g.size() != species.size()) m_g.assign(species.size(), 1.); }
    virtual MesonSectorModel* clone() const { return new MesonSectorScalarMeanField(*this); }
    virtual std::string Name() const { return "scalar-MF"; }
    void SetParameters(double a, double b) { m_a = a; m_b = b; m_isSolved = false; }
    void SetCouplings(const std::vector<double> &g) { if (g.size() == m_sp.size()) m_g = g; m_isSolved = false; }
    double Coupling(int i) const { return m_g[i]; }
    virtual bool Solve(double T, double muQ);
    virtual double Pressure() const;
    virtual double Density(int i) const;
    virtual double EffectiveMass(int i) const { return (i == m_condensed) ? ChemicalPotential(i) : sqrt(M2(i, m_sigma)); }
    virtual double MeanField() const { return m_sigma; }
    /// sum_i <phi_i^2>_th(M_i(sigma)) [GeV^2]
    double SigmaThermal(double sigma) const;
    /// sigma - sum_i <phi_i^2>_th(M_i(sigma)) : zero at a normal-phase solution [GeV^2]
    double GapFunction(double sigma) const { return sigma - SigmaThermal(sigma); }
    /// Pressure as a function of sigma [GeV/fm^3]
    double PressureAt(double sigma) const;
  private:
    double M2(int i, double sigma) const { return m_sp[i].mass * m_sp[i].mass + m_g[i] * (-m_a * sigma + m_b * sigma * sigma); }
    bool Normal(double sigma) const;
    double m_a, m_b, m_sigma;
    std::vector<double> m_g;
  };

  /**
   * \brief Quantum van der Waals gas for one meson sector with common a, b for all species
   *        (Vovchenko, Anchishkin, Gorenstein, PRC 91, 064314 (2015); multi-component form as in ThermalModelVDW):
   *
   *   n_i = n_i^id(T, mu_i^*) / (1 + b N^*),   mu_i^* = mu_i - b P^* + 2 a n,   p = P^* - a n^2,
   *   N^* = sum_j n_j^id(T, mu_j^*),  P^* = sum_j p_j^id(T, mu_j^*),  n = N^* / (1 + b N^*).
   *
   * a [GeV fm^3] >= 0 attraction, b [fm^3] >= 0 excluded volume. Normal phase only (Solve() returns false if a species would condense);
   * several roots of the shift equation -> largest pressure. At muQ = 0 each species contributes chi_i^id(mu^*) / (1 + b N^*) to the
   * second-order susceptibilities (the derivatives of the common shift and of N^* vanish there for a charge-symmetric sector).
   */
  class MesonSectorVDW : public MesonSectorModel {
  public:
    MesonSectorVDW(double a = 0., double b = 0., const std::vector<Species> &species = Pions())
      : MesonSectorModel(species), m_a(a), m_b(b), m_shift(0.), m_Nst(0.), m_Pst(0.) {}
    virtual MesonSectorModel* clone() const { return new MesonSectorVDW(*this); }
    virtual std::string Name() const { return "vdW"; }
    virtual bool Solve(double T, double muQ);
    virtual double Pressure() const { double n = TotalDensity(); return m_Pst - m_a * n * n; }
    virtual double Density(int i) const;
    virtual double EffectiveChemicalPotential(int i) const { return ChemicalPotential(i) + m_shift; }
    virtual double MeanField() const { return TotalDensity(); }
    virtual double Chi2Scale() const { return 1. / (1. + m_b * m_Nst); }
    double TotalDensity() const { return m_Nst / (1. + m_b * m_Nst); }
  private:
    bool Sums(double shift, double &Nst, double &Pst) const;
    double m_a, m_b, m_shift, m_Nst, m_Pst;
  };

  /// Skyrme-like mean field U(n) = -A n + B n^2 in the total density of the sector  (Kuznietsov et al. 2021)
  class MesonSectorSkyrme : public MesonSectorModel {
  public:
    /// A: [GeV fm^3], B: [GeV fm^6]
    MesonSectorSkyrme(double A = 0., double B = 0., const std::vector<Species> &species = Pions())
      : MesonSectorModel(species), m_A(A), m_B(B), m_n(0.) {}
    virtual MesonSectorModel* clone() const { return new MesonSectorSkyrme(*this); }
    virtual std::string Name() const { return "Skyrme-MF"; }
    void SetParameters(double A, double B) { m_A = A; m_B = B; m_isSolved = false; }
    double U(double n) const { return -m_A * n + m_B * n * n; }
    virtual bool Solve(double T, double muQ);
    virtual double Pressure() const;
    virtual double Density(int i) const;
    virtual double EffectiveChemicalPotential(int i) const { return ChemicalPotential(i) - U(m_n); }
    virtual double MeanField() const { return m_n; }
    /// sum_i n_i^th(T, mu_i - U(n)) [1/fm^3]
    double DensityThermal(double n) const;
    /// n - sum_i n_i^th(T, mu_i - U(n)) : zero at a normal-phase solution [1/fm^3]
    double GapFunction(double n) const { return n - DensityThermal(n); }
    /// Pressure as a function of n [GeV/fm^3]
    double PressureAt(double n) const;
  private:
    bool Normal(double n) const;
    double m_A, m_B, m_n;
  };

  /**
   * \brief Pions and kaons with Skyrme-like mean fields in each sector and pi-K cross terms (isoscalar and isovector).
   *
   * Energy-density functional
   *   v = sum_c (-A_c n_c^2 / 2 + B_c n_c^3 / 3) - X n_pi n_K + G n3_pi n3_K,   c = pi, K,
   * n_c = total density of sector c, n3_c = sum_{i in c} t_i n_i its isospin (I3) density
   * (t = +1, 0, -1 for pi+, pi0, pi-;  +1/2, -1/2, +1/2, -1/2 for K+, K0, Kbar0, K-).
   * mu_i^* = mu_i - U_i,  U_i = -A_c n_c + B_c n_c^2 + S_c + t_i W_c,
   *   S_pi = -X n_K, S_K = -X n_pi (isoscalar cross term, X > 0 = pi-K attraction),
   *   W_pi = G n3_K, W_K = G n3_pi (isovector cross term),
   * p = sum_i p_id(T, mu_i^*) + sum_c (-A_c n_c^2 / 2 + 2 B_c n_c^3 / 3) - X n_pi n_K + G n3_pi n3_K.
   * Leading-order chiral perturbation theory (Weinberg-Tomozawa pi-K amplitude, whose isospin average vanishes) gives a purely
   * isovector pi-K mean field with G = 1/(2 f^2) in the low-density (scattering-length) limit; G > 0 = repulsion between
   * equal-sign isospin (pi+ K+, I = 3/2).
   * Normal phase only: Solve() returns false when a species would condense (mu_i^* >= m_i).
   */
  class MesonSectorSkyrmePiK : public MesonSectorModel {
  public:
    /// A, X [GeV fm^3], B [GeV fm^6], G [GeV fm^3]; species: Pions() + Kaons() (any order; classified by pdg)
    MesonSectorSkyrmePiK(double Api = 0., double Bpi = 0., double AK = 0., double BK = 0., double G = 0.,
                         const std::vector<Species> &species = std::vector<Species>(), double X = 0.);
    virtual MesonSectorModel* clone() const { return new MesonSectorSkyrmePiK(*this); }
    virtual std::string Name() const { return "Skyrme-MF+piK"; }
    /// G = 1/(2 f^2) [GeV fm^3] for f [GeV]
    static double LOCoupling(double f = 0.0922);
    virtual bool Solve(double T, double muQ);
    virtual double Pressure() const;
    virtual double Density(int i) const;
    virtual double EffectiveChemicalPotential(int i) const { return ChemicalPotential(i) - Potential(i); }
    /// pion-sector total density [1/fm^3]
    virtual double MeanField() const { return m_n[0]; }
    double SectorDensity(int c) const { return m_n[c]; }
    double IsospinDensity(int c) const { return m_n3[c]; }
    /// U_i [GeV]
    double Potential(int i) const { int c = m_grp[i]; return -m_A[c] * m_n[c] + m_B[c] * m_n[c] * m_n[c] + m_S[c] + m_t[i] * m_W[c]; }
  private:
    // normal-phase solution of sector c in the external potentials S (isoscalar) and W (isovector):
    // all roots, largest sector pressure; false if none
    bool SolveSector(int c, double S, double W, double &n, double &p) const;
    // x = (n3_pi, n3_K, n_pi, n_K) trial values -> recomputed values
    bool Inner(const double *x, double *xnew);
    std::vector<int> m_grp;
    std::vector<double> m_t;
    double m_A[2], m_B[2], m_G, m_X, m_n[2], m_n3[2], m_W[2], m_S[2];
  };

  /**
   * \brief Pions and kaons with separate scalar fields and a bilinear pi-K coupling (Stashko-type effective masses).
   *
   * M_pi^2 = m_pi^2 - a sigma_pi + b sigma_pi^2 - c sigma_K,   M_K^2 = m_K^2 - a_K sigma_K + b_K sigma_K^2 - c sigma_pi,
   * p = sum_i p_id(T, mu_i; M_i) + W,  W = -a s_pi^2/4 + b s_pi^3/3 - a_K s_K^2/4 + b_K s_K^3/3 - (c/2) s_pi s_K,
   * stationarity dp/d sigma = 0 gives sigma_c = sum_{i in c} n_s,i / M_i (c = pi, K). c > 0 = each sector lowers the
   * masses of the other. Normal phase only (Solve() returns false when a species would condense).
   * Solutions: Newton iterations started from all combinations of the decoupled (c = 0) solutions; largest pressure kept.
   */
  class MesonSectorScalarMeanFieldPiK : public MesonSectorModel {
  public:
    /// a, a_K, c dimensionless; b, b_K [GeV^-2]
    MesonSectorScalarMeanFieldPiK(double a = 0., double b = 0., double aK = 0., double bK = 0., double c = 0.,
                                  const std::vector<Species> &species = std::vector<Species>());
    virtual MesonSectorModel* clone() const { return new MesonSectorScalarMeanFieldPiK(*this); }
    virtual std::string Name() const { return "scalar-MF+piK"; }
    virtual bool Solve(double T, double muQ);
    virtual double Pressure() const { return PressureAt(m_s[0], m_s[1]); }
    virtual double Density(int i) const;
    virtual double EffectiveMass(int i) const { return sqrt(M2(i, m_s[0], m_s[1])); }
    virtual double MeanField() const { return m_s[0]; }
    double Sigma(int c) const { return m_s[c]; }
    double PressureAt(double spi, double sK) const;
  private:
    double M2(int i, double spi, double sK) const;
    bool Normal(double spi, double sK) const;
    double SigmaThermal(int c, double spi, double sK) const;
    bool Newton(double &spi, double &sK) const;
    std::vector<int> m_grp;
    double m_a[2], m_b[2], m_c, m_s[2];
  };

  /**
   * \brief Scalar-vector (sigma-omega-like) mean field: Stashko-type effective masses plus a power-law vector repulsion.
   *
   * M_i^2 = m_i^2 + g_i (-a sigma + b sigma^2),  sigma = sum_i g_i n_s,i / M_i          (scalar channel, effective masses)
   * mu_i^* = mu_i - h_i U(n),  U(n) = -A_v n + C n^gamma,  n = sum_i h_i n_i                (vector channel; A_v = 0: pure repulsion)
   * p = sum_i p_id(T, mu_i^*; M_i) - a sigma^2 / 4 + b sigma^3 / 3 - A_v n^2 / 2 + C gamma n^(gamma+1) / (gamma + 1).
   * With A_v > 0 and gamma = 2 the vector channel is the Skyrme-like potential, so the model contains both the scalar MF
   * (A_v = C = 0) and the Skyrme MF (a = b = 0).
   * The reverse arrangement is allowed too: a <= 0, b >= 0 (purely repulsive effective mass) with C < 0 (attractive density term).
   * Linear (Walecka-type) scalar channel, SetLinearMass(B_s): M_i = m_i - g_i B_s sigma, sigma = sum_i g_i n_s,i (scalar density
   * [1/fm^3]), scalar term -B_s sigma^2 / 2 instead of -a sigma^2/4 + b sigma^3/3; B_s [GeV fm^3] of either sign
   * (B_s > 0: masses drop, as in the Kuznietsov et al. hybrid; B_s < 0: masses grow).
   * gamma = 1: omega-exchange (Walecka-type) vector field; gamma = 2: the repulsive part of the Skyrme-like potential.
   * Unlike the Kuznietsov et al. hybrid, the two channels are independent: no constraint from the T = 0 limit.
   * g_i (scalar couplings, default 1) and h_i (vector participation, default 1) allow pions and kaons in one sector.
   * Normal phase only: Solve() returns false when a species would condense.
   */
  class MesonSectorScalarVector : public MesonSectorModel {
  public:
    /// a dimensionless, b [GeV^-2], C [GeV fm^(3 gamma)]
    MesonSectorScalarVector(double a = 0., double b = 0., double C = 0., double gamma = 1., const std::vector<Species> &species = Pions(),
                            const std::vector<double> &g = std::vector<double>(), const std::vector<double> &h = std::vector<double>(),
                            double Av = 0.);
    virtual MesonSectorModel* clone() const { return new MesonSectorScalarVector(*this); }
    virtual std::string Name() const { return m_lin ? (m_gs == 1. ? "linear-scalar-vector" : "power-scalar-vector") : "scalar-vector"; }
    /// switch to the linear (Walecka-type) scalar channel M_i = m_i - g_i B_s sigma, sigma = sum_i g_i n_s,i
    void SetLinearMass(double Bs) { m_lin = true; m_Bs = Bs; m_gs = 1.; m_isSolved = false; }
    /**
     * power-law scalar channel ("reversed hybrid"): M_i = m_i - g_i C_s sigma^gs, sigma = sum_i g_i n_s,i [1/fm^3],
     * C_s [GeV fm^(3 gs)] of either sign; pressure term -C_s gs sigma^(gs+1)/(gs+1) (stationary at the self-consistent sigma).
     * gs = 1 is SetLinearMass(C_s).
     */
    void SetPowerMass(double Cs, double gs) { m_lin = true; m_Bs = Cs; m_gs = gs; m_isSolved = false; }
    virtual bool Solve(double T, double muQ);
    virtual double Pressure() const { return PressureAt(m_sigma, m_n); }
    virtual double Density(int i) const;
    virtual double EffectiveMass(int i) const { return sqrt(M2(i, m_sigma)); }
    virtual double EffectiveChemicalPotential(int i) const { return ChemicalPotential(i) - m_h[i] * U(m_n); }
    virtual double MeanField() const { return m_sigma; }
    double VectorDensity() const { return m_n; }
    double U(double n) const { return (n > 0.) ? -m_Av * n + m_C * pow(n, m_gam) : 0.; }
    double PressureAt(double sigma, double n) const;
  private:
    double M2(int i, double sigma) const {
      if (m_lin) { double M = m_sp[i].mass - m_g[i] * m_Bs * (m_gs == 1. ? sigma : pow(sigma, m_gs)); return (M > 0.) ? M * M : -1.; }
      return m_sp[i].mass * m_sp[i].mass + m_g[i] * (-m_a * sigma + m_b * sigma * sigma);
    }
    // vector density at fixed sigma (unique: the vector field is repulsive); false if some species would condense
    bool SolveVector(double sigma, double &n) const;
    double SigmaThermal(double sigma, double n) const;
    double m_a, m_b, m_C, m_gam, m_sigma, m_n, m_Av;
    bool m_lin = false;
    double m_Bs = 0., m_gs = 1.;
    std::vector<double> m_g, m_h;
  };

  /**
   * \brief Walecka-type pion and kaon sectors with pi-K cross couplings in the scalar (mass) and density channels.
   *
   * m_i^* = m_i - Delta_a (i in sector a = pi, K),  Delta_pi = B_pp n_s^pi + B_pK n_s^K,  Delta_K = B_pK n_s^pi + B_KK n_s^K
   *   (n_s^a = scalar density of sector a; B either sign)
   * mu_i^* = mu_i - U_a,  v(n) = C nt^(g+1)/(g+1) + C_K n_K^(g+1)/(g+1),  nt = n_pi + h_K n_K,
   *   U_pi = C nt^g,  U_K = h_K C nt^g + C_K n_K^g   (n_a = number density of sector a, common power g)
   * p = sum_i p_id(T, mu_i^*; m_i^*) + C g nt^(g+1)/(g+1) + C_K g n_K^(g+1)/(g+1) - n_s^T B n_s / 2   (at the solution)
   * Limits: B_pK = h_K = 0 -> separate Walecka-type sectors; one sector -> MesonSectorScalarVector linear mode.
   * Solutions: damped Newton in (Delta_pi, Delta_K, n_pi, n_K) from several starting points, largest pressure kept.
   * Normal phase only (Solve() returns false when a species would condense).
   */
  class MesonSectorWaleckaPiK : public MesonSectorModel {
  public:
    /// B [GeV fm^3], C, C_K [GeV fm^(3g)], h_K dimensionless; species: Pions() + Kaons() (classified by pdg)
    MesonSectorWaleckaPiK(double Bpp, double C, double gamma, double BKK, double CK, double BpK, double hK,
                          const std::vector<Species> &species = std::vector<Species>());
    virtual MesonSectorModel* clone() const { return new MesonSectorWaleckaPiK(*this); }
    virtual std::string Name() const { return "Walecka-type+piK"; }
    virtual bool Solve(double T, double muQ);
    virtual double Pressure() const { return PressureAt(m_x); }
    virtual double Density(int i) const;
    virtual double EffectiveMass(int i) const { return m_sp[i].mass - m_x[m_grp[i]]; }
    virtual double EffectiveChemicalPotential(int i) const { return ChemicalPotential(i) - Potential(m_grp[i], m_x); }
    /// pion-sector scalar density at the solution [1/fm^3]
    virtual double MeanField() const { return m_x[2]; }
    double MassShift(int a) const { return m_x[a]; }
    double SectorDensity(int a) const { return m_x[2 + a]; }
  private:
    // x = (Delta_pi, Delta_K, n_pi, n_K)
    double Potential(int a, const double *x) const;
    bool Valid(const double *x) const;
    bool Map(const double *x, double *y) const;          // y = (B n_s, n) evaluated with the fields x
    double PressureAt(const double *x) const;
    bool Newton(double *x) const;
    std::vector<int> m_grp;
    double m_B[2][2], m_C, m_CK, m_hK, m_gam, m_x[4];
  };

  /// Hybrid model (Kuznietsov et al. 2021): mu_i^* = mu_i - B n^2, m_i^* = m_i - Delta with Delta = A n_s,
  /// p = sum_i p_id(T, mu_i^*; m_i^*) + 2 B n^3 / 3 - Delta^2 / (2 A).
  /// Solutions are restricted to Delta < min_i m_i. With strong attraction the condensed phase would need a larger shift
  /// (m^* < 0 at T = 0 when the condensate density exceeds m / A); Solve() then returns false (model breakdown).
  class MesonSectorHybrid : public MesonSectorModel {
  public:
    /// A: [GeV fm^3] (m^* = m - A n_s), B: [GeV fm^6] (mu^* = mu - B n^2)
    MesonSectorHybrid(double A = 0., double B = 0., const std::vector<Species> &species = Pions())
      : MesonSectorModel(species), m_A(A), m_B(B), m_n(0.), m_D(0.) {}
    virtual MesonSectorModel* clone() const { return new MesonSectorHybrid(*this); }
    virtual std::string Name() const { return "hybrid"; }
    void SetParameters(double A, double B) { m_A = A; m_B = B; m_isSolved = false; }
    virtual bool Solve(double T, double muQ);
    virtual double Pressure() const { return PressureAt(m_n, m_D, m_condensed); }
    virtual double Density(int i) const;
    virtual double EffectiveMass(int i) const { return m_sp[i].mass - m_D; }
    virtual double EffectiveChemicalPotential(int i) const { return ChemicalPotential(i) - m_B * m_n * m_n; }
    virtual double MeanField() const { return m_n; }
    /// Effective-mass shift Delta = m - m^* = A n_s [GeV]
    double MassShift() const { return m_D; }
    /// Pressure at total density n [1/fm^3] and mass shift Delta [GeV]; species jcond (if >= 0) is condensed (mu^* = m^*)
    double PressureAt(double n, double D, int jcond = -1) const;
  private:
    bool Normal(double n, double D) const;
    double Thermal(IdealGasFunctions::Quantity q, double n, double D, int jcond = -1) const;
    bool SolveDensity(double D, double &n) const;
    double m_A, m_B, m_n, m_D;
  };

  /**
   * \brief chi_n^Q (n = 1..nmax <= 4) of an ideal HRG in which the species of the given meson sectors are replaced
   *        by the interacting sectors.
   *
   * The ideal-HRG susceptibilities come from ThermalModelBase::CalculateChargeFluctuations(); the ideal contributions
   * of all species of the sectors (Particle::chi, same settings) are subtracted, and the sector results are added.
   * The species must not carry a GeneralizedDensity in the model.
   */
  std::vector<double> ChargeSusceptibilitiesHRGWithMesonSectors(ThermalModelBase *model, const std::vector<MesonSectorModel*> &sectors,
                                                                double T, int nmax = 4);

} // namespace thermalfist

#endif
