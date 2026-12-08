#include "CosmicEos/PionInteractionModels.h"

#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <stdexcept>

#include "HRGBase/IdealGasFunctions.h"
#include "HRGBase/xMath.h"

using namespace std;

namespace thermalfist {

  namespace {
    // Ideal Bose gas quantities for one state (degeneracy 1), 32-point quadratures as in EffectiveMassModel.
    // mu = m is allowed (Bose condensed species: its thermal part at mu^* = m^*).
    inline double IdQ(IdealGasFunctions::Quantity q, double T, double mu, double m) {
      return IdealGasFunctions::IdealGasQuantity(q, IdealGasFunctions::Quadratures, -1, T, mu, m, 1.);
    }

    // Brent's method on a bracket [a, b] with f(a) f(b) < 0
    double Brent(const function<double(double)> &f, double a, double b, double fa, double fb, double xtol = 1.e-15) {
      double c = a, fc = fa, d = b - a, e = d;
      for (int iter = 0; iter < 200; ++iter) {
        if (fb * fc > 0.) { c = a; fc = fa; d = e = b - a; }
        if (fabs(fc) < fabs(fb)) { a = b; b = c; c = a; fa = fb; fb = fc; fc = fa; }
        double tol = 2. * numeric_limits<double>::epsilon() * fabs(b) + 0.5 * xtol * (fabs(b) + 1.e-300);
        double m = 0.5 * (c - b);
        if (fabs(m) <= tol || fb == 0.) return b;
        if (fabs(e) >= tol && fabs(fa) > fabs(fb)) {
          double s = fb / fa, p, q;
          if (a == c) { p = 2. * m * s; q = 1. - s; }
          else { double r = fb / fc; q = fa / fc; p = s * (2. * m * q * (q - r) - (b - a) * (r - 1.)); q = (q - 1.) * (r - 1.) * (s - 1.); }
          if (p > 0.) q = -q; else p = -p;
          if (2. * p < min(3. * m * q - fabs(tol * q), fabs(e * q))) { e = d; d = p / q; }
          else { d = m; e = d; }
        }
        else { d = m; e = d; }
        a = b; fa = fb;
        b += (fabs(d) > tol) ? d : (m > 0. ? tol : -tol);
        fb = f(b);
      }
      return b;
    }

    // All roots of f on [lo, hi] restricted to the region where valid(x) holds (the normal, non-condensed phase).
    // Grid scan + Brent refinement. Where the grid crosses a boundary of the valid region (e.g. mu^* -> m^*, the onset of
    // condensation) the boundary is located by bisection and added as a scan point, so that roots lying between a
    // boundary and the nearest grid point are not missed.
    vector<double> FindRoots(const function<double(double)> &f, const function<bool(double)> &valid,
                             double lo, double hi, int ngrid) {
      vector<vector<pair<double, double>>> segs(1);   // contiguous valid segments of (x, f(x))
      auto boundary = [&](double a, double b, bool va) {  // valid(a) = va != valid(b); returns the point on the valid side
        for (int it = 0; it < 200 && fabs(b - a) > 1.e-15 * fabs(b) + 1.e-300; ++it) {
          double mid = 0.5 * (a + b);
          if (valid(mid) == va) a = mid; else b = mid;
        }
        return va ? a : b;
      };
      double xprev = lo; bool vprev = false;
      for (int k = 0; k <= ngrid; ++k) {
        double x = lo + (hi - lo) * k / ngrid;
        bool v = valid(x);
        if (k > 0 && v != vprev) {
          double xb = boundary(xprev, x, vprev);
          segs.back().push_back({xb, f(xb)});
          if (vprev) segs.emplace_back();             // leaving the valid region: close the segment
        }
        if (v) segs.back().push_back({x, f(x)});
        else if (!segs.back().empty()) segs.emplace_back();
        xprev = x; vprev = v;
      }
      vector<double> roots;
      for (auto &sg : segs)
        for (size_t i = 0; i < sg.size(); ++i) {
          if (sg[i].second == 0.) { roots.push_back(sg[i].first); continue; }
          if (i > 0 && sg[i - 1].second * sg[i].second < 0.)
            roots.push_back(Brent(f, sg[i - 1].first, sg[i].first, sg[i - 1].second, sg[i].second));
        }
      return roots;
    }

    // Non-negative real roots of B x^2 - A x - D = 0 (B >= 0)
    vector<double> QuadraticRoots(double A, double B, double D) {
      vector<double> ret;
      if (B > 0.) {
        double disc = A * A + 4. * B * D;
        if (disc < 0.) return ret;
        double s = sqrt(disc);
        for (double x : {(A - s) / (2. * B), (A + s) / (2. * B)}) if (x >= 0.) ret.push_back(x);
      }
      else if (A > 0.) {
        double x = -D / A;
        if (x >= 0.) ret.push_back(x);
      }
      return ret;
    }
  }

  // ---------------------------------------------------------------- base class

  vector<MesonSectorModel::Species> MesonSectorModel::Pions(double mpic, double mpi0) {
    return { {"pi+", 211, mpic, 1}, {"pi0", 111, mpi0, 0}, {"pi-", -211, mpic, -1} };
  }

  vector<MesonSectorModel::Species> MesonSectorModel::Kaons(double mkc, double mk0) {
    return { {"K+", 321, mkc, 1}, {"K0", 311, mk0, 0}, {"anti-K0", -311, mk0, 0}, {"K-", -321, mkc, -1} };
  }

  vector<MesonSectorModel::Species> MesonSectorModel::FromList(ThermalParticleSystem *TPS, const vector<long long> &pdgs) {
    vector<Species> ret;
    for (long long pdg : pdgs) {
      const ThermalParticle &p = TPS->ParticleByPDG(pdg);
      ret.push_back({p.Name(), pdg, p.Mass(), static_cast<int>(p.ElectricCharge())});
    }
    return ret;
  }

  MesonSectorModel::MesonSectorModel(const vector<Species> &species)
    : m_sp(species), m_T(-1.), m_muQ(0.), m_isSolved(false), m_condensed(-1), m_nBC(0.) { }

  double MesonSectorModel::ChargeDensity() const {
    double ret = 0.;
    for (int i = 0; i < Size(); ++i) ret += m_sp[i].charge * Density(i);
    return ret;
  }

  vector<double> MesonSectorModel::ChargeSusceptibilities(double T, int nmax, double h, int K) {
    int Kmin = nmax / 2 + 1;
    if (K < Kmin) K = Kmin;
    if (!Solve(T, 0.) || IsBEC())
      throw runtime_error("MesonSectorModel::ChargeSusceptibilities: " + Name() + " has no normal-phase solution at muQ = 0");
    double T3 = T * T * T * xMath::GeVtoifm3();
    for (int attempt = 0; attempt < 4; ++attempt, h *= 0.5) {
      vector<vector<double>> A(K, vector<double>(K + 1, 0.));
      bool ok = true;
      for (int k = 1; k <= K && ok; ++k) {
        double muhat = k * h;
        if (!Solve(T, muhat * T) || IsBEC()) { ok = false; break; }   // Taylor expansion only within the normal phase
        double y = ChargeDensity() / T3 / muhat;
        double x2 = muhat * muhat, pw = 1.;
        for (int j = 0; j < K; ++j) { A[k - 1][j] = pw; pw *= x2; }
        A[k - 1][K] = y;
      }
      if (!ok) continue;
      // Gauss-Jordan elimination with partial pivoting
      for (int c = 0; c < K; ++c) {
        int piv = c;
        for (int r = c + 1; r < K; ++r) if (fabs(A[r][c]) > fabs(A[piv][c])) piv = r;
        swap(A[c], A[piv]);
        for (int r = 0; r < K; ++r) {
          if (r == c) continue;
          double f = A[r][c] / A[c][c];
          for (int j = c; j <= K; ++j) A[r][j] -= f * A[c][j];
        }
      }
      vector<double> ret(nmax, 0.);
      double fact = 1.;  // (2j-1)!
      for (int j = 1; 2 * j <= nmax; ++j) {
        if (j > 1) fact *= (2. * j - 2.) * (2. * j - 1.);
        ret[2 * j - 1] = A[j - 1][K] / A[j - 1][j - 1] * fact;
      }
      Solve(T, 0.);
      return ret;
    }
    Solve(T, 0.);
    throw runtime_error("MesonSectorModel::ChargeSusceptibilities: " + Name() + " condenses too close to muQ = 0");
  }

  // ---------------------------------------------------------------- ideal

  bool MesonSectorIdeal::Solve(double T, double muQ) {
    m_T = T; m_muQ = muQ; m_condensed = -1; m_nBC = 0.;
    m_isSolved = true;
    for (int i = 0; i < Size(); ++i) if (ChemicalPotential(i) >= m_sp[i].mass) m_isSolved = false;  // ideal-gas BEC not modelled
    return m_isSolved;
  }

  double MesonSectorIdeal::Pressure() const {
    double ret = 0.;
    for (int i = 0; i < Size(); ++i) ret += IdQ(IdealGasFunctions::Pressure, m_T, ChemicalPotential(i), m_sp[i].mass);
    return ret;
  }

  double MesonSectorIdeal::Density(int i) const {
    return IdQ(IdealGasFunctions::ParticleDensity, m_T, ChemicalPotential(i), m_sp[i].mass);
  }

  // ---------------------------------------------------------------- existing Thermal-FIST EMM (ChPT), per species

  MesonSectorEMM::MesonSectorEMM(double f, const vector<Species> &species) : MesonSectorModel(species), m_f(f) { Build(); }

  MesonSectorEMM::MesonSectorEMM(const MesonSectorEMM &other) : MesonSectorModel(other), m_f(other.m_f) { m_EMM.clear(); Build(); }

  MesonSectorEMM::~MesonSectorEMM() { for (auto *e : m_EMM) delete e; m_EMM.clear(); }

  void MesonSectorEMM::Build() {
    // Same construction as CosmicEoS::SetPionsInteracting()/SetKaonsInteracting(): EffectiveMassModel + EMMFieldPressureChPT(m_i, f)
    for (auto *e : m_EMM) delete e;
    m_EMM.clear();
    for (const Species &s : m_sp) {
      ThermalParticle part(true, s.name, s.pdg, 1.0, -1, s.mass, 0, 0, s.charge);
      m_EMM.push_back(new EffectiveMassModel(part, new EMMFieldPressureChPT(s.mass, m_f)));
    }
    m_isSolved = false;
  }

  void MesonSectorEMM::SetF(double f) { m_f = f; Build(); }

  bool MesonSectorEMM::Solve(double T, double muQ) {
    m_T = T; m_muQ = muQ; m_condensed = -1; m_nBC = 0.;
    for (int i = 0; i < Size(); ++i) {
      m_EMM[i]->SetParameters(T, ChemicalPotential(i));
      m_EMM[i]->SolveMeff();
      if (!(m_EMM[i]->Meff() == m_EMM[i]->Meff())) return (m_isSolved = false);
      if (m_EMM[i]->IsBECPhase() && m_condensed < 0) {
        // EffectiveMassModel: m* = mu in the BEC phase; condensate = total density - thermal density at m*
        m_condensed = i;
        m_nBC = m_EMM[i]->Density() - IdQ(IdealGasFunctions::ParticleDensity, T, ChemicalPotential(i), m_EMM[i]->Meff());
      }
    }
    return (m_isSolved = true);
  }

  double MesonSectorEMM::Pressure() const {
    double ret = 0.;
    for (auto *e : m_EMM) ret += e->Pressure();
    return ret;
  }

  double MesonSectorEMM::Density(int i) const { return m_EMM[i]->Density(); }

  double MesonSectorEMM::EffectiveMass(int i) const { return m_EMM[i]->Meff(); }

  // ---------------------------------------------------------------- scalar mean field: M^2 = m^2 - a sigma + b sigma^2

  bool MesonSectorScalarMeanField::Normal(double sigma) const {
    // no condensation: M_i > mu_i for every species (mu_i < 0 never condenses)
    for (int i = 0; i < Size(); ++i) {
      double M2i = M2(i, sigma), mu = ChemicalPotential(i);
      if (M2i <= 0.) return false;
      if (mu > 0. && M2i <= mu * mu * (1. + 1.e-12)) return false;
    }
    return true;
  }

  double MesonSectorScalarMeanField::SigmaThermal(double sigma) const {
    // <phi_i^2>_th = int d^3k/(2pi)^3 n_k / omega_k = n_s,i / M_i ; converted from 1/fm^3/GeV to GeV^2
    double ret = 0.;
    for (int i = 0; i < Size(); ++i) {
      double M = sqrt(M2(i, sigma));
      ret += m_g[i] * IdQ(IdealGasFunctions::ScalarDensity, m_T, ChemicalPotential(i), M) / M / xMath::GeVtoifm3();
    }
    return ret;
  }

  double MesonSectorScalarMeanField::PressureAt(double sigma) const {
    double ret = (-m_a * sigma * sigma / 4. + m_b * sigma * sigma * sigma / 3.) * xMath::GeVtoifm3();
    for (int i = 0; i < Size(); ++i) ret += IdQ(IdealGasFunctions::Pressure, m_T, ChemicalPotential(i), sqrt(M2(i, sigma)));
    return ret;
  }

  bool MesonSectorScalarMeanField::Solve(double T, double muQ) {
    m_T = T; m_muQ = muQ;
    struct Cand { double sigma; int j; double nBC; double p; };
    vector<Cand> cands;
    // (i) normal-phase solutions: sigma = sigma_th(sigma)
    auto f = [this](double s) { return GapFunction(s); };
    auto v = [this](double s) { return Normal(s); };
    double sid = 0.;
    for (int i = 0; i < Size(); ++i) {
      double m = m_sp[i].mass, mu = ChemicalPotential(i);
      if (mu < m) sid += fabs(m_g[i]) * IdQ(IdealGasFunctions::ScalarDensity, T, mu, m) / m / xMath::GeVtoifm3();
    }
    double hi = 3. * sid + 1.e-8;
    for (int it = 0; it < 40 && (!Normal(hi) || f(hi) < 0.); ++it) hi *= 2.;
    for (double s : FindRoots(f, v, 0., hi, 48)) cands.push_back({s, -1, 0., PressureAt(s)});
    // (ii) Bose-condensed solutions: M_j(sigma) = mu_j for the species j (mu_j > 0, g_j > 0) that condenses first,
    //      i.e. with the largest required shift D_j = (mu_j^2 - m_j^2) / g_j of Phi(sigma) = -a sigma + b sigma^2
    int j = -1;
    for (int i = 0; i < Size(); ++i) {
      double mu = ChemicalPotential(i);
      if (mu <= 0. || m_g[i] <= 0.) continue;
      if (j < 0 || (mu * mu - m_sp[i].mass * m_sp[i].mass) / m_g[i] > (pow(ChemicalPotential(j), 2) - pow(m_sp[j].mass, 2)) / m_g[j]) j = i;
    }
    if (j >= 0) {
      double muj = ChemicalPotential(j), D = (muj * muj - m_sp[j].mass * m_sp[j].mass) / m_g[j];   // required Phi(sigma) = D
      for (double s : QuadraticRoots(m_a, m_b, D)) {
        double sth = 0., p = (-m_a * s * s / 4. + m_b * s * s * s / 3.) * xMath::GeVtoifm3();
        bool ok = true;
        for (int i = 0; i < Size(); ++i) {
          double M2i = m_sp[i].mass * m_sp[i].mass + m_g[i] * D, mu = ChemicalPotential(i);
          if (i != j && (M2i <= 0. || !(sqrt(M2i) > mu))) { ok = false; break; }
          double M = (i == j) ? muj : sqrt(M2i);
          sth += m_g[i] * IdQ(IdealGasFunctions::ScalarDensity, T, mu, M) / M / xMath::GeVtoifm3();
          p += IdQ(IdealGasFunctions::Pressure, T, mu, M);
        }
        // sigma_BC >= 0. Within ~1e-10 GeV of a second-order onset the Bose singularity of the thermal part makes sigma_BC and the
        // normal-phase gap function change abruptly; a relative tolerance of 1e-7 (sigma_BC clamped to 0) keeps a solution there.
        if (!ok || s - sth < -1.e-7 * s) continue;
        cands.push_back({s, j, muj * max(s - sth, 0.) / m_g[j] * xMath::GeVtoifm3(), p});   // n_BC = mu_j sigma_BC / g_j  [1/fm^3]
      }
    }
    if (cands.empty()) { m_condensed = -1; m_nBC = 0.; return (m_isSolved = false); }
    // equilibrium: the self-consistent solution with the largest pressure
    size_t best = 0;
    for (size_t k = 1; k < cands.size(); ++k) if (cands[k].p > cands[best].p) best = k;
    m_sigma = cands[best].sigma; m_condensed = cands[best].j; m_nBC = cands[best].nBC;
    return (m_isSolved = true);
  }

  double MesonSectorScalarMeanField::Pressure() const {
    double s = m_sigma, ret = (-m_a * s * s / 4. + m_b * s * s * s / 3.) * xMath::GeVtoifm3();
    for (int i = 0; i < Size(); ++i) ret += IdQ(IdealGasFunctions::Pressure, m_T, ChemicalPotential(i), (i == m_condensed) ? ChemicalPotential(i) : sqrt(M2(i, s)));
    return ret;
  }

  double MesonSectorScalarMeanField::Density(int i) const {
    double M = (i == m_condensed) ? ChemicalPotential(i) : sqrt(M2(i, m_sigma));
    return IdQ(IdealGasFunctions::ParticleDensity, m_T, ChemicalPotential(i), M) + ((i == m_condensed) ? m_nBC : 0.);
  }

  // ---------------------------------------------------------------- Skyrme-like mean field: U(n) = -A n + B n^2

  bool MesonSectorSkyrme::Normal(double n) const {
    double u = U(n);
    for (int i = 0; i < Size(); ++i) if (ChemicalPotential(i) - u >= m_sp[i].mass * (1. - 1.e-12)) return false;
    return true;
  }

  double MesonSectorSkyrme::DensityThermal(double n) const {
    double u = U(n), ret = 0.;
    for (int i = 0; i < Size(); ++i) ret += IdQ(IdealGasFunctions::ParticleDensity, m_T, ChemicalPotential(i) - u, m_sp[i].mass);
    return ret;
  }

  double MesonSectorSkyrme::PressureAt(double n) const {
    // p = sum_i p_id(T, mu_i - U(n)) + int_0^n n' U'(n') dn' = sum_i p_id - A n^2/2 + 2 B n^3/3
    double u = U(n), ret = -m_A * n * n / 2. + 2. * m_B * n * n * n / 3.;
    for (int i = 0; i < Size(); ++i) ret += IdQ(IdealGasFunctions::Pressure, m_T, min(ChemicalPotential(i) - u, m_sp[i].mass), m_sp[i].mass);
    return ret;
  }

  bool MesonSectorSkyrme::Solve(double T, double muQ) {
    m_T = T; m_muQ = muQ;
    struct Cand { double n; int j; double nBC; double p; };
    vector<Cand> cands;
    // (i) normal-phase solutions: n = n_th(n)
    auto f = [this](double n) { return GapFunction(n); };
    auto v = [this](double n) { return Normal(n); };
    double nid = 0.;
    for (int i = 0; i < Size(); ++i) if (ChemicalPotential(i) < m_sp[i].mass) nid += IdQ(IdealGasFunctions::ParticleDensity, T, ChemicalPotential(i), m_sp[i].mass);
    double hi = 3. * nid + 1.e-8;
    for (int it = 0; it < 40 && (!Normal(hi) || f(hi) < 0.); ++it) hi *= 2.;
    for (double n : FindRoots(f, v, 0., hi, 48)) cands.push_back({n, -1, 0., PressureAt(n)});
    // (ii) Bose-condensed solutions: species j with the largest mu_j - m_j has mu_j - U(n) = m_j
    int j = 0;
    for (int i = 1; i < Size(); ++i) if (ChemicalPotential(i) - m_sp[i].mass > ChemicalPotential(j) - m_sp[j].mass) j = i;
    double D = ChemicalPotential(j) - m_sp[j].mass;   // required U(n) = D
    for (double n : QuadraticRoots(m_A, m_B, D)) {
      double nth = 0.;
      for (int i = 0; i < Size(); ++i) nth += IdQ(IdealGasFunctions::ParticleDensity, T, (i == j) ? m_sp[i].mass : ChemicalPotential(i) - D, m_sp[i].mass);
      if (n - nth < -1.e-7 * n) continue;   // n_BC >= 0; tolerance (clamped to 0) for the Bose singularity right at the onset
      double p = -m_A * n * n / 2. + 2. * m_B * n * n * n / 3.;
      for (int i = 0; i < Size(); ++i) p += IdQ(IdealGasFunctions::Pressure, T, (i == j) ? m_sp[i].mass : ChemicalPotential(i) - D, m_sp[i].mass);
      cands.push_back({n, j, max(n - nth, 0.), p});
    }
    if (cands.empty()) { m_condensed = -1; m_nBC = 0.; return (m_isSolved = false); }
    size_t best = 0;
    for (size_t k = 1; k < cands.size(); ++k) if (cands[k].p > cands[best].p) best = k;
    m_n = cands[best].n; m_condensed = cands[best].j; m_nBC = cands[best].nBC;
    return (m_isSolved = true);
  }

  // ---------------------------------------------------------------- quantum van der Waals sector

  bool MesonSectorVDW::Sums(double shift, double &Nst, double &Pst) const {
    Nst = Pst = 0.;
    for (int i = 0; i < Size(); ++i) {
      double mu = ChemicalPotential(i) + shift;
      if (mu >= m_sp[i].mass) return false;
      Nst += IdQ(IdealGasFunctions::ParticleDensity, m_T, mu, m_sp[i].mass);
      Pst += IdQ(IdealGasFunctions::Pressure, m_T, mu, m_sp[i].mass);
    }
    return true;
  }

  bool MesonSectorVDW::Solve(double T, double muQ) {
    m_T = T; m_muQ = muQ; m_condensed = -1; m_nBC = 0.;
    double dmax = 1.e300;                                    // shift at which the first species would condense
    for (int i = 0; i < Size(); ++i) dmax = min(dmax, m_sp[i].mass - ChemicalPotential(i));
    double hi = dmax - 1.e-12 * max(1., fabs(dmax));
    double N, P;
    if (!Sums(hi, N, P)) return (m_isSolved = false);
    // shift s = -b P^*(s) + 2 a n(s) >= -b P^*(s) >= -b P^*(hi): bracket [lo, hi]
    double lo = -m_b * P - 1.e-9;
    auto f = [&](double s) { double Ns, Ps; Sums(s, Ns, Ps); return s + m_b * Ps - 2. * m_a * Ns / (1. + m_b * Ns); };
    auto v = [&](double s) { double Ns, Ps; return s <= hi && Sums(s, Ns, Ps); };
    bool found = false; double pbest = 0.;
    for (double s : FindRoots(f, v, lo, hi, 64)) {
      Sums(s, N, P);
      double n = N / (1. + m_b * N), p = P - m_a * n * n;
      if (!found || p > pbest) { pbest = p; m_shift = s; m_Nst = N; m_Pst = P; found = true; }
    }
    return (m_isSolved = found);
  }

  double MesonSectorVDW::Density(int i) const {
    return IdQ(IdealGasFunctions::ParticleDensity, m_T, ChemicalPotential(i) + m_shift, m_sp[i].mass) / (1. + m_b * m_Nst);
  }

  double MesonSectorSkyrme::Pressure() const { return PressureAt(m_n); }

  double MesonSectorSkyrme::Density(int i) const {
    double mustar = (i == m_condensed) ? m_sp[i].mass : ChemicalPotential(i) - U(m_n);
    return IdQ(IdealGasFunctions::ParticleDensity, m_T, mustar, m_sp[i].mass) + ((i == m_condensed) ? m_nBC : 0.);
  }

  // ---------------------------------------------------------------- Skyrme pi and K sectors + pi-K cross terms

  namespace {
    vector<MesonSectorModel::Species> PionsKaons() {
      vector<MesonSectorModel::Species> v = MesonSectorModel::Pions(), k = MesonSectorModel::Kaons();
      v.insert(v.end(), k.begin(), k.end());
      return v;
    }
    int PiKGroup(const MesonSectorModel::Species &sp) {
      long long a = llabs(sp.pdg);
      if (a == 211 || a == 111) return 0;
      if (a == 321 || a == 311) return 1;
      throw invalid_argument("pi-K sector: species " + sp.name + " is neither a pion nor a kaon");
    }
    // solve the linear system J dx = r (n <= 4) by Gaussian elimination with partial pivoting; false if singular
    bool LinSolve(int n, double J[4][4], double *r, double *dx) {
      double M[4][5];
      for (int i = 0; i < n; ++i) { for (int j = 0; j < n; ++j) M[i][j] = J[i][j]; M[i][n] = r[i]; }
      for (int c = 0; c < n; ++c) {
        int piv = c;
        for (int i = c + 1; i < n; ++i) if (fabs(M[i][c]) > fabs(M[piv][c])) piv = i;
        if (M[piv][c] == 0.) return false;
        for (int j = 0; j <= n; ++j) swap(M[c][j], M[piv][j]);
        for (int i = 0; i < n; ++i) {
          if (i == c) continue;
          double f = M[i][c] / M[c][c];
          for (int j = c; j <= n; ++j) M[i][j] -= f * M[c][j];
        }
      }
      for (int i = 0; i < n; ++i) dx[i] = M[i][n] / M[i][i];
      return true;
    }
  }

  MesonSectorSkyrmePiK::MesonSectorSkyrmePiK(double Api, double Bpi, double AK, double BK, double G, const vector<Species> &species, double X)
    : MesonSectorModel(species.empty() ? PionsKaons() : species), m_G(G), m_X(X) {
    m_A[0] = Api; m_B[0] = Bpi; m_A[1] = AK; m_B[1] = BK;
    for (int c = 0; c < 2; ++c) m_n[c] = m_n3[c] = m_W[c] = m_S[c] = 0.;
    for (int i = 0; i < Size(); ++i) {
      int c = PiKGroup(m_sp[i]);
      m_grp.push_back(c);
      m_t.push_back(c == 0 ? m_sp[i].charge : m_sp[i].charge - 0.5 * (m_sp[i].pdg > 0 ? 1. : -1.));   // kaons: I3 = Q - S/2
    }
  }

  double MesonSectorSkyrmePiK::LOCoupling(double f) { return 1. / (2. * f * f) / xMath::GeVtoifm3(); }

  bool MesonSectorSkyrmePiK::SolveSector(int c, double S, double W, double &n, double &p) const {
    auto U = [&](double x) { return -m_A[c] * x + m_B[c] * x * x + S; };
    auto valid = [&](double x) {
      for (int i = 0; i < Size(); ++i) if (m_grp[i] == c && ChemicalPotential(i) - U(x) - m_t[i] * W >= m_sp[i].mass * (1. - 1.e-12)) return false;
      return true;
    };
    auto th = [&](double x) {
      double r = 0.;
      for (int i = 0; i < Size(); ++i) if (m_grp[i] == c) r += IdQ(IdealGasFunctions::ParticleDensity, m_T, ChemicalPotential(i) - U(x) - m_t[i] * W, m_sp[i].mass);
      return r;
    };
    auto f = [&](double x) { return x - th(x); };
    double nid = 0.;
    for (int i = 0; i < Size(); ++i) if (m_grp[i] == c) nid += IdQ(IdealGasFunctions::ParticleDensity, m_T, 0., m_sp[i].mass);
    double hi = 4. * nid + 1.e-6;
    for (int it = 0; it < 40 && (!valid(hi) || f(hi) < 0.); ++it) hi *= 2.;
    bool found = false;
    for (double x : FindRoots(f, valid, 0., hi, 48)) {
      double pp = -m_A[c] * x * x / 2. + 2. * m_B[c] * x * x * x / 3.;
      for (int i = 0; i < Size(); ++i) if (m_grp[i] == c) pp += IdQ(IdealGasFunctions::Pressure, m_T, ChemicalPotential(i) - U(x) - m_t[i] * W, m_sp[i].mass);
      if (!found || pp > p) { n = x; p = pp; found = true; }
    }
    return found;
  }

  bool MesonSectorSkyrmePiK::Inner(const double *x, double *xnew) {
    // external potentials from the trial densities, then each sector self-consistently in its own isoscalar field
    m_W[0] = m_G * x[1]; m_W[1] = m_G * x[0];
    m_S[0] = -m_X * x[3]; m_S[1] = -m_X * x[2];
    double ps;
    for (int c = 0; c < 2; ++c) if (!SolveSector(c, m_S[c], m_W[c], m_n[c], ps)) return false;
    xnew[0] = xnew[1] = 0.;
    for (int i = 0; i < Size(); ++i) {
      int c = m_grp[i];
      xnew[c] += m_t[i] * IdQ(IdealGasFunctions::ParticleDensity, m_T, ChemicalPotential(i) - (-m_A[c] * m_n[c] + m_B[c] * m_n[c] * m_n[c] + m_S[c]) - m_t[i] * m_W[c], m_sp[i].mass);
    }
    xnew[2] = m_n[0]; xnew[3] = m_n[1];
    return true;
  }

  bool MesonSectorSkyrmePiK::Solve(double T, double muQ) {
    m_T = T; m_muQ = muQ; m_condensed = -1; m_nBC = 0.;
    // unknowns x = (n3_pi, n3_K, n_pi, n_K); start from the solution without cross terms
    double x[4] = {0., 0., 0., 0.}, y[4];
    { double G = m_G, X = m_X; m_G = m_X = 0.; bool ok = Inner(x, y); m_G = G; m_X = X; if (!ok) return (m_isSolved = false); }
    for (int k = 0; k < 4; ++k) x[k] = y[k];
    const int n = (m_X != 0.) ? 4 : 2;            // without the isoscalar term the sector densities need no outer iteration
    bool conv = false;
    for (int it = 0; it < 80 && !conv; ++it) {
      if (!Inner(x, y)) return (m_isSolved = false);
      double r[4], J[4][4], dx[4];
      double scale = 1.e-12 + fabs(m_n[0]) + fabs(m_n[1]), res = 0.;
      for (int k = 0; k < n; ++k) { r[k] = y[k] - x[k]; res += fabs(r[k]); }
      if (n == 2) { x[2] = y[2]; x[3] = y[3]; }
      if (res < 1.e-14 * scale) { conv = true; break; }
      for (int k = 0; k < n; ++k) {
        double xs[4] = {x[0], x[1], x[2], x[3]}, ys[4], h = 1.e-7 * scale;
        xs[k] += h;
        if (!Inner(xs, ys)) return (m_isSolved = false);
        for (int l = 0; l < n; ++l) J[l][k] = ((ys[l] - xs[l]) - r[l]) / h;
      }
      for (int k = 0; k < n; ++k) r[k] = -r[k];
      if (!LinSolve(n, J, r, dx)) return (m_isSolved = false);
      // damped step: keep densities non-negative
      double lam = 1.;
      for (int k = 2; k < n; ++k) while (x[k] + lam * dx[k] < 0. && lam > 1.e-6) lam *= 0.5;
      for (int k = 0; k < n; ++k) x[k] += lam * dx[k];
    }
    if (!conv) return (m_isSolved = false);
    if (!Inner(x, y)) return (m_isSolved = false);
    m_n3[0] = x[0]; m_n3[1] = x[1];
    return (m_isSolved = true);
  }

  double MesonSectorSkyrmePiK::Pressure() const {
    double ret = m_G * m_n3[0] * m_n3[1] - m_X * m_n[0] * m_n[1];
    for (int c = 0; c < 2; ++c) ret += -m_A[c] * m_n[c] * m_n[c] / 2. + 2. * m_B[c] * m_n[c] * m_n[c] * m_n[c] / 3.;
    for (int i = 0; i < Size(); ++i) ret += IdQ(IdealGasFunctions::Pressure, m_T, ChemicalPotential(i) - Potential(i), m_sp[i].mass);
    return ret;
  }

  double MesonSectorSkyrmePiK::Density(int i) const {
    return IdQ(IdealGasFunctions::ParticleDensity, m_T, ChemicalPotential(i) - Potential(i), m_sp[i].mass);
  }

  // ---------------------------------------------------------------- scalar fields for pi and K + bilinear pi-K coupling

  MesonSectorScalarMeanFieldPiK::MesonSectorScalarMeanFieldPiK(double a, double b, double aK, double bK, double c, const vector<Species> &species)
    : MesonSectorModel(species.empty() ? PionsKaons() : species), m_c(c) {
    m_a[0] = a; m_b[0] = b; m_a[1] = aK; m_b[1] = bK; m_s[0] = m_s[1] = 0.;
    for (int i = 0; i < Size(); ++i) m_grp.push_back(PiKGroup(m_sp[i]));
  }

  double MesonSectorScalarMeanFieldPiK::M2(int i, double spi, double sK) const {
    int g = m_grp[i]; double s = (g == 0) ? spi : sK, o = (g == 0) ? sK : spi;
    return m_sp[i].mass * m_sp[i].mass - m_a[g] * s + m_b[g] * s * s - m_c * o;
  }

  bool MesonSectorScalarMeanFieldPiK::Normal(double spi, double sK) const {
    for (int i = 0; i < Size(); ++i) {
      double M2i = M2(i, spi, sK), mu = ChemicalPotential(i);
      if (M2i <= 0.) return false;
      if (mu > 0. && M2i <= mu * mu * (1. + 1.e-12)) return false;
    }
    return true;
  }

  double MesonSectorScalarMeanFieldPiK::SigmaThermal(int c, double spi, double sK) const {
    double ret = 0.;
    for (int i = 0; i < Size(); ++i) {
      if (m_grp[i] != c) continue;
      double M = sqrt(M2(i, spi, sK));
      ret += IdQ(IdealGasFunctions::ScalarDensity, m_T, ChemicalPotential(i), M) / M / xMath::GeVtoifm3();
    }
    return ret;
  }

  double MesonSectorScalarMeanFieldPiK::PressureAt(double spi, double sK) const {
    double ret = (-m_a[0] * spi * spi / 4. + m_b[0] * spi * spi * spi / 3. - m_a[1] * sK * sK / 4. + m_b[1] * sK * sK * sK / 3.
                  - 0.5 * m_c * spi * sK) * xMath::GeVtoifm3();
    for (int i = 0; i < Size(); ++i) ret += IdQ(IdealGasFunctions::Pressure, m_T, ChemicalPotential(i), sqrt(M2(i, spi, sK)));
    return ret;
  }

  bool MesonSectorScalarMeanFieldPiK::Newton(double &spi, double &sK) const {
    auto F = [&](double x, double y, double *r) {
      if (!Normal(x, y)) return false;
      r[0] = x - SigmaThermal(0, x, y); r[1] = y - SigmaThermal(1, x, y);
      return true;
    };
    double r[2];
    if (!F(spi, sK, r)) return false;
    for (int it = 0; it < 100; ++it) {
      double scale = 1.e-12 + fabs(spi) + fabs(sK);
      if (fabs(r[0]) + fabs(r[1]) < 1.e-13 * scale) return true;
      double J[4][4], rr[2], d[2], ra[2];
      for (int k = 0; k < 2; ++k) {
        double h = 1.e-7 * scale, x = spi + (k == 0 ? h : 0.), y = sK + (k == 1 ? h : 0.);
        if (!F(x, y, ra)) { h = -h; x = spi + (k == 0 ? h : 0.); y = sK + (k == 1 ? h : 0.); if (!F(x, y, ra)) return false; }
        J[0][k] = (ra[0] - r[0]) / h; J[1][k] = (ra[1] - r[1]) / h;
      }
      rr[0] = -r[0]; rr[1] = -r[1];
      if (!LinSolve(2, J, rr, d)) return false;
      // damped step: stay in the normal phase and reduce the residual
      double lam = 1., rn[2], old = fabs(r[0]) + fabs(r[1]);
      bool ok = false;
      for (int k = 0; k < 40; ++k, lam *= 0.5) {
        if (F(spi + lam * d[0], sK + lam * d[1], rn) && fabs(rn[0]) + fabs(rn[1]) < old * (1. - 1.e-4 * lam)) { ok = true; break; }
      }
      if (!ok) return false;
      spi += lam * d[0]; sK += lam * d[1]; r[0] = rn[0]; r[1] = rn[1];
    }
    return false;
  }

  bool MesonSectorScalarMeanFieldPiK::Solve(double T, double muQ) {
    m_T = T; m_muQ = muQ; m_condensed = -1; m_nBC = 0.;
    // decoupled (c = 0) solutions of each sector: all roots on a grid
    vector<double> roots[2];
    for (int g = 0; g < 2; ++g) {
      auto sig = [&](double s) { return (g == 0) ? SigmaThermal(0, s, 0.) : SigmaThermal(1, 0., s); };
      auto valid = [&](double s) {
        for (int i = 0; i < Size(); ++i) {
          if (m_grp[i] != g) continue;
          double M2i = m_sp[i].mass * m_sp[i].mass - m_a[g] * s + m_b[g] * s * s, mu = ChemicalPotential(i);
          if (M2i <= 0. || (mu > 0. && M2i <= mu * mu * (1. + 1.e-12))) return false;
        }
        return true;
      };
      auto f = [&](double s) { return s - sig(s); };
      double hi = 3. * sig(0.) + 1.e-8;
      for (int it = 0; it < 40 && (!valid(hi) || f(hi) < 0.); ++it) hi *= 2.;
      roots[g] = FindRoots(f, valid, 0., hi, 48);
      if (roots[g].empty()) roots[g].push_back(sig(0.));
    }
    bool found = false; double pbest = 0.;
    for (double s0 : roots[0]) for (double s1 : roots[1]) {
      double x = s0, y = s1;
      if (!Newton(x, y)) continue;
      double p = PressureAt(x, y);
      if (!found || p > pbest) { pbest = p; m_s[0] = x; m_s[1] = y; found = true; }
    }
    return (m_isSolved = found);
  }

  double MesonSectorScalarMeanFieldPiK::Density(int i) const {
    return IdQ(IdealGasFunctions::ParticleDensity, m_T, ChemicalPotential(i), sqrt(M2(i, m_s[0], m_s[1])));
  }

  // ---------------------------------------------------------------- scalar (effective mass) + vector (power-law repulsion)

  MesonSectorScalarVector::MesonSectorScalarVector(double a, double b, double C, double gamma, const vector<Species> &species,
                                                   const vector<double> &g, const vector<double> &h, double Av)
    : MesonSectorModel(species), m_a(a), m_b(b), m_C(C), m_gam(gamma), m_sigma(0.), m_n(0.), m_Av(Av), m_g(g), m_h(h) {
    if (m_g.size() != m_sp.size()) m_g.assign(m_sp.size(), 1.);
    if (m_h.size() != m_sp.size()) m_h.assign(m_sp.size(), 1.);
  }

  bool MesonSectorScalarVector::SolveVector(double sigma, double &n) const {
    if (m_Av > 0. || m_C < 0.) {
      // attractive vector channel (linear term A_v > 0 or C < 0): the vector density equation can have several roots
      // -> all roots, largest pressure
      for (int i = 0; i < Size(); ++i) {
        double M2i = M2(i, sigma);
        if (M2i <= 0.) return false;
        if (m_h[i] == 0. && ChemicalPotential(i) >= sqrt(M2i)) return false;
      }
      auto valid = [&](double x) {
        for (int i = 0; i < Size(); ++i) if (m_h[i] != 0. && ChemicalPotential(i) - m_h[i] * U(x) >= sqrt(M2(i, sigma)) * (1. - 1.e-12)) return false;
        return true;
      };
      auto th = [&](double x) {
        double r = 0.;
        for (int i = 0; i < Size(); ++i) if (m_h[i] != 0.) r += m_h[i] * IdQ(IdealGasFunctions::ParticleDensity, m_T, ChemicalPotential(i) - m_h[i] * U(x), sqrt(M2(i, sigma)));
        return r;
      };
      auto f = [&](double x) { return x - th(x); };
      double nid = 0.;
      for (int i = 0; i < Size(); ++i) if (m_h[i] != 0.) nid += IdQ(IdealGasFunctions::ParticleDensity, m_T, 0., m_sp[i].mass);
      double hi = 4. * nid + 1.e-6;
      if (m_C < 0. || m_C == 0.) {
        // purely attractive vector channel: the valid region ends where a vector species would condense; scan up to that point
        double lo = 0.; hi = max(nid, 1.e-4);
        if (!valid(0.)) return false;
        int it = 0;
        while (valid(hi) && it++ < 60) { lo = hi; hi *= 2.; }
        if (valid(hi)) hi = 4. * hi;            // no boundary found (vector field never wins): plain range
        else { for (int k = 0; k < 80; ++k) { double mid = 0.5 * (lo + hi); if (valid(mid)) lo = mid; else hi = mid; } hi = lo; }
      }
      else for (int it = 0; it < 40 && (!valid(hi) || f(hi) < 0.); ++it) hi *= 2.;
      bool found = false; double pb = 0.;
      for (double x : FindRoots(f, valid, 0., hi, 64)) {
        double pp = PressureAt(sigma, x);
        if (!found || pp > pb) { pb = pp; n = x; found = true; }
      }
      return found;
    }
    // validity: M_i^2 > 0; species outside the vector field must not condense; vector species need U(n) > mu_i - M_i
    double nlo = 0.;
    for (int i = 0; i < Size(); ++i) {
      double M2i = M2(i, sigma);
      if (M2i <= 0.) return false;
      double d = ChemicalPotential(i) - sqrt(M2i);
      if (d < 0.) continue;
      if (m_h[i] == 0. || m_C <= 0.) return false;
      nlo = max(nlo, pow(d / (m_h[i] * m_C), 1. / m_gam) * (1. + 1.e-12));
    }
    auto th = [&](double x) {
      double r = 0.;
      for (int i = 0; i < Size(); ++i) if (m_h[i] != 0.) r += m_h[i] * IdQ(IdealGasFunctions::ParticleDensity, m_T, ChemicalPotential(i) - m_h[i] * U(x), sqrt(M2(i, sigma)));
      return r;
    };
    auto f = [&](double x) { return x - th(x); };
    double flo = f(nlo);
    if (flo >= 0.) { n = nlo; return flo == 0. || nlo == 0.; }   // no root above the condensation boundary (or no vector species)
    double hi = max(2. * nlo, 1.e-3), fhi = f(hi);
    for (int it = 0; it < 80 && fhi < 0.; ++it) { hi *= 2.; fhi = f(hi); }
    if (fhi < 0.) return false;
    n = Brent(f, nlo, hi, flo, fhi);
    return true;
  }

  double MesonSectorScalarVector::SigmaThermal(double sigma, double n) const {
    double ret = 0.;
    for (int i = 0; i < Size(); ++i) {
      if (m_g[i] == 0.) continue;
      double M = sqrt(M2(i, sigma));
      double ns = IdQ(IdealGasFunctions::ScalarDensity, m_T, ChemicalPotential(i) - m_h[i] * U(n), M);
      ret += m_lin ? m_g[i] * ns : m_g[i] * ns / M / xMath::GeVtoifm3();   // linear mode: scalar density [1/fm^3]
    }
    return ret;
  }

  double MesonSectorScalarVector::PressureAt(double sigma, double n) const {
    double ret = m_lin ? (m_gs == 1. ? -m_Bs * sigma * sigma / 2. : -m_Bs * m_gs * pow(sigma, m_gs + 1.) / (m_gs + 1.))
                       : (-m_a * sigma * sigma / 4. + m_b * sigma * sigma * sigma / 3.) * xMath::GeVtoifm3();
    if (n > 0.) ret += -m_Av * n * n / 2. + m_C * m_gam * pow(n, m_gam + 1.) / (m_gam + 1.);
    for (int i = 0; i < Size(); ++i) ret += IdQ(IdealGasFunctions::Pressure, m_T, ChemicalPotential(i) - m_h[i] * U(n), sqrt(M2(i, sigma)));
    return ret;
  }

  bool MesonSectorScalarVector::Solve(double T, double muQ) {
    m_T = T; m_muQ = muQ; m_condensed = -1; m_nBC = 0.;
    double cn = 0., cs = -1.; bool cok = false;   // cache of the inner (vector) solution
    auto inner = [&](double s, double &n) { if (s != cs) { cs = s; cok = SolveVector(s, cn); } n = cn; return cok; };
    auto valid = [&](double s) { double n; return inner(s, n); };
    auto f = [&](double s) { double n; inner(s, n); return s - SigmaThermal(s, n); };
    // scan range: well above the ideal-gas value of sigma
    double sid = 0.;
    for (int i = 0; i < Size(); ++i) {
      double m = m_sp[i].mass, mu = ChemicalPotential(i);
      if (mu < m) sid += fabs(m_g[i]) * IdQ(IdealGasFunctions::ScalarDensity, T, mu, m) / (m_lin ? 1. : m * xMath::GeVtoifm3());
    }
    double hi = 3. * sid + 1.e-8, smax = 1.e300;
    if (m_lin) for (int i = 0; i < Size(); ++i) if (m_g[i] * m_Bs > 0.) smax = min(smax, pow(m_sp[i].mass / (m_g[i] * m_Bs), 1. / m_gs));   // M_i -> 0
    for (int it = 0; it < 40 && hi < smax && (!valid(hi) || f(hi) < 0.); ++it) hi *= 2.;
    hi = min(hi, smax * (1. - 1.e-9));
    bool found = false; double pbest = 0.;
    for (double s : FindRoots(f, valid, 0., hi, 48)) {
      double n; if (!inner(s, n)) continue;
      double p = PressureAt(s, n);
      if (!found || p > pbest) { pbest = p; m_sigma = s; m_n = n; found = true; }
    }
    return (m_isSolved = found);
  }

  double MesonSectorScalarVector::Density(int i) const {
    return IdQ(IdealGasFunctions::ParticleDensity, m_T, ChemicalPotential(i) - m_h[i] * U(m_n), sqrt(M2(i, m_sigma)));
  }

  // ---------------------------------------------------------------- Walecka-type pi and K sectors with pi-K cross couplings

  MesonSectorWaleckaPiK::MesonSectorWaleckaPiK(double Bpp, double C, double gamma, double BKK, double CK, double BpK, double hK,
                                               const vector<Species> &species)
    : MesonSectorModel(species.empty() ? PionsKaons() : species), m_C(C), m_CK(CK), m_hK(hK), m_gam(gamma) {
    m_B[0][0] = Bpp; m_B[1][1] = BKK; m_B[0][1] = m_B[1][0] = BpK;
    for (int k = 0; k < 4; ++k) m_x[k] = 0.;
    for (int i = 0; i < Size(); ++i) m_grp.push_back(PiKGroup(m_sp[i]));
  }

  double MesonSectorWaleckaPiK::Potential(int a, const double *x) const {
    double nt = x[2] + m_hK * x[3], ut = (nt > 0. && m_C != 0.) ? m_C * pow(nt, m_gam) : 0.;
    if (a == 0) return ut;
    return m_hK * ut + ((x[3] > 0. && m_CK != 0.) ? m_CK * pow(x[3], m_gam) : 0.);
  }

  bool MesonSectorWaleckaPiK::Valid(const double *x) const {
    if (x[2] < 0. || x[3] < 0.) return false;
    for (int i = 0; i < Size(); ++i) {
      double ms = m_sp[i].mass - x[m_grp[i]];
      if (ms <= 0.) return false;
      if (ChemicalPotential(i) - Potential(m_grp[i], x) >= ms * (1. - 1.e-12)) return false;
    }
    return true;
  }

  bool MesonSectorWaleckaPiK::Map(const double *x, double *y) const {
    if (!Valid(x)) return false;
    double ns[2] = {0., 0.}, n[2] = {0., 0.};
    for (int i = 0; i < Size(); ++i) {
      int a = m_grp[i]; double ms = m_sp[i].mass - x[a], mus = ChemicalPotential(i) - Potential(a, x);
      ns[a] += IdQ(IdealGasFunctions::ScalarDensity, m_T, mus, ms);
      n[a] += IdQ(IdealGasFunctions::ParticleDensity, m_T, mus, ms);
    }
    y[0] = m_B[0][0] * ns[0] + m_B[0][1] * ns[1];
    y[1] = m_B[1][0] * ns[0] + m_B[1][1] * ns[1];
    y[2] = n[0]; y[3] = n[1];
    return true;
  }

  double MesonSectorWaleckaPiK::PressureAt(const double *x) const {
    double ns[2] = {0., 0.}, ret = 0.;
    for (int i = 0; i < Size(); ++i) {
      int a = m_grp[i]; double ms = m_sp[i].mass - x[a], mus = ChemicalPotential(i) - Potential(a, x);
      ns[a] += IdQ(IdealGasFunctions::ScalarDensity, m_T, mus, ms);
      ret += IdQ(IdealGasFunctions::Pressure, m_T, mus, ms);
    }
    double nt = x[2] + m_hK * x[3];
    if (nt > 0. && m_C != 0.) ret += m_C * m_gam * pow(nt, m_gam + 1.) / (m_gam + 1.);
    if (x[3] > 0. && m_CK != 0.) ret += m_CK * m_gam * pow(x[3], m_gam + 1.) / (m_gam + 1.);
    for (int a = 0; a < 2; ++a) for (int b = 0; b < 2; ++b) ret -= 0.5 * ns[a] * m_B[a][b] * ns[b];
    return ret;
  }

  bool MesonSectorWaleckaPiK::Newton(double *x) const {
    double y[4], r[4];
    if (!Map(x, y)) return false;
    for (int k = 0; k < 4; ++k) r[k] = y[k] - x[k];
    for (int it = 0; it < 200; ++it) {
      double sc[4] = {1.e-3 + fabs(x[0]) + fabs(x[1]), 1.e-3 + fabs(x[0]) + fabs(x[1]), 1.e-6 + x[2] + x[3], 1.e-6 + x[2] + x[3]};
      double res = 0.; for (int k = 0; k < 4; ++k) res += fabs(r[k]) / sc[k];
      if (res < 1.e-13) return true;
      double J[4][4], d[4], rr[4];
      for (int k = 0; k < 4; ++k) {
        double xs[4] = {x[0], x[1], x[2], x[3]}, ys[4], h = 1.e-7 * sc[k];
        xs[k] += h;
        if (!Map(xs, ys)) { xs[k] = x[k] - h; h = -h; if (!Map(xs, ys)) return false; }
        for (int l = 0; l < 4; ++l) J[l][k] = ((ys[l] - xs[l]) - r[l]) / h;
      }
      for (int k = 0; k < 4; ++k) rr[k] = -r[k];
      if (!LinSolve(4, J, rr, d)) return false;
      double lam = 1., xn[4], yn[4], rn[4]; bool ok = false;
      for (int t = 0; t < 50 && !ok; ++t, lam *= 0.5) {
        for (int k = 0; k < 4; ++k) xn[k] = x[k] + lam * d[k];
        if (!Map(xn, yn)) continue;
        double rnew = 0.;
        for (int k = 0; k < 4; ++k) { rn[k] = yn[k] - xn[k]; rnew += fabs(rn[k]) / sc[k]; }
        if (rnew < res * (1. - 1.e-4 * lam)) ok = true;
      }
      if (!ok) return false;
      for (int k = 0; k < 4; ++k) { x[k] = xn[k]; r[k] = rn[k]; }
    }
    return false;
  }

  bool MesonSectorWaleckaPiK::Solve(double T, double muQ) {
    m_T = T; m_muQ = muQ; m_condensed = -1; m_nBC = 0.;
    // starting points: decoupled sectors (cross terms off, each sector solved with all roots) and the ideal gas
    vector<array<double, 4>> starts;
    {
      double x0[4] = {0., 0., 0., 0.}, y0[4];
      if (Map(x0, y0)) starts.push_back({0., 0., y0[2], y0[3]});
    }
    vector<Species> sp[2];
    for (int i = 0; i < Size(); ++i) sp[m_grp[i]].push_back(m_sp[i]);
    vector<pair<double, double>> dec[2];                 // (Delta, n) of each decoupled sector
    for (int a = 0; a < 2; ++a) {
      double Ca = (a == 0) ? m_C : (m_CK + m_hK * m_hK * m_C);
      MesonSectorScalarVector sv(0., 0., Ca, m_gam, sp[a]); sv.SetLinearMass(m_B[a][a]);
      if (sv.Solve(T, muQ)) dec[a].push_back({m_B[a][a] * sv.MeanField(), sv.VectorDensity()});
    }
    for (auto &p : dec[0]) for (auto &q : dec[1]) starts.push_back({p.first, q.first, p.second, q.second});
    if (m_isSolved) starts.push_back({m_x[0], m_x[1], m_x[2], m_x[3]});   // previous solution as an extra start
    bool found = false; double pbest = 0., best[4] = {0., 0., 0., 0.};
    for (auto &st : starts) {
      double x[4] = {st[0], st[1], st[2], st[3]};
      if (!Newton(x)) continue;
      double p = PressureAt(x);
      if (!found || p > pbest) { pbest = p; for (int k = 0; k < 4; ++k) best[k] = x[k]; found = true; }
    }
    if (found) for (int k = 0; k < 4; ++k) m_x[k] = best[k];
    return (m_isSolved = found);
  }

  double MesonSectorWaleckaPiK::Density(int i) const {
    int a = m_grp[i];
    return IdQ(IdealGasFunctions::ParticleDensity, m_T, ChemicalPotential(i) - Potential(a, m_x), m_sp[i].mass - m_x[a]);
  }

  // ---------------------------------------------------------------- hybrid model: mu^* = mu - B n^2, m^* = m - A n_s

  bool MesonSectorHybrid::Normal(double n, double D) const {
    double sh = m_B * n * n;
    for (int i = 0; i < Size(); ++i) {
      double ms = m_sp[i].mass - D;
      if (ms <= 0.) return false;
      if (ChemicalPotential(i) - sh >= ms * (1. - 1.e-12)) return false;
    }
    return true;
  }

  double MesonSectorHybrid::Thermal(IdealGasFunctions::Quantity q, double n, double D, int jcond) const {
    // sum_i of an ideal-gas quantity at mu_i^* = mu_i - B n^2 and m_i^* = m_i - D; the condensed species has mu^* = m^*
    double sh = m_B * n * n, ret = 0.;
    for (int i = 0; i < Size(); ++i) {
      double ms = m_sp[i].mass - D;
      ret += IdQ(q, m_T, (i == jcond) ? ms : ChemicalPotential(i) - sh, ms);
    }
    return ret;
  }

  double MesonSectorHybrid::PressureAt(double n, double D, int jcond) const {
    double ret = Thermal(IdealGasFunctions::Pressure, n, D, jcond) + 2. * m_B * n * n * n / 3.;
    if (m_A > 0.) ret -= D * D / (2. * m_A);
    return ret;
  }

  bool MesonSectorHybrid::SolveDensity(double D, double &n) const {
    // normal phase at a fixed mass shift D: n = n_th(n, D); n_th decreases with n (repulsion), so the root is unique
    auto f = [&](double x) { return x - Thermal(IdealGasFunctions::ParticleDensity, x, D); };
    double lo = 0.;
    for (int i = 0; i < Size(); ++i) {
      if (m_sp[i].mass - D <= 0.) return false;
      double d = ChemicalPotential(i) - (m_sp[i].mass - D);   // normal phase needs B n^2 > d
      if (d >= 0.) {
        if (m_B <= 0.) return false;
        lo = max(lo, sqrt(d / m_B));
      }
    }
    for (int it = 0; it < 60 && !Normal(lo, D); ++it) lo = (lo > 0.) ? lo * (1. + 1.e-12 * pow(2., it)) : 1.e-300;
    if (!Normal(lo, D)) return false;
    double flo = f(lo);
    if (flo > 0.) return false;       // no normal-phase root: the system condenses at this D
    if (flo == 0.) { n = lo; return true; }
    double hi = max(2. * lo, 1.e-3), fhi = f(hi);
    for (int it = 0; it < 80 && fhi < 0.; ++it) { hi *= 2.; fhi = f(hi); }
    if (fhi < 0.) return false;
    n = Brent(f, lo, hi, flo, fhi);
    return true;
  }

  bool MesonSectorHybrid::Solve(double T, double muQ) {
    m_T = T; m_muQ = muQ;
    struct Cand { double n, D; int j; double nBC; double p; };
    vector<Cand> cands;
    double mmin = m_sp[0].mass;
    for (int i = 1; i < Size(); ++i) mmin = min(mmin, m_sp[i].mass);
    // (i) normal phase: D = A n_s^th(n(D), D), with n(D) from SolveDensity
    if (m_A <= 0.) {
      double n;
      if (SolveDensity(0., n)) cands.push_back({n, 0., -1, 0., PressureAt(n, 0.)});
    }
    else {
      double cD = -1., cn = 0.; bool cok = false;   // cache of the last inner solution
      auto inner = [&](double D, double &n) { if (D != cD) { cD = D; cok = SolveDensity(D, cn); } n = cn; return cok; };
      auto V = [&](double D) { double n; return D < mmin && inner(D, n); };
      auto G = [&](double D) { double n; inner(D, n); return D - m_A * Thermal(IdealGasFunctions::ScalarDensity, n, D); };
      for (double D : FindRoots(G, V, 0., mmin * (1. - 1.e-9), 32)) {
        double n;
        if (inner(D, n)) cands.push_back({n, D, -1, 0., PressureAt(n, D)});
      }
    }
    // (ii) Bose-condensed solutions: species j with the largest mu_j - m_j; mu_j - B n^2 = m_j - D
    int j = 0;
    for (int i = 1; i < Size(); ++i) if (ChemicalPotential(i) - m_sp[i].mass > ChemicalPotential(j) - m_sp[j].mass) j = i;
    double muj = ChemicalPotential(j), mj = m_sp[j].mass;
    auto othersNormal = [&](double n, double D) {
      for (int i = 0; i < Size(); ++i) if (i != j && ChemicalPotential(i) - m_B * n * n >= (m_sp[i].mass - D) * (1. - 1.e-12)) return false;
      return true;
    };
    if (m_B > 0.) {
      auto nOf = [&](double D) { return sqrt(max(muj - mj + D, 0.) / m_B); };
      auto nBC = [&](double D) { double n = nOf(D); return n - Thermal(IdealGasFunctions::ParticleDensity, n, D, j); };
      auto valid = [&](double D) { if (D >= mmin) return false; double n = nOf(D); return othersNormal(n, D) && nBC(D) >= -1.e-7 * n; };
      double Dlo = max(0., mj - muj);
      vector<double> Ds;
      if (m_A <= 0.) { if (Dlo == 0. && valid(0.)) Ds.push_back(0.); }
      else if (Dlo < mmin) {
        auto H = [&](double D) { double n = nOf(D); return D - m_A * (Thermal(IdealGasFunctions::ScalarDensity, n, D, j) + max(nBC(D), 0.)); };
        Ds = FindRoots(H, valid, Dlo, mmin * (1. - 1.e-9), 32);
      }
      for (double D : Ds) {
        double n = nOf(D), nbc = max(nBC(D), 0.);
        cands.push_back({n, D, j, nbc, PressureAt(n, D, j)});
      }
    }
    else if (m_A > 0.) {
      // B = 0: the condensation condition fixes D = m_j - mu_j, and D = A (n_s^th + n_BC) fixes the condensate
      double D = mj - muj;
      if (D >= 0. && D < mmin && othersNormal(0., D)) {
        double nbc = D / m_A - Thermal(IdealGasFunctions::ScalarDensity, 0., D, j);
        if (nbc >= 0.) {
          double n = Thermal(IdealGasFunctions::ParticleDensity, 0., D, j) + nbc;
          cands.push_back({n, D, j, nbc, PressureAt(n, D, j)});
        }
      }
    }
    if (cands.empty()) { m_condensed = -1; m_nBC = 0.; return (m_isSolved = false); }
    size_t best = 0;
    for (size_t k = 1; k < cands.size(); ++k) if (cands[k].p > cands[best].p) best = k;
    m_n = cands[best].n; m_D = cands[best].D; m_condensed = cands[best].j; m_nBC = cands[best].nBC;
    return (m_isSolved = true);
  }

  double MesonSectorHybrid::Density(int i) const {
    double ms = m_sp[i].mass - m_D;
    double mustar = (i == m_condensed) ? ms : ChemicalPotential(i) - m_B * m_n * m_n;
    return IdQ(IdealGasFunctions::ParticleDensity, m_T, mustar, ms) + ((i == m_condensed) ? m_nBC : 0.);
  }

  // ---------------------------------------------------------------- HRG + meson sectors

  vector<double> ChargeSusceptibilitiesHRGWithMesonSectors(ThermalModelBase *model, const vector<MesonSectorModel*> &sectors, double T, int nmax) {
    if (nmax > 4)
      throw invalid_argument("ChargeSusceptibilitiesHRGWithMesonSectors: nmax <= 4 (limit of CalculateChargeFluctuations)");
    model->SetTemperature(T);
    model->SetBaryonChemicalPotential(0.);
    model->SetElectricChemicalPotential(0.);
    model->SetStrangenessChemicalPotential(0.);
    model->SetCharmChemicalPotential(0.);
    model->FillChemicalPotentials();
    model->CalculatePrimordialDensities();
    ThermalParticleSystem *TPS = model->TPS();
    vector<double> q(TPS->ComponentsNumber());
    for (int i = 0; i < TPS->ComponentsNumber(); ++i) q[i] = TPS->Particle(i).ElectricCharge();
    vector<double> ret = model->CalculateChargeFluctuations(q, nmax);
    ret.resize(nmax);
    for (MesonSectorModel *sec : sectors) {
      // remove the ideal contributions of the species of this sector
      for (int s = 0; s < sec->Size(); ++s) {
        int id = TPS->PdgToId(sec->GetSpecies(s).pdg);
        if (id < 0) continue;
        const ThermalParticle &part = TPS->Particle(id);
        if (part.GetGeneralizedDensity() != NULL)
          throw invalid_argument("ChargeSusceptibilitiesHRGWithMesonSectors: remove the GeneralizedDensity from " + part.Name());
        if (part.ElectricCharge() == 0) continue;
        for (int n = 1; n <= nmax; ++n)
          ret[n - 1] -= pow(part.ElectricCharge(), n) * part.chi(n, model->Parameters(), model->UseWidth(), 0.);
      }
      vector<double> chis = sec->ChargeSusceptibilities(T, nmax);
      for (int n = 1; n <= nmax; ++n) ret[n - 1] += chis[n - 1];
    }
    return ret;
  }

} // namespace thermalfist
