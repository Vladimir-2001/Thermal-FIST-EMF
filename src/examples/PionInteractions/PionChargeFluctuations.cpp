/*
 * Electric charge susceptibilities chi2Q, chi4Q of the HRG with interacting pions and kaons (PionInteractionModels.h).
 *
 * Usage:
 *   PionChargeFluctuations test [list]      consistency tests (zero coupling, dp/dmu = n, Taylor grid, native EMM route)
 *   PionChargeFluctuations bec              Bose-condensation checks (low-T limit vs T = 0 closed forms, consistency in the
 *                                           condensed phase, continuity at the onset)
 *   PionChargeFluctuations onset <pm> p1 p2 <T1,T2,...[MeV]> [pions|kaons]
 *                                           muQ/T of the Bose condensation onset at the given temperatures
 *                                           ("no_solution_above x": the model has no self-consistent solution for muQ/T > x)
 *   PionChargeFluctuations serve <list> <T1,T2,...[MeV]>
 *       reads lines "<pm> p1 p2 [<km> k1 k2]" (pion sector model, kaon sector model) and prints one line per request:
 *         status, then for every T: chi2Q chi4Q (HRG + sectors), chi2Q chi4Q (pion sector), chi2Q chi4Q (kaon sector),
 *         m*(pi+) [GeV], pion mean field, m*(K+) [GeV], kaon mean field
 *       models: ideal | emm f[GeV] | smf a b[GeV^-2] | sky A[GeV fm^3] B[GeV fm^6] | hyb A[GeV fm^3] B[GeV fm^6];
 *       no kaon model = ideal kaons
 *   PionChargeFluctuations curve <list> <Tmin> <Tmax> <dT> <pm> p1 p2 [<km> k1 k2]     [MeV]
 */
#include <iostream>
#include <iomanip>
#include <sstream>
#include <memory>
#include <cmath>
#include <functional>
#include "HRGBase.h"
#include "CosmicEos/PionInteractionModels.h"
#include "ThermalFISTConfig.h"

using namespace std;
using namespace thermalfist;
typedef MesonSectorModel::Species Sp;

static string ListPath(const string &list) {
  if (list.find('/') != string::npos) return list;
  return string(ThermalFIST_INPUT_FOLDER) + "/list/" + list + "/list.dat";
}

static MesonSectorModel* MakeSector(const string &name, double p1, double p2, const vector<Sp> &sp) {
  if (name == "ideal") return new MesonSectorIdeal(sp);
  if (name == "emm") return new MesonSectorEMM(p1, sp);
  if (name == "smf") return new MesonSectorScalarMeanField(p1, p2, sp);
  if (name == "sky") return new MesonSectorSkyrme(p1, p2, sp);
  if (name == "vdw") return new MesonSectorVDW(p1, p2, sp);     // a [GeV fm^3], b [fm^3]
  if (name == "hyb") return new MesonSectorHybrid(p1, p2, sp);
  // repulsive effective mass M^2 = m^2 + b sigma^2 and attractive density term U = -C n^2:  svr b[GeV^-2] C[GeV fm^6]
  if (name == "svr") return new MesonSectorScalarVector(0., p1, -p2, 2., sp);
  // linear (Walecka-type) mass m* = m - B n_s (B either sign) and repulsive density term mu* = mu - C n^2:  wal B[GeV fm^3] C[GeV fm^6]
  if (name == "wal") { MesonSectorScalarVector *m = new MesonSectorScalarVector(0., 0., p2, 2., sp); m->SetLinearMass(p1); return m; }
  return NULL;
}

// ---------------------------------------------------------------- Bose-condensation checks
namespace {
  const double MPI = 0.14, FM3 = pow(5.06773, 3);
  // closed forms at T = 0 (units of m = 0.14 GeV): first-order onset (attraction) or second order at mu = m
  double OnsetSMF(double a, double bt) { return (a > 0) ? sqrt(1 - 3 * a * a / (16 * bt)) : 1.; }
  double OnsetSKY(double At, double Bt) { return (At > 0) ? 1 - 3 * At * At / (16 * Bt) : 1.; }
  double nSMF(double mu, double a, double bt) { if (mu < OnsetSMF(a, bt)) return 0.; return mu * (a + sqrt(a * a + 4 * bt * (mu * mu - 1))) / (2 * bt); }
  double nSKY(double mu, double At, double Bt) { if (mu < OnsetSKY(At, Bt)) return 0.; return (At + sqrt(At * At + 4 * Bt * (mu - 1))) / (2 * Bt); }
  double nEMM(double mu, double f) { if (mu <= 1) return 0.; f /= MPI; return 0.5 * f * f * mu * (1 - pow(mu, -4)); }

  void BECChecks() {
    vector<Sp> pions = MesonSectorModel::Pions(MPI, 0.135);
    double m3 = pow(MPI, 3) * FM3;   // m^3 in fm^-3
    cout << "B1) low-temperature limit (T = 1 MeV) of the finite-T implementation vs the T = 0 closed forms of the papers" << endl
         << "    n_Q/m^3 as a function of muQ/m;  [BEC] marks a pi+ condensed solution" << endl;
    struct Case { string label; MesonSectorModel *m; function<double(double)> exact; double onset; };
    vector<Case> cases = {
      {"scalar MF, a = 0.93, b = 11.39 m^-2 (Stashko II, first order)", new MesonSectorScalarMeanField(0.93, 11.39 / MPI / MPI, pions), [](double x) { return nSMF(x, 0.93, 11.39); }, OnsetSMF(0.93, 11.39)},
      {"scalar MF, a = 0, b = 9.09 m^-2 (Stashko I, second order)", new MesonSectorScalarMeanField(0., 9.09 / MPI / MPI, pions), [](double x) { return nSMF(x, 0., 9.09); }, 1.},
      {"Skyrme MF, A = 0.05 m^-2, B = 1.30 m^-5 (Kuznietsov, first order)", new MesonSectorSkyrme(0.05 / MPI / MPI / FM3, 1.30 / pow(MPI, 5) / FM3 / FM3, pions), [](double x) { return nSKY(x, 0.05, 1.30); }, OnsetSKY(0.05, 1.30)},
      {"Skyrme MF, A = 1.0 m^-2, B = 5.0 m^-5 (strong attraction, first order)", new MesonSectorSkyrme(1.0 / MPI / MPI / FM3, 5.0 / pow(MPI, 5) / FM3 / FM3, pions), [](double x) { return nSKY(x, 1.0, 5.0); }, OnsetSKY(1.0, 5.0)},
      {"EMM (ChPT), f = 133 MeV (second order)", new MesonSectorEMM(0.133, pions), [](double x) { return nEMM(x, 0.133); }, 1.},
      // hybrid model: at T = 0 identical to the Skyrme mean-field model (Kuznietsov et al. 2021, Sec. IV)
      {"hybrid, A = 0.05 m^-2, B = 1.30 m^-5 (Kuznietsov, first order)", new MesonSectorHybrid(0.05 / MPI / MPI / FM3, 1.30 / pow(MPI, 5) / FM3 / FM3, pions), [](double x) { return nSKY(x, 0.05, 1.30); }, OnsetSKY(0.05, 1.30)},
      {"hybrid, A = 1.0 m^-2, B = 5.0 m^-5 (strong attraction, first order)", new MesonSectorHybrid(1.0 / MPI / MPI / FM3, 5.0 / pow(MPI, 5) / FM3 / FM3, pions), [](double x) { return nSKY(x, 1.0, 5.0); }, OnsetSKY(1.0, 5.0)},
      {"hybrid, A = 0, B = 1.30 m^-5 (pure repulsion, second order)", new MesonSectorHybrid(0., 1.30 / pow(MPI, 5) / FM3 / FM3, pions), [](double x) { return nSKY(x, 0., 1.30); }, 1.},
    };
    for (auto &c : cases) {
      cout << "  " << c.label << ":  T = 0 onset muQ/m = " << setprecision(6) << c.onset << endl << "    ";
      double maxdev = 0.;
      for (double x : {0.90, c.onset - 0.002, c.onset + 0.002, 1.02, 1.1, 1.3, 1.6, 2.0}) {
        c.m->Solve(0.001, x * MPI);
        double nn = c.m->ChargeDensity() / m3, ex = c.exact(x);
        maxdev = max(maxdev, fabs(nn - ex));
        cout << fixed << setprecision(4) << x << ": " << nn << " (T=0: " << ex << ")" << (c.m->IsBEC() ? "[BEC] " : " ") << " ";
      }
      cout << endl << "    max |n_Q(T = 1 MeV) - n_Q(T = 0)| = " << scientific << setprecision(2) << maxdev << " m^3" << fixed << endl;
    }

    cout << "B2) thermodynamic consistency inside the condensed phase: n_Q (with condensate) vs dp/dmuQ (5-point), T = 60 MeV, muQ = 1.3 m" << endl;
    for (auto &c : cases) {
      double T = 0.060, mu = 1.3 * MPI, d = 2.e-4;
      auto P = [&](double x) { c.m->Solve(T, x); return c.m->Pressure(); };
      double dp = (-P(mu + 2 * d) + 8 * P(mu + d) - 8 * P(mu - d) + P(mu - 2 * d)) / (12 * d);
      c.m->Solve(T, mu);
      cout << "  " << setw(60) << left << c.label << right << "  BEC = " << c.m->IsBEC() << "  n_BC/n_Q = " << setprecision(4) << c.m->CondensateDensity() / c.m->ChargeDensity()
           << "  n_Q = " << setprecision(7) << c.m->ChargeDensity() << "  dp/dmuQ = " << dp << "  rel.diff = " << scientific << setprecision(1) << dp / c.m->ChargeDensity() - 1. << fixed << endl;
    }

    cout << "B3) continuity at a second-order onset (T = 100 MeV): onset by bisection, then n_Q and n_BC just below/above" << endl;
    for (int k : {1, 4, 7}) {
      auto &c = cases[k];
      double lo = 0.5 * MPI, hi = 2. * MPI, T = 0.100;
      for (int it = 0; it < 60; ++it) { double mid = 0.5 * (lo + hi); c.m->Solve(T, mid); if (c.m->IsBEC()) hi = mid; else lo = mid; }
      double mu0 = 0.5 * (lo + hi);
      c.m->Solve(T, mu0 * (1 - 1e-6)); double nlo = c.m->ChargeDensity(), blo = c.m->CondensateDensity();
      c.m->Solve(T, mu0 * (1 + 1e-6)); double nhi = c.m->ChargeDensity(), bhi = c.m->CondensateDensity();
      cout << "  " << setw(60) << left << c.label << right << setprecision(5) << "  muQ_BEC = " << mu0 * 1e3 << " MeV (there m* = " << c.m->EffectiveMass(0) * 1e3 << ", mu* = " << c.m->EffectiveChemicalPotential(0) * 1e3
           << ")  n_Q: " << setprecision(6) << nlo << " -> " << nhi << " fm^-3,  n_BC: " << blo << " -> " << scientific << setprecision(2) << bhi << fixed << endl;
    }
    for (auto &c : cases) delete c.m;

    cout << "B4) scan across the BEC onset at finite T for strongly attractive (fit-like) parameters: muQ = 0..1.5 m, 1500 steps" << endl
         << "    every point must have a self-consistent solution; n_Q must not decrease; jumps = first-order transitions" << endl;
    vector<pair<string, MesonSectorModel*>> scans = {
      {"scalar MF, a = 20.5, b = 227 m^-2", new MesonSectorScalarMeanField(20.5, 227. / MPI / MPI, pions)},
      {"Skyrme MF, A = 1.46 m^-2, B = 6.43 m^-5", new MesonSectorSkyrme(1.46 / MPI / MPI / FM3, 6.43 / pow(MPI, 5) / FM3 / FM3, pions)},
      {"Skyrme MF, A = 5.0 m^-2, B = 6.43 m^-5 (attraction beyond A_cr = 2 sqrt(B m))", new MesonSectorSkyrme(5.0 / MPI / MPI / FM3, 6.43 / pow(MPI, 5) / FM3 / FM3, pions)},
      {"hybrid, A = 1.46 m^-2, B = 6.43 m^-5", new MesonSectorHybrid(1.46 / MPI / MPI / FM3, 6.43 / pow(MPI, 5) / FM3 / FM3, pions)},
      {"hybrid, A = 5.0 m^-2, B = 6.43 m^-5 (breakdown expected: condensate would need m* < 0)", new MesonSectorHybrid(5.0 / MPI / MPI / FM3, 6.43 / pow(MPI, 5) / FM3 / FM3, pions)}};
    for (auto &sc : scans) {
      for (double T : {0.050, 0.100, 0.150}) {
        int fails = 0, nonmono = 0; double prev = -1., jump = 0., mujump = 0., mubec = -1., mufail = -1.;
        for (int k = 0; k <= 1500; ++k) {
          double mu = 1.5 * MPI * k / 1500.;
          if (!sc.second->Solve(T, mu)) { ++fails; if (mufail < 0) mufail = mu; continue; }
          double nq = sc.second->ChargeDensity();
          if (sc.second->IsBEC() && mubec < 0) mubec = mu;
          if (prev >= 0 && nq < prev - 1e-10) ++nonmono;
          if (prev >= 0 && nq - prev > jump) { jump = nq - prev; mujump = mu; }
          prev = nq;
        }
        sc.second->Solve(T, 0.);
        cout << "  " << setw(78) << left << sc.first << right << " T = " << setprecision(0) << T * 1e3 << " MeV: failures " << fails
             << (fails ? " (no solution with m* > 0 from muQ = " + to_string(int(round(mufail * 1e4)) / 10.).substr(0, 5) + " MeV)" : string()) << ", non-monotonic " << nonmono
             << setprecision(1) << (mubec >= 0 ? ", BEC from muQ = " + to_string(int(round(mubec * 1e4)) / 10.).substr(0, 5) + " MeV" : string(", no BEC up to 1.5 m")) << (sc.second->IsBEC() ? " (condensed at muQ = 0)" : "")
             << setprecision(4) << ", largest step dn_Q = " << jump << " fm^-3 at " << setprecision(1) << mujump * 1e3 << " MeV" << endl;
      }
      delete sc.second;
    }
  }
}

// K+- contribution to chi2Q at muQ = 0 (= its contribution to chi11QS; chi2S gets the K+- and K0 isodoublets) from the
// in-medium m*, mu* of the last solution.  The mean fields are even in mu, so at second order every species responds like
// an ideal gas with the in-medium parameters; this separates the kaons also in the joint pi-K models.
// neutral = true: the K0, anti-K0 contribution instead (strangeness only)
double ChargedKaonChi2(const MesonSectorModel &m, double T, bool neutral = false) {
  double ret = 0.;
  for (int i = 0; i < m.Size(); ++i) {
    const MesonSectorModel::Species &sp = m.GetSpecies(i);
    if (llabs(sp.pdg) != (neutral ? 311 : 321)) continue;
    ret += m.Chi2Scale() * IdealGasFunctions::IdealGasQuantity(IdealGasFunctions::chi2, IdealGasFunctions::Quadratures, -1, T,
                                                               m.EffectiveChemicalPotential(i), m.EffectiveMass(i), 1.);
  }
  return ret;
}

int main(int argc, char *argv[]) {
  cout << setprecision(10);
  string mode = argc > 1 ? argv[1] : "test";

  if (mode == "bec") { BECChecks(); return 0; }

  if (mode == "pik") {
    // checks of the pi-K cross-coupled sectors (MesonSectorSkyrmePiK, MesonSectorScalarMeanField with couplings)
    vector<Sp> pions = MesonSectorModel::Pions(0.14, 0.135), kaons = MesonSectorModel::Kaons(0.494, 0.498);
    vector<Sp> pk = pions; pk.insert(pk.end(), kaons.begin(), kaons.end());
    const double MPI = 0.14, FM3 = pow(5.06773, 3);
    double Api = 1.4565 / MPI / MPI / FM3, Bpi = 6.4328 / pow(MPI, 5) / FM3 / FM3, AK = 1.0 / MPI / MPI / FM3, BK = 10. / pow(MPI, 5) / FM3 / FM3;
    double G = MesonSectorSkyrmePiK::LOCoupling(0.0922);
    cout << "LO isovector coupling G = 1/(2 f^2) = " << G << " GeV fm^3 (f = 92.2 MeV)" << endl;
    cout << "P1) G = 0 reproduces separate Skyrme pion and kaon sectors; g_K = 0 reproduces scalar-MF pions + ideal kaons (T = 140 MeV)" << endl;
    {
      MesonSectorSkyrmePiK j(Api, Bpi, AK, BK, 0., pk); MesonSectorSkyrme sp(Api, Bpi, pions), sk(AK, BK, kaons);
      auto a = j.ChargeSusceptibilities(0.14, 4), b = sp.ChargeSusceptibilities(0.14, 4), c = sk.ChargeSusceptibilities(0.14, 4);
      cout << "   Skyrme:    joint chi2 = " << a[1] << " chi4 = " << a[3] << "   separate chi2 = " << b[1] + c[1] << " chi4 = " << b[3] + c[3] << endl;
      vector<double> g(pk.size(), 1.); for (size_t i = pions.size(); i < pk.size(); ++i) g[i] = 0.;
      MesonSectorScalarMeanField js(20.46, 227. / MPI / MPI, pk, g), ss(20.46, 227. / MPI / MPI, pions); MesonSectorIdeal ik(kaons);
      a = js.ChargeSusceptibilities(0.14, 4); b = ss.ChargeSusceptibilities(0.14, 4); c = ik.ChargeSusceptibilities(0.14, 4);
      cout << "   scalar MF: joint chi2 = " << a[1] << " chi4 = " << a[3] << "   separate chi2 = " << b[1] + c[1] << " chi4 = " << b[3] + c[3] << endl;
    }
    {
      // isoscalar cross term X = 0 and bilinear coupling c = 0 reproduce the separate sectors
      MesonSectorSkyrmePiK j(Api, Bpi, AK, BK, 0., pk, 0.); MesonSectorSkyrme sp(Api, Bpi, pions), sk(AK, BK, kaons);
      auto a = j.ChargeSusceptibilities(0.14, 4), b = sp.ChargeSusceptibilities(0.14, 4), c = sk.ChargeSusceptibilities(0.14, 4);
      cout << "   Skyrme (X = 0, G = 0 via skypk): joint chi2 = " << a[1] << " chi4 = " << a[3] << "   separate chi2 = " << b[1] + c[1] << " chi4 = " << b[3] + c[3] << endl;
      MesonSectorScalarMeanFieldPiK js(20.46, 227. / MPI / MPI, 5., 100. / MPI / MPI, 0., pk);
      MesonSectorScalarMeanField ss(20.46, 227. / MPI / MPI, pions), skk(5., 100. / MPI / MPI, kaons);
      a = js.ChargeSusceptibilities(0.14, 4); b = ss.ChargeSusceptibilities(0.14, 4); c = skk.ChargeSusceptibilities(0.14, 4);
      cout << "   scalar MF two fields (c = 0): joint chi2 = " << a[1] << " chi4 = " << a[3] << "   separate chi2 = " << b[1] + c[1] << " chi4 = " << b[3] + c[3] << endl;
    }
    {
      // scalar-vector model: C = 0 -> scalar MF;  a = b = 0, gamma = 2 -> Skyrme with A = 0
      MesonSectorScalarVector v1(20.46, 227. / MPI / MPI, 0., 2., pions); MesonSectorScalarMeanField s1(20.46, 227. / MPI / MPI, pions);
      MesonSectorScalarVector v2(0., 0., Bpi, 2., pions, vector<double>(), vector<double>(), Api); MesonSectorSkyrme s2(Api, Bpi, pions);
      auto a = v1.ChargeSusceptibilities(0.14, 4), b = s1.ChargeSusceptibilities(0.14, 4);
      cout << "   scalar-vector (C = 0):        chi2 = " << a[1] << " chi4 = " << a[3] << "   scalar MF chi2 = " << b[1] << " chi4 = " << b[3] << endl;
      a = v2.ChargeSusceptibilities(0.14, 4); b = s2.ChargeSusceptibilities(0.14, 4);
      cout << "   scalar-vector (a = b = 0, A_v = A, C = B, gamma = 2): chi2 = " << a[1] << " chi4 = " << a[3] << "   Skyrme chi2 = " << b[1] << " chi4 = " << b[3] << endl;
    }
    {
      // linear scalar mode with B_s > 0 and C n^2 repulsion = Kuznietsov et al. hybrid (normal phase)
      double As = 5. / MPI / MPI / FM3;
      MesonSectorScalarVector w(0., 0., Bpi, 2., pions); w.SetLinearMass(As); MesonSectorHybrid hy(As, Bpi, pions);
      auto a = w.ChargeSusceptibilities(0.14, 4), b = hy.ChargeSusceptibilities(0.14, 4);
      cout << "   linear scalar (B_s > 0) + C n^2: chi2 = " << a[1] << " chi4 = " << a[3] << "   hybrid (Kuznietsov) chi2 = " << b[1] << " chi4 = " << b[3] << endl;
    }
    {
      // Walecka-type pi-K model with the cross couplings off = separate Walecka-type sectors
      double Bs = 4. / MPI / MPI / FM3, Cs = 2. / pow(MPI, 5) / FM3 / FM3, BK2 = 10. / MPI / MPI / FM3, CK2 = 20. / pow(MPI, 5) / FM3 / FM3;
      MesonSectorWaleckaPiK j(Bs, Cs, 2., BK2, CK2, 0., 0., pk);
      MesonSectorScalarVector sp(0., 0., Cs, 2., pions), sk(0., 0., CK2, 2., kaons); sp.SetLinearMass(Bs); sk.SetLinearMass(BK2);
      auto a = j.ChargeSusceptibilities(0.14, 4), b = sp.ChargeSusceptibilities(0.14, 4), c = sk.ChargeSusceptibilities(0.14, 4);
      cout << "   Walecka pi-K (B_pK = h_K = 0): joint chi2 = " << a[1] << " chi4 = " << a[3] << "   separate chi2 = " << b[1] + c[1] << " chi4 = " << b[3] + c[3] << endl;
    }
    cout << "P2) thermodynamic consistency n_Q = dp/dmuQ (5-point), T = 140 MeV" << endl;
    {
      vector<double> g(pk.size(), 1.); for (size_t i = pions.size(); i < pk.size(); ++i) g[i] = 0.5;
      vector<unique_ptr<MesonSectorModel>> ms;
      ms.emplace_back(new MesonSectorSkyrmePiK(Api, Bpi, AK, BK, G, pk));
      ms.emplace_back(new MesonSectorSkyrmePiK(Api, Bpi, 0., 0., 5. * G, pk));
      ms.emplace_back(new MesonSectorScalarMeanField(20.46, 227. / MPI / MPI, pk, g));
      ms.emplace_back(new MesonSectorSkyrmePiK(Api, Bpi, AK, BK, 0., pk, 2. / MPI / MPI / FM3));
      ms.emplace_back(new MesonSectorSkyrmePiK(Api, Bpi, AK, BK, G, pk, -1. / MPI / MPI / FM3));
      ms.emplace_back(new MesonSectorScalarMeanFieldPiK(20.46, 227. / MPI / MPI, 5., 100. / MPI / MPI, 3., pk));
      ms.emplace_back(new MesonSectorScalarMeanFieldPiK(20.46, 227. / MPI / MPI, 0., 0., -2., pk));
      ms.emplace_back(new MesonSectorScalarVector(2., 0., 3. / MPI / MPI / FM3, 1., pions));
      ms.emplace_back(new MesonSectorScalarVector(20.46, 227. / MPI / MPI, Bpi, 2., pions));
      { vector<double> gg(pk.size(), 1.), hh(pk.size(), 1.); for (size_t i = pions.size(); i < pk.size(); ++i) { gg[i] = 2.; hh[i] = 0.; }
        ms.emplace_back(new MesonSectorScalarVector(20.46, 227. / MPI / MPI, 2. / MPI / MPI / FM3, 1.3, pk, gg, hh)); }
      ms.emplace_back(new MesonSectorScalarVector(10., 100. / MPI / MPI, Bpi, 2., pions, vector<double>(), vector<double>(), Api));
      ms.emplace_back(new MesonSectorScalarVector(0., 300. / MPI / MPI, -2. / pow(MPI, 5) / FM3 / FM3, 2., pions));
      ms.emplace_back(new MesonSectorWaleckaPiK(4. / MPI / MPI / FM3, 2. / pow(MPI, 5) / FM3 / FM3, 2., 10. / MPI / MPI / FM3, 20. / pow(MPI, 5) / FM3 / FM3,
                                                3. / MPI / MPI / FM3, 0.5, pk));
      ms.emplace_back(new MesonSectorWaleckaPiK(-1.3 / MPI / MPI / FM3, 5.3 * MPI / pow(MPI * MPI * MPI * FM3, 3.4), 3.4, 0., 0.,
                                                5. / MPI / MPI / FM3, 1.0, pk));
      { MesonSectorScalarVector *w = new MesonSectorScalarVector(0., 0., Bpi, 2., pions); w->SetLinearMass(-3. / MPI / MPI / FM3); ms.emplace_back(w); }
      { MesonSectorScalarVector *w = new MesonSectorScalarVector(0., 0., Bpi, 2., pions); w->SetLinearMass(5. / MPI / MPI / FM3); ms.emplace_back(w); }
      { vector<double> gg(pk.size(), 1.), hh(pk.size(), 1.); for (size_t i = pions.size(); i < pk.size(); ++i) { gg[i] = 1.5; hh[i] = 0.7; }
        MesonSectorScalarVector *w = new MesonSectorScalarVector(0., 0., Bpi, 2., pk, gg, hh); w->SetLinearMass(-3. / MPI / MPI / FM3); ms.emplace_back(w); }
      { vector<double> gg(pk.size(), 1.), hh(pk.size(), 1.); for (size_t i = pions.size(); i < pk.size(); ++i) { gg[i] = 1.5; hh[i] = 0.7; }
        ms.emplace_back(new MesonSectorScalarVector(0., 300. / MPI / MPI, -2. / pow(MPI, 5) / FM3 / FM3, 2., pk, gg, hh)); }
      for (auto &m : ms) for (double mu : {0.02, 0.05}) {
        double d = 1.e-4;
        auto P = [&](double x) { m->Solve(0.14, x); return m->Pressure(); };
        double dp = (-P(mu + 2 * d) + 8 * P(mu + d) - 8 * P(mu - d) + P(mu - 2 * d)) / (12 * d);
        if (!m->Solve(0.14, mu)) { cout << "   " << setw(26) << m->Name() << " muQ = " << mu << "  no solution" << endl; continue; }
        cout << "   " << setw(26) << m->Name() << " muQ = " << mu << "  n_Q = " << m->ChargeDensity() << "  dp/dmuQ = " << dp << "  rel.diff = " << dp / m->ChargeDensity() - 1. << endl;
      }
    }
    cout << "P3) chi4 stability against the Taylor grid, T = 140 MeV" << endl;
    {
      vector<double> g(pk.size(), 1.); for (size_t i = pions.size(); i < pk.size(); ++i) g[i] = 0.5;
      MesonSectorSkyrmePiK j(Api, Bpi, AK, BK, G, pk, 2. / MPI / MPI / FM3); MesonSectorScalarMeanField js(20.46, 227. / MPI / MPI, pk, g);
      MesonSectorScalarMeanFieldPiK jb(20.46, 227. / MPI / MPI, 5., 100. / MPI / MPI, 3., pk);
      for (MesonSectorModel *m : {static_cast<MesonSectorModel*>(&j), static_cast<MesonSectorModel*>(&js), static_cast<MesonSectorModel*>(&jb)}) {
        cout << "   " << setw(26) << m->Name();
        for (auto hk : vector<pair<double, int>>{{0.04, 5}, {0.08, 5}, {0.12, 5}, {0.08, 6}}) { auto c = m->ChargeSusceptibilities(0.14, 4, hk.first, hk.second); cout << "  (h=" << hk.first << ",K=" << hk.second << ") chi2=" << c[1] << " chi4=" << c[3]; }
        cout << endl;
      }
    }
    return 0;
  }

  if (mode == "onset") {
    // muQ of the BEC onset for a sector (default: pions with m = 140/135 MeV), parameters in physical units
    vector<Sp> sp = (argc > 6 && string(argv[6]) == "kaons") ? MesonSectorModel::Kaons(0.494, 0.498) : MesonSectorModel::Pions(0.14, 0.135);
    unique_ptr<MesonSectorModel> m(MakeSector(argv[2], atof(argv[3]), atof(argv[4]), sp));
    stringstream ss(argv[5]); string tok;
    while (getline(ss, tok, ',')) {
      double T = stod(tok) * 1e-3;
      m->Solve(T, 0.);
      if (m->IsBEC()) { cout << tok << " condensed_at_muQ=0" << endl; continue; }
      // march up to 3 m until the first condensed point or the first point without a solution, then bisect
      const int nst = 600; double lo = 0., hi = -1.; int ev = 0;   // ev: 1 = condensation, 2 = no solution (model breakdown)
      for (int k = 1; k <= nst && ev == 0; ++k) {
        double mu = 3. * sp[0].mass * k / nst;
        if (!m->Solve(T, mu)) { ev = 2; hi = mu; } else if (m->IsBEC()) { ev = 1; hi = mu; } else lo = mu;
      }
      if (ev == 0) { cout << tok << " " << 3. * sp[0].mass / T << endl; continue; }
      for (int it = 0; it < 50; ++it) {
        double mid = 0.5 * (lo + hi); bool ok = m->Solve(T, mid);
        int e = !ok ? 2 : (m->IsBEC() ? 1 : 0);
        if (e == 0) lo = mid; else { hi = mid; ev = e; }
      }
      if (ev == 2) cout << tok << " no_solution_above " << 0.5 * (lo + hi) / T << endl;
      else cout << tok << " " << 0.5 * (lo + hi) / T << endl;
    }
    return 0;
  }

  if (mode == "serve" || mode == "curve") {
    if (argc < 4) { cerr << "usage: see source" << endl; return 1; }
    ThermalParticleSystem TPS(ListPath(argv[2]));
    ThermalModelIdeal model(&TPS); model.SetStatistics(true); model.SetUseWidth(ThermalParticle::ZeroWidth);
    vector<Sp> pions = MesonSectorModel::FromList(&TPS, {211, 111, -211});
    vector<Sp> kaons = MesonSectorModel::FromList(&TPS, {321, 311, -311, -321});
    vector<double> Ts; vector<string> req;
    if (mode == "serve") { stringstream ss(argv[3]); string tok; while (getline(ss, tok, ',')) Ts.push_back(stod(tok) * 1.e-3); }
    else {
      for (double T = stod(argv[3]); T <= stod(argv[4]) + 1.e-9; T += stod(argv[5])) Ts.push_back(T * 1.e-3);
      string r; for (int k = 6; k < argc; ++k) r += string(argv[k]) + " ";
      req.push_back(r);
    }
    // non-meson part of the HRG (parameter independent) per temperature
    vector<vector<double>> rest(Ts.size());
    {
      MesonSectorIdeal ip(pions), ik(kaons);
      for (size_t k = 0; k < Ts.size(); ++k) {
        vector<double> full = ChargeSusceptibilitiesHRGWithMesonSectors(&model, {&ip, &ik}, Ts[k], 4);
        vector<double> a = ip.ChargeSusceptibilities(Ts[k], 4), b = ik.ChargeSusceptibilities(Ts[k], 4);
        rest[k] = {full[1] - a[1] - b[1], full[3] - a[3] - b[3]};
      }
    }
    if (mode == "serve") cout << "ready " << Ts.size() << endl << flush;
    string line; size_t ireq = 0;
    while (true) {
      if (mode == "serve") { if (!getline(cin, line)) break; }
      else { if (ireq >= req.size()) break; line = req[ireq++]; }
      if (line == "quit") break;
      stringstream ls(line); string pn, kn = "ideal"; double p1 = 0, p2 = 0, k1 = 0, k2 = 0;
      ls >> pn;
      unique_ptr<MesonSectorModel> pm, km;
      bool joint = false;
      if (pn == "walg") {
        // Walecka-type mass m* = m - B n_s and repulsion mu* = mu - C n^gamma per sector:  walg B C gamma [walg BK CK gammaK]
        vector<string> w; string t; while (ls >> t) w.push_back(t);
        if (w.size() == 3 || (w.size() == 7 && w[3] == "walg")) {
          MesonSectorScalarVector *mp = new MesonSectorScalarVector(0., 0., stod(w[1]), stod(w[2]), pions); mp->SetLinearMass(stod(w[0])); pm.reset(mp);
          if (w.size() == 7) { MesonSectorScalarVector *mk = new MesonSectorScalarVector(0., 0., stod(w[5]), stod(w[6]), kaons); mk->SetLinearMass(stod(w[4])); km.reset(mk); }
          else km.reset(new MesonSectorIdeal(kaons));
        }
      }
      else if (pn == "rh") {
        // reversed hybrid per sector: mu* = mu - A n + B n^2 (U = A n - B n^2, n = total density), m* = m - C sigma^gs
        // (sigma = scalar density; C either sign):  rh A B C gs [rh AK BK CK gsK]
        vector<string> w; string t; while (ls >> t) w.push_back(t);
        if (w.size() == 4 || (w.size() == 9 && w[4] == "rh")) {
          MesonSectorScalarVector *mp = new MesonSectorScalarVector(0., 0., -stod(w[1]), 2., pions, {}, {}, -stod(w[0])); mp->SetPowerMass(stod(w[2]), stod(w[3])); pm.reset(mp);
          if (w.size() == 9) { MesonSectorScalarVector *mk = new MesonSectorScalarVector(0., 0., -stod(w[6]), 2., kaons, {}, {}, -stod(w[5])); mk->SetPowerMass(stod(w[7]), stod(w[8])); km.reset(mk); }
          else km.reset(new MesonSectorIdeal(kaons));
        }
      }
      else if (pn == "hy2") {
        // hybrid 2 per sector: Skyrme density channel mu* = mu - U(n), U = -A n + B n^2 (n = total density), and the effective-mass
        // (Stashko) channel M^2 = m^2 - a sigma + b sigma^2, sigma = sum_i n_s,i / M_i;  MesonSectorScalarVector with A_v = A, C = B, gamma = 2:
        //   p = sum_i p_id(T, mu_i - U(n); M_i) + (-a sigma^2/4 + b sigma^3/3) [GeV^4 -> GeV/fm^3] - A n^2/2 + 2 B n^3/3,
        //   stationary in sigma and n at the self-consistent values, so n_Q = dp/dmuQ.   token:  hy2 a b A B [hy2 aK bK AK BK]
        //   a dimensionless, b [GeV^-2], A [GeV fm^3], B [GeV fm^6]
        vector<string> w; string t; while (ls >> t) w.push_back(t);
        if (w.size() == 4 || (w.size() == 9 && w[4] == "hy2")) {
          pm.reset(new MesonSectorScalarVector(stod(w[0]), stod(w[1]), stod(w[3]), 2., pions, {}, {}, stod(w[2])));
          if (w.size() == 9) km.reset(new MesonSectorScalarVector(stod(w[5]), stod(w[6]), stod(w[8]), 2., kaons, {}, {}, stod(w[7])));
          else km.reset(new MesonSectorIdeal(kaons));
        }
      }
      else if (pn == "sv2") {
        // Stashko-type mass + repulsive density term (gamma = 2) per sector:  sv2 a b C [sv2 aK bK CK]
        vector<string> w; string t; while (ls >> t) w.push_back(t);
        if (w.size() == 3 || (w.size() == 7 && w[3] == "sv2")) {
          pm.reset(new MesonSectorScalarVector(stod(w[0]), stod(w[1]), stod(w[2]), 2., pions));
          if (w.size() == 7) km.reset(new MesonSectorScalarVector(stod(w[4]), stod(w[5]), stod(w[6]), 2., kaons));
          else km.reset(new MesonSectorIdeal(kaons));
        }
      }
      else if (pn == "smfv") {
        // scalar-vector model for pions (kaons ideal):  smfv a b C gamma [A_v]
        vector<double> v; double x; while (ls >> x) v.push_back(x);
        if (v.size() == 4) pm.reset(new MesonSectorScalarVector(v[0], v[1], v[2], v[3], pions));
        if (v.size() == 5) pm.reset(new MesonSectorScalarVector(v[0], v[1], v[2], v[3], pions, vector<double>(), vector<double>(), v[4]));
        km.reset(new MesonSectorIdeal(kaons));
      }
      else if (pn == "skyiv" || pn == "skypk" || pn == "smfg" || pn == "smfpk" || pn == "smfvk" || pn == "svrk" || pn == "walk" || pn == "sv2k" || pn == "walpk") {
        // one sector with pions and kaons:  skyiv Api Bpi AK BK G  |  skypk Api Bpi AK BK X G  |  smfg a b gK  |  smfpk a b aK bK c
        joint = true;
        vector<double> v; double x; while (ls >> x) v.push_back(x);
        vector<Sp> pk = pions; pk.insert(pk.end(), kaons.begin(), kaons.end());
        if (pn == "skyiv" && v.size() == 5) pm.reset(new MesonSectorSkyrmePiK(v[0], v[1], v[2], v[3], v[4], pk));
        if (pn == "skypk" && v.size() == 6) pm.reset(new MesonSectorSkyrmePiK(v[0], v[1], v[2], v[3], v[5], pk, v[4]));
        if (pn == "smfpk" && v.size() == 5) pm.reset(new MesonSectorScalarMeanFieldPiK(v[0], v[1], v[2], v[3], v[4], pk));
        if (pn == "walpk" && v.size() == 7) {
          // Walecka-type pi and K sectors with pi-K cross couplings:  walpk Bpp C gamma BKK CK BpK hK
          pm.reset(new MesonSectorWaleckaPiK(v[0], v[1], v[2], v[3], v[4], v[5], v[6], pk));
        }
        if ((pn == "walk" && v.size() == 4) || (pn == "sv2k" && v.size() == 5)) {
          // pions and kaons sharing the scalar field (g_K) and the vector density (h_K), gamma = 2:
          //   walk B C gK hK  (linear mass m* = m - g B n_s)   |   sv2k a b C gK hK  (Stashko-type mass)
          vector<double> g(pk.size(), 1.), h(pk.size(), 1.);
          double gK = (pn == "walk") ? v[2] : v[3], hK = (pn == "walk") ? v[3] : v[4];
          for (size_t i = pions.size(); i < pk.size(); ++i) { g[i] = gK; h[i] = hK; }
          MesonSectorScalarVector *m = (pn == "walk") ? new MesonSectorScalarVector(0., 0., v[1], 2., pk, g, h) : new MesonSectorScalarVector(v[0], v[1], v[2], 2., pk, g, h);
          if (pn == "walk") m->SetLinearMass(v[0]);
          pm.reset(m);
        }
        if (pn == "svrk" && v.size() == 4) {
          // repulsive-mass / attractive-density hybrid, pions and kaons share both fields:  svrk b C gK hK
          vector<double> g(pk.size(), 1.), h(pk.size(), 1.);
          for (size_t i = pions.size(); i < pk.size(); ++i) { g[i] = v[2]; h[i] = v[3]; }
          pm.reset(new MesonSectorScalarVector(0., v[0], -v[1], 2., pk, g, h));
        }
        if (pn == "smfvk" && v.size() == 5) {
          // scalar-vector model, kaons in the shared scalar field with coupling g_K, vector field for pions only:  smfvk a b C gamma gK
          vector<double> g(pk.size(), 1.), h(pk.size(), 1.);
          for (size_t i = pions.size(); i < pk.size(); ++i) { g[i] = v[4]; h[i] = 0.; }
          pm.reset(new MesonSectorScalarVector(v[0], v[1], v[2], v[3], pk, g, h));
        }
        if (pn == "smfg" && v.size() == 3) {
          vector<double> g(pk.size(), 1.); for (size_t i = pions.size(); i < pk.size(); ++i) g[i] = v[2];
          pm.reset(new MesonSectorScalarMeanField(v[0], v[1], pk, g));
        }
        km.reset(new MesonSectorIdeal(vector<Sp>()));
      }
      else {
        ls >> p1 >> p2; if (!(ls >> kn >> k1 >> k2)) { kn = "ideal"; k1 = k2 = 0; }
        pm.reset(MakeSector(pn, p1, p2, pions)); km.reset(MakeSector(kn, k1, k2, kaons));
      }
      if (!pm || !km) { cout << "error unknown_model" << endl << flush; continue; }
      ostringstream out; out << setprecision(10);
      bool ok = true;
      for (size_t k = 0; k < Ts.size() && ok; ++k) {
        try {
          vector<double> cp = pm->ChargeSusceptibilities(Ts[k], 4), ck = joint ? vector<double>(4, 0.) : km->ChargeSusceptibilities(Ts[k], 4);
          double c2 = rest[k][0] + cp[1] + ck[1], c4 = rest[k][1] + cp[3] + ck[3];
          if (mode == "serve")
            out << " " << c2 << " " << c4 << " " << cp[1] << " " << cp[3] << " " << ck[1] << " " << ck[3] << " "
                << pm->EffectiveMass(0) << " " << pm->MeanField() << " " << (joint ? pm->EffectiveMass(pions.size()) : km->EffectiveMass(0)) << " "
                << (joint ? ((pn == "skyiv" || pn == "skypk") ? static_cast<MesonSectorSkyrmePiK*>(pm.get())->SectorDensity(1)
                          : (pn == "smfpk" ? static_cast<MesonSectorScalarMeanFieldPiK*>(pm.get())->Sigma(1) : pm->MeanField())) : km->MeanField())
                << " " << ChargedKaonChi2(joint ? *pm : *km, Ts[k]) << " " << ChargedKaonChi2(joint ? *pm : *km, Ts[k], true);
          else
            out << fixed << setprecision(1) << Ts[k] * 1e3 << setprecision(8) << " " << c2 << " " << c4 << " " << c4 / c2 << " " << cp[1] << " " << cp[3]
                << " " << ck[1] << " " << ck[3] << " " << pm->EffectiveMass(0) * 1e3 << " " << -pm->EffectiveChemicalPotential(0) * 1e3 << " " << pm->MeanField()
                << " " << km->EffectiveMass(0) * 1e3 << " " << -km->EffectiveChemicalPotential(0) * 1e3 << " " << km->MeanField() << "\n";
        } catch (exception &e) { ok = false; }
      }
      if (mode == "serve") cout << (ok ? "ok" : "fail") << out.str() << endl << flush;
      else cout << "# T chi2Q chi4Q ratio | pion chi2Q chi4Q | kaon chi2Q chi4Q | m*pi+ U_pi [MeV] mf_pi | m*K+ U_K [MeV] mf_K   request: " << line << "\n" << out.str();
    }
    return 0;
  }

  // ------------------------------------------------------------------ tests
  string list = argc > 2 ? argv[2] : "PDG2025";
  ThermalParticleSystem TPS(ListPath(list));
  ThermalModelIdeal model(&TPS); model.SetStatistics(true); model.SetUseWidth(ThermalParticle::ZeroWidth);
  vector<Sp> pions = MesonSectorModel::FromList(&TPS, {211, 111, -211}), kaons = MesonSectorModel::FromList(&TPS, {321, 311, -311, -321});
  double T = 0.140;

  cout << "1) zero-coupling limits vs exact ideal gas (Thermal-FIST Particle::chi), T = 140 MeV" << endl;
  for (auto *sp : {&pions, &kaons}) {
    ThermalModelParameters par; par.T = T;
    double ex2 = 0., ex4 = 0.;
    for (auto &s : *sp) if (s.charge != 0) { ex2 += TPS.ParticleByPDG(s.pdg).chi(2, par, false, 0.); ex4 += TPS.ParticleByPDG(s.pdg).chi(4, par, false, 0.); }
    cout << "   " << (*sp)[0].name.substr(0, 1) << "-sector exact: chi2 = " << ex2 << "  chi4 = " << ex4 << endl;
    vector<unique_ptr<MesonSectorModel>> ms;
    ms.emplace_back(new MesonSectorIdeal(*sp)); ms.emplace_back(new MesonSectorScalarMeanField(0., 0., *sp));
    ms.emplace_back(new MesonSectorSkyrme(0., 0., *sp)); ms.emplace_back(new MesonSectorHybrid(0., 0., *sp)); ms.emplace_back(new MesonSectorEMM(1.e3, *sp));
    for (auto &m : ms) { auto c = m->ChargeSusceptibilities(T, 4); cout << "     " << setw(10) << m->Name() << "  chi2 = " << c[1] << "  chi4 = " << c[3] << endl; }
  }

  cout << "2) thermodynamic consistency (normal phase): n_Q vs dp/dmuQ, T = 140 MeV, muQ = 40 MeV" << endl;
  {
    vector<unique_ptr<MesonSectorModel>> ms;
    ms.emplace_back(new MesonSectorEMM(0.133, pions));
    ms.emplace_back(new MesonSectorScalarMeanField(0.93, 11.39 / 0.14 / 0.14, pions));
    ms.emplace_back(new MesonSectorSkyrme(0.05, 2.0, pions));
    ms.emplace_back(new MesonSectorSkyrme(0.5, 50.0, kaons));
    ms.emplace_back(new MesonSectorHybrid(0.05, 2.0, pions));
    ms.emplace_back(new MesonSectorHybrid(0.5, 50.0, kaons));
    for (auto &m : ms) {
      double mu = 0.040, d = 1.e-4;
      auto P = [&](double x) { m->Solve(T, x); return m->Pressure(); };
      double dpdmu = (-P(mu + 2 * d) + 8 * P(mu + d) - 8 * P(mu - d) + P(mu - 2 * d)) / (12 * d);
      m->Solve(T, mu);
      cout << "   " << setw(10) << m->Name() << " (" << m->GetSpecies(0).name << ")  n_Q = " << m->ChargeDensity() << "  dp/dmuQ = " << dpdmu
           << "  rel.diff = " << (dpdmu / m->ChargeDensity() - 1.) << endl;
    }
  }

  cout << "3) stability of chi4 against the Taylor grid (h, K), T = 140 MeV" << endl;
  {
    vector<unique_ptr<MesonSectorModel>> ms;
    ms.emplace_back(new MesonSectorEMM(0.133, pions));
    ms.emplace_back(new MesonSectorScalarMeanField(0.93, 11.39 / 0.14 / 0.14, pions));
    ms.emplace_back(new MesonSectorSkyrme(0.05, 2.0, pions));
    ms.emplace_back(new MesonSectorHybrid(0.05, 2.0, pions));
    for (auto &m : ms) {
      cout << "   " << setw(10) << m->Name();
      for (auto hk : vector<pair<double, int>>{{0.05, 4}, {0.08, 5}, {0.12, 5}, {0.08, 6}}) {
        auto c = m->ChargeSusceptibilities(T, 4, hk.first, hk.second);
        cout << "  (h=" << hk.first << ",K=" << hk.second << ") chi4=" << setprecision(9) << c[3];
      }
      cout << setprecision(10) << endl;
    }
  }

  cout << "4) existing EMM: native TF route (GeneralizedDensity + CalculateChargeFluctuations) vs MesonSectorEMM, pions + kaons" << endl;
  {
    MesonSectorEMM ep(0.133, pions), ek(0.160, kaons);
    for (double TT : {0.120, 0.140, 0.160}) {
      for (long long pdg : {211LL, 111LL, -211LL}) { ThermalParticle &p = TPS.ParticleByPDG(pdg); p.SetGeneralizedDensity(new EffectiveMassModel(p, new EMMFieldPressureChPT(p.Mass(), 0.133))); }
      for (long long pdg : {321LL, 311LL, -311LL, -321LL}) { ThermalParticle &p = TPS.ParticleByPDG(pdg); p.SetGeneralizedDensity(new EffectiveMassModel(p, new EMMFieldPressureChPT(p.Mass(), 0.160))); }
      model.SetTemperature(TT); model.SetElectricChemicalPotential(0.); model.FillChemicalPotentials(); model.CalculatePrimordialDensities();
      vector<double> q(TPS.ComponentsNumber()); for (int i = 0; i < TPS.ComponentsNumber(); ++i) q[i] = TPS.Particle(i).ElectricCharge();
      vector<double> nat = model.CalculateChargeFluctuations(q, 4);
      for (long long pdg : {211LL, 111LL, -211LL, 321LL, 311LL, -311LL, -321LL}) TPS.ParticleByPDG(pdg).ClearGeneralizedDensity();
      vector<double> mine = ChargeSusceptibilitiesHRGWithMesonSectors(&model, {&ep, &ek}, TT, 4);
      cout << "   T = " << TT * 1e3 << "  native chi2 = " << nat[1] << " chi4 = " << nat[3] << "   MesonSectorEMM chi2 = " << mine[1] << " chi4 = " << mine[3] << endl;
    }
  }
  return 0;
}
