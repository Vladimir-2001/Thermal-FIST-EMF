/*
 * Thermal-FIST package
 *
 * Neutron-star matter in the density-dependent HRG (DD-HRG) of
 * Vovchenko, Kuznietsov, Moss, arXiv:2609.05777, Sec. 3:
 *
 *   v({n}) = - sum_{i,j in B} a_ij n_i n_j / (1 + c n_B)       (Clausius-like, Eq. 5)
 *   f_i    = exp(-4 eta_i - 8 eta_i^2), eta_i = 1/4 sum_j b_ij n_j  (TVM,  Eq. 5)
 *
 * with isospin-dependent a_ij, b_ij and a separate (identical) construction
 * in the antibaryon sector.  Electrons and muons are ideal Fermi gases;
 * beta equilibrium + charge neutrality, mu_S = 0.
 *
 * GNU General Public License (GPLv3 or later)
 */
#include <string.h>
#include <fstream>
#include <iostream>
#include <sstream>
#include <iomanip>
#include <cmath>
#include <map>
#include <vector>

#include "HRGBase.h"
#include "HRGEV.h"
#include "HRGVDW.h"
#include "HRGRealGas.h"

#include "ThermalFISTConfig.h"

using namespace std;

#ifdef ThermalFIST_USENAMESPACE
using namespace thermalfist;
#endif

/**
 * Multi-component Clausius mean field
 *   v = sum_s [ - sum_{i,j in s} a_ij n_i n_j / (1 + c n_s) ],  n_s = sum_{i in s} n_i
 * where s labels disjoint sectors (1 = baryons, 2 = antibaryons; 0 = no mean field).
 * Reduces to MeanFieldModelMultiVDW for c = 0 and to MeanFieldModelClausius for a_ij = a.
 */
class MeanFieldModelMultiClausius : public MeanFieldModelMultiBase {
public:
  MeanFieldModelMultiClausius(const vector<vector<double>> &a, double c, const vector<int> &sector)
    : MeanFieldModelMultiBase(a.size()), m_a(a), m_c(c), m_sector(sector)
  {
    // symmetrize
    for (int i = 0; i < m_N; ++i)
      for (int j = 0; j < m_N; ++j)
        m_a[i][j] = 0.5 * (a[i][j] + a[j][i]);
    ComputeComponents();
    m_Qs = vector<double>(3, 0.);
    m_ns = vector<double>(3, 0.);
  }
  virtual ~MeanFieldModelMultiClausius() {}

  virtual void SetDensities(const vector<double> &n) {
    MeanFieldModelMultiBase::SetDensities(n);
    m_ns.assign(3, 0.);
    m_Qs.assign(3, 0.);
    m_Qi.assign(m_componentsNumber, 0.);
    for (int I = 0; I < m_componentsNumber; ++I) {
      int ti = m_componentsFrom[I];
      int s = m_sector[ti];
      if (s == 0) continue;
      m_ns[s] += m_densities_components[I];
      for (int J = 0; J < m_componentsNumber; ++J) {
        int tj = m_componentsFrom[J];
        if (m_sector[tj] != s) continue;
        m_Qi[I] += 2. * m_a[ti][tj] * m_densities_components[J];
      }
      m_Qs[s] += 0.5 * m_Qi[I] * m_densities_components[I];
    }
  }

  virtual double v() const {
    double ret = 0.;
    for (int s = 1; s <= 2; ++s)
      ret += -m_Qs[s] / (1. + m_c * m_ns[s]);
    return ret;
  }
  // Q_i = dQ/dn_i, Q_ij = 2 a_ij ; derivatives of D^{-1} with D = 1 + c n_s
  virtual double dv(int i) const {
    int s = m_sector[i];
    if (s == 0) return 0.;
    double D = 1. + m_c * m_ns[s];
    double Qi = m_Qi[m_components[i]];
    return -Qi / D + m_c * m_Qs[s] / D / D;
  }
  virtual double d2v(int i, int j) const {
    int s = m_sector[i];
    if (s == 0 || m_sector[j] != s) return 0.;
    double D = 1. + m_c * m_ns[s];
    double Qi = m_Qi[m_components[i]], Qj = m_Qi[m_components[j]];
    double Q = m_Qs[s], c = m_c;
    return -(2. * m_a[i][j]) / D + c * (Qi + Qj) / (D * D) - 2. * c * c * Q / (D * D * D);
  }
  virtual double d3v(int i, int j, int k) const {
    int s = m_sector[i];
    if (s == 0 || m_sector[j] != s || m_sector[k] != s) return 0.;
    double D = 1. + m_c * m_ns[s], c = m_c, Q = m_Qs[s];
    double Qi = m_Qi[m_components[i]], Qj = m_Qi[m_components[j]], Qk = m_Qi[m_components[k]];
    double Qij = 2. * m_a[i][j], Qik = 2. * m_a[i][k], Qjk = 2. * m_a[j][k];
    return -((Qij + Qik + Qjk) * (-c / pow(D, 2)) + (Qi + Qj + Qk) * (2. * c * c / pow(D, 3))
             + Q * (-6. * c * c * c / pow(D, 4)));
  }
  virtual double d4v(int i, int j, int k, int l) const {
    int s = m_sector[i];
    if (s == 0 || m_sector[j] != s || m_sector[k] != s || m_sector[l] != s) return 0.;
    double D = 1. + m_c * m_ns[s], c = m_c, Q = m_Qs[s];
    double Qi = m_Qi[m_components[i]], Qj = m_Qi[m_components[j]];
    double Qk = m_Qi[m_components[k]], Ql = m_Qi[m_components[l]];
    double S2 = 2. * (m_a[i][j] + m_a[i][k] + m_a[i][l] + m_a[j][k] + m_a[j][l] + m_a[k][l]);
    return -(S2 * (2. * c * c / pow(D, 3)) + (Qi + Qj + Qk + Ql) * (-6. * pow(c, 3) / pow(D, 4))
             + Q * (24. * pow(c, 4) / pow(D, 5)));
  }
  virtual double dvdT() const { return 0.; }

protected:
  virtual void ComputeComponents() {
    m_components = vector<int>(m_N, 0);
    m_componentsFrom.clear();
    map<vector<double>, int> MapMF;
    m_componentsNumber = 0;
    for (int i = 0; i < m_N; ++i) {
      vector<double> param(m_a[i]);
      param.push_back(m_sector[i]);
      if (MapMF.count(param) == 0) {
        MapMF[param] = m_componentsNumber;
        m_componentsFrom.push_back(i);
        m_componentsNumber++;
      }
      m_components[i] = MapMF[param];
    }
    printf("Clausius mean-field components: %d\n", m_componentsNumber);
  }
  vector<vector<double>> m_a;
  double m_c;
  vector<int> m_sector;
  vector<double> m_Qs, m_ns, m_Qi;
};

map<string, double> params = {
  {"muBmin", 0.990},    // GeV (see NOTE below)
  {"muBfine", 0.990},   // GeV, use muBstepfine below this value
  {"muBstepfine", 0.0005},
  {"muBmax", 2.000},    // GeV
  {"muBstep", 0.005},   // GeV
  {"include_leptons", 1},
  {"include_mesons", 1}, // non-interacting mesons (absent at T=0 unless |mu| > m)
  // Symmetric-matter Clausius-TVM parameters (K0 = 320 MeV, E/A=-16 MeV, n0=0.16 fm^-3)
  {"a", 0.42718},       // GeV fm^3, a = (a_nn + a_pn)/2
  {"b", 2.56810},       // fm^3,     b = (b_nn + b_pn)/2
  {"c", 3.0},           // fm^3
  {"ra", 2.6921},       // a_pn / a_nn  (fitted to J = 32.5 MeV, L = 58.9 MeV for c = 3)
  {"rb", 1.7595},       // b_pn / b_nn
  {"rule", 2},          // 0: isospin blind, 1: x_ij = xbar + dx * I3_i I3_j, 2: like/unlike by sign(I3_i I3_j) (as in NeutronStars-DDHRG-c0)
  {"ev", 0},            // 0: TVM, 1: CS, 2: VDW
  {"snm", 0},           // 1: symmetric nuclear matter test (nucleons only, Q/B = 1/2, no leptons)
  {"compute_cs2", 0},   // 1: also evaluate the (expensive) analytic cs2 from susceptibilities
  {"debug", 0},         // 1: print every charge-neutrality trial
  {"bec", 1},           // 1: enforce mu_i <= m_i for bosons at T=0 (muQ >= -m_pi) and add the pi- condensate
  {"gibbs", 1},         // 1: neutral state = min over muQ of P_tot on two continued branches (Gibbs mixed phases)
  {"scanQ", 0},         // 1: diagnostic hysteresis sweep in muQ at muB = muBmin, then exit
  {"scanQ_lo", -0.05}, {"scanQ_hi", 0.03}, {"scanQ_step", 0.002},
  {"T", 0.},            // GeV
  {"muQinit", -0.135}   // GeV, initial guess for muQ at muBmin
};
// NOTE (T=0, mu-driven solver): below ~0.7 n0 uniform beta-equilibrated matter coexists with a dense,
// nearly symmetric (charged) solution at the same (muB, muQ), and the real-gas Broyden solver jumps
// between them.  Start the scan at muBmin ~ 0.99 GeV (crust region is replaced by BPS in the TOV step).
// rule=1 gives negative b_ij for |I3|>=1 pairs (Sigma-Sigma, Delta-Delta) and a density collapse near 3.9 n0
// for c=3; rule=2 (default) keeps b_ij in {b_nn, b, b_pn}.
// gibbs=1 is required beyond the isospin-polarization transition of the isospin-dependent model
// (n_Q(muQ) jumps across zero at muQ ~ -1 MeV: n+Delta- rich vs p+Delta++ rich phases): ~2.8 n0 for c=0,
// ~4.1 n0 for c=3, ~6 n0 for c=4.5. For c=0 the stock EV inversion (nsolBroydenComponents) converges very
// slowly above ~2.7 n0 (f ~ 1e-3); the density-driven Python solver in fig1-check/t0solver is faster there.

void ReadParametersFromFileNS(const string &filename)
{
  if (filename == "") return;
  ifstream fin(filename);
  if (!fin.is_open()) { cerr << "Cannot open " << filename << endl; return; }
  string line;
  while (getline(fin, line)) {
    if (line.empty() || line[0] == '#') continue;
    istringstream iss(line);
    string param; double val;
    if (!(iss >> param)) continue;
    if (param[0] == '#') continue;
    if (!(iss >> val)) break;
    params[param] = val;
  }
}

int main(int argc, char *argv[])
{
  string params_file = (argc > 1) ? argv[1] : "";
  ReadParametersFromFileNS(params_file);
  string outputfile = (argc > 2) ? argv[2] : "NSMatter-DDHRG-ClausiusTVM.dat";

  const bool snm = params["snm"] != 0.;
  const bool include_leptons = (params["include_leptons"] != 0.) && !snm;
  const bool include_mesons = (params["include_mesons"] != 0.) && !snm;
  const int rule = static_cast<int>(params["rule"]);
  const int evtype = static_cast<int>(params["ev"]);

  vector<string> lists = {string(ThermalFIST_INPUT_FOLDER) + "/list/PDG2025/list.dat"};
  if (include_leptons)
    lists.push_back(string(ThermalFIST_INPUT_FOLDER) + "/list/electroweak/list-charged-leptons.dat");
  ThermalParticleSystem TPS(lists);
  for (int i = static_cast<int>(TPS.Particles().size()) - 1; i >= 0; --i) {
    const auto &p = TPS.Particle(i);
    long long pdg = llabs(p.PdgId());
    bool lepton = (pdg == 11 || pdg == 13 || pdg == 15);
    bool keep = true;
    if (snm) keep = (pdg == 2212 || pdg == 2112);
    else if (p.BaryonCharge() == 0 && !lepton && !include_mesons) keep = false;
    if (!keep) TPS.RemoveParticleAt(i);
  }
  cout << "Species: " << TPS.Particles().size() << endl;

  // optional direct input: "ann anp" replace "a ra", "bnn bnp" replace "b rb"
  if (params.count("ann") && params.count("anp")) { params["a"] = 0.5 * (params["ann"] + params["anp"]); params["ra"] = params["anp"] / params["ann"]; }
  if (params.count("bnn") && params.count("bnp")) { params["b"] = 0.5 * (params["bnn"] + params["bnp"]); params["rb"] = params["bnp"] / params["bnn"]; }
  ostringstream paramline;  // written to the table as "# params: ..." (used by Plot-FistNS.ps1 for the legend)

  ThermalModelRealGas *model = new ThermalModelRealGas(&TPS);
  {
    const int N = model->TPS()->ComponentsNumber();
    const double a = params["a"], b = params["b"], c = params["c"];
    const double ra = params["ra"], rb = params["rb"];
    const double ann = 2. * a / (1. + ra), apn = ra * ann;
    const double bnn = 2. * b / (1. + rb), bpn = rb * bnn;
    // x_ij = xbar + dx I3_i I3_j  reproduces x_nn, x_pn for nucleons (I3 = +-1/2)
    const double da = 2. * (ann - apn), db = 2. * (bnn - bpn);

    vector<vector<double>> aij(N, vector<double>(N, 0.)), bij(N, vector<double>(N, 0.));
    vector<int> sector(N, 0);
    vector<double> i3(N, 0.);
    for (int i = 0; i < N; ++i) {
      const auto &p = model->TPS()->Particle(i);
      i3[i] = p.ElectricCharge() - 0.5 * (p.BaryonCharge() + p.Strangeness() + p.Charm());
      if (p.BaryonCharge() > 0) sector[i] = 1;
      if (p.BaryonCharge() < 0) sector[i] = 2;
    }
    for (int i = 0; i < N; ++i) for (int j = 0; j < N; ++j) {
      if (sector[i] == 0 || sector[i] != sector[j]) continue;
      double prod = i3[i] * i3[j];
      if (rule == 0) { aij[i][j] = a; bij[i][j] = b; }
      else if (rule == 1) { aij[i][j] = a + da * prod; bij[i][j] = b + db * prod; }
      else {
        if (fabs(prod) < 1e-12) { aij[i][j] = a; bij[i][j] = b; }
        else if (prod > 0.) { aij[i][j] = ann; bij[i][j] = bnn; }
        else { aij[i][j] = apn; bij[i][j] = bpn; }
      }
    }
    ExcludedVolumeModelBase *ev = (evtype == 1) ? (ExcludedVolumeModelBase*)new ExcludedVolumeModelCS()
                                : (evtype == 2) ? (ExcludedVolumeModelBase*)new ExcludedVolumeModelVDW()
                                                : (ExcludedVolumeModelBase*)new ExcludedVolumeModelTVM();
    model->SetExcludedVolumeModel(new ExcludedVolumeModelCrosstermsGeneralized(ev, bij));
    model->SetMeanFieldModel(new MeanFieldModelMultiClausius(aij, c, sector));
    cout << "a=" << a << " b=" << b << " c=" << c << " a_nn=" << ann << " a_pn=" << apn
         << " b_nn=" << bnn << " b_pn=" << bpn << " rule=" << rule << " ev=" << evtype << endl;
    paramline << "# params: model=DDHRG-ClausiusTVM a_nn=" << ann << " a_np=" << apn << " b_nn=" << bnn
              << " b_np=" << bpn << " c=" << c << " rule=" << rule << " ev=" << (evtype == 1 ? "CS" : evtype == 2 ? "VDW" : "TVM");
  }

  model->SetUseWidth(false);
  model->SetStatistics(true);
  model->SetCalculationType(IdealGasFunctions::Quadratures);

  // PDG ids of reported species
  vector<pair<string, long long>> spec = {
    {"Yp", 2212}, {"Yn", 2112}, {"YSig-", 3112}, {"YSig0", 3212}, {"YSig+", 3222}, {"YLambda", 3122},
    {"YDelta-", 1114}, {"YDelta0", 2114}, {"YDelta+", 2214}, {"YDelta++", 2224}, {"YXi-", 3312}, {"YXi0", 3322},
    {"Ye", 11}, {"Ymu", 13}, {"Ypi-", -211}};

  ofstream fout(outputfile);
  const int w = 16;
  fout << setw(w) << "#T[GeV]" << setw(w) << "muB[GeV]" << setw(w) << "muQ[GeV]" << setw(w) << "muS[GeV]"
       << setw(w) << "nB[n0]" << setw(w) << "nQ[n0]" << setw(w) << "P[GeV/fm3]" << setw(w) << "e[GeV/fm3]"
       << setw(w) << "s[GeV/fm3]" << setw(w) << ((params["gibbs"] != 0. && !snm) ? "chi" : "vs2");
  for (auto &s : spec) fout << setw(w) << s.first;
  fout << setw(w) << "Yother" << endl;
  fout << paramline.str() << endl;
  fout << setprecision(9);

  const double n0 = 0.16;
  model->SetTemperature(params["T"]);
  model->ConstrainMuS(false);
  model->SetStrangenessChemicalPotential(0.);
  if (snm) {
    model->SetQoverB(0.5);
    model->ConstrainMuQ(true);
    model->SetElectricChemicalPotential(0.);
  } else {
    model->SetQoverB(0.);
    model->ConstrainMuQ(true);
    model->SetElectricChemicalPotential(-0.001);
  }

  // Diagnostic: hysteresis sweep in muQ at fixed muB = muBmin (reveals coexisting branches)
  if (params["scanQ"] != 0.) {
    double muB = params["muBmin"];
    model->SetBaryonChemicalPotential(muB);
    double q0 = params["scanQ_lo"], q1 = params["scanQ_hi"], dq = params["scanQ_step"];
    for (int dir = 0; dir < 3; ++dir) {
      vector<double> prevMuStar; double prevQ = 0.; bool have = false;
      int nsteps = static_cast<int>((q1 - q0) / dq + 0.5);
      for (int k = 0; k <= nsteps; ++k) {
        double muQ = (dir == 1) ? q1 - k * dq : q0 + k * dq;
        model->SetElectricChemicalPotential(muQ);
        model->FillChemicalPotentials();
        if (dir == 2) model->SetMultipleSolutionsMode(true);
        else if (have) {
          vector<double> init(prevMuStar);
          for (size_t i = 0; i < init.size(); ++i) init[i] += model->TPS()->Particle(i).ElectricCharge() * (muQ - prevQ);
          model->SetMuStar(init);
        }
        model->CalculatePrimordialDensities();
        model->SetMultipleSolutionsMode(false);
        prevMuStar = model->GetMuStar(); prevQ = muQ; have = true;
        double nB = model->BaryonDensity();
        cout << "SCAN " << (dir == 0 ? "up  " : (dir == 1 ? "down" : "maxP")) << " muQ=" << muQ << " nB/n0=" << nB / n0
             << " nQ/n0=" << model->ElectricChargeDensity() / n0 << " P=" << model->Pressure()
             << " YDm=" << model->GetDensity(1114, Feeddown::Primordial) / nB
             << " YDpp=" << model->GetDensity(2224, Feeddown::Primordial) / nB
             << " Yp=" << model->GetDensity(2212, Feeddown::Primordial) / nB
             << " ok=" << model->IsLastSolutionOK() << endl;
      }
    }
    return 0;
  }

  vector<double> grid;
  for (double mu = params["muBmin"]; mu < params["muBfine"] - 1e-9; mu += params["muBstepfine"]) grid.push_back(mu);
  for (double mu = params["muBfine"]; mu <= params["muBmax"] + 1e-9; mu += params["muBstep"]) grid.push_back(mu);

  // T = 0 Bose condensation bound: every boson must satisfy mu_i = B_i muB + Q_i muQ + S_i muS <= m_i.
  // For mesons at muS = 0 this restricts muQ to [-m_pi-, +m_pi+]. If neutrality would require
  // muQ < -m_pi (i.e. mu_e > m_pi), the ground state has muQ = -m_pi and a pi- condensate whose density
  // equals the net positive charge left at that muQ (P_c = 0, e_c = m_pi * n_c, s_c = 0).
  double muQmin = -1.e9, muQmax = 1.e9;
  int pdgBEC = 0; double mBEC = 0.;
  if (params["bec"] != 0. && !snm) {
    for (int i = 0; i < model->TPS()->ComponentsNumber(); ++i) {
      const auto &pp = model->TPS()->Particle(i);
      if (pp.Statistics() != -1 || pp.BaryonCharge() != 0 || pp.ElectricCharge() == 0) continue;
      double q = pp.ElectricCharge(), m = pp.Mass();
      if (q < 0 && -m / fabs(q) > muQmin) { muQmin = -m / fabs(q); pdgBEC = pp.PdgId(); mBEC = m / fabs(q); }
      if (q > 0) muQmax = min(muQmax, m / q);
    }
    if (pdgBEC != 0) cout << "BEC bound: muQ >= " << muQmin << " GeV (condensing species PDG " << pdgBEC << ")" << endl;
  }

  double wt1 = get_wall_time();
  int written = 0;
  double muQguess = snm ? 0. : params["muQinit"];
  bool haveRef = false;
  vector<double> muStarRef;
  double muBRef = 0., muQRef = 0.;
  // ---------------------------------------------------------------------------------------------
  // Gibbs mode (gibbs=1): the neutral state minimizes the convex P_tot(muQ) (leptons included in the
  // particle list) over muQ >= muQmin. P_tot is evaluated on two hadronic branches, each followed by
  // continuation of mu*: branch A (the one continued from low density) and branch B (seeded on the
  // positively charged side). A smooth minimum = uniform matter; a kink = Gibbs mixed phase of an
  // A-phase and a B-phase at the same (muB, muQ) with volume fraction chi fixed by global neutrality;
  // the bound muQmin = pi- condensate. This is what is needed beyond the isospin-polarization
  // instability of the c=0 (VDW-TVM) isospin-dependent model (~2.8 n0), where n_Q(muQ) jumps across 0.
  // ---------------------------------------------------------------------------------------------
  if (params["gibbs"] != 0. && !snm) {
    struct St { vector<double> ms; double muB, muQ, P, nQ, nB, e; vector<double> y; bool ok; };
    auto solveFrom = [&](const St &ref, double muB, double muQ) {
      model->SetBaryonChemicalPotential(muB);
      model->SetElectricChemicalPotential(muQ);
      model->FillChemicalPotentials();
      if (!ref.ms.empty()) {
        vector<double> init(ref.ms);
        for (size_t i = 0; i < init.size(); ++i) {
          const auto &pp = model->TPS()->Particle(i);
          init[i] += pp.BaryonCharge() * (muB - ref.muB) + pp.ElectricCharge() * (muQ - ref.muQ);
        }
        model->SetMuStar(init);
      }
      model->CalculatePrimordialDensities();
      St r; r.ms = model->GetMuStar(); r.muB = muB; r.muQ = muQ; r.P = model->Pressure();
      r.nQ = model->ElectricChargeDensity(); r.nB = model->BaryonDensity(); r.e = model->EnergyDensity();
      r.ok = model->IsLastSolutionOK() && std::isfinite(r.P);
      for (auto &sp : spec) r.y.push_back(model->GetDensity(sp.second, Feeddown::Primordial));
      return r;
    };
    St refA, refB; refA.muB = refB.muB = grid.front(); refA.muQ = params["muQinit"]; refB.muQ = 0.02;
    bool haveB = false;
    double qprev = params["muQinit"], dqlast = 0.008;
    for (double muB : grid) {
      double q = qprev, chi = 1., nCondG = 0.; string phase = "uniform";
      St A, B, S0, P1, P2;
      for (int attempt = 0; attempt < 2; ++attempt) {
        // adaptive muQ window: wide enough for the expected shift of the neutral point, narrow enough
        // to avoid solving at far-off (stiff, slowly converging) states
        const double win = (attempt == 0) ? std::min(0.02, std::max(0.003, 2.5 * fabs(dqlast))) : 0.02;
        // seed branch B on the positive side if we do not have it yet (continue A to the positive side)
        if (!haveB || attempt > 0) {
          // seed B deep on the positive side (muQ = +30 MeV, p/Delta++-rich), then bring it to the window
          St emp, b0 = solveFrom(emp, muB, 0.03);
          if (!b0.ok || b0.nQ <= 0.) b0 = solveFrom(refA, muB, 0.03);
          refB = solveFrom(b0, muB, qprev + win); haveB = true;
        }
        auto best = [&](double q, St *sa, St *sb) {
          St a = solveFrom(refA, muB, q), b = solveFrom(refB, muB, q);
          if (sa) *sa = a; if (sb) *sb = b;
          double PA = a.ok ? a.P : -1e30, PB = b.ok ? b.P : -1e30;
          return std::max(PA, PB);
        };
        double lo = std::max(qprev - win, muQmin), hi = qprev + win;
        // Brent minimization (golden section + parabolic) of P_tot(muQ)
        const double cg = 0.3819660112501051;
        double x = lo + cg * (hi - lo), wv = x, v = x, fx = best(x, nullptr, nullptr), fw = fx, fv = fx, d = 0., e = 0.;
        for (int it = 0; it < 80; ++it) {
          double xm = 0.5 * (lo + hi), tol1 = 1e-8 + 1e-6 * fabs(x), tol2 = 2. * tol1;
          if (fabs(x - xm) <= tol2 - 0.5 * (hi - lo)) break;
          double u;
          if (fabs(e) > tol1) {
            double r = (x - wv) * (fx - fv), q = (x - v) * (fx - fw), pp = (x - v) * q - (x - wv) * r;
            q = 2. * (q - r); if (q > 0.) pp = -pp; q = fabs(q);
            double etemp = e; e = d;
            if (fabs(pp) >= fabs(0.5 * q * etemp) || pp <= q * (lo - x) || pp >= q * (hi - x)) { e = (x >= xm) ? lo - x : hi - x; d = cg * e; }
            else { d = pp / q; u = x + d; if (u - lo < tol2 || hi - u < tol2) d = (xm - x >= 0 ? tol1 : -tol1); }
          } else { e = (x >= xm) ? lo - x : hi - x; d = cg * e; }
          u = (fabs(d) >= tol1) ? x + d : x + (d >= 0 ? tol1 : -tol1);
          double fu = best(u, nullptr, nullptr);
          if (fu <= fx) { if (u >= x) lo = x; else hi = x; v = wv; fv = fw; wv = x; fw = fx; x = u; fx = fu; }
          else { if (u < x) lo = u; else hi = u;
            if (fu <= fw || wv == x) { v = wv; fv = fw; wv = u; fw = fu; } else if (fu <= fv || v == x || v == wv) { v = u; fv = fu; } }
        }
        q = x;
        best(q, &A, &B);
        const double h = 2e-5;
        St AL, BL, AR, BR; best(std::max(q - h, muQmin), &AL, &BL); best(q + h, &AR, &BR);
        St L = (AL.ok && (!BL.ok || AL.P >= BL.P)) ? AL : BL, R = (AR.ok && (!BR.ok || AR.P >= BR.P)) ? AR : BR;
        S0 = (A.ok && (!B.ok || A.P >= B.P)) ? A : B;
        chi = 1.; nCondG = 0.; phase = "uniform";
        P1 = S0; P2 = S0;
        if (q - muQmin < 1e-5 && solveFrom(S0, muB, muQmin).nQ > 0.) {
          // minimum sits on the Bose bound: muQ = -m_pi, condensate carries the excess positive charge
          q = muQmin; S0 = solveFrom(S0, muB, q); P1 = P2 = S0; phase = "BEC"; nCondG = S0.nQ;
        }
        else {
          // Gibbs pair: two distinct states of (nearly) equal pressure and opposite charge at q*
          bool pairAB = A.ok && B.ok && fabs(A.nQ - B.nQ) > 0.01 * n0 && A.nQ * B.nQ < 0. && fabs(A.P - B.P) < 1e-6 * fabs(A.P) + 1e-9;
          bool pairLR = fabs(L.nQ - R.nQ) > 0.01 * n0 && L.nQ * R.nQ < 0.;
          if (pairAB || pairLR) {
            St l = pairAB ? A : solveFrom(L, muB, q), r = pairAB ? B : solveFrom(R, muB, q);
            P1 = l; P2 = r; chi = -r.nQ / (l.nQ - r.nQ); phase = "mixed";
            if (!(chi >= 0. && chi <= 1.)) { chi = 1.; P1 = P2 = S0; phase = "unresolved"; }
          }
          else if (fabs(S0.nQ) > 1e-4 * n0) {
            phase = "unresolved";
            if (attempt == 1)
              cerr << "WARNING: muB=" << muB << " neutral state not resolved (nQ/n0=" << S0.nQ / n0
                   << "); near a phase boundary or inside the low-density instability region" << endl;
          }
        }
        if (phase != "unresolved") break;
      }
      double nB = chi * P1.nB + (1. - chi) * P2.nB;
      double eps = chi * P1.e + (1. - chi) * P2.e + mBEC * nCondG;
      double Pv = 0.5 * (P1.P + P2.P);
      fout << setw(w) << model->Parameters().T << setw(w) << muB << setw(w) << q << setw(w) << 0.
           << setw(w) << nB / n0 << setw(w) << (chi * P1.nQ + (1 - chi) * P2.nQ - nCondG) / n0
           << setw(w) << Pv << setw(w) << eps << setw(w) << 0. << setw(w) << chi;
      double ylisted = 0.;
      for (size_t k = 0; k < spec.size(); ++k) {
        double y = (chi * P1.y[k] + (1. - chi) * P2.y[k]) / nB;
        if (spec[k].second == pdgBEC) y += nCondG / nB;
        fout << setw(w) << y;
        if (spec[k].second != 11 && spec[k].second != 13 && spec[k].second != -211) ylisted += y;
      }
      fout << setw(w) << 1. - ylisted << endl;
      cout << "muB=" << muB << " muQ=" << q << " nB/n0=" << nB / n0 << " P=" << Pv << " " << phase
           << " chi=" << chi << " nc/n0=" << nCondG / n0 << endl;
      // update branch references: A = negative/uniform phase, B = positive phase
      if (phase == "mixed") { if (P1.nQ < P2.nQ) { refA = P1; refB = P2; } else { refA = P2; refB = P1; } }
      else { refA = S0; if (B.ok && B.nQ > S0.nQ + 0.01 * n0) refB = B; else haveB = false; }
      dqlast = q - qprev; qprev = q; ++written;
    }
    fout.close();
    cout << "Wrote " << written << " rows to " << outputfile << " in " << (get_wall_time() - wt1) << " s"
         << "  (column chi = Gibbs volume fraction of the negatively charged phase)" << endl;
    delete model;
    return 0;
  }

  for (double muB : grid) {
    model->SetBaryonChemicalPotential(muB);
    // Charge neutrality (or Q/B = 1/2 for SNM): Brent root in muQ, seeded by the previous solution
    double target = snm ? 0.5 : 0.;
    // Continuation: every trial starts from the mu* of the last accepted (neutral) point,
    // shifted by the change of the bare chemical potentials. Without this, Broyden can jump
    // to the dense, charged, nearly-symmetric branch that coexists at the same (muB, muQ).
    auto F = [&](double muQ) {
      model->SetElectricChemicalPotential(muQ);
      model->FillChemicalPotentials();
      if (haveRef) {
        vector<double> init(muStarRef);
        for (size_t i = 0; i < init.size(); ++i) {
          const auto &pp = model->TPS()->Particle(i);
          init[i] += pp.BaryonCharge() * (muB - muBRef) + pp.ElectricCharge() * (muQ - muQRef);
        }
        model->SetMuStar(init);
      }
      model->CalculatePrimordialDensities();
      double r = (model->ElectricChargeDensity() - target * model->BaryonDensity()) / n0;
      if (params["debug"] != 0.)
        cerr << "    muQ=" << muQ << " nB/n0=" << model->BaryonDensity() / n0 << " nQ/n0=" << r
             << " ok=" << model->IsLastSolutionOK() << endl;
      return r;
    };
    double x0 = max(muQguess, muQmin + 1.e-9), width = 0.004;
    auto clampQ = [&](double q) { return min(max(q, muQmin), muQmax); };
    double lo = clampQ(x0 - width), hi = clampQ(x0 + width), flo = F(lo), fhi = F(hi);
    int it = 0;
    while (flo * fhi > 0 && it < 30) {
      if (lo <= muQmin && flo > 0.) break;   // still positive at the BEC bound -> condensate
      width *= 1.6; lo = clampQ(x0 - width); hi = clampQ(x0 + width); flo = F(lo); fhi = F(hi); ++it;
    }
    double nCond = 0.;                         // condensate density [fm^-3]
    bool becPhase = false;
    if (lo <= muQmin && flo > 0.) {
      F(muQmin);
      nCond = model->ElectricChargeDensity() - target * model->BaryonDensity();
      becPhase = true;
    }
    else if (flo * fhi > 0) { cerr << "No muQ bracket at muB=" << muB << endl; continue; }
    double bb = hi;
    if (!becPhase) {
    // Brent's method
    double aa = lo; bb = hi;
    double fa = flo, fb = fhi, cc = aa, fc = fa, d = bb - aa, e = d;
    for (int k = 0; k < 100; ++k) {
      if (fb * fc > 0) { cc = aa; fc = fa; d = e = bb - aa; }
      if (fabs(fc) < fabs(fb)) { aa = bb; bb = cc; cc = aa; fa = fb; fb = fc; fc = fa; }
      double tol = 1e-13, xm = 0.5 * (cc - bb);
      if (fabs(xm) <= tol || fabs(fb) < 1e-12) break;
      if (fabs(e) >= tol && fabs(fa) > fabs(fb)) {
        double sx = fb / fa, pp, qq;
        if (aa == cc) { pp = 2. * xm * sx; qq = 1. - sx; }
        else { double q2 = fa / fc, r = fb / fc; pp = sx * (2. * xm * q2 * (q2 - r) - (bb - aa) * (r - 1.)); qq = (q2 - 1.) * (r - 1.) * (sx - 1.); }
        if (pp > 0) qq = -qq;
        pp = fabs(pp);
        if (2. * pp < min(3. * xm * qq - fabs(tol * qq), fabs(e * qq))) { e = d; d = pp / qq; }
        else { d = xm; e = d; }
      } else { d = xm; e = d; }
      aa = bb; fa = fb;
      bb += (fabs(d) > tol) ? d : (xm > 0 ? tol : -tol);
      fb = F(bb);
    }
    F(bb);
    muQguess = bb;
    } else { bb = muQmin; muQguess = muQmin; F(bb); }
    double fb_final = becPhase ? 0. : (model->ElectricChargeDensity() - target * model->BaryonDensity()) / n0;
    double nB = model->BaryonDensity();
    if (nB > 1e-12 && fabs(fb_final) < 1e-8) {
      haveRef = true; muStarRef = model->GetMuStar(); muBRef = muB; muQRef = bb;
    }
    if (fabs(fb_final) > 1e-8) cerr << "Neutrality residual " << fb_final << " at muB=" << muB << endl;
    model->CalculatePrimordialDensities();
    nB = model->BaryonDensity();
    if (nB < 1e-12) continue;

    double vs2 = std::numeric_limits<double>::quiet_NaN();
    if (params["compute_cs2"] != 0.) {
      model->CalculateFluctuations();
      vs2 = model->cs2(true, true, false);
    }
    fout << setw(w) << model->Parameters().T << setw(w) << muB << setw(w) << model->Parameters().muQ
         << setw(w) << model->Parameters().muS << setw(w) << nB / n0 << setw(w) << (model->ElectricChargeDensity() - nCond) / n0
         << setw(w) << model->Pressure() << setw(w) << model->EnergyDensity() + mBEC * nCond << setw(w) << model->EntropyDensity()
         << setw(w) << vs2;
    double ylisted = 0.;
    for (auto &s : spec) {
      double y = model->GetDensity(s.second, Feeddown::Primordial) / nB;
      if (s.second == pdgBEC) y += nCond / nB;   // condensed pi-
      fout << setw(w) << y;
      if (s.second != 11 && s.second != 13 && s.second != -211) ylisted += y;
    }
    fout << setw(w) << 1. - ylisted << endl;
    ++written;
  }
  fout.close();
  double wt2 = get_wall_time();
  cout << "Wrote " << written << " rows to " << outputfile << " in " << (wt2 - wt1) << " s" << endl;
  delete model;
  return 0;
}
