/*
 * Thermal-FIST package
 *
 * Neutron-star matter in the density-dependent HRG (DD-HRG) of
 * Vovchenko, Kuznietsov, Moss, arXiv:2609.05777, Sec. 3:
 *
 *   v({n}) = - sum_{i,j in B} a_ij n_i n_j / (1 + c n_B)       (Clausius-like, Eq. 5)
 *   f_i    = exp(-4 eta_i - 8 eta_i^2), eta_i = 1/4 sum_j b_ij n_j  (TVM,  Eq. 5)
 *
 * with isospin-dependent a_ij and a separate (identical) construction in the antibaryon sector.
 * The excluded-volume matrix has the isospin and strangeness dependence of Eq. 6 ("Clausius-TVM-Str"),
 * with p_ij = I3_i I3_j and n_ij = -(B_i S_j + S_i B_j) >= 0 (number of strange units in the pair):
 *
 *   bform 0: b_ij = bbar + db_I p_ij - b_BS n_ij                        (Eq. 6 as printed, linear; can be < 0)
 *   bform 1: b_ij = (bbar + db_I p_ij) x^n_ij                           (positive in strangeness only)
 *   bform 2: b_ij = sqrt(b_nn b_np) (b_nn/b_np)^(2 p_ij) x^n_ij         (positive, log-linear, unbounded in isospin)
 *   bform 3: b_ij = (bbar + db_I [p_ij]) x^n_ij,  [p] = clamp(p, -1/4, +1/4)   (always positive and bounded, default)
 *
 *   bbar = (b_nn + b_np)/2, db_I = 2 (b_nn - b_np), x = 1 - b_BS/bbar, 0 <= b_BS < bbar.
 *
 * bform 3 caps the isospin product at the nucleon range |I3_i I3_j| <= 1/4, so bbar + db_I [p_ij] is b_nn for
 * like-isospin pairs, b_np for unlike pairs and bbar if either I3 = 0 (the rule 2 used for a_ij), and the
 * strangeness enters as the factor x per strange unit. Hence b_nn, b_np > 0 and 0 <= b_BS < bbar give
 *   0 < b_ij <= max(b_nn, b_np)   for every (anti)baryon pair,
 * with b_nn, b_np (nuclear-matter calibration) and b_LambdaN = bbar - b_BS reproduced exactly; it departs from
 * Eq. 6 only at order db_I b_BS and where Eq. 6 is extrapolated: |I3_i I3_j| > 1/4 (Sigma, Delta pairs, where the
 * linear form gives b < 0 for the isospin-split set) and pairs with two or more strange units.
 * bform 2 is positive too, but its isospin factor (b_nn/b_np)^(2 p) is unbounded: for the split set it gives
 * b(Delta- Delta-) = 0.19 fm^3 and b(Delta- Delta++) = 31 fm^3, and the matter collapses to Delta-rich phases.
 * For b_nn = b_np, bforms 1-3 coincide: b_ij = bbar x^n_ij (b_YN = bbar - b_BS, ..., b_OmegaOmega = bbar x^6).
 * Antibaryon pairs (B = -1, S = +1) get the same values; baryon-antibaryon pairs are not coupled.
 * a_ij follows the same structure with a_BS (parameter aBS): a_ij = (abar + da_I [p_ij]) (1 - a_BS/abar)^n_ij.
 * Options: yyfull 1 keeps b_ij of hyperon-hyperon pairs at the non-strange value (strangeness factor on YN only);
 * cnonstrange 1 uses only the non-strange baryon density in the Clausius denominator 1 + c n_s;
 * upot 1 prints test-particle potentials U_i = mu_i - mu*_i in symmetric matter at n0 and exits.
 * lqcd 1 (2: plus chi2, chi4 of B + tQ + sS, t, s = -2..2, for all mixed BQS) prints mu = 0 susceptibilities for T = lqcd_Tmin..lqcd_Tmax (MeV, step lqcd_dT) and exits:
 *   chi2B, chi4B, chi2S, chi11BS, chi2Q, chi11BQ, chi11QS, P/T^4 and the spectrum-insensitive ratios
 *   chi31BS/chi11BS, chi22BS/chi11BS, chi13BS/chi11BS, chi31BQ/chi11BQ (mixed 4th order from chi4 of B + t X,
 *   t = 1, -1, 2). Used to fix a_BS, b_BS from lattice QCD (aijlat-*.params; data in input/lqcd).
 *
 * Electrons and muons are ideal Fermi gases; beta equilibrium + charge neutrality, mu_S = 0.
 * Derived from NeutronStars-DDHRG-ClausiusTVM.cpp; differs in the b_ij matrix and the upper Bose bound (pi+ condensate).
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
  // w_i: weight of species i in the denominator density n_s = sum_{i in s} w_i n_i (default 1 for all)
  // optional three-body term v3 = d3 * Y * N^2 per sector, Y = sum_i u_i n_i (hyperons), N = sum_i z_i n_i (non-strange baryons)
  MeanFieldModelMultiClausius(const vector<vector<double>> &a, double c, const vector<int> &sector,
                              const vector<double> &w = vector<double>(), double d3 = 0.,
                              const vector<double> &u = vector<double>(), const vector<double> &z = vector<double>())
    : MeanFieldModelMultiBase(a.size()), m_a(a), m_c(c), m_sector(sector), m_w(w), m_d3(d3), m_u(u), m_z(z)
  {
    if (m_w.empty()) m_w.assign(a.size(), 1.);
    if (m_u.empty()) m_u.assign(a.size(), 0.);
    if (m_z.empty()) m_z.assign(a.size(), 0.);
    // symmetrize
    for (int i = 0; i < m_N; ++i)
      for (int j = 0; j < m_N; ++j)
        m_a[i][j] = 0.5 * (a[i][j] + a[j][i]);
    ComputeComponents();
    m_Qs = vector<double>(3, 0.);
    m_ns = vector<double>(3, 0.);
    m_Y = vector<double>(3, 0.);
    m_Nz = vector<double>(3, 0.);
  }
  virtual ~MeanFieldModelMultiClausius() {}

  virtual void SetDensities(const vector<double> &n) {
    MeanFieldModelMultiBase::SetDensities(n);
    m_ns.assign(3, 0.);
    m_Qs.assign(3, 0.);
    m_Y.assign(3, 0.); m_Nz.assign(3, 0.);
    m_Qi.assign(m_componentsNumber, 0.);
    for (int I = 0; I < m_componentsNumber; ++I) {
      int ti = m_componentsFrom[I];
      int s = m_sector[ti];
      if (s == 0) continue;
      m_ns[s] += m_w[ti] * m_densities_components[I];
      m_Y[s] += m_u[ti] * m_densities_components[I];
      m_Nz[s] += m_z[ti] * m_densities_components[I];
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
      ret += -m_Qs[s] / (1. + m_c * m_ns[s]) + m_d3 * m_Y[s] * m_Nz[s] * m_Nz[s];
    return ret;
  }
  // Q_i = dQ/dn_i, Q_ij = 2 a_ij ; derivatives of D^{-1} with D = 1 + c n_s
  virtual double dv(int i) const {
    int s = m_sector[i];
    if (s == 0) return 0.;
    double D = 1. + m_c * m_ns[s];
    double Qi = m_Qi[m_components[i]];
    return -Qi / D + m_c * m_w[i] * m_Qs[s] / D / D
           + m_d3 * (m_u[i] * m_Nz[s] * m_Nz[s] + 2. * m_z[i] * m_Y[s] * m_Nz[s]);
  }
  virtual double d2v(int i, int j) const {
    int s = m_sector[i];
    if (s == 0 || m_sector[j] != s) return 0.;
    double D = 1. + m_c * m_ns[s];
    double Qi = m_Qi[m_components[i]], Qj = m_Qi[m_components[j]];
    double Q = m_Qs[s], c = m_c;
    const double wi = m_w[i], wj = m_w[j];
    return -(2. * m_a[i][j]) / D + c * (wj * Qi + wi * Qj) / (D * D) - 2. * c * c * wi * wj * Q / (D * D * D)
           + m_d3 * 2. * ((m_u[i] * m_z[j] + m_u[j] * m_z[i]) * m_Nz[s] + m_z[i] * m_z[j] * m_Y[s]);
  }
  virtual double d3v(int i, int j, int k) const {
    int s = m_sector[i];
    if (s == 0 || m_sector[j] != s || m_sector[k] != s) return 0.;
    double D = 1. + m_c * m_ns[s], c = m_c, Q = m_Qs[s];
    double Qi = m_Qi[m_components[i]], Qj = m_Qi[m_components[j]], Qk = m_Qi[m_components[k]];
    double Qij = 2. * m_a[i][j], Qik = 2. * m_a[i][k], Qjk = 2. * m_a[j][k];
    const double wi = m_w[i], wj = m_w[j], wk = m_w[k];
    return c * (wk * Qij + wj * Qik + wi * Qjk) / pow(D, 2)
         - 2. * c * c * (wj * wk * Qi + wi * wk * Qj + wi * wj * Qk) / pow(D, 3)
         + 6. * c * c * c * wi * wj * wk * Q / pow(D, 4)
         + m_d3 * 2. * (m_u[i] * m_z[j] * m_z[k] + m_u[j] * m_z[i] * m_z[k] + m_u[k] * m_z[i] * m_z[j]);
  }
  virtual double d4v(int i, int j, int k, int l) const {
    int s = m_sector[i];
    if (s == 0 || m_sector[j] != s || m_sector[k] != s || m_sector[l] != s) return 0.;
    double D = 1. + m_c * m_ns[s], c = m_c, Q = m_Qs[s];
    double Qi = m_Qi[m_components[i]], Qj = m_Qi[m_components[j]];
    double Qk = m_Qi[m_components[k]], Ql = m_Qi[m_components[l]];
    const double wi = m_w[i], wj = m_w[j], wk = m_w[k], wl = m_w[l];
    const double Qij = 2. * m_a[i][j], Qik = 2. * m_a[i][k], Qil = 2. * m_a[i][l];
    const double Qjk = 2. * m_a[j][k], Qjl = 2. * m_a[j][l], Qkl = 2. * m_a[k][l];
    return -2. * c * c * (wl * wk * Qij + wl * wj * Qik + wl * wi * Qjk + wj * wk * Qil + wi * wk * Qjl + wi * wj * Qkl) / pow(D, 3)
         + 6. * pow(c, 3) * (wj * wk * wl * Qi + wi * wk * wl * Qj + wi * wj * wl * Qk + wi * wj * wk * Ql) / pow(D, 4)
         - 24. * pow(c, 4) * wi * wj * wk * wl * Q / pow(D, 5);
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
      param.push_back(m_w[i]);
      param.push_back(m_u[i]);
      param.push_back(m_z[i]);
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
  vector<double> m_w;
  double m_d3;
  vector<double> m_u, m_z;
  vector<double> m_Qs, m_ns, m_Qi, m_Y, m_Nz;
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
  {"bBS", 0.3},         // fm^3, strangeness term of Eq. 6 (0.3 fm^3 as in Fig. 3 of arXiv:2609.05777), 0 <= bBS < bbar
  {"aBS", 0.},          // GeV fm^3, strangeness term of the a_ij analogue of Eq. 6 (0 = a_ij from the isospin rule only)
  {"upot", 0},          // 1: print test-particle potentials U_i = mu_i - mu*_i in symmetric matter at nB = upot_n * n0, then exit
  {"upot_n", 1.},
  {"lqcd", 0},          // 1: print mu = 0 susceptibilities for lqcd_Tmin..lqcd_Tmax (MeV) and exit
  {"lqcd_Tmin", 130.}, {"lqcd_Tmax", 165.}, {"lqcd_dT", 5.},
  {"topspec", 0},
  {"yyfull", 0},
  {"cnonstrange", 0},   // 1: Clausius denominator uses the non-strange baryon density only        // 1: b_ij of hyperon-hyperon pairs without the strangeness factor (bform 3 isospin value)       // 1: print the baryons hidden in the Yother column (Y > 1e-3) for every row
  {"bform", 3},         // b_ij form: 0 linear Eq. 6, 1 positive in S, 2 positive log-linear, 3 positive + bounded (default)
  {"iclamp", 0.25},     // |I3_i I3_j| cap in the isospin terms of a_ij (rule 2) and b_ij (bform 3); 0.25 = like/unlike rule
  {"isogs", 0},         // 1: isospin terms only between ground-state baryons (N, Lambda, Sigma, Xi, Omega); resonances isoscalar
  {"resint", 1},        // 0: baryon resonances (non-ground states) do not interact (a_ij = b_ij = 0)
  {"width", 0},         // 1: energy-dependent Breit-Wigner widths (eBW); only for the lqcd modes
  {"printi3", 0},
  {"aRes", 1.}, {"bRes", 1.},   // factors on a_ij, b_ij of pairs with at least one baryon resonance (non-ground state)
  {"aDel", 1.}, {"bDel", 1.},   // extra factors on a_ij, b_ij of pairs with at least one Delta-family baryon
  {"wRes", 1.},
  {"fam", 0},           // 1: factorized ansatz a_ij = A_I(i,j) eta_i eta_j, b_ij = B_I(i,j) xi_i xi_j (replaces aBS, bBS power law)
  {"etaL", 1.}, {"etaS", 1.}, {"etaX", 1.}, {"etaO", -1.},  // attraction factors of the Lambda, Sigma, Xi, Omega families (etaO < 0: etaX^1.5)
  {"etaR", 1.}, {"xiR", 1.},   // extra attraction / core factors of baryon resonances (non-ground states)
  {"xiS", 1.},          // core factor per unit |S|: xi_i = xiS^|S_i|
  {"d3", 0.},           // GeV fm^6: three-body hyperon term v3 = d3 n_Y n_B^2 (n_B: all baryons)                 // weight of baryon resonances in the Clausius denominator 1 + c sum_i w_i n_i       // 1: print B, S, Q, I3 used in a_ij, b_ij for selected (anti)baryons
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
  string outputfile = (argc > 2) ? argv[2] : "NSMatter-DDHRG-ClausiusTVM-Str.dat";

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
    vector<double> i3(N, 0.), Bq(N, 0.), Sq(N, 0.);
    for (int i = 0; i < N; ++i) {
      const auto &p = model->TPS()->Particle(i);
      i3[i] = p.ElectricCharge() - 0.5 * (p.BaryonCharge() + p.Strangeness() + p.Charm());
      Bq[i] = p.BaryonCharge(); Sq[i] = p.Strangeness();
      if (p.BaryonCharge() > 0) sector[i] = 1;
      if (p.BaryonCharge() < 0) sector[i] = 2;
    }
    const double iclamp = params["iclamp"];
    const bool isogs = (params["isogs"] != 0.), resint = (params["resint"] != 0.);
    vector<int> gs(N, 0);
    for (int i = 0; i < N; ++i) {
      long long id = llabs(model->TPS()->Particle(i).PdgId());
      gs[i] = (id == 2212 || id == 2112 || id == 3122 || id == 3222 || id == 3212 || id == 3112 || id == 3322 || id == 3312 || id == 3334);
    }
    auto pI3 = [&](int i, int j) { return (isogs && !(gs[i] && gs[j])) ? 0. : i3[i] * i3[j]; };
    if (params["printi3"] != 0.) {
      for (int i = 0; i < N; ++i) {
        const auto &p = model->TPS()->Particle(i);
        if (p.BaryonCharge() != 0 && p.Mass() < 1.70)
          cout << "I3 " << setw(16) << p.Name() << setw(10) << p.PdgId() << "  B=" << setw(3) << p.BaryonCharge() << " S=" << setw(3) << p.Strangeness()
               << " Q=" << setw(3) << p.ElectricCharge() << "  I3=" << setw(5) << i3[i] << "  ground=" << gs[i] << endl;
      }
    }
    for (int i = 0; i < N; ++i) for (int j = 0; j < N; ++j) {
      if (sector[i] == 0 || sector[i] != sector[j]) continue;
      double prod = pI3(i, j);
      if (rule == 0) { aij[i][j] = a; bij[i][j] = b; }
      else if (rule == 1) { aij[i][j] = a + da * prod; bij[i][j] = b + db * prod; }
      else if (fabs(iclamp - 0.25) > 1e-12) { aij[i][j] = a + da * min(max(prod, -iclamp), iclamp); bij[i][j] = b + db * min(max(prod, -iclamp), iclamp); }
      else {
        if (fabs(prod) < 1e-12) { aij[i][j] = a; bij[i][j] = b; }
        else if (prod > 0.) { aij[i][j] = ann; bij[i][j] = bnn; }
        else { aij[i][j] = apn; bij[i][j] = bpn; }
      }
    }
    // Eq. 6: b_ij = bbar + db_I I3_i I3_j + b_BS (B_i S_j + S_i B_j) for all baryon-baryon and
    // antibaryon-antibaryon pairs (replaces the b_ij of the rule above; a_ij keep the rule)
    const double bBS = params["bBS"];
    int bform = static_cast<int>(params["bform"]);
    if (params.count("bBSform")) bform = static_cast<int>(params["bBSform"]);   // older parameter files
    if (bform != 0 && !(bBS >= 0. && bBS <= b)) {   // bBS = bbar: b_ij = 0 for pairs with strange baryons
      cerr << "ERROR: bform " << bform << " needs 0 <= bBS <= bbar (bBS = " << bBS << ", bbar = " << b << ")" << endl;
      return 1;
    }
    const double xBS = 1. - bBS / b;           // strangeness factor per strange unit
    const bool yyfull = (params["yyfull"] != 0.);
    const double bgeo = sqrt(bnn * bpn), lrho = log(bnn / bpn);   // bform 2
    int nneg = 0; double bmin = 1.e9; int imin = -1, jmin = -1;
    for (int i = 0; i < N; ++i) for (int j = 0; j < N; ++j) {
      if (sector[i] == 0 || sector[i] != sector[j]) continue;
      const double nBS = Bq[i] * Sq[j] + Sq[i] * Bq[j];   // <= 0 for baryon and antibaryon pairs
      const double pI = pI3(i, j);
      if (bform == 0)      bij[i][j] = b + db * pI + bBS * nBS;
      else if (bform == 1) bij[i][j] = (b + db * pI) * pow(xBS, -nBS);
      else if (bform == 2) bij[i][j] = bgeo * exp(2. * pI * lrho) * pow(xBS, -nBS);
      else                 bij[i][j] = (b + db * min(max(pI, -iclamp), iclamp)) * pow(xBS, -nBS);   // bform 3 (iclamp = 0.25 default)
      // yyfull 1: hyperon-hyperon pairs (both baryons strange) keep the nucleon-like value, i.e. the strangeness
      // factor acts on hyperon-nucleon pairs only (hypernuclear data constrain YN, not YY)
      if (yyfull && Sq[i] != 0. && Sq[j] != 0.) bij[i][j] = b + db * min(max(pI, -iclamp), iclamp);
      if (bij[i][j] < bmin) { bmin = bij[i][j]; imin = i; jmin = j; }
      if (bij[i][j] < 0.) ++nneg;
    }
    if (nneg > 0)
      cout << "WARNING: Eq. 6 gives b_ij < 0 for " << nneg << " (anti)baryon pairs; lowest b = " << bmin
           << " fm^3 for " << model->TPS()->Particle(imin).Name() << " - " << model->TPS()->Particle(jmin).Name() << endl;
    // Analogue of Eq. 6 for the attraction: a_ij = A_I(I3_i I3_j) y^n_ij, y = 1 - a_BS/abar, where A_I is the
    // isospin rule above (rule 2 = clamped product: a_nn, abar, a_np) and n_ij the number of strange units in the
    // pair (same structure as bform 3). a_ij > 0 for a_BS < abar; a_BS > 0 weakens the hyperon attraction.
    const double aBS = params["aBS"];
    if (!(aBS < a)) {
      cerr << "ERROR: aBS must be < abar (aBS = " << aBS << ", abar = " << a << ")" << endl;
      return 1;
    }
    const double yBS = 1. - aBS / a;
    if (aBS != 0.)
      for (int i = 0; i < N; ++i) for (int j = 0; j < N; ++j) {
        if (sector[i] == 0 || sector[i] != sector[j]) continue;
        aij[i][j] *= pow(yBS, -(Bq[i] * Sq[j] + Sq[i] * Bq[j]));
      }
    if (!resint)
      for (int i = 0; i < N; ++i) for (int j = 0; j < N; ++j)
        if (sector[i] != 0 && (!gs[i] || !gs[j])) { aij[i][j] = 0.; bij[i][j] = 0.; }
    vector<double> u3(N, 0.), z3(N, 0.);
    if (params["fam"] != 0.) {
      if (params["aBS"] != 0. || params["bBS"] != 0.) { cerr << "ERROR: fam 1 replaces aBS, bBS; set them to 0" << endl; return 1; }
      vector<double> eta(N, 1.), xi(N, 1.);
      const double etaO = params["etaO"] < 0. ? pow(params["etaX"], 1.5) : params["etaO"];
      for (int i = 0; i < N; ++i) {
        if (sector[i] == 0) continue;
        string nm = model->TPS()->Particle(i).Name();
        if (nm.rfind("anti-", 0) == 0) nm = nm.substr(5);
        if (nm.rfind("Lambda", 0) == 0) eta[i] = params["etaL"];
        else if (nm.rfind("Sigma", 0) == 0) eta[i] = params["etaS"];
        else if (nm.rfind("Xi", 0) == 0) eta[i] = params["etaX"];
        else if (nm.rfind("Omega", 0) == 0) eta[i] = etaO;
        else if (Sq[i] != 0.) { cerr << "ERROR: unclassified strange baryon " << nm << endl; return 1; }
        xi[i] = pow(params["xiS"], fabs(Sq[i]));
        if (!gs[i]) { eta[i] *= params["etaR"]; xi[i] *= params["xiR"]; }
        u3[i] = (Sq[i] != 0.) ? 1. : 0.; z3[i] = 1.;   // v3 = d3 n_Y n_B^2: hyperons repelled by all baryons (YNN, YYN, YYY)
      }
      if (params["xiS"] < 0. || params["xiR"] < 0.) { cerr << "ERROR: xiS, xiR must be >= 0 (b_ij >= 0)" << endl; return 1; }
      for (int i = 0; i < N; ++i) for (int j = 0; j < N; ++j) {
        if (sector[i] == 0 || sector[i] != sector[j]) continue;
        aij[i][j] *= eta[i] * eta[j]; bij[i][j] *= xi[i] * xi[j];
      }
      if (params["printi3"] != 0.)
        for (int i = 0; i < N; ++i) if (sector[i] == 1 && model->TPS()->Particle(i).Mass() < 1.6)
          cout << "FAM " << setw(16) << model->TPS()->Particle(i).Name() << "  eta=" << eta[i] << "  xi=" << xi[i] << "  ground=" << gs[i] << endl;
    }
    {
      const double aRes = params["aRes"], bRes = params["bRes"], aDel = params["aDel"], bDel = params["bDel"];
      if (aRes < 0. || bRes < 0. || aDel < 0. || bDel < 0.) { cerr << "ERROR: aRes, bRes, aDel, bDel must be >= 0" << endl; return 1; }
      vector<int> isDel(N, 0);
      for (int i = 0; i < N; ++i) isDel[i] = (model->TPS()->Particle(i).Name().rfind("Delta", 0) == 0 || model->TPS()->Particle(i).Name().rfind("anti-Delta", 0) == 0);
      for (int i = 0; i < N; ++i) for (int j = 0; j < N; ++j) {
        if (sector[i] == 0 || sector[i] != sector[j]) continue;
        if (!gs[i] || !gs[j]) { aij[i][j] *= aRes; bij[i][j] *= bRes; }
        if (isDel[i] || isDel[j]) { aij[i][j] *= aDel; bij[i][j] *= bDel; }
      }
    }
    // Family-pair factors (identifiability study): optional params fa_X_Y, fb_X_Y multiply a_ij, b_ij of all
    // (anti)baryon pairs with families X <= Y in the order N, R0 (non-strange resonances), L, S, X, O, RS (strange resonances)
    {
      static const vector<string> order = {"N", "R0", "L", "S", "X", "O", "RS"};
      vector<int> fi(N, -1);
      for (int i = 0; i < N; ++i) {
        if (sector[i] == 0) continue;
        long long id = llabs(model->TPS()->Particle(i).PdgId());
        string f = (id == 2212 || id == 2112) ? "N" : (id == 3122) ? "L" : (id == 3222 || id == 3212 || id == 3112) ? "S"
                 : (id == 3322 || id == 3312) ? "X" : (id == 3334) ? "O" : (Sq[i] == 0.) ? "R0" : "RS";
        fi[i] = static_cast<int>(find(order.begin(), order.end(), f) - order.begin());
      }
      for (int i = 0; i < N; ++i) for (int j = 0; j < N; ++j) {
        if (sector[i] == 0 || sector[i] != sector[j]) continue;
        const string key = order[min(fi[i], fi[j])] + "_" + order[max(fi[i], fi[j])];
        if (params.count("fa_" + key)) aij[i][j] *= params["fa_" + key];
        if (params.count("fb_" + key)) bij[i][j] *= params["fb_" + key];
      }
    }
    ExcludedVolumeModelBase *ev = (evtype == 1) ? (ExcludedVolumeModelBase*)new ExcludedVolumeModelCS()
                                : (evtype == 2) ? (ExcludedVolumeModelBase*)new ExcludedVolumeModelVDW()
                                                : (ExcludedVolumeModelBase*)new ExcludedVolumeModelTVM();
    model->SetExcludedVolumeModel(new ExcludedVolumeModelCrosstermsGeneralized(ev, bij));
    // cnonstrange 1: only non-strange baryons enter the Clausius denominator 1 + c n_s (the saturation of the
    // attraction is a property of the nucleon medium; a hyperon then gets no "c-term" repulsion of its own)
    vector<double> wden(N, 1.);
    if (params["cnonstrange"] != 0.) for (int i = 0; i < N; ++i) if (Sq[i] != 0.) wden[i] = 0.;
    for (int i = 0; i < N; ++i) if (sector[i] != 0 && !gs[i]) wden[i] *= params["wRes"];
    model->SetMeanFieldModel(new MeanFieldModelMultiClausius(aij, c, sector, wden, params["d3"], u3, z3));
    cout << "a=" << a << " b=" << b << " c=" << c << " a_nn=" << ann << " a_pn=" << apn
         << " b_nn=" << bnn << " b_pn=" << bpn << " b_BS=" << bBS << " (b_ij from Eq. 6, bform " << bform << ") rule(a)=" << rule
         << " a_BS=" << aBS << " ev=" << evtype << endl;
    paramline << "# params: model=DDHRG-ClausiusTVM-Str a_nn=" << ann << " a_np=" << apn << " b_nn=" << bnn
              << " b_np=" << bpn << " b_BS=" << bBS << " a_BS=" << aBS << " c=" << c << " rule=" << rule << " bmatrix=Eq6form" << bform << (params["yyfull"] != 0. ? "yy" : "") << (params["cnonstrange"] != 0. ? " cden=nonstrange" : "")
              << " ev=" << (evtype == 1 ? "CS" : evtype == 2 ? "VDW" : "TVM");
  }

  model->SetUseWidth(false);
  if (params["width"] != 0. && params["lqcd"] != 0.) model->SetUseWidth(ThermalParticle::eBW);
  model->SetStatistics(true);
  model->SetCalculationType(IdealGasFunctions::Quadratures);

  // yields 1: hadron yields at chemical freeze-out (yT [GeV], ymuB [GeV], yV [fm^3], ygS, yQB) with strong+EM feed-down, then exit.
  // ymuB = 0: all chemical potentials zero (LHC); otherwise muS from S = 0 and muQ from Q/B = yQB. Use include_leptons 0.
  if (params["yields"] != 0.) {
    model->SetTemperature(params["yT"]);
    model->SetGammaS(params.count("ygS") ? params["ygS"] : 1.);
    model->SetBaryonChemicalPotential(params["ymuB"]);
    model->SetElectricChemicalPotential(0.); model->SetStrangenessChemicalPotential(0.);
    if (params["ymuB"] != 0.) {
      model->SetQoverB(params.count("yQB") ? params["yQB"] : 0.4);
      model->ConstrainMuS(true); model->ConstrainMuQ(true); model->FixParameters();
    } else { model->ConstrainMuS(false); model->ConstrainMuQ(false); model->FillChemicalPotentials(); }
    model->CalculateDensities();
    const double V = params.count("yV") ? params["yV"] : 1.;
    cout << setprecision(10) << "YPAR T " << params["yT"] << " muB " << params["ymuB"] << " muQ " << model->Parameters().muQ
         << " muS " << model->Parameters().muS << " nB " << model->BaryonDensity() << " ok " << model->IsLastSolutionOK() << endl;
    for (long long pdg : {211LL, -211LL, 321LL, -321LL, 2212LL, -2212LL, 3122LL, -3122LL, 3312LL, -3312LL, 3334LL, -3334LL, 333LL, 313LL, -313LL, 3124LL}) {
      if (model->TPS()->PdgToId(pdg) < 0) continue;
      cout << "YLD " << pdg << " " << V * model->GetDensity(pdg, Feeddown::Primordial) << " " << V * model->GetDensity(pdg, Feeddown::Electromagnetic) << endl;
    }
    delete model;
    return 0;
  }

  // PDG ids of reported species
  vector<pair<string, long long>> spec = {
    {"Yp", 2212}, {"Yn", 2112}, {"YSig-", 3112}, {"YSig0", 3212}, {"YSig+", 3222}, {"YLambda", 3122},
    {"YDelta-", 1114}, {"YDelta0", 2114}, {"YDelta+", 2214}, {"YDelta++", 2224}, {"YXi-", 3312}, {"YXi0", 3322},
    {"Ye", 11}, {"Ymu", 13}, {"Ypi-", -211}, {"Ypi+", 211}, {"YOmega-", 3334}, {"YXi*-", 3314}, {"YXi*0", 3324},
    {"YSig*-", 3114}, {"YSig*0", 3214}, {"YSig*+", 3224}};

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

  // Diagnostic: susceptibilities at mu = 0 and finite T for comparison with lattice QCD (use include_leptons 0).
  // Prints chi2B, chi4B, chi2S, chi11BS, chi2Q, chi11BQ, chi11QS (dimensionless, d^n(P/T^4)/d(mu/T)^n).
  if (params["lqcd"] != 0.) {
    const int Np = model->TPS()->ComponentsNumber();
    vector<double> vB(Np), vS(Np), vQ(Np), vBS(Np), vBQ(Np), vQS(Np);
    for (int i = 0; i < Np; ++i) {
      const auto &pp = model->TPS()->Particle(i);
      vB[i] = pp.BaryonCharge(); vS[i] = pp.Strangeness(); vQ[i] = pp.ElectricCharge();
      vBS[i] = vB[i] + vS[i]; vBQ[i] = vB[i] + vQ[i]; vQS[i] = vQ[i] + vS[i];
    }
    model->SetBaryonChemicalPotential(0.); model->SetElectricChemicalPotential(0.); model->SetStrangenessChemicalPotential(0.);
    cout << "LQCD   T[MeV]     chi2B       chi4B       chi2S     chi11BS       chi2Q     chi11BQ     chi11QS    P/T^4   chi31BS/11  chi22BS/11  chi13BS/11  chi31BQ/11  chi22BQ/11  chi13BQ/11" << endl;
    for (double T = params["lqcd_Tmin"]; T <= params["lqcd_Tmax"] + 1e-9; T += params["lqcd_dT"]) {
      model->SetTemperature(T * 1e-3);
      model->FillChemicalPotentials();
      model->CalculatePrimordialDensities();
      auto cB = model->CalculateChargeFluctuations(vB, 4);
      double c2S = model->CalculateChargeFluctuations(vS, 2)[1], c2Q = model->CalculateChargeFluctuations(vQ, 2)[1];
      double c2BS = model->CalculateChargeFluctuations(vBS, 2)[1], c2BQ = model->CalculateChargeFluctuations(vBQ, 2)[1];
      double c2QS = model->CalculateChargeFluctuations(vQS, 2)[1];
      double T3 = pow(T * 1e-3, 4) * pow(xMath::GeVtoifm(), 3);   // T^4 in GeV/fm^3
      // mixed 4th-order B-X susceptibilities (X = S or Q) from chi4 of B + t X, t = 1, -1, 2:
      //   chi4(B+tX) = c40 + 4t c31 + 6t^2 c22 + 4t^3 c13 + t^4 c04
      auto mixed4 = [&](const vector<double> &vX, double c2X, double c2BX, double &c11, double &c31, double &c22, double &c13) {
        auto c4of = [&](double t) { vector<double> v(Np); for (int i = 0; i < Np; ++i) v[i] = vB[i] + t * vX[i];
                                    return model->CalculateChargeFluctuations(v, 4)[3]; };
        double c40 = cB[3], c04 = model->CalculateChargeFluctuations(vX, 4)[3];
        double A1 = c4of(1.) - c40 - c04, A2 = c4of(-1.) - c40 - c04, A3 = c4of(2.) - c40 - 16. * c04;
        c22 = (A1 + A2) / 12.;
        double D1 = 0.5 * (A1 - A2), D2 = A3 - 24. * c22;
        c13 = (D2 / 8. - D1 / 4.) / 3.; c31 = D1 / 4. - c13;
        c11 = 0.5 * (c2BX - cB[1] - c2X);
      };
      // lqcd 2: also print chi2, chi4 of the charge B + t Q + s S on the grid t, s = -2..2 (25 directions);
      // all 2nd- and 4th-order BQS susceptibilities follow from a polynomial fit (done in the analysis script)
      if (params["lqcd"] >= 2.) {
        for (int it = -2; it <= 2; ++it) for (int is = -2; is <= 2; ++is) {
          vector<double> v(Np); for (int i = 0; i < Np; ++i) v[i] = vB[i] + it * vQ[i] + is * vS[i];
          auto cv = model->CalculateChargeFluctuations(v, 4);
          cout << "LQCDV " << setw(8) << T << setw(4) << it << setw(4) << is << setprecision(12) << setw(22) << cv[1]
               << setw(22) << cv[3] << setprecision(6) << endl;
        }
      }
      if (params["lqcd"] >= 3.) {
        const double h = 0.1;
        vector<double> mst;
        for (int k = -3; k <= 3; ++k) {
          model->SetBaryonChemicalPotential(k * h * T * 1e-3); model->FillChemicalPotentials();
          model->CalculatePrimordialDensities();
          cout << "LQCDP " << setw(8) << T << setw(4) << k << setprecision(14) << setw(24) << model->Pressure() / T3 << setprecision(6) << endl;
        }
        model->SetBaryonChemicalPotential(0.); model->FillChemicalPotentials(); model->CalculatePrimordialDensities();
      }
      double s11, s31, s22, s13, q11, q31, q22, q13;
      mixed4(vS, c2S, c2BS, s11, s31, s22, s13);
      mixed4(vQ, c2Q, c2BQ, q11, q31, q22, q13);
      cout << "LQCD " << setw(8) << T << setw(12) << cB[1] << setw(12) << cB[3] << setw(12) << c2S
           << setw(12) << s11 << setw(12) << c2Q << setw(12) << q11
           << setw(12) << 0.5 * (c2QS - c2Q - c2S) << setw(10) << model->Pressure() / T3
           << setw(12) << s31 / s11 << setw(12) << s22 / s11 << setw(12) << s13 / s11 << setw(12) << q31 / q11
           << setw(12) << q22 / q11 << setw(12) << q13 / q11 << endl;
    }
    return 0;
  }

  // Diagnostic: single-particle (test-particle) potentials U_i = mu_i - mu*_i in symmetric matter, muQ = muS = 0,
  // at nB = upot_n * n0 (reached from above by mu* continuation). Use with include_leptons 0, include_mesons 0, snm 0.
  if (params["upot"] != 0.) {
    model->SetElectricChemicalPotential(0.);
    model->SetStrangenessChemicalPotential(0.);
    vector<double> ms; double msMuB = 0.;
    auto solveAt = [&](double muB, const vector<double> &ref, double refMuB) {
      model->SetBaryonChemicalPotential(muB);
      model->FillChemicalPotentials();
      if (!ref.empty()) {
        vector<double> init(ref);
        for (size_t i = 0; i < init.size(); ++i) init[i] += model->TPS()->Particle(i).BaryonCharge() * (muB - refMuB);
        model->SetMuStar(init);
      }
      model->CalculatePrimordialDensities();
      return model->BaryonDensity();
    };
    const double target = params["upot_n"] * n0;
    double hi = 1.10, nhi = solveAt(hi, ms, msMuB); ms = model->GetMuStar(); msMuB = hi;
    double lo = hi;
    while (nhi > target && hi > 0.90) {
      lo = hi - 0.002;
      double nlo = solveAt(lo, ms, msMuB);
      if (nlo < target) break;
      hi = lo; nhi = nlo; ms = model->GetMuStar(); msMuB = hi;
    }
    for (int it = 0; it < 60; ++it) {
      double mid = 0.5 * (lo + hi), nmid = solveAt(mid, ms, msMuB);
      if (nmid > target) { hi = mid; ms = model->GetMuStar(); msMuB = mid; } else lo = mid;
    }
    solveAt(hi, ms, msMuB);
    const auto mstar = model->GetMuStar();
    const double nB = model->BaryonDensity(), mN = 0.5 * (0.93827 + 0.93957);
    cout << fixed << setprecision(2);
    cout << "UPOT nB/n0=" << nB / n0 << " muB=" << hi * 1e3 << " MeV  P=" << model->Pressure() * 1e3 << " MeV/fm3  E/A-mN="
         << (model->EnergyDensity() / nB - mN) * 1e3 << " MeV" << endl;
    for (long long pdg : {2112LL, 2212LL, 1114LL, 2224LL, 3122LL, 3112LL, 3212LL, 3222LL, 3114LL, 3312LL, 3322LL, 3314LL, 3334LL}) {
      int i = model->TPS()->PdgToId(pdg); if (i < 0) continue;
      cout << "UPOT " << setw(14) << model->TPS()->Particle(i).Name() << " U = " << setw(8)
           << (model->ChemicalPotential(i) - mstar[i]) * 1e3 << " MeV" << endl;
    }
    return 0;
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

  // T = 0 Bose condensation bound (bec 1): every boson must satisfy mu_i = B_i muB + Q_i muQ + S_i muS <= m_i.
  // For mesons at muS = 0 this restricts muQ to [-m_pi-, +m_pi+]. If neutrality would require
  // muQ < -m_pi (i.e. mu_e > m_pi), the ground state has muQ = -m_pi and a pi- condensate whose density
  // equals the net positive charge left at that muQ (P_c = 0, e_c = m_pi * n_c, s_c = 0).
  // Mirror case (non-Gibbs scan): if neutrality would require muQ > +m_pi (negatively charged, Xi/Omega rich
  // matter, as with Eq. 6), muQ = +m_pi and a pi+ condensate carries the missing positive charge.
  // bec 0: no condensates; the non-Gibbs scan ends where neutrality would need muQ > +m_pi.
  double muQmin = -1.e9, muQmax = 1.e9;
  double muQpos = 1.e9;
  for (const auto &pp : model->TPS()->Particles())
    if (pp.Statistics() == -1 && pp.ElectricCharge() > 0 && pp.BaryonCharge() == 0)
      muQpos = min(muQpos, pp.Mass() / pp.ElectricCharge());
  int pdgBEC = 0; double mBEC = 0.;
  int pdgBECp = 0; double mBECp = 0.;   // positive condensing boson (pi+)
  if (params["bec"] != 0. && !snm) {
    for (int i = 0; i < model->TPS()->ComponentsNumber(); ++i) {
      const auto &pp = model->TPS()->Particle(i);
      if (pp.Statistics() != -1 || pp.BaryonCharge() != 0 || pp.ElectricCharge() == 0) continue;
      double q = pp.ElectricCharge(), m = pp.Mass();
      if (q < 0 && -m / fabs(q) > muQmin) { muQmin = -m / fabs(q); pdgBEC = pp.PdgId(); mBEC = m / fabs(q); }
      if (q > 0 && m / q < muQmax) { muQmax = m / q; pdgBECp = pp.PdgId(); mBECp = m / q; }
    }
    if (pdgBEC != 0) cout << "BEC bound: muQ >= " << muQmin << " GeV (condensing species PDG " << pdgBEC << ")" << endl;
    if (pdgBECp != 0) cout << "BEC bound: muQ <= " << muQmax << " GeV (condensing species PDG " << pdgBECp << ")" << endl;
  }

  double wt1 = get_wall_time();
  int written = 0;
  double muQguess = snm ? 0. : params["muQinit"];
  int nRowsPlus = 0;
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
    // upper end of the muQ range: +m_pi (pi+ condensate) for bec 1; for bec 0 the table ends there
    const double qTopG = (pdgBECp != 0) ? muQmax - 1.e-9 : muQpos - 1.e-6;
    bool stopTable = false;
    bool haveB = false;
    double qprev = params["muQinit"], dqlast = 0.008;
    for (double muB : grid) {
      double q = qprev, chi = 1., nCondG = 0., nCondPG = 0.; string phase = "uniform";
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
          refB = solveFrom(b0, muB, std::min(qprev + win, qTopG)); haveB = true;
        }
        auto best = [&](double q, St *sa, St *sb) {
          St a = solveFrom(refA, muB, q), b = solveFrom(refB, muB, q);
          if (sa) *sa = a; if (sb) *sb = b;
          double PA = a.ok ? a.P : -1e30, PB = b.ok ? b.P : -1e30;
          return std::max(PA, PB);
        };
        double lo = std::max(qprev - win, muQmin), hi = std::min(qprev + win, qTopG);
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
        chi = 1.; nCondG = 0.; nCondPG = 0.; phase = "uniform";
        P1 = S0; P2 = S0;
        if (qTopG - q < 1e-5 && solveFrom(S0, muB, qTopG).nQ < 0.) {
          // minimum sits on the upper bound muQ = +m_pi (negatively charged hadronic matter)
          if (pdgBECp == 0) {
            cout << "WARNING: table ends at muB=" << muB << ": neutrality needs muQ > +m_pi (bec 0: no pi+ condensate; use bec 1)" << endl;
            stopTable = true; break;
          }
          q = qTopG; S0 = solveFrom(S0, muB, q); P1 = P2 = S0; phase = "BEC+"; nCondPG = -S0.nQ;
        }
        else if (q - muQmin < 1e-5 && solveFrom(S0, muB, muQmin).nQ > 0.) {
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
      if (stopTable) break;
      if (phase == "BEC+") ++nRowsPlus;
      double nB = chi * P1.nB + (1. - chi) * P2.nB;
      double eps = chi * P1.e + (1. - chi) * P2.e + mBEC * nCondG + mBECp * nCondPG;
      double Pv = 0.5 * (P1.P + P2.P);
      fout << setw(w) << model->Parameters().T << setw(w) << muB << setw(w) << q << setw(w) << 0.
           << setw(w) << nB / n0 << setw(w) << (chi * P1.nQ + (1 - chi) * P2.nQ - nCondG + nCondPG) / n0
           << setw(w) << Pv << setw(w) << eps << setw(w) << 0. << setw(w) << chi;
      double ylisted = 0.;
      for (size_t k = 0; k < spec.size(); ++k) {
        double y = (chi * P1.y[k] + (1. - chi) * P2.y[k]) / nB;
        if (spec[k].second == pdgBEC) y += nCondG / nB;
        if (pdgBECp != 0 && spec[k].second == pdgBECp) y += nCondPG / nB;
        fout << setw(w) << y;
        if (spec[k].second != 11 && spec[k].second != 13 && spec[k].second != -211 && spec[k].second != 211) ylisted += y;
      }
      fout << setw(w) << 1. - ylisted << endl;
      cout << "muB=" << muB << " muQ=" << q << " nB/n0=" << nB / n0 << " P=" << Pv << " " << phase
           << " chi=" << chi << " nc/n0=" << (nCondG + nCondPG) / n0 << endl;
      // update branch references: A = negative/uniform phase, B = positive phase
      if (phase == "mixed") { if (P1.nQ < P2.nQ) { refA = P1; refB = P2; } else { refA = P2; refB = P1; } }
      else { refA = S0; if (B.ok && B.nQ > S0.nQ + 0.01 * n0) refB = B; else haveB = false; }
      dqlast = q - qprev; qprev = q; ++written;
    }
    fout.close();
    cout << "Wrote " << written << " rows to " << outputfile << " in " << (get_wall_time() - wt1) << " s"
         << "  (column chi = Gibbs volume fraction of the negatively charged phase; pi+ condensate rows: " << nRowsPlus << ")" << endl;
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
    // pi+ bound (bec 1) or threshold (bec 0); evaluated 1 eV below m_pi+ to keep the ideal-gas pi+ regular
    const double qTop = (pdgBECp != 0) ? muQmax - 1.e-9 : muQpos - 1.e-6;
    auto clampQ = [&](double q) { return min(max(q, muQmin), qTop); };
    double lo = clampQ(x0 - width), hi = clampQ(x0 + width), flo = F(lo), fhi = F(hi);
    int it = 0;
    while (flo * fhi > 0 && it < 30) {
      if (lo <= muQmin && flo > 0.) break;   // still positive at the BEC bound -> pi- condensate
      if (hi >= qTop && fhi < 0.) break;     // still negative at +m_pi -> pi+ condensate (bec 1) or end (bec 0)
      width *= 1.6; lo = clampQ(x0 - width); hi = clampQ(x0 + width); flo = F(lo); fhi = F(hi); ++it;
    }
    const bool needPlus = (hi >= qTop && fhi < 0. && flo * fhi > 0.);
    if (needPlus && pdgBECp == 0) {
      cout << "WARNING: table ends at muB=" << muB << " GeV: neutrality needs muQ > m_pi+ = " << muQpos
           << " GeV (bec 0: no pi+ condensate; use bec 1)" << endl;
      break;
    }
    double nCond = 0., nCondP = 0.;            // pi- and pi+ condensate densities [fm^-3]
    bool becPhase = false, becPlus = false;
    if (needPlus) {
      F(qTop);
      nCondP = -(model->ElectricChargeDensity() - target * model->BaryonDensity());
      becPlus = true; ++nRowsPlus;
    }
    else if (lo <= muQmin && flo > 0.) {
      F(muQmin);
      nCond = model->ElectricChargeDensity() - target * model->BaryonDensity();
      becPhase = true;
    }
    else if (flo * fhi > 0) { cerr << "No muQ bracket at muB=" << muB << endl; continue; }
    double bb = hi;
    if (!becPhase && !becPlus) {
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
    } else if (becPhase) { bb = muQmin; muQguess = muQmin; F(bb); }
    else { bb = qTop; muQguess = qTop; F(bb); }
    double fb_final = (becPhase || becPlus) ? 0. : (model->ElectricChargeDensity() - target * model->BaryonDensity()) / n0;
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
         << setw(w) << model->Parameters().muS << setw(w) << nB / n0 << setw(w) << (model->ElectricChargeDensity() - nCond + nCondP) / n0
         << setw(w) << model->Pressure() << setw(w) << model->EnergyDensity() + mBEC * nCond + mBECp * nCondP << setw(w) << model->EntropyDensity()
         << setw(w) << vs2;
    double ylisted = 0.;
    for (auto &s : spec) {
      double y = model->GetDensity(s.second, Feeddown::Primordial) / nB;
      if (s.second == pdgBEC) y += nCond / nB;    // condensed pi-
      if (s.second == pdgBECp) y += nCondP / nB;  // condensed pi+
      fout << setw(w) << y;
      if (s.second != 11 && s.second != 13 && s.second != -211 && s.second != 211) ylisted += y;
    }
    fout << setw(w) << 1. - ylisted << endl;
    if (params["topspec"] != 0.) {   // diagnostic: baryons inside the "other" column with Y > 1e-3
      cout << "OTHER nB/n0=" << nB / n0 << ":";
      for (int i = 0; i < model->TPS()->ComponentsNumber(); ++i) {
        const auto &pp = model->TPS()->Particle(i);
        bool listed = false;
        for (auto &sp : spec) if (sp.second == pp.PdgId()) listed = true;
        double y = model->Densities()[i] / nB;
        if (!listed && pp.BaryonCharge() != 0 && y > 1e-3) cout << " " << pp.Name() << "=" << y;
      }
      cout << endl;
    }
    ++written;
  }
  fout.close();
  double wt2 = get_wall_time();
  cout << "Wrote " << written << " rows to " << outputfile << " in " << (wt2 - wt1) << " s"
       << " (pi+ condensate rows: " << nRowsPlus << ")" << endl;
  delete model;
  return 0;
}
