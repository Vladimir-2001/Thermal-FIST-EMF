/*
 * Thermal-FIST package
 *
 * Copyright (c) 2025 Volodymyr Vovchenko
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
#include <limits>
#include <algorithm>
#include <string>

#include "HRGBase.h"
#include "HRGEV.h"
#include "HRGFit.h"
#include "HRGVDW.h"
#include "HRGRealGas.h"

#include "HRGEV/ExcludedVolumeHelper.h"

#include "ThermalFISTConfig.h"

using namespace std;

#ifdef ThermalFIST_USENAMESPACE
using namespace thermalfist;
#endif

// Single-channel DD-HRG (Clausius mean field + TVM excluded volume) for beta-equilibrated,
// charge-neutral neutron-star matter at T = 0, as used for Fig. 1 of arXiv:2609.05777:
//   f_i = exp(-4 eta - 8 eta^2),  eta = b n_B / 4      (baryon-baryon, separately antibaryon-antibaryon)
//   v   = -a n_B^2 / (1 + c n_B)                         (baryons; separately antibaryons)
// with the like-isospin (nn) channel parameters of the isospin-split nuclear-matter fit applied
// to all baryon pairs. Mesons and leptons are ideal.
//
// Presets (set "preset" to the K0 value; explicit a, b, c in the parameter file override them):
//   K0 = 320 MeV : a = 0.232 GeV fm^3, b = 1.864 fm^3, c = 3.0 fm^3   (authors' values)
//   K0 = 250 MeV : a = 0.2505,         b = 1.4955,      c = 4.5        (nn channel of an n0, E/A, J=32.5, L=58.9 refit)
//   K0 = 564 MeV : a = 0.2009,         b = 3.0822,      c = 0          (same refit, VDW limit)
map<string, double> params = {
  { "preset", 320 },
  { "muBmin", 0.9396 },      // GeV, just above the neutron mass: matter starts continuously at n_B -> 0
  { "muBfine", 0.990 },      // GeV, fine grid below this value (the low-density rows become the star's outer layers)
  { "muBstepfine", 0.0005 }, // GeV
  { "muBmax", 3.000 },       // GeV (2.7 in the paper; K0=564 peaks right at 2.7)
  { "muBstep", 0.005 },      // GeV
  { "include_leptons", 1 },
  { "ev", 0 },               // 0: TVM, 1: Carnahan-Starling
  { "compute_cs2", 1 },      // analytic cs2 (as in Fig. 1a); 0 = skip (much faster, use dP/de instead)
  { "bec", 1 },              // T=0 Bose bound mu_i <= m_i: muQ >= -m_pi, with a pi- condensate if needed
  { "muQinit", -0.001 }      // GeV, initial guess for muQ at muBmin
};
map<string, bool> userSet;

void ReadParametersFromFileNS(const std::string &filename)
{
  if (filename == "") return;
  std::ifstream fin(filename);
  if (!fin.is_open()) {
    std::cerr << "Error: cannot open file " << filename << ", using default parameters" << std::endl;
    return;
  }
  std::string line;
  while (std::getline(fin, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream iss(line);
    std::string param;
    if (!(iss >> param)) continue;
    if (param[0] == '#') continue;
    double val;
    if (!(iss >> val)) break;
    params[param] = val;
    userSet[param] = true;
  }
}

// Usage: example-NeutronStars-ClausiusTVMHRG <param_file> <outputfile>
int main(int argc, char *argv[])
{
  string params_file = (argc > 1) ? argv[1] : "";
  ReadParametersFromFileNS(params_file);

  // presets for the nn-channel parameters
  int preset = static_cast<int>(params["preset"] + 0.5);
  double aP = 0.232, bP = 1.864, cP = 3.0;
  if (preset == 250) { aP = 0.2505; bP = 1.4955; cP = 4.5; }
  if (preset == 564) { aP = 0.2009; bP = 3.0822; cP = 0.0; }
  const double a = userSet.count("a") ? params["a"] : aP;
  const double b = userSet.count("b") ? params["b"] : bP;
  const double c = userSet.count("c") ? params["c"] : cP;

  bool include_leptons = (params["include_leptons"] != 0.);
  std::string outputfile = "NSMatter-ClausiusTVMHRG-K" + to_string(preset) + ".dat";
  if (argc > 2) outputfile = argv[2];

  vector<string> lists = { string(ThermalFIST_INPUT_FOLDER) + "/list/PDG2025/list.dat" };
  if (include_leptons)
    lists.push_back(string(ThermalFIST_INPUT_FOLDER) + "/list/electroweak/list-charged-leptons.dat");
  ThermalParticleSystem TPS(lists);

  ThermalModelRealGas *model = new ThermalModelRealGas(&TPS);
  {
    ExcludedVolumeModelBase *evmod = (params["ev"] == 1.) ? (ExcludedVolumeModelBase*)new ExcludedVolumeModelCS()
                                                          : (ExcludedVolumeModelBase*)new ExcludedVolumeModelTVM();
    if (b != 0.)
      model->SetExcludedVolumeModel(new ExcludedVolumeModelCrosstermsGeneralized(evmod,
        GetBaryonBaryonInteractionMatrix(model->TPS(), b)));
    // Baryons (0) and antibaryons (1) as separate Clausius components, mesons/leptons (2) free
    vector<int> mfComponents(model->TPS()->ComponentsNumber(), 2);
    for (int i = 0; i < model->TPS()->ComponentsNumber(); ++i) {
      int B = model->TPS()->Particle(i).BaryonCharge();
      if (B > 0) mfComponents[i] = 0;
      else if (B < 0) mfComponents[i] = 1;
    }
    vector<MeanFieldModelBase*> mfModels = { new MeanFieldModelClausius(a, c), new MeanFieldModelClausius(a, c),
                                             new MeanFieldModelVDW(0.) };
    model->SetMeanFieldModel(new MeanFieldModelComponents(3, mfModels, mfComponents));
  }
  cout << "Preset K0=" << preset << " MeV: a=" << a << " GeV fm^3, b=" << b << " fm^3, c=" << c
       << " fm^3, EV=" << (params["ev"] == 1. ? "CS" : "TVM") << endl;

  model->SetUseWidth(false);
  model->SetStatistics(true);
  model->SetCalculationType(IdealGasFunctions::Quadratures);

  // Output
  vector<pair<string, long long>> spec = {
    {"Yp", 2212}, {"Yn", 2112}, {"YSig-", 3112}, {"YLambda", 3122}, {"YDelta-", 1114}, {"YXi-", 3312},
    {"Ye", 11}, {"Ymu", 13}, {"YSig0", 3212}, {"YSig+", 3222}, {"YDelta0", 2114}, {"YDelta+", 2214},
    {"YDelta++", 2224}, {"YXi0", 3322}, {"Ypi-", -211} };
  ofstream fout(outputfile);
  const int tabsize = 20;
  for (string h : {"T[GeV]", "muB[GeV]", "muQ[GeV]", "muS[GeV]", "nB[n0]", "nQ[n0]", "P[GeV/fm3]",
                   "e[GeV/fm3]", "s[GeV/fm3]", "(1/3-p/e)", "vs2", "vT2"})
    fout << setw(tabsize) << h << " ";
  for (auto &s : spec) fout << setw(tabsize) << s.first << " ";
  fout << setw(tabsize) << "Yother" << endl;
  fout << setprecision(10);

  const double n0 = 0.16;
  model->SetTemperature(0.);
  model->SetQoverB(0.);
  model->ConstrainMuS(false);
  model->SetStrangenessChemicalPotential(0.);

  // T = 0 Bose bound: mu_i = Q_i muQ <= m_i for every charged meson (muS = 0)  ->  muQ >= -m_pi.
  // Stock Thermal-FIST silently clamps mu -> m and returns zero density; here the excess positive
  // charge at muQ = -m_pi is carried by a pi- condensate (P_c = 0, e_c = m_pi n_c).
  double muQmin = -1.e9; double mBEC = 0.; long long pdgBEC = 0;
  if (params["bec"] != 0.) {
    for (int i = 0; i < model->TPS()->ComponentsNumber(); ++i) {
      const auto &p = model->TPS()->Particle(i);
      if (p.Statistics() != -1 || p.BaryonCharge() != 0 || p.ElectricCharge() >= 0) continue;
      double q = -p.Mass() / fabs(p.ElectricCharge());
      if (q > muQmin) { muQmin = q; mBEC = -q; pdgBEC = p.PdgId(); }
    }
  }

  vector<double> grid;
  for (double mu = params["muBmin"]; mu < params["muBfine"] - 1.e-9; mu += params["muBstepfine"]) grid.push_back(mu);
  for (double mu = params["muBfine"]; mu <= params["muBmax"] + 1.e-9; mu += params["muBstep"]) grid.push_back(mu);

  double wt1 = get_wall_time();
  int iters = 0, nBEC = 0, nBad = 0;
  double muQguess = params["muQinit"];
  bool haveRef = false; vector<double> muStarRef; double muBRef = 0., muQRef = 0.;
  double Pprev = -1., eprev = -1.;

  for (double muB : grid) {
    model->SetBaryonChemicalPotential(muB);
    // Charge neutrality: Brent root in muQ. Every trial starts from mu* of the last accepted point
    // (shifted by the change of bare chemical potentials) so the solver stays on the continued branch.
    auto F = [&](double muQ) {
      model->SetElectricChemicalPotential(muQ);
      model->FillChemicalPotentials();
      if (haveRef) {
        vector<double> init(muStarRef);
        for (size_t i = 0; i < init.size(); ++i) {
          const auto &p = model->TPS()->Particle(i);
          init[i] += p.BaryonCharge() * (muB - muBRef) + p.ElectricCharge() * (muQ - muQRef);
        }
        model->SetMuStar(init);
      }
      model->CalculatePrimordialDensities();
      return model->ElectricChargeDensity() / n0;
    };
    auto clampQ = [&](double q) { return std::max(q, muQmin); };
    double width = 0.004, x0 = clampQ(muQguess);
    double lo = clampQ(x0 - width), hi = x0 + width, flo = F(lo), fhi = F(hi);
    for (int it = 0; it < 30 && flo * fhi > 0.; ++it) {
      if (lo <= muQmin && flo > 0.) break;
      width *= 1.6; lo = clampQ(x0 - width); hi = x0 + width; flo = F(lo); fhi = F(hi);
    }
    double nCond = 0., muQ = 0.;
    if (lo <= muQmin && flo > 0.) {            // pi- condensate
      muQ = muQmin; F(muQ); nCond = model->ElectricChargeDensity(); ++nBEC;
    }
    else if (flo * fhi > 0.) { cerr << "No muQ bracket at muB=" << muB << "; row skipped" << endl; continue; }
    else {                                     // Brent's method
      double aa = lo, bb = hi, fa = flo, fb = fhi, cc = aa, fc = fa, d = bb - aa, e = d;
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
          if (2. * pp < std::min(3. * xm * qq - fabs(tol * qq), fabs(e * qq))) { e = d; d = pp / qq; } else { d = xm; e = d; }
        } else { d = xm; e = d; }
        aa = bb; fa = fb;
        bb += (fabs(d) > tol) ? d : (xm > 0 ? tol : -tol);
        fb = F(bb);
      }
      muQ = bb; F(muQ);
      if (fabs(model->ElectricChargeDensity() / n0) > 1e-8)
        cerr << "WARNING: neutrality residual " << model->ElectricChargeDensity() / n0 << " at muB=" << muB << endl;
    }
    double rhoB = model->BaryonDensity();
    if (rhoB < 1.e-12) continue;
    haveRef = true; muStarRef = model->GetMuStar(); muBRef = muB; muQRef = muQ; muQguess = muQ;
    iters++;

    double p = model->Pressure();
    double eps = model->EnergyDensity() + mBEC * nCond;   // condensate rest energy (P_c = 0)
    if (Pprev >= 0. && (p <= Pprev || eps <= eprev)) {
      ++nBad;
      cerr << "WARNING: P(e) not monotone at muB=" << muB << " (possible branch jump)" << endl;
    }
    Pprev = p; eprev = eps;

    double vs2 = std::numeric_limits<double>::quiet_NaN(), vT2 = vs2;
    if (params["compute_cs2"] != 0.) {
      model->CalculateFluctuations();
      vs2 = model->cs2(true, true, false);
      vT2 = model->cT2(true, true, false);
    }

    fout << setw(tabsize) << 0. << " " << setw(tabsize) << muB << " " << setw(tabsize) << muQ << " "
         << setw(tabsize) << model->Parameters().muS << " " << setw(tabsize) << rhoB / n0 << " "
         << setw(tabsize) << (model->ElectricChargeDensity() - nCond) / n0 << " " << setw(tabsize) << p << " "
         << setw(tabsize) << eps << " " << setw(tabsize) << model->EntropyDensity() << " "
         << setw(tabsize) << 1. / 3. - p / eps << " " << setw(tabsize) << vs2 << " " << setw(tabsize) << vT2 << " ";
    double ylisted = 0.;
    for (auto &s : spec) {
      double y = model->GetDensity(s.second, Feeddown::Primordial) / rhoB;
      if (s.second == pdgBEC) y += nCond / rhoB;
      fout << setw(tabsize) << y << " ";
      if (s.second != 11 && s.second != 13 && s.second != -211) ylisted += y;
    }
    fout << setw(tabsize) << 1. - ylisted << endl;
  }
  fout.close();

  double wt2 = get_wall_time();
  cout << "Wrote " << iters << " rows to " << outputfile << " in " << (wt2 - wt1) << " s"
       << " (pi- condensate rows: " << nBEC << ", non-monotone rows: " << nBad << ")" << endl;
  delete model;
  return 0;
}

/**
 * \example NeutronStars-ClausiusTVMHRG.cpp
 *
 * Beta-equilibrated, charge-neutral neutron-star matter at T = 0 in the single-channel DD-HRG
 * (Clausius mean field + trivirial (TVM) excluded volume) with presets for K0 = 250, 320, 564 MeV.
 *
 * Usage:
 * ~~~.bash
 * example-NeutronStars-ClausiusTVMHRG <param_file> <outputfile>
 * ~~~
 */
