/*
 * chi2Q, chi4Q of the HRG with a Skyrme-like mean field U(n) = -A n + B n^2 acting on a group of hadrons,
 * n = total density of that group, using Thermal-FIST's own ThermalModelRealGas + MeanFieldModelComponents
 * (no changes to Thermal-FIST). Energy-density functional v(n) = -A n^2/2 + B n^3/3, i.e. MeanFieldModelSkyrme with
 * gamma = 2, alpha = -A n0/2, beta = B n0^2/3.
 *
 * Groups:  pi   : pi+, pi0, pi-                     (cross-check against MesonSectorSkyrme)
 *          mes  : all mesons, one common density
 *          had  : all hadrons (mesons, baryons, antibaryons), one common density
 *          bar  : baryons and antibaryons, each their own density (no B-Bbar interaction), mesons ideal
 *          barpi: 'bar' with the parameters given, plus the pion Skyrme fit (A = 1.4565, B = 6.4328 m units)
 *
 * Usage: HadronicMeanField <list.dat> <T1,T2,...[MeV]>   then lines "<group> A[GeV fm^3] B[GeV fm^6]", "quit"
 * Output per request: ok chi2(T1) chi4(T1) n(T1) U(T1)[GeV] ...   (n, U of the interacting group, first component)
 */
#include <iostream>
#include <sstream>
#include <iomanip>
#include <cmath>
#include "HRGBase.h"
#include "HRGRealGas.h"

using namespace std;
using namespace thermalfist;

int main(int argc, char *argv[]) {
  if (argc < 3) { cerr << "usage: HadronicMeanField <list> <T1,T2,..>" << endl; return 1; }
  ThermalParticleSystem TPS(argv[1]);
  vector<double> Ts; { stringstream ss(argv[2]); string t; while (getline(ss, t, ',')) Ts.push_back(stod(t) * 1e-3); }
  const double n0 = 0.16, MPI = 0.14, FM3 = pow(5.06773, 3);
  const double Api = 1.45654994 / MPI / MPI / FM3, Bpi = 6.43279943 / pow(MPI, 5) / FM3 / FM3;   // pion Skyrme fit (120-150 MeV)
  int N = TPS.ComponentsNumber();
  vector<double> q(N); for (int i = 0; i < N; ++i) q[i] = TPS.Particle(i).ElectricCharge();
  cout << setprecision(10) << "ready " << Ts.size() << endl << flush;
  string line;
  while (getline(cin, line)) {
    if (line == "quit") break;
    stringstream ls(line); string grp; double A = 0., B = 0.; ls >> grp >> A >> B;
    // component assignment: 0 = no mean field
    vector<int> ind(N, 0); int ncomp = 2;
    vector<MeanFieldModelBase*> mf;
    auto sky = [&](double a, double b) { return new MeanFieldModelSkyrme(-a * n0 / 2., b * n0 * n0 / 3., 2.0, n0); };
    mf.push_back(new MeanFieldModelBase());
    for (int i = 0; i < N; ++i) {
      const ThermalParticle &p = TPS.Particle(i);
      long long pdg = p.PdgId();
      if (grp == "pi") ind[i] = (pdg == 211 || pdg == -211 || pdg == 111) ? 1 : 0;
      else if (grp == "mes") ind[i] = (p.BaryonCharge() == 0) ? 1 : 0;
      else if (grp == "had") ind[i] = 1;
      else if (grp == "bar" || grp == "barpi") ind[i] = (p.BaryonCharge() > 0) ? 1 : (p.BaryonCharge() < 0 ? 2 : 0);
    }
    if (grp == "bar" || grp == "barpi") ncomp = 3;
    if (grp == "barpi") {
      ncomp = 4;
      for (int i = 0; i < N; ++i) { long long pdg = TPS.Particle(i).PdgId(); if (pdg == 211 || pdg == -211 || pdg == 111) ind[i] = 3; }
    }
    mf.push_back(sky(A, B));
    if (ncomp >= 3) mf.push_back(sky(A, B));
    if (ncomp >= 4) mf.push_back(sky(Api, Bpi));
    MeanFieldModelComponents *mfm = new MeanFieldModelComponents(ncomp, mf, ind);
    ostringstream out; out << setprecision(10); bool ok = true;
    {
      ThermalModelRealGas model(&TPS);
      model.SetStatistics(true); model.SetUseWidth(ThermalParticle::ZeroWidth);
      model.SetMeanFieldModel(mfm); model.SetMultipleSolutionsMode(true);
      for (double T : Ts) {
        model.SetTemperature(T); model.SetBaryonChemicalPotential(0.); model.SetElectricChemicalPotential(0.);
        model.SetStrangenessChemicalPotential(0.); model.SetCharmChemicalPotential(0.);
        model.FillChemicalPotentials(); model.CalculatePrimordialDensities();
        vector<double> c = model.CalculateChargeFluctuations(q, 4);
        double n = 0.; for (int i = 0; i < N; ++i) if (ind[i] == 1) n += model.Densities()[i];
        double U = -A * n + B * n * n;
        if (!(std::isfinite(c[1]) && std::isfinite(c[3]))) ok = false;
        out << " " << c[1] << " " << c[3] << " " << n << " " << U;
      }
    }
    // mfm (and its component models) is deleted by ~ThermalModelRealGas
    cout << (ok ? "ok" : "fail") << out.str() << endl << flush;
  }
  return 0;
}
