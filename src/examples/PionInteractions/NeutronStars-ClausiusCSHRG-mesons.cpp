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
#include <ctime>
#include <cstdio>
#include <cassert>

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

// The range in muB to scan
map<string, double> params = {
	{ "muBmin", 1. }, // GeV
  { "muBmax", 2.700 }, // GeV
  { "muBstep", 0.010 }, // GeV
  { "include_leptons", 1}, // Include leptons in the calculation
  {"a", 0.35}, // Clausius attraction (starting value retained from CSHRG example)
  {"b", 4.3}, // Carnahan-Starling repulsion (default value from https://arxiv.org/pdf/2109.06799)
  {"c", 0}, // Clausius saturation parameter [fm^3]; c=b starting choice
  // --- interacting pion and kaon sectors at T = 0 (added; the hadronic part above is unchanged) ---
  {"meson_model", 0}, // 0: ideal mesons (original), 1: Skyrme U = -A n + B n^2, 2: effective mass M^2 = m^2 - a sigma + b sigma^2
  {"pi_p1", 0.}, {"pi_p2", 0.}, // Skyrme: A [GeV fm^3], B [GeV fm^6];  effective mass: a [-], b [GeV^-2]
  {"K_p1", 0.},  {"K_p2", 0.}
};

// T = 0 Bose condensate of one meson sector (pi or K) in the mean-field models fitted to lattice chi^Q:
//   Skyrme:          mu = m + U(n), U = -A n + B n^2 (n = condensate density), p = -A n^2/2 + 2 B n^3/3
//   effective mass:  mu = M(sigma), M^2 = m^2 - a sigma + b sigma^2, sigma = n_s/M = n/mu,  p = -a sigma^2/4 + b sigma^3/3
// (the same pressure functionals as the finite-T classes MesonSectorSkyrme / MesonSectorScalarMeanField; no thermal part at T = 0).
// The condensate has p > 0 above the Maxwell point mu_c (first-order onset with density jump 0 -> n*); for no attraction, mu_c = m.
struct MesonCondensate {
  int type = 0; double p1 = 0., p2 = 0., m = 0.;
  double muc() const {
    if (type == 1 && p1 > 0. && p2 > 0.) return m - 3. * p1 * p1 / (16. * p2);
    if (type == 2 && p1 > 0. && p2 > 0.) return sqrt(m * m - 3. * p1 * p1 / (16. * p2));
    return m;
  }
  // condensate density [fm^-3] and pressure [GeV/fm^3] on the condensed branch at chemical potential mu >= muc
  double n(double mu) const {
    if (type == 1) { double d = p1 * p1 - 4. * p2 * (m - mu); return (p1 + sqrt(std::max(d, 0.))) / (2. * p2); }
    if (type == 2) { double d = p1 * p1 - 4. * p2 * (m * m - mu * mu); double s = (p1 + sqrt(std::max(d, 0.))) / (2. * p2); return s * mu * xMath::GeVtoifm3(); }
    return 0.;
  }
  double p(double mu) const {
    if (type == 1) { double x = n(mu); return -p1 * x * x / 2. + 2. * p2 * x * x * x / 3.; }
    if (type == 2) { double s = n(mu) / mu / xMath::GeVtoifm3(); return (-p1 * s * s / 4. + p2 * s * s * s / 3.) * xMath::GeVtoifm3(); }
    return 0.;
  }
  double nstar() const { return (type == 0) ? 0. : n(muc()); }
};

// Read the parameters from file
void ReadParametersFromFileNS(const std::string &filename)
{
	if (filename == "")
		return;
	std::ifstream fin(filename);
	if (!fin.is_open()) {
		std::cerr << "Error: cannot open file " << filename << "using default parameter range" << std::endl;
		return;
	}

	std::string line;
	while (std::getline(fin, line)) {
		if (line.empty() || line[0] == '#') { continue; } // skip empty lines and comments
		std::istringstream iss(line);
		std::string param;
		if (!(iss >> param)) continue;
		if (param[0] == '#') { continue; } // skip comments
		double val;
		if (!(iss >> val)) { break; } // error
    params[param] = val;
	}

	fin.close();
}

// Calculates the neutron star matter EoS in beta-equilibrium
// for a given range of muB
// Usage: NeutronStars-ClausiusCSHRG <param_file> <outputfile>
// * <param_file> -- file with the parameters
// * <outputfile> -- file to write the results to
int main(int argc, char *argv[])
{
  // Parameter range from file
  string params_file = "";
  if (argc > 1)
    params_file = argv[1];
  ReadParametersFromFileNS(params_file);

  bool include_leptons = (params["include_leptons"] != 0.);

	std::string outputfile = "NSMatter-ClausiusCSHRG";
  if (include_leptons)
    outputfile += "-leptons";
  outputfile += "-mesons-output_c0.dat";
	if (argc > 2)
		outputfile = argv[2];


  vector<string> lists = {string(ThermalFIST_INPUT_FOLDER) + "/list/PDG2025/list.dat"};

  // If including leptons, add the list of charged leptons
  if (include_leptons)
    lists.push_back(string(ThermalFIST_INPUT_FOLDER) + "/list/electroweak/list-charged-leptons.dat");
	
	// Create the hadron list instance and read the list from file
	ThermalParticleSystem TPS(lists);

	// Create the ThermalModel instance, we will use real gas
	// Choose the class which fits the required variant of HRG model
	ThermalModelRealGas *model;
	model = new ThermalModelRealGas(&TPS);
  {
    ExcludedVolumeModelBase *evmod = new ExcludedVolumeModelCS();
    double b = params["b"];
    if (b != 0.) {
      auto vdWb = GetBaryonBaryonInteractionMatrix(model->TPS(), b);
      model->SetExcludedVolumeModel(new ExcludedVolumeModelCrosstermsGeneralized(evmod, vdWb));
    }

    double a = params["a"];
    double c = params["c"];

    // Keep baryons and antibaryons as separate interacting components.
    // Mesons receive a zero mean field.
    vector<int> mfComponents(model->TPS()->ComponentsNumber(), 2);
    for (int i = 0; i < model->TPS()->ComponentsNumber(); ++i) {
      int baryon = model->TPS()->Particle(i).BaryonCharge();
      if (baryon > 0) mfComponents[i] = 0;
      else if (baryon < 0) mfComponents[i] = 1;
    }
    vector<MeanFieldModelBase*> mfModels = {
      new MeanFieldModelClausius(a, c),
      new MeanFieldModelClausius(a, c),
      new MeanFieldModelVDW(0.)
    };
    static_cast<ThermalModelRealGas *>(model)->SetMeanFieldModel(
      new MeanFieldModelComponents(3, mfModels, mfComponents));
  }

	// Use (or not) finite resonance width
	bool useWidth = false;
	model->SetUseWidth(useWidth);
	if (useWidth)
		model->SetUseWidth(ThermalParticle::eBWconstBR);

	// Include (or not) quantum statistics
	bool useQStats = true;
	model->SetStatistics(useQStats);
	if (useQStats)
		model->SetCalculationType(IdealGasFunctions::Quadratures);

	// Prepare the output
	ofstream fout(outputfile);
	const int tabsize = 20;
	fout << std::setw(tabsize) << "T[GeV]" << " ";
	fout << std::setw(tabsize) << "muB[GeV]" << " ";
	fout << std::setw(tabsize) << "muQ[GeV]" << " ";
  fout << std::setw(tabsize) << "muS[GeV]" << " ";
  fout << std::setw(tabsize) << "nB[n0]" << " ";
  fout << std::setw(tabsize) << "nQ[n0]" << " ";     // Electri charge density (should be zero)
  fout << std::setw(tabsize) << "P[GeV/fm3]" << " "; // Pressure
  fout << std::setw(tabsize) << "e[GeV/fm3]" << " "; // Energy density
  fout << std::setw(tabsize) << "s[GeV/fm3]" << " "; // Entropy density (should be zero)
  fout << std::setw(tabsize) << "(1/3-p/e)" << " "; // trace anomaly
  // fout << std::setw(tabsize) << "vs2" << " "; // sound velocity squared
  fout << std::setw(tabsize) << "vs2" << " "; // adiabatic sound velocity squared
  fout << std::setw(tabsize) << "vT2" << " "; // isothermal sound velocity squared
  fout << std::setw(tabsize) << "Yp" << " ";  // proton fraction
  fout << std::setw(tabsize) << "Yn" << " ";  // neutron fraction
  fout << std::setw(tabsize) << "YSig-" << " ";  // Sigma-minus per baryon
  fout << std::setw(tabsize) << "YLambda" << " ";  // neutral Lambda per baryon
  fout << std::setw(tabsize) << "YXi-" << " ";  // Xi-minus per baryon
  fout << std::setw(tabsize) << "Ye" << " ";  // electron-to-baryon
  fout << std::setw(tabsize) << "Ymu" << " ";  // muon-to-baryon
  fout << std::setw(tabsize) << "Ypi-" << " ";  // pi- condensate per baryon
  fout << std::setw(tabsize) << "YK-" << " ";   // K- condensate per baryon
  fout << std::setw(tabsize) << "phase" << " "; // 0: no condensate, 1: mixed (Maxwell point), 2: homogeneous condensate
  fout << std::setw(tabsize) << "muQ_ideal[GeV]" << " "; // muQ of the original (ideal-meson) solution
  // full baryon composition: Delta(1232), Sigma0/+, Xi0, Sigma(1385)- and the remainder of the baryon density
  const vector<pair<long long, string>> extra = {{1114, "YDelta-"}, {2114, "YDelta0"}, {2214, "YDelta+"}, {2224, "YDelta++"},
                                                {3212, "YSig0"}, {3222, "YSig+"}, {3322, "YXi0"}, {3114, "YSig1385-"}};
  for (auto &x : extra) fout << std::setw(tabsize) << x.second << " ";
  fout << std::setw(tabsize) << "Yother_B" << " ";
	fout << std::setw(tabsize) << std::endl;

  // meson sectors
  MesonCondensate pis, kas;
  pis.type = kas.type = static_cast<int>(params["meson_model"]);
  pis.p1 = params["pi_p1"]; pis.p2 = params["pi_p2"]; pis.m = model->TPS()->ParticleByPDG(211).Mass();
  kas.p1 = params["K_p1"];  kas.p2 = params["K_p2"];  kas.m = model->TPS()->ParticleByPDG(321).Mass();
  cout << "meson model " << pis.type << ": condensation thresholds |muQ| = " << pis.muc() * 1e3 << " MeV (pi-), "
       << kas.muc() * 1e3 << " MeV (K-);  n* = " << pis.nstar() << ", " << kas.nstar() << " fm^-3" << endl;

  const double n0 = 0.16; // fm^-3

	// Timer
  double wt1 = get_wall_time();
  int iters = 0; // number of iterations

  // Beta-equilibrium conditions
  model->SetTemperature(0.);
  model->SetQoverB(0.);
  model->ConstrainMuS(false);
  model->SetStrangenessChemicalPotential(0.);

  // "Good" initial guess for muQ for muB = 940 MeV
  model->SetElectricChemicalPotential(-0.018);

  // For vs2
  double pprev = 0., eprev = 0.;

	// Loop over the chemical potential
  double muBmin = params["muBmin"];
  double muBmax = params["muBmax"];
  double dmuB   = params["muBstep"];
  for(double muB = muBmin; muB <= muBmax + 0.1 * dmuB; muB += dmuB) {
    model->SetBaryonChemicalPotential(muB);

    // Solve for beta-equilibrium (use previous muQ as initial guess)
    model->ConstrainChemicalPotentials(false);

    // Sometimes Broyden does not converge from first try (try to repeat and improve)
    {
      double rhoQ = model->ElectricChargeDensity() / n0;
      int max_repeats = 5;
      for(int i = 0; i < max_repeats && abs(rhoQ) > 1.e-10; i++) {
        model->ConstrainChemicalPotentials(false);
        rhoQ = model->ElectricChargeDensity() / n0;
      }
    }

    // Compute the densities
    model->CalculatePrimordialDensities();
    iters++;

    // --- meson condensate (mu_S = 0 in beta equilibrium: mu(pi-) = mu(K-) = -muQ) ---
    double muQ0 = model->Parameters().muQ;
    double npi = 0., nK = 0., pmes = 0., emes = 0.; int phase = 0;
    const MesonCondensate *cs = nullptr;
    if (pis.type != 0) {
      if (-muQ0 > pis.muc()) cs = &pis;
      if (-muQ0 > kas.muc() && (cs == nullptr || kas.muc() < cs->muc())) cs = &kas;
    }
    if (cs != nullptr) {
      double muc = cs->muc();
      model->SetElectricChemicalPotential(-muc);
      model->CalculatePrimordialDensities();
      double nQ = model->ElectricChargeDensity();
      double nc = 0.;
      if (nQ <= cs->nstar()) { phase = 1; nc = nQ; pmes = 0.; emes = muc * nc; }   // coexistence at the Maxwell point
      else {                                                                     // homogeneous condensate, |muQ| > muc
        phase = 2;
        double lo = muQ0, hi = -muc;                                             // f(lo) < 0, f(hi) > 0
        for (int it = 0; it < 60; ++it) {
          double mid = 0.5 * (lo + hi);
          model->SetElectricChemicalPotential(mid); model->CalculatePrimordialDensities();
          double f = model->ElectricChargeDensity() - cs->n(-mid);
          if (f > 0.) hi = mid; else lo = mid;
        }
        double muQ = 0.5 * (lo + hi);
        model->SetElectricChemicalPotential(muQ); model->CalculatePrimordialDensities();
        nc = cs->n(-muQ); pmes = cs->p(-muQ); emes = -muQ * nc - pmes;
      }
      if (cs == &pis) npi = nc; else nK = nc;
    }

    // Collect the output

    double T = model->Parameters().T; // Temperature in GeV
    double muQ = model->Parameters().muQ; // Electric charge chemical potential in GeV
    double muS = model->Parameters().muS; // Strangeness chemical potential in GeV

    double p = model->Pressure() + pmes;       // Pressure in GeV/fm3 (hadrons + leptons + meson condensate)
    double e = model->EnergyDensity() + emes;  // Energy density in GeV/fm3
    double s = model->EntropyDensity(); // Entropy density in fm-3
    double rhoB = model->BaryonDensity();         // Baryon density in fm-3
    double rhoQ = model->ElectricChargeDensity() - npi - nK; // Electric charge density in fm-3 (incl. condensate)
    double rhoS = model->StrangenessDensity();    // Strangeness density in fm-3
    double trace_anomaly = (1./3. - p/e);         // Trace anomaly

    double Yp = model->GetDensity(2212, Feeddown::Primordial) / rhoB; // proton fraction
    double Yn = model->GetDensity(2112, Feeddown::Primordial) / rhoB; // neutron fraction
    double YSig = model->GetDensity(3112, Feeddown::Primordial) / rhoB; // Sigma- fraction (PDG 3112)
    double YLam = model->GetDensity(3122, Feeddown::Primordial) / rhoB; // neutral Lambda fraction (PDG 3122)
    double YXi  = model->GetDensity(3312, Feeddown::Primordial) / rhoB; // Xi- fraction (PDG 3312)
    double Ye = 0.;
    double Ymu = 0.;
    if (include_leptons) {
      Ye  = model->GetDensity(11, Feeddown::Primordial) / rhoB; // electron-to-baryon
      Ymu = model->GetDensity(13, Feeddown::Primordial) / rhoB; // muon-to-baryon
    }


    // sound speed: finite difference along the scan (the fluctuation route does not include the condensate)
    double vs2fct = (eprev > 0. && e > eprev) ? (p - pprev) / (e - eprev) : 0.;
    double vT2fct = 0.;

    // Print to file
    fout << setw(tabsize) << T << " ";
    fout << setw(tabsize) << muB << " ";
    fout << setw(tabsize) << muQ << " ";
    fout << setw(tabsize) << muS << " ";
    fout << setw(tabsize) << rhoB / n0 << " ";
    fout << setw(tabsize) << rhoQ / n0 << " ";
    fout << setw(tabsize) << p << " ";
    fout << setw(tabsize) << e << " ";
    fout << setw(tabsize) << s << " ";
    fout << setw(tabsize) << trace_anomaly << " ";
    // fout << setw(tabsize) << vs2 << " "; // vs2 direct
    fout << setw(tabsize) << vs2fct << " "; // vs2 standard
    fout << setw(tabsize) << vT2fct << " ";
    fout << setw(tabsize) << Yp << " ";
    fout << setw(tabsize) << Yn << " ";
    fout << setw(tabsize) << YSig << " ";
    fout << setw(tabsize) << YLam << " ";
    fout << setw(tabsize) << YXi << " ";
    fout << setw(tabsize) << Ye << " ";
    fout << setw(tabsize) << Ymu << " ";
    fout << setw(tabsize) << npi / rhoB << " ";
    fout << setw(tabsize) << nK / rhoB << " ";
    fout << setw(tabsize) << phase << " ";
    fout << setw(tabsize) << muQ0 << " ";
    {
      double listed = 0.;
      for (long long pdg : {2212LL, 2112LL, 3112LL, 3122LL, 3312LL}) listed += model->GetDensity(pdg, Feeddown::Primordial);
      for (auto &x : extra) { double y = model->GetDensity(x.first, Feeddown::Primordial); listed += y; fout << setw(tabsize) << y / rhoB << " "; }
      fout << setw(tabsize) << 1. - listed / rhoB << " ";
    }
    fout << setw(tabsize) << endl;
    model->SetElectricChemicalPotential(muQ0);   // keep the original solution as the initial guess for the next muB

    pprev = p;
    eprev = e;
  }
	
	fout.close();


	double wt2 = get_wall_time();
	cout << setw(30) <<  "Running time: " << (wt2 - wt1) << " s" << endl;
	cout << setw(30) <<  "Time per single calculation: " << (wt2 - wt1) / iters << " s" << endl;

	// Cleanup
	delete model;

	return 0;
}

/**
 * \example NeutronStars-ClausiusCSHRG.cpp
 * 
 * An example of calculating the neutron star matter equation of state (EoS)
 * in beta-equilibrium over a range of baryon chemical potentials (\f$\mu_B\f$).
 * 
 * The EoS uses Clausius mean-field attraction for baryons and antibaryons
 * with Carnahan-Starling excluded-volume repulsion; the baryon and antibaryon sectors are treated separately. 
 * The defaults retain the CSHRG example values for a and b, with c=b as a starting Clausius parameter choice; adjust all three for the intended nuclear-matter calibration.
 * 
 * For each specified value of \f$\mu_B\f$, the following quantities are calculated:
 *   - Temperature
 *   - Baryon chemical potential
 *   - Electric charge chemical potential
 *   - Strangeness chemical potential
 *   - Baryon density
 *   - Electric charge density
 *   - Pressure
 *   - Energy density
 *   - Entropy density
 *   - Trace anomaly
 *   - Sound velocity squared (adiabatic)
 *   - Sound velocity squared (isothermal)
 *   - Proton fraction
 *   - Neutron fraction
 *   - Sigma- fraction
 *   - Lambda fraction
 *   - Electron-to-baryon ratio
 *   - Muon-to-baryon ratio
 * 
 * Usage:
 * ~~~.bash
 * NeutronStars-ClausiusCSHRG <param_file> <outputfile>
 * ~~~
 * 
 * Where:
 * - <param_file> is the file with the input parameters
 * - <outputfile> is the file to write the results to
 */



