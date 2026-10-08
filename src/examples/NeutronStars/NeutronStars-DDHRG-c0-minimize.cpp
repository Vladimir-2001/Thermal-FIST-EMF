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
#include <cmath>
#include <cstdlib>
#include <limits>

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

// Paper-inspired c=0 DD-HRG benchmark. The draft quotes ranges for the
// isospin-channel ratios, not a unique pair of values; use their midpoints.
// The channel mapping below classifies pairs by the signs of their I3 values.
// This is an explicit reproducible approximation for resonances/hyperons.
constexpr double aBar = 0.350; // GeV fm^3, symmetric-matter average
constexpr double bBar = 4.300; // fm^3, symmetric-matter average
constexpr double ratioANpNn = 2.6;
constexpr double ratioBNpNn = 1.7;
constexpr double aNn = 2.0 * aBar / (1.0 + ratioANpNn);
constexpr double aNp = ratioANpNn * aNn;
constexpr double bNn = 2.0 * bBar / (1.0 + ratioBNpNn);
constexpr double bNp = ratioBNpNn * bNn;

// The range in muB to scan
map<string, double> params = {
  { "muBmin", 1.000 }, // GeV
  { "muBmax", 2.500 }, // GeV; extended high-density continuation
  { "muBstep", 0.010 }, // GeV
  { "include_leptons", 1}, // Include leptons in the calculation
  { "gradient_test", 0}, { "gradient_start", 1.545}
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
// Usage: NeutronStars-DDHRG-c0 <param_file> <outputfile>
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

	std::string outputfile = "NSMatter-DDHRG-c0-midpoint";
  if (include_leptons)
    outputfile += "-leptons";
  outputfile += ".dat";
	if (argc > 2)
		outputfile = argv[2];


  vector<string> lists = {string(ThermalFIST_INPUT_FOLDER) + "/list/PDG2025/list.dat"};

  // If including leptons, add the list of charged leptons
  if (include_leptons)
    lists.push_back(string(ThermalFIST_INPUT_FOLDER) + "/list/electroweak/list-charged-leptons.dat");
	
	// Read all PDG2025 baryons/resonances plus charged leptons. Mesons are
	// excluded because the draft's neutron-star matter is baryon + lepton matter;
	// including charged mesons would introduce a separate T=0 condensate phase.
	ThermalParticleSystem TPS(lists);
	for (int i = static_cast<int>(TPS.Particles().size()) - 1; i >= 0; --i) {
	  const auto &particle = TPS.Particle(i);
	  const long long pdg = std::llabs(particle.PdgId());
	  const bool lepton = pdg == 11 || pdg == 13 || pdg == 15;
	  if (particle.BaryonCharge() == 0 && !(include_leptons && lepton))
	    TPS.RemoveParticleAt(i);
	}
	cout << "Full PDG2025 baryon list plus leptons: " << TPS.Particles().size()
	     << " species" << endl;

	// Create the ThermalModel instance, we will use real gas
	// Choose the class which fits the required variant of HRG model
	ThermalModelRealGas *model;
	model = new ThermalModelRealGas(&TPS);
  {
    const auto *tps = model->TPS();
    const int nSpecies = static_cast<int>(tps->Particles().size());
    vector<vector<double>> aij(nSpecies, vector<double>(nSpecies, 0.));
    vector<vector<double>> bij(nSpecies, vector<double>(nSpecies, 0.));

    // For nucleons, I3_i I3_j > 0 is the like channel (nn/pp),
    // and I3_i I3_j < 0 is the unlike channel (np). I3=0 pairs use
    // the quoted symmetric-matter average. Apply the same two-channel
    // rule to other light baryons as an explicit approximation.
    vector<double> i3(nSpecies, 0.);
    vector<int> baryon(nSpecies, 0);
    for (int i = 0; i < nSpecies; ++i) {
      const auto &particle = tps->Particle(i);
      baryon[i] = particle.BaryonCharge();
      // Gell-Mann-Nishijima: Q = I3 + (B + S)/2 (light-flavor sector).
      i3[i] = particle.ElectricCharge()
        - 0.5 * (particle.BaryonCharge() + particle.Strangeness());
    }

    for (int i = 0; i < nSpecies; ++i) {
      for (int j = 0; j < nSpecies; ++j) {
        // Separate baryon-baryon and antibaryon-antibaryon blocks;
        // leave meson and baryon-antibaryon interactions off.
        if (!((baryon[i] > 0 && baryon[j] > 0)
           || (baryon[i] < 0 && baryon[j] < 0)))
          continue;

        const double product = i3[i] * i3[j];
        if (std::abs(i3[i]) < 1.e-12 || std::abs(i3[j]) < 1.e-12) {
          aij[i][j] = aBar;
          bij[i][j] = bBar;
        } else if (product > 0.) {
          aij[i][j] = aNn;
          bij[i][j] = bNn;
        } else {
          aij[i][j] = aNp;
          bij[i][j] = bNp;
        }
      }
    }

    // DD-HRG c=0: VDW attraction matrix plus TVM available volume.
    model->SetExcludedVolumeModel(new ExcludedVolumeModelCrosstermsGeneralized(
      new ExcludedVolumeModelTVM(), bij));
    model->SetMeanFieldModel(new MeanFieldModelMultiVDW(aij));

    cout << "DD-HRG c=0 midpoint matrix parameters: a_nn=" << aNn
         << " a_np=" << aNp << " GeV fm^3, b_nn=" << bNn
         << " b_np=" << bNp << " fm^3" << endl;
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
  fout << std::setw(tabsize) << "dpde_FD" << " "; // finite-difference diagnostic
  fout << std::setw(tabsize) << "vT2_uncomputed" << " "; // not needed for this TOV-only run
  fout << std::setw(tabsize) << "Yp" << " ";  // proton fraction
  fout << std::setw(tabsize) << "Yn" << " ";  // neutron fraction
  fout << std::setw(tabsize) << "YSig-" << " ";  // Sigma-minus per baryon
  fout << std::setw(tabsize) << "YLambda" << " ";  // neutral Lambda per baryon
  fout << std::setw(tabsize) << "YDelta-" << " ";  // Delta-minus per baryon
  fout << std::setw(tabsize) << "YXi-" << " ";  // Xi-minus per baryon
  fout << std::setw(tabsize) << "Ye" << " ";  // electron-to-baryon
  fout << std::setw(tabsize) << "Ymu" << " ";  // muon-to-baryon
	fout << std::setw(tabsize) << std::endl;

  const double n0 = 0.16; // fm^-3

	// Timer
  double wt1 = get_wall_time();
  int iters = 0; // number of iterations

  // Beta-equilibrium conditions
  model->SetTemperature(0.);
  model->SetQoverB(0.);
  model->ConstrainMuQ(false); // solve charge neutrality with a bracketed scalar muQ root below
  model->ConstrainMuS(false);
  model->SetStrangenessChemicalPotential(0.);

  model->SetElectricChemicalPotential(-0.018);

  double pprev = 0., eprev = 0.;
  bool havePrevious = false;

	// Loop over the chemical potential
  double muBmin = params["muBmin"];
  double muBmax = params["muBmax"];
  double dmuB   = params["muBstep"];
  // Seed a high-density-only continuation from the last known neutral branch.
  // The 1.52 and 1.53 GeV points imply muQ ~= -0.00262 GeV at 1.54 GeV.
  double muQGuess = muBmin >= 1.54 ? -0.00262689 :
                    (muBmin >= 1.53 ? -0.00433716 :
                     (muBmin >= 1.4 ? -0.012 : -0.14));
  double prevMuB = 0., lastMuB = 0., prevMuQ = 0., lastMuQ = muQGuess;
  bool haveLastMuQ = false, havePrevMuQ = false;
  if (muBmin >= 1.55) {
    // Two completed points seed a linear continuation before the scan starts.
    prevMuB = 1.53; prevMuQ = -0.00433716;
    lastMuB = 1.54; lastMuQ = -0.00262689;
    haveLastMuQ = havePrevMuQ = true;
  }
  for(double muB = muBmin; muB <= muBmax + 0.1 * dmuB; muB += dmuB) {
    cout << "Solving muB=" << muB << endl;
    if (haveLastMuQ && havePrevMuQ && lastMuB > prevMuB) {
      const double slope = (lastMuQ - prevMuQ) / (lastMuB - prevMuB);
      muQGuess = lastMuQ + slope * (muB - lastMuB);
    }
    model->SetBaryonChemicalPotential(muB);

    auto chargeAtMuQ = [&](double muQ) {
      model->SetElectricChemicalPotential(muQ);
      model->FillChemicalPotentials();
      model->CalculatePrimordialDensities();
      return model->ElectricChargeDensity();
    };
    double rhoQGuess = chargeAtMuQ(muQGuess);
    if (params["gradient_test"] != 0. && muB >= params["gradient_start"]) {
      // Test-only steepest descent on F(muQ) = 1/2 [nQ(muQ)/n0]^2.
      // Backtracking prevents a trial step from accepting a worse residual.
      double x = muQGuess;
      double r = chargeAtMuQ(x) / n0;
      double alpha = 2.5e-4;
      for (int iter = 0; iter < 80 && std::abs(r) > 1.e-6; ++iter) {
        const double h = 1.e-6;
        const double rplus = chargeAtMuQ(x + h) / n0;
        const double rminus = chargeAtMuQ(x - h) / n0;
        const double grad = (rplus - rminus) / (2. * h);
        const double gradF = r * grad;
        if (!std::isfinite(gradF) || std::abs(gradF) < 1.e-12) break;
        const double direction = gradF > 0. ? -1. : 1.;
        bool accepted = false;
        double trialStep = alpha;
        for (int backtrack = 0; backtrack < 18; ++backtrack) {
          const double trialX = x + direction * trialStep;
          const double trialR = chargeAtMuQ(trialX) / n0;
          if (std::isfinite(trialR) && std::abs(trialR) < std::abs(r)) {
            x = trialX;
            r = trialR;
            alpha = std::min(trialStep * 1.35, 0.0025);
            accepted = true;
            break;
          }
          trialStep *= 0.5;
        }
        if (!accepted) break;
      }
      muQGuess = x;
      rhoQGuess = chargeAtMuQ(muQGuess);
      cout << "  gradient minimizer muQ=" << muQGuess
           << " nQ/n0=" << rhoQGuess / n0 << endl;
    }
    else if (model->BaryonDensity() < 1.e-12 && std::abs(rhoQGuess / n0) < 1.e-8) {
      muQGuess = 0.0;
      chargeAtMuQ(muQGuess);
    } else if (std::abs(rhoQGuess / n0) >= 1.e-6) {
      double width = 0.005;
      double muQLo = muQGuess - width, muQHi = muQGuess + width;
      double rhoQLo = chargeAtMuQ(muQLo), rhoQHi = chargeAtMuQ(muQHi);
      int expansions = 0;
      while (rhoQLo * rhoQHi > 0.0 && expansions < 10) {
        width *= 1.8;
        muQLo = muQGuess - width;
        muQHi = muQGuess + width;
        rhoQLo = chargeAtMuQ(muQLo);
        rhoQHi = chargeAtMuQ(muQHi);
        ++expansions;
      }
      if (rhoQLo * rhoQHi > 0.0) {
        cerr << "No neutral muQ bracket at muB=" << muB << " GeV; stopping scan."
             << endl;
        break;
      }
      double muQRoot = muQGuess;
      for (int rootIter = 0; rootIter < 35; ++rootIter) {
        muQRoot = 0.5 * (muQLo + muQHi);
        const double rhoQMid = chargeAtMuQ(muQRoot);
        if (std::abs(rhoQMid / n0) < 1.e-6) break;
        if ((rhoQLo < 0.0) == (rhoQMid < 0.0)) {
          muQLo = muQRoot;
          rhoQLo = rhoQMid;
        } else {
          muQHi = muQRoot;
          rhoQHi = rhoQMid;
        }
      }
      muQGuess = muQRoot;
      chargeAtMuQ(muQGuess);
    } else {
      chargeAtMuQ(muQGuess);
    }
    const double neutralityResidual = model->ElectricChargeDensity() / n0;
    cout << "  neutral solve nQ/n0=" << neutralityResidual << endl;
    if (!std::isfinite(neutralityResidual) || std::abs(neutralityResidual) > 1.e-6) {
      cerr << "Charge-neutral root did not converge at muB=" << muB
           << " GeV; refusing to write a non-neutral EOS row." << endl;
      break;
    }
    if (haveLastMuQ) {
      prevMuB = lastMuB;
      prevMuQ = lastMuQ;
      havePrevMuQ = true;
    }
    lastMuB = muB;
    lastMuQ = model->Parameters().muQ;
    muQGuess = lastMuQ;
    haveLastMuQ = true;
    iters++;

    // Collect the output

    double T = model->Parameters().T; // Temperature in GeV
    double muQ = model->Parameters().muQ; // Electric charge chemical potential in GeV
    double muS = model->Parameters().muS; // Strangeness chemical potential in GeV

    double p = model->Pressure();       // Pressure in GeV/fm3
    double e = model->EnergyDensity();  // Energy density in GeV/fm3
    double s = model->EntropyDensity(); // Entropy density in fm-3
    double rhoB = model->BaryonDensity();         // Baryon density in fm-3
    double rhoQ = model->ElectricChargeDensity(); // Electric charge density in fm-3
    double rhoS = model->StrangenessDensity();    // Strangeness density in fm-3
    double trace_anomaly = (1./3. - p/e);         // Trace anomaly

    const double invRhoB = rhoB > 1.e-14 ? 1. / rhoB : 0.;
    double Yp = model->GetDensity(2212, Feeddown::Primordial) * invRhoB; // proton fraction
    double Yn = model->GetDensity(2112, Feeddown::Primordial) * invRhoB; // neutron fraction
    double YSig = model->GetDensity(3112, Feeddown::Primordial) * invRhoB; // Sigma- fraction (PDG 3112)
    double YLam = model->GetDensity(3122, Feeddown::Primordial) * invRhoB; // neutral Lambda fraction (PDG 3122)
    double YDelta = model->GetDensity(1114, Feeddown::Primordial) * invRhoB; // Delta- fraction (PDG 1114)
    double YXi  = model->GetDensity(3312, Feeddown::Primordial) * invRhoB; // Xi- fraction (PDG 3312)
    double Ye = 0.;
    double Ymu = 0.;
    if (include_leptons) {
      Ye  = model->GetDensity(11, Feeddown::Primordial) * invRhoB; // electron-to-baryon
      Ymu = model->GetDensity(13, Feeddown::Primordial) * invRhoB; // muon-to-baryon
    }


    // vs2 = rhoB / muB * dmub / drhob
    // For strangeness-neutral: vs2 = rhoB / muB / (chi2B + chi11BQ * dmuQ/dmuB)
    // A backward finite difference is recorded only as a quick diagnostic.
    // Full cs2/cT2 susceptibilities are intentionally omitted in this
    // c=0 TOV benchmark; they are expensive and are not TOV inputs.
    const double vs2fct = havePrevious && e != eprev
      ? (p - pprev) / (e - eprev)
      : std::numeric_limits<double>::quiet_NaN();
    const double vT2fct = std::numeric_limits<double>::quiet_NaN();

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
    fout << setw(tabsize) << YDelta << " ";
    fout << setw(tabsize) << YXi << " ";
    fout << setw(tabsize) << Ye << " ";
    fout << setw(tabsize) << Ymu << " ";
    fout << setw(tabsize) << endl;

    pprev = p;
    eprev = e;
    havePrevious = true;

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
 * \example NeutronStars-DDHRG-c0.cpp
 * 
 * An example of calculating the neutron star matter equation of state (EoS)
 * in beta-equilibrium over a range of baryon chemical potentials (\f$\mu_B\f$).
 * 
 * This paper-inspired c=0 benchmark uses the full PDG2025 baryon/resonance
 * list with leptons, pair-dependent VDW attraction, and TVM excluded-volume
 * repulsion. Mesons are omitted because the draft's neutron-star matter is
 * baryonic plus leptonic. Charge neutrality is solved explicitly in muQ.
 * The quoted isospin-channel ratios are represented by their midpoints. The
 * sign-based channel assignment for non-nucleon baryons is an approximation.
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
 * NeutronStars-DDHRG-c0 <param_file> <outputfile>
 * ~~~
 * 
 * Where:
 * - <param_file> is the file with the input parameters
 * - <outputfile> is the file to write the results to
 */



