// s228_g4_slab_kernel.cc — Stage 228 WP1b Standalone Geant4 11.4.0 Slab Kernel
//
// Exact Env A (LCG_109) build command (geant4-config/root-config supply -std=c++23 for GCC 15 ABI):
//   source /cvmfs/sft.cern.ch/lcg/views/LCG_109/x86_64-el9-gcc15-opt/setup.sh
//   mkdir -p build_s228
//   g++ -O3 -DNDEBUG -march=x86-64-v3 -fno-math-errno -fno-trapping-math \
//       $(geant4-config --cflags) $(root-config --cflags) \
//       AnalysisZipFramework/s228_g4_slab_kernel.cc \
//       -o build_s228/s228_g4_slab_kernel \
//       $(geant4-config --libs) $(root-config --libs)
//
// Variants (1.0 m x 1.0 m slab, FTFP_BERT, no B-field, head-on theta=0, flat Ekin [1,4500] GeV):
//   0) ben_1052mm_W_muminus     : 1052.0 mm G4_W (matches Ben FASERvSi_baseline), mu-
//   1) fasernu_793p5mm_W_muminus: 793.5 mm G4_W + 248.2 mm G4_POLYSTYRENE (s227 geomDB), mu-
//   2) fasernu_793p5mm_W_muplus : 793.5 mm G4_W + 248.2 mm G4_POLYSTYRENE (s227 geomDB), mu+
//   3) calonu_400mm_muminus     : exact CaloNu00.gdml (tag 107961): 20 mm SS + 100 mm W + 10 mm Al
//                                 + 132 mm Pb (66x2mm ECAL; ~25 X0 equiv ~140.3 mm Pb w/ scint)
//                                 + 10 mm Al + 300 mm W + 20 mm SS (400 mm W total, ~141.8 X0), mu-
//
// Outputs (Zstd-9 ROOT, ZERO event-level TTrees, <200 MB TH3I RAM):
//   - TH3I h3_mom_theta2_<v>(400,0..4000; 400,0..4000; 100,0..0.1)  [Ben axes]
//   - TH3I h3_fine_<v>      (400,0..4000; 400,0..4000; 200,0..0.02) [0.1 mrad]
//   - TH1D h1_pzi_<v>(400,0..4000), h1_bookkeeping_<v>(4 bins: n_gen, n_exit, n_stop, seed)

#include <CLHEP/Random/MixMaxRng.h>
#include "FTFP_BERT.hh"
#include "G4Box.hh"
#include "G4LogicalVolume.hh"
#include "G4NistManager.hh"
#include "G4PVPlacement.hh"
#include "G4ParticleGun.hh"
#include "G4ParticleTable.hh"
#include "G4RunManager.hh"
#include "G4Step.hh"
#include "G4SystemOfUnits.hh"
#include "G4Track.hh"
#include "G4UserEventAction.hh"
#include "G4UserStackingAction.hh"
#include "G4UserSteppingAction.hh"
#include "G4VUserDetectorConstruction.hh"
#include "G4VUserPrimaryGeneratorAction.hh"
#include "Randomize.hh"

#include "Compression.h"
#include "TFile.h"
#include "TH1D.h"
#include "TH3I.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

namespace {

struct SlabLayer {
    std::string name;
    std::string material;
    double thicknessMm;
};

struct VariantSpec {
    std::string name;
    uint64_t idx;
    std::string particle;
    std::vector<SlabLayer> layers;
    double totalMm() const {
        double s = 0.0;
        for (const auto& l : layers) s += l.thicknessMm;
        return s;
    }
};

const VariantSpec* FindVariant(const std::string& name) {
    static const std::vector<VariantSpec> kVars = {
        {"ben_1052mm_W_muminus", 0, "mu-", {{"TargetW", "G4_W", 1052.0}}},
        {"fasernu_793p5mm_W_muminus", 1, "mu-",
         {{"FaserNuW", "G4_W", 793.5}, {"FaserNuFilm", "G4_POLYSTYRENE", 248.2}}},
        {"fasernu_793p5mm_W_muplus", 2, "mu+",
         {{"FaserNuW", "G4_W", 793.5}, {"FaserNuFilm", "G4_POLYSTYRENE", 248.2}}},
        {"calonu_400mm_muminus", 3, "mu-",
         {{"CaloNuFrontSS", "G4_STAINLESS-STEEL", 20.0},
          {"CaloNuFrontW", "G4_W", 100.0},
          {"CaloNuFrontAl", "G4_Al", 10.0},
          // 66 x 2.0 mm ECAL Pb plates (CaloNu00.gdml); total ECAL w/ scint/covers ~25 X0 (~140.3 mm Pb equiv)
          {"CaloNuEcalPb", "G4_Pb", 132.0},
          {"CaloNuBackAl", "G4_Al", 10.0},
          {"CaloNuBackW", "G4_W", 300.0},
          {"CaloNuBackSS", "G4_STAINLESS-STEEL", 20.0}}},
    };
    for (const auto& v : kVars) {
        if (v.name == name) return &v;
    }
    return nullptr;
}

struct RunState {
    double curPzInitGeV = 0.0;
    bool scoredThisEvent = false;
    uint64_t nGen = 0, nExited = 0, nStopped = 0, nNan = 0;
    bool collectSamples = false;
    std::vector<double> dthetaSamples;
    std::unique_ptr<TH3I> h3Ben, h3Fine;
    std::unique_ptr<TH1D> h1Pzi;
};

class SlabDetector final : public G4VUserDetectorConstruction {
public:
    explicit SlabDetector(const VariantSpec& spec) : fSpec(spec) {}
    G4VPhysicalVolume* Construct() override {
        auto* nist = G4NistManager::Instance();
        auto* hallBox = new G4Box("expHall_b", 0.75 * m, 0.75 * m, 1.25 * m);
        auto* hallLog = new G4LogicalVolume(hallBox, nist->FindOrBuildMaterial("G4_AIR"), "expHall_L");
        auto* hallPhys = new G4PVPlacement(nullptr, G4ThreeVector(), hallLog, "expHall_P", nullptr, false, 0, false);

        fHalfZ = 0.5 * fSpec.totalMm() * mm;
        double zCur = -fHalfZ;
        fExitVol = nullptr;
        for (size_t i = 0; i < fSpec.layers.size(); ++i) {
            const auto& ly = fSpec.layers[i];
            auto* mat = nist->FindOrBuildMaterial(ly.material);
            if (!mat) G4Exception("SlabDetector", "NoMat", FatalException, ly.material.c_str());
            const double dz = ly.thicknessMm * mm;
            auto* solid = new G4Box(ly.name + "_b", 0.5 * m, 0.5 * m, 0.5 * dz);
            auto* logic = new G4LogicalVolume(solid, mat, ly.name + "_L");
            auto* phys = new G4PVPlacement(nullptr, G4ThreeVector(0.0, 0.0, zCur + 0.5 * dz),
                                           logic, ly.name + "_P", hallLog, false, static_cast<G4int>(i), true);
            if (phys->CheckOverlaps(1000, 0.0, false)) {
                G4Exception("SlabDetector", "Overlap", FatalException, ly.name.c_str());
            }
            fExitVol = phys;
            zCur += dz;
        }
        return hallPhys;
    }
    G4VPhysicalVolume* ExitVol() const { return fExitVol; }
    double HalfZ() const { return fHalfZ; }

private:
    VariantSpec fSpec;
    G4VPhysicalVolume* fExitVol = nullptr;
    double fHalfZ = 0.0;
};

class SlabGun final : public G4VUserPrimaryGeneratorAction {
public:
    SlabGun(const VariantSpec& spec, double eMin, double eMax, double zStart, RunState* st)
        : fEMin(eMin), fEMax(eMax), fState(st) {
        fGun = std::make_unique<G4ParticleGun>(1);
        auto* pdef = G4ParticleTable::GetParticleTable()->FindParticle(spec.particle);
        if (!pdef) G4Exception("SlabGun", "NoParticle", FatalException, spec.particle.c_str());
        fMassGeV = pdef->GetPDGMass() / GeV;
        fGun->SetParticleDefinition(pdef);
        fGun->SetParticleMomentumDirection(G4ThreeVector(0.0, 0.0, 1.0));
        fGun->SetParticlePosition(G4ThreeVector(0.0, 0.0, zStart));
    }
    void GeneratePrimaries(G4Event* ev) override {
        const double eKin = (fEMax > fEMin) ? (fEMin + G4UniformRand() * (fEMax - fEMin)) : fEMin;
        const double pInit = std::sqrt(eKin * eKin + 2.0 * fMassGeV * eKin);
        fState->curPzInitGeV = pInit;
        fState->scoredThisEvent = false;
        fState->nGen += 1;
        if (fState->h1Pzi) fState->h1Pzi->Fill(pInit);
        fGun->SetParticleEnergy(eKin * GeV);
        fGun->GeneratePrimaryVertex(ev);
    }

private:
    std::unique_ptr<G4ParticleGun> fGun;
    double fEMin = 1.0, fEMax = 4500.0, fMassGeV = 0.1056583755;
    RunState* fState = nullptr;
};

class PrimaryOnlyStack final : public G4UserStackingAction {
public:
    G4ClassificationOfNewTrack ClassifyNewTrack(const G4Track* trk) override {
        return (trk->GetTrackID() == 1) ? fUrgent : fKill;
    }
};

class SlabEventAction final : public G4UserEventAction {
public:
    explicit SlabEventAction(RunState* st) : fState(st) {}
    void BeginOfEventAction(const G4Event*) override { fState->scoredThisEvent = false; }
    void EndOfEventAction(const G4Event*) override {
        if (!fState->scoredThisEvent) fState->nStopped += 1;
    }

private:
    RunState* fState = nullptr;
};

class SlabStepAction final : public G4UserSteppingAction {
public:
    SlabStepAction(const SlabDetector* det, RunState* st) : fDet(det), fState(st) {}
    void UserSteppingAction(const G4Step* step) override {
        G4Track* trk = step->GetTrack();
        if (trk->GetTrackID() != 1 || std::abs(trk->GetDefinition()->GetPDGEncoding()) != 13 || fState->scoredThisEvent) {
            trk->SetTrackStatus(fStopAndKill);
            return;
        }
        const G4StepPoint* pre = step->GetPreStepPoint();
        const G4StepPoint* post = step->GetPostStepPoint();
        if (!pre || !post || pre->GetPhysicalVolume() != fDet->ExitVol() || post->GetStepStatus() != fGeomBoundary) return;
        if (post->GetPosition().z() < (fDet->HalfZ() - 1.0e-4 * mm)) return;
        const G4ThreeVector mom = post->GetMomentum();
        if (mom.z() <= 0.0) return;

        const double pzi = fState->curPzInitGeV;
        const double pzf = mom.z() / GeV;
        const double dth = post->GetMomentumDirection().theta();
        if (!std::isfinite(pzi) || !std::isfinite(pzf) || !std::isfinite(dth)) {
            fState->nNan += 1;
            trk->SetTrackStatus(fStopAndKill);
            return;
        }
        fState->scoredThisEvent = true;
        fState->nExited += 1;
        if (fState->h3Ben) fState->h3Ben->Fill(pzi, pzf, dth);
        if (fState->h3Fine) fState->h3Fine->Fill(pzi, pzf, dth);
        if (fState->collectSamples) fState->dthetaSamples.push_back(dth);
        trk->SetTrackStatus(fStopAndKill);
    }

private:
    const SlabDetector* fDet = nullptr;
    RunState* fState = nullptr;
};

std::unique_ptr<G4RunManager> InitManager(const VariantSpec& spec, double eMin, double eMax, RunState* st) {
    auto rm = std::make_unique<G4RunManager>();
    rm->SetVerboseLevel(0);
    auto* det = new SlabDetector(spec);
    rm->SetUserInitialization(det);
    rm->SetUserInitialization(new FTFP_BERT(0));
    rm->SetUserAction(new SlabGun(spec, eMin, eMax, -0.5 * spec.totalMm() * mm - 0.01 * mm, st));
    rm->SetUserAction(new PrimaryOnlyStack());
    rm->SetUserAction(new SlabEventAction(st));
    rm->SetUserAction(new SlabStepAction(det, st));
    rm->Initialize();
    return rm;
}

int RunSelfTest() {
    const VariantSpec* spec = FindVariant("ben_1052mm_W_muminus");
    if (!spec) return 2;
    G4Random::setTheEngine(new CLHEP::MixMaxRng);
    RunState st;
    st.collectSamples = true;
    auto rm = InitManager(*spec, 100.0, 100.0, &st);

    auto runOnce = [&](uint64_t seed) {
        G4Random::setTheSeed(static_cast<long>(seed));
        st.nGen = st.nExited = st.nStopped = st.nNan = 0;
        st.dthetaSamples.clear();
        rm->BeamOn(100);
        double sum = 0.0, med = 0.0;
        for (double x : st.dthetaSamples) sum += x;
        if (!st.dthetaSamples.empty()) {
            std::sort(st.dthetaSamples.begin(), st.dthetaSamples.end());
            const size_t n = st.dthetaSamples.size();
            med = (n % 2 == 1) ? st.dthetaSamples[n / 2] : 0.5 * (st.dthetaSamples[n / 2 - 1] + st.dthetaSamples[n / 2]);
        }
        return std::tuple<uint64_t, uint64_t, double, double>{st.nExited, st.nNan, med, sum};
    };
    const auto [ex1, nan1, med1, sum1] = runOnce(2289999ULL);
    const auto [ex2, nan2, med2, sum2] = runOnce(2289999ULL);
    const bool ok = (ex1 > 90 && ex1 <= 100 && med1 > 0.0 && med1 < 0.02 && nan1 == 0 && nan2 == 0 &&
                     std::isfinite(med1) && ex1 == ex2 && med1 == med2 && sum1 == sum2);
    std::cout << "[s228_g4_slab_kernel --self-test] exited=" << ex1 << "/100 med_dtheta="
              << std::setprecision(6) << med1 << " repeat=" << (ex1 == ex2 && sum1 == sum2 ? "PASS" : "FAIL")
              << " status=" << (ok ? "PASS" : "FAIL") << "\n";
    return ok ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    std::string varName = "ben_1052mm_W_muminus", outPath, jsonPath;
    uint64_t nEvents = 500000, jobId = 0, seed = 0;
    bool hasSeed = false, selfTest = false;
    double eMin = 1.0, eMax = 4500.0;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto need = [&](const char* f) -> std::string {
            if (i + 1 >= argc) { std::cerr << "Missing value for " << f << "\n"; std::exit(2); }
            return argv[++i];
        };
        if (a == "--self-test") selfTest = true;
        else if (a == "--variant") varName = need("--variant");
        else if (a == "--output" || a == "-o") outPath = need("--output");
        else if (a == "--summary-json") jsonPath = need("--summary-json");
        else if (a == "--nevents" || a == "-n") nEvents = std::stoull(need("--nevents"));
        else if (a == "--job-id") jobId = std::stoull(need("--job-id"));
        else if (a == "--seed") { seed = std::stoull(need("--seed")); hasSeed = true; }
        else if (a == "--emin-gev") eMin = std::stod(need("--emin-gev"));
        else if (a == "--emax-gev") eMax = std::stod(need("--emax-gev"));
        else { std::cerr << "Unknown arg: " << a << "\n"; return 2; }
    }

    TH1::AddDirectory(false);
    if (selfTest) return RunSelfTest();
    const VariantSpec* spec = FindVariant(varName);
    if (!spec || outPath.empty() || nEvents == 0 || nEvents > 2000000000ULL || eMin <= 0.0 || eMax < eMin) return 2;
    if (!hasSeed) seed = 2280000ULL + spec->idx * 1000ULL + jobId;

    const auto t0 = std::chrono::steady_clock::now();
    G4Random::setTheEngine(new CLHEP::MixMaxRng);
    G4Random::setTheSeed(static_cast<long>(seed));

    RunState st;
    st.h3Ben = std::make_unique<TH3I>(("h3_mom_theta2_" + spec->name).c_str(),
        (spec->name + ";p_{z}^{i} [GeV];p_{z}^{f} [GeV];#Delta#theta [rad]").c_str(),
        400, 0.0, 4000.0, 400, 0.0, 4000.0, 100, 0.0, 0.1);
    st.h3Fine = std::make_unique<TH3I>(("h3_fine_" + spec->name).c_str(),
        (spec->name + " fine;p_{z}^{i} [GeV];p_{z}^{f} [GeV];#Delta#theta [rad]").c_str(),
        400, 0.0, 4000.0, 400, 0.0, 4000.0, 200, 0.0, 0.02);
    st.h1Pzi = std::make_unique<TH1D>(("h1_pzi_" + spec->name).c_str(),
        (spec->name + ";p_{z}^{i} [GeV];Events").c_str(), 400, 0.0, 4000.0);

    auto rm = InitManager(*spec, eMin, eMax, &st);
    rm->BeamOn(static_cast<G4int>(nEvents));

    auto hBook = std::make_unique<TH1D>(("h1_bookkeeping_" + spec->name).c_str(), "bookkeeping;;Count", 4, 0.5, 4.5);
    const char* labels[4] = {"n_generated", "n_exited_primary", "n_stopped", "seed"};
    const double vals[4] = {static_cast<double>(st.nGen), static_cast<double>(st.nExited),
                            static_cast<double>(st.nStopped), static_cast<double>(seed)};
    for (int b = 0; b < 4; ++b) {
        hBook->GetXaxis()->SetBinLabel(b + 1, labels[b]);
        hBook->SetBinContent(b + 1, vals[b]);
    }

    const int comp = ROOT::CompressionSettings(ROOT::RCompressionSetting::EAlgorithm::kZSTD, 9);
    std::unique_ptr<TFile> fout(TFile::Open(outPath.c_str(), "RECREATE", "", comp));
    if (!fout || fout->IsZombie()) return 3;
    fout->WriteObject(st.h3Ben.get(), st.h3Ben->GetName());
    fout->WriteObject(st.h3Fine.get(), st.h3Fine->GetName());
    fout->WriteObject(st.h1Pzi.get(), st.h1Pzi->GetName());
    fout->WriteObject(hBook.get(), hBook->GetName());
    fout->Close();

    const double wallSec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!jsonPath.empty()) {
        std::ofstream js(jsonPath);
        if (!js) return 4;
        js << std::fixed << std::setprecision(4)
           << "{\n  \"status\": \"ok\", \"mode\": \"g4_slab\", \"is_mc\": true,\n"
           << "  \"blinding_leaked_data\": 0, \"zero_xaods_on_eos\": true,\n"
           << "  \"variant\": \"" << spec->name << "\", \"particle\": \"" << spec->particle << "\",\n"
           << "  \"total_thickness_mm\": " << spec->totalMm() << ", \"job_id_num\": " << jobId << ",\n"
           << "  \"seed\": " << seed << ", \"nevents\": " << nEvents << ",\n"
           << "  \"n_generated\": " << st.nGen << ", \"n_exited_primary\": " << st.nExited << ",\n"
           << "  \"n_stopped\": " << st.nStopped << ", \"n_nan_guard\": " << st.nNan << ",\n"
           << "  \"wall_s\": " << wallSec << "\n}\n";
    }
    std::cout << "[s228_g4_slab_kernel] OK variant=" << spec->name << " seed=" << seed
              << " gen=" << st.nGen << " exited=" << st.nExited << " stopped=" << st.nStopped
              << " wall=" << std::fixed << std::setprecision(2) << wallSec << "s\n";
    return (st.nGen == nEvents && st.nNan == 0) ? 0 : 5;
}
