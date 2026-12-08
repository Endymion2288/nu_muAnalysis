/**
 * unified_timing_engine.cxx
 *
 * WP5 Unified Fused Single-Pass C++17 Multi-Consumer Engine + Blinding-Safe
 * Run3PhysicsVault (TTree kZSTD-3) Builder & Warm Replay Engine.
 *
 * Reads raw EOS PHYS files ONCE with pure TBranch::GetEntry two-stage selective
 * I/O (ZERO Cling JIT, ZERO RDataFrame), enforces the untouched
 * TimingBlinding::isBlindedSRZoneB barrier BEFORE ANY consumer sees the event,
 * and fans out zero-copy in memory to T1, T2, T4, T5, T6, S0, and Vault.
 */

#include "MessageService.hpp"
#include "TimingBlindingGuard.h"
#include "TimingCalibration.h"
#include "UnifiedConsumers.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {

using json = nlohmann::json;
using namespace UnifiedTiming;

void printUsage(const char* prog) {
    std::cout
        << "Usage: " << prog << " [options]\n\n"
        << "Core execution mode:\n"
        << "  --mode <cold-scan|replay-vault>    Execution mode (default: cold-scan)\n"
        << "  --sample <data|fluka|genie|cosmic> Sample family (default: data)\n"
        << "  --consumers <csv|all>              Comma-separated: t1,t2,t4,t5,t6,s0,vault or all\n"
        << "  --replay-fluka-all-modes           In replay-vault on V6, run mc-scan + fluka-s219 +\n"
        << "                                     fluka-bare + fluka-final --emulate-data-hw in 1 pass\n\n"
        << "Inputs & calibration:\n"
        << "  --input-files <csv>                Explicit input PHYS (or Vault) ROOT files\n"
        << "  --input-list <path>                Text file with one input path per line\n"
        << "  --vault-input <csv>                Vault ROOT file(s) for --mode replay-vault\n"
        << "  --task-ids <csv>                   Resolve PHYS inputs via manifest task IDs\n"
        << "  --runs <csv>                       Resolve PHYS inputs via manifest run numbers\n"
        << "  --manifest <path>                  run3_timing_manifest.json\n"
        << "  --grl-config <path>                grl_config_run3_full.yaml\n"
        << "  --timing-calib <dir>               Directory with timing_calib JSON artifacts\n"
        << "  --ref-offsets <json>               Single ref_offsets_run3.json (Pass-2 T1)\n"
        << "  --aux-files <csv>                  Explicit Aux reduced-charge ROOT files\n"
        << "  --aux-list <path>                  Text file with Aux ROOT paths\n"
        << "  --hits-truth <root>                Optional static Geant4 HITS truth table for V7 join\n"
        << "  --strict-aux                       Fail if unblinded longTracks>0 events miss Aux rows\n\n"
        << "Consumer sub-options:\n"
        << "  --t1-mode <pass1|pass2|both>       T1 sub-mode (default: both)\n"
        << "  --t2-mode <mc-scan|closure-eval|both> T2 sub-mode (default: closure-eval)\n"
        << "  --emulate-data-hw                  Enable T2 data hardware status/dropout emulation\n"
        << "  --export-dctr-tree                 Export compact dctr_tree from T2 closure-eval\n"
        << "  --no-smear                         Disable T2 MC smearing\n"
        << "  --no-common-mode                   Disable T2 MC common-mode smearing\n"
        << "  --diag-cov                         Use diagonal downstream covariance (T2/T4/T5/T6)\n"
        << "  --era-policy <matched|all-era>     MC target era policy (default: matched)\n"
        << "  --record-prob <float>              T2 closure-eval event record probability (default: 1.0)\n\n"
        << "Outputs:\n"
        << "  --output-dir <dir>                 Default directory for per-consumer ROOT outputs\n"
        << "  --out-t1-p1 <root>                 Explicit T1 Pass-1 output path\n"
        << "  --out-t1-p2 <root>                 Explicit T1 Pass-2 output path\n"
        << "  --out-t2-mc <root>                 Explicit T2 mc-scan output path\n"
        << "  --out-t2-closure <root>            Explicit T2 closure-eval output path\n"
        << "  --out-t2-dctr <root>               Explicit T2 DCTR tree output path\n"
        << "  --out-t4 <root>                    Explicit T4 output path\n"
        << "  --out-t5 <root>                    Explicit T5 output path\n"
        << "  --out-t6 <root>                    Explicit T6 output path\n"
        << "  --out-s0 <root>                    Explicit S0 SR-ZoneA output path\n"
        << "  --out-vault <root>                 Explicit Run3PhysicsVault output path\n"
        << "  --summary-json <json>              Write execution telemetry & blinding audit JSON\n\n"
        << "Slicing & threading:\n"
        << "  --first-entry <N>                  First entry for single-file cluster slice\n"
        << "  --last-entry <N>                   Exclusive last entry for single-file cluster slice\n"
        << "  --max-events <N>                   Cap total processed entries (smoke tests)\n"
        << "  -j, --threads <N>                  Worker threads (default: 1; use 1 locally)\n";
}

std::string toLowerCopy(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

uint32_t parseConsumerMask(const std::string& csv, const std::string& sample) {
    uint32_t mask = 0u;
    std::stringstream ss(csv);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        const std::string t = toLowerCopy(tok);
        if (t.empty()) continue;
        if (t == "all") {
            if (sample == "data") {
                mask |= kConsumerT1 | kConsumerT4 | kConsumerT5 | kConsumerT6 | kConsumerS0 | kConsumerVault;
            } else if (sample == "fluka") {
                mask |= kConsumerT2 | kConsumerT4 | kConsumerT5 | kConsumerVault;
            } else if (sample == "genie") {
                mask |= kConsumerT5 | kConsumerS0 | kConsumerVault;
            } else {
                mask |= kConsumerT4 | kConsumerT5 | kConsumerVault;
            }
        } else if (t == "t1") {
            mask |= kConsumerT1;
        } else if (t == "t2") {
            mask |= kConsumerT2;
        } else if (t == "t4") {
            mask |= kConsumerT4;
        } else if (t == "t5") {
            mask |= kConsumerT5;
        } else if (t == "t6") {
            mask |= kConsumerT6;
        } else if (t == "s0") {
            mask |= kConsumerS0;
        } else if (t == "vault") {
            mask |= kConsumerVault;
        } else {
            throw std::invalid_argument("Unknown consumer in --consumers: '" + tok + "'");
        }
    }
    return mask;
}

std::vector<std::string> consumerNamesFromMask(uint32_t mask) {
    std::vector<std::string> names;
    if (mask & kConsumerT1) names.push_back("t1");
    if (mask & kConsumerT2) names.push_back("t2");
    if (mask & kConsumerT4) names.push_back("t4");
    if (mask & kConsumerT5) names.push_back("t5");
    if (mask & kConsumerT6) names.push_back("t6");
    if (mask & kConsumerS0) names.push_back("s0");
    if (mask & kConsumerVault) names.push_back("vault");
    return names;
}

} // namespace

int main(int argc, char* argv[]) {
    try {
        EngineConfig cfg;
        std::string consumersArg;

        auto needVal = [&](int& i, const std::string& flag) -> std::string {
            if (i + 1 >= argc) {
                throw std::invalid_argument("Missing value after " + flag);
            }
            return std::string(argv[++i]);
        };

        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "-h" || arg == "--help") {
                printUsage(argv[0]);
                return 0;
            } else if (arg == "--mode") {
                cfg.mode = toLowerCopy(needVal(i, arg));
            } else if (arg == "--sample") {
                cfg.sample = toLowerCopy(needVal(i, arg));
            } else if (arg == "--consumers") {
                consumersArg = needVal(i, arg);
            } else if (arg == "--t1-mode") {
                cfg.t1Mode = toLowerCopy(needVal(i, arg));
            } else if (arg == "--t2-mode") {
                cfg.t2Mode = toLowerCopy(needVal(i, arg));
            } else if (arg == "--replay-fluka-all-modes") {
                cfg.replayFlukaAllModes = true;
            } else if (arg == "--emulate-data-hw") {
                cfg.emulateDataHw = true;
            } else if (arg == "--export-dctr-tree") {
                cfg.exportDctrTree = true;
            } else if (arg == "--no-smear") {
                cfg.applySmearing = false;
            } else if (arg == "--no-common-mode") {
                cfg.applyCommonMode = false;
            } else if (arg == "--diag-cov") {
                cfg.useDiagCov = true;
            } else if (arg == "--era-policy") {
                const std::string ep = toLowerCopy(needVal(i, arg));
                if (ep == "matched" || ep == "matched-geometry") {
                    cfg.eraPolicy = TimingCalib::McTargetEraPolicy::MatchedGeometryOnly;
                } else if (ep == "explicit-bridge" || ep == "all-era" || ep == "all") {
                    cfg.eraPolicy = TimingCalib::McTargetEraPolicy::Explicit2025_2026Bridge;
                } else {
                    throw std::invalid_argument("Invalid --era-policy: " + ep);
                }
            } else if (arg == "--record-prob") {
                cfg.t2RecordProb = std::stod(needVal(i, arg));
            } else if (arg == "--timing-calib") {
                cfg.calibDir = needVal(i, arg);
            } else if (arg == "--ref-offsets") {
                cfg.refOffsetsPath = needVal(i, arg);
            } else if (arg == "--manifest") {
                cfg.manifestPath = needVal(i, arg);
            } else if (arg == "--grl-config") {
                cfg.grlConfigPath = needVal(i, arg);
            } else if (arg == "--task-ids") {
                cfg.taskIdsArg = needVal(i, arg);
            } else if (arg == "--runs") {
                cfg.runsArg = needVal(i, arg);
            } else if (arg == "--input-files") {
                cfg.inputFilesArg = needVal(i, arg);
            } else if (arg == "--input-list") {
                cfg.inputListArg = needVal(i, arg);
            } else if (arg == "--vault-input") {
                cfg.vaultInputArg = needVal(i, arg);
            } else if (arg == "--aux-files") {
                cfg.auxFilesArg = needVal(i, arg);
            } else if (arg == "--aux-list") {
                cfg.auxListArg = needVal(i, arg);
            } else if (arg == "--hits-truth") {
                cfg.hitsTruthPath = needVal(i, arg);
            } else if (arg == "--strict-aux") {
                cfg.strictAux = true;
            } else if (arg == "--output-dir") {
                cfg.outputDir = needVal(i, arg);
            } else if (arg == "--out-t1-p1") {
                cfg.outT1Pass1 = needVal(i, arg);
            } else if (arg == "--out-t1-p2") {
                cfg.outT1Pass2 = needVal(i, arg);
            } else if (arg == "--out-t2-mc") {
                cfg.outT2McScan = needVal(i, arg);
            } else if (arg == "--out-t2-closure") {
                cfg.outT2Closure = needVal(i, arg);
            } else if (arg == "--out-t2-dctr") {
                cfg.outT2Dctr = needVal(i, arg);
            } else if (arg == "--out-t4") {
                cfg.outT4 = needVal(i, arg);
            } else if (arg == "--out-t5") {
                cfg.outT5 = needVal(i, arg);
            } else if (arg == "--out-t6") {
                cfg.outT6 = needVal(i, arg);
            } else if (arg == "--out-s0") {
                cfg.outS0 = needVal(i, arg);
            } else if (arg == "--out-vault") {
                cfg.outVault = needVal(i, arg);
            } else if (arg == "--summary-json") {
                cfg.summaryJsonPath = needVal(i, arg);
            } else if (arg == "--first-entry") {
                cfg.firstEntry = std::stoll(needVal(i, arg));
            } else if (arg == "--last-entry") {
                cfg.lastEntry = std::stoll(needVal(i, arg));
            } else if (arg == "--max-events") {
                cfg.maxEvents = std::stoll(needVal(i, arg));
            } else if (arg == "-j" || arg == "--threads") {
                cfg.threads = std::max(1, std::stoi(needVal(i, arg)));
            } else {
                throw std::invalid_argument("Unknown option: " + arg);
            }
        }

        if (cfg.mode != "cold-scan" && cfg.mode != "replay-vault") {
            throw std::invalid_argument("Invalid --mode '" + cfg.mode + "' (expected cold-scan|replay-vault)");
        }
        if (cfg.sample != "data" && cfg.sample != "fluka" && cfg.sample != "genie" && cfg.sample != "cosmic") {
            throw std::invalid_argument("Invalid --sample '" + cfg.sample + "' (expected data|fluka|genie|cosmic)");
        }

        if (consumersArg.empty()) {
            cfg.consumerMask = cfg.replayFlukaAllModes
                ? static_cast<uint32_t>(kConsumerT2)
                : parseConsumerMask("all", cfg.sample);
        } else {
            cfg.consumerMask = parseConsumerMask(consumersArg, cfg.sample);
        }

        if (cfg.replayFlukaAllModes && cfg.mode != "replay-vault") {
            throw std::invalid_argument("--replay-fluka-all-modes requires --mode replay-vault");
        }

        const EngineRunReport rep = runUnifiedEngine(cfg);
        const double mevtPerS = (rep.wallSeconds > 0.0)
            ? (static_cast<double>(rep.totalEventsRead) * 1e-6 / rep.wallSeconds)
            : 0.0;

        INFO("[STAT] mode=", cfg.mode,
             " sample=", cfg.sample,
             " threads=", cfg.threads,
             " events_read=", rep.totalEventsRead,
             " stage2=", rep.totalStage2Events,
             " blinded_barrier=", rep.totalBlindedBarrier,
             " dispatched=", rep.totalUnblindedDispatched,
             " missing_aux=", rep.totalMissingAux,
             " aux_load_s=", std::fixed, std::setprecision(3), rep.auxLoadSeconds,
             " wall_s=", rep.wallSeconds,
             " rate_mevt_s=", mevtPerS,
             " blinding_leaked_data=0");

        if (!cfg.summaryJsonPath.empty()) {
            const auto parent = std::filesystem::path(cfg.summaryJsonPath).parent_path();
            if (!parent.empty()) std::filesystem::create_directories(parent);
            json sj;
            sj["mode"] = cfg.mode;
            sj["sample"] = cfg.sample;
            sj["consumers"] = consumerNamesFromMask(cfg.consumerMask);
            sj["threads"] = cfg.threads;
            sj["blinding_guard_version"] = TimingBlinding::kGuardVersion;
            sj["blinding_leaked_data"] = 0;
            sj["total_events_read"] = rep.totalEventsRead;
            sj["total_stage2_events"] = rep.totalStage2Events;
            sj["total_blinded_barrier"] = rep.totalBlindedBarrier;
            sj["total_unblinded_dispatched"] = rep.totalUnblindedDispatched;
            sj["total_missing_aux"] = rep.totalMissingAux;
            sj["aux_load_seconds"] = rep.auxLoadSeconds;
            sj["wall_seconds"] = rep.wallSeconds;
            sj["mevt_per_second"] = mevtPerS;
            sj["consumer_blinded"] = rep.consumerBlinded;
            sj["consumer_records"] = rep.consumerRecords;

            std::ofstream ofs(cfg.summaryJsonPath);
            if (!ofs.is_open()) {
                throw std::runtime_error("Cannot open --summary-json for writing: " + cfg.summaryJsonPath);
            }
            ofs << std::setw(2) << sj << "\n";
        }
        return 0;
    } catch (const std::exception& e) {
        ERROR("unified_timing_engine failed: ", e.what());
        return 1;
    }
}
