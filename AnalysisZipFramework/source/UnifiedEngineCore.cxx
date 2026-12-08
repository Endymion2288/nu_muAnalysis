#include "UnifiedConsumers.h"

#include "ConfigUtils.h"
#include "GRLUtils.h"
#include "MessageService.hpp"

#include <TDirectory.h>
#include <TFile.h>
#include <TH1.h>
#include <TKey.h>
#include <TROOT.h>
#include <TTree.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <glob.h>
#include <mutex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <thread>

namespace UnifiedTiming {

namespace {

using json = nlohmann::json;
using TimingCalib::DownstreamMode;
using TimingCalib::TimingCalibrator;
using TimingCalib::TimingChannel;
using TimingCalib::kNumChannels;

std::vector<std::string> splitCommaList(const std::string& s) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(item);
    }
    return out;
}

std::vector<std::string> readListFile(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        throw std::runtime_error("Cannot open list file: " + path);
    }
    std::vector<std::string> out;
    std::string line;
    while (std::getline(ifs, line)) {
        const auto pos = line.find_first_not_of(" \t\r\n");
        if (pos == std::string::npos || line[pos] == '#') continue;
        const auto end = line.find_last_not_of(" \t\r\n");
        out.push_back(line.substr(pos, end - pos + 1));
    }
    return out;
}

std::vector<std::string> expandLocalGlob(const std::string& pattern) {
    glob_t gbuf{};
    std::vector<std::string> out;
    if (::glob(pattern.c_str(), GLOB_TILDE, nullptr, &gbuf) == 0) {
        out.reserve(gbuf.gl_pathc);
        for (size_t i = 0; i < gbuf.gl_pathc; ++i) {
            out.emplace_back(gbuf.gl_pathv[i]);
        }
    }
    ::globfree(&gbuf);
    std::sort(out.begin(), out.end());
    return out;
}

struct ManifestRunMeta {
    std::unordered_set<int> brokenPsP0013Runs;
    std::unordered_set<int> deadVetoNuHvRuns = {20667, 20668, 20675, 20677};
    std::unordered_set<int> vetoGmActiveRuns;
    std::unordered_map<int, std::string> runWaveformGlobs;
    json manifestJson;
    bool loaded{false};
};

ManifestRunMeta loadManifestMeta(const std::string& manifestPath) {
    ManifestRunMeta m;
    if (manifestPath.empty() || !std::filesystem::exists(manifestPath)) return m;
    std::ifstream ifs(manifestPath);
    if (!ifs.is_open()) {
        throw std::runtime_error("Cannot open manifest: " + manifestPath);
    }
    m.manifestJson = json::parse(ifs);
    m.loaded = true;
    if (m.manifestJson.contains("runs")) {
        for (auto it = m.manifestJson.at("runs").begin(); it != m.manifestJson.at("runs").end(); ++it) {
            const int r = std::stoi(it.key());
            const auto& meta = it.value();
            if (meta.value("broken_ps_p0013", false)) m.brokenPsP0013Runs.insert(r);
            if (meta.value("dead_vetonu_hv", false)) m.deadVetoNuHvRuns.insert(r);
            if (meta.value("vetogm_active", false)) m.vetoGmActiveRuns.insert(r);
            const std::string wg = meta.value("waveform_glob", std::string(""));
            if (!wg.empty()) m.runWaveformGlobs[r] = wg;
        }
    }
    return m;
}

std::unordered_set<int> loadCalibratedDataRuns(const EngineConfig& cfg) {
    std::unordered_set<int> runs;
    std::string offsetsFile = cfg.refOffsetsPath;
    if (offsetsFile.empty() && !cfg.calibDir.empty()) {
        offsetsFile = (std::filesystem::path(cfg.calibDir) / "ref_offsets_run3.json").string();
    }
    if (!offsetsFile.empty() && std::filesystem::exists(offsetsFile)) {
        std::ifstream ifs(offsetsFile);
        if (ifs.is_open()) {
            const json rj = json::parse(ifs);
            if (rj.contains("runs")) {
                for (auto it = rj.at("runs").begin(); it != rj.at("runs").end(); ++it) {
                    runs.insert(std::stoi(it.key()));
                }
            }
        }
    }
    return runs;
}

void buildGenieTruthInfo(int32_t run,
                         float crossingAngle,
                         const PhysSchema& sig,
                         const Stage1cGenieTruth& tr,
                         GenieTruthInfo& g) {
    g = GenieTruthInfo{};
    g.crossingAngleUrad = (sig.hasCrossingAngle && std::isfinite(crossingAngle) && std::abs(crossingAngle) > 1.0f)
        ? static_cast<double>(crossingAngle)
        : defaultMcCrossingAngleUrad(run);
    if (!sig.hasTruth || !tr.pdg || tr.pdg->empty() ||
        !tr.decX || tr.decX->empty() || !tr.decY || tr.decY->empty() ||
        !tr.decZ || tr.decZ->empty() || !tr.pz || tr.pz->empty()) {
        return;
    }
    const auto& tpdg = *tr.pdg;
    const auto& tpx = *tr.px;
    const auto& tpy = *tr.py;
    const auto& tpz = *tr.pz;
    const auto& tm = *tr.m;
    const auto& tpxVtx = *tr.prodX;
    const auto& tpyVtx = *tr.prodY;
    const auto& tpzVtx = *tr.prodZ;
    const auto& tdx = *tr.decX;
    const auto& tdy = *tr.decY;
    const auto& tdz = *tr.decZ;

    const int pdg0 = tpdg[0];
    g.pdg = static_cast<int16_t>(pdg0);
    g.pxMeV = (!tpx.empty()) ? tpx[0] : kNaN;
    g.pyMeV = (!tpy.empty()) ? tpy[0] : kNaN;
    g.pzMeV = tpz[0];
    g.massMeV = (!tm.empty()) ? tm[0] : 0.0;
    g.xMm = tdx[0];
    g.yMm = tdy[0];
    g.zMm = tdz[0];
    g.rMm = std::hypot(g.xMm, g.yMm);
    g.truthEGeV = std::sqrt(g.pxMeV * g.pxMeV + g.pyMeV * g.pyMeV + g.pzMeV * g.pzMeV + g.massMeV * g.massMeV) * 1e-3;

    bool isCC = false;
    for (int p : tpdg) {
        const int ap = std::abs(p);
        if (ap == 11 || ap == 13 || ap == 15) { isCC = true; break; }
    }
    g.vetoCaloNuPmt = isGenieCaloNuRun(run) && inCaloNuPMTExact(g.zMm);
    const bool inBox = inFaserNuBoxExact(g.xMm, g.yMm, g.zMm);
    const bool inLead = inLeadBlockExact(g.xMm, g.yMm, g.zMm);
    g.inLeadBlock = inLead;
    const double pzGeV = g.pzMeV * 1e-3;
    const int ap0 = std::abs(pdg0);

    if (isCC && ap0 == 14 && (inBox || inLead) && g.rMm < 100.0 && pzGeV > 100.0) {
        g.genieClass = 1;
    } else if (isCC && ap0 == 14) {
        g.genieClass = 2;
    } else if (isCC && ap0 == 12) {
        g.genieClass = 3;
    } else if (isCC && ap0 == 16) {
        g.genieClass = 4;
    } else {
        g.genieClass = 5;
    }

    const int targetLepPdg = (pdg0 > 0) ? (pdg0 - 1) : (pdg0 + 1);
    int candIdx = -1;
    int nCand = 0;
    for (size_t i = 0; i < tpdg.size(); ++i) {
        if (tpdg[i] != targetLepPdg) continue;
        if (i < tpxVtx.size() && i < tpyVtx.size() && i < tpzVtx.size() &&
            std::abs(tpxVtx[i] - g.xMm) <= 1e-4 &&
            std::abs(tpyVtx[i] - g.yMm) <= 1e-4 &&
            std::abs(tpzVtx[i] - g.zMm) <= 1e-4) {
            candIdx = static_cast<int>(i);
            ++nCand;
        }
    }
    if (nCand == 1 && candIdx >= 0) {
        g.primaryValid = true;
        g.primaryLepPdg = static_cast<int16_t>(tpdg[static_cast<size_t>(candIdx)]);
        const double lpx = tpx[static_cast<size_t>(candIdx)];
        const double lpy = tpy[static_cast<size_t>(candIdx)];
        const double lpz = tpz[static_cast<size_t>(candIdx)];
        const double lm = (static_cast<size_t>(candIdx) < tm.size()) ? tm[static_cast<size_t>(candIdx)] : 105.658;
        const double le = std::sqrt(lpx * lpx + lpy * lpy + lpz * lpz + lm * lm) * 1e-3;
        g.truthPzMuGeV = lpz * 1e-3;
        g.truthYInel = 1.0 - le / std::max(g.truthEGeV, 1e-6);
    }

    if (g.genieClass == 1 && std::isfinite(g.truthEGeV) && g.truthEGeV > 0.0) {
        const double qLep = (pdg0 > 0) ? -1.0 : +1.0;
        const double qOverE = qLep / g.truthEGeV;
        const double yM12 = computeRapidityLOS(g.xMm, g.yMm, g.crossingAngleUrad, -kLosYShiftMm);
        const double yP12 = computeRapidityLOS(g.xMm, g.yMm, g.crossingAngleUrad, +kLosYShiftMm);
        g.bin30M12 = static_cast<int16_t>(computeBin30(yM12, qOverE));
        g.bin30P12 = static_cast<int16_t>(computeBin30(yP12, qOverE));
    }
}

void buildTrackSummary(const Stage2TracksView& v, bool isGenie, bool needMultiTrk, TrackSummary& td) {
    td = TrackSummary{};
    td.x.fill(kNaN);
    td.y.fill(kNaN);
    if (!v.pz0 || v.pz0->empty()) return;

    const auto& pz0 = *v.pz0;
    const int n = static_cast<int>(pz0.size());
    td.nTracks = n;

    int i0 = 0;
    int i1 = -1;
    int i2 = -1;
    if (needMultiTrk && n >= 2) {
        std::vector<int> order(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) order[static_cast<size_t>(i)] = i;
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            return pz0[static_cast<size_t>(a)] > pz0[static_cast<size_t>(b)];
        });
        i0 = order[0];
        i1 = order[1];
        if (n >= 3) i2 = order[2];
    } else {
        for (int i = 1; i < n; ++i) {
            if (pz0[static_cast<size_t>(i)] > pz0[static_cast<size_t>(i0)]) i0 = i;
        }
    }
    td.leadIdx = i0;

    auto atD = [&](const std::vector<double>* vec, int idx, bool sanitize = false) -> double {
        if (!vec || idx < 0 || static_cast<size_t>(idx) >= vec->size()) return kNaN;
        const double val = (*vec)[static_cast<size_t>(idx)];
        return sanitize ? sanitizeSentinel(val) : val;
    };

    td.leadPz0GeV = atD(v.pz0, i0, isGenie) * 1e-3;
    td.leadP0GeV = atD(v.p0, i0, isGenie) * 1e-3;
    td.leadPx0GeV = atD(v.px0, i0, isGenie) * 1e-3;
    td.leadPy0GeV = atD(v.py0, i0, isGenie) * 1e-3;
    if (isGenie) {
        td.leadThetaMrad = (std::isfinite(td.leadPz0GeV) && std::isfinite(td.leadPx0GeV) && std::isfinite(td.leadPy0GeV))
            ? std::atan2(std::hypot(td.leadPx0GeV, td.leadPy0GeV), td.leadPz0GeV) * 1000.0 : kNaN;
    } else {
        const double px = atD(v.px0, i0, false);
        const double py = atD(v.py0, i0, false);
        const double pz = atD(v.pz0, i0, false);
        td.leadThetaMrad = std::atan2(std::hypot(px, py), pz) * 1000.0;
    }
    td.leadNLayers = v.nLayersAt(i0);
    td.leadNDoF = atD(v.ndof, i0, false);
    const double c2 = atD(v.chi2, i0, false);
    td.leadChi2NDF = (std::isfinite(c2) && td.leadNDoF > 0.0) ? (c2 / td.leadNDoF) : kNaN;
    td.leadRMax = atD(v.rmax, i0, false);

    for (int p = 0; p < 8; ++p) {
        if (v.trkX[p] && v.trkY[p] &&
            static_cast<size_t>(i0) < v.trkX[p]->size() &&
            static_cast<size_t>(i0) < v.trkY[p]->size()) {
            const double xx = (*v.trkX[p])[static_cast<size_t>(i0)];
            const double yy = (*v.trkY[p])[static_cast<size_t>(i0)];
            if (std::isfinite(xx) && std::isfinite(yy) && std::abs(xx) < 1000.0 && std::abs(yy) < 1000.0) {
                td.x[p] = xx;
                td.y[p] = yy;
                td.validPos[p] = true;
            }
        }
    }

    if (needMultiTrk && i1 >= 0) {
        auto isTrackClean = [&](int idx, double minPzGeV) -> bool {
            if (idx < 0 || idx >= n) return false;
            const double pzg = pz0[static_cast<size_t>(idx)] * 1e-3;
            const uint32_t nl = v.nLayersAt(idx);
            const double dfv = atD(v.ndof, idx, false);
            const double cv = atD(v.chi2, idx, false);
            const double c2n = (std::isfinite(dfv) && dfv > 0.0 && std::isfinite(cv)) ? (cv / dfv) : 999.0;
            return std::isfinite(pzg) && pzg > minPzGeV && nl >= 6 && dfv >= 9.0 && c2n < 15.0;
        };
        td.subPz0GeV = pz0[static_cast<size_t>(i1)] * 1e-3;
        if (v.trkX[3] && v.trkY[3] &&
            static_cast<size_t>(i1) < v.trkX[3]->size() &&
            static_cast<size_t>(i1) < v.trkY[3]->size()) {
            td.subXTrig = (*v.trkX[3])[static_cast<size_t>(i1)];
            td.subYTrig = (*v.trkY[3])[static_cast<size_t>(i1)];
            if (td.validPos[3] && std::isfinite(td.subXTrig) && std::isfinite(td.subYTrig)) {
                td.d12TrigMm = std::hypot(td.x[3] - td.subXTrig, td.y[3] - td.subYTrig);
            }
        }
        if (v.trkX[0] && v.trkY[0] &&
            static_cast<size_t>(i1) < v.trkX[0]->size() &&
            static_cast<size_t>(i1) < v.trkY[0]->size()) {
            td.subXVN = (*v.trkX[0])[static_cast<size_t>(i1)];
            td.subYVN = (*v.trkY[0])[static_cast<size_t>(i1)];
            if (td.validPos[0] && std::isfinite(td.subXVN) && std::isfinite(td.subYVN)) {
                td.d12VnMm = std::hypot(td.x[0] - td.subXVN, td.y[0] - td.subYVN);
            }
        }
        if (v.trkX[4] && v.trkY[4] && td.validPos[4] &&
            static_cast<size_t>(i1) < v.trkX[4]->size() &&
            static_cast<size_t>(i1) < v.trkY[4]->size()) {
            const double xp1 = (*v.trkX[4])[static_cast<size_t>(i1)];
            const double yp1 = (*v.trkY[4])[static_cast<size_t>(i1)];
            if (std::isfinite(xp1) && std::isfinite(yp1)) {
                td.d12Ps1Mm = std::hypot(td.x[4] - xp1, td.y[4] - yp1);
            }
        }
        td.clean2Trk = isTrackClean(i0, 25.0) && isTrackClean(i1, 25.0);
        if (i2 >= 0) {
            td.clean3Trk = isTrackClean(i0, 20.0) && isTrackClean(i1, 20.0) && isTrackClean(i2, 20.0);
        }
    }

    td.leadCharge = v.chargeAt(i0);

    if (isGenie) {
        td.x0 = atD(v.x0, i0, true);
        td.y0 = atD(v.y0, i0, true);
        td.z0 = atD(v.z0, i0, true);
        td.xCalo = atD(v.xCalo, i0, true);
        td.yCalo = atD(v.yCalo, i0, true);
        td.p1GeV = atD(v.p1, i0, true) * 1e-3;
        td.px1GeV = atD(v.px1, i0, true) * 1e-3;
        td.py1GeV = atD(v.py1, i0, true) * 1e-3;
        td.pz1GeV = atD(v.pz1, i0, true) * 1e-3;
        td.x1 = atD(v.x1, i0, true);
        td.y1 = atD(v.y1, i0, true);
        td.z1 = atD(v.z1, i0, true);
        td.moduleEta0 = (v.moduleEta0 && static_cast<size_t>(i0) < v.moduleEta0->size() &&
                         (*v.moduleEta0)[static_cast<size_t>(i0)] != 999999)
            ? static_cast<double>((*v.moduleEta0)[static_cast<size_t>(i0)]) : kNaN;
        td.modulePhi0 = (v.modulePhi0 && static_cast<size_t>(i0) < v.modulePhi0->size() &&
                         (*v.modulePhi0)[static_cast<size_t>(i0)] != 999999)
            ? static_cast<double>((*v.modulePhi0)[static_cast<size_t>(i0)]) : kNaN;
        td.zAtMaxRadius = atD(v.zAtMaxRadius, i0, true);
    }
}

void buildRawChannelsFrom16Pmts(int run,
                                bool isMC,
                                const PhysSchema& sig,
                                const TrackSummary& tk,
                                const Stage2RawScint& sc,
                                const TimingCalibrator* calib,
                                RawInputArray& raw,
                                TimingPmtsRaw& tpmts,
                                std::array<uint16_t, 3>& stMasks) {
    auto fillSlot = [&](int chIdx, bool present, int planeIdx, int pmtIdx) {
        auto& slot = raw[chIdx];
        const int st = sc.status[pmtIdx];
        slot = TimingCalib::RawChannelInput{};
        slot.present = present;
        slot.rawStatus = present ? st : -1;
        slot.isDigitizer2 = present && TimingCalibrator::isDigitizer2Status(st);
        slot.goodStatus = present && TimingCalibrator::isGoodTimingWaveformStatus(st);
        slot.bcidTime = sc.bcidTime[pmtIdx];
        slot.triggerTime = sc.trigTime[pmtIdx];
        slot.localTime = sc.locTime[pmtIdx];
        slot.rawCharge = sc.rawCharge[pmtIdx];
        slot.width = sc.width[pmtIdx];
        slot.xMm = tk.x[planeIdx];
        slot.yMm = tk.y[planeIdx];
        slot.validPos = tk.validPos[planeIdx];
    };

    fillSlot(0, true, 0, 0);
    fillSlot(1, true, 0, 1);
    fillSlot(2, true, 1, 2);
    fillSlot(3, sig.hasNativeVeto11, 1, 3);
    fillSlot(4, true, 2, 4);
    fillSlot(5, true, 2, 5);
    fillSlot(8, true, 4, 10);
    fillSlot(9, true, 5, 11);
    fillSlot(10, sig.hasPreshower23, 4, 12);
    fillSlot(11, sig.hasPreshower23, 5, 13);
    fillSlot(12, sig.hasMuon, 6, 14);
    fillSlot(13, sig.hasMuon, 7, 15);

    for (int p = 0; p < 4; ++p) {
        const int idx = 6 + p;
        tpmts.bcid[p] = sc.bcidTime[idx];
        tpmts.trig[p] = sc.trigTime[idx];
        tpmts.loc[p] = sc.locTime[idx];
        tpmts.qRaw[p] = sc.rawCharge[idx];
        tpmts.width[p] = sc.width[idx];
        tpmts.status[p] = sc.status[idx];
    }

    if (!isMC) {
        const TimingCalib::TimingPairCalib* pair01 = nullptr;
        const TimingCalib::TimingPairCalib* pair23 = nullptr;
        if (calib) {
            const std::string per = canonicalPeriodForDataRun(run);
            pair01 = calib->getDataTimingPairCalib(per, 0);
            pair23 = calib->getDataTimingPairCalib(per, 1);
        }
        raw[6] = TimingCalibrator::combineTimingPairWithStatus(
            tpmts.status[0], tpmts.bcid[0], tpmts.trig[0], tpmts.loc[0], tpmts.qRaw[0], tpmts.width[0],
            tpmts.status[1], tpmts.bcid[1], tpmts.trig[1], tpmts.loc[1], tpmts.qRaw[1], tpmts.width[1],
            tk.x[3], tk.y[3], tk.validPos[3], pair01);
        raw[7] = TimingCalibrator::combineTimingPairWithStatus(
            tpmts.status[2], tpmts.bcid[2], tpmts.trig[2], tpmts.loc[2], tpmts.qRaw[2], tpmts.width[2],
            tpmts.status[3], tpmts.bcid[3], tpmts.trig[3], tpmts.loc[3], tpmts.qRaw[3], tpmts.width[3],
            tk.x[3], tk.y[3], tk.validPos[3], pair23);
    } else {
        const TimingCalib::TimingPairCalib* pair01 = calib ? calib->getMcTimingPairCalib(run, 0) : nullptr;
        const TimingCalib::TimingPairCalib* pair23 = calib ? calib->getMcTimingPairCalib(run, 1) : nullptr;
        raw[6] = TimingCalibrator::combineTimingPairMCWithStatus(
            tpmts.status[0], tpmts.loc[0], tpmts.qRaw[0], tpmts.width[0],
            tpmts.status[1], tpmts.loc[1], tpmts.qRaw[1], tpmts.width[1],
            tk.x[3], tk.y[3], tk.validPos[3], pair01);
        raw[7] = TimingCalibrator::combineTimingPairMCWithStatus(
            tpmts.status[2], tpmts.loc[2], tpmts.qRaw[2], tpmts.width[2],
            tpmts.status[3], tpmts.loc[3], tpmts.qRaw[3], tpmts.width[3],
            tk.x[3], tk.y[3], tk.validPos[3], pair23);
    }

    const std::array<int32_t, 14> sts = {{
        sc.status[0], sc.status[1], sc.status[2], sc.status[3], sc.status[4], sc.status[5],
        (sc.status[6] | sc.status[7]), (sc.status[8] | sc.status[9]),
        sc.status[10], sc.status[11], sc.status[12], sc.status[13], sc.status[14], sc.status[15]
    }};
    uint16_t m512 = 0, m16 = 0, m4 = 0;
    for (int c = 0; c < 14; ++c) {
        if (sts[c] >= 0) {
            if (sts[c] & 512) m512 |= static_cast<uint16_t>(1u << c);
            if (sts[c] & 16)  m16  |= static_cast<uint16_t>(1u << c);
            if (sts[c] & 4)   m4   |= static_cast<uint16_t>(1u << c);
        }
    }
    stMasks = {{m512, m16, m4}};
}

void buildGenieMlFeatures(const TrackSummary& tk,
                          const Stage2RawScint& sc,
                          const EventChargesAux& aux,
                          const Stage3GenieMl& s3,
                          double calo01LgScale,
                          int32_t longTracks,
                          std::array<float, 62>& x) {
    x.fill(kNaNF);
    auto setPos = [&](int idx, double v) { x[idx] = (std::isfinite(v) && v > 0.0) ? static_cast<float>(v) : kNaNF; };
    auto setNonNeg = [&](int idx, double v) { x[idx] = (std::isfinite(v) && v >= 0.0) ? static_cast<float>(v) : kNaNF; };
    auto setSigned = [&](int idx, double v) { x[idx] = std::isfinite(v) ? static_cast<float>(v) : kNaNF; };
    auto setSent = [&](int idx, double v) {
        const double s = sanitizeSentinel(v);
        x[idx] = std::isfinite(s) ? static_cast<float>(s) : kNaNF;
    };
    auto setCount = [&](int idx, int32_t v) { x[idx] = (v >= 0) ? static_cast<float>(v) : kNaNF; };
    auto rawVal = [](float q, int32_t st) -> float {
        if (!std::isfinite(q) || (static_cast<uint64_t>(st) & kWaveInvalidMask) != 0ULL) return kNaNF;
        return q;
    };

    setPos(0, tk.leadPz0GeV);
    setSigned(1, tk.leadPx0GeV);
    setSigned(2, tk.leadPy0GeV);
    x[3] = (tk.leadCharge == -1.0 || tk.leadCharge == 1.0) ? static_cast<float>(tk.leadCharge) : kNaNF;
    setNonNeg(4, tk.leadThetaMrad);
    setNonNeg(5, tk.leadChi2NDF);
    setNonNeg(6, (std::isfinite(tk.leadNDoF) && tk.leadNDoF == std::floor(tk.leadNDoF)) ? tk.leadNDoF : kNaN);
    x[7] = (tk.nTracks > 0) ? static_cast<float>(tk.leadNLayers) : kNaNF;
    setNonNeg(8, tk.leadRMax);
    const double rVn = tk.validPos[0] ? std::hypot(tk.x[0], tk.y[0])
        : ((tk.nTracks > 0 && std::isfinite(tk.x[0]) && std::isfinite(tk.y[0])) ? std::hypot(tk.x[0], tk.y[0]) : kNaN);
    setNonNeg(9, rVn);
    setSent(10, tk.x0);
    setSent(11, tk.y0);
    setSent(12, tk.z0);
    setSent(13, tk.x[0]);
    setSent(14, tk.y[0]);
    setSent(15, tk.xCalo);
    setSent(16, tk.yCalo);

    setCount(17, s3.nClusters0);
    setCount(18, s3.nClusters1);
    setCount(19, s3.nClusters2);
    setCount(20, s3.nClusters3);
    setCount(21, s3.spacePoints);
    setCount(22, s3.trackSegments);
    setCount(23, longTracks);

    x[24] = rawVal(sc.rawCharge[0], aux.vn0Status);
    x[25] = rawVal(sc.rawCharge[1], aux.vn1Status);
    x[26] = rawVal(sc.rawCharge[2], sc.status[2]);
    x[27] = rawVal(sc.rawCharge[4], aux.v20Status);
    x[28] = rawVal(sc.rawCharge[5], aux.v21Status);
    x[29] = rawVal(sc.rawCharge[6], aux.timingStatus[0]);
    x[30] = rawVal(sc.rawCharge[7], aux.timingStatus[1]);
    x[31] = rawVal(sc.rawCharge[8], aux.timingStatus[2]);
    x[32] = rawVal(sc.rawCharge[9], aux.timingStatus[3]);
    x[33] = rawVal(sc.rawCharge[10], aux.ps0Status);
    x[34] = rawVal(sc.rawCharge[11], aux.ps1Status);
    x[35] = rawVal(sc.vn0RedCharge, aux.vn0Status);
    x[36] = rawVal(sc.vn1RedCharge, aux.vn1Status);

    auto calVal = [&](double e, int32_t st) -> double {
        if (!std::isfinite(e) || (static_cast<uint64_t>(st) & kCaloFitInvalidMask) != 0ULL) return kNaN;
        return (e * 1e-3) * calo01LgScale;
    };
    const double ce0 = calVal(s3.caloE[0], s3.caloStatus[0]);
    const double ce1 = calVal(s3.caloE[1], s3.caloStatus[1]);
    const double ce2 = calVal(s3.caloE[2], s3.caloStatus[2]);
    const double ce3 = calVal(s3.caloE[3], s3.caloStatus[3]);
    setSigned(37, ce0);
    setSigned(38, ce1);
    setSigned(39, ce2);
    setSigned(40, ce3);
    setSigned(41, ce0 + ce1 + ce2 + ce3);

    if (s3.spacePointX && !s3.spacePointX->empty()) {
        double sx = 0.0, sxx = 0.0;
        for (double v : *s3.spacePointX) { sx += v; sxx += v * v; }
        const double mx = sx / static_cast<double>(s3.spacePointX->size());
        const double rx = std::sqrt(std::max(0.0, sxx / static_cast<double>(s3.spacePointX->size()) - mx * mx));
        setSent(42, mx);
        setNonNeg(43, rx);
    }
    if (s3.spacePointY && !s3.spacePointY->empty()) {
        double sy = 0.0, syy = 0.0;
        for (double v : *s3.spacePointY) { sy += v; syy += v * v; }
        const double my = sy / static_cast<double>(s3.spacePointY->size());
        const double ry = std::sqrt(std::max(0.0, syy / static_cast<double>(s3.spacePointY->size()) - my * my));
        setSent(44, my);
        setNonNeg(45, ry);
    }

    setSigned(46, tk.px1GeV);
    setSigned(47, tk.py1GeV);
    const double x0c = sanitizeSentinel(tk.x0), y0c = sanitizeSentinel(tk.y0), z0c = sanitizeSentinel(tk.z0);
    const double x1c = sanitizeSentinel(tk.x1), y1c = sanitizeSentinel(tk.y1), z1c = sanitizeSentinel(tk.z1);
    setSigned(48, x1c);
    setSigned(49, y1c);
    setSigned(50, z1c);
    const bool goodQ = (tk.leadCharge == -1.0 || tk.leadCharge == 1.0);
    if (goodQ && std::isfinite(tk.leadP0GeV) && tk.leadP0GeV > 0.0) setSigned(51, tk.leadCharge / tk.leadP0GeV);
    if (goodQ && std::isfinite(tk.p1GeV) && tk.p1GeV > 0.0) setSigned(52, tk.leadCharge / tk.p1GeV);
    const double dz = z1c - z0c;
    if (std::isfinite(dz) && dz > 0.0) {
        setPos(53, dz);
        setSigned(56, (x1c - x0c) / dz);
        setSigned(57, (y1c - y0c) / dz);
    }
    if (std::isfinite(tk.leadPz0GeV) && tk.leadPz0GeV > 0.0 && std::isfinite(tk.pz1GeV) && tk.pz1GeV > 0.0) {
        setSigned(54, tk.px1GeV / tk.pz1GeV - tk.leadPx0GeV / tk.leadPz0GeV);
        setSigned(55, tk.py1GeV / tk.pz1GeV - tk.leadPy0GeV / tk.leadPz0GeV);
    }
    if (tk.moduleEta0 == -1.0 || tk.moduleEta0 == 1.0) x[58] = static_cast<float>(tk.moduleEta0);
    if (tk.modulePhi0 == 0.0 || tk.modulePhi0 == 1.0 || tk.modulePhi0 == 2.0 || tk.modulePhi0 == 3.0) {
        x[59] = static_cast<float>(tk.modulePhi0);
    }
    setSent(60, tk.zAtMaxRadius);
    if (s3.propError == 0 || s3.propError == 1) x[61] = static_cast<float>(s3.propError);
}

bool passesGenieStage3Gate(int32_t longTracks, const TrackSummary& tk, const EventChargesAux& aux) noexcept {
    if (longTracks <= 0) return false;
    const bool hitsTimingRelax = tk.validPos[3] && std::isfinite(tk.y[3]) && (
        (tk.y[3] > 20.0 && std::isfinite(aux.timingTopCharge) && aux.timingTopCharge > 15.0f) ||
        (tk.y[3] < -20.0 && std::isfinite(aux.timingBottomCharge) && aux.timingBottomCharge > 15.0f) ||
        (std::abs(tk.y[3]) <= 20.0 &&
         std::isfinite(aux.timingTopCharge) && std::isfinite(aux.timingBottomCharge) &&
         (aux.timingTopCharge + aux.timingBottomCharge) > 15.0f));
    const bool passDownScintRelax =
        std::isfinite(aux.veto20Charge) && aux.veto20Charge > 30.0f &&
        std::isfinite(aux.veto21Charge) && aux.veto21Charge > 30.0f &&
        hitsTimingRelax &&
        std::isfinite(aux.preshower0Charge) && aux.preshower0Charge > 1.8f &&
        std::isfinite(aux.preshower1Charge) && aux.preshower1Charge > 1.8f;
    const bool passLeadTrkRelax =
        std::isfinite(tk.leadPz0GeV) && tk.leadPz0GeV > 80.0 &&
        tk.leadNLayers >= 7 &&
        std::isfinite(tk.leadNDoF) && tk.leadNDoF >= 9.0 &&
        std::isfinite(tk.leadChi2NDF) && tk.leadChi2NDF < 18.0;
    if (!passDownScintRelax || !passLeadTrkRelax) return false;

    const double rMax = tk.leadRMax;
    const double rIFT = tk.validPos[2] ? std::hypot(tk.x[2], tk.y[2]) : kNaN;
    const double rVN = tk.validPos[0] ? std::hypot(tk.x[0], tk.y[0]) : kNaN;
    const double theta = tk.leadThetaMrad;
    if (!std::isfinite(rMax) || !std::isfinite(rIFT) || !std::isfinite(rVN) || !std::isfinite(theta)) {
        return false;
    }
    const bool passRelaxGeom = (rMax < 98.0 && rIFT < 100.0 && rVN < 128.0 && theta < 27.0);
    if (passRelaxGeom) return true;
    const bool isGeomOuter = (rVN < 120.0 && theta < 25.0 && rMax < 135.0 && rIFT < 135.0 &&
                              ((rMax >= 95.0 && rMax < 135.0) || (rIFT >= 95.0 && rIFT < 135.0)));
    const bool isGeomHiTheta = (rVN < 120.0 && rMax < 135.0 && rIFT < 135.0 &&
                                theta >= 25.0 && theta < 55.0);
    const bool isEdgeVn = (rMax < 95.0 && rIFT < 95.0 && theta < 25.0 && rVN >= 120.0 && rVN < 180.0);
    return isGeomOuter || isGeomHiTheta || isEdgeVn;
}

void evaluateReducedChargeAndCalibrate(
    const EngineConfig& cfg,
    const TimingCalibrator* calib,
    const AuxReducedCharge::AuxLookupTable& auxTable,
    const std::unordered_set<uint32_t>& auxRunsPresent,
    bool hasAux,
    SharedEventContext& ctx) {

    const int iVN0 = static_cast<int>(TimingChannel::VetoNu0);
    const int iVN1 = static_cast<int>(TimingChannel::VetoNu1);
    const int iPS0 = static_cast<int>(TimingChannel::Preshower0);
    const int iPS1 = static_cast<int>(TimingChannel::Preshower1);

    ctx.ps0Eff = ReducedChargePolicy::computeEffectivePreshowerCharge(
        ctx.isBrokenPsP0013, ctx.aux.preshower0Charge, static_cast<float>(ctx.raw[iPS0].rawCharge));
    ctx.ps1Eff = ReducedChargePolicy::computeEffectivePreshowerCharge(
        ctx.isBrokenPsP0013, ctx.aux.preshower1Charge, static_cast<float>(ctx.raw[iPS1].rawCharge));

    // Resolve unified reduced-charge state machine
    ReducedChargePolicy::LayerInput rcIn0;
    ReducedChargePolicy::LayerInput rcIn1;
    if (!ctx.isReplay) {
        ctx.useAuxForEvent = !ctx.isMC && !ctx.isCosmic && hasAux &&
            (!ctx.schema.hasReducedCharge ||
             auxRunsPresent.count(static_cast<uint32_t>(ctx.run)) > 0 ||
             ctx.run >= 18500);
        ctx.evtHasRedQ = ctx.schema.hasReducedCharge || ctx.useAuxForEvent;
        ctx.auxFound = true;
        ctx.auxDuplicateConflict = false;
        ctx.auxBcidMismatch = false;
        ctx.auxHasMetaFlags = false;
        ctx.auxFlags0 = 0u;
        ctx.auxFlags1 = 0u;
        ctx.auxTimingOK = true;
        ctx.missingAuxThisEvent = false;

        rcIn0.useReducedCharge = ctx.evtHasRedQ;
        rcIn0.isAuxSource = ctx.useAuxForEvent;
        rcIn0.isMC = ctx.isMC;
        rcIn0.longTracks = ctx.longTracks;
        rcIn0.vnStatus = ctx.aux.vn0Status;
        rcIn0.qRedIn = ctx.aux.vetoNu0ReducedChargeIn;
        rcIn0.qRaw = static_cast<float>(ctx.raw[iVN0].rawCharge);

        rcIn1 = rcIn0;
        rcIn1.vnStatus = ctx.aux.vn1Status;
        rcIn1.qRedIn = ctx.aux.vetoNu1ReducedChargeIn;
        rcIn1.qRaw = static_cast<float>(ctx.raw[iVN1].rawCharge);

        if (ctx.useAuxForEvent) {
            const auto* auxRow = auxTable.find(static_cast<uint32_t>(ctx.run), ctx.eventID_u64);
            if (!auxRow) {
                ctx.auxFound = false;
                ctx.missingAuxThisEvent = true;
                rcIn0.auxFound = false;
                rcIn1.auxFound = false;
            } else {
                const bool v20Good = TimingCalibrator::isGoodTimingWaveformStatus(ctx.aux.v20Status);
                const bool v21Good = TimingCalibrator::isGoodTimingWaveformStatus(ctx.aux.v21Status);
                const bool ps0Good = TimingCalibrator::isGoodTimingWaveformStatus(ctx.aux.ps0Status);
                const bool ps1Good = TimingCalibrator::isGoodTimingWaveformStatus(ctx.aux.ps1Status);
                const bool trigGood = TimingCalibrator::isGoodTimingWaveformStatus(ctx.aux.timingStatus[0]) ||
                                      TimingCalibrator::isGoodTimingWaveformStatus(ctx.aux.timingStatus[1]) ||
                                      TimingCalibrator::isGoodTimingWaveformStatus(ctx.aux.timingStatus[2]) ||
                                      TimingCalibrator::isGoodTimingWaveformStatus(ctx.aux.timingStatus[3]);
                ctx.auxTimingOK = AuxReducedCharge::AuxLookupTable::evaluateTimingOK(
                    static_cast<uint32_t>(ctx.run), ctx.isBrokenPsP0013,
                    v20Good, v21Good, ps0Good, ps1Good, trigGood);
                ctx.auxBcidMismatch = AuxReducedCharge::AuxLookupTable::isBcidMismatch(ctx.physBcid, *auxRow);
                ctx.auxDuplicateConflict = auxRow->duplicateConflict;
                ctx.auxHasMetaFlags = auxRow->hasMetaFlags;
                ctx.auxFlags0 = auxRow->flags0;
                ctx.auxFlags1 = auxRow->flags1;

                rcIn0.auxFound = true;
                rcIn0.auxDuplicateConflict = ctx.auxDuplicateConflict;
                rcIn0.auxBcidMismatch = ctx.auxBcidMismatch;
                rcIn0.hasAuxMetaFlags = ctx.auxHasMetaFlags;
                rcIn0.auxMetaFlags = ctx.auxFlags0;
                rcIn0.timingOK = ctx.auxTimingOK;
                rcIn0.qRedIn = auxRow->q0;

                rcIn1.auxFound = true;
                rcIn1.auxDuplicateConflict = ctx.auxDuplicateConflict;
                rcIn1.auxBcidMismatch = ctx.auxBcidMismatch;
                rcIn1.hasAuxMetaFlags = ctx.auxHasMetaFlags;
                rcIn1.auxMetaFlags = ctx.auxFlags1;
                rcIn1.timingOK = ctx.auxTimingOK;
                rcIn1.qRedIn = auxRow->q1;

                ctx.aux.vetoNu0ReducedChargeIn = auxRow->q0;
                ctx.aux.vetoNu1ReducedChargeIn = auxRow->q1;
            }
        }
    } else {
        // Vault replay: aux metadata already captured verbatim in ctx
        rcIn0.useReducedCharge = ctx.evtHasRedQ;
        rcIn0.isAuxSource = ctx.useAuxForEvent;
        rcIn0.isMC = ctx.isMC;
        rcIn0.auxFound = ctx.auxFound;
        rcIn0.auxDuplicateConflict = ctx.auxDuplicateConflict;
        rcIn0.auxBcidMismatch = ctx.auxBcidMismatch;
        rcIn0.hasAuxMetaFlags = ctx.auxHasMetaFlags;
        rcIn0.auxMetaFlags = ctx.auxFlags0;
        rcIn0.timingOK = ctx.auxTimingOK;
        rcIn0.longTracks = ctx.longTracks;
        rcIn0.vnStatus = ctx.aux.vn0Status;
        rcIn0.qRedIn = ctx.aux.vetoNu0ReducedChargeIn;
        rcIn0.qRaw = static_cast<float>(ctx.raw[iVN0].rawCharge);

        rcIn1 = rcIn0;
        rcIn1.auxMetaFlags = ctx.auxFlags1;
        rcIn1.vnStatus = ctx.aux.vn1Status;
        rcIn1.qRedIn = ctx.aux.vetoNu1ReducedChargeIn;
        rcIn1.qRaw = static_cast<float>(ctx.raw[iVN1].rawCharge);
    }

    ctx.eval0 = ReducedChargePolicy::evaluateLayer(rcIn0);
    ctx.eval1 = ReducedChargePolicy::evaluateLayer(rcIn1);
    ctx.recQ0Red = (ctx.eval0.valid && rcIn0.qRedIn < 0.0f)
        ? ((std::abs(rcIn0.qRedIn + 1.0f) < 1e-6f) ? -1.0001f : rcIn0.qRedIn)
        : ctx.eval0.effectiveRedQ;
    ctx.recQ1Red = (ctx.eval1.valid && rcIn1.qRedIn < 0.0f)
        ? ((std::abs(rcIn1.qRedIn + 1.0f) < 1e-6f) ? -1.0001f : rcIn1.qRedIn)
        : ctx.eval1.effectiveRedQ;

    // Run timing calibration ONCE + WP1 EventCovCache ONCE + Trimmed3Sigma downstream fit ONCE
    if (calib) {
        if (ctx.isMC) {
            ctx.evt = calib->calibrateMCEvent(
                ctx.run, ctx.eventID, ctx.raw,
                cfg.applySmearing, true, cfg.eraPolicy, cfg.applyCommonMode);
        } else if (ctx.hasRunOffsets) {
            ctx.evt = calib->calibrateDataEvent(ctx.run, ctx.raw, calib->hasTofMaps(), true);
        } else {
            ctx.evt = TimingCalib::EventTimingOutput{};
        }
        ctx.covPeriod = !ctx.evt.resolvedTargetPeriod.empty()
            ? ctx.evt.resolvedTargetPeriod
            : (ctx.isMC ? TimingCalibrator::targetDataPeriodInfoForMC(ctx.run, ctx.eventID, cfg.eraPolicy).period
                        : canonicalPeriodForDataRun(ctx.run));
        ctx.covModel = cfg.useDiagCov
            ? TimingCalib::TimingCovarianceModel::diagonal()
            : calib->periodCovarianceModel(ctx.covPeriod);
        ctx.covCache = TimingCalibrator::buildEventCovarianceCache(ctx.evt, ctx.covModel);
        const double leadYTrig = ctx.tk.validPos[3] ? ctx.tk.y[3] : kNaN;
        ctx.down = TimingCalibrator::fitDownstreamReferenceModeCached(
            ctx.evt, ctx.covCache, DownstreamMode::Trimmed3Sigma, leadYTrig, &ctx.raw,
            kMaskDownWithPS23, 0u);
        ctx.diagDown = buildDownstreamDiagnostics(ctx.evt, ctx.down);
        ctx.dt0 = (ctx.down.valid && ctx.evt.channels[iVN0].valid) ? (ctx.evt.channels[iVN0].tCalNs - ctx.down.t0Ns) : kNaN;
        ctx.dt1 = (ctx.down.valid && ctx.evt.channels[iVN1].valid) ? (ctx.evt.channels[iVN1].tCalNs - ctx.down.t0Ns) : kNaN;
        ctx.sig0 = TimingCalibrator::computeDeltaTSigmaCached(ctx.evt, ctx.covCache, ctx.down, iVN0);
        ctx.sig1 = TimingCalibrator::computeDeltaTSigmaCached(ctx.evt, ctx.covCache, ctx.down, iVN1);
        ctx.pull0 = (std::isfinite(ctx.sig0) && ctx.sig0 > 0.0) ? (ctx.dt0 / ctx.sig0) : kNaN;
        ctx.pull1 = (std::isfinite(ctx.sig1) && ctx.sig1 > 0.0) ? (ctx.dt1 / ctx.sig1) : kNaN;
    } else {
        ctx.evt = TimingCalib::EventTimingOutput{};
        ctx.down = TimingCalib::DownstreamRefResult{};
        ctx.diagDown = DownstreamDiagnostics{};
        ctx.dt0 = ctx.dt1 = ctx.sig0 = ctx.sig1 = ctx.pull0 = ctx.pull1 = kNaN;
    }

    // Populate fail-closed blinding struct & evaluate BOTH conservative & calibrated barriers
    populateBlindStructFailClosed(
        ctx.blindEv, ctx.isMC, ctx.isCosmic ? 9999 : ctx.distColl, ctx.longTracks,
        ctx.tk, ctx.raw, ctx.aux, ctx.ps0Eff, ctx.ps1Eff,
        ctx.eval0.effectiveRedQ, ctx.eval1.effectiveRedQ, ctx.eval0.zoneA, ctx.eval1.zoneA);
    ctx.isKinematicSR = TimingBlinding::isKinematicSignalRegion(ctx.blindEv);

    const double rawDelayMax = computeConservativeRawDelayMax(ctx.raw);
    ctx.blindedConservative = TimingBlinding::isBlindedSRZoneB(
        ctx.blindEv, false, false, false, 0.0, false, 0.0, rawDelayMax);
    ctx.blindedCalibrated = calib
        ? TimingBlinding::isBlindedSRZoneB(
              ctx.blindEv, true, ctx.down.valid,
              ctx.evt.channels[iVN0].valid, ctx.dt0,
              ctx.evt.channels[iVN1].valid, ctx.dt1)
        : ctx.blindedConservative;

    // SUPERSET BLINDING BARRIER: Also check legacy no-PS2/3 downstream fit on kinematic SR Data
    // so NO 2025/2026 event with dt_withPS23<=1.5 but dt_noPS23>1.5 (or !downNoPS23.valid) can reach Vault/consumers!
    if (!ctx.isMC && calib && ctx.isKinematicSR && !ctx.blindedCalibrated) {
        ctx.ensureDownNoPS23();
        if (TimingBlinding::isBlindedSRZoneB(
                ctx.blindEv, true, ctx.downNoPS23.valid,
                ctx.evt.channels[iVN0].valid, ctx.dt0NoPS23,
                ctx.evt.channels[iVN1].valid, ctx.dt1NoPS23)) {
            ctx.blindedCalibrated = true;
        }
    }
}

std::vector<std::unique_ptr<IEventConsumer>> buildConsumers(
    const EngineConfig& cfg,
    unsigned int nSlots,
    const std::shared_ptr<const TimingCalibrator>& calib,
    const std::shared_ptr<const HitsTruthTable>& hitsTruth) {
    std::vector<std::unique_ptr<IEventConsumer>> consumers;
    if (cfg.hasConsumer(kConsumerT1))    consumers.push_back(createConsumerT1(cfg, nSlots, calib));
    if (cfg.hasConsumer(kConsumerT2))    consumers.push_back(createConsumerT2(cfg, nSlots, calib));
    if (cfg.hasConsumer(kConsumerT4))    consumers.push_back(createConsumerT4(cfg, nSlots, calib));
    if (cfg.hasConsumer(kConsumerT5))    consumers.push_back(createConsumerT5(cfg, nSlots, calib));
    if (cfg.hasConsumer(kConsumerT6))    consumers.push_back(createConsumerT6(cfg, nSlots, calib));
    if (cfg.hasConsumer(kConsumerS0))    consumers.push_back(createConsumerS0(cfg, nSlots, calib));
    if (cfg.hasConsumer(kConsumerVault)) consumers.push_back(createConsumerVault(cfg, nSlots, calib, hitsTruth));
    return consumers;
}

void hydrateContextFromVaultPhysics(const VaultPhysicsEvent& v,
                                    const EngineConfig& cfg,
                                    const ManifestRunMeta& manifestMeta,
                                    const std::unordered_set<int>& calibratedDataRuns,
                                    const TimingCalibrator* calib,
                                    SharedEventContext& ctx) {
    ctx = SharedEventContext{};
    ctx.run = v.run;
    ctx.eventID_u64 = static_cast<uint64_t>(v.eventID);
    ctx.eventID = v.eventID;
    ctx.eventTime = v.eventTime;
    ctx.physBcid = v.bcid;
    ctx.distColl = v.dist_coll;
    ctx.distInB1 = v.dist_in_b1;
    ctx.distUnpB1 = v.dist_unp_b1;
    ctx.distUnpB2 = v.dist_unp_b2;
    ctx.inputBits = v.input_bits;
    ctx.longTracks = v.long_tracks;
    ctx.fillNumber = v.fill_number;
    ctx.crossingAngle = v.crossing_angle;

    // Never trust file-level is_mc flag to bypass Data blinding!
    if (cfg.isData() && v.is_mc != 0) {
        throw std::logic_error("CRITICAL BLINDING VIOLATION: Vault row has is_mc!=0 under --sample data!");
    }
    ctx.isMC = !cfg.isData() && !cfg.isCosmic() && (v.is_mc != 0);
    ctx.isGenie = ctx.isMC && (v.is_genie != 0);
    ctx.isCosmic = cfg.isCosmic() || (!ctx.isMC && (v.is_cosmic != 0));
    ctx.isReplay = true;
    ctx.grlGood = true;
    ctx.replayWeight = v.vault_weight;
    ctx.replayPartition = v.vault_partition;

    ctx.schema.hasNativeVeto11 = (v.vault_flags & kVaultFlagHasNativeV11) != 0;
    ctx.schema.hasPreshower23 = (v.vault_flags & kVaultFlagHasPs23) != 0;
    ctx.schema.hasMuon = (v.vault_flags & kVaultFlagHasMuon) != 0;
    ctx.schema.hasReducedCharge = (v.vault_flags & kVaultFlagHasNativeRedQ) != 0;
    ctx.schema.hasVetoGm = (v.vault_flags & kVaultFlagHasVetoGm) != 0;
    ctx.schema.hasBcidTrig = !ctx.isMC;
    ctx.schema.hasInboundB1 = (v.dist_in_b1 != -9999);
    ctx.schema.hasUnpairedB1 = (v.dist_unp_b1 != -9999);
    ctx.schema.hasUnpairedB2 = (v.dist_unp_b2 != -9999);

    ctx.hasRunOffsets = ctx.isMC || (calibratedDataRuns.count(ctx.run) > 0);
    ctx.isDeadVetoNuHv = !ctx.isMC && (manifestMeta.deadVetoNuHvRuns.count(ctx.run) > 0);
    ctx.isBrokenPsP0013 = (v.vault_flags & kVaultFlagBrokenPsP0013) != 0;
    ctx.isVetoGmActiveRun = !ctx.isMC && (manifestMeta.vetoGmActiveRuns.count(ctx.run) > 0);

    ctx.passPhysTrig = ctx.isMC || ctx.isCosmic ||
        ((ctx.inputBits & 0x8) != 0) || ((ctx.inputBits & 0x10) != 0) ||
        ((ctx.inputBits & 0x20) != 0) || ((ctx.inputBits & 0x40) != 0);
    ctx.isColl = !ctx.isCosmic && (ctx.isMC || ctx.distColl == 0);
    ctx.isNonColl = !ctx.isMC && !ctx.isCosmic && (std::abs(ctx.distColl) > 1);
    ctx.isBeam1 = ctx.isNonColl && ctx.schema.hasInboundB1 && (ctx.distInB1 == 0);
    ctx.isUnpaired = ctx.isNonColl && !ctx.isBeam1 &&
        ((ctx.schema.hasUnpairedB1 && ctx.distUnpB1 == 0) ||
         (ctx.schema.hasUnpairedB2 && ctx.distUnpB2 == 0));
    ctx.isEmpty = ctx.isNonColl && !ctx.isBeam1 && !ctx.isUnpaired;

    ctx.tk.nTracks = v.long_tracks;
    ctx.tk.leadPz0GeV = v.lead_pz0_gev;
    ctx.tk.leadP0GeV = v.lead_p0_gev;
    ctx.tk.leadPx0GeV = v.lead_px0_gev;
    ctx.tk.leadPy0GeV = v.lead_py0_gev;
    ctx.tk.leadCharge = v.lead_charge;
    ctx.tk.leadNLayers = v.lead_n_layers;
    ctx.tk.leadNDoF = v.lead_ndof;
    ctx.tk.leadChi2NDF = v.lead_chi2_ndf;
    ctx.tk.leadRMax = v.lead_r_max;
    ctx.tk.leadThetaMrad = v.lead_theta_mrad;
    for (int p = 0; p < 8; ++p) {
        ctx.tk.x[p] = v.trk_x[p];
        ctx.tk.y[p] = v.trk_y[p];
        ctx.tk.validPos[p] = ((v.valid_pos_mask & (1u << p)) != 0u);
    }

    for (int i = 0; i < 16; ++i) {
        ctx.rawScint16.status[i] = v.pmt_status[i];
        ctx.rawScint16.bcidTime[i] = v.pmt_bcid[i];
        ctx.rawScint16.trigTime[i] = v.pmt_trig[i];
        ctx.rawScint16.locTime[i] = v.pmt_loc[i];
        ctx.rawScint16.rawCharge[i] = v.pmt_q_raw[i];
        ctx.rawScint16.width[i] = v.pmt_width[i];
    }
    ctx.rawScint16.vn0RedCharge = v.vn0_red_q_in;
    ctx.rawScint16.vn1RedCharge = v.vn1_red_q_in;
    for (int g = 0; g < 2; ++g) {
        ctx.rawScint16.gmStatus[g] = v.gm_status[g];
        ctx.rawScint16.gmBcidTime[g] = v.gm_bcid[g];
        ctx.rawScint16.gmTrigTime[g] = v.gm_trig[g];
        ctx.rawScint16.gmLocTime[g] = v.gm_loc[g];
        ctx.rawScint16.gmRawCharge[g] = v.gm_q_raw[g];
        ctx.rawScint16.gmCharge[g] = v.gm_q_chg[g];
        ctx.rawScint16.gmWidth[g] = v.gm_width[g];
    }

    ctx.gm = VetoGmRaw{
        v.gm_status[0], v.gm_status[1],
        v.gm_bcid[0], v.gm_trig[0], v.gm_loc[0], v.gm_q_raw[0], v.gm_q_chg[0], v.gm_width[0],
        v.gm_bcid[1], v.gm_trig[1], v.gm_loc[1], v.gm_q_raw[1], v.gm_q_chg[1], v.gm_width[1]
    };

    ctx.aux.veto20Charge = v.v20_charge;
    ctx.aux.veto21Charge = v.v21_charge;
    ctx.aux.timingBottomCharge = v.tim_bot_charge;
    ctx.aux.timingTopCharge = v.tim_top_charge;
    ctx.aux.preshower0Charge = v.ps0_charge;
    ctx.aux.preshower1Charge = v.ps1_charge;
    ctx.aux.vetoNu0ReducedChargeIn = v.vn0_red_q_in;
    ctx.aux.vetoNu1ReducedChargeIn = v.vn1_red_q_in;
    ctx.aux.vetoGmMaxCharge = ctx.schema.hasVetoGm
        ? ((std::isfinite(v.gm_q_raw[0]) && std::isfinite(v.gm_q_raw[1]))
               ? std::max(v.gm_q_raw[0], v.gm_q_raw[1])
               : (std::isfinite(v.gm_q_raw[0]) ? v.gm_q_raw[0]
                                               : (std::isfinite(v.gm_q_raw[1]) ? v.gm_q_raw[1] : -1.0f)))
        : -1.0f;
    ctx.aux.vn0Status = v.pmt_status[0];
    ctx.aux.vn1Status = v.pmt_status[1];
    ctx.aux.v20Status = v.pmt_status[4];
    ctx.aux.v21Status = v.pmt_status[5];
    ctx.aux.ps0Status = v.pmt_status[10];
    ctx.aux.ps1Status = v.pmt_status[11];
    ctx.aux.timingStatus = {{v.pmt_status[6], v.pmt_status[7], v.pmt_status[8], v.pmt_status[9]}};

    ctx.useAuxForEvent = (v.aux_state_bits & (1u << 0)) != 0;
    ctx.auxFound = (v.aux_state_bits & (1u << 1)) != 0;
    ctx.auxDuplicateConflict = (v.aux_state_bits & (1u << 2)) != 0;
    ctx.auxBcidMismatch = (v.aux_state_bits & (1u << 3)) != 0;
    ctx.auxHasMetaFlags = (v.aux_state_bits & (1u << 4)) != 0;
    ctx.auxTimingOK = (v.aux_state_bits & (1u << 5)) != 0;
    ctx.auxFlags0 = v.vn0_aux_flags;
    ctx.auxFlags1 = v.vn1_aux_flags;
    ctx.evtHasRedQ = ctx.schema.hasReducedCharge || ctx.useAuxForEvent;
    ctx.effectiveHasRedQ = ctx.evtHasRedQ;

    buildRawChannelsFrom16Pmts(
        ctx.run, ctx.isMC, ctx.schema, ctx.tk, ctx.rawScint16, calib,
        ctx.raw, ctx.tpmts, ctx.rawStatusMasks);

    const AuxReducedCharge::AuxLookupTable emptyAux;
    const std::unordered_set<uint32_t> emptyAuxRuns;
    evaluateReducedChargeAndCalibrate(cfg, calib, emptyAux, emptyAuxRuns, false, ctx);
}

} // namespace

EngineRunReport runUnifiedEngine(const EngineConfig& cfg) {
    ROOT::EnableThreadSafety();
    ScannerIo::configureOptimalXrootdIo();
    TH1::AddDirectory(false);

    const auto wallStart = std::chrono::steady_clock::now();
    EngineRunReport report;

    if (cfg.replayFlukaAllModes && cfg.mode == "replay-vault") {
        return runFlukaAllModesVaultReplay(cfg);
    }

    const int nThreads = std::max(1, cfg.threads);
    const unsigned int nSlots = static_cast<unsigned int>(nThreads);

    std::shared_ptr<TimingCalibrator> calib;
    if (!cfg.calibDir.empty()) {
        calib = std::make_shared<TimingCalibrator>();
        calib->loadFromDirectory(cfg.calibDir);
    } else if (!cfg.refOffsetsPath.empty()) {
        calib = std::make_shared<TimingCalibrator>();
        calib->loadOffsetsJson(cfg.refOffsetsPath);
    }
    const auto calibratedDataRuns = loadCalibratedDataRuns(cfg);
    const auto manifestMeta = loadManifestMeta(cfg.manifestPath);

    std::shared_ptr<const HitsTruthTable> hitsTruth;
    if (!cfg.hitsTruthPath.empty()) {
        hitsTruth = std::make_shared<const HitsTruthTable>(HitsTruthTable::loadFromRoot(cfg.hitsTruthPath));
        INFO("Loaded ", hitsTruth->rows.size(), " static HITS truth rows from ", cfg.hitsTruthPath);
    }

    auto consumers = buildConsumers(cfg, nSlots, calib, hitsTruth);
    if (consumers.empty()) {
        throw std::runtime_error("No consumers enabled (specify --consumers t1,t2,t4,t5,t6,s0,vault)");
    }

    // ── MODE 2: WARM REPLAY FROM BLINDED Run3PhysicsVault (TTree kZSTD-3) ────
    if (cfg.mode == "replay-vault") {
        std::vector<std::string> vaultFiles;
        if (!cfg.vaultInputArg.empty()) {
            for (const auto& p : splitCommaList(cfg.vaultInputArg)) vaultFiles.push_back(p);
        }
        if (!cfg.inputFilesArg.empty()) {
            for (const auto& p : splitCommaList(cfg.inputFilesArg)) vaultFiles.push_back(p);
        }
        if (!cfg.inputListArg.empty()) {
            for (const auto& p : readListFile(cfg.inputListArg)) vaultFiles.push_back(p);
        }
        if (vaultFiles.empty()) {
            throw std::runtime_error("--mode replay-vault requires --vault-input or --input-files/--input-list");
        }

        uint64_t nRead = 0, nBlinded = 0, nDisp = 0;
        for (const auto& vfPath : vaultFiles) {
            const std::string openPath = ScannerIo::normalizeEosToXrootd(vfPath);
            std::unique_ptr<TFile> vf(TFile::Open(openPath.c_str(), "READ"));
            if (!vf || vf->IsZombie()) {
                throw std::runtime_error("Cannot open Vault ROOT file: " + vfPath);
            }

            // 1) Replay V1 Run Ledger (stack-owned std::string buffers, zero heap leak)
            if (auto* tV1 = vf->Get<TTree>("vault_v1_run_ledger")) {
                VaultV1RunLedgerRow r{};
                std::string perBuf;
                std::string fhBuf;
                std::string* perPtr = &perBuf;
                std::string* fhPtr = &fhBuf;
                attachVaultV1LedgerBranchesRead(tV1, r, perPtr, fhPtr);
                const Long64_t nEnt = tV1->GetEntries();
                for (Long64_t i = 0; i < nEnt; ++i) {
                    if (tV1->GetEntry(i) <= 0) continue;
                    r.period = perBuf;
                    r.fill_hist = fhBuf;
                    for (auto& c : consumers) c->onReplayRunLedger(r);
                }
                tV1->ResetBranchAddresses();
            }

            // 1b) Replay V1 exact unprescaled B5 NonColl accidental 2D grids (per period & width cap, incl. lt==0!)
            // Wrap returned TH2D* in unique_ptr (TH1::AddDirectory(false) leaves Get<TH2D> caller-owned -> zero leak!)
            if (auto* dB5 = vf->GetDirectory("v1_acc_b5")) {
                constexpr std::array<const char*, 4> kWNames = {{"w19p5", "w16p0", "w12p0", "w10p0"}};
                TIter nextKey(dB5->GetListOfKeys());
                while (auto* key = static_cast<TKey*>(nextKey())) {
                    auto* dPer = dynamic_cast<TDirectory*>(dB5->Get(key->GetName()));
                    if (!dPer) continue;
                    const std::string perName(dPer->GetName());
                    for (int wi = 0; wi < 4; ++wi) {
                        const std::string suf = kWNames[wi];
                        std::unique_ptr<TH2D> hB1_0(dPer->Get<TH2D>(("h_acc_beam1_vn0_" + suf).c_str()));
                        std::unique_ptr<TH2D> hB1_1(dPer->Get<TH2D>(("h_acc_beam1_vn1_" + suf).c_str()));
                        std::unique_ptr<TH2D> hEU_0(dPer->Get<TH2D>(("h_acc_empunp_vn0_" + suf).c_str()));
                        std::unique_ptr<TH2D> hEU_1(dPer->Get<TH2D>(("h_acc_empunp_vn1_" + suf).c_str()));
                        if (hB1_0 || hB1_1 || hEU_0 || hEU_1) {
                            for (auto& c : consumers) {
                                c->onReplayB5AccGrids(perName, wi, hB1_0.get(), hB1_1.get(), hEU_0.get(), hEU_1.get());
                            }
                        }
                    }
                }
            }

            // 2) Replay V7 GENIE Truth Denominators
            if (auto* tTr = vf->Get<TTree>("vault_v7_truth_denoms")) {
                TruthDenomRow tr{};
                if (tTr->GetBranch("run")) tTr->SetBranchAddress("run", &tr.run);
                if (tTr->GetBranch("bin30_box_m12")) tTr->SetBranchAddress("bin30_box_m12", tr.bin30BoxM12.data());
                if (tTr->GetBranch("bin30_lead_m12")) tTr->SetBranchAddress("bin30_lead_m12", tr.bin30LeadM12.data());
                if (tTr->GetBranch("bin30_box_p12")) tTr->SetBranchAddress("bin30_box_p12", tr.bin30BoxP12.data());
                if (tTr->GetBranch("bin30_lead_p12")) tTr->SetBranchAddress("bin30_lead_p12", tr.bin30LeadP12.data());
                if (tTr->GetBranch("fid_E_nu")) tTr->SetBranchAddress("fid_E_nu", tr.fidEnu.data());
                if (tTr->GetBranch("fid_pz_mu")) tTr->SetBranchAddress("fid_pz_mu", tr.fidPzMu.data());
                if (tTr->GetBranch("fid_y_inel")) tTr->SetBranchAddress("fid_y_inel", tr.fidYInel.data());
                if (tTr->GetBranch("fid_z_vtx")) tTr->SetBranchAddress("fid_z_vtx", tr.fidZVtx.data());
                if (tTr->GetBranch("fid_r_vtx")) tTr->SetBranchAddress("fid_r_vtx", tr.fidRVtx.data());
                if (tTr->GetBranch("fid_q_mu")) tTr->SetBranchAddress("fid_q_mu", tr.fidQMu.data());
                const Long64_t nEnt = tTr->GetEntries();
                for (Long64_t i = 0; i < nEnt; ++i) {
                    if (tTr->GetEntry(i) <= 0) continue;
                    for (auto& c : consumers) c->onReplayTruthDenom(tr);
                }
                tTr->ResetBranchAddresses();
            }

            // 3) Replay V2 T1 Calib Muons (enforce conservative blinding barrier in Core!)
            if (cfg.hasConsumer(kConsumerT1)) {
                if (auto* tV2 = vf->Get<TTree>("vault_v2_t1_calib")) {
                    VaultV2CalibRecord rec{};
                    attachVaultV2BranchesRead(tV2, rec);
                    const Long64_t nEnt = tV2->GetEntries();
                    const Long64_t nLim = (cfg.maxEvents > 0 && nEnt > cfg.maxEvents) ? cfg.maxEvents : nEnt;
                    for (Long64_t i = 0; i < nLim; ++i) {
                        if (tV2->GetEntry(i) <= 0) continue;
                        ++nRead;
                        if (!cfg.isMC()) {
                            RawInputArray rawV2{};
                            for (int ch = 0; ch < kNumChannels; ++ch) {
                                rawV2[ch].present = ((rec.present_mask & (1u << ch)) != 0u);
                                rawV2[ch].rawStatus = rec.ch_status[ch];
                                rawV2[ch].goodStatus = TimingCalibrator::isGoodTimingWaveformStatus(rec.ch_status[ch]);
                                rawV2[ch].localTime = rec.loc_time[ch];
                                rawV2[ch].rawCharge = rec.q_raw[ch];
                            }
                            TimingBlinding::EventKinematicsAndVeto bEv{};
                            bEv.isMC = false;
                            bEv.distanceToCollidingBCID = 0;
                            bEv.longTracks = rec.n_long_tracks;
                            bEv.leadPz0GeV = rec.pz0_lead_gev;
                            bEv.leadNLayers = 9u;
                            bEv.leadNDoF = 12.0;
                            bEv.leadChi2NDF = 1.0;
                            bEv.leadRMax = 0.0;
                            bEv.leadRIFT = ((rec.valid_pos_mask & (1u << 2)) != 0u) ? std::hypot(rec.trk_x[2], rec.trk_y[2]) : 0.0;
                            bEv.leadRVetoNu = ((rec.valid_pos_mask & (1u << 0)) != 0u) ? std::hypot(rec.trk_x[0], rec.trk_y[0]) : 0.0;
                            bEv.leadThetaMrad = 0.0;
                            bEv.leadYatTrig = ((rec.valid_pos_mask & (1u << 3)) != 0u) ? rec.trk_y[3] : 0.0;
                            bEv.veto20Charge = rec.q_raw[4];
                            bEv.veto21Charge = rec.q_raw[5];
                            bEv.timingChargeBottom = rec.tpmt_q[0] + rec.tpmt_q[1];
                            bEv.timingChargeTop = rec.tpmt_q[2] + rec.tpmt_q[3];
                            bEv.preshower0Charge = rec.q_raw[8];
                            bEv.preshower1Charge = rec.q_raw[9];
                            bEv.preshower0ChargeEff = rec.q_raw[8];
                            bEv.preshower1ChargeEff = rec.q_raw[9];
                            bEv.vetoNu0RawCharge = rec.q_raw[0];
                            bEv.vetoNu1RawCharge = rec.q_raw[1];
                            bEv.vetoNu0ReducedCharge = kNaNF;
                            bEv.vetoNu1ReducedCharge = kNaNF;
                            const double rawDMax = computeConservativeRawDelayMax(rawV2);
                            if (TimingBlinding::isBlindedSRZoneB(bEv, false, false, false, 0.0, false, 0.0, rawDMax)) {
                                ++nBlinded;
                                SharedEventContext bctx;
                                bctx.run = rec.run;
                                bctx.eventID = rec.eventID;
                                for (auto& c : consumers) {
                                    if (c->name() == "t1") c->onBlinded(0, bctx);
                                }
                                continue;
                            }
                        }
                        ++nDisp;
                        for (auto& c : consumers) {
                            if (c->name() == "t1") c->onReplayV2CalibRecord(0, rec);
                        }
                    }
                    tV2->ResetBranchAddresses();
                }
            }

            // 4) Replay V3, V4, V5, V6 raw-timing physics trees (RE-ENFORCING BLINDING BARRIER!)
            for (const char* tname : {"vault_v3_data_disjoint", "vault_v4_data_tails_and_prompt",
                                      "vault_v5_dctr_lowpz", "vault_v6_fluka_mc"}) {
                auto* tree = vf->Get<TTree>(tname);
                if (!tree) continue;
                VaultPhysicsEvent ev{};
                attachVaultPhysicsBranchesRead(tree, ev);
                const Long64_t nEnt = tree->GetEntries();
                const Long64_t nLim = (cfg.maxEvents > 0 && nEnt > cfg.maxEvents) ? cfg.maxEvents : nEnt;
                SharedEventContext ctx;
                for (Long64_t i = 0; i < nLim; ++i) {
                    if (tree->GetEntry(i) <= 0) continue;
                    ++nRead;
                    hydrateContextFromVaultPhysics(ev, cfg, manifestMeta, calibratedDataRuns, calib.get(), ctx);
                    // MANDATORY REPLAY BLINDING BARRIER: re-verify under NEW calibration!
                    // Skip ConsumerT1 on V3-V6 (T1 exclusively replays V2 to avoid double-counting!)
                    if (!ctx.isMC && ctx.blindedCalibrated) {
                        ++nBlinded;
                        for (auto& c : consumers) {
                            if (c->name() == "t1") continue;
                            c->onBlinded(0, ctx);
                        }
                        continue;
                    }
                    ++nDisp;
                    for (auto& c : consumers) {
                        if (c->name() == "t1") continue;
                        c->onUnblindedEvent(0, ctx);
                    }
                }
                tree->ResetBranchAddresses();
            }

            // 5) Replay V7 GENIE MC tree (includes precomputed x_ml[62]!)
            if (auto* tV7 = vf->Get<TTree>("vault_v7_genie_mc")) {
                VaultGenieEvent gev{};
                attachVaultGenieBranchesRead(tV7, gev);
                const Long64_t nEnt = tV7->GetEntries();
                const Long64_t nLim = (cfg.maxEvents > 0 && nEnt > cfg.maxEvents) ? cfg.maxEvents : nEnt;
                SharedEventContext ctx;
                for (Long64_t i = 0; i < nLim; ++i) {
                    if (tV7->GetEntry(i) <= 0) continue;
                    ++nRead;
                    hydrateContextFromVaultPhysics(gev.base, cfg, manifestMeta, calibratedDataRuns, calib.get(), ctx);
                    ctx.genie.genieClass = gev.genie_class;
                    ctx.genie.inLeadBlock = (gev.in_lead_block != 0);
                    ctx.genie.primaryValid = (gev.primary_valid != 0);
                    ctx.genie.confirmed = (gev.confirmed != 0);
                    ctx.genie.pdg = gev.truth_pdg;
                    ctx.genie.bin30M12 = gev.truth_bin30_m12;
                    ctx.genie.bin30P12 = gev.truth_bin30_p12;
                    ctx.genie.pxMeV = gev.incoming_px_mev;
                    ctx.genie.pyMeV = gev.incoming_py_mev;
                    ctx.genie.pzMeV = gev.incoming_pz_mev;
                    ctx.genie.truthEGeV = gev.truth_E_gev;
                    ctx.genie.truthPzMuGeV = gev.truth_pz_mu_gev;
                    ctx.genie.truthYInel = gev.truth_y_inel;
                    ctx.genie.xMm = gev.truth_x_mm;
                    ctx.genie.yMm = gev.truth_y_mm;
                    ctx.genie.zMm = gev.truth_z_mm;
                    ctx.genie.rMm = gev.truth_r_mm;
                    ctx.genie.crossingAngleUrad = gev.base.crossing_angle;
                    ctx.hasXMl = (gev.has_x_ml != 0);
                    std::copy(std::begin(gev.x_ml), std::end(gev.x_ml), ctx.xMl.begin());
                    if (!ctx.isMC && ctx.blindedCalibrated) {
                        ++nBlinded;
                        for (auto& c : consumers) {
                            if (c->name() == "t1") continue;
                            c->onBlinded(0, ctx);
                        }
                        continue;
                    }
                    ++nDisp;
                    for (auto& c : consumers) {
                        if (c->name() == "t1") continue;
                        c->onUnblindedEvent(0, ctx);
                    }
                }
                tV7->ResetBranchAddresses();
            }
        }

        for (auto& c : consumers) {
            c->mergeSlots();
            c->writeOutputs(cfg);
            report.consumerBlinded[c->name()] = c->totalBlinded();
            report.consumerRecords[c->name()] = c->totalRecordsWritten();
        }
        report.totalEventsRead = nRead;
        report.totalStage2Events = nRead;
        report.totalBlindedBarrier = nBlinded;
        report.totalUnblindedDispatched = nDisp;
        report.wallSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - wallStart).count();
        return report;
    }

    // ── MODE 1: COLD SINGLE-PASS TWO-STAGE EOS PHYS SCAN ─────────────────────
    const bool isMC = cfg.isMC();
    const bool isGenie = cfg.isGenie();
    const bool isCosmic = cfg.isCosmic();
    const bool bypassGrl = isMC || isCosmic;

    std::shared_ptr<const GRLUtils::GRLTimes> grlTimes;
    if (!bypassGrl) {
        const auto grlCfg = ConfigUtils::readGRLConfig(cfg.grlConfigPath);
        grlTimes = std::make_shared<const GRLUtils::GRLTimes>(
            GRLUtils::readGRLTimes(GRLUtils::toTStringVector(grlCfg.grlJsons)));
    }

    // Resolve input files from --input-files, --input-list, --task-ids, --runs
    std::vector<std::string> files;
    std::set<int> autoAuxRuns;
    if (!cfg.inputFilesArg.empty()) {
        auto s = splitCommaList(cfg.inputFilesArg);
        files.insert(files.end(), s.begin(), s.end());
    }
    if (!cfg.inputListArg.empty()) {
        auto s = readListFile(cfg.inputListArg);
        files.insert(files.end(), s.begin(), s.end());
    }
    if (!cfg.taskIdsArg.empty() || !cfg.runsArg.empty()) {
        if (!manifestMeta.loaded) {
            throw std::runtime_error("Cannot resolve --task-ids/--runs without manifest: " + cfg.manifestPath);
        }
        const std::string dqPath = manifestMeta.manifestJson.at("source_dq_manifest").get<std::string>();
        std::ifstream dqifs(dqPath);
        if (!dqifs.is_open()) throw std::runtime_error("Cannot open source_dq_manifest: " + dqPath);
        const json dqJson = json::parse(dqifs);
        const auto& dqTasks = dqJson.at("tasks");
        std::unordered_set<std::string> unavailSet;
        if (dqJson.contains("config") && dqJson.at("config").contains("unavailable_inputs")) {
            for (auto itU = dqJson.at("config").at("unavailable_inputs").begin();
                 itU != dqJson.at("config").at("unavailable_inputs").end(); ++itU) {
                unavailSet.insert(itU.key());
            }
        }
        const auto wantTasksVec = splitCommaList(cfg.taskIdsArg);
        const auto wantRunsVec = splitCommaList(cfg.runsArg);
        std::unordered_set<std::string> wantTasks(wantTasksVec.begin(), wantTasksVec.end());
        std::unordered_set<int> wantRuns;
        for (const auto& rs : wantRunsVec) wantRuns.insert(std::stoi(rs));

        for (auto it = dqTasks.begin(); it != dqTasks.end(); ++it) {
            const std::string tid = it.key();
            const int rNum = it.value().value("run", 0);
            if (!wantTasks.empty() && wantTasks.count(tid) == 0) continue;
            if (!wantRuns.empty() && wantRuns.count(rNum) == 0) continue;
            if (rNum > 0) autoAuxRuns.insert(rNum);
            for (const auto& fp : it.value().at("files").get<std::vector<std::string>>()) {
                if (unavailSet.count(fp) == 0) files.push_back(fp);
            }
        }
    }
    if (files.empty()) {
        throw std::runtime_error("UnifiedEngineCore: no input files resolved.");
    }

    // Fast probe files to filter zero-entry files, discover runs for auto-Aux, and detect missing native redQ
    struct FileSlice {
        std::string path;
        Long64_t firstEntry{0};
        Long64_t lastEntry{0};
    };
    std::vector<FileSlice> workSlices;
    bool anyMissingNativeRedQ = false;
    Long64_t globalEntriesSeen = 0;

    if ((cfg.firstEntry > 0 || cfg.lastEntry >= 0) && files.size() > 1) {
        throw std::invalid_argument(
            "--first-entry / --last-entry cluster slicing requires a single input file (got " +
            std::to_string(files.size()) + " files).");
    }

    for (const auto& fpath : files) {
        PhysSchema sig;
        int firstRun = 0;
        Long64_t nEnt = 0;
        if (!TwoStagePhysReader::probeFile(fpath, isGenie, sig, &firstRun, &nEnt)) {
            continue;
        }
        if (firstRun > 0) autoAuxRuns.insert(firstRun);
        if (!sig.hasReducedCharge) anyMissingNativeRedQ = true;

        Long64_t lo = 0;
        Long64_t hi = nEnt;
        if (files.size() == 1) {
            if (cfg.firstEntry > 0) lo = std::min(cfg.firstEntry, nEnt);
            if (cfg.lastEntry >= 0 && cfg.lastEntry < hi) hi = cfg.lastEntry;
        }
        if (cfg.maxEvents > 0) {
            const Long64_t rem = cfg.maxEvents - globalEntriesSeen;
            if (rem <= 0) break;
            if (hi - lo > rem) hi = lo + rem;
        }
        if (lo >= hi) continue;
        globalEntriesSeen += (hi - lo);

        if (nThreads > 1 && files.size() < static_cast<size_t>(nThreads)) {
            const int chunks = std::max(1, nThreads / static_cast<int>(files.size()) + 1);
            const auto ranges = TwoStagePhysReader::computeClusterRanges(fpath, lo, hi, chunks);
            for (const auto& [rLo, rHi] : ranges) {
                workSlices.push_back(FileSlice{fpath, rLo, rHi});
            }
        } else {
            workSlices.push_back(FileSlice{fpath, lo, hi});
        }
    }

    // Load Aux reduced charge table ONCE across all consumers
    std::vector<std::string> auxFilesRaw;
    if (!cfg.auxFilesArg.empty()) {
        auto s = splitCommaList(cfg.auxFilesArg);
        auxFilesRaw.insert(auxFilesRaw.end(), s.begin(), s.end());
    }
    if (!cfg.auxListArg.empty()) {
        auto s = readListFile(cfg.auxListArg);
        auxFilesRaw.insert(auxFilesRaw.end(), s.begin(), s.end());
    }
    if (!isMC && !isCosmic && auxFilesRaw.empty() && manifestMeta.loaded) {
        for (int r : autoAuxRuns) {
            auto itWg = manifestMeta.runWaveformGlobs.find(r);
            if (itWg == manifestMeta.runWaveformGlobs.end()) continue;
            for (const auto& matched : expandLocalGlob(itWg->second)) {
                auxFilesRaw.push_back(ScannerIo::normalizeEosToXrootd(matched));
            }
        }
    }
    std::vector<std::string> auxFiles;
    {
        std::unordered_set<std::string> seenAux;
        for (const auto& af : auxFilesRaw) {
            if (seenAux.insert(af).second) auxFiles.push_back(af);
        }
    }
    const bool needAuxEnforcement = !isMC && !isCosmic && anyMissingNativeRedQ &&
        (cfg.hasConsumer(kConsumerT4) || cfg.hasConsumer(kConsumerT5) ||
         cfg.hasConsumer(kConsumerT6) || cfg.hasConsumer(kConsumerS0) || cfg.hasConsumer(kConsumerVault));
    if (needAuxEnforcement && auxFiles.empty()) {
        throw std::runtime_error(
            "Data mode without native reduced charge requires aux reduced-charge files (--aux-files/--aux-list or manifest waveform_glob).");
    }

    const auto auxLoadStart = std::chrono::steady_clock::now();
    const auto auxTable = auxFiles.empty()
        ? AuxReducedCharge::AuxLookupTable{}
        : AuxReducedCharge::AuxLookupTable::load(auxFiles, nThreads);
    report.auxLoadSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - auxLoadStart).count();
    const bool hasAux = !auxTable.empty();
    std::unordered_set<uint32_t> auxRunsPresent;
    auxRunsPresent.reserve(512);
    for (const auto& ar : auxTable.rows) auxRunsPresent.insert(ar.run);
    if (!auxFiles.empty()) {
        INFO("UnifiedEngine loaded ", auxTable.size(), " aux rows from ", auxFiles.size(),
             " files in ", report.auxLoadSeconds, " s (dup=", auxTable.nDuplicateKeys, ")");
    }

    const bool needMultiTrk = cfg.hasConsumer(kConsumerT1) || cfg.hasConsumer(kConsumerVault);
    const bool needStage3Ml = isGenie && (cfg.hasConsumer(kConsumerT5) || cfg.hasConsumer(kConsumerVault));

    std::atomic<size_t> nextSlice{0};
    std::atomic<uint64_t> totRead{0};
    std::atomic<uint64_t> totStage2{0};
    std::atomic<uint64_t> totBlinded{0};
    std::atomic<uint64_t> totDispatched{0};
    std::atomic<uint64_t> totMissingAux{0};
    std::exception_ptr firstErr;
    std::mutex errMtx;

    auto worker = [&](unsigned int slot) {
        try {
            TwoStagePhysReader reader;
            Stage1Scalars s1;
            Stage1bVetoNu s1b;
            Stage1cGenieTruth s1c;
            Stage2TracksView s2Trk;
            Stage2RawScint s2Scint;
            Stage3GenieMl s3Ml;
            SharedEventContext ctx;

            uint64_t locRead = 0, locStage2 = 0, locBlinded = 0, locDispatched = 0, locMissAux = 0;

            while (true) {
                const size_t idx = nextSlice.fetch_add(1, std::memory_order_relaxed);
                if (idx >= workSlices.size()) break;
                const auto& sl = workSlices[idx];

                reader.open(sl.path, isMC, isGenie, sl.firstEntry, sl.lastEntry, ScannerIo::kDefaultTreeCacheBytes);
                const PhysSchema& sig = reader.schema();
                const bool effHasRedQ = sig.hasReducedCharge || hasAux;

                for (Long64_t entry = sl.firstEntry; entry < sl.lastEntry; ++entry) {
                    reader.readStage1(entry, s1);
                    ++locRead;

                    // Reset lightweight Stage-1 fields
                    ctx.run = s1.run;
                    ctx.eventID_u64 = s1.eventID_u64;
                    ctx.eventID = static_cast<int64_t>(s1.eventID_u64);
                    ctx.eventTime = s1.eventTime;
                    ctx.physBcid = s1.bcid;
                    ctx.distColl = s1.distColl;
                    ctx.distInB1 = s1.distInB1;
                    ctx.distUnpB1 = s1.distUnpB1;
                    ctx.distUnpB2 = s1.distUnpB2;
                    ctx.inputBits = s1.inputBits;
                    ctx.longTracks = s1.longTracks;
                    ctx.crossingAngle = s1.crossingAngle;
                    ctx.fillNumber = s1.fillNumber;

                    ctx.isMC = isMC;
                    ctx.isGenie = isGenie;
                    ctx.isCosmic = isCosmic;
                    ctx.isReplay = false;
                    ctx.schema = sig;
                    ctx.effectiveHasRedQ = effHasRedQ;
                    ctx.replayWeight = 1.0f;
                    ctx.replayPartition = 0;

                    ctx.grlGood = bypassGrl || !grlTimes ||
                        (grlTimes->stable.contains(ctx.run, ctx.eventTime) &&
                         !grlTimes->excluded.contains(ctx.run, ctx.eventTime));
                    ctx.hasRunOffsets = isMC || (calibratedDataRuns.count(ctx.run) > 0);
                    ctx.isDeadVetoNuHv = !isMC && !isCosmic && (manifestMeta.deadVetoNuHvRuns.count(ctx.run) > 0);
                    ctx.isBrokenPsP0013 = !isMC && !isCosmic && !sig.hasReducedCharge &&
                        ((ctx.run >= 19413 && ctx.run <= 20142) ||
                         (manifestMeta.brokenPsP0013Runs.count(ctx.run) > 0));
                    ctx.isVetoGmActiveRun = !isMC && !isCosmic &&
                        (manifestMeta.vetoGmActiveRuns.count(ctx.run) > 0);

                    ctx.passPhysTrig = isMC || isCosmic ||
                        ((ctx.inputBits & 0x8) != 0) || ((ctx.inputBits & 0x10) != 0) ||
                        ((ctx.inputBits & 0x20) != 0) || ((ctx.inputBits & 0x40) != 0);
                    ctx.isColl = !isCosmic && (isMC || ctx.distColl == 0);
                    ctx.isNonColl = !isMC && !isCosmic && (std::abs(ctx.distColl) > 1);
                    ctx.isBeam1 = ctx.isNonColl && sig.hasInboundB1 && (ctx.distInB1 == 0);
                    ctx.isUnpaired = ctx.isNonColl && !ctx.isBeam1 &&
                        ((sig.hasUnpairedB1 && ctx.distUnpB1 == 0) ||
                         (sig.hasUnpairedB2 && ctx.distUnpB2 == 0));
                    ctx.isEmpty = ctx.isNonColl && !ctx.isBeam1 && !ctx.isUnpaired;

                    // Stage-1c GENIE truth read BEFORE Stage-1 consumers so vetoCaloNuPmt is known
                    if (isGenie && sig.hasTruth) {
                        reader.readStage1cGenieTruth(entry, s1c);
                        buildGenieTruthInfo(ctx.run, ctx.crossingAngle, sig, s1c, ctx.genie);
                    } else {
                        ctx.genie = GenieTruthInfo{};
                    }

                    // Notify all consumers of Stage-1 scalars (GRL, BCID, trigger, crossingAngle, fillNumber)
                    for (auto& c : consumers) c->onStage1(slot, ctx);
                    if (isGenie) {
                        for (auto& c : consumers) c->onGenieTruth(slot, ctx);
                        if (ctx.genie.vetoCaloNuPmt) continue;
                    }

                    if (!bypassGrl && !ctx.grlGood) continue;

                    // Branch 1 (!isMC && !isCosmic && isColl && longTracks <= 0, ~70% of Data): DONE!
                    if (!isMC && !isCosmic && ctx.isColl && ctx.longTracks <= 0) {
                        continue;
                    }

                    // Branch 2 (!isMC && !isCosmic && isNonColl && longTracks <= 0, ~17.3% of Data):
                    // Read ONLY VetoNu{0,1} raw branches (10 scalars); for the <0.5% with q>=30 pC,
                    // read all 16 raw scintillator PMTs (validPos=false) so calibrateDataEvent has
                    // downstream anchors for exact B5 accidental delayed counts & 2D grids!
                    if (!isMC && !isCosmic && ctx.isNonColl && ctx.longTracks <= 0) {
                        reader.readStage1bVetoNu(entry, s1b);
                        ctx.stage1bVn = s1b;
                        ctx.nonCollVnCalibrated = false;
                        const bool q0_ge30 = std::isfinite(s1b.rawCharge[0]) && s1b.rawCharge[0] >= 30.0f;
                        const bool q1_ge30 = std::isfinite(s1b.rawCharge[1]) && s1b.rawCharge[1] >= 30.0f;
                        if ((q0_ge30 || q1_ge30) && calib && ctx.hasRunOffsets) {
                            reader.readStage1bAllScint(entry, s2Scint);
                            TrackSummary emptyTk{};
                            emptyTk.x.fill(kNaN);
                            emptyTk.y.fill(kNaN);
                            buildRawChannelsFrom16Pmts(
                                ctx.run, false, sig, emptyTk, s2Scint, calib.get(),
                                ctx.raw, ctx.tpmts, ctx.rawStatusMasks);
                            ctx.evt = calib->calibrateDataEvent(ctx.run, ctx.raw, calib->hasTofMaps(), true);
                            ctx.nonCollVnCalibrated = true;
                        }
                        for (auto& c : consumers) c->onStage1bNonCollNoTrack(slot, ctx);
                        continue;
                    }

                    // Branch 3 (any remaining longTracks <= 0): DONE!
                    if (ctx.longTracks <= 0) continue;

                    // Branch 4 (longTracks >= 1): Stage-2 payload read (Track_* + 16 PMTs + VetoGm)
                    ++locStage2;
                    reader.readStage2Payload(entry, s2Trk, s2Scint);
                    ctx.rawScint16 = s2Scint;

                    buildTrackSummary(s2Trk, isGenie, needMultiTrk, ctx.tk);
                    if (isGenie && ctx.genie.primaryValid) {
                        const int i0 = ctx.tk.leadIdx;
                        if (i0 >= 0 &&
                            s2Trk.tkTruthPdg && static_cast<size_t>(i0) < s2Trk.tkTruthPdg->size() &&
                            s2Trk.tkTruthPdgParent && static_cast<size_t>(i0) < s2Trk.tkTruthPdgParent->size() &&
                            s2Trk.tkTruthBarcodeParent && static_cast<size_t>(i0) < s2Trk.tkTruthBarcodeParent->size()) {
                            ctx.genie.confirmed =
                                ((*s2Trk.tkTruthPdg)[static_cast<size_t>(i0)] == static_cast<int>(ctx.genie.primaryLepPdg)) &&
                                ((*s2Trk.tkTruthPdgParent)[static_cast<size_t>(i0)] == static_cast<int>(ctx.genie.pdg)) &&
                                (s2Trk.truthBarcode < 0 ||
                                 (*s2Trk.tkTruthBarcodeParent)[static_cast<size_t>(i0)] == s2Trk.truthBarcode);
                        }
                    }

                    buildRawChannelsFrom16Pmts(
                        ctx.run, isMC, sig, ctx.tk, s2Scint, calib.get(),
                        ctx.raw, ctx.tpmts, ctx.rawStatusMasks);

                    ctx.gm = VetoGmRaw{
                        s2Scint.gmStatus[0], s2Scint.gmStatus[1],
                        s2Scint.gmBcidTime[0], s2Scint.gmTrigTime[0], s2Scint.gmLocTime[0],
                        s2Scint.gmRawCharge[0], s2Scint.gmCharge[0], s2Scint.gmWidth[0],
                        s2Scint.gmBcidTime[1], s2Scint.gmTrigTime[1], s2Scint.gmLocTime[1],
                        s2Scint.gmRawCharge[1], s2Scint.gmCharge[1], s2Scint.gmWidth[1]
                    };

                    ctx.aux.veto20Charge = s2Scint.charge[4];
                    ctx.aux.veto21Charge = s2Scint.charge[5];
                    ctx.aux.timingBottomCharge = s2Scint.charge[6] + s2Scint.charge[7];
                    ctx.aux.timingTopCharge = s2Scint.charge[8] + s2Scint.charge[9];
                    ctx.aux.preshower0Charge = s2Scint.charge[10];
                    ctx.aux.preshower1Charge = s2Scint.charge[11];
                    ctx.aux.vetoNu0ReducedChargeIn = sig.hasReducedCharge ? s2Scint.vn0RedCharge : -1.0f;
                    ctx.aux.vetoNu1ReducedChargeIn = sig.hasReducedCharge ? s2Scint.vn1RedCharge : -1.0f;
                    ctx.aux.vetoGmMaxCharge = sig.hasVetoGm
                        ? ((std::isfinite(s2Scint.gmRawCharge[0]) && std::isfinite(s2Scint.gmRawCharge[1]))
                               ? std::max(s2Scint.gmRawCharge[0], s2Scint.gmRawCharge[1])
                               : (std::isfinite(s2Scint.gmRawCharge[0]) ? s2Scint.gmRawCharge[0]
                                                                        : (std::isfinite(s2Scint.gmRawCharge[1]) ? s2Scint.gmRawCharge[1] : -1.0f)))
                        : -1.0f;
                    ctx.aux.vn0Status = s2Scint.status[0];
                    ctx.aux.vn1Status = s2Scint.status[1];
                    ctx.aux.v20Status = s2Scint.status[4];
                    ctx.aux.v21Status = s2Scint.status[5];
                    ctx.aux.ps0Status = s2Scint.status[10];
                    ctx.aux.ps1Status = s2Scint.status[11];
                    ctx.aux.timingStatus = {{s2Scint.status[6], s2Scint.status[7], s2Scint.status[8], s2Scint.status[9]}};

                    ctx.hasDownAB = false;
                    ctx.hasDownNoPS23 = false;
                    ctx.hasXMl = false;
                    ctx.xMl.fill(kNaNF);

                    // Single Aux lookup + Single calibration + WP1 EventCovCache + Primary down
                    evaluateReducedChargeAndCalibrate(
                        cfg, calib.get(), auxTable, auxRunsPresent, hasAux, ctx);

                    // ── ABSOLUTE STRUCTURAL BLINDING BARRIER ─────────────────
                    // Invoked BEFORE ANY consumer (T1, T2, T4, T5, T6, S0, Vault) sees the event!
                    if (!isMC && ctx.blindedCalibrated) {
                        ++locBlinded;
                        for (auto& c : consumers) c->onBlinded(slot, ctx);
                        continue;
                    }

                    // Missing-aux telemetry tracked ONLY AFTER mandatory blinding exits cleanly
                    if (ctx.missingAuxThisEvent && ctx.longTracks > 0) {
                        ++locMissAux;
                    }

                    // Stage 3 (GENIE ONLY): read SpacePoint_x/y + Calo ONLY for ~3% surviving events!
                    if (needStage3Ml && passesGenieStage3Gate(ctx.longTracks, ctx.tk, ctx.aux)) {
                        reader.readStage3GenieMl(entry, s3Ml);
                        buildGenieMlFeatures(ctx.tk, s2Scint, ctx.aux, s3Ml, sig.calo01LgScale, ctx.longTracks, ctx.xMl);
                        ctx.hasXMl = true;
                    }

                    // Zero-copy in-memory fan-out to ALL enabled consumers
                    // (Core enforces conservative blinding BEFORE dispatching to ConsumerT1!)
                    ++locDispatched;
                    for (auto& c : consumers) {
                        if (!isMC && ctx.blindedConservative && c->name() == "t1") {
                            c->onBlinded(slot, ctx);
                            continue;
                        }
                        c->onUnblindedEvent(slot, ctx);
                    }
                }
                reader.close();
            }

            totRead.fetch_add(locRead, std::memory_order_relaxed);
            totStage2.fetch_add(locStage2, std::memory_order_relaxed);
            totBlinded.fetch_add(locBlinded, std::memory_order_relaxed);
            totDispatched.fetch_add(locDispatched, std::memory_order_relaxed);
            totMissingAux.fetch_add(locMissAux, std::memory_order_relaxed);
        } catch (...) {
            std::lock_guard<std::mutex> lk(errMtx);
            if (!firstErr) firstErr = std::current_exception();
        }
    };

    if (nThreads == 1) {
        worker(0);
    } else {
        std::vector<std::thread> pool;
        pool.reserve(static_cast<size_t>(nThreads));
        for (unsigned int t = 0; t < nSlots; ++t) {
            pool.emplace_back(worker, t);
        }
        for (auto& th : pool) th.join();
    }
    if (firstErr) std::rethrow_exception(firstErr);

    const uint64_t missingAuxTotal = totMissingAux.load();
    if (missingAuxTotal > 0 && cfg.strictAux) {
        throw std::runtime_error(
            "Missing aux reduced-charge rows for " + std::to_string(missingAuxTotal) +
            " unblinded longTracks>0 events (--strict-aux).");
    }

    for (auto& c : consumers) {
        c->mergeSlots();
        c->writeOutputs(cfg);
        report.consumerBlinded[c->name()] = c->totalBlinded();
        report.consumerRecords[c->name()] = c->totalRecordsWritten();
    }

    report.totalEventsRead = totRead.load();
    report.totalStage2Events = totStage2.load();
    report.totalBlindedBarrier = totBlinded.load();
    report.totalUnblindedDispatched = totDispatched.load();
    report.totalMissingAux = missingAuxTotal;
    report.wallSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - wallStart).count();
    return report;
}

} // namespace UnifiedTiming
