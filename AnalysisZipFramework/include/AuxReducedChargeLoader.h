#ifndef AUX_REDUCED_CHARGE_LOADER_H
#define AUX_REDUCED_CHARGE_LOADER_H

#include "ScannerIoUtils.h"
#include "TimingBlindingGuard.h"

#include <TChain.h>
#include <TFile.h>
#include <TObjArray.h>
#include <TROOT.h>
#include <TTree.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace AuxReducedCharge {

/**
 * Compact flat row for sorted 96-bit (uint32_t run, uint64_t eventID) auxiliary
 * reduced-charge lookup. Preserves exact BCID, per-layer metadata flags, and
 * fail-closed duplicate-key conflict state.
 */
struct AuxLookupRow {
    uint64_t eventID{0ull};
    uint32_t run{0u};
    float q0{std::numeric_limits<float>::quiet_NaN()};
    float q1{std::numeric_limits<float>::quiet_NaN()};
    uint32_t flags0{0u};
    uint32_t flags1{0u};
    uint16_t bcid{0xFFFFu};
    bool hasMetaFlags{false};
    bool duplicateConflict{false};

    bool operator<(const AuxLookupRow& o) const noexcept {
        return (run != o.run) ? (run < o.run) : (eventID < o.eventID);
    }
};

struct AuxLookupTable {
    std::vector<AuxLookupRow> rows;
    std::size_t nTotalEntriesRead{0};
    std::size_t nDuplicateKeys{0};
    bool anyHasBcid{false};
    bool anyHasMetaFlags{false};
    std::string firstEventType;

    bool empty() const noexcept { return rows.empty(); }
    std::size_t size() const noexcept { return rows.size(); }

    const AuxLookupRow* find(uint32_t run, uint64_t eventID) const noexcept {
        AuxLookupRow key;
        key.run = run;
        key.eventID = eventID;
        const auto it = std::lower_bound(rows.begin(), rows.end(), key);
        if (it != rows.end() && it->run == run && it->eventID == eventID) {
            return &(*it);
        }
        return nullptr;
    }

    static bool isBcidMismatch(int physBcid, const AuxLookupRow& row) noexcept {
        return (physBcid >= 0 && physBcid < 3564 && row.bcid != 0xFFFFu &&
                static_cast<uint16_t>(physBcid) != row.bcid);
    }

    /**
     * Canonical TimingOK reference-station validity check across all Run 3 eras:
     *   - 2022-2024 (run < 18500): Ben Wilson waveform files use Veto2 + Preshower0/1.
     *   - 2025-2026 (run >= 18500): raw_reduced_charge_dumper uses Veto2 -> Preshower0/1 -> Timing0..3,
     *     skipping broken Preshower localtime on 2025/p0013 runs (19413..20142 without native redQ).
     */
    static bool evaluateTimingOK(uint32_t run,
                                 bool brokenPsP0013,
                                 bool v20Good,
                                 bool v21Good,
                                 bool ps0Good,
                                 bool ps1Good,
                                 bool trigGood) noexcept {
        if (run < 18500u) {
            return v20Good || v21Good || ps0Good || ps1Good;
        }
        return v20Good || v21Good || trigGood || (!brokenPsP0013 && (ps0Good || ps1Good));
    }

    /**
     * Multi-threaded loader reading all aux ROOT files with a 64 MB TTreeCache per file,
     * normalizing EOS paths to XRootD, sorting into a compact flat vector, and marking
     * duplicate (run, eventID) keys fail-closed (q0=q1=NaN, kDuplicateKey set).
     */
    static AuxLookupTable load(const std::vector<std::string>& auxFiles,
                               int requestedThreads = 1,
                               const std::string& treeName = "tree",
                               Long64_t cacheBytes = ScannerIo::kDefaultTreeCacheBytes) {
        AuxLookupTable table;
        if (auxFiles.empty()) return table;

        std::vector<std::string> resolvedFiles;
        resolvedFiles.reserve(auxFiles.size());
        for (const auto& rawPath : auxFiles) {
            const std::string openPath = ScannerIo::normalizeEosToXrootd(rawPath);
            if (openPath.find_first_of("*?[") != std::string::npos) {
                TChain tmp(treeName.c_str());
                tmp.Add(openPath.c_str());
                TObjArray* flist = tmp.GetListOfFiles();
                const int nAdded = flist ? flist->GetEntries() : 0;
                if (nAdded <= 0) {
                    throw std::runtime_error("Aux wildcard pattern matched 0 files: " + rawPath);
                }
                for (int k = 0; k < nAdded; ++k) {
                    if (auto* elem = flist->At(k)) {
                        const char* title = elem->GetTitle();
                        if (title && title[0] != '\0') {
                            resolvedFiles.emplace_back(ScannerIo::normalizeEosToXrootd(title));
                        }
                    }
                }
            } else {
                resolvedFiles.push_back(openPath);
            }
        }
        if (resolvedFiles.empty()) {
            throw std::runtime_error("No aux ROOT files resolved.");
        }

        const std::size_t nThreads = std::min<std::size_t>(
            resolvedFiles.size(),
            static_cast<std::size_t>(std::max(1, std::min(requestedThreads, 16))));
        if (nThreads > 1) {
            ROOT::EnableThreadSafety();
        }

        struct ThreadOut {
            std::vector<AuxLookupRow> rows;
            std::size_t nRead{0};
            bool hasBcid{false};
            bool hasFlags{false};
            std::string eventType;
        };

        std::atomic<std::size_t> nextIdx{0};
        std::vector<ThreadOut> perThread(nThreads);
        std::exception_ptr firstErr;
        std::mutex errMtx;

        auto worker = [&](std::size_t tid) {
            try {
                auto& local = perThread[tid];
                while (true) {
                    const std::size_t i = nextIdx.fetch_add(1, std::memory_order_relaxed);
                    if (i >= resolvedFiles.size()) break;
                    const std::string& openPath = resolvedFiles[i];
                    std::unique_ptr<TFile> tf(TFile::Open(openPath.c_str(), "READ"));
                    if (!tf || tf->IsZombie()) {
                        throw std::runtime_error("Cannot open aux ROOT file: " + openPath);
                    }
                    auto* tree = tf->Get<TTree>(treeName.c_str());
                    if (!tree) {
                        throw std::runtime_error("Missing '" + treeName + "' in aux ROOT file: " + openPath);
                    }

                    std::vector<std::string> activeBranches = {
                        "run", "event", "myVetoNu0_rawCharge35", "myVetoNu1_rawCharge35"
                    };
                    tree->SetBranchStatus("*", 0);
                    for (const auto& b : activeBranches) {
                        if (!tree->GetBranch(b.c_str())) {
                            throw std::runtime_error("Missing branch '" + b + "' in aux ROOT file: " + openPath);
                        }
                        tree->SetBranchStatus(b.c_str(), 1);
                    }

                    const bool hasAuxBcid = (tree->GetBranch("rc_bcid") != nullptr);
                    const bool hasAuxFlags = (tree->GetBranch("rc_flags_vn0") != nullptr &&
                                              tree->GetBranch("rc_flags_vn1") != nullptr);
                    if (hasAuxBcid) {
                        tree->SetBranchStatus("rc_bcid", 1);
                        activeBranches.emplace_back("rc_bcid");
                        local.hasBcid = true;
                    }
                    if (hasAuxFlags) {
                        tree->SetBranchStatus("rc_flags_vn0", 1);
                        tree->SetBranchStatus("rc_flags_vn1", 1);
                        activeBranches.emplace_back("rc_flags_vn0");
                        activeBranches.emplace_back("rc_flags_vn1");
                        local.hasFlags = true;
                    }

                    ScannerIo::configureTreeCache(tree, activeBranches, cacheBytes);

                    const std::string runType = ScannerIo::getBranchTypeNameFast(tree, "run", "Int_t");
                    const std::string evtType = ScannerIo::getBranchTypeNameFast(tree, "event", "Int_t");
                    if (local.eventType.empty()) local.eventType = evtType;

                    const bool runIsU32 = (runType == "UInt_t" || runType == "unsigned int");
                    enum class EvtKind { I32, U32, I64, U64 } evtKind = EvtKind::I32;
                    if (evtType == "ULong64_t" || evtType == "unsigned long long" || evtType == "ULong_t") {
                        evtKind = EvtKind::U64;
                    } else if (evtType == "Long64_t" || evtType == "long long" || evtType == "Long_t") {
                        evtKind = EvtKind::I64;
                    } else if (evtType == "UInt_t" || evtType == "unsigned int") {
                        evtKind = EvtKind::U32;
                    } else if (evtType == "Int_t" || evtType == "int") {
                        evtKind = EvtKind::I32;
                    } else {
                        throw std::runtime_error("Unsupported aux 'event' branch type '" + evtType + "' in: " + openPath);
                    }

                    enum class BcidKind { U16, I16, U32, I32 } bcidKind = BcidKind::U16;
                    if (hasAuxBcid) {
                        const std::string bcType = ScannerIo::getBranchTypeNameFast(tree, "rc_bcid", "UShort_t");
                        if (bcType == "UShort_t" || bcType == "unsigned short") bcidKind = BcidKind::U16;
                        else if (bcType == "Short_t" || bcType == "short")      bcidKind = BcidKind::I16;
                        else if (bcType == "UInt_t" || bcType == "unsigned int") bcidKind = BcidKind::U32;
                        else                                                    bcidKind = BcidKind::I32;
                    }

                    Int_t rI32 = 0;
                    UInt_t rU32 = 0;
                    Int_t eI32 = 0;
                    UInt_t eU32 = 0;
                    Long64_t eI64 = 0;
                    ULong64_t eU64 = 0;
                    Float_t q0 = std::numeric_limits<Float_t>::quiet_NaN();
                    Float_t q1 = std::numeric_limits<Float_t>::quiet_NaN();
                    UShort_t bcU16 = 0xFFFFu;
                    Short_t bcI16 = -1;
                    UInt_t bcU32 = 0xFFFFu;
                    Int_t bcI32 = -1;
                    UInt_t auxFlags0 = 0u;
                    UInt_t auxFlags1 = 0u;

                    if (runIsU32) tree->SetBranchAddress("run", &rU32);
                    else          tree->SetBranchAddress("run", &rI32);

                    switch (evtKind) {
                        case EvtKind::U64: tree->SetBranchAddress("event", &eU64); break;
                        case EvtKind::I64: tree->SetBranchAddress("event", &eI64); break;
                        case EvtKind::U32: tree->SetBranchAddress("event", &eU32); break;
                        case EvtKind::I32: tree->SetBranchAddress("event", &eI32); break;
                    }
                    tree->SetBranchAddress("myVetoNu0_rawCharge35", &q0);
                    tree->SetBranchAddress("myVetoNu1_rawCharge35", &q1);

                    if (hasAuxBcid) {
                        switch (bcidKind) {
                            case BcidKind::U16: tree->SetBranchAddress("rc_bcid", &bcU16); break;
                            case BcidKind::I16: tree->SetBranchAddress("rc_bcid", &bcI16); break;
                            case BcidKind::U32: tree->SetBranchAddress("rc_bcid", &bcU32); break;
                            case BcidKind::I32: tree->SetBranchAddress("rc_bcid", &bcI32); break;
                        }
                    }
                    if (hasAuxFlags) {
                        tree->SetBranchAddress("rc_flags_vn0", &auxFlags0);
                        tree->SetBranchAddress("rc_flags_vn1", &auxFlags1);
                    }

                    const Long64_t nEnt = tree->GetEntries();
                    if (nEnt > 0) {
                        local.rows.reserve(local.rows.size() + static_cast<std::size_t>(nEnt));
                        for (Long64_t e = 0; e < nEnt; ++e) {
                            if (tree->GetEntry(e) <= 0) continue;
                            ++local.nRead;
                            const uint32_t rk = runIsU32 ? static_cast<uint32_t>(rU32) : static_cast<uint32_t>(rI32);
                            uint64_t ek = 0ull;
                            switch (evtKind) {
                                case EvtKind::U64: ek = static_cast<uint64_t>(eU64); break;
                                case EvtKind::I64: ek = static_cast<uint64_t>(eI64); break;
                                case EvtKind::U32: ek = static_cast<uint64_t>(eU32); break;
                                case EvtKind::I32: ek = static_cast<uint64_t>(static_cast<uint32_t>(eI32)); break;
                            }
                            uint16_t bcVal = 0xFFFFu;
                            if (hasAuxBcid) {
                                switch (bcidKind) {
                                    case BcidKind::U16: bcVal = static_cast<uint16_t>(bcU16); break;
                                    case BcidKind::I16: bcVal = (bcI16 >= 0 && bcI16 < 3564) ? static_cast<uint16_t>(bcI16) : static_cast<uint16_t>(0xFFFFu); break;
                                    case BcidKind::U32: bcVal = (bcU32 < 3564u) ? static_cast<uint16_t>(bcU32) : static_cast<uint16_t>(0xFFFFu); break;
                                    case BcidKind::I32: bcVal = (bcI32 >= 0 && bcI32 < 3564) ? static_cast<uint16_t>(bcI32) : static_cast<uint16_t>(0xFFFFu); break;
                                }
                            }
                            AuxLookupRow row;
                            row.eventID = ek;
                            row.run = rk;
                            row.q0 = q0;
                            row.q1 = q1;
                            row.flags0 = hasAuxFlags ? static_cast<uint32_t>(auxFlags0) : 0u;
                            row.flags1 = hasAuxFlags ? static_cast<uint32_t>(auxFlags1) : 0u;
                            row.bcid = bcVal;
                            row.hasMetaFlags = hasAuxFlags;
                            row.duplicateConflict = false;
                            local.rows.push_back(row);
                        }
                    }
                    tree->ResetBranchAddresses();
                }
            } catch (...) {
                std::lock_guard<std::mutex> lk(errMtx);
                if (!firstErr) firstErr = std::current_exception();
            }
        };

        if (nThreads == 1) {
            worker(0);
        } else {
            std::vector<std::thread> pool;
            pool.reserve(nThreads);
            for (std::size_t t = 0; t < nThreads; ++t) pool.emplace_back(worker, t);
            for (auto& th : pool) th.join();
        }
        if (firstErr) std::rethrow_exception(firstErr);

        std::size_t totalRows = 0;
        for (const auto& tOut : perThread) {
            totalRows += tOut.rows.size();
            table.nTotalEntriesRead += tOut.nRead;
            table.anyHasBcid = table.anyHasBcid || tOut.hasBcid;
            table.anyHasMetaFlags = table.anyHasMetaFlags || tOut.hasFlags;
            if (table.firstEventType.empty() && !tOut.eventType.empty()) {
                table.firstEventType = tOut.eventType;
            }
        }
        table.rows.reserve(totalRows);
        for (auto& tOut : perThread) {
            table.rows.insert(table.rows.end(), tOut.rows.begin(), tOut.rows.end());
            std::vector<AuxLookupRow>().swap(tOut.rows);
        }

        std::sort(table.rows.begin(), table.rows.end());
        if (!table.rows.empty()) {
            std::size_t outIdx = 0;
            for (std::size_t i = 1; i < table.rows.size(); ++i) {
                if (table.rows[i].run == table.rows[outIdx].run &&
                    table.rows[i].eventID == table.rows[outIdx].eventID) {
                    // Fail-closed: NEVER silently overwrite duplicate (run, eventID) aux keys
                    ++table.nDuplicateKeys;
                    table.rows[outIdx].duplicateConflict = true;
                    table.rows[outIdx].q0 = std::numeric_limits<float>::quiet_NaN();
                    table.rows[outIdx].q1 = std::numeric_limits<float>::quiet_NaN();
                    table.rows[outIdx].flags0 |= ReducedChargePolicy::kDuplicateKey;
                    table.rows[outIdx].flags1 |= ReducedChargePolicy::kDuplicateKey;
                } else {
                    ++outIdx;
                    if (outIdx != i) table.rows[outIdx] = table.rows[i];
                }
            }
            table.rows.resize(outIdx + 1);
        }
        return table;
    }
};

} // namespace AuxReducedCharge

#endif // AUX_REDUCED_CHARGE_LOADER_H
