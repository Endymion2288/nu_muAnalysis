/**
 * Stage 231 — Env A C++17 3-Tier Self-Framing xAOD Target Indexer (`Design A1`)
 * (`s231_xaod_target_indexer.cxx`)
 *
 * Locates exact `(file_guid, local_idx, orig_global_entry_idx)` of target events across
 * Run-3 FASER xAOD files (`2022/r0021`, `2023/r0021`, `2024/r0022`, `2025/p0014`, `2026/p0015`)
 * WITHOUT loading Athena dictionaries or stepping non-target events in Python:
 *   - Tier 1 Endpoint Probe (O(1), 2 baskets/file): decodes `xAOD::EventAuxInfo_v3` self-framing
 *     `AuxInfoBase` bytecount header directly from `TBasket::GetBufferRef()->Buffer()`
 *     (`k = 4 + (rd_be32(buf + pos) & ~0x40000000u)`, `run = rd_be32(pos + k)`, `ev = rd_be64(pos + k + 4)`).
 *     Prunes non-overlapping files in 2 basket reads (<1 KB).
 *   - Tier 1A (O(1) direct probe): consecutive segments `(evL - ev0) == (nEnt - 1)` jump directly
 *     to `guess = tgt - ev0` and verify `(run == expected_run && ev == tgt)`.
 *   - Tier 1B (O(log B) basket binary search): monotonic segments with DAQ gaps.
 *   - Tier 2 (Fail-closed `TTreeCache(16 MB)` full-branch linear fallback): automatically invoked
 *     on any non-monotonic file, any missed in-range target, `--force-tier2`, or whole-job cross-segment
 *     recall sweep (`!partial_slice`). Drops baskets every 64 reads for O(1) RAM.
 *
 * Emits atomically:
 *   1. `--out-collection`    : ROOT `TTree("POOLCollectionTree")` with single `"Token/C"` branch
 *                              (`[DB=<GUID>][CNT=POOLContainer(DataHeader)][CLID=...][TECH=...][OID=<OID_HI>-<LOCAL_IDX_16HEX>]`)
 *                              where `(oid.second >> 32) == 0` triggers Athena's O(1) `RootTreeIndexContainer` fast path.
 *   2. `--out-catalog`       : Official POOL XML `PoolFileCatalog.xml` mapping each matched `<GUID>` -> XRootD URL.
 *   3. `--out-enriched-json` : Enriched target JSON (`event_ids`, `stream_tags`, `global_idx_map`,
 *                              `n_events_total_input`, `n_targets_input`, `n_targets_matched`, `first_matched_url`).
 *   4. `--out-summary-json`  : Compact indexing telemetry & audit counters.
 *
 * STRICT INVARIANTS:
 *   - Strictly single-core (NO `ROOT::EnableImplicitMT`), strict IEEE-754, ZERO Athena dependencies.
 *   - Fail-closed on unopenable xAODs (3 XRootD retries), missing `##Params`/`##Links` metadata,
 *     or any unmatched target in whole-job mode (`exit 6`).
 *   - `--partial-slice` allows `0 <= n_targets_matched <= n_targets_input` while preserving 100% per-file recall.
 */

#include "ScannerIoUtils.h"

#include <Compression.h>
#include <TBasket.h>
#include <TBranch.h>
#include <TBuffer.h>
#include <TError.h>
#include <TFile.h>
#include <TLeaf.h>
#include <TLeafC.h>
#include <TTree.h>

#include <nlohmann/json.hpp>

#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

using json = nlohmann::json;

constexpr uint32_t kByteCountMask = 0x40000000u;
constexpr Long64_t kTier2CacheBytes = 16LL * 1024LL * 1024LL;
constexpr int kOpenMaxAttempts = 3;
constexpr int kOpenBackoffSec = 2;

inline uint32_t rdBe32(const unsigned char* p) noexcept {
    return (static_cast<uint32_t>(p[0]) << 24) |
           (static_cast<uint32_t>(p[1]) << 16) |
           (static_cast<uint32_t>(p[2]) << 8)  |
           static_cast<uint32_t>(p[3]);
}

inline uint64_t rdBe64(const unsigned char* p) noexcept {
    return (static_cast<uint64_t>(rdBe32(p)) << 32) |
           static_cast<uint64_t>(rdBe32(p + 4));
}

struct TmpFileCleanup {
    std::filesystem::path path;
    bool active{true};
    ~TmpFileCleanup() {
        if (active) {
            std::error_code ec;
            std::filesystem::remove(path, ec);
        }
    }
};

std::filesystem::path makeTmpSibling(const std::filesystem::path& target) {
    const auto parent = target.parent_path();
    const auto fname = ".tmp_" + std::to_string(static_cast<long>(::getpid())) + "_" +
                       target.filename().string();
    return parent.empty() ? std::filesystem::path(fname) : (parent / fname);
}

void ensureParentDir(const std::filesystem::path& p) {
    const auto parent = p.parent_path();
    if (!parent.empty()) {
        std::filesystem::create_directories(parent);
    }
}

void writeTextAtomic(const std::filesystem::path& outPath, const std::string& content) {
    ensureParentDir(outPath);
    const auto tmpPath = makeTmpSibling(outPath);
    TmpFileCleanup guard{tmpPath, true};
    {
        std::ofstream ofs(tmpPath, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            throw std::runtime_error("Cannot open temp file for write: " + tmpPath.string());
        }
        ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
        ofs.flush();
        ofs.close();
        if (!ofs) {
            throw std::runtime_error("Write/close failure on temp file: " + tmpPath.string());
        }
    }
    std::filesystem::rename(tmpPath, outPath);
    guard.active = false;
}

std::string xmlEscape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (char c : s) {
        switch (c) {
            case '&':  out += "&amp;";  break;
            case '"':  out += "&quot;"; break;
            case '<':  out += "&lt;";   break;
            case '>':  out += "&gt;";   break;
            case '\'': out += "&apos;"; break;
            default:   out.push_back(c); break;
        }
    }
    return out;
}

// Extract substring inside `[KEY=<value>]` from a POOL metadata string
std::string extractBracketTag(const std::string& s, const std::string& key) {
    const std::string needle = "[" + key + "=";
    const auto pos = s.find(needle);
    if (pos == std::string::npos) return {};
    const auto valStart = pos + needle.size();
    const auto valEnd = s.find(']', valStart);
    if (valEnd == std::string::npos || valEnd <= valStart) return {};
    return s.substr(valStart, valEnd - valStart);
}

std::unique_ptr<TFile> openRootWithRetry(const std::string& url) {
    for (int attempt = 1; attempt <= kOpenMaxAttempts; ++attempt) {
        std::unique_ptr<TFile> tf(TFile::Open(url.c_str(), "READ"));
        if (tf && !tf->IsZombie() && tf->IsOpen()) {
            return tf;
        }
        if (attempt < kOpenMaxAttempts) {
            std::cerr << "[s231_xaod_target_indexer] WARN: TFile::Open attempt " << attempt
                      << "/" << kOpenMaxAttempts << " failed for " << url
                      << "; retrying in " << kOpenBackoffSec << "s...\n";
            std::this_thread::sleep_for(std::chrono::seconds(kOpenBackoffSec));
        }
    }
    throw std::runtime_error("Failed to open xAOD ROOT file after " +
                             std::to_string(kOpenMaxAttempts) + " attempts: " + url);
}

// Decode (runNumber, eventNumber) directly from uncompressed TBasket buffer (NEVER bk->GetBuffer()!)
bool decodeEntryFromBasket(TBasket* bk, Int_t localInBasket, uint32_t& runOut, uint64_t& evOut) noexcept {
    if (!bk) return false;
    const Int_t nev = bk->GetNevBuf();
    if (localInBasket < 0 || localInBasket >= nev) return false;
    TBuffer* bufRef = bk->GetBufferRef();
    if (!bufRef) return false;
    const char* rawBuf = bufRef->Buffer();
    if (!rawBuf) return false;
    const Int_t bufSize = bufRef->BufferSize();
    const Int_t lastByte = bk->GetLast();
    const Int_t* offs = bk->GetEntryOffset();
    int64_t pos64 = 0;
    int64_t end64 = 0;
    if (offs) {
        pos64 = static_cast<int64_t>(offs[localInBasket]);
        end64 = (localInBasket + 1 < nev) ? static_cast<int64_t>(offs[localInBasket + 1])
                                          : static_cast<int64_t>(lastByte);
    } else {
        const int64_t esz = static_cast<int64_t>(bk->GetNevBufSize());
        if (esz <= 0) return false;
        pos64 = static_cast<int64_t>(bk->GetKeylen()) + static_cast<int64_t>(localInBasket) * esz;
        end64 = pos64 + esz;
    }
    if (pos64 < 0 || end64 <= pos64 || end64 > static_cast<int64_t>(bufSize)) return false;
    if (end64 - pos64 < 16LL) return false;

    const auto* p = reinterpret_cast<const unsigned char*>(rawBuf + pos64);
    const uint32_t rawHdr = rdBe32(p);
    if ((rawHdr & kByteCountMask) == 0u) return false;
    const uint32_t k = 4u + (rawHdr & ~kByteCountMask);
    if (k < 4u || static_cast<int64_t>(k) + 12LL > (end64 - pos64)) return false;

    runOut = rdBe32(p + k);
    evOut = rdBe64(p + k + 4u);
    return true;
}

Int_t computeActiveBaskets(TBranch* br, Long64_t nEnt) {
    if (!br) return 0;
    const Int_t wb = br->GetWriteBasket();
    const Long64_t* be = br->GetBasketEntry();
    if (!be || wb <= 0) return 0;
    Int_t nb = 0;
    while (nb < wb && be[nb] < nEnt) {
        ++nb;
    }
    return nb;
}

Int_t findBasketForEntry(const Long64_t* be, Int_t actualNb, Long64_t localIdx) noexcept {
    if (!be || actualNb <= 0 || localIdx < 0) return -1;
    const Long64_t* it = std::upper_bound(be, be + actualNb, localIdx);
    const Int_t b = static_cast<Int_t>(it - be) - 1;
    return (b >= 0 && b < actualNb) ? b : -1;
}

struct PoolFileMeta {
    std::string guid;
    std::string clid;
    std::string tech;
    std::string oidHi;
};

PoolFileMeta readPoolFileMeta(TFile* tf, const std::string& url) {
    PoolFileMeta meta{};

    // 1. Read GUID from `##Params` (keep LAST non-empty `[NAME=FID][VALUE=<GUID>]`, matching Athena DbDatabaseObj.cpp:447)
    auto* tParams = tf->Get<TTree>("##Params");
    if (!tParams) {
        throw std::runtime_error("Missing '##Params' TTree in xAOD: " + url);
    }
    TBranch* brP = tParams->GetBranch("db_string");
    auto* leafP = brP ? dynamic_cast<TLeafC*>(brP->GetLeaf("db_string")) : nullptr;
    if (!brP || !leafP) {
        throw std::runtime_error("Missing 'db_string' TLeafC in '##Params' for: " + url);
    }
    const Long64_t nP = tParams->GetEntries();
    for (Long64_t i = 0; i < nP; ++i) {
        if (brP->GetEntry(i) <= 0) continue;
        const char* cs = leafP->GetValueString();
        if (!cs) continue;
        const std::string s(cs);
        if (s.find("[NAME=FID]") != std::string::npos) {
            const std::string val = extractBracketTag(s, "VALUE");
            if (!val.empty()) {
                meta.guid = val;
            }
        }
    }
    if (meta.guid.empty()) {
        throw std::runtime_error("Failed to extract FID GUID from '##Params' in: " + url);
    }

    // 2. Read local DataHeader CLID, TECH, OID_HI from `##Links`
    //    Require local DB (`00000000-...` or `meta.guid`) and `OID_LO == FFFFFFFFFFFFFFFF`
    //    (matching Athena DbDatabaseObj.cpp:404,739 so external back-navigation links cannot match).
    auto* tLinks = tf->Get<TTree>("##Links");
    if (!tLinks) {
        throw std::runtime_error("Missing '##Links' TTree in xAOD: " + url);
    }
    TBranch* brL = tLinks->GetBranch("db_string");
    auto* leafL = brL ? dynamic_cast<TLeafC*>(brL->GetLeaf("db_string")) : nullptr;
    if (!brL || !leafL) {
        throw std::runtime_error("Missing 'db_string' TLeafC in '##Links' for: " + url);
    }
    const Long64_t nL = tLinks->GetEntries();
    for (Long64_t i = 0; i < nL; ++i) {
        if (brL->GetEntry(i) <= 0) continue;
        const char* cs = leafL->GetValueString();
        if (!cs) continue;
        const std::string s(cs);
        if (s.find("[CNT=POOLContainer(DataHeader)]") != std::string::npos) {
            const std::string db = extractBracketTag(s, "DB");
            const bool isLocalDb = (db == "00000000-0000-0000-0000-000000000000" || db == meta.guid);
            if (!isLocalDb) continue;
            const std::string oidFull = extractBracketTag(s, "OID");
            const auto dash = oidFull.find('-');
            if (dash == std::string::npos || dash == 0 || dash + 1 >= oidFull.size()) continue;
            const std::string oidHi = oidFull.substr(0, dash);
            const std::string oidLo = oidFull.substr(dash + 1);
            if (oidLo != "FFFFFFFFFFFFFFFF") continue;
            const std::string clid = extractBracketTag(s, "CLID");
            const std::string tech = extractBracketTag(s, "TECH");
            if (!clid.empty() && !tech.empty() && !oidHi.empty()) {
                meta.clid = clid;
                meta.tech = tech;
                meta.oidHi = oidHi;
                break;
            }
        }
    }
    if (meta.clid.empty() || meta.tech.empty() || meta.oidHi.empty()) {
        throw std::runtime_error("Failed to extract local POOLContainer(DataHeader) CLID/TECH/OID_HI from '##Links' in: " + url);
    }
    return meta;
}

std::string formatPoolToken(const PoolFileMeta& meta, Long64_t localIdx) {
    if (localIdx < 0) {
        throw std::runtime_error("Negative local_idx encountered when formatting POOL token");
    }
    const uint64_t uIdx = static_cast<uint64_t>(localIdx);
    if ((uIdx >> 32) != 0ULL) {
        throw std::runtime_error("local_idx >= 2^32 breaks Athena RootTreeIndexContainer fast path: " +
                                 std::to_string(uIdx));
    }
    char loBuf[32];
    std::snprintf(loBuf, sizeof(loBuf), "%016llX", static_cast<unsigned long long>(uIdx));
    std::string tok;
    tok.reserve(180);
    tok += "[DB=";
    tok += meta.guid;
    tok += "][CNT=POOLContainer(DataHeader)][CLID=";
    tok += meta.clid;
    tok += "][TECH=";
    tok += meta.tech;
    tok += "][OID=";
    tok += meta.oidHi;
    tok += "-";
    tok += loBuf;
    tok += "]";
    return tok;
}

struct FileHit {
    Long64_t localIdx{0};
    uint64_t evId{0};
    uint8_t tier{0}; // 1=Tier1A, 2=Tier1B, 3=Tier2
};

struct CommittedHit {
    size_t fileIdx{0};
    Long64_t localIdx{0};
    Long64_t globalIdx{0};
    uint64_t evId{0};
    std::string token;
};

struct CatalogEntry {
    size_t firstFileIdx{0};
    std::string guid;
    std::string url;
};

// Tier 2 fail-closed full-branch TTreeCache(16 MB) linear scan (O(1) RAM via DropBaskets every 64 baskets)
void scanFileTier2(TTree* ct,
                   TBranch* br,
                   const Long64_t* be,
                   Int_t actualNb,
                   Long64_t nEnt,
                   uint32_t expectedRun,
                   const std::unordered_set<uint64_t>& wantedSet,
                   const std::string& url,
                   std::vector<FileHit>& hitsOut,
                   uint64_t& basketsReadCounter) {
    hitsOut.clear();
    if (wantedSet.empty() || actualNb <= 0 || nEnt <= 0) return;

    ct->SetCacheSize(kTier2CacheBytes);
    ct->AddBranchToCache(br, kTRUE);
    ct->StopCacheLearningPhase();

    for (Int_t b = 0; b < actualNb; ++b) {
        TBasket* bk = br->GetBasket(b);
        ++basketsReadCounter;
        if (!bk) {
            throw std::runtime_error("Tier-2 failed to load EventInfoAux. basket " +
                                     std::to_string(b) + " in: " + url);
        }
        const Int_t nev = bk->GetNevBuf();
        const Long64_t baseEntry = be[b];
        const Long64_t nextEntry = (b + 1 < actualNb) ? be[b + 1] : nEnt;
        const Long64_t expectedNev = nextEntry - baseEntry;
        if (baseEntry < 0 || expectedNev < 0 || static_cast<Long64_t>(nev) < expectedNev) {
            throw std::runtime_error(
                "Tier-2 basket entry-count mismatch on basket " + std::to_string(b) +
                " (nev=" + std::to_string(nev) + ", expected=" + std::to_string(expectedNev) +
                ") in: " + url);
        }
        for (Int_t li = 0; li < nev; ++li) {
            const Long64_t gLocal = baseEntry + li;
            if (gLocal >= nEnt) break;
            uint32_t rr = 0u;
            uint64_t ee = 0ULL;
            if (!decodeEntryFromBasket(bk, li, rr, ee)) {
                throw std::runtime_error(
                    "Tier-2 failed to decode EventInfoAux. entry " + std::to_string(gLocal) +
                    " (basket " + std::to_string(b) + ", li=" + std::to_string(li) +
                    ") in: " + url);
            }
            if (rr == expectedRun && wantedSet.count(ee)) {
                hitsOut.push_back(FileHit{gLocal, ee, 3u});
            }
        }
        if (((b + 1) % 64) == 0) {
            br->DropBaskets("all");
        }
    }
    br->DropBaskets("all");
}

struct CliArgs {
    uint32_t expectedRun{0u};
    std::string inputsList;
    std::string targetEventsJson;
    std::string outCollection;
    std::string outCatalog;
    std::string outEnrichedJson;
    std::string outSummaryJson;
    bool partialSlice{false};
    bool forceTier2{false};
};

std::vector<std::string> readInputsList(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        throw std::runtime_error("Cannot open --inputs-list: " + path);
    }
    std::vector<std::string> urls;
    std::string line;
    while (std::getline(ifs, line)) {
        const auto pos = line.find_first_not_of(" \t\r\n");
        if (pos == std::string::npos || line[pos] == '#') continue;
        const auto end = line.find_last_not_of(" \t\r\n");
        urls.push_back(ScannerIo::normalizeEosToXrootd(line.substr(pos, end - pos + 1)));
    }
    if (urls.empty()) {
        throw std::runtime_error("Empty --inputs-list: " + path);
    }
    return urls;
}

uint32_t parseStrictRunNumber(const std::string& s) {
    if (s.empty()) {
        throw std::invalid_argument("Invalid --expected-run: empty string");
    }
    for (unsigned char ch : s) {
        if (ch < '0' || ch > '9') {
            throw std::invalid_argument("Invalid --expected-run (must be unsigned decimal integer): " + s);
        }
    }
    size_t idx = 0;
    const unsigned long long v = std::stoull(s, &idx, 10);
    if (idx != s.size() || v == 0ULL ||
        v > static_cast<unsigned long long>(std::numeric_limits<uint32_t>::max())) {
        throw std::invalid_argument("Invalid --expected-run (must be uint32 > 0): " + s);
    }
    return static_cast<uint32_t>(v);
}

CliArgs parseArgs(int argc, char** argv) {
    CliArgs a;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need = [&](const std::string& flag) -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument("Missing value for " + flag);
            return argv[++i];
        };
        if (arg == "--expected-run") {
            a.expectedRun = parseStrictRunNumber(need(arg));
        } else if (arg == "--inputs-list") {
            a.inputsList = need(arg);
        } else if (arg == "--target-events-json") {
            a.targetEventsJson = need(arg);
        } else if (arg == "--out-collection") {
            a.outCollection = need(arg);
        } else if (arg == "--out-catalog") {
            a.outCatalog = need(arg);
        } else if (arg == "--out-enriched-json") {
            a.outEnrichedJson = need(arg);
        } else if (arg == "--out-summary-json") {
            a.outSummaryJson = need(arg);
        } else if (arg == "--partial-slice") {
            a.partialSlice = true;
        } else if (arg == "--force-tier2") {
            a.forceTier2 = true;
        } else if (arg == "--help" || arg == "-h") {
            std::cerr << "Usage: " << argv[0]
                      << " --expected-run <uint32> --inputs-list <txt> --target-events-json <json>"
                      << " --out-collection <coll.root> --out-catalog <PoolFileCatalog.xml>"
                      << " --out-enriched-json <indexed.json> --out-summary-json <summary.json>"
                      << " [--partial-slice] [--force-tier2]\n";
            std::exit(0);
        } else {
            throw std::invalid_argument("Unknown argument: " + arg);
        }
    }
    if (a.expectedRun == 0u || a.inputsList.empty() || a.targetEventsJson.empty() ||
        a.outCollection.empty() || a.outCatalog.empty() ||
        a.outEnrichedJson.empty() || a.outSummaryJson.empty()) {
        throw std::invalid_argument(
            "Missing mandatory argument(s): require --expected-run, --inputs-list, --target-events-json, "
            "--out-collection, --out-catalog, --out-enriched-json, --out-summary-json");
    }
    return a;
}

void writePoolCollectionAtomic(const std::filesystem::path& outPath, const std::vector<std::string>& tokens) {
    ensureParentDir(outPath);
    const auto tmpPath = makeTmpSibling(outPath);
    TmpFileCleanup guard{tmpPath, true};
    {
        // Explicit ZLIB-1 (101) for 100% Env C Calypso / Athena 24.0.41 ROOT 6.28 compatibility
        const int zlib1 = ROOT::CompressionSettings(ROOT::RCompressionSetting::EAlgorithm::kZLIB, 1);
        std::unique_ptr<TFile> outF(TFile::Open(tmpPath.c_str(), "RECREATE", "", zlib1));
        if (!outF || outF->IsZombie()) {
            throw std::runtime_error("Cannot create ExplicitROOT collection file: " + tmpPath.string());
        }
        auto* tree = new TTree("POOLCollectionTree", "Stage 231 ExplicitROOT target collection");
        char tokenBuf[512] = {};
        tree->Branch("Token", tokenBuf, "Token/C");
        for (const auto& tok : tokens) {
            if (tok.size() >= sizeof(tokenBuf)) {
                throw std::runtime_error("POOL Token exceeds 511-byte buffer: " + tok);
            }
            std::memcpy(tokenBuf, tok.c_str(), tok.size() + 1);
            tree->Fill();
        }
        outF->cd();
        const Int_t bytesWritten = tree->Write();
        if (bytesWritten <= 0 || outF->TestBit(TFile::kWriteError)) {
            throw std::runtime_error("Failed to write POOLCollectionTree to: " + tmpPath.string());
        }
        outF->Close();
        if (outF->TestBit(TFile::kWriteError)) {
            throw std::runtime_error("Write error while closing POOLCollectionTree: " + tmpPath.string());
        }
    }
    std::filesystem::rename(tmpPath, outPath);
    guard.active = false;
}

void writePoolCatalogAtomic(const std::filesystem::path& outPath,
                            const std::vector<CatalogEntry>& catalogEntries) {
    std::ostringstream oss;
    oss << "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"no\" ?>\n"
        << "<!-- Edited By POOL -->\n"
        << "<!DOCTYPE POOLFILECATALOG SYSTEM \"InMemory\">\n"
        << "<POOLFILECATALOG>\n";
    for (const auto& entry : catalogEntries) {
        oss << "  <File ID=\"" << xmlEscape(entry.guid) << "\">\n"
            << "    <physical>\n"
            << "      <pfn filetype=\"ROOT_All\" name=\"" << xmlEscape(entry.url) << "\"/>\n"
            << "    </physical>\n"
            << "    <logical/>\n"
            << "  </File>\n";
    }
    oss << "</POOLFILECATALOG>\n";
    writeTextAtomic(outPath, oss.str());
}

struct FileRecord {
    size_t fileIdx{0};
    std::string url;
    Long64_t nEnt{0};
    Long64_t cumOffset{0};
    bool tier2Scanned{false};
    bool skippedO1{false};
};

} // namespace

int main(int argc, char** argv) {
    try {
        const auto tStart = std::chrono::steady_clock::now();
        const CliArgs args = parseArgs(argc, argv);

        // Silence noisy missing-xAOD-dictionary warnings while keeping real errors visible
        gErrorIgnoreLevel = kError;
        ScannerIo::configureOptimalXrootdIo();

        const std::vector<std::string> inputUrls = readInputsList(args.inputsList);

        // Parse target events JSON
        json tgtJson;
        {
            std::ifstream ifs(args.targetEventsJson);
            if (!ifs.is_open()) {
                throw std::runtime_error("Cannot open --target-events-json: " + args.targetEventsJson);
            }
            tgtJson = json::parse(ifs);
        }
        if (!tgtJson.is_object() || !tgtJson.contains("event_ids") || !tgtJson.at("event_ids").is_array()) {
            throw std::runtime_error("Malformed --target-events-json: missing 'event_ids' array");
        }

        std::unordered_set<uint64_t> targetSet;
        std::vector<uint64_t> sortedTargets;
        sortedTargets.reserve(tgtJson.at("event_ids").size());
        for (const auto& item : tgtJson.at("event_ids")) {
            uint64_t ev = 0ULL;
            if (item.is_number_unsigned()) {
                ev = item.get<uint64_t>();
            } else if (item.is_number_integer()) {
                const int64_t sv = item.get<int64_t>();
                if (sv < 0) {
                    throw std::runtime_error("Negative event_id in 'event_ids': " + std::to_string(sv));
                }
                ev = static_cast<uint64_t>(sv);
            } else {
                throw std::runtime_error("Non-integer entry in 'event_ids'");
            }
            if (targetSet.insert(ev).second) {
                sortedTargets.push_back(ev);
            }
        }
        std::sort(sortedTargets.begin(), sortedTargets.end());

        std::unordered_map<std::string, json> inputStreamTags;
        if (tgtJson.contains("stream_tags") && tgtJson.at("stream_tags").is_object()) {
            for (auto it = tgtJson.at("stream_tags").begin(); it != tgtJson.at("stream_tags").end(); ++it) {
                inputStreamTags[it.key()] = it.value();
            }
        }

        std::vector<FileRecord> fileRecs;
        fileRecs.reserve(inputUrls.size());

        std::unordered_set<uint64_t> matchedEvSet;
        std::vector<CommittedHit> committedHits;
        std::vector<CatalogEntry> catalogEntries;
        std::unordered_map<std::string, std::string> seenGuidToUrl;
        std::unordered_set<size_t> matchedFileIndices;

        Long64_t cumTotalEntries = 0;
        uint64_t nFilesSkippedO1 = 0ULL;
        uint64_t nFilesTier2 = 0ULL;
        uint64_t nHitsTier1A = 0ULL;
        uint64_t nHitsTier1B = 0ULL;
        uint64_t nHitsTier2 = 0ULL;
        uint64_t nBasketsRead = 0ULL;

        auto commitFileHits = [&](TFile* tf,
                                  size_t fileIdx,
                                  const std::string& url,
                                  Long64_t cumOffset,
                                  std::vector<FileHit>& fileHits) {
            if (fileHits.empty()) return;
            std::sort(fileHits.begin(), fileHits.end(),
                      [](const FileHit& a, const FileHit& b) {
                          if (a.localIdx != b.localIdx) return a.localIdx < b.localIdx;
                          return a.evId < b.evId;
                      });
            std::vector<FileHit> uniqueHits;
            uniqueHits.reserve(fileHits.size());
            for (const auto& h : fileHits) {
                if (matchedEvSet.count(h.evId)) {
                    std::cerr << "[s231_xaod_target_indexer] WARN: duplicate target event_id="
                              << h.evId << " in " << url << " (keeping first occurrence)\n";
                    continue;
                }
                matchedEvSet.insert(h.evId);
                uniqueHits.push_back(h);
            }
            if (uniqueHits.empty()) return;

            const PoolFileMeta meta = readPoolFileMeta(tf, url);
            auto guidIt = seenGuidToUrl.find(meta.guid);
            if (guidIt == seenGuidToUrl.end()) {
                seenGuidToUrl.emplace(meta.guid, url);
                catalogEntries.push_back(CatalogEntry{fileIdx, meta.guid, url});
            } else if (guidIt->second != url) {
                throw std::runtime_error("POOL GUID conflict: same GUID " + meta.guid +
                                         " mapped to different URLs (" + guidIt->second +
                                         " vs " + url + ")");
            }
            matchedFileIndices.insert(fileIdx);
            for (const auto& h : uniqueHits) {
                committedHits.push_back(CommittedHit{
                    fileIdx,
                    h.localIdx,
                    cumOffset + h.localIdx,
                    h.evId,
                    formatPoolToken(meta, h.localIdx)
                });
                if (h.tier == 1u) ++nHitsTier1A;
                else if (h.tier == 2u) ++nHitsTier1B;
                else ++nHitsTier2;
            }
        };

        // ── Pass 1: 3-Tier Fast Scan over All Input xAOD Files ──
        for (size_t fileIdx = 0; fileIdx < inputUrls.size(); ++fileIdx) {
            const std::string& url = inputUrls[fileIdx];
            std::unique_ptr<TFile> tf = openRootWithRetry(url);
            auto* ct = tf->Get<TTree>("CollectionTree");
            if (!ct) {
                throw std::runtime_error("Missing 'CollectionTree' in xAOD: " + url);
            }
            const Long64_t nEnt = ct->GetEntries();
            const Long64_t cumOffset = cumTotalEntries;
            cumTotalEntries += nEnt;

            FileRecord rec{fileIdx, url, nEnt, cumOffset, false, false};
            if (nEnt <= 0 || sortedTargets.empty()) {
                fileRecs.push_back(rec);
                continue;
            }

            TBranch* br = ct->GetBranch("EventInfoAux.");
            if (!br) {
                throw std::runtime_error("Missing 'EventInfoAux.' branch in CollectionTree for: " + url);
            }
            const Int_t actualNb = computeActiveBaskets(br, nEnt);
            const Long64_t* be = br->GetBasketEntry();
            if (actualNb <= 0 || !be) {
                throw std::runtime_error("Invalid basket table on 'EventInfoAux.' for: " + url);
            }

            std::vector<FileHit> fileHits;
            bool needTier2 = args.forceTier2;

            if (!needTier2) {
                // Tier 1 Endpoint Probe (2 basket reads: basket 0 and basket actualNb - 1)
                TBasket* bk0 = br->GetBasket(0);
                ++nBasketsRead;
                uint32_t r0 = 0u, rL = 0u;
                uint64_t ev0 = 0ULL, evL = 0ULL;
                const bool ok0 = decodeEntryFromBasket(bk0, 0, r0, ev0);

                TBasket* bkL = (actualNb == 1) ? bk0 : br->GetBasket(actualNb - 1);
                if (actualNb != 1) ++nBasketsRead;
                const Long64_t diffLast = (nEnt - 1) - be[actualNb - 1];
                const bool okL = (diffLast >= 0 && diffLast <= std::numeric_limits<Int_t>::max()) &&
                                 decodeEntryFromBasket(bkL, static_cast<Int_t>(diffLast), rL, evL);

                const bool monoOk = ok0 && okL &&
                                    (r0 == args.expectedRun) &&
                                    (rL == args.expectedRun) &&
                                    (evL >= ev0);
                if (!monoOk) {
                    needTier2 = true;
                } else {
                    auto itLo = std::lower_bound(sortedTargets.begin(), sortedTargets.end(), ev0);
                    auto itHi = std::upper_bound(sortedTargets.begin(), sortedTargets.end(), evL);
                    if (itLo == itHi) {
                        rec.skippedO1 = true;
                        ++nFilesSkippedO1;
                    } else {
                        const bool consecutive = ((evL - ev0) == static_cast<uint64_t>(nEnt - 1));
                        bool anyInRangeMissed = false;
                        uint64_t basketsSinceDrop = 0ULL;

                        for (auto it = itLo; it != itHi; ++it) {
                            const uint64_t tgt = *it;
                            if (matchedEvSet.count(tgt)) continue;
                            bool found = false;

                            // Tier 1A: O(1) direct consecutive index jump
                            if (consecutive) {
                                const Long64_t guess = static_cast<Long64_t>(tgt - ev0);
                                const Int_t b = findBasketForEntry(be, actualNb, guess);
                                if (b >= 0) {
                                    TBasket* bk = br->GetBasket(b);
                                    ++nBasketsRead;
                                    ++basketsSinceDrop;
                                    uint32_t rr = 0u;
                                    uint64_t ee = 0ULL;
                                    const Long64_t diff1A = guess - be[b];
                                    if (diff1A >= 0 && diff1A <= std::numeric_limits<Int_t>::max() &&
                                        decodeEntryFromBasket(bk, static_cast<Int_t>(diff1A), rr, ee) &&
                                        rr == args.expectedRun && ee == tgt) {
                                        fileHits.push_back(FileHit{guess, tgt, 1u});
                                        found = true;
                                    }
                                }
                            }

                            // Tier 1B: O(log B) basket binary search
                            // Note: ROOT 6.38 recycles a single TBasket* in-place across GetBasket() calls,
                            // so we track (lastLoadedB, lastLoadedBk) and reload candB whenever candB != lastLoadedB.
                            if (!found) {
                                Int_t lo = 0;
                                Int_t hi = actualNb - 1;
                                Int_t candB = -1;
                                Int_t lastLoadedB = -1;
                                TBasket* lastLoadedBk = nullptr;
                                bool bsearchFailed = false;
                                while (lo <= hi) {
                                    const Int_t mid = lo + (hi - lo) / 2;
                                    TBasket* bkM = br->GetBasket(mid);
                                    lastLoadedB = mid;
                                    lastLoadedBk = bkM;
                                    ++nBasketsRead;
                                    ++basketsSinceDrop;
                                    uint32_t rM = 0u;
                                    uint64_t evM = 0ULL;
                                    if (!decodeEntryFromBasket(bkM, 0, rM, evM) || rM != args.expectedRun) {
                                        bsearchFailed = true;
                                        break;
                                    }
                                    if (evM == tgt) {
                                        candB = mid;
                                        break;
                                    }
                                    if (evM < tgt) {
                                        candB = mid;
                                        lo = mid + 1;
                                    } else {
                                        hi = mid - 1;
                                    }
                                }
                                if (!bsearchFailed && candB >= 0) {
                                    TBasket* bkC = (candB == lastLoadedB && lastLoadedBk != nullptr)
                                                       ? lastLoadedBk
                                                       : br->GetBasket(candB);
                                    if (candB != lastLoadedB || lastLoadedBk == nullptr) {
                                        ++nBasketsRead;
                                        ++basketsSinceDrop;
                                    }
                                    if (bkC) {
                                        const Int_t nev = bkC->GetNevBuf();
                                        const Long64_t baseE = be[candB];
                                        for (Int_t li = 0; li < nev; ++li) {
                                            if (baseE + li >= nEnt) break;
                                            uint32_t rr = 0u;
                                            uint64_t ee = 0ULL;
                                            if (decodeEntryFromBasket(bkC, li, rr, ee) &&
                                                rr == args.expectedRun && ee == tgt) {
                                                fileHits.push_back(FileHit{baseE + li, tgt, 2u});
                                                found = true;
                                                break;
                                            }
                                        }
                                    }
                                }
                            }

                            if (!found) {
                                anyInRangeMissed = true;
                                break;
                            }
                            if (basketsSinceDrop >= 64ULL) {
                                br->DropBaskets("all");
                                basketsSinceDrop = 0ULL;
                            }
                        }

                        if (anyInRangeMissed) {
                            fileHits.clear();
                            needTier2 = true;
                        }
                    }
                }
            }

            if (needTier2) {
                br->DropBaskets("all");
                scanFileTier2(ct, br, be, actualNb, nEnt, args.expectedRun,
                              targetSet, url, fileHits, nBasketsRead);
                rec.tier2Scanned = true;
                ++nFilesTier2;
            }

            commitFileHits(tf.get(), fileIdx, url, cumOffset, fileHits);
            fileRecs.push_back(rec);
        }

        // ── Pass 2 (Whole-Job Recall Guard ONLY when !partial_slice and any target still unmatched!) ──
        if (!args.partialSlice && matchedEvSet.size() < targetSet.size()) {
            std::unordered_set<uint64_t> remaining;
            for (uint64_t ev : sortedTargets) {
                if (!matchedEvSet.count(ev)) remaining.insert(ev);
            }
            std::cerr << "[s231_xaod_target_indexer] INFO: whole-job Tier-2 recall pass for "
                      << remaining.size() << " unmatched target(s) across un-scanned files...\n";
            for (auto& rec : fileRecs) {
                if (remaining.empty()) break;
                if (rec.tier2Scanned || rec.nEnt <= 0) continue;
                std::unique_ptr<TFile> tf = openRootWithRetry(rec.url);
                auto* ct = tf->Get<TTree>("CollectionTree");
                TBranch* br = ct ? ct->GetBranch("EventInfoAux.") : nullptr;
                if (!ct || !br) {
                    throw std::runtime_error("Missing CollectionTree/EventInfoAux. on recall pass: " + rec.url);
                }
                const Int_t actualNb = computeActiveBaskets(br, rec.nEnt);
                const Long64_t* be = br->GetBasketEntry();
                if (actualNb <= 0 || !be) {
                    throw std::runtime_error("Invalid basket table on recall pass for: " + rec.url);
                }
                std::vector<FileHit> fileHits;
                scanFileTier2(ct, br, be, actualNb, rec.nEnt, args.expectedRun,
                              remaining, rec.url, fileHits, nBasketsRead);
                if (rec.skippedO1) {
                    rec.skippedO1 = false;
                    if (nFilesSkippedO1 > 0ULL) --nFilesSkippedO1;
                }
                rec.tier2Scanned = true;
                ++nFilesTier2;
                commitFileHits(tf.get(), rec.fileIdx, rec.url, rec.cumOffset, fileHits);
                for (const auto& h : fileHits) {
                    remaining.erase(h.evId);
                }
            }
            if (matchedEvSet.size() < targetSet.size()) {
                std::cerr << "[s231_xaod_target_indexer] FATAL RECALL FAILURE: matched "
                          << matchedEvSet.size() << "/" << targetSet.size()
                          << " targets (expected_run=" << args.expectedRun << "). Missing event_ids:";
                int shown = 0;
                for (uint64_t ev : sortedTargets) {
                    if (!matchedEvSet.count(ev)) {
                        std::cerr << " " << ev;
                        if (++shown >= 20) {
                            std::cerr << " ...";
                            break;
                        }
                    }
                }
                std::cerr << "\n";
                return 6;
            }
        }

        // Canonical deterministic ordering by (fileIdx, localIdx) guarantees sequential Athena reads
        // and exact byte-for-byte parity between Tier-1(+Pass-2) and --force-tier2.
        std::sort(committedHits.begin(), committedHits.end(),
                  [](const CommittedHit& a, const CommittedHit& b) {
                      if (a.fileIdx != b.fileIdx) return a.fileIdx < b.fileIdx;
                      if (a.localIdx != b.localIdx) return a.localIdx < b.localIdx;
                      return a.evId < b.evId;
                  });
        std::sort(catalogEntries.begin(), catalogEntries.end(),
                  [](const CatalogEntry& a, const CatalogEntry& b) {
                      return a.firstFileIdx < b.firstFileIdx;
                  });

        std::vector<std::string> poolTokens;
        poolTokens.reserve(committedHits.size());
        json outEventIds = json::array();
        json outStreamTags = json::object();
        json outGlobalIdxMap = json::object();
        for (const auto& ch : committedHits) {
            poolTokens.push_back(ch.token);
            outEventIds.push_back(ch.evId);
            const std::string evKey = std::to_string(ch.evId);
            outGlobalIdxMap[evKey] = ch.globalIdx;
            auto stIt = inputStreamTags.find(evKey);
            if (stIt != inputStreamTags.end()) {
                outStreamTags[evKey] = stIt->second;
            }
        }
        const std::string firstMatchedUrl = committedHits.empty()
                                                ? std::string{}
                                                : inputUrls[committedHits.front().fileIdx];
        const uint64_t nFilesMatched = static_cast<uint64_t>(matchedFileIndices.size());

        // ── Atomic Emission of All 4 Outputs ──
        writePoolCollectionAtomic(std::filesystem::path(args.outCollection), poolTokens);
        writePoolCatalogAtomic(std::filesystem::path(args.outCatalog), catalogEntries);

        json enriched = {
            {"event_ids", outEventIds},
            {"stream_tags", outStreamTags},
            {"global_idx_map", outGlobalIdxMap},
            {"n_events_total_input", cumTotalEntries},
            {"n_targets_input", sortedTargets.size()},
            {"n_targets_matched", committedHits.size()},
            {"first_matched_url", firstMatchedUrl}
        };
        writeTextAtomic(std::filesystem::path(args.outEnrichedJson), enriched.dump(2) + "\n");

        const double wallSec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tStart).count();
        json summary = {
            {"tool", "s231_xaod_target_indexer"},
            {"expected_run", args.expectedRun},
            {"partial_slice", args.partialSlice},
            {"force_tier2", args.forceTier2},
            {"n_input_files", inputUrls.size()},
            {"n_files_matched", nFilesMatched},
            {"n_files_skipped_o1", nFilesSkippedO1},
            {"n_files_tier2", nFilesTier2},
            {"n_events_total_input", cumTotalEntries},
            {"n_targets_input", sortedTargets.size()},
            {"n_targets_matched", committedHits.size()},
            {"n_hits_tier1a", nHitsTier1A},
            {"n_hits_tier1b", nHitsTier1B},
            {"n_hits_tier2", nHitsTier2},
            {"n_baskets_read", nBasketsRead},
            {"first_matched_url", firstMatchedUrl},
            {"out_collection", args.outCollection},
            {"out_catalog", args.outCatalog},
            {"out_enriched_json", args.outEnrichedJson},
            {"wall_seconds", wallSec}
        };
        writeTextAtomic(std::filesystem::path(args.outSummaryJson), summary.dump(2) + "\n");

        std::cout << "[s231_xaod_target_indexer] DONE run=" << args.expectedRun
                  << " files=" << inputUrls.size()
                  << " matched_files=" << nFilesMatched
                  << " skipped_o1=" << nFilesSkippedO1
                  << " tier2_files=" << nFilesTier2
                  << " matched_targets=" << committedHits.size() << "/" << sortedTargets.size()
                  << " baskets=" << nBasketsRead
                  << " wall=" << wallSec << "s\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[s231_xaod_target_indexer] FATAL: " << e.what() << "\n";
        return 1;
    }
}
