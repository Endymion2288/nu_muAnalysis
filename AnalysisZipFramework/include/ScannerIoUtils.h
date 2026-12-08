#ifndef SCANNER_IO_UTILS_H
#define SCANNER_IO_UTILS_H

#include <Compression.h>
#include <TBranch.h>
#include <TChain.h>
#include <TEnv.h>
#include <TFile.h>
#include <TLeaf.h>
#include <TObjArray.h>
#include <TTree.h>

#include <cctype>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace ScannerIo {

inline constexpr Long64_t kDefaultTreeCacheBytes = 64LL * 1024 * 1024; // 64 MB

/**
 * Configures ROOT's global TEnv settings for optimal sparse XRootD/EOS I/O.
 * Intentionally leaves XRD_READAHEAD untouched to avoid sparse ReadV amplification.
 */
inline void configureOptimalXrootdIo() {
    if (gEnv) {
        gEnv->SetValue("TFile.AsyncPrefetching", 1);
        gEnv->SetValue("TFile.ReadCache", 1);
    }
}

/**
 * Maps local CERN EOS FUSE paths to canonical XRootD URLs for faster sparse reads:
 *   /eos/experiment/...       -> root://eospublic.cern.ch//eos/experiment/...
 *   /eos/home-<c>/<user>/...  -> root://eoshome-<c>.cern.ch//eos/user/<c>/<user>/...
 *   /eos/user/<c>/<user>/...  -> root://eoshome-<c>.cern.ch//eos/user/<c>/<user>/...
 * Paths that already use a URL scheme (root://, http://, https://) or non-EOS local
 * filesystem paths are returned unmodified.
 */
inline std::string normalizeEosToXrootd(const std::string& path) {
    if (path.empty()) return path;
    if (path.rfind("root://", 0) == 0 ||
        path.rfind("http://", 0) == 0 ||
        path.rfind("https://", 0) == 0) {
        return path;
    }
    if (path.rfind("/eos/experiment/", 0) == 0) {
        return "root://eospublic.cern.ch/" + path;
    }
    if (path.rfind("/eos/home-", 0) == 0 && path.size() >= 12 && path[11] == '/') {
        const char letter = static_cast<char>(std::tolower(static_cast<unsigned char>(path[10])));
        if (std::isalpha(static_cast<unsigned char>(letter))) {
            return std::string("root://eoshome-") + letter + ".cern.ch//eos/user/" +
                   letter + path.substr(11);
        }
    }
    if (path.rfind("/eos/user/", 0) == 0) {
        if (path.size() >= 12 && path[11] == '/') {
            const char letter = static_cast<char>(std::tolower(static_cast<unsigned char>(path[10])));
            if (std::isalpha(static_cast<unsigned char>(letter))) {
                return std::string("root://eoshome-") + letter + ".cern.ch/" + path;
            }
        }
        return "root://eosuser.cern.ch/" + path;
    }
    return path;
}

/**
 * Configures TTreeCache (64 MB default) on a TTree or TChain.
 * - When `activeBranches` is non-empty: adds ONLY existing branches from `activeBranches`
 *   via AddBranchToCache(..., kTRUE) and stops the learning phase immediately.
 * - When `activeBranches` is empty: sets the cache size and uses a short 10-entry
 *   learning phase so RDataFrame / TTreeReader auto-learns the exact active branch set.
 */
inline void configureTreeCache(TTree* tree,
                               const std::vector<std::string>& activeBranches,
                               Long64_t cacheBytes = kDefaultTreeCacheBytes) {
    if (!tree) return;
    if (auto* chain = dynamic_cast<TChain*>(tree)) {
        if (!chain->GetTree() && chain->GetListOfFiles() && chain->GetListOfFiles()->GetEntries() > 0) {
            chain->LoadTree(0);
        }
    }
    tree->SetCacheSize(cacheBytes);
    if (activeBranches.empty()) {
        tree->SetCacheLearnEntries(10);
        return;
    }
    for (const auto& b : activeBranches) {
        if (!b.empty() && tree->GetBranch(b.c_str()) != nullptr) {
            tree->AddBranchToCache(b.c_str(), kTRUE);
        }
    }
    tree->StopCacheLearningPhase();
}

/**
 * Fast compiled branch type query directly via TTree::GetBranch + TBranch::GetClassName /
 * TLeaf::GetTypeName (ZERO Cling JIT / RDataFrame probeDf overhead).
 */
inline std::string getBranchTypeNameFast(TTree* tree,
                                         const std::string& branchName,
                                         const std::string& defaultType = "") {
    if (!tree || branchName.empty()) return defaultType;
    TBranch* br = tree->GetBranch(branchName.c_str());
    if (!br) return defaultType;
    const char* cls = br->GetClassName();
    if (cls && cls[0] != '\0') {
        return std::string(cls);
    }
    TLeaf* leaf = br->GetLeaf(branchName.c_str());
    if (!leaf) {
        if (TObjArray* leaves = br->GetListOfLeaves(); leaves && leaves->GetEntries() > 0) {
            leaf = static_cast<TLeaf*>(leaves->At(0));
        }
    }
    if (leaf && leaf->GetTypeName() && leaf->GetTypeName()[0] != '\0') {
        return std::string(leaf->GetTypeName());
    }
    return defaultType;
}

inline bool isUnsignedTypeName(const std::string& typeName) {
    return typeName.find("unsigned") != std::string::npos ||
           typeName.find("uint") != std::string::npos ||
           typeName.find("UInt") != std::string::npos ||
           typeName.find("ULong") != std::string::npos ||
           typeName.find("UShort") != std::string::npos;
}

struct FastSchemaProbe {
    std::unordered_set<std::string> branches;
    std::unordered_map<std::string, std::string> branchTypes;

    bool has(const std::string& name) const {
        return branches.count(name) > 0;
    }

    std::string typeOf(const std::string& name, const std::string& fallback = "") const {
        auto it = branchTypes.find(name);
        if (it == branchTypes.end() || it->second.empty()) return fallback;
        return it->second;
    }
};

/**
 * Fast, zero-JIT schema inspection for a TTree: collects all top-level branch names and
 * resolves the exact ROOT/C++ type string for each requested branch via TBranch/TLeaf.
 */
inline FastSchemaProbe probeSchemaFast(TTree* tree,
                                       const std::vector<std::string>& typedBranches = {}) {
    FastSchemaProbe out;
    if (!tree) return out;
    if (TObjArray* blist = tree->GetListOfBranches()) {
        const int nB = blist->GetEntries();
        out.branches.reserve(static_cast<size_t>(nB) * 2u + 16u);
        for (int i = 0; i < nB; ++i) {
            if (auto* obj = blist->At(i)) {
                out.branches.insert(obj->GetName());
            }
        }
    }
    for (const auto& bname : typedBranches) {
        if (out.branches.count(bname) > 0) {
            out.branchTypes.emplace(bname, getBranchTypeNameFast(tree, bname));
        }
    }
    return out;
}

/**
 * Reads the first positive `run` value from a TTree using direct TBranch::GetEntry
 * (zero Cling JIT), restoring branch addresses afterward. Returns 0 if none found.
 */
inline int readFirstPositiveRunFast(TTree* tree, Long64_t maxScanEntries = 2048) {
    if (!tree) return 0;
    TBranch* br = tree->GetBranch("run");
    if (!br) return 0;
    const Long64_t nEnt = tree->GetEntries();
    if (nEnt <= 0) return 0;

    const std::string rType = getBranchTypeNameFast(tree, "run", "Int_t");
    const bool isU32 = (rType == "UInt_t" || rType == "unsigned int");
    const bool isI64 = (rType == "Long64_t" || rType == "long long");
    const bool isU64 = (rType == "ULong64_t" || rType == "unsigned long long");

    Int_t rI32 = 0;
    UInt_t rU32 = 0;
    Long64_t rI64 = 0;
    ULong64_t rU64 = 0;
    if (isU32)      br->SetAddress(&rU32);
    else if (isI64) br->SetAddress(&rI64);
    else if (isU64) br->SetAddress(&rU64);
    else            br->SetAddress(&rI32);

    int found = 0;
    const Long64_t nLim = (maxScanEntries > 0 && nEnt > maxScanEntries) ? maxScanEntries : nEnt;
    for (Long64_t e = 0; e < nLim; ++e) {
        if (br->GetEntry(e) <= 0) continue;
        long long val = 0;
        if (isU32)      val = static_cast<long long>(rU32);
        else if (isI64) val = static_cast<long long>(rI64);
        else if (isU64) val = static_cast<long long>(rU64);
        else            val = static_cast<long long>(rI32);
        if (val > 0) {
            found = static_cast<int>(val);
            break;
        }
    }
    br->ResetAddress();
    return found;
}

inline int zstd3CompressionSettings() noexcept {
    return ROOT::CompressionSettings(ROOT::RCompressionSetting::EAlgorithm::kZSTD, 3);
}

/**
 * Opens a portable ROOT TTree output file compressed with kZSTD level 3 (503).
 * Strictly uses TFile/TTree (never RNTuple) for 100% ROOT 6.38 + uproot 5.6 compatibility.
 */
inline std::unique_ptr<TFile> openOutputRootZstd3(const std::string& path) {
    std::unique_ptr<TFile> f(TFile::Open(path.c_str(), "RECREATE", "", zstd3CompressionSettings()));
    if (!f || f->IsZombie()) {
        throw std::runtime_error("Cannot create ZSTD-3 ROOT output file: " + path);
    }
    return f;
}

} // namespace ScannerIo

#endif // SCANNER_IO_UTILS_H
