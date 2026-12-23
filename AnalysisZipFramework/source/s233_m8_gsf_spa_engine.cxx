// =============================================================================
// Stage 233 Module 2A CLI Engine: s233_m8_gsf_spa_engine.cxx
//   - Guarded by #ifdef S233_BUILD_STANDALONE so root CMakeLists.txt GLOB_RECURSE
//     over source/*.cxx never encounters a duplicate main().
//   - Runs strictly in Env A (LCG_109, -O3 -fno-fast-math -ffp-contract=off,
//     OMP_NUM_THREADS=1, ROOT::DisableImplicitMT()).
//   - Reads Schema 23301 ROOT micro-vault (`s233_wafer_frames` + `s233_rich_ift`).
//   - Hard-enforces S233Blinding::assertSchema23301NoRedQ (Gate A2),
//     S233Blinding::assertExactMlCtx14Allowlist (Gate A3, ZERO cl_time_bin!), and
//     S233Blinding::verifyStoredRowSafe7View (Gate A1, NoRedQBlindingGuard-v3.2).
//   - Applies NaN-safe ALL-track 7-view (M8_GsfSpa + M9_Hybrid) FP64/FP32 RAM
//     blinding firewall on run > 17230 colliding non-W1/W2 Data before any output
//     byte is written.
//   - Supports:
//       * Full M8 (M8a GSF + M8b Marked-Poisson/SPA-BP + M8c Tracklet/Gx2)
//       * --export-ml-dataset / --export-ml-ctx <out_ctx.npz> (14 Context-Only
//         Tier-1 features + 5-class truth + compact geomEdge5 + seed4)
//       * --ml-log-odds-npz / --ml-logodds-npz <scores.npz> --gamma <g>
//         (M9-Hybrid continuous homotopy, 0-ULP identical to M8 when gamma == 0!)
//       * Level-B 6-DOF alignment & GSF_Moliere_Shape systematic knobs!
// =============================================================================

#ifdef S233_BUILD_STANDALONE

#include "S233BlindingAndIdGuard.h"
#include "S233M8GsfSpaCore.h"

#include <TBranch.h>
#include <TFile.h>
#include <TObjArray.h>
#include <TROOT.h>
#include <TTree.h>

#include <zlib.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

template <typename T>
void bindRequiredBranch(TTree* tree, const char* name, T* addr) {
    if (!tree->GetBranch(name)) {
        throw std::runtime_error(std::string("Missing required Schema 23301 branch: ") + name);
    }
    tree->SetBranchStatus(name, 1);
    const Int_t rc = tree->SetBranchAddress(name, addr);
    if (rc < 0) {
        throw std::runtime_error(std::string("SetBranchAddress failed for branch: ") + name);
    }
}

template <typename T>
bool bindOptionalBranch(TTree* tree, const char* name, T* addr) {
    if (!tree->GetBranch(name)) return false;
    tree->SetBranchStatus(name, 1);
    const Int_t rc = tree->SetBranchAddress(name, addr);
    if (rc < 0) {
        throw std::runtime_error(std::string("SetBranchAddress failed for optional branch: ") + name);
    }
    return true;
}

inline double maxPropagateNaN(double a, double b) noexcept {
    if (!std::isfinite(a) || !std::isfinite(b)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return (a >= b) ? a : b;
}

// -----------------------------------------------------------------------------
// Standard Compressed NumPy .npz Writer (zlib raw DEFLATE + ZIP64 + .npy v1.0)
// -----------------------------------------------------------------------------
class NpzWriter {
public:
    explicit NpzWriter(const std::string& finalPath)
        : m_finalPath(finalPath), m_tmpPath(finalPath + ".s233.tmp") {
        m_ofs.open(m_tmpPath, std::ios::binary | std::ios::trunc);
        if (!m_ofs.is_open()) {
            throw std::runtime_error("Failed to open temporary .npz file: " + m_tmpPath);
        }
    }

    template <typename T>
    void addArray1D(const std::string& name, const std::vector<T>& data, const char* dtypeDescr) {
        const std::string shapeStr = "(" + std::to_string(data.size()) + ",)";
        const void* ptr = data.empty() ? nullptr : static_cast<const void*>(data.data());
        const size_t nBytes = data.size() * sizeof(T);
        writeEntry(name + ".npy", dtypeDescr, shapeStr, ptr, nBytes);
    }

    template <typename T>
    void addArray1DAndRelease(const std::string& name, std::vector<T>& data, const char* dtypeDescr) {
        addArray1D(name, data, dtypeDescr);
        std::vector<T>().swap(data);
    }

    template <typename T>
    void addArray2DAndRelease(const std::string& name, std::vector<T>& flatData,
                              size_t nRows, size_t nCols, const char* dtypeDescr) {
        if (flatData.size() != nRows * nCols) {
            throw std::runtime_error("2D array size mismatch for " + name);
        }
        const std::string shapeStr = "(" + std::to_string(nRows) + ", " + std::to_string(nCols) + ")";
        const void* ptr = flatData.empty() ? nullptr : static_cast<const void*>(flatData.data());
        const size_t nBytes = flatData.size() * sizeof(T);
        writeEntry(name + ".npy", dtypeDescr, shapeStr, ptr, nBytes);
        std::vector<T>().swap(flatData);
    }

    template <typename T>
    void addScalar(const std::string& name, T val, const char* dtypeDescr) {
        writeEntry(name + ".npy", dtypeDescr, "()", static_cast<const void*>(&val), sizeof(T));
    }

    void finalize() {
        const uint64_t cdOffset64 = m_offset;
        uint64_t cdSize64 = 0ULL;
        bool needZip64Eocd = (cdOffset64 >= 0xFFFFFFFFULL) || (m_entries.size() >= 0xFFFFu);

        for (const auto& e : m_entries) {
            const bool eNeedZ64 = (e.uncompSize >= 0xFFFFFFFFULL) ||
                                  (e.compSize >= 0xFFFFFFFFULL) ||
                                  (e.localOffset >= 0xFFFFFFFFULL);
            if (eNeedZ64) needZip64Eocd = true;

            std::vector<uint8_t> z64Extra;
            if (eNeedZ64) {
                appendU16(z64Extra, 0x0001u);
                appendU16(z64Extra, 24u);
                appendU64(z64Extra, e.uncompSize);
                appendU64(z64Extra, e.compSize);
                appendU64(z64Extra, e.localOffset);
            }

            writeU32(0x02014b50u);
            writeU16(eNeedZ64 ? 45u : 20u);
            writeU16(eNeedZ64 ? 45u : 20u);
            writeU16(0u);
            writeU16(e.method);
            writeU16(0u);
            writeU16(0u);
            writeU32(e.crc32);
            writeU32(eNeedZ64 ? 0xFFFFFFFFu : static_cast<uint32_t>(e.compSize));
            writeU32(eNeedZ64 ? 0xFFFFFFFFu : static_cast<uint32_t>(e.uncompSize));
            writeU16(static_cast<uint16_t>(e.filename.size()));
            writeU16(static_cast<uint16_t>(z64Extra.size()));
            writeU16(0u);
            writeU16(0u);
            writeU16(0u);
            writeU32(0u);
            writeU32(eNeedZ64 ? 0xFFFFFFFFu : static_cast<uint32_t>(e.localOffset));
            m_ofs.write(e.filename.data(), static_cast<std::streamsize>(e.filename.size()));
            if (!z64Extra.empty()) {
                m_ofs.write(reinterpret_cast<const char*>(z64Extra.data()),
                            static_cast<std::streamsize>(z64Extra.size()));
            }
            cdSize64 += 46ULL + e.filename.size() + z64Extra.size();
        }
        if (cdSize64 >= 0xFFFFFFFFULL) needZip64Eocd = true;

        if (needZip64Eocd) {
            const uint64_t z64EocdOffset = cdOffset64 + cdSize64;
            writeU32(0x06064b50u);
            writeU64(44ULL);
            writeU16(45u);
            writeU16(45u);
            writeU32(0u);
            writeU32(0u);
            writeU64(static_cast<uint64_t>(m_entries.size()));
            writeU64(static_cast<uint64_t>(m_entries.size()));
            writeU64(cdSize64);
            writeU64(cdOffset64);
            writeU32(0x07064b50u);
            writeU32(0u);
            writeU64(z64EocdOffset);
            writeU32(1u);
        }

        writeU32(0x06054b50u);
        writeU16(0u);
        writeU16(0u);
        writeU16(needZip64Eocd ? 0xFFFFu : static_cast<uint16_t>(m_entries.size()));
        writeU16(needZip64Eocd ? 0xFFFFu : static_cast<uint16_t>(m_entries.size()));
        writeU32(needZip64Eocd ? 0xFFFFFFFFu : static_cast<uint32_t>(cdSize64));
        writeU32(needZip64Eocd ? 0xFFFFFFFFu : static_cast<uint32_t>(cdOffset64));
        writeU16(0u);

        m_ofs.flush();
        m_ofs.close();
        if (!m_ofs.good() || m_ofs.fail()) {
            std::remove(m_tmpPath.c_str());
            throw std::runtime_error("I/O error flushing/closing .npz file: " + m_tmpPath);
        }
        if (std::rename(m_tmpPath.c_str(), m_finalPath.c_str()) != 0) {
            std::remove(m_tmpPath.c_str());
            throw std::runtime_error("Atomic rename failed: " + m_tmpPath + " -> " + m_finalPath);
        }
        m_finalized = true;
    }

    ~NpzWriter() {
        if (!m_finalized) {
            if (m_ofs.is_open()) m_ofs.close();
            std::remove(m_tmpPath.c_str());
        }
    }

private:
    struct ZipEntry {
        std::string filename;
        uint16_t method{8u};
        uint32_t crc32{0u};
        uint64_t compSize{0ULL};
        uint64_t uncompSize{0ULL};
        uint64_t localOffset{0ULL};
    };

    std::string m_finalPath;
    std::string m_tmpPath;
    std::ofstream m_ofs;
    uint64_t m_offset{0ULL};
    std::vector<ZipEntry> m_entries;
    bool m_finalized{false};

    static void appendU16(std::vector<uint8_t>& buf, uint16_t v) {
        buf.push_back(static_cast<uint8_t>(v & 0xFFu));
        buf.push_back(static_cast<uint8_t>((v >> 8u) & 0xFFu));
    }

    static void appendU64(std::vector<uint8_t>& buf, uint64_t v) {
        for (int b = 0; b < 8; ++b) {
            buf.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xFFu));
        }
    }

    void writeU16(uint16_t v) {
        const uint8_t b[2] = {static_cast<uint8_t>(v & 0xFFu),
                              static_cast<uint8_t>((v >> 8u) & 0xFFu)};
        m_ofs.write(reinterpret_cast<const char*>(b), 2);
    }

    void writeU32(uint32_t v) {
        const uint8_t b[4] = {
            static_cast<uint8_t>(v & 0xFFu),
            static_cast<uint8_t>((v >> 8u) & 0xFFu),
            static_cast<uint8_t>((v >> 16u) & 0xFFu),
            static_cast<uint8_t>((v >> 24u) & 0xFFu)
        };
        m_ofs.write(reinterpret_cast<const char*>(b), 4);
    }

    void writeU64(uint64_t v) {
        uint8_t b[8];
        for (int i = 0; i < 8; ++i) b[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xFFu);
        m_ofs.write(reinterpret_cast<const char*>(b), 8);
    }

    static std::vector<uint8_t> compressDeflateRaw(const std::vector<uint8_t>& hdr,
                                                   const uint8_t* rawPtr,
                                                   size_t rawBytes,
                                                   uint32_t& crcOut) {
        uLong crc = ::crc32(0L, Z_NULL, 0);
        crc = ::crc32(crc, hdr.data(), static_cast<uInt>(hdr.size()));

        z_stream zs{};
        if (deflateInit2(&zs, 5, Z_DEFLATED, -MAX_WBITS, 8, Z_DEFAULT_STRATEGY) != Z_OK) {
            throw std::runtime_error("zlib deflateInit2 failed");
        }

        std::vector<uint8_t> comp;
        comp.reserve(std::min<size_t>(hdr.size() + rawBytes / 2u + 1024u, 64u * 1024u * 1024u));
        std::array<uint8_t, 65536> outBuf{};

        auto pump = [&](const uint8_t* inPtr, size_t inLen, int flushMode) {
            size_t off = 0u;
            while (off < inLen || flushMode == Z_FINISH) {
                const size_t chunk = std::min<size_t>(inLen - off, 1u << 24);
                zs.next_in = const_cast<Bytef*>(inPtr + off);
                zs.avail_in = static_cast<uInt>(chunk);
                off += chunk;
                const int mode = (off >= inLen) ? flushMode : Z_NO_FLUSH;
                int rc = Z_OK;
                do {
                    zs.next_out = outBuf.data();
                    zs.avail_out = static_cast<uInt>(outBuf.size());
                    rc = deflate(&zs, mode);
                    if (rc != Z_OK && rc != Z_STREAM_END && rc != Z_BUF_ERROR) {
                        deflateEnd(&zs);
                        throw std::runtime_error("zlib deflate failed with rc=" + std::to_string(rc));
                    }
                    const size_t produced = outBuf.size() - zs.avail_out;
                    if (produced > 0u) {
                        comp.insert(comp.end(), outBuf.begin(), outBuf.begin() + produced);
                    }
                } while (zs.avail_out == 0u || (mode == Z_FINISH && rc != Z_STREAM_END));
                if (off >= inLen) break;
            }
        };

        if (rawBytes > 0u && rawPtr != nullptr) {
            size_t off = 0u;
            while (off < rawBytes) {
                const size_t chunk = std::min<size_t>(rawBytes - off, 1u << 24);
                crc = ::crc32(crc, rawPtr + off, static_cast<uInt>(chunk));
                off += chunk;
            }
            pump(hdr.data(), hdr.size(), Z_NO_FLUSH);
            pump(rawPtr, rawBytes, Z_FINISH);
        } else {
            pump(hdr.data(), hdr.size(), Z_FINISH);
        }

        deflateEnd(&zs);
        crcOut = static_cast<uint32_t>(crc);
        return comp;
    }

    void writeEntry(const std::string& filename, const char* dtypeDescr,
                    const std::string& shapeStr, const void* rawPtr, size_t rawBytes) {
        std::string dict = std::string("{'descr': '") + dtypeDescr +
                           "', 'fortran_order': False, 'shape': " + shapeStr + ", }";
        const size_t baseLen = 10u + dict.size() + 1u;
        const size_t pad = (64u - (baseLen % 64u)) % 64u;
        dict.append(pad, ' ');
        dict.push_back('\n');

        std::vector<uint8_t> npyHeader(10u + dict.size(), 0u);
        npyHeader[0] = 0x93u;
        npyHeader[1] = 'N';
        npyHeader[2] = 'U';
        npyHeader[3] = 'M';
        npyHeader[4] = 'P';
        npyHeader[5] = 'Y';
        npyHeader[6] = 1u;
        npyHeader[7] = 0u;
        const uint16_t hLen = static_cast<uint16_t>(dict.size());
        npyHeader[8] = static_cast<uint8_t>(hLen & 0xFFu);
        npyHeader[9] = static_cast<uint8_t>((hLen >> 8u) & 0xFFu);
        std::memcpy(npyHeader.data() + 10u, dict.data(), dict.size());

        const uint64_t uncompSize = static_cast<uint64_t>(npyHeader.size()) +
                                    static_cast<uint64_t>(rawBytes);
        uint32_t crc = 0u;
        const std::vector<uint8_t> compData = compressDeflateRaw(
            npyHeader, static_cast<const uint8_t*>(rawPtr), rawBytes, crc);
        const uint64_t compSize = static_cast<uint64_t>(compData.size());

        const bool needZ64 = (uncompSize >= 0xFFFFFFFFULL) || (compSize >= 0xFFFFFFFFULL);
        std::vector<uint8_t> z64Extra;
        if (needZ64) {
            appendU16(z64Extra, 0x0001u);
            appendU16(z64Extra, 16u);
            appendU64(z64Extra, uncompSize);
            appendU64(z64Extra, compSize);
        }

        ZipEntry entry;
        entry.filename = filename;
        entry.method = 8u;
        entry.crc32 = crc;
        entry.compSize = compSize;
        entry.uncompSize = uncompSize;
        entry.localOffset = m_offset;
        m_entries.push_back(entry);

        writeU32(0x04034b50u);
        writeU16(needZ64 ? 45u : 20u);
        writeU16(0u);
        writeU16(8u);
        writeU16(0u);
        writeU16(0u);
        writeU32(entry.crc32);
        writeU32(needZ64 ? 0xFFFFFFFFu : static_cast<uint32_t>(compSize));
        writeU32(needZ64 ? 0xFFFFFFFFu : static_cast<uint32_t>(uncompSize));
        writeU16(static_cast<uint16_t>(filename.size()));
        writeU16(static_cast<uint16_t>(z64Extra.size()));
        m_ofs.write(filename.data(), static_cast<std::streamsize>(filename.size()));
        if (!z64Extra.empty()) {
            m_ofs.write(reinterpret_cast<const char*>(z64Extra.data()),
                        static_cast<std::streamsize>(z64Extra.size()));
        }
        if (!compData.empty()) {
            m_ofs.write(reinterpret_cast<const char*>(compData.data()),
                        static_cast<std::streamsize>(compData.size()));
        }
        m_offset += 30ULL + filename.size() + z64Extra.size() + compSize;
    }
};

// -----------------------------------------------------------------------------
// Zero-Dependency NumPy .npz Reader for M9-Hybrid Calibrated Log-Odds Scores
//   Supports stored (0) and DEFLATE (8), standard ZIP and ZIP64, .npy v1/v2.
// -----------------------------------------------------------------------------
struct MlScoreEntry {
    uint64_t uid64{0ULL};
    uint64_t compactId{0ULL};
    float logOdds{0.0f};
};

class MlLogOddsTable {
public:
    bool empty() const noexcept { return m_entries.empty(); }
    size_t size() const noexcept { return m_entries.size(); }

    void loadFromNpz(const std::string& path, const std::string& preferredScoreKey = "") {
        std::ifstream ifs(path, std::ios::binary | std::ios::ate);
        if (!ifs.is_open()) {
            throw std::runtime_error("Cannot open --ml-log-odds-npz file: " + path);
        }
        const std::streamoff fileSizeOff = ifs.tellg();
        if (fileSizeOff < 22) {
            throw std::runtime_error("Invalid/truncated .npz file: " + path);
        }
        const uint64_t fileSize = static_cast<uint64_t>(fileSizeOff);

        // Locate End of Central Directory (EOCD) signature 0x06054b50
        const uint64_t tailRead = std::min<uint64_t>(fileSize, 65557ULL);
        std::vector<uint8_t> tail(static_cast<size_t>(tailRead));
        ifs.seekg(static_cast<std::streamoff>(fileSize - tailRead), std::ios::beg);
        ifs.read(reinterpret_cast<char*>(tail.data()), static_cast<std::streamsize>(tailRead));
        if (!ifs) {
            throw std::runtime_error("I/O error reading ZIP tail from .npz: " + path);
        }

        int64_t eocdPos = -1;
        for (int64_t i = static_cast<int64_t>(tailRead) - 22; i >= 0; --i) {
            if (readU32(&tail[static_cast<size_t>(i)]) == 0x06054b50u) {
                const uint16_t commLen = readU16(&tail[static_cast<size_t>(i) + 20u]);
                if (static_cast<uint64_t>(i) + 22ULL + static_cast<uint64_t>(commLen) == tailRead) {
                    eocdPos = i;
                    break;
                }
            }
        }
        if (eocdPos < 0) {
            throw std::runtime_error("ZIP EOCD signature not found in .npz: " + path);
        }

        uint64_t nEntries = readU16(&tail[static_cast<size_t>(eocdPos + 10)]);
        uint64_t cdSize = readU32(&tail[static_cast<size_t>(eocdPos + 12)]);
        uint64_t cdOffset = readU32(&tail[static_cast<size_t>(eocdPos + 16)]);

        // Check for ZIP64 EOCD Locator immediately before standard EOCD
        if (nEntries == 0xFFFFu || cdSize == 0xFFFFFFFFu || cdOffset == 0xFFFFFFFFu) {
            if (eocdPos < 20 || readU32(&tail[static_cast<size_t>(eocdPos - 20)]) != 0x07064b50u) {
                throw std::runtime_error("ZIP64 EOCD locator missing in .npz: " + path);
            }
            const uint64_t z64Off = readU64(&tail[static_cast<size_t>(eocdPos - 12)]);
            if (z64Off > fileSize || fileSize - z64Off < 56ULL) {
                throw std::runtime_error("ZIP64 EOCD offset out of bounds in .npz: " + path);
            }
            std::array<uint8_t, 56> z64{};
            ifs.seekg(static_cast<std::streamoff>(z64Off), std::ios::beg);
            ifs.read(reinterpret_cast<char*>(z64.data()), 56);
            if (!ifs || readU32(z64.data()) != 0x06064b50u) {
                throw std::runtime_error("ZIP64 EOCD signature invalid in .npz: " + path);
            }
            nEntries = readU64(&z64[32]);
            cdSize = readU64(&z64[40]);
            cdOffset = readU64(&z64[48]);
        }

        if (cdOffset > fileSize || cdSize > fileSize - cdOffset) {
            throw std::runtime_error("ZIP central directory out of bounds in .npz: " + path);
        }

        std::vector<uint8_t> cd(static_cast<size_t>(cdSize));
        ifs.seekg(static_cast<std::streamoff>(cdOffset), std::ios::beg);
        if (cdSize > 0ULL) {
            ifs.read(reinterpret_cast<char*>(cd.data()), static_cast<std::streamsize>(cdSize));
            if (!ifs) {
                throw std::runtime_error("I/O error reading ZIP central directory from .npz: " + path);
            }
        }

        struct CdItem {
            uint16_t method{0u};
            uint32_t crc32{0u};
            uint64_t compSize{0ULL};
            uint64_t uncompSize{0ULL};
            uint64_t localOffset{0ULL};
        };
        std::unordered_map<std::string, CdItem> toc;
        size_t pos = 0u;
        for (uint64_t e = 0; e < nEntries; ++e) {
            if (pos > cd.size() || cd.size() - pos < 46u) {
                throw std::runtime_error("Truncated ZIP central directory entry in .npz: " + path);
            }
            if (readU32(&cd[pos]) != 0x02014b50u) {
                throw std::runtime_error("Corrupt ZIP central directory in .npz: " + path);
            }
            CdItem it;
            it.method = readU16(&cd[pos + 10]);
            it.crc32 = readU32(&cd[pos + 16]);
            it.compSize = readU32(&cd[pos + 20]);
            it.uncompSize = readU32(&cd[pos + 24]);
            const uint16_t nameLen = readU16(&cd[pos + 28]);
            const uint16_t extraLen = readU16(&cd[pos + 30]);
            const uint16_t commLen = readU16(&cd[pos + 32]);
            it.localOffset = readU32(&cd[pos + 42]);
            const size_t varLen = static_cast<size_t>(nameLen) +
                                  static_cast<size_t>(extraLen) +
                                  static_cast<size_t>(commLen);
            if (varLen > cd.size() - pos - 46u) {
                throw std::runtime_error("ZIP CD entry lengths exceed central directory in .npz: " + path);
            }
            const std::string fname(reinterpret_cast<const char*>(cd.data() + pos + 46u), nameLen);

            // Parse ZIP64 extra field if needed (strictly bounds-checked)
            size_t exPos = pos + 46u + nameLen;
            const size_t exEnd = exPos + extraLen;
            while (exEnd - exPos >= 4u) {
                const uint16_t hdrId = readU16(&cd[exPos]);
                const uint16_t sz = readU16(&cd[exPos + 2u]);
                if (static_cast<size_t>(sz) > exEnd - exPos - 4u) {
                    throw std::runtime_error("Corrupt ZIP extra field length in .npz: " + path);
                }
                if (hdrId == 0x0001u) {
                    size_t zPos = exPos + 4u;
                    const size_t zEnd = zPos + static_cast<size_t>(sz);
                    if (it.uncompSize == 0xFFFFFFFFu) {
                        if (zEnd - zPos < 8u) {
                            throw std::runtime_error("Truncated ZIP64 uncompSize in .npz: " + path);
                        }
                        it.uncompSize = readU64(&cd[zPos]);
                        zPos += 8u;
                    }
                    if (it.compSize == 0xFFFFFFFFu) {
                        if (zEnd - zPos < 8u) {
                            throw std::runtime_error("Truncated ZIP64 compSize in .npz: " + path);
                        }
                        it.compSize = readU64(&cd[zPos]);
                        zPos += 8u;
                    }
                    if (it.localOffset == 0xFFFFFFFFu) {
                        if (zEnd - zPos < 8u) {
                            throw std::runtime_error("Truncated ZIP64 localOffset in .npz: " + path);
                        }
                        it.localOffset = readU64(&cd[zPos]);
                    }
                    break;
                }
                exPos += 4u + static_cast<size_t>(sz);
            }

            toc[fname] = it;
            pos += 46u + varLen;
        }

        auto loadNpyRaw = [&](const std::string& key, std::string& descrOut,
                              std::vector<uint8_t>& payloadOut) -> bool {
            auto it = toc.find(key + ".npy");
            if (it == toc.end()) return false;
            const CdItem& ci = it->second;
            if (ci.localOffset > fileSize || fileSize - ci.localOffset < 30ULL) {
                throw std::runtime_error("ZIP local file header offset out of bounds for " + key);
            }
            std::array<uint8_t, 30> lfh{};
            ifs.seekg(static_cast<std::streamoff>(ci.localOffset), std::ios::beg);
            ifs.read(reinterpret_cast<char*>(lfh.data()), 30);
            if (!ifs || readU32(lfh.data()) != 0x04034b50u) {
                throw std::runtime_error("Corrupt or unreadable ZIP local file header for " + key);
            }
            const uint16_t fnLen = readU16(&lfh[26]);
            const uint16_t exLen = readU16(&lfh[28]);
            const uint64_t lfhExtra = 30ULL + static_cast<uint64_t>(fnLen) + static_cast<uint64_t>(exLen);
            if (lfhExtra > fileSize - ci.localOffset) {
                throw std::runtime_error("ZIP local data offset out of bounds for " + key);
            }
            const uint64_t dataOffset = ci.localOffset + lfhExtra;
            ifs.seekg(static_cast<std::streamoff>(dataOffset), std::ios::beg);

            if (ci.method == 0u) {
                if (ci.compSize != ci.uncompSize) {
                    throw std::runtime_error("ZIP STORED compSize != uncompSize for " + key);
                }
                if (ci.uncompSize > fileSize - dataOffset) {
                    throw std::runtime_error("ZIP STORED payload exceeds file size for " + key);
                }
            } else if (ci.method == 8u) {
                if (ci.compSize > fileSize - dataOffset) {
                    throw std::runtime_error("ZIP DEFLATE payload exceeds file size for " + key);
                }
            } else {
                throw std::runtime_error("Unsupported ZIP method " + std::to_string(ci.method));
            }

            std::vector<uint8_t> rawNpy(static_cast<size_t>(ci.uncompSize));
            if (ci.method == 0u) {
                if (ci.uncompSize > 0ULL) {
                    ifs.read(reinterpret_cast<char*>(rawNpy.data()),
                             static_cast<std::streamsize>(ci.uncompSize));
                    if (!ifs) {
                        throw std::runtime_error("I/O error reading STORED .npy entry " + key);
                    }
                }
            } else {
                std::vector<uint8_t> comp(static_cast<size_t>(ci.compSize));
                if (ci.compSize > 0ULL) {
                    ifs.read(reinterpret_cast<char*>(comp.data()),
                             static_cast<std::streamsize>(ci.compSize));
                    if (!ifs) {
                        throw std::runtime_error("I/O error reading DEFLATE .npy entry " + key);
                    }
                }
                z_stream zs{};
                if (inflateInit2(&zs, -MAX_WBITS) != Z_OK) {
                    throw std::runtime_error("zlib inflateInit2 failed for " + key);
                }
                size_t inOff = 0u;
                size_t outOff = 0u;
                uint8_t extraByte = 0u;
                bool probingEnd = false;
                int rc = Z_OK;
                while (rc != Z_STREAM_END) {
                    if (zs.avail_in == 0u && inOff < comp.size()) {
                        const size_t inChunk = std::min<size_t>(comp.size() - inOff, 1u << 24);
                        zs.next_in = comp.data() + inOff;
                        zs.avail_in = static_cast<uInt>(inChunk);
                        inOff += inChunk;
                    }
                    if (zs.avail_out == 0u) {
                        if (probingEnd) {
                            inflateEnd(&zs);
                            throw std::runtime_error("zlib inflate output exceeded uncompSize for " + key);
                        }
                        if (outOff >= rawNpy.size()) {
                            probingEnd = true;
                            zs.next_out = &extraByte;
                            zs.avail_out = 1u;
                        } else {
                            const size_t outChunk = std::min<size_t>(rawNpy.size() - outOff, 1u << 24);
                            zs.next_out = rawNpy.data() + outOff;
                            zs.avail_out = static_cast<uInt>(outChunk);
                            outOff += outChunk;
                        }
                    }
                    const uInt prevAvailOut = zs.avail_out;
                    rc = inflate(&zs, Z_NO_FLUSH);
                    if (rc != Z_OK && rc != Z_STREAM_END) {
                        inflateEnd(&zs);
                        throw std::runtime_error("zlib inflate failed for " + key + " rc=" + std::to_string(rc));
                    }
                    if (probingEnd && zs.avail_out == 0u) {
                        inflateEnd(&zs);
                        throw std::runtime_error("zlib inflate output exceeded uncompSize for " + key);
                    }
                    if (rc == Z_OK && zs.avail_in == 0u && inOff >= comp.size() && zs.avail_out == prevAvailOut) {
                        inflateEnd(&zs);
                        throw std::runtime_error("zlib inflate truncated stream before Z_STREAM_END for " + key);
                    }
                }
                const uint64_t totalOut = probingEnd
                                              ? static_cast<uint64_t>(rawNpy.size())
                                              : static_cast<uint64_t>(outOff - zs.avail_out);
                inflateEnd(&zs);
                if (totalOut != ci.uncompSize) {
                    throw std::runtime_error("zlib inflate size mismatch for " + key);
                }
            }

            // Verify CRC32 integrity for both STORED and DEFLATE payloads
            uLong crc = ::crc32(0L, Z_NULL, 0);
            size_t crcOff = 0u;
            while (crcOff < rawNpy.size()) {
                const size_t chunk = std::min<size_t>(rawNpy.size() - crcOff, 1u << 24);
                crc = ::crc32(crc, rawNpy.data() + crcOff, static_cast<uInt>(chunk));
                crcOff += chunk;
            }
            if (static_cast<uint32_t>(crc) != ci.crc32) {
                throw std::runtime_error("ZIP CRC32 mismatch for .npy entry " + key);
            }

            if (rawNpy.size() < 10u || rawNpy[0] != 0x93u ||
                std::memcmp(&rawNpy[1], "NUMPY", 5) != 0) {
                throw std::runtime_error("Invalid .npy magic in " + key);
            }
            const uint8_t verMaj = rawNpy[6];
            size_t hdrOff = 0u;
            size_t hdrLen = 0u;
            if (verMaj == 1u) {
                hdrLen = readU16(&rawNpy[8]);
                hdrOff = 10u;
            } else if (verMaj == 2u || verMaj == 3u) {
                if (rawNpy.size() < 12u) {
                    throw std::runtime_error("Truncated .npy v2/v3 header in " + key);
                }
                hdrLen = readU32(&rawNpy[8]);
                hdrOff = 12u;
            } else {
                throw std::runtime_error("Unsupported .npy major version in " + key);
            }
            if (hdrOff > rawNpy.size() || hdrLen > rawNpy.size() - hdrOff) {
                throw std::runtime_error("Truncated .npy header dictionary in " + key);
            }
            const std::string hdrStr(reinterpret_cast<const char*>(rawNpy.data() + hdrOff), hdrLen);

            // Reject Fortran-order arrays
            const size_t fPos = hdrStr.find("fortran_order");
            if (fPos != std::string::npos) {
                const size_t colonPos = hdrStr.find(':', fPos + 13u);
                const size_t commaPos = (colonPos != std::string::npos)
                                            ? hdrStr.find_first_of(",}", colonPos + 1u)
                                            : std::string::npos;
                if (colonPos != std::string::npos && commaPos != std::string::npos) {
                    const std::string fVal = hdrStr.substr(colonPos + 1u, commaPos - colonPos - 1u);
                    if (fVal.find("True") != std::string::npos) {
                        throw std::runtime_error("Fortran-order .npy array unsupported for " + key);
                    }
                }
            }

            size_t dPos = hdrStr.find("'descr'");
            if (dPos == std::string::npos) dPos = hdrStr.find("\"descr\"");
            if (dPos == std::string::npos) {
                throw std::runtime_error("Missing 'descr' in .npy header for " + key);
            }
            const size_t cPos = hdrStr.find(':', dPos + 7u);
            const size_t q1 = (cPos != std::string::npos)
                                  ? hdrStr.find_first_of("'\"", cPos + 1u)
                                  : std::string::npos;
            const char qChar = (q1 != std::string::npos) ? hdrStr[q1] : '\'';
            const size_t q2 = (q1 != std::string::npos) ? hdrStr.find(qChar, q1 + 1u) : std::string::npos;
            if (q1 == std::string::npos || q2 == std::string::npos) {
                throw std::runtime_error("Malformed 'descr' in .npy header for " + key);
            }
            descrOut = hdrStr.substr(q1 + 1u, q2 - q1 - 1u);
            const size_t dataStart = hdrOff + hdrLen;
            payloadOut.assign(rawNpy.begin() + static_cast<std::ptrdiff_t>(dataStart), rawNpy.end());
            return true;
        };

        auto readU64Vec = [&](const std::string& key, std::vector<uint64_t>& dst) -> bool {
            std::string descr;
            std::vector<uint8_t> bytes;
            if (!loadNpyRaw(key, descr, bytes)) return false;
            if (descr == "<u8" || descr == "|u8" || descr == "<i8") {
                if (bytes.size() % 8u != 0u) {
                    throw std::runtime_error("Unaligned 64-bit byte payload for " + key);
                }
                const size_t n = bytes.size() / 8u;
                dst.resize(n);
                if (n > 0u) std::memcpy(dst.data(), bytes.data(), n * 8u);
                return true;
            }
            throw std::runtime_error("Expected 64-bit integer dtype for " + key + ", got " + descr);
        };

        auto readI32Vec = [&](const std::string& key, std::vector<int64_t>& dst) -> bool {
            std::string descr;
            std::vector<uint8_t> bytes;
            if (!loadNpyRaw(key, descr, bytes)) return false;
            if (descr == "<i4") {
                if (bytes.size() % 4u != 0u) {
                    throw std::runtime_error("Unaligned int32 byte payload for " + key);
                }
                const size_t n = bytes.size() / 4u;
                dst.resize(n);
                for (size_t i = 0; i < n; ++i) {
                    int32_t v = 0;
                    std::memcpy(&v, &bytes[4u * i], 4u);
                    dst[i] = static_cast<int64_t>(v);
                }
                return true;
            }
            if (descr == "<i8" || descr == "<u8") {
                if (bytes.size() % 8u != 0u) {
                    throw std::runtime_error("Unaligned int64 byte payload for " + key);
                }
                const size_t n = bytes.size() / 8u;
                dst.resize(n);
                for (size_t i = 0; i < n; ++i) {
                    int64_t v = 0;
                    std::memcpy(&v, &bytes[8u * i], 8u);
                    dst[i] = v;
                }
                return true;
            }
            throw std::runtime_error("Expected int32/int64 dtype for " + key + ", got " + descr);
        };

        auto readFloatVec = [&](const std::string& key, std::vector<float>& dst) -> bool {
            std::string descr;
            std::vector<uint8_t> bytes;
            if (!loadNpyRaw(key, descr, bytes)) return false;
            if (descr == "<f4") {
                if (bytes.size() % 4u != 0u) {
                    throw std::runtime_error("Unaligned float32 byte payload for " + key);
                }
                const size_t n = bytes.size() / 4u;
                dst.resize(n);
                if (n > 0u) std::memcpy(dst.data(), bytes.data(), n * 4u);
                return true;
            }
            if (descr == "<f8") {
                if (bytes.size() % 8u != 0u) {
                    throw std::runtime_error("Unaligned float64 byte payload for " + key);
                }
                const size_t n = bytes.size() / 8u;
                dst.resize(n);
                for (size_t i = 0; i < n; ++i) {
                    double v = 0.0;
                    std::memcpy(&v, &bytes[8u * i], 8u);
                    dst[i] = static_cast<float>(v);
                }
                return true;
            }
            throw std::runtime_error("Expected float32/float64 dtype for " + key + ", got " + descr);
        };

        std::vector<uint64_t> cidVec, uidVec;
        std::vector<float> loVec;
        std::vector<int64_t> offVec;

        if (!readU64Vec("cl_compact_id", cidVec)) {
            throw std::runtime_error("Missing required cl_compact_id in " + path);
        }
        bool gotScores = false;
        if (!preferredScoreKey.empty()) {
            gotScores = readFloatVec(preferredScoreKey, loVec);
            if (!gotScores) {
                throw std::runtime_error("Requested --ml-score-key '" + preferredScoreKey +
                                         "' not found in " + path);
            }
        } else {
            gotScores = readFloatVec("cl_log_odds_ml", loVec) ||
                        readFloatVec("ml_log_odds", loVec) ||
                        readFloatVec("cl_ml_log_odds", loVec) ||
                        readFloatVec("log_odds", loVec);
        }
        if (!gotScores) {
            throw std::runtime_error(
                "Missing required cl_log_odds_ml / ml_log_odds / cl_ml_log_odds / log_odds in " + path);
        }
        if (cidVec.size() != loVec.size()) {
            throw std::runtime_error("Length mismatch between cl_compact_id and log-odds in " + path);
        }

        const bool hasClUid = readU64Vec("cl_uid64", uidVec) ||
                              readU64Vec("uid64", uidVec);
        const bool hasEvUid = (!hasClUid) && readU64Vec("ev_uid64", uidVec);
        if (!hasClUid && !hasEvUid) {
            throw std::runtime_error("Missing cl_uid64 / uid64 / ev_uid64 in " + path);
        }

        m_entries.clear();
        m_entries.reserve(cidVec.size());

        if (hasClUid) {
            if (uidVec.size() != cidVec.size()) {
                throw std::runtime_error("Length mismatch between cl_uid64/uid64 and cl_compact_id in " + path);
            }
            for (size_t i = 0; i < cidVec.size(); ++i) {
                m_entries.push_back({uidVec[i], cidVec[i], loVec[i]});
            }
        } else {
            if (!readI32Vec("ev_cl_off", offVec) || offVec.size() != uidVec.size() + 1u) {
                throw std::runtime_error("Missing or malformed ev_cl_off for ev_uid64 in " + path);
            }
            if (offVec.front() != 0 || offVec.back() != static_cast<int64_t>(cidVec.size())) {
                throw std::runtime_error("Out-of-bounds ev_cl_off endpoints in " + path);
            }
            for (size_t e = 0; e < uidVec.size(); ++e) {
                const int64_t lo = offVec[e];
                const int64_t hi = offVec[e + 1u];
                if (lo < 0 || hi < lo || hi > static_cast<int64_t>(cidVec.size())) {
                    throw std::runtime_error("Non-monotonic or out-of-range ev_cl_off in " + path);
                }
                for (int64_t c = lo; c < hi; ++c) {
                    m_entries.push_back({uidVec[e], cidVec[static_cast<size_t>(c)], loVec[static_cast<size_t>(c)]});
                }
            }
        }

        std::sort(m_entries.begin(), m_entries.end(),
                  [](const MlScoreEntry& a, const MlScoreEntry& b) {
                      if (a.uid64 != b.uid64) return a.uid64 < b.uid64;
                      return a.compactId < b.compactId;
                  });
    }

    bool lookup(uint64_t uid64, uint64_t compactId, double& logOddsOut) const noexcept {
        if (m_entries.empty()) return false;
        const MlScoreEntry key{uid64, compactId, 0.0f};
        auto it = std::lower_bound(
            m_entries.begin(), m_entries.end(), key,
            [](const MlScoreEntry& a, const MlScoreEntry& b) {
                if (a.uid64 != b.uid64) return a.uid64 < b.uid64;
                return a.compactId < b.compactId;
            });
        if (it != m_entries.end() && it->uid64 == uid64 && it->compactId == compactId) {
            logOddsOut = static_cast<double>(it->logOdds);
            return true;
        }
        return false;
    }

private:
    std::vector<MlScoreEntry> m_entries;

    static uint16_t readU16(const uint8_t* p) noexcept {
        return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8u);
    }
    static uint32_t readU32(const uint8_t* p) noexcept {
        return static_cast<uint32_t>(p[0]) |
               (static_cast<uint32_t>(p[1]) << 8u) |
               (static_cast<uint32_t>(p[2]) << 16u) |
               (static_cast<uint32_t>(p[3]) << 24u);
    }
    static uint64_t readU64(const uint8_t* p) noexcept {
        uint64_t v = 0ULL;
        for (int b = 0; b < 8; ++b) v |= (static_cast<uint64_t>(p[b]) << (8 * b));
        return v;
    }
};

// -----------------------------------------------------------------------------
// CLI Parsing & Atomic Summary JSON
// -----------------------------------------------------------------------------
std::vector<double> parseCsvDoubles(const std::string& s, size_t expectedCount,
                                    const std::string& flagName) {
    std::vector<double> vals;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        vals.push_back(std::stod(tok));
    }
    if (vals.size() != expectedCount) {
        throw std::runtime_error(flagName + " expects " + std::to_string(expectedCount) +
                                 " comma-separated floats, got " + std::to_string(vals.size()));
    }
    return vals;
}

std::string jsonEscape(const std::string& s) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(s.size() + 4u);
    for (unsigned char c : s) {
        if (c == '\\') {
            out += "\\\\";
        } else if (c == '"') {
            out += "\\\"";
        } else if (c == '\b') {
            out += "\\b";
        } else if (c == '\f') {
            out += "\\f";
        } else if (c == '\n') {
            out += "\\n";
        } else if (c == '\r') {
            out += "\\r";
        } else if (c == '\t') {
            out += "\\t";
        } else if (c < 0x20u) {
            out += "\\u00";
            out.push_back(kHex[(c >> 4u) & 0x0Fu]);
            out.push_back(kHex[c & 0x0Fu]);
        } else {
            out.push_back(static_cast<char>(c));
        }
    }
    return out;
}

std::string jsonNum(double v) {
    if (!std::isfinite(v)) return "null";
    std::ostringstream oss;
    oss << std::setprecision(10) << v;
    return oss.str();
}

struct CliOptions {
    std::string inputPath;
    std::string outputPath;
    std::string exportMlCtxPath;
    std::string mlLogOddsNpzPath;
    std::string mlScoreKey;
    std::string summaryJsonPath;
    std::string mode{"full"};
    int64_t maxEvents{-1};
    bool emitMultiTrackArrays{true};
    S233M8::M8EngineConfig cfg;
};

CliOptions parseArgs(int argc, char** argv) {
    CliOptions opt;
    bool forceNoAblations = false;
    bool forceNoMtArrays = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto needVal = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("Missing value for " + a);
            return std::string(argv[++i]);
        };
        if (a == "--input" || a == "-i") {
            opt.inputPath = needVal();
        } else if (a == "--output" || a == "-o") {
            opt.outputPath = needVal();
        } else if (a == "--export-ml-dataset" || a == "--export-ml-ctx") {
            opt.exportMlCtxPath = needVal();
        } else if (a == "--ml-log-odds-npz" || a == "--ml-logodds-npz") {
            opt.mlLogOddsNpzPath = needVal();
        } else if (a == "--ml-score-key") {
            opt.mlScoreKey = needVal();
        } else if (a == "--gamma" || a == "--ml-gamma") {
            opt.cfg.ml.gamma = std::stod(needVal());
        } else if (a == "--ml-delta-max") {
            opt.cfg.ml.deltaMax = std::stod(needVal());
        } else if (a == "--mode") {
            opt.mode = needVal();
            if (opt.mode == "compact") {
                opt.emitMultiTrackArrays = false;
                opt.cfg.computeAblations = false;
            } else if (opt.mode == "ablations" || opt.mode == "full") {
                opt.cfg.computeAblations = true;
            } else {
                throw std::runtime_error("Unknown --mode: " + opt.mode + " (expected full|ablations|compact)");
            }
        } else if (a == "--summary-json") {
            opt.summaryJsonPath = needVal();
        } else if (a == "--max-events") {
            opt.maxEvents = std::stoll(needVal());
        } else if (a == "--align-delta") {
            const auto v = parseCsvDoubles(needVal(), 6u, a);
            for (int j = 0; j < 6; ++j) opt.cfg.baseCfg.alignDelta[j] = v[static_cast<size_t>(j)];
        } else if (a == "--align-cov-diag") {
            const auto v = parseCsvDoubles(needVal(), 6u, a);
            opt.cfg.baseCfg.alignCov6.setZero();
            for (int j = 0; j < 6; ++j) {
                opt.cfg.baseCfg.alignCov6(j, j) = v[static_cast<size_t>(j)] * v[static_cast<size_t>(j)];
            }
        } else if (a == "--align-cov-full") {
            const auto v = parseCsvDoubles(needVal(), 36u, a);
            for (int r = 0; r < 6; ++r)
                for (int c = 0; c < 6; ++c)
                    opt.cfg.baseCfg.alignCov6(r, c) = v[static_cast<size_t>(6 * r + c)];
            opt.cfg.baseCfg.alignCov6 =
                (0.5 * (opt.cfg.baseCfg.alignCov6 + opt.cfg.baseCfg.alignCov6.transpose())).eval();
        } else if (a == "--eff-tp") {
            const auto v = parseCsvDoubles(needVal(), 6u, a);
            for (int j = 0; j < 6; ++j) opt.cfg.baseCfg.effTp[static_cast<size_t>(j)] = v[static_cast<size_t>(j)];
        } else if (a == "--eff-shift") {
            opt.cfg.baseCfg.effShift = std::stod(needVal());
        } else if (a == "--pb-x0-scale") {
            opt.cfg.baseCfg.pbX0Scale = std::stod(needVal());
        } else if (a == "--pb-nu") {
            opt.cfg.baseCfg.pbNu = std::stod(needVal());
        } else if (a == "--rho-scale") {
            opt.cfg.baseCfg.rhoScale = std::stod(needVal());
        } else if (a == "--c-merge") {
            opt.cfg.baseCfg.cMerge = std::stod(needVal());
        } else if (a == "--sigma-floor") {
            opt.cfg.baseCfg.sigmaFloorMm = std::stod(needVal());
        } else if (a == "--daf-tmin") {
            opt.cfg.baseCfg.dafTMin = std::stod(needVal());
        } else if (a == "--beam-width") {
            opt.cfg.baseCfg.beamWidth = std::max(1, std::stoi(needVal()));
        } else if (a == "--gsf-shape") {
            opt.cfg.gsf.applyShapePreset(needVal());
        } else if (a == "--gsf-ncomp") {
            opt.cfg.gsf.nComponents = std::clamp(std::stoi(needVal()), 1, 3);
        } else if (a == "--gsf-weights") {
            const auto v = parseCsvDoubles(needVal(), 3u, a);
            for (size_t j = 0; j < 3; ++j) opt.cfg.gsf.alpha[j] = v[j];
        } else if (a == "--gsf-scales") {
            const auto v = parseCsvDoubles(needVal(), 3u, a);
            for (size_t j = 0; j < 3; ++j) opt.cfg.gsf.scale[j] = v[j];
        } else if (a == "--gsf-rad-frac") {
            const auto v = parseCsvDoubles(needVal(), 3u, a);
            for (size_t j = 0; j < 3; ++j) opt.cfg.gsf.radFrac[j] = v[j];
        } else if (a == "--spa-sweeps") {
            opt.cfg.marked.spaSweeps = std::clamp(std::stoi(needVal()), 1, 30);
        } else if (a == "--spa-damping") {
            opt.cfg.marked.spaDamping = std::clamp(std::stod(needVal()), 0.0, 0.5);
        } else if (a == "--disable-gsf") {
            opt.cfg.gsf.enableGsf = false;
        } else if (a == "--disable-marked-poisson") {
            opt.cfg.marked.enableMarkedPoisson = false;
        } else if (a == "--disable-spa-bp") {
            opt.cfg.marked.enableSpaBp = false;
        } else if (a == "--disable-tracklet") {
            opt.cfg.trklt.enableTrackletSubtractor = false;
        } else if (a == "--disable-subcentroid") {
            opt.cfg.marked.enableSubCentroidSplit = false;
        } else if (a == "--disable-width-decoupled-gate") {
            opt.cfg.marked.enableWidthDecoupledGate = false;
        } else if (a == "--no-ablations") {
            forceNoAblations = true;
            opt.cfg.computeAblations = false;
        } else if (a == "--no-mt-arrays") {
            forceNoMtArrays = true;
            opt.emitMultiTrackArrays = false;
        } else if (a == "--help" || a == "-h") {
            std::cout << "Usage: s233_m8_gsf_spa_engine --input <s233_microvault.root> --output <overlay.npz>\n"
                      << "  Stage 233 M8 / M9-Hybrid / ML Dataset Options:\n"
                      << "    --export-ml-dataset <ctx.npz>        (alias --export-ml-ctx; 14 Tier-1 Context-Only features)\n"
                      << "    --ml-log-odds-npz <scores.npz>       (alias --ml-logodds-npz)\n"
                      << "    --gamma <0..1>                       (alias --ml-gamma; 0.0 = 0-ULP Pure-Math M8!)\n"
                      << "    --ml-delta-max <float>               (default 3.5)\n"
                      << "    --mode <full|ablations|compact>      --no-ablations  --no-mt-arrays\n"
                      << "    --gsf-shape <nominal|2comp|student_t6> --gsf-ncomp <1..3>\n"
                      << "    --gsf-weights a0,a1,a2  --gsf-scales s0,s1,s2  --gsf-rad-frac f0,f1,f2\n"
                      << "    --spa-sweeps <int>  --spa-damping <float>\n"
                      << "    --align-delta dx,dy,dz,drx,dry,drz   --align-cov-diag ...  --align-cov-full ...\n"
                      << "    --eff-tp ...  --eff-shift ...  --pb-x0-scale ...  --pb-nu ...  --rho-scale ...\n"
                      << "    --c-merge ...  --sigma-floor ...  --daf-tmin ...  --beam-width ...  --max-events ...\n"
                      << "    --summary-json <path>\n";
            std::exit(0);
        } else {
            throw std::runtime_error("Unknown CLI argument: " + a);
        }
    }
    if (forceNoAblations) opt.cfg.computeAblations = false;
    if (forceNoMtArrays) opt.emitMultiTrackArrays = false;
    if (opt.inputPath.empty() || (opt.outputPath.empty() && opt.exportMlCtxPath.empty())) {
        throw std::runtime_error("--input and at least one of --output / --export-ml-dataset are required.");
    }
    if (!std::isfinite(opt.cfg.ml.gamma) || opt.cfg.ml.gamma < 0.0 || opt.cfg.ml.gamma > 1.0) {
        throw std::runtime_error("--gamma must be finite and in [0.0, 1.0].");
    }
    if (opt.cfg.ml.gamma == 0.0) opt.cfg.ml.gamma = 0.0;  // normalize -0.0 -> +0.0
    if (opt.cfg.ml.gamma > 0.0 && opt.mlLogOddsNpzPath.empty()) {
        throw std::runtime_error("--gamma > 0 requires --ml-log-odds-npz <scores.npz>.");
    }
    if (!std::isfinite(opt.cfg.ml.deltaMax) || opt.cfg.ml.deltaMax <= 0.0) {
        throw std::runtime_error("--ml-delta-max must be finite and strictly positive.");
    }
    if (!std::isfinite(opt.cfg.baseCfg.pbX0Scale) || opt.cfg.baseCfg.pbX0Scale <= 0.0 ||
        !std::isfinite(opt.cfg.baseCfg.pbNu) || opt.cfg.baseCfg.pbNu <= 0.0 ||
        !std::isfinite(opt.cfg.baseCfg.rhoScale) || opt.cfg.baseCfg.rhoScale <= 0.0 ||
        !std::isfinite(opt.cfg.baseCfg.cMerge) || opt.cfg.baseCfg.cMerge <= 0.0 ||
        !std::isfinite(opt.cfg.baseCfg.sigmaFloorMm) || opt.cfg.baseCfg.sigmaFloorMm < 0.0 ||
        !std::isfinite(opt.cfg.baseCfg.dafTMin) || opt.cfg.baseCfg.dafTMin <= 0.0 ||
        !std::isfinite(opt.cfg.baseCfg.effShift) ||
        !std::isfinite(opt.cfg.marked.spaDamping) ||
        !opt.cfg.baseCfg.alignDelta.allFinite() ||
        !opt.cfg.baseCfg.alignCov6.allFinite()) {
        throw std::runtime_error("Non-finite or invalid numerical CLI parameter.");
    }
    return opt;
}

bool checkBlockBTrackBlinded4Tuple(uint8_t collId,
                                   double px0, double py0, double pz0,
                                   double x0, double y0, double z0,
                                   double rMaxS123, double rMaxAll,
                                   const S232Daf::Vec5d* pbState5Ptr,
                                   int32_t longTracksCount) noexcept {
    static constexpr double kZIftBackMm = -1820.5;
    const bool goodP = std::isfinite(px0) && std::isfinite(py0) && std::isfinite(pz0) && (pz0 > 1.0e-6);
    const double tx0 = goodP ? (px0 / pz0) : std::numeric_limits<double>::quiet_NaN();
    const double ty0 = goodP ? (py0 / pz0) : std::numeric_limits<double>::quiet_NaN();
    const double thetaMrad = goodP ? (1000.0 * std::atan2(std::hypot(px0, py0), pz0))
                                   : std::numeric_limits<double>::quiet_NaN();

    auto projR = [](double x, double y, double z, double tx, double ty, double zDst) noexcept -> double {
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z) ||
            !std::isfinite(tx) || !std::isfinite(ty)) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        const double dz = zDst - z;
        return std::hypot(x + dz * tx, y + dz * ty);
    };

    double rIft = std::numeric_limits<double>::quiet_NaN();
    double rVn = std::numeric_limits<double>::quiet_NaN();
    if (collId == 0u && pbState5Ptr != nullptr &&
        std::isfinite((*pbState5Ptr)[0]) && std::isfinite((*pbState5Ptr)[1]) &&
        std::isfinite((*pbState5Ptr)[2]) && std::isfinite((*pbState5Ptr)[3])) {
        rIft = projR((*pbState5Ptr)[0], (*pbState5Ptr)[1], S232Daf::kZPbPlusMm,
                     (*pbState5Ptr)[2], (*pbState5Ptr)[3], kZIftBackMm);
        rVn = projR((*pbState5Ptr)[0], (*pbState5Ptr)[1], S232Daf::kZPbPlusMm,
                    (*pbState5Ptr)[2], (*pbState5Ptr)[3], S232Daf::kZVetoNuMm);
    } else if (goodP && std::isfinite(x0) && std::isfinite(y0) && std::isfinite(z0)) {
        if (collId >= 2u && z0 < -1500.0) {
            rIft = std::hypot(x0, y0);
        } else {
            rIft = projR(x0, y0, z0, tx0, ty0, kZIftBackMm);
        }
        rVn = projR(x0, y0, z0, tx0, ty0, S232Daf::kZVetoNuMm);
    }

    S231Blinding::TrackView v64{};
    v64.valid = true;
    v64.longTracks = std::max<int32_t>(longTracksCount, 1);
    v64.pz0GeV = pz0;
    v64.rMaxS123Mm = rMaxS123;
    v64.rMaxAllMm = rMaxAll;
    v64.rIftMm = rIft;
    v64.rVnMm = rVn;
    v64.thetaMrad = thetaMrad;

    S231Blinding::TrackView v32{};
    v32.valid = true;
    v32.longTracks = v64.longTracks;
    v32.pz0GeV = static_cast<double>(static_cast<float>(pz0));
    v32.rMaxS123Mm = static_cast<double>(static_cast<float>(rMaxS123));
    v32.rMaxAllMm = static_cast<double>(static_cast<float>(rMaxAll));
    v32.rIftMm = static_cast<double>(static_cast<float>(rIft));
    v32.rVnMm = static_cast<double>(static_cast<float>(rVn));
    v32.thetaMrad = static_cast<double>(static_cast<float>(thetaMrad));

    return S231Blinding::isTrackViewInConservativeEmax(v64) ||
           S231Blinding::isTrackViewInConservativeEmax(v32);
}

bool checkTrackViewBlinded4Tuple(const S232Daf::TrackDafResult& rt,
                                 const S232Daf::Track3StInput& tt,
                                 size_t nTracks3) noexcept {
    const double rMaxAll64 = maxPropagateNaN(tt.rMaxS123, rt.rIftMm);
    S231Blinding::TrackView v64{};
    v64.valid = true;
    v64.longTracks = static_cast<int32_t>(nTracks3);
    v64.pz0GeV = rt.pz0BmaGeV;
    v64.rMaxS123Mm = tt.rMaxS123;
    v64.rMaxAllMm = rMaxAll64;
    v64.rIftMm = rt.rIftMm;
    v64.rVnMm = rt.rVnMm;
    v64.thetaMrad = rt.thetaMrad;

    const double pzF = static_cast<double>(static_cast<float>(rt.pz0BmaGeV));
    const double pxF = static_cast<double>(static_cast<float>(rt.px0BmaGeV));
    const double pyF = static_cast<double>(static_cast<float>(rt.py0BmaGeV));
    const double rm123F = static_cast<double>(static_cast<float>(tt.rMaxS123));
    const double rIftCartF = std::hypot(
        static_cast<double>(static_cast<float>(rt.xIftMm)),
        static_cast<double>(static_cast<float>(rt.yIftMm)));
    const double rVnCartF = std::hypot(
        static_cast<double>(static_cast<float>(rt.xVnMm)),
        static_cast<double>(static_cast<float>(rt.yVnMm)));
    const double thetaCartF =
        (std::isfinite(pxF) && std::isfinite(pyF) && std::isfinite(pzF) && pzF > 0.0)
            ? 1000.0 * std::atan2(std::hypot(pxF, pyF), pzF)
            : std::numeric_limits<double>::quiet_NaN();

    S231Blinding::TrackView v32{};
    v32.valid = true;
    v32.longTracks = static_cast<int32_t>(nTracks3);
    v32.pz0GeV = pzF;
    v32.rMaxS123Mm = rm123F;
    v32.rMaxAllMm = static_cast<double>(static_cast<float>(rMaxAll64));
    v32.rIftMm = static_cast<double>(static_cast<float>(rt.rIftMm));
    v32.rVnMm = static_cast<double>(static_cast<float>(rt.rVnMm));
    v32.thetaMrad = static_cast<double>(static_cast<float>(rt.thetaMrad));

    S231Blinding::TrackView vCart = v32;
    vCart.rMaxAllMm = maxPropagateNaN(rm123F, rIftCartF);
    vCart.rIftMm = rIftCartF;
    vCart.rVnMm = rVnCartF;
    vCart.thetaMrad = thetaCartF;

    const double rV2CartF = std::hypot(
        static_cast<double>(static_cast<float>(rt.xV2Mm)),
        static_cast<double>(static_cast<float>(rt.yV2Mm)));
    S231Blinding::TrackView vV2 = vCart;
    vV2.rIftMm = rV2CartF;

    return S231Blinding::isTrackViewInConservativeEmax(v64) ||
           S231Blinding::isTrackViewInConservativeEmax(v32) ||
           S231Blinding::isTrackViewInConservativeEmax(vCart) ||
           S231Blinding::isTrackViewInConservativeEmax(vV2);
}

void writeSummaryJsonAtomic(const std::string& path,
                            uint64_t nEventsRead,
                            uint64_t nEventsWritten,
                            uint64_t nTracks3St,
                            uint64_t nView67BlindedDropped,
                            uint64_t nMlScoresLoaded,
                            uint64_t nMlScoresMatched,
                            uint64_t nMlCtxClustersExported,
                            double wallSec,
                            const S231Blinding::BlindingAuditCounters& ctr,
                            uint64_t data2526SrRows,
                            const CliOptions& opt) {
    const std::string tmpPath = path + ".s233.tmp";
    std::ofstream ofs(tmpPath, std::ios::trunc);
    if (!ofs.is_open()) {
        throw std::runtime_error("Cannot open summary JSON tmp path: " + tmpPath);
    }
    const double usPerEv = (nEventsRead > 0ULL) ? (1.0e6 * wallSec / static_cast<double>(nEventsRead)) : 0.0;
    ofs << std::setprecision(10)
        << "{\n"
        << "  \"schema_version\": " << S233Blinding::kSchemaVersion << ",\n"
        << "  \"guard_version\": \"" << S233Blinding::kGuardVersion << "\",\n"
        << "  \"input_root\": \"" << jsonEscape(opt.inputPath) << "\",\n"
        << "  \"output_npz\": \"" << jsonEscape(opt.outputPath) << "\",\n"
        << "  \"export_ml_ctx_npz\": \"" << jsonEscape(opt.exportMlCtxPath) << "\",\n"
        << "  \"ml_log_odds_npz\": \"" << jsonEscape(opt.mlLogOddsNpzPath) << "\",\n"
        << "  \"mode\": \"" << jsonEscape(opt.mode) << "\",\n"
        << "  \"n_events_read\": " << nEventsRead << ",\n"
        << "  \"n_events\": " << nEventsWritten << ",\n"
        << "  \"n_3st_tracks_processed\": " << nTracks3St << ",\n"
        << "  \"n_view7_blinded_dropped\": " << nView67BlindedDropped << ",\n"
        << "  \"n_view67_blinded_dropped\": " << nView67BlindedDropped << ",\n"
        << "  \"n_ml_scores_loaded\": " << nMlScoresLoaded << ",\n"
        << "  \"n_ml_scores_matched\": " << nMlScoresMatched << ",\n"
        << "  \"n_ml_ctx_clusters_exported\": " << nMlCtxClustersExported << ",\n"
        << "  \"wall_time_sec\": " << jsonNum(wallSec) << ",\n"
        << "  \"us_per_event\": " << jsonNum(usPerEv) << ",\n"
        << "  \"blinding_leaked_data_2526\": " << ctr.blindingLeakedData2526 << ",\n"
        << "  \"data_2526_sr_rows\": " << data2526SrRows << ",\n"
        << "  \"ml_gamma\": " << jsonNum(opt.cfg.ml.gamma) << ",\n"
        << "  \"ml_delta_max\": " << jsonNum(opt.cfg.ml.deltaMax) << ",\n"
        << "  \"gsf_enable\": " << (opt.cfg.gsf.enableGsf ? "true" : "false") << ",\n"
        << "  \"gsf_ncomp\": " << opt.cfg.gsf.nComponents << ",\n"
        << "  \"pb_x0_scale\": " << jsonNum(opt.cfg.baseCfg.pbX0Scale) << ",\n"
        << "  \"rho_scale\": " << jsonNum(opt.cfg.baseCfg.rhoScale) << ",\n"
        << "  \"spa_sweeps\": " << opt.cfg.marked.spaSweeps << ",\n"
        << "  \"align_delta\": ["
        << jsonNum(opt.cfg.baseCfg.alignDelta[0]) << ", " << jsonNum(opt.cfg.baseCfg.alignDelta[1]) << ", "
        << jsonNum(opt.cfg.baseCfg.alignDelta[2]) << ", " << jsonNum(opt.cfg.baseCfg.alignDelta[3]) << ", "
        << jsonNum(opt.cfg.baseCfg.alignDelta[4]) << ", " << jsonNum(opt.cfg.baseCfg.alignDelta[5]) << "]\n"
        << "}\n";
    ofs.flush();
    ofs.close();
    if (!ofs.good() || ofs.fail()) {
        std::remove(tmpPath.c_str());
        throw std::runtime_error("I/O error flushing/closing summary JSON: " + tmpPath);
    }
    if (std::rename(tmpPath.c_str(), path.c_str()) != 0) {
        std::remove(tmpPath.c_str());
        throw std::runtime_error("Atomic rename failed for summary JSON: " + path);
    }
}

}  // namespace

int main(int argc, char** argv) {
    ROOT::DisableImplicitMT();

    try {
        const CliOptions opt = parseArgs(argc, argv);
        const auto tStart = std::chrono::steady_clock::now();

        // Gate A3 self-check on the canonical 14 Context-Only ML features before doing any work
        {
            std::vector<std::string> featNames;
            featNames.reserve(S233Blinding::kNumMlCtx14Features);
            for (const char* fn : S233Blinding::kMlCtx14FeatureNames) featNames.emplace_back(fn);
            S233Blinding::assertExactMlCtx14Allowlist(featNames);
        }

        // Optional M9-Hybrid calibrated log-odds table
        MlLogOddsTable mlTable;
        if (!opt.mlLogOddsNpzPath.empty()) {
            mlTable.loadFromNpz(opt.mlLogOddsNpzPath, opt.mlScoreKey);
        }

        std::unique_ptr<TFile> inFile(TFile::Open(opt.inputPath.c_str(), "READ"));
        if (!inFile || inFile->IsZombie()) {
            throw std::runtime_error("Cannot open input Schema 23301 ROOT micro-vault: " + opt.inputPath);
        }

        TTree* waferTree = dynamic_cast<TTree*>(inFile->Get("s233_wafer_frames"));
        TTree* eventTree = dynamic_cast<TTree*>(inFile->Get("s233_rich_ift"));
        if (!waferTree || !eventTree) {
            throw std::runtime_error("Input ROOT file missing s233_wafer_frames or s233_rich_ift");
        }

        // Gate A2: Hard Schema 23301 NoRedQ check on BOTH eventTree and waferTree
        {
            std::vector<std::string> branchNames;
            for (TTree* tr : {eventTree, waferTree}) {
                TObjArray* branches = tr->GetListOfBranches();
                if (branches) {
                    for (int i = 0; i < branches->GetEntries(); ++i) {
                        if (auto* br = dynamic_cast<TBranch*>(branches->At(i))) {
                            branchNames.emplace_back(br->GetName());
                        }
                    }
                }
            }
            S233Blinding::assertSchema23301NoRedQ(branchNames);
        }

        // 1. Load & deduplicate 48 aligned wafer frames per (run_iov_id, wafer_hash)
        std::unordered_map<uint32_t, std::vector<S232Daf::WaferFrame>> waferMap;
        std::set<uint64_t> seenIovWafer;
        {
            waferTree->SetBranchStatus("*", 0);
            UInt_t wf_iov = 0u;
            UShort_t wf_hash = 0u;
            UChar_t wf_st = 0u, wf_ly = 0u, wf_phi = 0u, wf_sd = 0u;
            Char_t wf_eta = 0;
            Double_t wf_c[3]{}, wf_u[3]{}, wf_v[3]{}, wf_n[3]{};
            Float_t wf_hw = 31.0f, wf_hl = 32.0f, wf_pitch = 0.080f;

            bindRequiredBranch(waferTree, "run_iov_id", &wf_iov);
            bindRequiredBranch(waferTree, "wafer_hash", &wf_hash);
            bindRequiredBranch(waferTree, "station", &wf_st);
            bindRequiredBranch(waferTree, "layer", &wf_ly);
            bindRequiredBranch(waferTree, "phi_mod", &wf_phi);
            bindRequiredBranch(waferTree, "eta_mod", &wf_eta);
            bindRequiredBranch(waferTree, "side", &wf_sd);
            bindRequiredBranch(waferTree, "center_f", wf_c);
            bindRequiredBranch(waferTree, "u_hat_f", wf_u);
            bindRequiredBranch(waferTree, "v_hat_f", wf_v);
            bindRequiredBranch(waferTree, "n_hat_f", wf_n);
            bindRequiredBranch(waferTree, "half_width_u_mm", &wf_hw);
            bindRequiredBranch(waferTree, "half_length_v_mm", &wf_hl);
            bindRequiredBranch(waferTree, "pitch_mm", &wf_pitch);

            const Long64_t nWf = waferTree->GetEntries();
            for (Long64_t i = 0; i < nWf; ++i) {
                if (waferTree->GetEntry(i) <= 0) {
                    throw std::runtime_error("ROOT I/O error reading s233_wafer_frames entry " +
                                             std::to_string(i));
                }
                if (wf_st != 0u) continue;
                const uint64_t dedupKey = (static_cast<uint64_t>(wf_iov) << 16u) |
                                          static_cast<uint64_t>(wf_hash);
                if (!seenIovWafer.insert(dedupKey).second) continue;

                S232Daf::WaferFrame wf;
                wf.waferHash = wf_hash;
                wf.layer = wf_ly;
                wf.side = wf_sd;
                wf.plane6 = static_cast<uint8_t>(2u * wf_ly + wf_sd);
                wf.phiMod = wf_phi;
                wf.etaMod = wf_eta;
                wf.center = S232Daf::Vec3d(wf_c[0], wf_c[1], wf_c[2]);
                wf.uHat = S232Daf::Vec3d(wf_u[0], wf_u[1], wf_u[2]).normalized();
                wf.vHat = S232Daf::Vec3d(wf_v[0], wf_v[1], wf_v[2]).normalized();
                wf.nHat = S232Daf::Vec3d(wf_n[0], wf_n[1], wf_n[2]).normalized();
                wf.halfWidthU = static_cast<double>(wf_hw);
                wf.halfLengthV = static_cast<double>(wf_hl);
                wf.pitchMm = static_cast<double>(wf_pitch);
                waferMap[wf_iov].push_back(wf);
            }
        }

        // 2. Bind ONLY required/used Schema 23301 event branches (saves ZSTD I/O; cl_time_bin NEVER bound!)
        eventTree->SetBranchStatus("*", 0);

        ULong64_t ev_uid64 = 0ULL, ev_event_id = 0ULL;
        UInt_t ev_run = 0u, ev_run_iov_id = 0u, ev_flags_s233 = 0u;
        UShort_t ev_dataset_id = 0u;
        UChar_t ev_is_mc = 0u, ev_sample_kind = 0u, ev_stream_tag = 0u, ev_era_id = 0u;

        std::vector<UChar_t>   *v_trk_coll = nullptr, *v_trk_rank = nullptr, *v_trk_n_layers = nullptr;
        std::vector<UChar_t>   *v_trk_n_hits_st0 = nullptr, *v_trk_n_planes_st0 = nullptr, *v_trk_cov_pd = nullptr;
        std::vector<UChar_t>   *v_trk_st0_n_outliers = nullptr, *v_trk_st0_n_holes = nullptr;
        std::vector<Char_t>    *v_trk_charge = nullptr;
        std::vector<UShort_t>  *v_trk_n_meas = nullptr;
        std::vector<UInt_t>    *v_trk_hit_set = nullptr;
        std::vector<Float_t>   *v_trk_p0 = nullptr, *v_trk_px0 = nullptr, *v_trk_py0 = nullptr, *v_trk_pz0 = nullptr;
        std::vector<Float_t>   *v_trk_x0 = nullptr, *v_trk_y0 = nullptr, *v_trk_z0 = nullptr;
        std::vector<Float_t>   *v_trk_chi2 = nullptr, *v_trk_ndof = nullptr;
        std::vector<Float_t>   *v_trk_r_max_s123 = nullptr, *v_trk_r_max_all = nullptr;
        std::vector<Int_t>     *v_trk_s123_off = nullptr;
        std::vector<UChar_t>   *v_trk_s123_len = nullptr;
        std::vector<ULong64_t> *v_trk_s123_ids = nullptr;
        std::vector<Int_t>     *v_trk_truth_bc_s123 = nullptr, *v_trk_truth_pdg_s123 = nullptr;
        std::vector<Float_t>   *v_trk_truth_pur_s123 = nullptr;
        std::vector<Int_t>     *v_trk_truth_bc_st0 = nullptr, *v_trk_truth_pdg_st0 = nullptr;
        std::vector<Float_t>   *v_trk_truth_pur_st0 = nullptr;

        std::vector<Double_t>  *v_t3_s1_state5 = nullptr, *v_t3_s1_cov15 = nullptr;
        std::vector<Double_t>  *v_t3_pb_state5 = nullptr, *v_t3_pb_jac25 = nullptr, *v_t3_pb_qpre15 = nullptr;
        std::vector<Double_t>  *v_t4bi_s1_state5 = nullptr, *v_t4bi_s1_cov15 = nullptr;

        std::vector<ULong64_t> *v_cl_compact_id = nullptr;
        std::vector<UShort_t>  *v_cl_wafer_hash = nullptr, *v_cl_strip = nullptr;
        std::vector<UShort_t>  *v_cl_strip_min = nullptr, *v_cl_strip_max = nullptr;
        std::vector<UChar_t>   *v_cl_plane6 = nullptr, *v_cl_width = nullptr;
        std::vector<Float_t>   *v_cl_u_loc = nullptr;
        std::vector<Int_t>     *v_cl_truth_bc = nullptr, *v_cl_truth_pdg = nullptr;
        std::vector<Float_t>   *v_cl_truth_p_gev = nullptr, *v_cl_truth_prod_vz = nullptr;
        std::vector<UChar_t>   *v_cl_truth_origin = nullptr, *v_cl_truth_n_part = nullptr;

        bindRequiredBranch(eventTree, "uid64", &ev_uid64);
        bindRequiredBranch(eventTree, "event_id", &ev_event_id);
        bindRequiredBranch(eventTree, "run", &ev_run);
        bindRequiredBranch(eventTree, "dataset_id", &ev_dataset_id);
        bindRequiredBranch(eventTree, "is_mc", &ev_is_mc);
        bindRequiredBranch(eventTree, "sample_kind", &ev_sample_kind);
        bindRequiredBranch(eventTree, "stream_tag", &ev_stream_tag);
        bindRequiredBranch(eventTree, "era_id", &ev_era_id);
        bindRequiredBranch(eventTree, "run_iov_id", &ev_run_iov_id);
        bindRequiredBranch(eventTree, "flags_s233", &ev_flags_s233);

        bindRequiredBranch(eventTree, "trk_coll", &v_trk_coll);
        bindRequiredBranch(eventTree, "trk_rank", &v_trk_rank);
        bindRequiredBranch(eventTree, "trk_charge", &v_trk_charge);
        bindRequiredBranch(eventTree, "trk_n_meas", &v_trk_n_meas);
        bindRequiredBranch(eventTree, "trk_n_layers", &v_trk_n_layers);
        bindRequiredBranch(eventTree, "trk_n_hits_st0", &v_trk_n_hits_st0);
        bindRequiredBranch(eventTree, "trk_n_planes_st0", &v_trk_n_planes_st0);
        bindRequiredBranch(eventTree, "trk_hit_set", &v_trk_hit_set);
        bindRequiredBranch(eventTree, "trk_cov_pd", &v_trk_cov_pd);
        bindRequiredBranch(eventTree, "trk_p0", &v_trk_p0);
        bindRequiredBranch(eventTree, "trk_px0", &v_trk_px0);
        bindRequiredBranch(eventTree, "trk_py0", &v_trk_py0);
        bindRequiredBranch(eventTree, "trk_pz0", &v_trk_pz0);
        bindRequiredBranch(eventTree, "trk_x0", &v_trk_x0);
        bindRequiredBranch(eventTree, "trk_y0", &v_trk_y0);
        bindRequiredBranch(eventTree, "trk_z0", &v_trk_z0);
        bindRequiredBranch(eventTree, "trk_chi2", &v_trk_chi2);
        bindRequiredBranch(eventTree, "trk_ndof", &v_trk_ndof);
        bindRequiredBranch(eventTree, "trk_r_max_s123", &v_trk_r_max_s123);
        bindRequiredBranch(eventTree, "trk_r_max_all", &v_trk_r_max_all);
        bindRequiredBranch(eventTree, "trk_s123_off", &v_trk_s123_off);
        bindRequiredBranch(eventTree, "trk_s123_len", &v_trk_s123_len);
        bindRequiredBranch(eventTree, "trk_s123_ids", &v_trk_s123_ids);
        const bool hasTrkTruthBcS123 = bindOptionalBranch(eventTree, "trk_truth_bc_s123", &v_trk_truth_bc_s123);
        const bool hasTrkTruthPdgS123 = bindOptionalBranch(eventTree, "trk_truth_pdg_s123", &v_trk_truth_pdg_s123);
        const bool hasTrkTruthPurS123 = bindOptionalBranch(eventTree, "trk_truth_pur_s123", &v_trk_truth_pur_s123);
        const bool hasTrkTruthBcSt0 = bindOptionalBranch(eventTree, "trk_truth_bc_st0", &v_trk_truth_bc_st0);
        const bool hasTrkTruthPdgSt0 = bindOptionalBranch(eventTree, "trk_truth_pdg_st0", &v_trk_truth_pdg_st0);
        const bool hasTrkTruthPurSt0 = bindOptionalBranch(eventTree, "trk_truth_pur_st0", &v_trk_truth_pur_st0);
        const bool hasSt0Outliers = bindOptionalBranch(eventTree, "trk_st0_n_outliers", &v_trk_st0_n_outliers);
        const bool hasSt0Holes = bindOptionalBranch(eventTree, "trk_st0_n_holes", &v_trk_st0_n_holes);

        bindRequiredBranch(eventTree, "t3_s1_state5", &v_t3_s1_state5);
        bindRequiredBranch(eventTree, "t3_s1_cov15", &v_t3_s1_cov15);
        bindRequiredBranch(eventTree, "t3_pb_state5", &v_t3_pb_state5);
        bindRequiredBranch(eventTree, "t3_pb_jac25", &v_t3_pb_jac25);
        bindRequiredBranch(eventTree, "t3_pb_qpre15", &v_t3_pb_qpre15);
        const bool hasT4BiS1 = bindOptionalBranch(eventTree, "t4bi_s1_state5", &v_t4bi_s1_state5) &&
                               bindOptionalBranch(eventTree, "t4bi_s1_cov15", &v_t4bi_s1_cov15);

        bindRequiredBranch(eventTree, "cl_compact_id", &v_cl_compact_id);
        bindRequiredBranch(eventTree, "cl_wafer_hash", &v_cl_wafer_hash);
        bindRequiredBranch(eventTree, "cl_plane6", &v_cl_plane6);
        bindRequiredBranch(eventTree, "cl_strip", &v_cl_strip);
        bindRequiredBranch(eventTree, "cl_width", &v_cl_width);
        bindRequiredBranch(eventTree, "cl_u_loc", &v_cl_u_loc);
        const bool hasClTruthBc = bindOptionalBranch(eventTree, "cl_truth_bc", &v_cl_truth_bc);
        const bool hasClTruthPdg = bindOptionalBranch(eventTree, "cl_truth_pdg", &v_cl_truth_pdg);
        const bool hasClTruthP = bindOptionalBranch(eventTree, "cl_truth_p_gev", &v_cl_truth_p_gev);
        const bool hasStripSpan = bindOptionalBranch(eventTree, "cl_strip_min", &v_cl_strip_min) &&
                                  bindOptionalBranch(eventTree, "cl_strip_max", &v_cl_strip_max);
        const bool hasTruthOrigin = bindOptionalBranch(eventTree, "cl_truth_origin", &v_cl_truth_origin);
        const bool hasTruthProdVz = bindOptionalBranch(eventTree, "cl_truth_prod_vz_mm", &v_cl_truth_prod_vz);
        const bool hasTruthNPart = bindOptionalBranch(eventTree, "cl_truth_n_part", &v_cl_truth_n_part);

        // Explicitly guarantee cl_time_bin stays disabled (belt-and-suspenders Gate A3 ban!)
        if (eventTree->GetBranch("cl_time_bin")) {
            eventTree->SetBranchStatus("cl_time_bin", 0);
        }

        const Long64_t totalEntries = eventTree->GetEntries();
        const Long64_t nProc = (opt.maxEvents >= 0 && opt.maxEvents < totalEntries)
                                   ? opt.maxEvents
                                   : totalEntries;
        if (nProc > 0 && waferMap.empty()) {
            throw std::runtime_error("No Station-0 wafer frames loaded from s233_wafer_frames!");
        }
        const size_t nCap = static_cast<size_t>(std::max<Long64_t>(nProc, 0));
        const bool writeOverlay = !opt.outputPath.empty();
        const bool writeMlCtx = !opt.exportMlCtxPath.empty();
        const bool emitAblations = opt.cfg.computeAblations;
        const bool emitMlLogOdds = (opt.cfg.ml.gamma > 0.0);
        const bool useMlScores = emitMlLogOdds && !mlTable.empty();

        auto reserveIf = [nCap](auto& vec, bool active) {
            if (active) vec.reserve(nCap);
        };

        // 3. Pre-reserve compact SoA overlay buffers
        std::vector<uint64_t> out_uid64, out_event_id;
        std::vector<uint32_t> out_run, out_run_iov_id, out_flags_s233, out_daf_hit_set;
        std::vector<uint16_t> out_dataset_id, out_n_cl_ift;
        std::vector<uint8_t>  out_is_mc, out_sample_kind, out_stream_tag, out_era_id, out_n_3st;
        std::vector<uint8_t>  out_daf_valid, out_m3_n_hits, out_m4_n_hits, out_m5_n_hits;
        std::vector<uint8_t>  out_has_stereo_nonbend, out_n_planes_active, out_n_layers_active;
        std::vector<uint8_t>  out_daf_n_true_hits_st0, out_m7_n_true_hits_st0;
        std::vector<uint8_t>  out_spa_n_subcentroids, out_n_comp_hadron_trklts, out_vtx_n_hadron_trklts;
        std::vector<uint8_t>  out_vtx_valid, out_n_albedo_penalized;
        std::vector<int8_t>   out_daf_charge;

        std::vector<double>   out_t3_s1_kappa, out_t3_s1_sigma_kappa;
        std::vector<double>   out_t4bi_s1_kappa, out_t4bi_s1_sigma_kappa;
        std::vector<double>   out_m3_kappa, out_m4_kappa, out_m5_kappa, out_m6_kappa;
        std::vector<double>   out_m7_kappa_bma, out_m7_sigma_kappa_bma;
        std::vector<double>   out_m8a_kappa, out_m8b_kappa, out_m8c_kappa;
        std::vector<double>   out_gsf_kappa, out_gsf_kappa_bma, out_gsf_sigma_kappa_bma;

        std::vector<float>    out_t3_s1_tx, out_t3_s1_ty, out_t3_r_max_s123;
        std::vector<float>    out_ml_log_odds_mean;
        std::vector<float>    out_m3_sigma_kappa, out_m4_sigma_kappa, out_m4_llr;
        std::vector<float>    out_m5_sigma_kappa, out_m6_sigma_kappa_daf;
        std::vector<float>    out_m6_sigma_kappa_pdaf, out_m6_sigma_kappa_spread, out_gamma_pb;
        std::vector<float>    out_m7_ln_bf_ift, out_m7_p_ift, out_m7_n_eff;
        std::vector<float>    out_m8a_sigma_kappa, out_m8a_p_gsf_qpos;
        std::vector<float>    out_m8b_sigma_kappa, out_m8b_ln_bf_ift, out_m8b_p_ift, out_m8b_n_eff;
        std::vector<float>    out_m8c_sigma_kappa, out_m8c_ln_bf_ift, out_m8c_p_ift;
        std::vector<float>    out_gsf_sigma_kappa_daf, out_gsf_sigma_kappa_pdaf, out_gsf_sigma_kappa_spread;
        std::vector<float>    out_p_gsf_qpos, out_gsf_core_prob, out_gsf_shoulder_prob, out_gsf_tail_prob;
        std::vector<float>    out_chi2_kink_gsf, out_ln_bf_gsf, out_p_ift_gsf;
        std::vector<float>    out_spa_max_delta, out_vtx_x_mm, out_vtx_y_mm, out_vtx_z_mm, out_vtx_chi2_red;

        std::vector<float>    out_delta_i_kappa, out_f_info;
        std::vector<float>    out_chi2_int_red, out_p_int, out_ndof_int;
        std::vector<float>    out_z_kappa_exact, out_z_nonbend, out_chi2_kink_pb;
        std::vector<float>    out_n_eff, out_sum_eff_active, out_f_active;
        std::vector<float>    out_ln_bf_ift, out_p_ift, out_dlnl_12, out_f_merged;
        std::vector<float>    out_daf_p0, out_daf_px0, out_daf_py0, out_daf_pz0;
        std::vector<float>    out_daf_x0, out_daf_y0, out_daf_z0, out_daf_tx, out_daf_ty;
        std::vector<float>    out_daf_x_vn, out_daf_y_vn, out_daf_x_v1, out_daf_y_v1;
        std::vector<float>    out_daf_x_v2, out_daf_y_v2, out_daf_x_trig, out_daf_y_trig;
        std::vector<float>    out_daf_r_ift, out_daf_r_vn, out_daf_theta_mrad;
        std::vector<float>    out_daf_r_max_s123, out_daf_r_max_all;
        std::vector<int32_t>  out_daf_truth_bc_st0, out_daf_truth_pdg_st0, out_m7_truth_bc_st0;
        std::vector<float>    out_daf_truth_pur_st0;

        // Pre-reserve ALL overlay vectors to eliminate 2x reallocation RSS spikes!
        reserveIf(out_uid64, writeOverlay); reserveIf(out_event_id, writeOverlay);
        reserveIf(out_run, writeOverlay); reserveIf(out_run_iov_id, writeOverlay);
        reserveIf(out_flags_s233, writeOverlay); reserveIf(out_daf_hit_set, writeOverlay);
        reserveIf(out_dataset_id, writeOverlay); reserveIf(out_n_cl_ift, writeOverlay);
        reserveIf(out_is_mc, writeOverlay); reserveIf(out_sample_kind, writeOverlay);
        reserveIf(out_stream_tag, writeOverlay); reserveIf(out_era_id, writeOverlay);
        reserveIf(out_n_3st, writeOverlay); reserveIf(out_daf_valid, writeOverlay);
        reserveIf(out_m3_n_hits, writeOverlay && emitAblations); reserveIf(out_m4_n_hits, writeOverlay);
        reserveIf(out_m5_n_hits, writeOverlay && emitAblations); reserveIf(out_has_stereo_nonbend, writeOverlay);
        reserveIf(out_n_planes_active, writeOverlay); reserveIf(out_n_layers_active, writeOverlay);
        reserveIf(out_daf_n_true_hits_st0, writeOverlay); reserveIf(out_m7_n_true_hits_st0, writeOverlay && emitAblations);
        reserveIf(out_spa_n_subcentroids, writeOverlay); reserveIf(out_n_comp_hadron_trklts, writeOverlay);
        reserveIf(out_vtx_n_hadron_trklts, writeOverlay); reserveIf(out_vtx_valid, writeOverlay);
        reserveIf(out_n_albedo_penalized, writeOverlay); reserveIf(out_daf_charge, writeOverlay);
        reserveIf(out_t3_s1_kappa, writeOverlay); reserveIf(out_t3_s1_sigma_kappa, writeOverlay);
        reserveIf(out_t4bi_s1_kappa, writeOverlay); reserveIf(out_t4bi_s1_sigma_kappa, writeOverlay);
        reserveIf(out_m3_kappa, writeOverlay && emitAblations); reserveIf(out_m4_kappa, writeOverlay);
        reserveIf(out_m5_kappa, writeOverlay && emitAblations); reserveIf(out_m6_kappa, writeOverlay);
        reserveIf(out_m7_kappa_bma, writeOverlay && emitAblations); reserveIf(out_m7_sigma_kappa_bma, writeOverlay && emitAblations);
        reserveIf(out_m8a_kappa, writeOverlay && emitAblations); reserveIf(out_m8b_kappa, writeOverlay && emitAblations);
        reserveIf(out_m8c_kappa, writeOverlay); reserveIf(out_gsf_kappa, writeOverlay);
        reserveIf(out_gsf_kappa_bma, writeOverlay); reserveIf(out_gsf_sigma_kappa_bma, writeOverlay);
        reserveIf(out_t3_s1_tx, writeOverlay); reserveIf(out_t3_s1_ty, writeOverlay);
        reserveIf(out_t3_r_max_s123, writeOverlay);
        reserveIf(out_ml_log_odds_mean, writeOverlay && emitMlLogOdds);
        reserveIf(out_m3_sigma_kappa, writeOverlay && emitAblations); reserveIf(out_m4_sigma_kappa, writeOverlay);
        reserveIf(out_m4_llr, writeOverlay); reserveIf(out_m5_sigma_kappa, writeOverlay && emitAblations);
        reserveIf(out_m6_sigma_kappa_daf, writeOverlay); reserveIf(out_m6_sigma_kappa_pdaf, writeOverlay);
        reserveIf(out_m6_sigma_kappa_spread, writeOverlay); reserveIf(out_gamma_pb, writeOverlay);
        reserveIf(out_m7_ln_bf_ift, writeOverlay && emitAblations); reserveIf(out_m7_p_ift, writeOverlay && emitAblations);
        reserveIf(out_m7_n_eff, writeOverlay && emitAblations); reserveIf(out_m8a_sigma_kappa, writeOverlay && emitAblations);
        reserveIf(out_m8a_p_gsf_qpos, writeOverlay && emitAblations); reserveIf(out_m8b_sigma_kappa, writeOverlay && emitAblations);
        reserveIf(out_m8b_ln_bf_ift, writeOverlay && emitAblations); reserveIf(out_m8b_p_ift, writeOverlay && emitAblations);
        reserveIf(out_m8b_n_eff, writeOverlay && emitAblations); reserveIf(out_m8c_sigma_kappa, writeOverlay);
        reserveIf(out_m8c_ln_bf_ift, writeOverlay); reserveIf(out_m8c_p_ift, writeOverlay);
        reserveIf(out_gsf_sigma_kappa_daf, writeOverlay); reserveIf(out_gsf_sigma_kappa_pdaf, writeOverlay);
        reserveIf(out_gsf_sigma_kappa_spread, writeOverlay); reserveIf(out_p_gsf_qpos, writeOverlay);
        reserveIf(out_gsf_core_prob, writeOverlay); reserveIf(out_gsf_shoulder_prob, writeOverlay);
        reserveIf(out_gsf_tail_prob, writeOverlay); reserveIf(out_chi2_kink_gsf, writeOverlay);
        reserveIf(out_ln_bf_gsf, writeOverlay); reserveIf(out_p_ift_gsf, writeOverlay);
        reserveIf(out_spa_max_delta, writeOverlay); reserveIf(out_vtx_x_mm, writeOverlay);
        reserveIf(out_vtx_y_mm, writeOverlay); reserveIf(out_vtx_z_mm, writeOverlay);
        reserveIf(out_vtx_chi2_red, writeOverlay); reserveIf(out_delta_i_kappa, writeOverlay);
        reserveIf(out_f_info, writeOverlay); reserveIf(out_chi2_int_red, writeOverlay);
        reserveIf(out_p_int, writeOverlay); reserveIf(out_ndof_int, writeOverlay);
        reserveIf(out_z_kappa_exact, writeOverlay); reserveIf(out_z_nonbend, writeOverlay);
        reserveIf(out_chi2_kink_pb, writeOverlay); reserveIf(out_n_eff, writeOverlay);
        reserveIf(out_sum_eff_active, writeOverlay); reserveIf(out_f_active, writeOverlay);
        reserveIf(out_ln_bf_ift, writeOverlay); reserveIf(out_p_ift, writeOverlay);
        reserveIf(out_dlnl_12, writeOverlay); reserveIf(out_f_merged, writeOverlay);
        reserveIf(out_daf_p0, writeOverlay); reserveIf(out_daf_px0, writeOverlay);
        reserveIf(out_daf_py0, writeOverlay); reserveIf(out_daf_pz0, writeOverlay);
        reserveIf(out_daf_x0, writeOverlay); reserveIf(out_daf_y0, writeOverlay);
        reserveIf(out_daf_z0, writeOverlay); reserveIf(out_daf_tx, writeOverlay);
        reserveIf(out_daf_ty, writeOverlay); reserveIf(out_daf_x_vn, writeOverlay);
        reserveIf(out_daf_y_vn, writeOverlay); reserveIf(out_daf_x_v1, writeOverlay);
        reserveIf(out_daf_y_v1, writeOverlay); reserveIf(out_daf_x_v2, writeOverlay);
        reserveIf(out_daf_y_v2, writeOverlay); reserveIf(out_daf_x_trig, writeOverlay);
        reserveIf(out_daf_y_trig, writeOverlay); reserveIf(out_daf_r_ift, writeOverlay);
        reserveIf(out_daf_r_vn, writeOverlay); reserveIf(out_daf_theta_mrad, writeOverlay);
        reserveIf(out_daf_r_max_s123, writeOverlay); reserveIf(out_daf_r_max_all, writeOverlay);
        reserveIf(out_daf_truth_bc_st0, writeOverlay); reserveIf(out_daf_truth_pdg_st0, writeOverlay);
        reserveIf(out_m7_truth_bc_st0, writeOverlay && emitAblations); reserveIf(out_daf_truth_pur_st0, writeOverlay);

        // Optional multi-track arrays (pre-reserved to avoid reallocation spikes)
        std::vector<int32_t>  mt_evt_off;
        std::vector<uint8_t>  mt_coll, mt_rank, mt_n_layers, mt_n_hits_st0, mt_n_planes_st0;
        std::vector<uint8_t>  mt_st0_n_outliers, mt_st0_n_holes;
        std::vector<int8_t>   mt_charge;
        std::vector<uint16_t> mt_n_meas;
        std::vector<uint32_t> mt_hit_set;
        std::vector<float>    mt_p0, mt_px0, mt_py0, mt_pz0, mt_x0, mt_y0, mt_z0;
        std::vector<float>    mt_chi2, mt_ndof, mt_r_max_s123, mt_r_max_all;
        std::vector<int32_t>  mt_truth_bc_s123, mt_truth_pdg_s123, mt_truth_bc_st0, mt_truth_pdg_st0;
        std::vector<float>    mt_truth_pur_s123, mt_truth_pur_st0;
        std::vector<int32_t>  mt_s123_off;
        std::vector<uint8_t>  mt_s123_len;
        std::vector<uint64_t> mt_s123_ids;

        if (writeOverlay && opt.emitMultiTrackArrays) {
            const size_t mtCap = nCap * 3u;
            mt_evt_off.reserve(nCap + 1u);
            mt_evt_off.push_back(0);
            mt_coll.reserve(mtCap); mt_rank.reserve(mtCap); mt_n_layers.reserve(mtCap);
            mt_n_hits_st0.reserve(mtCap); mt_n_planes_st0.reserve(mtCap);
            mt_st0_n_outliers.reserve(mtCap); mt_st0_n_holes.reserve(mtCap);
            mt_charge.reserve(mtCap); mt_n_meas.reserve(mtCap); mt_hit_set.reserve(mtCap);
            mt_p0.reserve(mtCap); mt_px0.reserve(mtCap); mt_py0.reserve(mtCap); mt_pz0.reserve(mtCap);
            mt_x0.reserve(mtCap); mt_y0.reserve(mtCap); mt_z0.reserve(mtCap);
            mt_chi2.reserve(mtCap); mt_ndof.reserve(mtCap);
            mt_r_max_s123.reserve(mtCap); mt_r_max_all.reserve(mtCap);
            mt_truth_bc_s123.reserve(mtCap); mt_truth_pdg_s123.reserve(mtCap);
            mt_truth_pur_s123.reserve(mtCap); mt_truth_bc_st0.reserve(mtCap);
            mt_truth_pdg_st0.reserve(mtCap); mt_truth_pur_st0.reserve(mtCap);
            mt_s123_off.reserve(mtCap); mt_s123_len.reserve(mtCap);
            mt_s123_ids.reserve(mtCap * 16u);
        }

        // Optional ML Context-Only 14-feature export buffers (CSR ragged per event; <i8 offsets!)
        std::vector<int64_t>  ml_ev_cl_off;
        std::vector<uint64_t> ml_ev_uid64;
        std::vector<uint32_t> ml_ev_run, ml_ev_flags_s233;
        std::vector<uint16_t> ml_ev_dataset_id, ml_ev_nc0;
        std::vector<uint8_t>  ml_ev_is_mc, ml_ev_sample_kind, ml_ev_stream_tag, ml_ev_era_id;
        std::vector<int32_t>  ml_ev_lead3_bc, ml_ev_lead3_pdg;
        std::vector<float>    ml_ev_seed4_flat, ml_ev_seed_sigmas_flat;
        std::vector<float>    ml_cl_ctx14_flat, ml_cl_pull0_diag, ml_cl_geom_edge5_flat;
        std::vector<uint64_t> ml_cl_compact_id;
        std::vector<uint8_t>  ml_cl_plane6, ml_cl_truth_origin, ml_cl_truth_n_part;
        std::vector<int8_t>   ml_cl_label5;
        std::vector<int32_t>  ml_cl_truth_bc;
        bool anyMcInMlExport = false;

        if (writeMlCtx) {
            ml_ev_cl_off.reserve(nCap + 1u);
            ml_ev_cl_off.push_back(0);
            ml_ev_uid64.reserve(nCap);
            ml_ev_run.reserve(nCap);
            ml_ev_dataset_id.reserve(nCap);
            ml_ev_is_mc.reserve(nCap);
            ml_ev_sample_kind.reserve(nCap);
            ml_ev_stream_tag.reserve(nCap);
            ml_ev_era_id.reserve(nCap);
            ml_ev_flags_s233.reserve(nCap);
            ml_ev_nc0.reserve(nCap);
            ml_ev_lead3_bc.reserve(nCap);
            ml_ev_lead3_pdg.reserve(nCap);
            ml_ev_seed4_flat.reserve(nCap * 4u);
            ml_ev_seed_sigmas_flat.reserve(nCap * 3u);
        }

        // 4. Event loop with fail-closed 7-view blinding verification
        S231Blinding::BlindingAuditCounters auditCtr{};
        uint64_t data2526SrRows = 0ULL;
        uint64_t nTracks3StTotal = 0ULL;
        uint64_t nView67BlindedDropped = 0ULL;
        uint64_t nMlScoresMatched = 0ULL;
        uint64_t nEventsKept = 0ULL;

        for (Long64_t iEv = 0; iEv < nProc; ++iEv) {
            if (eventTree->GetEntry(iEv) <= 0) {
                throw std::runtime_error("ROOT I/O error reading s233_rich_ift entry " +
                                         std::to_string(iEv));
            }

            // Gate A1 fail-closed 7-view stored-row + stream_tag + CleanAlignment check on EVERY row!
            const bool isMc = (ev_is_mc != 0u);
            const bool safe = S233Blinding::verifyStoredRowSafe7View(
                isMc, ev_run, ev_flags_s233, nullptr, auditCtr);
            bool badStreamOrClean = false;
            if (!isMc && ev_run > S231Blinding::kUnblindedMaxRun &&
                ev_stream_tag != 2u && ev_stream_tag != 3u) {
                ++data2526SrRows;
                ++auditCtr.blindingLeakedData2526;
                badStreamOrClean = true;
            }
            const bool hasCleanTagOrFlag =
                (ev_stream_tag == 4u) ||
                ((ev_flags_s233 & S233Blinding::kFlagIsCleanAlignRaw) != 0u);
            if (hasCleanTagOrFlag &&
                (isMc || !S233Blinding::isCommissioningCleanAlignRun(ev_run))) {
                if (!isMc && (ev_run == 0u || ev_run > S231Blinding::kUnblindedMaxRun)) {
                    ++auditCtr.blindingLeakedData2526;
                }
                badStreamOrClean = true;
            }
            if (!safe || badStreamOrClean || auditCtr.blindingLeakedData2526 > 0ULL || data2526SrRows > 0ULL) {
                std::cerr << "[FATAL][GATE A1] NoRedQBlindingGuard-v3.2 violation on run=" << ev_run
                          << " event_id=" << ev_event_id << " stream_tag=" << int(ev_stream_tag)
                          << " flags_s233=0x" << std::hex << ev_flags_s233 << std::dec << "\n";
                return 2;
            }

            auto wfIt = waferMap.find(ev_run_iov_id);
            if (wfIt == waferMap.end() || wfIt->second.empty()) {
                throw std::runtime_error("Missing wafer frames for run_iov_id=" +
                                         std::to_string(ev_run_iov_id) + " (run=" +
                                         std::to_string(ev_run) + ")");
            }
            const auto& eventWafers = wfIt->second;

            // Build Track3StInput vector from Block B + Block C (plus lead Block C2 CKF_4ST_Bi)
            const size_t nTrkAll = v_trk_coll ? v_trk_coll->size() : 0u;
            size_t n3stInBlockB = 0u;
            std::array<int32_t, 5> collCounts{0, 0, 0, 0, 0};
            for (size_t t = 0; t < nTrkAll; ++t) {
                const uint8_t cid = (*v_trk_coll)[t];
                if (cid < 5u) ++collCounts[cid];
                if (cid == 0u) ++n3stInBlockB;
            }
            const size_t n3stC = v_t3_s1_state5 ? (v_t3_s1_state5->size() / 5u) : 0u;
            const size_t n3st = std::min(n3stInBlockB, n3stC);

            std::vector<S232Daf::Track3StInput> tracks3;
            std::vector<size_t> c3ToBlockB;
            tracks3.reserve(n3st);
            c3ToBlockB.reserve(n3st);
            size_t c3Idx = 0u;
            size_t c4Idx = 0u;
            double lead4biS1Kappa = std::numeric_limits<double>::quiet_NaN();
            double lead4biS1SigmaKappa = std::numeric_limits<double>::quiet_NaN();
            bool haveLead4biRank0 = false;
            bool haveLead4biAny = false;

            for (size_t t = 0; t < nTrkAll; ++t) {
                const uint8_t cid = (*v_trk_coll)[t];
                if (cid == 0u && c3Idx < n3st) {
                    S232Daf::Track3StInput ti;
                    ti.rank = (*v_trk_rank)[t];
                    ti.charge = static_cast<int8_t>((*v_trk_charge)[t]);
                    ti.rMaxS123 = static_cast<double>((*v_trk_r_max_s123)[t]);
                    ti.chi2 = static_cast<double>((*v_trk_chi2)[t]);
                    ti.ndof = static_cast<double>((*v_trk_ndof)[t]);
                    ti.nLayers = (*v_trk_n_layers)[t];
                    ti.hitSetS123 = (*v_trk_hit_set)[t];
                    ti.zPbRefMm = S232Daf::kZPbPlusMm;

                    const size_t o5 = 5u * c3Idx;
                    const size_t o15 = 15u * c3Idx;
                    const size_t o25 = 25u * c3Idx;
                    if (o5 + 5u <= v_t3_s1_state5->size() &&
                        o15 + 15u <= v_t3_s1_cov15->size() &&
                        o5 + 5u <= v_t3_pb_state5->size() &&
                        o25 + 25u <= v_t3_pb_jac25->size() &&
                        o15 + 15u <= v_t3_pb_qpre15->size()) {
                        for (int j = 0; j < 5; ++j) {
                            ti.s1State5[j] = (*v_t3_s1_state5)[o5 + static_cast<size_t>(j)];
                            ti.pbState5[j] = (*v_t3_pb_state5)[o5 + static_cast<size_t>(j)];
                        }
                        ti.s1Cov5 = S232Daf::unpackSym5(&(*v_t3_s1_cov15)[o15]);
                        ti.pbJac5 = S232Daf::unpackRowMajor5(&(*v_t3_pb_jac25)[o25]);
                        ti.pbQpre5 = S232Daf::unpackSym5(&(*v_t3_pb_qpre15)[o15]);
                        const bool allFinite = ti.s1State5.allFinite() && ti.s1Cov5.allFinite() &&
                                               ti.pbState5.allFinite() && ti.pbJac5.allFinite() &&
                                               ti.pbQpre5.allFinite();
                        ti.valid = allFinite && ((*v_trk_cov_pd)[t] != 0u) && (ti.s1Cov5(4, 4) > 0.0);
                    }
                    tracks3.push_back(ti);
                    c3ToBlockB.push_back(t);
                    ++c3Idx;
                } else if (cid == 4u) {
                    if (hasT4BiS1 && v_t4bi_s1_state5 && v_t4bi_s1_cov15) {
                        const size_t o5 = 5u * c4Idx;
                        const size_t o15 = 15u * c4Idx;
                        if (o5 + 5u <= v_t4bi_s1_state5->size() &&
                            o15 + 15u <= v_t4bi_s1_cov15->size() &&
                            (*v_trk_cov_pd)[t] != 0u) {
                            const double kap = (*v_t4bi_s1_state5)[o5 + 4u];
                            const S232Daf::Mat5d c5 = S232Daf::unpackSym5(&(*v_t4bi_s1_cov15)[o15]);
                            const double varK = c5(4, 4);
                            if (std::isfinite(kap) && std::isfinite(varK) && varK > 0.0) {
                                const bool isRank0 = ((*v_trk_rank)[t] == 0u);
                                if (isRank0 && !haveLead4biRank0) {
                                    lead4biS1Kappa = kap;
                                    lead4biS1SigmaKappa = std::sqrt(varK);
                                    haveLead4biRank0 = true;
                                    haveLead4biAny = true;
                                } else if (!haveLead4biAny) {
                                    lead4biS1Kappa = kap;
                                    lead4biS1SigmaKappa = std::sqrt(varK);
                                    haveLead4biAny = true;
                                }
                            }
                        }
                    }
                    ++c4Idx;
                }
            }
            nTracks3StTotal += tracks3.size();

            // Unified canonical leadIdx selection matching S233M8::solveEventM8 100%
            size_t leadIdx = 0u;
            const bool hasValidLead3St = S233M8::selectLeadValidTrackIdx(tracks3, leadIdx);
            int32_t lead3stTruthBcS123 = 0;
            int32_t lead3stTruthPdgS123 = 0;
            if (hasValidLead3St && leadIdx < c3ToBlockB.size()) {
                const size_t tb = c3ToBlockB[leadIdx];
                if (hasTrkTruthBcS123 && v_trk_truth_bc_s123 && tb < v_trk_truth_bc_s123->size()) {
                    lead3stTruthBcS123 = (*v_trk_truth_bc_s123)[tb];
                }
                if (hasTrkTruthPdgS123 && v_trk_truth_pdg_s123 && tb < v_trk_truth_pdg_s123->size()) {
                    lead3stTruthPdgS123 = (*v_trk_truth_pdg_s123)[tb];
                }
            }

            const size_t nCl = v_cl_compact_id ? v_cl_compact_id->size() : 0u;
            std::vector<S233M8::IftCluster233> clusters;
            clusters.reserve(nCl);
            for (size_t c = 0; c < nCl; ++c) {
                S233M8::IftCluster233 cl;
                cl.compactId = (*v_cl_compact_id)[c];
                cl.waferHash = (*v_cl_wafer_hash)[c];
                cl.plane6 = (*v_cl_plane6)[c];
                cl.strip = (*v_cl_strip)[c];
                cl.width = std::max<uint8_t>((*v_cl_width)[c], 1u);
                if (hasStripSpan && v_cl_strip_min && v_cl_strip_max &&
                    c < v_cl_strip_min->size() && c < v_cl_strip_max->size()) {
                    cl.stripMin = (*v_cl_strip_min)[c];
                    cl.stripMax = (*v_cl_strip_max)[c];
                } else {
                    cl.stripMin = cl.strip;
                    cl.stripMax = static_cast<uint16_t>(cl.strip + cl.width - 1u);
                }
                cl.timeBinAuditOnly = 0u; // Hard-banned from M8/ML!
                cl.uLoc = static_cast<double>((*v_cl_u_loc)[c]);
                cl.truthBc = (hasClTruthBc && v_cl_truth_bc && c < v_cl_truth_bc->size())
                                 ? (*v_cl_truth_bc)[c]
                                 : 0;
                cl.truthPdg = (hasClTruthPdg && v_cl_truth_pdg && c < v_cl_truth_pdg->size())
                                  ? (*v_cl_truth_pdg)[c]
                                  : 0;
                cl.truthPGeV = (hasClTruthP && v_cl_truth_p_gev && c < v_cl_truth_p_gev->size())
                                   ? static_cast<double>((*v_cl_truth_p_gev)[c])
                                   : 0.0;
                cl.truthOrigin = (hasTruthOrigin && v_cl_truth_origin && c < v_cl_truth_origin->size())
                                     ? (*v_cl_truth_origin)[c]
                                     : 0u;
                cl.truthProdVzMm = (hasTruthProdVz && v_cl_truth_prod_vz && c < v_cl_truth_prod_vz->size())
                                       ? (*v_cl_truth_prod_vz)[c]
                                       : std::numeric_limits<float>::quiet_NaN();
                cl.truthNPart = (hasTruthNPart && v_cl_truth_n_part && c < v_cl_truth_n_part->size())
                                    ? (*v_cl_truth_n_part)[c]
                                    : 0u;
                if (useMlScores) {
                    double lo = 0.0;
                    if (mlTable.lookup(ev_uid64, cl.compactId, lo)) {
                        cl.mlLogOdds = lo;
                        cl.hasMlLogOdds = true;
                        ++nMlScoresMatched;
                    }
                }
                clusters.push_back(cl);
            }

            S233M8::EventM8Output evOut;
            if (hasValidLead3St) {
                evOut = S233M8::solveEventM8(
                    tracks3, eventWafers, clusters, opt.cfg,
                    writeMlCtx, isMc, lead3stTruthBcS123);
            }

            const bool hasLeadM8 =
                hasValidLead3St && (leadIdx < evOut.tracks.size()) && evOut.tracks[leadIdx].valid;

            // NoRedQBlindingGuard-v3.2 ALL-TRACK 7-view RAM firewall (views 0..4 + 5 + 6)!
            if (!isMc && ev_run > S231Blinding::kUnblindedMaxRun) {
                const bool isCollEv = (ev_flags_s233 & S231Blinding::kFlagIsColl) != 0u;
                const bool isW12Ev =
                    (ev_flags_s233 & (S231Blinding::kFlagIsW1Prompt2H |
                                      S231Blinding::kFlagIsW2NegMirror)) != 0u;
                // Direct RAM re-check of upstream views 0..4 (v_trk_coll in {0..4})
                if (isCollEv && !isW12Ev) {
                    size_t c3Chk = 0u;
                    bool anyRankGt0InEmax = false;
                    int nActiveViews04 = 0;
                    for (size_t t = 0; t < nTrkAll; ++t) {
                        const uint8_t cid = (*v_trk_coll)[t];
                        const S232Daf::Vec5d* pbPtr = nullptr;
                        if (cid == 0u) {
                            if (c3Chk < tracks3.size() && tracks3[c3Chk].valid) {
                                pbPtr = &tracks3[c3Chk].pbState5;
                            }
                            ++c3Chk;
                        }
                        if (cid >= 5u) continue;
                        ++nActiveViews04;
                        const bool rowInEmax = checkBlockBTrackBlinded4Tuple(
                            cid,
                            static_cast<double>((*v_trk_px0)[t]),
                            static_cast<double>((*v_trk_py0)[t]),
                            static_cast<double>((*v_trk_pz0)[t]),
                            static_cast<double>((*v_trk_x0)[t]),
                            static_cast<double>((*v_trk_y0)[t]),
                            static_cast<double>((*v_trk_z0)[t]),
                            static_cast<double>((*v_trk_r_max_s123)[t]),
                            static_cast<double>((*v_trk_r_max_all)[t]),
                            pbPtr,
                            collCounts[cid]);
                        if (rowInEmax) {
                            if ((*v_trk_rank)[t] == 0u) {
                                ++auditCtr.blindingLeakedData2526;
                                std::cerr << "[FATAL][GATE A1] Upstream view 0..4 RAM re-check leaked into E_max on run="
                                          << ev_run << " event_id=" << ev_event_id
                                          << " trk_coll=" << int(cid) << " trk_rank=0\n";
                                return 2;
                            }
                            anyRankGt0InEmax = true;
                        }
                    }
                    if (nActiveViews04 == 0) {
                        ++auditCtr.blindingLeakedData2526;
                        std::cerr << "[FATAL][GATE A1] Zero active views 0..4 on colliding non-W1/W2 run="
                                  << ev_run << " event_id=" << ev_event_id << "\n";
                        return 2;
                    }
                    if (anyRankGt0InEmax) {
                        ++nView67BlindedDropped;
                        continue;
                    }
                }
                if (isCollEv && !hasLeadM8) {
                    ++nView67BlindedDropped;
                    continue;
                }
                if (isCollEv && !isW12Ev) {
                    bool anyView67InEmax = false;
                    for (size_t t = 0; t < evOut.tracks.size(); ++t) {
                        if (!evOut.tracks[t].valid) continue;
                        if (checkTrackViewBlinded4Tuple(evOut.tracks[t].base, tracks3[t], tracks3.size())) {
                            anyView67InEmax = true;
                            break;
                        }
                    }
                    // When running M9-Hybrid (gamma != 0), ALSO verify pure-math M8 (view 5) union!
                    if (!anyView67InEmax && opt.cfg.ml.gamma > 0.0) {
                        S233M8::M8EngineConfig cfgPure = opt.cfg;
                        cfgPure.computeAblations = false;
                        cfgPure.ml.gamma = 0.0;
                        const auto pureOut = S233M8::solveEventM8(
                            tracks3, eventWafers, clusters, cfgPure, false, false, 0);
                        if (leadIdx >= pureOut.tracks.size() || !pureOut.tracks[leadIdx].valid) {
                            anyView67InEmax = true;
                        } else {
                            for (size_t t = 0; t < pureOut.tracks.size(); ++t) {
                                if (!pureOut.tracks[t].valid) continue;
                                if (checkTrackViewBlinded4Tuple(pureOut.tracks[t].base, tracks3[t], tracks3.size())) {
                                    anyView67InEmax = true;
                                    break;
                                }
                            }
                        }
                    }
                    if (anyView67InEmax) {
                        ++nView67BlindedDropped;
                        continue;
                    }
                }
            }

            ++nEventsKept;
            const uint32_t outFlags =
                ev_flags_s233 |
                (hasLeadM8 ? S233Blinding::kFlagHasM8GsfSpa : 0u) |
                ((hasLeadM8 && opt.cfg.ml.gamma > 0.0) ? S233Blinding::kFlagHasM9Hybrid : 0u);

            // Populate ML Context-Only 14-feature export arrays (skip MC-only truth buffers on Data!)
            if (writeMlCtx) {
                if (isMc && !anyMcInMlExport) {
                    const size_t prevCl = ml_cl_compact_id.size();
                    if (prevCl > 0u) {
                        ml_cl_label5.assign(prevCl, int8_t{-1});
                        ml_cl_truth_origin.assign(prevCl, uint8_t{0u});
                        ml_cl_truth_bc.assign(prevCl, int32_t{0});
                        ml_cl_truth_n_part.assign(prevCl, uint8_t{0u});
                    }
                    anyMcInMlExport = true;
                }
                ml_ev_uid64.push_back(ev_uid64);
                ml_ev_run.push_back(ev_run);
                ml_ev_dataset_id.push_back(ev_dataset_id);
                ml_ev_is_mc.push_back(ev_is_mc);
                ml_ev_sample_kind.push_back(ev_sample_kind);
                ml_ev_stream_tag.push_back(ev_stream_tag);
                ml_ev_era_id.push_back(ev_era_id);
                ml_ev_flags_s233.push_back(outFlags);
                ml_ev_nc0.push_back(static_cast<uint16_t>(std::min<size_t>(nCl, 65535u)));
                ml_ev_lead3_bc.push_back(lead3stTruthBcS123);
                ml_ev_lead3_pdg.push_back(lead3stTruthPdgS123);
                for (float v : evOut.mlCtx.seed4) ml_ev_seed4_flat.push_back(v);
                for (float v : evOut.mlCtx.seedSigmas) ml_ev_seed_sigmas_flat.push_back(v);

                if (hasLeadM8) {
                    for (const auto& mc : evOut.mlCtx.clusters) {
                        for (float f : mc.ctx14) ml_cl_ctx14_flat.push_back(f);
                        ml_cl_pull0_diag.push_back(mc.pull0Diag);
                        for (float g : mc.geomEdge5) ml_cl_geom_edge5_flat.push_back(g);
                        ml_cl_compact_id.push_back(mc.compactId);
                        ml_cl_plane6.push_back(mc.plane6);
                        if (anyMcInMlExport) {
                            ml_cl_label5.push_back(isMc ? mc.label5 : int8_t{-1});
                            ml_cl_truth_origin.push_back(isMc ? mc.truthOrigin : uint8_t{0u});
                            ml_cl_truth_bc.push_back(isMc ? mc.truthBc : int32_t{0});
                            ml_cl_truth_n_part.push_back(isMc ? mc.truthNPart : uint8_t{0u});
                        }
                    }
                }
                ml_ev_cl_off.push_back(static_cast<int64_t>(ml_cl_compact_id.size()));
            }

            if (!writeOverlay) continue;

            out_uid64.push_back(ev_uid64);
            out_event_id.push_back(ev_event_id);
            out_run.push_back(ev_run);
            out_dataset_id.push_back(ev_dataset_id);
            out_is_mc.push_back(ev_is_mc);
            out_sample_kind.push_back(ev_sample_kind);
            out_stream_tag.push_back(ev_stream_tag);
            out_era_id.push_back(ev_era_id);
            out_run_iov_id.push_back(ev_run_iov_id);
            out_flags_s233.push_back(outFlags);
            out_n_cl_ift.push_back(static_cast<uint16_t>(std::min<size_t>(nCl, 65535u)));
            out_n_3st.push_back(static_cast<uint8_t>(std::min<size_t>(n3st, 255u)));

            if (opt.emitMultiTrackArrays) {
                for (size_t t = 0; t < nTrkAll; ++t) {
                    mt_coll.push_back((*v_trk_coll)[t]);
                    mt_rank.push_back((*v_trk_rank)[t]);
                    mt_charge.push_back(static_cast<int8_t>((*v_trk_charge)[t]));
                    mt_n_meas.push_back((*v_trk_n_meas)[t]);
                    mt_n_layers.push_back((*v_trk_n_layers)[t]);
                    mt_n_hits_st0.push_back((*v_trk_n_hits_st0)[t]);
                    mt_n_planes_st0.push_back((*v_trk_n_planes_st0)[t]);
                    mt_st0_n_outliers.push_back(
                        (hasSt0Outliers && v_trk_st0_n_outliers && t < v_trk_st0_n_outliers->size())
                            ? (*v_trk_st0_n_outliers)[t] : 0u);
                    mt_st0_n_holes.push_back(
                        (hasSt0Holes && v_trk_st0_n_holes && t < v_trk_st0_n_holes->size())
                            ? (*v_trk_st0_n_holes)[t] : 0u);
                    mt_hit_set.push_back((*v_trk_hit_set)[t]);
                    mt_p0.push_back((*v_trk_p0)[t]);
                    mt_px0.push_back((*v_trk_px0)[t]);
                    mt_py0.push_back((*v_trk_py0)[t]);
                    mt_pz0.push_back((*v_trk_pz0)[t]);
                    mt_x0.push_back((*v_trk_x0)[t]);
                    mt_y0.push_back((*v_trk_y0)[t]);
                    mt_z0.push_back((*v_trk_z0)[t]);
                    mt_chi2.push_back((*v_trk_chi2)[t]);
                    mt_ndof.push_back((*v_trk_ndof)[t]);
                    mt_r_max_s123.push_back((*v_trk_r_max_s123)[t]);
                    mt_r_max_all.push_back((*v_trk_r_max_all)[t]);
                    mt_truth_bc_s123.push_back(
                        (hasTrkTruthBcS123 && v_trk_truth_bc_s123 && t < v_trk_truth_bc_s123->size())
                            ? (*v_trk_truth_bc_s123)[t] : 0);
                    mt_truth_pdg_s123.push_back(
                        (hasTrkTruthPdgS123 && v_trk_truth_pdg_s123 && t < v_trk_truth_pdg_s123->size())
                            ? (*v_trk_truth_pdg_s123)[t] : 0);
                    mt_truth_pur_s123.push_back(
                        (hasTrkTruthPurS123 && v_trk_truth_pur_s123 && t < v_trk_truth_pur_s123->size())
                            ? (*v_trk_truth_pur_s123)[t] : 0.0f);
                    mt_truth_bc_st0.push_back(
                        (hasTrkTruthBcSt0 && v_trk_truth_bc_st0 && t < v_trk_truth_bc_st0->size())
                            ? (*v_trk_truth_bc_st0)[t] : 0);
                    mt_truth_pdg_st0.push_back(
                        (hasTrkTruthPdgSt0 && v_trk_truth_pdg_st0 && t < v_trk_truth_pdg_st0->size())
                            ? (*v_trk_truth_pdg_st0)[t] : 0);
                    mt_truth_pur_st0.push_back(
                        (hasTrkTruthPurSt0 && v_trk_truth_pur_st0 && t < v_trk_truth_pur_st0->size())
                            ? (*v_trk_truth_pur_st0)[t] : 0.0f);

                    const int32_t offSrc = (*v_trk_s123_off)[t];
                    const uint8_t lenSrc = (*v_trk_s123_len)[t];
                    mt_s123_off.push_back(static_cast<int32_t>(mt_s123_ids.size()));
                    if (offSrc >= 0 &&
                        static_cast<size_t>(offSrc) <= v_trk_s123_ids->size() &&
                        static_cast<size_t>(lenSrc) <= v_trk_s123_ids->size() - static_cast<size_t>(offSrc)) {
                        mt_s123_len.push_back(lenSrc);
                        const size_t baseOff = static_cast<size_t>(offSrc);
                        for (uint8_t q = 0; q < lenSrc; ++q) {
                            mt_s123_ids.push_back((*v_trk_s123_ids)[baseOff + static_cast<size_t>(q)]);
                        }
                    } else {
                        mt_s123_len.push_back(0u);
                    }
                }
                mt_evt_off.push_back(static_cast<int32_t>(mt_coll.size()));
            }

            out_t4bi_s1_kappa.push_back(lead4biS1Kappa);
            out_t4bi_s1_sigma_kappa.push_back(lead4biS1SigmaKappa);

            if (hasLeadM8) {
                const auto& m = evOut.tracks[leadIdx];
                const auto& r = m.base;
                const auto& t0 = tracks3[leadIdx];
                if (emitMlLogOdds) {
                    double loSum = 0.0;
                    double wSum = 0.0;
                    for (int k = 0; k < S233M8::kNumIftPlanes; ++k) {
                        const int32_t cIdx = r.bestClusterIdx[static_cast<size_t>(k)];
                        const double wk = r.planeWeightSum[static_cast<size_t>(k)];
                        if (cIdx >= 0 && static_cast<size_t>(cIdx) < clusters.size() && wk > 0.0) {
                            const auto& cl = clusters[static_cast<size_t>(cIdx)];
                            if (cl.hasMlLogOdds && std::isfinite(cl.mlLogOdds)) {
                                loSum += wk * cl.mlLogOdds;
                                wSum += wk;
                            }
                        }
                    }
                    out_ml_log_odds_mean.push_back(
                        (wSum > 1.0e-6) ? static_cast<float>(loSum / wSum)
                                        : std::numeric_limits<float>::quiet_NaN());
                }
                out_daf_valid.push_back(1u);
                out_daf_charge.push_back(r.chargeBma);
                out_t3_s1_kappa.push_back(t0.s1State5[4]);
                out_t3_s1_sigma_kappa.push_back(std::sqrt(std::max(t0.s1Cov5(4, 4), 1.0e-18)));
                out_t3_s1_tx.push_back(static_cast<float>(t0.s1State5[2]));
                out_t3_s1_ty.push_back(static_cast<float>(t0.s1State5[3]));
                out_t3_r_max_s123.push_back(static_cast<float>(t0.rMaxS123));

                out_m4_kappa.push_back(r.m4Kappa);
                out_m4_sigma_kappa.push_back(static_cast<float>(r.m4SigmaKappa));
                out_m4_llr.push_back(static_cast<float>(r.m4Llr));
                out_m4_n_hits.push_back(r.m4NHits);
                out_m6_kappa.push_back(r.m6Kappa);
                out_m6_sigma_kappa_daf.push_back(static_cast<float>(r.m6SigmaKappaDaf));
                out_m6_sigma_kappa_pdaf.push_back(static_cast<float>(r.m6SigmaKappaPdaf));
                out_m6_sigma_kappa_spread.push_back(static_cast<float>(r.m6SigmaKappaSpread));
                out_gamma_pb.push_back(static_cast<float>(r.gammaPb));

                if (emitAblations) {
                    out_m3_kappa.push_back(r.m3Kappa);
                    out_m3_sigma_kappa.push_back(static_cast<float>(r.m3SigmaKappa));
                    out_m3_n_hits.push_back(r.m3NHits);
                    out_m5_kappa.push_back(r.m5Kappa);
                    out_m5_sigma_kappa.push_back(static_cast<float>(r.m5SigmaKappa));
                    out_m5_n_hits.push_back(r.m5NHits);
                    // M7 baseline ablation fields
                    out_m7_kappa_bma.push_back(m.m7KappaBma);
                    out_m7_sigma_kappa_bma.push_back(m.m7SigmaKappaBma);
                    out_m7_ln_bf_ift.push_back(static_cast<float>(m.m7LnBfIft));
                    out_m7_p_ift.push_back(static_cast<float>(m.m7PIft));
                    out_m7_n_eff.push_back(static_cast<float>(m.m7NEff));
                    // M8a/b ablation fields
                    out_m8a_kappa.push_back(m.m8aKappa);
                    out_m8a_sigma_kappa.push_back(static_cast<float>(m.m8aSigmaKappa));
                    out_m8a_p_gsf_qpos.push_back(static_cast<float>(m.m8aPGsfQpos));
                    out_m8b_kappa.push_back(m.m8bKappa);
                    out_m8b_sigma_kappa.push_back(static_cast<float>(m.m8bSigmaKappa));
                    out_m8b_ln_bf_ift.push_back(static_cast<float>(m.m8bLnBfIft));
                    out_m8b_p_ift.push_back(static_cast<float>(m.m8bPIft));
                    out_m8b_n_eff.push_back(static_cast<float>(m.m8bNEff));
                }
                out_m8c_kappa.push_back(m.m8cKappa);
                out_m8c_sigma_kappa.push_back(static_cast<float>(m.m8cSigmaKappa));
                out_m8c_ln_bf_ift.push_back(static_cast<float>(m.m8cLnBfIft));
                out_m8c_p_ift.push_back(static_cast<float>(m.m8cPIft));

                // Active GSF + SPA + Tracklet/Vertex fields
                out_gsf_kappa.push_back(m.gsfKappa);
                out_gsf_sigma_kappa_daf.push_back(static_cast<float>(m.gsfSigmaKappaDaf));
                out_gsf_sigma_kappa_pdaf.push_back(static_cast<float>(m.gsfSigmaKappaPdaf));
                out_gsf_sigma_kappa_spread.push_back(static_cast<float>(m.gsfSigmaKappaSpread));
                out_gsf_kappa_bma.push_back(m.gsfKappaBma);
                out_gsf_sigma_kappa_bma.push_back(m.gsfSigmaKappaBma);
                out_p_gsf_qpos.push_back(static_cast<float>(m.pGsfQpos));
                out_gsf_core_prob.push_back(static_cast<float>(m.gsfCoreProb));
                out_gsf_shoulder_prob.push_back(static_cast<float>(m.gsfShoulderProb));
                out_gsf_tail_prob.push_back(static_cast<float>(m.gsfTailProb));
                out_chi2_kink_gsf.push_back(static_cast<float>(m.chi2KinkGsf));
                out_ln_bf_gsf.push_back(static_cast<float>(m.lnBfGsf));
                out_p_ift_gsf.push_back(static_cast<float>(m.pIftGsf));
                out_spa_max_delta.push_back(static_cast<float>(m.spaMaxDelta));
                out_spa_n_subcentroids.push_back(m.spaNSubCentroids);
                out_n_comp_hadron_trklts.push_back(m.nCompHadronTrklts);
                out_vtx_n_hadron_trklts.push_back(m.vtxNHadronTrklts);
                out_vtx_valid.push_back(m.vtxValid);
                out_vtx_x_mm.push_back(static_cast<float>(m.vtxXMm));
                out_vtx_y_mm.push_back(static_cast<float>(m.vtxYMm));
                out_vtx_z_mm.push_back(static_cast<float>(m.vtxZMm));
                out_vtx_chi2_red.push_back(static_cast<float>(m.vtxChi2Red));
                out_n_albedo_penalized.push_back(m.nAlbedoPenalized);

                out_delta_i_kappa.push_back(static_cast<float>(r.deltaIKappa));
                out_f_info.push_back(static_cast<float>(r.fInfo));
                out_chi2_int_red.push_back(static_cast<float>(r.chi2IntRed));
                out_p_int.push_back(static_cast<float>(r.pInt));
                out_ndof_int.push_back(static_cast<float>(r.ndofInt));
                out_z_kappa_exact.push_back(static_cast<float>(r.zKappaExact));
                out_z_nonbend.push_back(static_cast<float>(r.zNonbend));
                out_has_stereo_nonbend.push_back(r.hasStereoNonbend);
                out_chi2_kink_pb.push_back(static_cast<float>(r.chi2KinkPb));
                out_n_eff.push_back(static_cast<float>(r.nEff));
                out_sum_eff_active.push_back(static_cast<float>(r.sumEffActive));
                out_f_active.push_back(static_cast<float>(r.fActive));
                out_ln_bf_ift.push_back(static_cast<float>(r.lnBfIft));
                out_p_ift.push_back(static_cast<float>(r.pIft));
                out_dlnl_12.push_back(static_cast<float>(r.dlnL12));
                out_f_merged.push_back(static_cast<float>(r.fMerged));
                out_n_planes_active.push_back(r.nPlanesActive);
                out_n_layers_active.push_back(r.nLayersActive);
                out_daf_hit_set.push_back(r.hitSet4St);

                out_daf_p0.push_back(static_cast<float>(r.p0BmaGeV));
                out_daf_px0.push_back(static_cast<float>(r.px0BmaGeV));
                out_daf_py0.push_back(static_cast<float>(r.py0BmaGeV));
                out_daf_pz0.push_back(static_cast<float>(r.pz0BmaGeV));
                out_daf_x0.push_back(static_cast<float>(r.xIftMm));
                out_daf_y0.push_back(static_cast<float>(r.yIftMm));
                out_daf_z0.push_back(static_cast<float>(r.zIftMm));
                out_daf_tx.push_back(static_cast<float>(r.txIft));
                out_daf_ty.push_back(static_cast<float>(r.tyIft));
                out_daf_x_vn.push_back(static_cast<float>(r.xVnMm));
                out_daf_y_vn.push_back(static_cast<float>(r.yVnMm));
                out_daf_x_v1.push_back(static_cast<float>(r.xV1Mm));
                out_daf_y_v1.push_back(static_cast<float>(r.yV1Mm));
                out_daf_x_v2.push_back(static_cast<float>(r.xV2Mm));
                out_daf_y_v2.push_back(static_cast<float>(r.yV2Mm));
                out_daf_x_trig.push_back(static_cast<float>(r.xTrigMm));
                out_daf_y_trig.push_back(static_cast<float>(r.yTrigMm));
                out_daf_r_ift.push_back(static_cast<float>(r.rIftMm));
                out_daf_r_vn.push_back(static_cast<float>(r.rVnMm));
                out_daf_theta_mrad.push_back(static_cast<float>(r.thetaMrad));
                out_daf_r_max_s123.push_back(static_cast<float>(t0.rMaxS123));
                out_daf_r_max_all.push_back(static_cast<float>(maxPropagateNaN(t0.rMaxS123, r.rIftMm)));

                auto evalSt0Truth = [&](const std::array<int32_t, 6>& bestIdx,
                                        const std::array<double, 6>& wSum,
                                        int32_t& bcOut, int32_t& pdgOut,
                                        float& purOut, uint8_t& nMatchOut) {
                    bcOut = 0; pdgOut = 0; purOut = 0.0f; nMatchOut = 0u;
                    if (!isMc) return;
                    std::unordered_map<int32_t, double> bcWeight;
                    std::unordered_map<int32_t, int32_t> bcPdg;
                    double totW = 0.0;
                    for (int k = 0; k < S233M8::kNumIftPlanes; ++k) {
                        const int32_t cIdx = bestIdx[static_cast<size_t>(k)];
                        if (cIdx < 0 || static_cast<size_t>(cIdx) >= clusters.size()) continue;
                        const double wk = wSum[static_cast<size_t>(k)];
                        const auto& cl = clusters[static_cast<size_t>(cIdx)];
                        totW += wk;
                        if (cl.truthBc != 0) {
                            bcWeight[cl.truthBc] += wk;
                            bcPdg[cl.truthBc] = cl.truthPdg;
                            if (lead3stTruthBcS123 != 0 && cl.truthBc == lead3stTruthBcS123) {
                                ++nMatchOut;
                            }
                        }
                    }
                    double bestW = 0.0;
                    for (const auto& kv : bcWeight) {
                        if (kv.second > bestW) {
                            bestW = kv.second;
                            bcOut = kv.first;
                        }
                    }
                    if (bcOut != 0) pdgOut = bcPdg[bcOut];
                    if (totW > 1.0e-6) purOut = static_cast<float>(bestW / totW);
                };

                int32_t bestBc = 0, bestPdg = 0;
                float purSt0 = 0.0f;
                uint8_t nTrueMatch = 0u;
                evalSt0Truth(r.bestClusterIdx, r.planeWeightSum, bestBc, bestPdg, purSt0, nTrueMatch);
                out_daf_truth_bc_st0.push_back(bestBc);
                out_daf_truth_pdg_st0.push_back(bestPdg);
                out_daf_truth_pur_st0.push_back(purSt0);
                out_daf_n_true_hits_st0.push_back(nTrueMatch);
                if (emitAblations) {
                    int32_t m7Bc = 0, m7Pdg = 0;
                    float m7Pur = 0.0f;
                    uint8_t m7NMatch = 0u;
                    evalSt0Truth(m.m7BestClusterIdx, m.m7PlaneWeightSum, m7Bc, m7Pdg, m7Pur, m7NMatch);
                    out_m7_truth_bc_st0.push_back(m7Bc);
                    out_m7_n_true_hits_st0.push_back(m7NMatch);
                }
            } else {
                const float nanF = std::numeric_limits<float>::quiet_NaN();
                if (emitMlLogOdds) {
                    out_ml_log_odds_mean.push_back(nanF);
                }
                out_daf_valid.push_back(0u);
                out_daf_charge.push_back(0);
                out_t3_s1_kappa.push_back(0.0);
                out_t3_s1_sigma_kappa.push_back(0.0);
                out_t3_s1_tx.push_back(0.0f);
                out_t3_s1_ty.push_back(0.0f);
                out_t3_r_max_s123.push_back(nanF);
                out_m4_kappa.push_back(0.0);
                out_m4_sigma_kappa.push_back(0.0f);
                out_m4_llr.push_back(0.0f);
                out_m4_n_hits.push_back(0u);
                out_m6_kappa.push_back(0.0);
                out_m6_sigma_kappa_daf.push_back(0.0f);
                out_m6_sigma_kappa_pdaf.push_back(0.0f);
                out_m6_sigma_kappa_spread.push_back(0.0f);
                out_gamma_pb.push_back(1.0f);
                if (emitAblations) {
                    out_m3_kappa.push_back(0.0);
                    out_m3_sigma_kappa.push_back(0.0f);
                    out_m3_n_hits.push_back(0u);
                    out_m5_kappa.push_back(0.0);
                    out_m5_sigma_kappa.push_back(0.0f);
                    out_m5_n_hits.push_back(0u);
                    out_m7_kappa_bma.push_back(0.0);
                    out_m7_sigma_kappa_bma.push_back(0.0);
                    out_m7_ln_bf_ift.push_back(0.0f);
                    out_m7_p_ift.push_back(0.0f);
                    out_m7_n_eff.push_back(0.0f);
                    out_m8a_kappa.push_back(0.0);
                    out_m8a_sigma_kappa.push_back(0.0f);
                    out_m8a_p_gsf_qpos.push_back(0.5f);
                    out_m8b_kappa.push_back(0.0);
                    out_m8b_sigma_kappa.push_back(0.0f);
                    out_m8b_ln_bf_ift.push_back(0.0f);
                    out_m8b_p_ift.push_back(0.0f);
                    out_m8b_n_eff.push_back(0.0f);
                }
                out_m8c_kappa.push_back(0.0);
                out_m8c_sigma_kappa.push_back(0.0f);
                out_m8c_ln_bf_ift.push_back(0.0f);
                out_m8c_p_ift.push_back(0.0f);
                out_gsf_kappa.push_back(0.0);
                out_gsf_sigma_kappa_daf.push_back(0.0f);
                out_gsf_sigma_kappa_pdaf.push_back(0.0f);
                out_gsf_sigma_kappa_spread.push_back(0.0f);
                out_gsf_kappa_bma.push_back(0.0);
                out_gsf_sigma_kappa_bma.push_back(0.0);
                out_p_gsf_qpos.push_back(0.5f);
                out_gsf_core_prob.push_back(0.0f);
                out_gsf_shoulder_prob.push_back(0.0f);
                out_gsf_tail_prob.push_back(0.0f);
                out_chi2_kink_gsf.push_back(0.0f);
                out_ln_bf_gsf.push_back(0.0f);
                out_p_ift_gsf.push_back(0.0f);
                out_spa_max_delta.push_back(0.0f);
                out_spa_n_subcentroids.push_back(0u);
                out_n_comp_hadron_trklts.push_back(0u);
                out_vtx_n_hadron_trklts.push_back(0u);
                out_vtx_valid.push_back(0u);
                out_vtx_x_mm.push_back(nanF);
                out_vtx_y_mm.push_back(nanF);
                out_vtx_z_mm.push_back(nanF);
                out_vtx_chi2_red.push_back(0.0f);
                out_n_albedo_penalized.push_back(0u);
                out_delta_i_kappa.push_back(0.0f);
                out_f_info.push_back(0.0f);
                out_chi2_int_red.push_back(0.0f);
                out_p_int.push_back(1.0f);
                out_ndof_int.push_back(0.0f);
                out_z_kappa_exact.push_back(0.0f);
                out_z_nonbend.push_back(0.0f);
                out_has_stereo_nonbend.push_back(0u);
                out_chi2_kink_pb.push_back(0.0f);
                out_n_eff.push_back(0.0f);
                out_sum_eff_active.push_back(0.0f);
                out_f_active.push_back(0.0f);
                out_ln_bf_ift.push_back(0.0f);
                out_p_ift.push_back(0.0f);
                out_dlnl_12.push_back(0.0f);
                out_f_merged.push_back(0.0f);
                out_n_planes_active.push_back(0u);
                out_n_layers_active.push_back(0u);
                out_daf_hit_set.push_back(0u);
                out_daf_p0.push_back(nanF);
                out_daf_px0.push_back(nanF);
                out_daf_py0.push_back(nanF);
                out_daf_pz0.push_back(nanF);
                out_daf_x0.push_back(nanF);
                out_daf_y0.push_back(nanF);
                out_daf_z0.push_back(nanF);
                out_daf_tx.push_back(nanF);
                out_daf_ty.push_back(nanF);
                out_daf_x_vn.push_back(nanF);
                out_daf_y_vn.push_back(nanF);
                out_daf_x_v1.push_back(nanF);
                out_daf_y_v1.push_back(nanF);
                out_daf_x_v2.push_back(nanF);
                out_daf_y_v2.push_back(nanF);
                out_daf_x_trig.push_back(nanF);
                out_daf_y_trig.push_back(nanF);
                out_daf_r_ift.push_back(nanF);
                out_daf_r_vn.push_back(nanF);
                out_daf_theta_mrad.push_back(nanF);
                out_daf_r_max_s123.push_back(nanF);
                out_daf_r_max_all.push_back(nanF);
                out_daf_truth_bc_st0.push_back(0);
                out_daf_truth_pdg_st0.push_back(0);
                out_daf_truth_pur_st0.push_back(0.0f);
                out_daf_n_true_hits_st0.push_back(0u);
                if (emitAblations) {
                    out_m7_truth_bc_st0.push_back(0);
                    out_m7_n_true_hits_st0.push_back(0u);
                }
            }
        }

        inFile->Close();
        inFile.reset();

        if (auditCtr.blindingLeakedData2526 != 0ULL || data2526SrRows != 0ULL) {
            std::cerr << "[FATAL][GATE A1] Non-zero blinding leak counters!\n";
            return 2;
        }

        const uint64_t nMlClExported = static_cast<uint64_t>(ml_cl_compact_id.size());

        // 5a. Write Context-Only 14-Feature ML Dataset .npz (ZERO cl_time_bin!)
        if (writeMlCtx) {
            const size_t nEvMl = ml_ev_uid64.size();
            const size_t nClMl = ml_cl_compact_id.size();
            NpzWriter mlNpz(opt.exportMlCtxPath);
            mlNpz.addScalar<uint32_t>("schema_version", S233Blinding::kSchemaVersion, "<u4");
            mlNpz.addScalar<uint64_t>("n_events", static_cast<uint64_t>(nEvMl), "<u8");
            mlNpz.addScalar<uint64_t>("n_clusters", static_cast<uint64_t>(nClMl), "<u8");
            mlNpz.addScalar<uint64_t>("blinding_leaked_data_2526", auditCtr.blindingLeakedData2526, "<u8");
            mlNpz.addScalar<uint64_t>("data_2526_sr_rows", data2526SrRows, "<u8");
            mlNpz.addScalar<uint64_t>("n_view7_blinded_dropped", nView67BlindedDropped, "<u8");
            mlNpz.addScalar<uint64_t>("n_view67_blinded_dropped", nView67BlindedDropped, "<u8");

            mlNpz.addArray1DAndRelease("ev_cl_off", ml_ev_cl_off, "<i8");
            mlNpz.addArray1DAndRelease("ev_uid64", ml_ev_uid64, "<u8");
            mlNpz.addArray1DAndRelease("ev_run", ml_ev_run, "<u4");
            mlNpz.addArray1DAndRelease("ev_dataset_id", ml_ev_dataset_id, "<u2");
            mlNpz.addArray1DAndRelease("ev_is_mc", ml_ev_is_mc, "|u1");
            mlNpz.addArray1DAndRelease("ev_sample_kind", ml_ev_sample_kind, "|u1");
            mlNpz.addArray1DAndRelease("ev_stream_tag", ml_ev_stream_tag, "|u1");
            mlNpz.addArray1DAndRelease("ev_era_id", ml_ev_era_id, "|u1");
            mlNpz.addArray1DAndRelease("ev_flags_s233", ml_ev_flags_s233, "<u4");
            mlNpz.addArray1DAndRelease("ev_nc0", ml_ev_nc0, "<u2");
            mlNpz.addArray1DAndRelease("ev_lead3_truth_bc", ml_ev_lead3_bc, "<i4");
            mlNpz.addArray1DAndRelease("ev_lead3_truth_pdg", ml_ev_lead3_pdg, "<i4");
            mlNpz.addArray2DAndRelease("ev_seed4", ml_ev_seed4_flat, nEvMl, 4u, "<f4");
            mlNpz.addArray2DAndRelease("ev_seed_sigmas", ml_ev_seed_sigmas_flat, nEvMl, 3u, "<f4");

            mlNpz.addArray2DAndRelease("cl_ctx14", ml_cl_ctx14_flat, nClMl,
                                       S233Blinding::kNumMlCtx14Features, "<f4");
            mlNpz.addArray1DAndRelease("cl_pull0_diag", ml_cl_pull0_diag, "<f4");
            mlNpz.addArray2DAndRelease("cl_geom_edge5", ml_cl_geom_edge5_flat, nClMl, 5u, "<f4");
            mlNpz.addArray1DAndRelease("cl_compact_id", ml_cl_compact_id, "<u8");
            mlNpz.addArray1DAndRelease("cl_plane6", ml_cl_plane6, "|u1");
            // MC-only truth arrays: never emit cl_label5=-1 on real Data!
            if (anyMcInMlExport) {
                mlNpz.addArray1DAndRelease("cl_label5", ml_cl_label5, "|i1");
                mlNpz.addArray1DAndRelease("cl_truth_origin", ml_cl_truth_origin, "|u1");
                mlNpz.addArray1DAndRelease("cl_truth_bc", ml_cl_truth_bc, "<i4");
                mlNpz.addArray1DAndRelease("cl_truth_n_part", ml_cl_truth_n_part, "|u1");
            } else {
                std::vector<int8_t>().swap(ml_cl_label5);
                std::vector<uint8_t>().swap(ml_cl_truth_origin);
                std::vector<int32_t>().swap(ml_cl_truth_bc);
                std::vector<uint8_t>().swap(ml_cl_truth_n_part);
            }
            mlNpz.finalize();
        }

        // 5b. Write compressed M8 / M9-Hybrid overlay .npz atomically
        if (writeOverlay) {
            NpzWriter npz(opt.outputPath);
            npz.addScalar<uint32_t>("schema_version", S233Blinding::kSchemaVersion, "<u4");
            npz.addScalar<uint64_t>("n_events", nEventsKept, "<u8");
            npz.addScalar<uint64_t>("blinding_leaked_data_2526", auditCtr.blindingLeakedData2526, "<u8");
            npz.addScalar<uint64_t>("data_2526_sr_rows", data2526SrRows, "<u8");
            npz.addScalar<uint64_t>("n_view7_blinded_dropped", nView67BlindedDropped, "<u8");
            npz.addScalar<uint64_t>("n_view67_blinded_dropped", nView67BlindedDropped, "<u8");
            npz.addScalar<double>("ml_gamma", opt.cfg.ml.gamma, "<f8");

            npz.addArray1DAndRelease("uid64", out_uid64, "<u8");
            npz.addArray1DAndRelease("event_id", out_event_id, "<u8");
            npz.addArray1DAndRelease("run", out_run, "<u4");
            npz.addArray1DAndRelease("dataset_id", out_dataset_id, "<u2");
            npz.addArray1DAndRelease("is_mc", out_is_mc, "|u1");
            npz.addArray1DAndRelease("sample_kind", out_sample_kind, "|u1");
            npz.addArray1DAndRelease("stream_tag", out_stream_tag, "|u1");
            npz.addArray1DAndRelease("era_id", out_era_id, "|u1");
            npz.addArray1DAndRelease("run_iov_id", out_run_iov_id, "<u4");
            npz.addArray1DAndRelease("flags_s233", out_flags_s233, "<u4");
            npz.addArray1DAndRelease("n_cl_ift", out_n_cl_ift, "<u2");
            npz.addArray1DAndRelease("n_3st", out_n_3st, "|u1");

            npz.addArray1DAndRelease("daf_valid", out_daf_valid, "|u1");
            npz.addArray1DAndRelease("daf_charge", out_daf_charge, "|i1");
            npz.addArray1DAndRelease("t3_s1_kappa", out_t3_s1_kappa, "<f8");
            npz.addArray1DAndRelease("t3_s1_sigma_kappa", out_t3_s1_sigma_kappa, "<f8");
            npz.addArray1DAndRelease("t3_s1_tx", out_t3_s1_tx, "<f4");
            npz.addArray1DAndRelease("t3_s1_ty", out_t3_s1_ty, "<f4");
            npz.addArray1DAndRelease("t3_r_max_s123", out_t3_r_max_s123, "<f4");
            npz.addArray1DAndRelease("t4bi_s1_kappa", out_t4bi_s1_kappa, "<f8");
            npz.addArray1DAndRelease("t4bi_s1_sigma_kappa", out_t4bi_s1_sigma_kappa, "<f8");
            if (emitMlLogOdds) {
                npz.addArray1DAndRelease("ml_log_odds_mean", out_ml_log_odds_mean, "<f4");
            }

            npz.addArray1DAndRelease("m4_kappa", out_m4_kappa, "<f8");
            npz.addArray1DAndRelease("m4_sigma_kappa", out_m4_sigma_kappa, "<f4");
            npz.addArray1DAndRelease("m4_llr", out_m4_llr, "<f4");
            npz.addArray1DAndRelease("m4_n_hits", out_m4_n_hits, "|u1");
            npz.addArray1DAndRelease("m6_kappa", out_m6_kappa, "<f8");
            npz.addArray1DAndRelease("m6_sigma_kappa_daf", out_m6_sigma_kappa_daf, "<f4");
            npz.addArray1DAndRelease("m6_sigma_kappa_pdaf", out_m6_sigma_kappa_pdaf, "<f4");
            npz.addArray1DAndRelease("m6_sigma_kappa_spread", out_m6_sigma_kappa_spread, "<f4");
            npz.addArray1DAndRelease("gamma_pb", out_gamma_pb, "<f4");

            if (emitAblations) {
                npz.addArray1DAndRelease("m3_kappa", out_m3_kappa, "<f8");
                npz.addArray1DAndRelease("m3_sigma_kappa", out_m3_sigma_kappa, "<f4");
                npz.addArray1DAndRelease("m3_n_hits", out_m3_n_hits, "|u1");
                npz.addArray1DAndRelease("m5_kappa", out_m5_kappa, "<f8");
                npz.addArray1DAndRelease("m5_sigma_kappa", out_m5_sigma_kappa, "<f4");
                npz.addArray1DAndRelease("m5_n_hits", out_m5_n_hits, "|u1");
                npz.addArray1D("m7_kappa", out_m7_kappa_bma, "<f8");
                npz.addArray1D("m7_sigma_kappa", out_m7_sigma_kappa_bma, "<f8");
                npz.addArray1DAndRelease("m7_kappa_bma", out_m7_kappa_bma, "<f8");
                npz.addArray1DAndRelease("m7_sigma_kappa_bma", out_m7_sigma_kappa_bma, "<f8");
                npz.addArray1DAndRelease("m7_ln_bf_ift", out_m7_ln_bf_ift, "<f4");
                npz.addArray1DAndRelease("m7_p_ift", out_m7_p_ift, "<f4");
                npz.addArray1DAndRelease("m7_n_eff", out_m7_n_eff, "<f4");
                npz.addArray1DAndRelease("m7_truth_bc_st0", out_m7_truth_bc_st0, "<i4");
                npz.addArray1DAndRelease("m7_n_true_hits_st0", out_m7_n_true_hits_st0, "|u1");

                npz.addArray1DAndRelease("m8a_kappa", out_m8a_kappa, "<f8");
                npz.addArray1DAndRelease("m8a_sigma_kappa", out_m8a_sigma_kappa, "<f4");
                npz.addArray1DAndRelease("m8a_p_gsf_qpos", out_m8a_p_gsf_qpos, "<f4");
                npz.addArray1DAndRelease("m8b_kappa", out_m8b_kappa, "<f8");
                npz.addArray1DAndRelease("m8b_sigma_kappa", out_m8b_sigma_kappa, "<f4");
                npz.addArray1DAndRelease("m8b_ln_bf_ift", out_m8b_ln_bf_ift, "<f4");
                npz.addArray1DAndRelease("m8b_p_ift", out_m8b_p_ift, "<f4");
                npz.addArray1DAndRelease("m8b_n_eff", out_m8b_n_eff, "<f4");
            }
            npz.addArray1DAndRelease("m8c_kappa", out_m8c_kappa, "<f8");
            npz.addArray1DAndRelease("m8c_sigma_kappa", out_m8c_sigma_kappa, "<f4");
            npz.addArray1DAndRelease("m8c_ln_bf_ift", out_m8c_ln_bf_ift, "<f4");
            npz.addArray1DAndRelease("m8c_p_ift", out_m8c_p_ift, "<f4");

            // Canonical M8/M9 curvature & sigma keys (0-ULP identical to gsf_*_bma at gamma == 0.0!)
            npz.addArray1D("m8_kappa", out_gsf_kappa_bma, "<f8");
            npz.addArray1D("m8_sigma_kappa", out_gsf_sigma_kappa_bma, "<f8");
            npz.addArray1D("m9_kappa", out_gsf_kappa_bma, "<f8");
            npz.addArray1D("m9_sigma_kappa", out_gsf_sigma_kappa_bma, "<f8");
            npz.addArray1DAndRelease("gsf_kappa", out_gsf_kappa, "<f8");
            npz.addArray1DAndRelease("gsf_sigma_kappa_daf", out_gsf_sigma_kappa_daf, "<f4");
            npz.addArray1DAndRelease("gsf_sigma_kappa_pdaf", out_gsf_sigma_kappa_pdaf, "<f4");
            npz.addArray1DAndRelease("gsf_sigma_kappa_spread", out_gsf_sigma_kappa_spread, "<f4");
            npz.addArray1DAndRelease("gsf_kappa_bma", out_gsf_kappa_bma, "<f8");
            npz.addArray1DAndRelease("gsf_sigma_kappa_bma", out_gsf_sigma_kappa_bma, "<f8");
            npz.addArray1DAndRelease("p_gsf_qpos", out_p_gsf_qpos, "<f4");
            npz.addArray1DAndRelease("gsf_core_prob", out_gsf_core_prob, "<f4");
            npz.addArray1DAndRelease("gsf_shoulder_prob", out_gsf_shoulder_prob, "<f4");
            npz.addArray1DAndRelease("gsf_tail_prob", out_gsf_tail_prob, "<f4");
            npz.addArray1DAndRelease("chi2_kink_gsf", out_chi2_kink_gsf, "<f4");
            npz.addArray1DAndRelease("ln_bf_gsf", out_ln_bf_gsf, "<f4");
            npz.addArray1DAndRelease("p_ift_gsf", out_p_ift_gsf, "<f4");
            npz.addArray1DAndRelease("spa_max_delta", out_spa_max_delta, "<f4");
            npz.addArray1DAndRelease("spa_n_subcentroids", out_spa_n_subcentroids, "|u1");
            npz.addArray1DAndRelease("n_comp_hadron_trklts", out_n_comp_hadron_trklts, "|u1");
            npz.addArray1DAndRelease("vtx_n_hadron_trklts", out_vtx_n_hadron_trklts, "|u1");
            npz.addArray1DAndRelease("vtx_valid", out_vtx_valid, "|u1");
            npz.addArray1DAndRelease("vtx_x_mm", out_vtx_x_mm, "<f4");
            npz.addArray1DAndRelease("vtx_y_mm", out_vtx_y_mm, "<f4");
            npz.addArray1DAndRelease("vtx_z_mm", out_vtx_z_mm, "<f4");
            npz.addArray1DAndRelease("vtx_chi2_red", out_vtx_chi2_red, "<f4");
            npz.addArray1DAndRelease("n_albedo_penalized", out_n_albedo_penalized, "|u1");

            npz.addArray1DAndRelease("delta_i_kappa", out_delta_i_kappa, "<f4");
            npz.addArray1DAndRelease("f_info", out_f_info, "<f4");
            npz.addArray1DAndRelease("chi2_int_red", out_chi2_int_red, "<f4");
            npz.addArray1DAndRelease("p_int", out_p_int, "<f4");
            npz.addArray1DAndRelease("ndof_int", out_ndof_int, "<f4");
            npz.addArray1DAndRelease("z_kappa_exact", out_z_kappa_exact, "<f4");
            npz.addArray1DAndRelease("z_nonbend", out_z_nonbend, "<f4");
            npz.addArray1DAndRelease("has_stereo_nonbend", out_has_stereo_nonbend, "|u1");
            npz.addArray1DAndRelease("chi2_kink_pb", out_chi2_kink_pb, "<f4");
            npz.addArray1DAndRelease("n_eff", out_n_eff, "<f4");
            npz.addArray1DAndRelease("sum_eff_active", out_sum_eff_active, "<f4");
            npz.addArray1DAndRelease("f_active", out_f_active, "<f4");
            npz.addArray1DAndRelease("ln_bf_ift", out_ln_bf_ift, "<f4");
            npz.addArray1DAndRelease("p_ift", out_p_ift, "<f4");
            npz.addArray1DAndRelease("dlnl_12", out_dlnl_12, "<f4");
            npz.addArray1DAndRelease("f_merged", out_f_merged, "<f4");
            npz.addArray1DAndRelease("n_planes_active", out_n_planes_active, "|u1");
            npz.addArray1DAndRelease("n_layers_active", out_n_layers_active, "|u1");
            npz.addArray1DAndRelease("daf_hit_set", out_daf_hit_set, "<u4");

            npz.addArray1DAndRelease("daf_p0", out_daf_p0, "<f4");
            npz.addArray1DAndRelease("daf_px0", out_daf_px0, "<f4");
            npz.addArray1DAndRelease("daf_py0", out_daf_py0, "<f4");
            npz.addArray1DAndRelease("daf_pz0", out_daf_pz0, "<f4");
            npz.addArray1DAndRelease("daf_x0", out_daf_x0, "<f4");
            npz.addArray1DAndRelease("daf_y0", out_daf_y0, "<f4");
            npz.addArray1DAndRelease("daf_z0", out_daf_z0, "<f4");
            npz.addArray1DAndRelease("daf_tx", out_daf_tx, "<f4");
            npz.addArray1DAndRelease("daf_ty", out_daf_ty, "<f4");
            npz.addArray1DAndRelease("daf_x_vn", out_daf_x_vn, "<f4");
            npz.addArray1DAndRelease("daf_y_vn", out_daf_y_vn, "<f4");
            npz.addArray1DAndRelease("daf_x_v1", out_daf_x_v1, "<f4");
            npz.addArray1DAndRelease("daf_y_v1", out_daf_y_v1, "<f4");
            npz.addArray1DAndRelease("daf_x_v2", out_daf_x_v2, "<f4");
            npz.addArray1DAndRelease("daf_y_v2", out_daf_y_v2, "<f4");
            npz.addArray1DAndRelease("daf_x_trig", out_daf_x_trig, "<f4");
            npz.addArray1DAndRelease("daf_y_trig", out_daf_y_trig, "<f4");
            npz.addArray1DAndRelease("daf_r_ift", out_daf_r_ift, "<f4");
            npz.addArray1DAndRelease("daf_r_vn", out_daf_r_vn, "<f4");
            npz.addArray1DAndRelease("daf_theta_mrad", out_daf_theta_mrad, "<f4");
            npz.addArray1DAndRelease("daf_r_max_s123", out_daf_r_max_s123, "<f4");
            npz.addArray1DAndRelease("daf_r_max_all", out_daf_r_max_all, "<f4");

            npz.addArray1DAndRelease("daf_truth_bc_st0", out_daf_truth_bc_st0, "<i4");
            npz.addArray1DAndRelease("daf_truth_pdg_st0", out_daf_truth_pdg_st0, "<i4");
            npz.addArray1DAndRelease("daf_truth_pur_st0", out_daf_truth_pur_st0, "<f4");
            npz.addArray1DAndRelease("daf_n_true_hits_st0", out_daf_n_true_hits_st0, "|u1");

            if (opt.emitMultiTrackArrays) {
                npz.addArray1DAndRelease("mt_evt_off", mt_evt_off, "<i4");
                npz.addArray1DAndRelease("mt_coll", mt_coll, "|u1");
                npz.addArray1DAndRelease("mt_rank", mt_rank, "|u1");
                npz.addArray1DAndRelease("mt_charge", mt_charge, "|i1");
                npz.addArray1DAndRelease("mt_n_meas", mt_n_meas, "<u2");
                npz.addArray1DAndRelease("mt_n_layers", mt_n_layers, "|u1");
                npz.addArray1DAndRelease("mt_n_hits_st0", mt_n_hits_st0, "|u1");
                npz.addArray1DAndRelease("mt_n_planes_st0", mt_n_planes_st0, "|u1");
                npz.addArray1DAndRelease("mt_st0_n_outliers", mt_st0_n_outliers, "|u1");
                npz.addArray1DAndRelease("mt_st0_n_holes", mt_st0_n_holes, "|u1");
                npz.addArray1DAndRelease("mt_hit_set", mt_hit_set, "<u4");
                npz.addArray1DAndRelease("mt_p0", mt_p0, "<f4");
                npz.addArray1DAndRelease("mt_px0", mt_px0, "<f4");
                npz.addArray1DAndRelease("mt_py0", mt_py0, "<f4");
                npz.addArray1DAndRelease("mt_pz0", mt_pz0, "<f4");
                npz.addArray1DAndRelease("mt_x0", mt_x0, "<f4");
                npz.addArray1DAndRelease("mt_y0", mt_y0, "<f4");
                npz.addArray1DAndRelease("mt_z0", mt_z0, "<f4");
                npz.addArray1DAndRelease("mt_chi2", mt_chi2, "<f4");
                npz.addArray1DAndRelease("mt_ndof", mt_ndof, "<f4");
                npz.addArray1DAndRelease("mt_r_max_s123", mt_r_max_s123, "<f4");
                npz.addArray1DAndRelease("mt_r_max_all", mt_r_max_all, "<f4");
                npz.addArray1DAndRelease("mt_truth_bc_s123", mt_truth_bc_s123, "<i4");
                npz.addArray1DAndRelease("mt_truth_pdg_s123", mt_truth_pdg_s123, "<i4");
                npz.addArray1DAndRelease("mt_truth_pur_s123", mt_truth_pur_s123, "<f4");
                npz.addArray1DAndRelease("mt_truth_bc_st0", mt_truth_bc_st0, "<i4");
                npz.addArray1DAndRelease("mt_truth_pdg_st0", mt_truth_pdg_st0, "<i4");
                npz.addArray1DAndRelease("mt_truth_pur_st0", mt_truth_pur_st0, "<f4");
                npz.addArray1DAndRelease("mt_s123_off", mt_s123_off, "<i4");
                npz.addArray1DAndRelease("mt_s123_len", mt_s123_len, "|u1");
                npz.addArray1DAndRelease("mt_s123_ids", mt_s123_ids, "<u8");
            }
            npz.finalize();
        }

        const auto tEnd = std::chrono::steady_clock::now();
        const double wallSec = std::chrono::duration<double>(tEnd - tStart).count();
        const double usPerEv =
            (nProc > 0) ? (1.0e6 * wallSec / static_cast<double>(nProc)) : 0.0;

        if (!opt.summaryJsonPath.empty()) {
            writeSummaryJsonAtomic(opt.summaryJsonPath, static_cast<uint64_t>(nProc),
                                   nEventsKept, nTracks3StTotal, nView67BlindedDropped,
                                   static_cast<uint64_t>(mlTable.size()), nMlScoresMatched,
                                   nMlClExported, wallSec, auditCtr, data2526SrRows, opt);
        }

        std::cout << "[s233_m8_gsf_spa_engine] Read " << nProc << " events, kept " << nEventsKept
                  << " (" << nTracks3StTotal << " 3ST tracks, view67_dropped=" << nView67BlindedDropped
                  << ", gamma=" << std::fixed << std::setprecision(3) << opt.cfg.ml.gamma
                  << ", ml_matched=" << nMlScoresMatched << ", ml_ctx_cl=" << nMlClExported
                  << ") in " << wallSec << " s (" << std::setprecision(1) << usPerEv
                  << " us/ev), blinding_leaked_data_2526=0\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "[s233_m8_gsf_spa_engine][ERROR] " << ex.what() << "\n";
        return 1;
    }
}

#endif  // S233_BUILD_STANDALONE
