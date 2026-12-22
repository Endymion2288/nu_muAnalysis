// =============================================================================
// Stage 232 Module 2A CLI Engine: s232_7d_pb_daf_engine.cxx
//   - Guarded by #ifdef S232_BUILD_STANDALONE so root CMakeLists.txt GLOB_RECURSE
//     over source/*.cxx never encounters a duplicate main().
//   - Runs strictly in Env A (LCG_109, -O3 -fno-fast-math -ffp-contract=off,
//     OMP_NUM_THREADS=1)
//   - Reads Schema 23201 ROOT micro-vault (`s232_wafer_frames` + `s232_rich_ift`)
//   - Deduplicates s232_wafer_frames by (run_iov_id, wafer_hash); fails closed on
//     missing run_iov_id or TTree::GetEntry() <= 0 I/O errors.
//   - Hard-enforces S232Blinding::assertSchema23201NoRedQ (Gate A2) and
//     S232Blinding::verifyStoredRowSafe6View (Gate A1, blinding_leaked_data_2526 == 0)
//   - Applies NaN-safe ALL-track 6th-view (Seeded_7D_DAF) RAM blinding firewall on
//     run > 17230 colliding non-W1/W2 Data before any output byte is written.
//   - Writes standard compressed NumPy .npz (zlib DEFLATE + ZIP64 support + .npy v1.0)
//     atomically (close() checked before std::rename) keeping peak RSS < 1.2 GiB
//     and total overlay footprint < 250 MiB!
// =============================================================================

#ifdef S232_BUILD_STANDALONE

#include "S232BlindingAndIdGuard.h"
#include "S232PbDafCore.h"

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
        throw std::runtime_error(std::string("Missing required Schema 23201 branch: ") + name);
    }
    const Int_t rc = tree->SetBranchAddress(name, addr);
    if (rc < 0) {
        throw std::runtime_error(std::string("SetBranchAddress failed for branch: ") + name);
    }
}

// NaN-preserving max so non-finite coordinates NEVER silently vanish in blinding checks!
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
        : m_finalPath(finalPath), m_tmpPath(finalPath + ".s232.tmp") {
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

    // Write array and immediately release its heap buffer to keep peak RSS strictly < 1.2 GiB!
    template <typename T>
    void addArray1DAndRelease(const std::string& name, std::vector<T>& data, const char* dtypeDescr) {
        addArray1D(name, data, dtypeDescr);
        std::vector<T>().swap(data);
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
                appendU16(z64Extra, 0x0001u); // ZIP64 extended information extra field ID
                appendU16(z64Extra, 24u);     // 3 x uint64 (uncomp, comp, localOffset)
                appendU64(z64Extra, e.uncompSize);
                appendU64(z64Extra, e.compSize);
                appendU64(z64Extra, e.localOffset);
            }

            writeU32(0x02014b50u); // Central directory file header signature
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
            // ZIP64 End of Central Directory Record (56 bytes)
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
            // ZIP64 End of Central Directory Locator (20 bytes)
            writeU32(0x07064b50u);
            writeU32(0u);
            writeU64(z64EocdOffset);
            writeU32(1u);
        }

        // Standard End of Central Directory Record (22 bytes)
        writeU32(0x06054b50u);
        writeU16(0u);
        writeU16(0u);
        writeU16(needZip64Eocd ? 0xFFFFu : static_cast<uint16_t>(m_entries.size()));
        writeU16(needZip64Eocd ? 0xFFFFu : static_cast<uint16_t>(m_entries.size()));
        writeU32(needZip64Eocd ? 0xFFFFFFFFu : static_cast<uint32_t>(cdSize64));
        writeU32(needZip64Eocd ? 0xFFFFFFFFu : static_cast<uint32_t>(cdOffset64));
        writeU16(0u);

        // Flush AND close BEFORE checking stream status (catches deferred EOS/AFS close(2) errors!)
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

    // Streaming chunked raw DEFLATE via zlib (-MAX_WBITS) + CRC32 (bounded ~256 KiB scratch!)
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
                const size_t chunk = std::min<size_t>(inLen - off, 1u << 24); // <= 16 MiB per uInt chunk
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
            // Update CRC32 in <= 16 MiB chunks to avoid uInt overflow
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
        entry.method = 8u; // DEFLATE
        entry.crc32 = crc;
        entry.compSize = compSize;
        entry.uncompSize = uncompSize;
        entry.localOffset = m_offset;
        m_entries.push_back(entry);

        writeU32(0x04034b50u);
        writeU16(needZ64 ? 45u : 20u);
        writeU16(0u);
        writeU16(8u); // DEFLATE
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
    std::string out;
    out.reserve(s.size() + 4u);
    for (char c : s) {
        if (c == '\\' || c == '"') out.push_back('\\');
        out.push_back(c);
    }
    return out;
}

struct CliOptions {
    std::string inputPath;
    std::string outputPath;
    std::string summaryJsonPath;
    int64_t maxEvents{-1};
    bool emitMultiTrackArrays{true};
    S232Daf::EngineConfig cfg;
};

CliOptions parseArgs(int argc, char** argv) {
    CliOptions opt;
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
        } else if (a == "--summary-json") {
            opt.summaryJsonPath = needVal();
        } else if (a == "--max-events") {
            opt.maxEvents = std::stoll(needVal());
        } else if (a == "--align-delta") {
            const auto v = parseCsvDoubles(needVal(), 6u, a);
            for (int j = 0; j < 6; ++j) opt.cfg.alignDelta[j] = v[static_cast<size_t>(j)];
        } else if (a == "--align-cov-diag") {
            const auto v = parseCsvDoubles(needVal(), 6u, a);
            opt.cfg.alignCov6.setZero();
            for (int j = 0; j < 6; ++j) {
                opt.cfg.alignCov6(j, j) = v[static_cast<size_t>(j)] * v[static_cast<size_t>(j)];
            }
        } else if (a == "--align-cov-full") {
            const auto v = parseCsvDoubles(needVal(), 36u, a);
            for (int r = 0; r < 6; ++r)
                for (int c = 0; c < 6; ++c)
                    opt.cfg.alignCov6(r, c) = v[static_cast<size_t>(6 * r + c)];
            opt.cfg.alignCov6 = (0.5 * (opt.cfg.alignCov6 + opt.cfg.alignCov6.transpose())).eval();
        } else if (a == "--eff-tp") {
            const auto v = parseCsvDoubles(needVal(), 6u, a);
            for (int j = 0; j < 6; ++j) opt.cfg.effTp[static_cast<size_t>(j)] = v[static_cast<size_t>(j)];
        } else if (a == "--pb-x0-scale") {
            opt.cfg.pbX0Scale = std::stod(needVal());
        } else if (a == "--pb-nu") {
            opt.cfg.pbNu = std::stod(needVal());
        } else if (a == "--rho-scale") {
            opt.cfg.rhoScale = std::stod(needVal());
        } else if (a == "--c-merge") {
            opt.cfg.cMerge = std::stod(needVal());
        } else if (a == "--sigma-floor") {
            opt.cfg.sigmaFloorMm = std::stod(needVal());
        } else if (a == "--daf-tmin") {
            opt.cfg.dafTMin = std::stod(needVal());
        } else if (a == "--eff-shift") {
            opt.cfg.effShift = std::stod(needVal());
        } else if (a == "--beam-width") {
            opt.cfg.beamWidth = std::max(1, std::stoi(needVal()));
        } else if (a == "--no-lapjv") {
            opt.cfg.enableMultiTrackLapJv = false;
        } else if (a == "--no-mt-arrays") {
            opt.emitMultiTrackArrays = false;
        } else if (a == "--help" || a == "-h") {
            std::cout << "Usage: s232_7d_pb_daf_engine --input <microvault.root> --output <overlay.npz>\n"
                      << "  Optional Level-B / physics flags:\n"
                      << "    --align-delta dx,dy,dz,drx,dry,drz   (mm,mm,mm,rad,rad,rad)\n"
                      << "    --align-cov-diag sx,sy,sz,srx,sry,srz\n"
                      << "    --align-cov-full c00,...,c55         (36 row-major doubles)\n"
                      << "    --eff-tp e0,e1,e2,e3,e4,e5\n"
                      << "    --pb-x0-scale <float>  --pb-nu <float>  --rho-scale <float>\n"
                      << "    --c-merge <float>  --sigma-floor <float>  --daf-tmin <float>\n"
                      << "    --eff-shift <float>  --beam-width <int>  --max-events <int>\n"
                      << "    --no-mt-arrays (compact systematic mode) --summary-json <path>\n";
            std::exit(0);
        } else {
            throw std::runtime_error("Unknown CLI argument: " + a);
        }
    }
    if (opt.inputPath.empty() || opt.outputPath.empty()) {
        throw std::runtime_error("Both --input and --output are required.");
    }
    return opt;
}

void writeSummaryJsonAtomic(const std::string& path,
                            uint64_t nEventsRead,
                            uint64_t nEventsWritten,
                            uint64_t nTracks3St,
                            uint64_t nView6BlindedDropped,
                            double wallSec,
                            const S231Blinding::BlindingAuditCounters& ctr,
                            uint64_t data2526SrRows,
                            const CliOptions& opt) {
    const std::string tmpPath = path + ".s232.tmp";
    std::ofstream ofs(tmpPath, std::ios::trunc);
    if (!ofs.is_open()) {
        throw std::runtime_error("Cannot open summary JSON tmp path: " + tmpPath);
    }
    const double usPerEv = (nEventsRead > 0ULL) ? (1.0e6 * wallSec / static_cast<double>(nEventsRead)) : 0.0;
    ofs << std::setprecision(10)
        << "{\n"
        << "  \"schema_version\": " << S232Blinding::kSchemaVersion << ",\n"
        << "  \"guard_version\": \"" << S232Blinding::kGuardVersion << "\",\n"
        << "  \"input_root\": \"" << jsonEscape(opt.inputPath) << "\",\n"
        << "  \"output_npz\": \"" << jsonEscape(opt.outputPath) << "\",\n"
        << "  \"n_events_read\": " << nEventsRead << ",\n"
        << "  \"n_events\": " << nEventsWritten << ",\n"
        << "  \"n_3st_tracks_processed\": " << nTracks3St << ",\n"
        << "  \"n_view6_blinded_dropped\": " << nView6BlindedDropped << ",\n"
        << "  \"wall_time_sec\": " << wallSec << ",\n"
        << "  \"us_per_event\": " << usPerEv << ",\n"
        << "  \"blinding_leaked_data_2526\": " << ctr.blindingLeakedData2526 << ",\n"
        << "  \"data_2526_sr_rows\": " << data2526SrRows << ",\n"
        << "  \"pb_x0_scale\": " << opt.cfg.pbX0Scale << ",\n"
        << "  \"pb_nu\": " << opt.cfg.pbNu << ",\n"
        << "  \"rho_scale\": " << opt.cfg.rhoScale << ",\n"
        << "  \"c_merge\": " << opt.cfg.cMerge << ",\n"
        << "  \"daf_tmin\": " << opt.cfg.dafTMin << ",\n"
        << "  \"eff_shift\": " << opt.cfg.effShift << ",\n"
        << "  \"align_delta\": ["
        << opt.cfg.alignDelta[0] << ", " << opt.cfg.alignDelta[1] << ", "
        << opt.cfg.alignDelta[2] << ", " << opt.cfg.alignDelta[3] << ", "
        << opt.cfg.alignDelta[4] << ", " << opt.cfg.alignDelta[5] << "]\n"
        << "}\n";
    // Flush AND close BEFORE checking stream status (catches deferred EOS/AFS close(2) errors!)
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

} // namespace

int main(int argc, char** argv) {
    ROOT::DisableImplicitMT();

    try {
        const CliOptions opt = parseArgs(argc, argv);
        const auto tStart = std::chrono::steady_clock::now();

        std::unique_ptr<TFile> inFile(TFile::Open(opt.inputPath.c_str(), "READ"));
        if (!inFile || inFile->IsZombie()) {
            throw std::runtime_error("Cannot open input micro-vault ROOT file: " + opt.inputPath);
        }

        TTree* waferTree = dynamic_cast<TTree*>(inFile->Get("s232_wafer_frames"));
        TTree* eventTree = dynamic_cast<TTree*>(inFile->Get("s232_rich_ift"));
        if (!waferTree || !eventTree) {
            throw std::runtime_error("Input ROOT file missing s232_wafer_frames or s232_rich_ift");
        }

        // Gate A2: Hard Schema 23201 NoRedQ check on BOTH eventTree and waferTree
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
            S232Blinding::assertSchema23201NoRedQ(branchNames);
        }

        // 1. Load & deduplicate 48 aligned wafer frames per (run_iov_id, wafer_hash)
        std::unordered_map<uint32_t, std::vector<S232Daf::WaferFrame>> waferMap;
        std::set<uint64_t> seenIovWafer;
        {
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
                    throw std::runtime_error("ROOT I/O error reading s232_wafer_frames entry " +
                                             std::to_string(i));
                }
                if (wf_st != 0u) continue;
                const uint64_t dedupKey = (static_cast<uint64_t>(wf_iov) << 16u) |
                                          static_cast<uint64_t>(wf_hash);
                if (!seenIovWafer.insert(dedupKey).second) {
                    continue; // Deduplicate repeated shard wafer entries from hadd!
                }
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
        if (waferMap.empty()) {
            throw std::runtime_error("No Station-0 wafer frames loaded from s232_wafer_frames!");
        }

        // 2. Bind Schema 23201 event branches
        ULong64_t ev_uid64 = 0ULL, ev_event_id = 0ULL;
        UInt_t ev_run = 0u, ev_run_iov_id = 0u, ev_flags_s232 = 0u;
        UShort_t ev_dataset_id = 0u;
        UChar_t ev_is_mc = 0u, ev_sample_kind = 0u, ev_stream_tag = 0u, ev_era_id = 0u;

        std::vector<UChar_t>   *v_trk_coll = nullptr, *v_trk_rank = nullptr, *v_trk_n_layers = nullptr;
        std::vector<UChar_t>   *v_trk_n_hits_st0 = nullptr, *v_trk_n_planes_st0 = nullptr, *v_trk_cov_pd = nullptr;
        std::vector<Char_t>    *v_trk_charge = nullptr, *v_trk_is_fwd = nullptr;
        std::vector<UShort_t>  *v_trk_n_meas = nullptr;
        std::vector<UInt_t>    *v_trk_hit_set = nullptr;
        std::vector<Float_t>   *v_trk_p0 = nullptr, *v_trk_px0 = nullptr, *v_trk_py0 = nullptr, *v_trk_pz0 = nullptr;
        std::vector<Float_t>   *v_trk_x0 = nullptr, *v_trk_y0 = nullptr, *v_trk_z0 = nullptr;
        std::vector<Float_t>   *v_trk_chi2 = nullptr, *v_trk_ndof = nullptr;
        std::vector<Float_t>   *v_trk_r_max_s123 = nullptr, *v_trk_r_max_all = nullptr;
        std::vector<Int_t>     *v_trk_s123_off = nullptr, *v_trk_st0_off = nullptr;
        std::vector<UChar_t>   *v_trk_s123_len = nullptr, *v_trk_st0_len = nullptr;
        std::vector<ULong64_t> *v_trk_s123_ids = nullptr, *v_trk_st0_ids = nullptr;
        std::vector<Int_t>     *v_trk_truth_bc_s123 = nullptr, *v_trk_truth_pdg_s123 = nullptr;
        std::vector<Float_t>   *v_trk_truth_pur_s123 = nullptr;
        std::vector<Int_t>     *v_trk_truth_bc_st0 = nullptr, *v_trk_truth_pdg_st0 = nullptr;
        std::vector<Float_t>   *v_trk_truth_pur_st0 = nullptr;

        std::vector<Double_t>  *v_t3_s1_state5 = nullptr, *v_t3_s1_cov15 = nullptr;
        std::vector<Double_t>  *v_t3_pb_state5 = nullptr, *v_t3_pb_jac25 = nullptr, *v_t3_pb_qpre15 = nullptr;

        std::vector<ULong64_t> *v_cl_compact_id = nullptr;
        std::vector<UShort_t>  *v_cl_wafer_hash = nullptr, *v_cl_strip = nullptr, *v_cl_time_bin = nullptr;
        std::vector<UChar_t>   *v_cl_plane6 = nullptr, *v_cl_width = nullptr;
        std::vector<Float_t>   *v_cl_u_loc = nullptr;
        std::vector<Int_t>     *v_cl_truth_bc = nullptr, *v_cl_truth_pdg = nullptr;
        std::vector<Float_t>   *v_cl_truth_p_gev = nullptr;

        bindRequiredBranch(eventTree, "uid64", &ev_uid64);
        bindRequiredBranch(eventTree, "event_id", &ev_event_id);
        bindRequiredBranch(eventTree, "run", &ev_run);
        bindRequiredBranch(eventTree, "dataset_id", &ev_dataset_id);
        bindRequiredBranch(eventTree, "is_mc", &ev_is_mc);
        bindRequiredBranch(eventTree, "sample_kind", &ev_sample_kind);
        bindRequiredBranch(eventTree, "stream_tag", &ev_stream_tag);
        bindRequiredBranch(eventTree, "era_id", &ev_era_id);
        bindRequiredBranch(eventTree, "run_iov_id", &ev_run_iov_id);
        bindRequiredBranch(eventTree, "flags_s232", &ev_flags_s232);

        bindRequiredBranch(eventTree, "trk_coll", &v_trk_coll);
        bindRequiredBranch(eventTree, "trk_rank", &v_trk_rank);
        bindRequiredBranch(eventTree, "trk_charge", &v_trk_charge);
        bindRequiredBranch(eventTree, "trk_is_fwd", &v_trk_is_fwd);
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
        bindRequiredBranch(eventTree, "trk_st0_off", &v_trk_st0_off);
        bindRequiredBranch(eventTree, "trk_st0_len", &v_trk_st0_len);
        bindRequiredBranch(eventTree, "trk_st0_ids", &v_trk_st0_ids);
        bindRequiredBranch(eventTree, "trk_truth_bc_s123", &v_trk_truth_bc_s123);
        bindRequiredBranch(eventTree, "trk_truth_pdg_s123", &v_trk_truth_pdg_s123);
        bindRequiredBranch(eventTree, "trk_truth_pur_s123", &v_trk_truth_pur_s123);
        bindRequiredBranch(eventTree, "trk_truth_bc_st0", &v_trk_truth_bc_st0);
        bindRequiredBranch(eventTree, "trk_truth_pdg_st0", &v_trk_truth_pdg_st0);
        bindRequiredBranch(eventTree, "trk_truth_pur_st0", &v_trk_truth_pur_st0);

        bindRequiredBranch(eventTree, "t3_s1_state5", &v_t3_s1_state5);
        bindRequiredBranch(eventTree, "t3_s1_cov15", &v_t3_s1_cov15);
        bindRequiredBranch(eventTree, "t3_pb_state5", &v_t3_pb_state5);
        bindRequiredBranch(eventTree, "t3_pb_jac25", &v_t3_pb_jac25);
        bindRequiredBranch(eventTree, "t3_pb_qpre15", &v_t3_pb_qpre15);

        bindRequiredBranch(eventTree, "cl_compact_id", &v_cl_compact_id);
        bindRequiredBranch(eventTree, "cl_wafer_hash", &v_cl_wafer_hash);
        bindRequiredBranch(eventTree, "cl_plane6", &v_cl_plane6);
        bindRequiredBranch(eventTree, "cl_strip", &v_cl_strip);
        bindRequiredBranch(eventTree, "cl_width", &v_cl_width);
        bindRequiredBranch(eventTree, "cl_time_bin", &v_cl_time_bin);
        bindRequiredBranch(eventTree, "cl_u_loc", &v_cl_u_loc);
        bindRequiredBranch(eventTree, "cl_truth_bc", &v_cl_truth_bc);
        bindRequiredBranch(eventTree, "cl_truth_pdg", &v_cl_truth_pdg);
        bindRequiredBranch(eventTree, "cl_truth_p_gev", &v_cl_truth_p_gev);

        const Long64_t totalEntries = eventTree->GetEntries();
        const Long64_t nProc = (opt.maxEvents >= 0 && opt.maxEvents < totalEntries)
                                   ? opt.maxEvents
                                   : totalEntries;
        const size_t nCap = static_cast<size_t>(std::max<Long64_t>(nProc, 0));

        // 3. Pre-reserve ALL compact SoA output buffers (eliminates vector-doubling RSS spikes!)
        auto makeReserved = [nCap](auto& vec) { vec.reserve(nCap); };

        std::vector<uint64_t> out_uid64, out_event_id;
        std::vector<uint32_t> out_run, out_run_iov_id, out_flags_s232, out_daf_hit_set;
        std::vector<uint16_t> out_dataset_id, out_n_cl_ift;
        std::vector<uint8_t>  out_is_mc, out_sample_kind, out_stream_tag, out_era_id, out_n_3st;
        std::vector<uint8_t>  out_daf_valid, out_m3_n_hits, out_m4_n_hits, out_m5_n_hits;
        std::vector<uint8_t>  out_has_stereo_nonbend, out_n_planes_active, out_n_layers_active;
        std::vector<uint8_t>  out_daf_n_true_hits_st0;
        std::vector<int8_t>   out_daf_charge;

        // FP64 precision curvature states
        std::vector<double>   out_t3_s1_kappa, out_t3_s1_sigma_kappa;
        std::vector<double>   out_m3_kappa, out_m4_kappa, out_m5_kappa, out_m6_kappa;
        std::vector<double>   out_m7_kappa_bma, out_m7_sigma_kappa_bma;

        // Compact FP32 diagnostics, orthogonal consistency variables, and kinematics
        std::vector<float>    out_t3_s1_tx, out_t3_s1_ty, out_t3_r_max_s123;
        std::vector<float>    out_m3_sigma_kappa, out_m4_sigma_kappa, out_m4_llr;
        std::vector<float>    out_m5_sigma_kappa, out_m6_sigma_kappa_daf;
        std::vector<float>    out_m6_sigma_kappa_pdaf, out_m6_sigma_kappa_spread, out_gamma_pb;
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
        std::vector<int32_t>  out_daf_truth_bc_st0, out_daf_truth_pdg_st0;
        std::vector<float>    out_daf_truth_pur_st0;

        makeReserved(out_uid64); makeReserved(out_event_id);
        makeReserved(out_run); makeReserved(out_run_iov_id); makeReserved(out_flags_s232);
        makeReserved(out_daf_hit_set); makeReserved(out_dataset_id); makeReserved(out_n_cl_ift);
        makeReserved(out_is_mc); makeReserved(out_sample_kind); makeReserved(out_stream_tag);
        makeReserved(out_era_id); makeReserved(out_n_3st); makeReserved(out_daf_valid);
        makeReserved(out_m3_n_hits); makeReserved(out_m4_n_hits); makeReserved(out_m5_n_hits);
        makeReserved(out_has_stereo_nonbend); makeReserved(out_n_planes_active);
        makeReserved(out_n_layers_active); makeReserved(out_daf_n_true_hits_st0);
        makeReserved(out_daf_charge);
        makeReserved(out_t3_s1_kappa); makeReserved(out_t3_s1_sigma_kappa);
        makeReserved(out_m3_kappa); makeReserved(out_m4_kappa); makeReserved(out_m5_kappa);
        makeReserved(out_m6_kappa); makeReserved(out_m7_kappa_bma); makeReserved(out_m7_sigma_kappa_bma);
        makeReserved(out_t3_s1_tx); makeReserved(out_t3_s1_ty); makeReserved(out_t3_r_max_s123);
        makeReserved(out_m3_sigma_kappa); makeReserved(out_m4_sigma_kappa); makeReserved(out_m4_llr);
        makeReserved(out_m5_sigma_kappa); makeReserved(out_m6_sigma_kappa_daf);
        makeReserved(out_m6_sigma_kappa_pdaf); makeReserved(out_m6_sigma_kappa_spread);
        makeReserved(out_gamma_pb); makeReserved(out_delta_i_kappa); makeReserved(out_f_info);
        makeReserved(out_chi2_int_red); makeReserved(out_p_int); makeReserved(out_ndof_int);
        makeReserved(out_z_kappa_exact); makeReserved(out_z_nonbend); makeReserved(out_chi2_kink_pb);
        makeReserved(out_n_eff); makeReserved(out_sum_eff_active); makeReserved(out_f_active);
        makeReserved(out_ln_bf_ift); makeReserved(out_p_ift); makeReserved(out_dlnl_12);
        makeReserved(out_f_merged); makeReserved(out_daf_p0); makeReserved(out_daf_px0);
        makeReserved(out_daf_py0); makeReserved(out_daf_pz0); makeReserved(out_daf_x0);
        makeReserved(out_daf_y0); makeReserved(out_daf_z0); makeReserved(out_daf_tx);
        makeReserved(out_daf_ty); makeReserved(out_daf_x_vn); makeReserved(out_daf_y_vn);
        makeReserved(out_daf_x_v1); makeReserved(out_daf_y_v1); makeReserved(out_daf_x_v2);
        makeReserved(out_daf_y_v2); makeReserved(out_daf_x_trig); makeReserved(out_daf_y_trig);
        makeReserved(out_daf_r_ift); makeReserved(out_daf_r_vn); makeReserved(out_daf_theta_mrad);
        makeReserved(out_daf_r_max_s123); makeReserved(out_daf_r_max_all);
        makeReserved(out_daf_truth_bc_st0); makeReserved(out_daf_truth_pdg_st0);
        makeReserved(out_daf_truth_pur_st0);

        // Optional multi-track & St1-3 cluster-ID flat arrays
        std::vector<int32_t>  mt_evt_off;
        std::vector<uint8_t>  mt_coll, mt_rank, mt_n_layers, mt_n_hits_st0, mt_n_planes_st0;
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

        if (opt.emitMultiTrackArrays) {
            const size_t mtCap = nCap * 5u;
            mt_evt_off.reserve(nCap + 1u);
            mt_evt_off.push_back(0);
            mt_coll.reserve(mtCap); mt_rank.reserve(mtCap); mt_charge.reserve(mtCap);
            mt_n_meas.reserve(mtCap); mt_n_layers.reserve(mtCap);
            mt_n_hits_st0.reserve(mtCap); mt_n_planes_st0.reserve(mtCap); mt_hit_set.reserve(mtCap);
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

        // 4. Event loop with fail-closed 6-view blinding verification
        S231Blinding::BlindingAuditCounters auditCtr{};
        uint64_t data2526SrRows = 0ULL;
        uint64_t nTracks3StTotal = 0ULL;
        uint64_t nView6BlindedDropped = 0ULL;

        for (Long64_t iEv = 0; iEv < nProc; ++iEv) {
            if (eventTree->GetEntry(iEv) <= 0) {
                throw std::runtime_error("ROOT I/O error reading s232_rich_ift entry " +
                                         std::to_string(iEv));
            }

            // Gate A1 fail-closed blinding check on EVERY stored row!
            const bool isMc = (ev_is_mc != 0u);
            const bool safe = S232Blinding::verifyStoredRowSafe6View(
                isMc, ev_run, ev_flags_s232, nullptr, auditCtr);
            if (!isMc && ev_run > S231Blinding::kUnblindedMaxRun && ev_stream_tag == 1u) {
                ++data2526SrRows;
                ++auditCtr.blindingLeakedData2526;
            }
            if (!safe || auditCtr.blindingLeakedData2526 > 0ULL || data2526SrRows > 0ULL) {
                std::cerr << "[FATAL][GATE A1] Blinding violation detected on run=" << ev_run
                          << " event_id=" << ev_event_id << " stream_tag=" << int(ev_stream_tag)
                          << " flags_s232=0x" << std::hex << ev_flags_s232 << std::dec << "\n";
                return 2;
            }

            // Fail-closed wafer IOV lookup (ZERO silent cross-IOV fallback!)
            auto wfIt = waferMap.find(ev_run_iov_id);
            if (wfIt == waferMap.end() || wfIt->second.empty()) {
                throw std::runtime_error("Missing wafer frames for run_iov_id=" +
                                         std::to_string(ev_run_iov_id) + " (run=" +
                                         std::to_string(ev_run) + ")");
            }
            const auto& eventWafers = wfIt->second;

            // Build Track3StInput vector from Block B + Block C
            const size_t nTrkAll = v_trk_coll ? v_trk_coll->size() : 0u;
            size_t n3stInBlockB = 0u;
            int32_t lead3stTruthBcS123 = 0;
            for (size_t t = 0; t < nTrkAll; ++t) {
                if ((*v_trk_coll)[t] == 0u) {
                    if ((*v_trk_rank)[t] == 0u && t < v_trk_truth_bc_s123->size()) {
                        lead3stTruthBcS123 = (*v_trk_truth_bc_s123)[t];
                    }
                    ++n3stInBlockB;
                }
            }
            const size_t n3stC = v_t3_s1_state5 ? (v_t3_s1_state5->size() / 5u) : 0u;
            const size_t n3st = std::min(n3stInBlockB, n3stC);

            std::vector<S232Daf::Track3StInput> tracks3;
            tracks3.reserve(n3st);
            size_t c3Idx = 0u;
            for (size_t t = 0; t < nTrkAll && c3Idx < n3st; ++t) {
                if ((*v_trk_coll)[t] != 0u) continue;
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
                ++c3Idx;
            }
            nTracks3StTotal += tracks3.size();

            const size_t nCl = v_cl_compact_id ? v_cl_compact_id->size() : 0u;
            std::vector<S232Daf::IftCluster> clusters;
            clusters.reserve(nCl);
            for (size_t c = 0; c < nCl; ++c) {
                S232Daf::IftCluster cl;
                cl.compactId = (*v_cl_compact_id)[c];
                cl.waferHash = (*v_cl_wafer_hash)[c];
                cl.plane6 = (*v_cl_plane6)[c];
                cl.strip = (*v_cl_strip)[c];
                cl.width = std::max<uint8_t>((*v_cl_width)[c], 1u);
                cl.timeBin = (*v_cl_time_bin)[c];
                cl.uLoc = static_cast<double>((*v_cl_u_loc)[c]);
                cl.truthBc = (c < v_cl_truth_bc->size()) ? (*v_cl_truth_bc)[c] : 0;
                cl.truthPdg = (c < v_cl_truth_pdg->size()) ? (*v_cl_truth_pdg)[c] : 0;
                cl.truthPGeV = (c < v_cl_truth_p_gev->size())
                                   ? static_cast<double>((*v_cl_truth_p_gev)[c])
                                   : 0.0;
                clusters.push_back(cl);
            }

            std::vector<S232Daf::TrackDafResult> dafRes;
            if (!tracks3.empty()) {
                dafRes = S232Daf::solveEvent(tracks3, eventWafers, clusters, opt.cfg);
            }

            size_t leadIdx = 0u;
            for (size_t t = 0; t < tracks3.size(); ++t) {
                if (tracks3[t].rank == 0u) {
                    leadIdx = t;
                    break;
                }
            }
            const bool hasLeadDaf = (leadIdx < dafRes.size()) && dafRes[leadIdx].valid;

            // NoRedQBlindingGuard-v3.1 ALL-TRACK 6th-view (Seeded_7D_DAF) RAM firewall:
            // On colliding run > 17230 real Data:
            //   1. Drop rows with !hasLeadDaf (prevents emitting daf_valid==0 without flat
            //      3ST/Orig columns, which would fail downstream 0-track conservative guards).
            //   2. On non-W1/W2 colliding rows, check EVERY valid track in dafRes in BOTH
            //      exact FP64 and serialized FP32 rounding (eliminating float32 boundary drift)
            //      with NaN-propagating rMaxAll; if ANY track enters E_max, drop event in RAM!
            if (!isMc && ev_run > S231Blinding::kUnblindedMaxRun) {
                const bool isCollEv = (ev_flags_s232 & S231Blinding::kFlagIsColl) != 0u;
                const bool isW12Ev =
                    (ev_flags_s232 & (S231Blinding::kFlagIsW1Prompt2H |
                                      S231Blinding::kFlagIsW2NegMirror)) != 0u;
                if (isCollEv && !hasLeadDaf) {
                    ++nView6BlindedDropped;
                    continue;
                }
                if (isCollEv && !isW12Ev) {
                    bool anyView6InEmax = false;
                    for (size_t t = 0; t < dafRes.size(); ++t) {
                        if (!dafRes[t].valid) continue;
                        const auto& rt = dafRes[t];
                        const auto& tt = tracks3[t];
                        const double rMaxAll64 = maxPropagateNaN(tt.rMaxS123, rt.rIftMm);
                        S231Blinding::TrackView v6{};
                        v6.valid = true;
                        v6.longTracks = static_cast<int32_t>(tracks3.size());
                        v6.pz0GeV = rt.pz0BmaGeV;
                        v6.rMaxS123Mm = tt.rMaxS123;
                        v6.rMaxAllMm = rMaxAll64;
                        v6.rIftMm = rt.rIftMm;
                        v6.rVnMm = rt.rVnMm;
                        v6.thetaMrad = rt.thetaMrad;

                        // Mirror serialized float32 scalar AND Cartesian values to eliminate
                        // any float32 rounding boundary drift against downstream Python Guard v3.1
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

                        S231Blinding::TrackView v6f{};
                        v6f.valid = true;
                        v6f.longTracks = static_cast<int32_t>(tracks3.size());
                        v6f.pz0GeV = pzF;
                        v6f.rMaxS123Mm = rm123F;
                        v6f.rMaxAllMm = static_cast<double>(static_cast<float>(rMaxAll64));
                        v6f.rIftMm = static_cast<double>(static_cast<float>(rt.rIftMm));
                        v6f.rVnMm = static_cast<double>(static_cast<float>(rt.rVnMm));
                        v6f.thetaMrad = static_cast<double>(static_cast<float>(rt.thetaMrad));

                        S231Blinding::TrackView v6c = v6f;
                        v6c.rMaxAllMm = maxPropagateNaN(rm123F, rIftCartF);
                        v6c.rIftMm = rIftCartF;
                        v6c.rVnMm = rVnCartF;
                        v6c.thetaMrad = thetaCartF;

                        const double rV2CartF = std::hypot(
                            static_cast<double>(static_cast<float>(rt.xV2Mm)),
                            static_cast<double>(static_cast<float>(rt.yV2Mm)));
                        S231Blinding::TrackView v6v2 = v6c;
                        v6v2.rIftMm = rV2CartF;

                        if (S231Blinding::isTrackViewInConservativeEmax(v6) ||
                            S231Blinding::isTrackViewInConservativeEmax(v6f) ||
                            S231Blinding::isTrackViewInConservativeEmax(v6c) ||
                            S231Blinding::isTrackViewInConservativeEmax(v6v2)) {
                            anyView6InEmax = true;
                            break;
                        }
                    }
                    if (anyView6InEmax) {
                        ++nView6BlindedDropped;
                        continue;
                    }
                }
            }

            out_uid64.push_back(ev_uid64);
            out_event_id.push_back(ev_event_id);
            out_run.push_back(ev_run);
            out_dataset_id.push_back(ev_dataset_id);
            out_is_mc.push_back(ev_is_mc);
            out_sample_kind.push_back(ev_sample_kind);
            out_stream_tag.push_back(ev_stream_tag);
            out_era_id.push_back(ev_era_id);
            out_run_iov_id.push_back(ev_run_iov_id);
            out_flags_s232.push_back(
                ev_flags_s232 | (hasLeadDaf ? S232Blinding::kFlagHas7DDAF : 0u));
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
                    mt_truth_bc_s123.push_back((*v_trk_truth_bc_s123)[t]);
                    mt_truth_pdg_s123.push_back((*v_trk_truth_pdg_s123)[t]);
                    mt_truth_pur_s123.push_back((*v_trk_truth_pur_s123)[t]);
                    mt_truth_bc_st0.push_back((*v_trk_truth_bc_st0)[t]);
                    mt_truth_pdg_st0.push_back((*v_trk_truth_pdg_st0)[t]);
                    mt_truth_pur_st0.push_back((*v_trk_truth_pur_st0)[t]);

                    const int32_t offSrc = (*v_trk_s123_off)[t];
                    const uint8_t lenSrc = (*v_trk_s123_len)[t];
                    mt_s123_off.push_back(static_cast<int32_t>(mt_s123_ids.size()));
                    if (offSrc >= 0 && static_cast<size_t>(offSrc + lenSrc) <= v_trk_s123_ids->size()) {
                        mt_s123_len.push_back(lenSrc);
                        for (uint8_t q = 0; q < lenSrc; ++q) {
                            mt_s123_ids.push_back((*v_trk_s123_ids)[static_cast<size_t>(offSrc + q)]);
                        }
                    } else {
                        mt_s123_len.push_back(0u);
                    }
                }
                mt_evt_off.push_back(static_cast<int32_t>(mt_coll.size()));
            }

            if (hasLeadDaf) {
                const auto& r = dafRes[leadIdx];
                const auto& t0 = tracks3[leadIdx];
                out_daf_valid.push_back(1u);
                out_daf_charge.push_back(r.chargeBma);
                out_t3_s1_kappa.push_back(t0.s1State5[4]);
                out_t3_s1_sigma_kappa.push_back(std::sqrt(std::max(t0.s1Cov5(4, 4), 1.0e-18)));
                out_t3_s1_tx.push_back(static_cast<float>(t0.s1State5[2]));
                out_t3_s1_ty.push_back(static_cast<float>(t0.s1State5[3]));
                out_t3_r_max_s123.push_back(static_cast<float>(t0.rMaxS123));

                out_m3_kappa.push_back(r.m3Kappa);
                out_m3_sigma_kappa.push_back(static_cast<float>(r.m3SigmaKappa));
                out_m3_n_hits.push_back(r.m3NHits);
                out_m4_kappa.push_back(r.m4Kappa);
                out_m4_sigma_kappa.push_back(static_cast<float>(r.m4SigmaKappa));
                out_m4_llr.push_back(static_cast<float>(r.m4Llr));
                out_m4_n_hits.push_back(r.m4NHits);
                out_m5_kappa.push_back(r.m5Kappa);
                out_m5_sigma_kappa.push_back(static_cast<float>(r.m5SigmaKappa));
                out_m5_n_hits.push_back(r.m5NHits);
                out_m6_kappa.push_back(r.m6Kappa);
                out_m6_sigma_kappa_daf.push_back(static_cast<float>(r.m6SigmaKappaDaf));
                out_m6_sigma_kappa_pdaf.push_back(static_cast<float>(r.m6SigmaKappaPdaf));
                out_m6_sigma_kappa_spread.push_back(static_cast<float>(r.m6SigmaKappaSpread));
                out_gamma_pb.push_back(static_cast<float>(r.gammaPb));

                out_m7_kappa_bma.push_back(r.m7KappaBma);
                out_m7_sigma_kappa_bma.push_back(r.m7SigmaKappaBma);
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

                int32_t bestBc = 0, bestPdg = 0;
                float purSt0 = 0.0f;
                uint8_t nTrueMatch = 0u;
                if (isMc) {
                    std::unordered_map<int32_t, double> bcWeight;
                    std::unordered_map<int32_t, int32_t> bcPdg;
                    double totW = 0.0;
                    for (int k = 0; k < S232Daf::kNumIftPlanes; ++k) {
                        const int32_t cIdx = r.bestClusterIdx[static_cast<size_t>(k)];
                        if (cIdx < 0 || static_cast<size_t>(cIdx) >= clusters.size()) continue;
                        const double wk = r.planeWeightSum[static_cast<size_t>(k)];
                        const auto& cl = clusters[static_cast<size_t>(cIdx)];
                        totW += wk;
                        if (cl.truthBc != 0) {
                            bcWeight[cl.truthBc] += wk;
                            bcPdg[cl.truthBc] = cl.truthPdg;
                            if (lead3stTruthBcS123 != 0 && cl.truthBc == lead3stTruthBcS123) {
                                ++nTrueMatch;
                            }
                        }
                    }
                    double bestW = 0.0;
                    for (const auto& kv : bcWeight) {
                        if (kv.second > bestW) {
                            bestW = kv.second;
                            bestBc = kv.first;
                        }
                    }
                    if (bestBc != 0) bestPdg = bcPdg[bestBc];
                    if (totW > 1.0e-6) purSt0 = static_cast<float>(bestW / totW);
                }
                out_daf_truth_bc_st0.push_back(bestBc);
                out_daf_truth_pdg_st0.push_back(bestPdg);
                out_daf_truth_pur_st0.push_back(purSt0);
                out_daf_n_true_hits_st0.push_back(nTrueMatch);
            } else {
                const float nanF = std::numeric_limits<float>::quiet_NaN();
                out_daf_valid.push_back(0u);
                out_daf_charge.push_back(0);
                out_t3_s1_kappa.push_back(0.0);
                out_t3_s1_sigma_kappa.push_back(0.0);
                out_t3_s1_tx.push_back(0.0f);
                out_t3_s1_ty.push_back(0.0f);
                out_t3_r_max_s123.push_back(nanF);
                out_m3_kappa.push_back(0.0);
                out_m3_sigma_kappa.push_back(0.0f);
                out_m3_n_hits.push_back(0u);
                out_m4_kappa.push_back(0.0);
                out_m4_sigma_kappa.push_back(0.0f);
                out_m4_llr.push_back(0.0f);
                out_m4_n_hits.push_back(0u);
                out_m5_kappa.push_back(0.0);
                out_m5_sigma_kappa.push_back(0.0f);
                out_m5_n_hits.push_back(0u);
                out_m6_kappa.push_back(0.0);
                out_m6_sigma_kappa_daf.push_back(0.0f);
                out_m6_sigma_kappa_pdaf.push_back(0.0f);
                out_m6_sigma_kappa_spread.push_back(0.0f);
                out_gamma_pb.push_back(1.0f);
                out_m7_kappa_bma.push_back(0.0);
                out_m7_sigma_kappa_bma.push_back(0.0);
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
            }
        }

        // Release ROOT file handles before writing compressed .npz to reduce peak RSS
        inFile->Close();
        inFile.reset();

        if (auditCtr.blindingLeakedData2526 != 0ULL || data2526SrRows != 0ULL) {
            std::cerr << "[FATAL][GATE A1] Non-zero blinding leak counters!\n";
            return 2;
        }

        const uint64_t nWritten = static_cast<uint64_t>(out_uid64.size());

        // 5. Write compressed .npz overlay atomically, releasing each buffer after DEFLATE
        NpzWriter npz(opt.outputPath);
        npz.addScalar<uint32_t>("schema_version", S232Blinding::kSchemaVersion, "<u4");
        npz.addScalar<uint64_t>("n_events", nWritten, "<u8");
        npz.addScalar<uint64_t>("blinding_leaked_data_2526", auditCtr.blindingLeakedData2526, "<u8");
        npz.addScalar<uint64_t>("data_2526_sr_rows", data2526SrRows, "<u8");
        npz.addScalar<uint64_t>("n_view6_blinded_dropped", nView6BlindedDropped, "<u8");

        npz.addArray1DAndRelease("uid64", out_uid64, "<u8");
        npz.addArray1DAndRelease("event_id", out_event_id, "<u8");
        npz.addArray1DAndRelease("run", out_run, "<u4");
        npz.addArray1DAndRelease("dataset_id", out_dataset_id, "<u2");
        npz.addArray1DAndRelease("is_mc", out_is_mc, "|u1");
        npz.addArray1DAndRelease("sample_kind", out_sample_kind, "|u1");
        npz.addArray1DAndRelease("stream_tag", out_stream_tag, "|u1");
        npz.addArray1DAndRelease("era_id", out_era_id, "|u1");
        npz.addArray1DAndRelease("run_iov_id", out_run_iov_id, "<u4");
        npz.addArray1DAndRelease("flags_s232", out_flags_s232, "<u4");
        npz.addArray1DAndRelease("n_cl_ift", out_n_cl_ift, "<u2");
        npz.addArray1DAndRelease("n_3st", out_n_3st, "|u1");

        npz.addArray1DAndRelease("daf_valid", out_daf_valid, "|u1");
        npz.addArray1DAndRelease("daf_charge", out_daf_charge, "|i1");
        npz.addArray1DAndRelease("t3_s1_kappa", out_t3_s1_kappa, "<f8");
        npz.addArray1DAndRelease("t3_s1_sigma_kappa", out_t3_s1_sigma_kappa, "<f8");
        npz.addArray1DAndRelease("t3_s1_tx", out_t3_s1_tx, "<f4");
        npz.addArray1DAndRelease("t3_s1_ty", out_t3_s1_ty, "<f4");
        npz.addArray1DAndRelease("t3_r_max_s123", out_t3_r_max_s123, "<f4");

        npz.addArray1DAndRelease("m3_kappa", out_m3_kappa, "<f8");
        npz.addArray1DAndRelease("m3_sigma_kappa", out_m3_sigma_kappa, "<f4");
        npz.addArray1DAndRelease("m3_n_hits", out_m3_n_hits, "|u1");
        npz.addArray1DAndRelease("m4_kappa", out_m4_kappa, "<f8");
        npz.addArray1DAndRelease("m4_sigma_kappa", out_m4_sigma_kappa, "<f4");
        npz.addArray1DAndRelease("m4_llr", out_m4_llr, "<f4");
        npz.addArray1DAndRelease("m4_n_hits", out_m4_n_hits, "|u1");
        npz.addArray1DAndRelease("m5_kappa", out_m5_kappa, "<f8");
        npz.addArray1DAndRelease("m5_sigma_kappa", out_m5_sigma_kappa, "<f4");
        npz.addArray1DAndRelease("m5_n_hits", out_m5_n_hits, "|u1");
        npz.addArray1DAndRelease("m6_kappa", out_m6_kappa, "<f8");
        npz.addArray1DAndRelease("m6_sigma_kappa_daf", out_m6_sigma_kappa_daf, "<f4");
        npz.addArray1DAndRelease("m6_sigma_kappa_pdaf", out_m6_sigma_kappa_pdaf, "<f4");
        npz.addArray1DAndRelease("m6_sigma_kappa_spread", out_m6_sigma_kappa_spread, "<f4");
        npz.addArray1DAndRelease("gamma_pb", out_gamma_pb, "<f4");

        npz.addArray1DAndRelease("m7_kappa_bma", out_m7_kappa_bma, "<f8");
        npz.addArray1DAndRelease("m7_sigma_kappa_bma", out_m7_sigma_kappa_bma, "<f8");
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

        const auto tEnd = std::chrono::steady_clock::now();
        const double wallSec = std::chrono::duration<double>(tEnd - tStart).count();
        const double usPerEv =
            (nProc > 0) ? (1.0e6 * wallSec / static_cast<double>(nProc)) : 0.0;

        if (!opt.summaryJsonPath.empty()) {
            writeSummaryJsonAtomic(opt.summaryJsonPath, static_cast<uint64_t>(nProc),
                                   nWritten, nTracks3StTotal, nView6BlindedDropped, wallSec,
                                   auditCtr, data2526SrRows, opt);
        }

        std::cout << "[s232_7d_pb_daf_engine] Read " << nProc << " events, wrote " << nWritten
                  << " (" << nTracks3StTotal << " 3ST tracks, view6_dropped="
                  << nView6BlindedDropped << ") in " << std::fixed << std::setprecision(3)
                  << wallSec << " s (" << std::setprecision(1) << usPerEv
                  << " us/ev), blinding_leaked_data_2526=0, output=" << opt.outputPath << "\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "[s232_7d_pb_daf_engine][ERROR] " << ex.what() << "\n";
        return 1;
    }
}

#endif // S232_BUILD_STANDALONE
