#include "S234GeoModelStudyAlg.h"

#include "Acts/Definitions/Algebra.hpp"
#include "Acts/Definitions/Direction.hpp"
#include "Acts/Definitions/TrackParametrization.hpp"
#include "Acts/Definitions/Units.hpp"
#include "Acts/EventData/ParticleHypothesis.hpp"
#include "Acts/Geometry/GeometryIdentifier.hpp"
#include "Acts/Geometry/TrackingGeometry.hpp"
#include "Acts/Surfaces/PlaneSurface.hpp"
#include "Acts/Surfaces/Surface.hpp"
#include "Acts/Utilities/VectorHelpers.hpp"

#include "FaserActsGeometry/FaserActsFrameTransforms.h"
#include "FaserActsGeometry/FaserActsGeometryContext.h"
#include "FaserActsGeometry/FaserJsonMaterialDecorator.h"
#include "FaserActsGeometryInterfaces/IFaserActsTrackingGeometryTool.h"

#include "GaudiKernel/IProperty.h"
#include "Identifier/Identifier.h"
#include "Identifier/IdentifierHash.h"
#include "InDetConditionsSummaryService/InDetHierarchy.h"
#include "StoreGate/ReadHandle.h"
#include "TrackerIdentifier/FaserSCT_ID.h"
#include "TrackerPrepRawData/FaserSCT_Cluster.h"
#include "TrackerPrepRawData/FaserSCT_ClusterCollection.h"
#include "TrackerRIO_OnTrack/FaserSCT_ClusterOnTrack.h"
#include "TrackerReadoutGeometry/SCT_DetectorManager.h"
#include "TrackerReadoutGeometry/SiDetectorElement.h"
#include "TrackerReadoutGeometry/SiIntersect.h"
#include "TrkEventPrimitives/FitQuality.h"
#include "TrkEventPrimitives/ParamDefs.h"
#include "TrkParameters/TrackParameters.h"
#include "TrkTrack/Track.h"
#include "TrkTrack/TrackInfo.h"
#include "TrkTrack/TrackStateOnSurface.h"

#include <Compression.h>
#include <TDirectory.h>
#include <TFile.h>
#include <TTree.h>

#include <Eigen/Cholesky>

#include <dlfcn.h>
#include <limits.h>
#include <stdlib.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>

namespace {

using Mat5 = Eigen::Matrix<double, 5, 5>;
using Vec5 = Eigen::Matrix<double, 5, 1>;

constexpr uint32_t kSchemaVersion23401 = 23401u;
constexpr double   kNominalSt0DefZMm   = -1860.150000;
constexpr double   kNominalSt123DefZMm =  1237.400000;
constexpr double   kGeoDefZTolMm       =  1.0e-4;
constexpr double   kIftZCutMm          = -1000.0;
constexpr double   kDefaultSigmaUMm    =  0.080 / 3.4641016151377544;  // 0.080 / sqrt(12)
constexpr double   kNaND               = std::numeric_limits<double>::quiet_NaN();
constexpr float    kNaNF               = std::numeric_limits<float>::quiet_NaN();

// Schema 23401 flags_s234 bit constants (synced 1:1 with s234_worker_compact_vault.py:118-160)
constexpr uint32_t kFlagIsMC            = 1u << 0;
constexpr uint32_t kFlagHasOrig4ST      = 1u << 8;
constexpr uint32_t kFlagHas4R16         = 1u << 9;
constexpr uint32_t kFlagHas3R16         = 1u << 10;
constexpr uint32_t kFlagHas4STFwd       = 1u << 22;
constexpr uint32_t kFlagHas4STBwd       = 1u << 23;
constexpr uint32_t kFlagHas4STBi        = 1u << 24;
constexpr uint32_t kFlagHasPreRefShadow = 1u << 25;
constexpr uint32_t kFlagDirectGeoModel  = 1u << 26;
constexpr uint32_t kFlagIsC8bPreload    = 1u << 27;
constexpr uint32_t kFlagIsCleanAlignRaw = 1u << 28;

inline bool isSpd5x5(const Mat5& m) noexcept {
    if (!m.allFinite()) return false;
    const Mat5 sym = 0.5 * (m + m.transpose());
    Eigen::LLT<Mat5> llt(sym);
    return llt.info() == Eigen::Success;
}

inline void packSym5ToUpper15(const Mat5& m, double out15[15]) noexcept {
    int idx = 0;
    for (int r = 0; r < 5; ++r) {
        for (int c = r; c < 5; ++c) {
            out15[idx++] = 0.5 * (m(r, c) + m(c, r));
        }
    }
}

inline int zFaserToStation(double zFaserMm) noexcept {
    if (!std::isfinite(zFaserMm)) return -1;
    if (zFaserMm < -100.0) return 0;
    if (zFaserMm <  640.0) return 1;
    if (zFaserMm < 1830.0) return 2;
    return 3;
}

inline uint8_t countSortedIntersection(const std::vector<uint64_t>& a,
                                       const std::vector<uint64_t>& b) noexcept {
    size_t i = 0u, j = 0u, cnt = 0u;
    while (i < a.size() && j < b.size()) {
        if (a[i] == b[j]) {
            ++cnt;
            ++i;
            ++j;
        } else if (a[i] < b[j]) {
            ++i;
        } else {
            ++j;
        }
    }
    return static_cast<uint8_t>(std::min<size_t>(cnt, 255u));
}

inline bool readBoolToolProperty(const IAlgTool* tool, const std::string& propName, bool& outVal) {
    const auto* propIf = dynamic_cast<const IProperty*>(tool);
    if (!propIf) {
        return false;
    }
    std::string strVal;
    if (propIf->getProperty(propName, strVal).isFailure()) {
        return false;
    }
    std::string low;
    low.reserve(strVal.size());
    for (unsigned char ch : strVal) {
        if (!std::isspace(ch)) {
            low.push_back(static_cast<char>(std::tolower(ch)));
        }
    }
    if (low == "true" || low == "1") {
        outVal = true;
        return true;
    }
    if (low == "false" || low == "0") {
        outVal = false;
        return true;
    }
    return false;
}

inline bool fileContainsAsciiMarker(const std::string& path,
                                    const std::string& marker,
                                    bool& outReadOk) {
    outReadOk = false;
    if (path.empty() || marker.empty()) return false;
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) return false;
    std::string buf((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    if (ifs.bad() || buf.empty()) return false;
    outReadOk = true;
    return buf.find(marker) != std::string::npos;
}

inline bool endsWithStr(const std::string& s, const std::string& suffix) noexcept {
    return s.size() >= suffix.size() &&
           s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

/**
 * Convert ACTS BoundTrackParameters on makeTargetPlaneSurface(z_F, activeRotated) to physical
 * FASER planar state x = (x_F, y_F, tx, ty, q/p_GeV) and exact analytic 5x5 Jacobian
 * J = d(x_F, y_F, tx, ty, q/p) / d(loc0, loc1, phi_A, theta_A, q/p).
 */
bool actsTargetPlaneToFaserPlanar(
    const Acts::BoundTrackParameters& bp,
    const Acts::GeometryContext& gctx,
    bool activeRotated,
    Vec5& outState,
    Mat5& outJac) noexcept {
    const Acts::Vector3 posF = FaserActs::fromActiveFrame(bp.position(gctx), activeRotated);
    const double phi   = bp.get<Acts::eBoundPhi>();
    const double theta = bp.get<Acts::eBoundTheta>();
    const double qop   = bp.get<Acts::eBoundQOverP>();  // ACTS native: GeV^-1

    if (!std::isfinite(phi) || !std::isfinite(theta) || !std::isfinite(qop) ||
        !posF.allFinite()) {
        return false;
    }

    const double sTh = std::sin(theta);
    const double cTh = std::cos(theta);
    const double sPh = std::sin(phi);
    const double cPh = std::cos(phi);

    outJac.setZero();
    if (activeRotated) {
        if (std::abs(sTh) < 1.0e-6 || std::abs(cPh) < 1.0e-6) {
            return false;
        }
        const double cotTh  = cTh / sTh;
        const double secPh  = 1.0 / cPh;
        const double tanPh  = sPh * secPh;
        const double csc2Th = 1.0 / (sTh * sTh);
        const double sec2Ph = secPh * secPh;

        const double tx = -cotTh * secPh;
        const double ty = tanPh;

        outState << posF.x(), posF.y(), tx, ty, qop;
        outJac(0, 1) =  1.0;                      // dx_F / d(loc1)
        outJac(1, 0) =  1.0;                      // dy_F / d(loc0)
        outJac(2, 2) = -cotTh * secPh * tanPh;    // dtx / d(phi_A)
        outJac(2, 3) =  csc2Th * secPh;           // dtx / d(theta_A)
        outJac(3, 2) =  sec2Ph;                   // dty / d(phi_A)
        outJac(4, 4) =  1.0;                      // d(q/p) / d(q/p)
    } else {
        if (std::abs(cTh) < 1.0e-6) {
            return false;
        }
        const double tanTh  = sTh / cTh;
        const double sec2Th = 1.0 / (cTh * cTh);
        const double tx = tanTh * cPh;
        const double ty = tanTh * sPh;
        outState << posF.x(), posF.y(), tx, ty, qop;
        const Acts::Transform3 trf = bp.referenceSurface().transform(gctx);
        const Acts::Vector3 e0 = trf.rotation().col(0);
        const Acts::Vector3 e1 = trf.rotation().col(1);
        outJac(0, 0) = e0.x();
        outJac(0, 1) = e1.x();
        outJac(1, 0) = e0.y();
        outJac(1, 1) = e1.y();
        outJac(2, 2) = -tanTh * sPh;
        outJac(2, 3) =  sec2Th * cPh;
        outJac(3, 2) =  tanTh * cPh;
        outJac(3, 3) =  sec2Th * sPh;
        outJac(4, 4) =  1.0;
    }
    return outState.allFinite() && outJac.allFinite();
}

}  // namespace

S234GeoModelStudyAlg::S234GeoModelStudyAlg(const std::string& name, ISvcLocator* pSvcLocator)
    : AthAlgorithm(name, pSvcLocator) {}

S234GeoModelStudyAlg::~S234GeoModelStudyAlg() {
    if (m_outTFile && m_outTFile->IsOpen()) {
        m_outTFile->Close();
    }
}

StatusCode S234GeoModelStudyAlg::initialize() {
    ATH_MSG_INFO("Initializing S234GeoModelStudyAlg -> " << m_outFile.value()
                 << " (Schema=" << kSchemaVersion23401
                 << ", ConfigId=" << m_configId.value()
                 << ", ConfigName=" << m_configName.value()
                 << ", ExpectedDzGeoMm=" << m_expectedDzGeoMm.value()
                 << ", ExpectStockGeomLib=" << m_expectStockGeomLib.value()
                 << ", EnablePreRefitShadow=" << m_enablePreRefitShadow.value()
                 << ", IsMC=" << m_isMC.value() << ")");

    ATH_CHECK(m_extrapolationTool.retrieve());
    ATH_CHECK(m_extrapolationToolNoMat.retrieve());

    // Fail-closed distinctness & material-interactor verification (Calypso spelling: InteractionMultiScatering!)
    if (m_extrapolationTool.get() == m_extrapolationToolNoMat.get()) {
        ATH_MSG_ERROR("ExtrapolationTool and ExtrapolationToolNoMat resolved to the SAME tool instance! "
                      "Configure distinct S234ExtrapMatTool (MCS=True,Eloss=True) and S234ExtrapNoMatTool (False,False).");
        return StatusCode::FAILURE;
    }
    bool matMcs = false, matEloss = false, noMatMcs = true, noMatEloss = true;
    if (!readBoolToolProperty(m_extrapolationTool.get(), "InteractionMultiScatering", matMcs) ||
        !readBoolToolProperty(m_extrapolationTool.get(), "InteractionEloss", matEloss) ||
        !readBoolToolProperty(m_extrapolationToolNoMat.get(), "InteractionMultiScatering", noMatMcs) ||
        !readBoolToolProperty(m_extrapolationToolNoMat.get(), "InteractionEloss", noMatEloss)) {
        ATH_MSG_ERROR("Failed to inspect InteractionMultiScatering/InteractionEloss properties on extrapolation tools");
        return StatusCode::FAILURE;
    }
    if (!matMcs || !matEloss || noMatMcs || noMatEloss) {
        ATH_MSG_ERROR("Invalid material configuration on extrapolation tools: "
                      << "Mat(MCS=" << matMcs << ",Eloss=" << matEloss << "), "
                      << "NoMat(MCS=" << noMatMcs << ",Eloss=" << noMatEloss << ")");
        return StatusCode::FAILURE;
    }

    if (!m_condSummaryTool.empty()) {
        ATH_CHECK(m_condSummaryTool.retrieve());
        m_condSummaryActive = true;
    } else {
        m_condSummaryActive = false;
        ATH_MSG_WARNING("ConditionsSummaryTool is empty; dead-wafer/bad-strip filtering disabled");
    }

    ATH_CHECK(m_eventInfoKey.initialize());
    ATH_CHECK(m_clusterKey.initialize());
    ATH_CHECK(m_sdoKey.initialize(m_isMC.value()));
    ATH_CHECK(m_truthKey.initialize(m_isMC.value()));
    ATH_CHECK(detStore()->retrieve(m_sctId, "FaserSCT_ID"));
    ATH_CHECK(detStore()->retrieve(m_sctMgr, "SCT"));

    // -----------------------------------------------------------------------
    // 1. Fail-Closed Startup GeoModel Unaligned z_F Audit (St0 48 wafers & St1..3 144 wafers)
    // -----------------------------------------------------------------------
    double sumSt0DefZ = 0.0;
    double sumSt123DefZ = 0.0;
    int nSt0 = 0;
    int nSt123 = 0;
    for (auto it = m_sctMgr->getDetectorElementBegin();
         it != m_sctMgr->getDetectorElementEnd(); ++it) {
        const TrackerDD::SiDetectorElement* detEl = *it;
        if (!detEl) continue;
        const int st = m_sctId->station(detEl->identify());
        const double zDef = detEl->defTransform().translation().z();
        if (st == 0) {
            sumSt0DefZ += zDef;
            ++nSt0;
        } else if (st >= 1 && st <= 3) {
            sumSt123DefZ += zDef;
            ++nSt123;
        }
    }
    if (nSt0 != 48 || nSt123 != 144) {
        ATH_MSG_ERROR("FAIL-CLOSED GEOMODEL AUDIT: expected 48 St0 and 144 St1..3 wafers, found nSt0="
                      << nSt0 << ", nSt123=" << nSt123);
        return StatusCode::FAILURE;
    }
    const double meanSt0DefZ = sumSt0DefZ / 48.0;
    const double meanSt123DefZ = sumSt123DefZ / 144.0;
    m_dzGeoMeasuredMm = meanSt0DefZ - kNominalSt0DefZMm;

    if (std::abs(m_dzGeoMeasuredMm - m_expectedDzGeoMm.value()) > kGeoDefZTolMm) {
        ATH_MSG_ERROR("FAIL-CLOSED GEOMODEL DZ AUDIT FAILED: measured dz_geo=" << m_dzGeoMeasuredMm
                      << " mm (meanSt0DefZ=" << meanSt0DefZ << " mm) != expected "
                      << m_expectedDzGeoMm.value() << " mm (tol=" << kGeoDefZTolMm << " mm)!");
        return StatusCode::FAILURE;
    }
    if (std::abs(meanSt123DefZ - kNominalSt123DefZMm) > kGeoDefZTolMm) {
        ATH_MSG_ERROR("FAIL-CLOSED GEOMODEL ST123 AUDIT FAILED: meanSt123DefZ=" << meanSt123DefZ
                      << " mm != nominal " << kNominalSt123DefZMm << " mm (tol=" << kGeoDefZTolMm << " mm)!");
        return StatusCode::FAILURE;
    }

    // -----------------------------------------------------------------------
    // 2. Fail-Closed dladdr Library Provenance Audit (Stock 92edaf0d vs C8b S233 Preload)
    // -----------------------------------------------------------------------
    void* symAddr = nullptr;
    auto fnPtr = &FaserActs::FaserJsonMaterialDecorator::extractBeamCoord;
    static_assert(sizeof(fnPtr) == sizeof(symAddr), "Function pointer size must match void* on POSIX");
    std::memcpy(&symAddr, &fnPtr, sizeof(symAddr));

    Dl_info dli{};
    m_geomLibPath.clear();
    if (dladdr(symAddr, &dli) != 0 && dli.dli_fname != nullptr) {
        char realBuf[PATH_MAX];
        if (realpath(dli.dli_fname, realBuf) != nullptr) {
            m_geomLibPath = std::string(realBuf);
        } else {
            m_geomLibPath = std::string(dli.dli_fname);
        }
    }
    if (m_geomLibPath.empty() || !endsWithStr(m_geomLibPath, "/libFaserActsGeometryLib.so")) {
        ATH_MSG_ERROR("FAIL-CLOSED DLADDR PROVENANCE AUDIT FAILED: unexpected resolved library path '"
                      << m_geomLibPath << "' (expected suffix '/libFaserActsGeometryLib.so')!");
        return StatusCode::FAILURE;
    }
    bool libReadOk = false;
    const bool hasS233Marker = fileContainsAsciiMarker(m_geomLibPath, "S233_ACTS_IFT_ZSHIFT_MM", libReadOk);
    if (!libReadOk) {
        ATH_MSG_ERROR("FAIL-CLOSED DLADDR PROVENANCE AUDIT FAILED: unable to read resolved library '"
                      << m_geomLibPath << "' to inspect S233 patch marker!");
        return StatusCode::FAILURE;
    }
    const bool pathIsPreload =
        (m_geomLibPath.find("c8b_preload") != std::string::npos) ||
        (m_geomLibPath.find("build_s233_athena") != std::string::npos);
    const bool isStockLib = (!hasS233Marker) && (!pathIsPreload);
    m_isStockGeomLib = isStockLib ? 1u : 0u;

    ATH_MSG_INFO("GeoModel & dladdr Startup Audit: meanSt0DefZ=" << meanSt0DefZ
                 << " mm, dz_geo_measured=" << m_dzGeoMeasuredMm
                 << " mm, meanSt123DefZ=" << meanSt123DefZ
                 << " mm, geom_lib_path=" << m_geomLibPath
                 << ", is_stock_92edaf0d_geom_lib=" << static_cast<int>(m_isStockGeomLib));

    if (isStockLib != m_expectStockGeomLib.value()) {
        ATH_MSG_ERROR("FAIL-CLOSED DLADDR PROVENANCE AUDIT FAILED: is_stock_92edaf0d_geom_lib="
                      << static_cast<int>(m_isStockGeomLib)
                      << " != ExpectStockGeomLib=" << m_expectStockGeomLib.value()
                      << " (resolved lib=" << m_geomLibPath
                      << ", hasS233Marker=" << hasS233Marker << ")!");
        return StatusCode::FAILURE;
    }

    // -----------------------------------------------------------------------
    // 3. Create Output ROOT File (ZSTD-9) & Schema 23401 Trees
    // -----------------------------------------------------------------------
    m_outTFile.reset(TFile::Open(m_outFile.value().c_str(), "RECREATE"));
    if (!m_outTFile || m_outTFile->IsZombie()) {
        ATH_MSG_ERROR("Failed to create output ROOT file: " << m_outFile.value());
        return StatusCode::FAILURE;
    }
    m_outTFile->SetCompressionAlgorithm(ROOT::RCompressionSetting::EAlgorithm::kZSTD);
    m_outTFile->SetCompressionLevel(9);

    TDirectory::TContext dirGuard(m_outTFile.get());

    // Tree 1: s234_run_audit (1 row per job/IOV)
    m_auditTree = new TTree("s234_run_audit", "Stage 234 Fail-Closed Run & Library Provenance Audit (Schema 23401)");
    m_auditTree->Branch("schema_version",            &m_au_schema_version,        "schema_version/i");
    m_auditTree->Branch("config_id",                 &m_au_config_id,             "config_id/s");
    m_auditTree->Branch("config_name",               &m_au_config_name);
    m_auditTree->Branch("run_iov_id",                &m_au_run_iov_id,            "run_iov_id/i");
    m_auditTree->Branch("dz_geo_expected_mm",        &m_au_dz_geo_expected_mm,    "dz_geo_expected_mm/D");
    m_auditTree->Branch("dz_geo_measured_mm",        &m_au_dz_geo_measured_mm,    "dz_geo_measured_mm/D");
    m_auditTree->Branch("geom_lib_path",             &m_au_geom_lib_path);
    m_auditTree->Branch("is_stock_92edaf0d_geom_lib",&m_au_is_stock_geom_lib,     "is_stock_92edaf0d_geom_lib/b");
    m_auditTree->Branch("ift_env_margin_mm",         &m_au_ift_env_margin_mm,     "ift_env_margin_mm/F");
    m_auditTree->Branch("preref_shadow_enabled",     &m_au_preref_shadow_enabled, "preref_shadow_enabled/b");
    m_auditTree->Branch("cond_summary_active",       &m_au_cond_summary_active,   "cond_summary_active/b");
    m_auditTree->Branch("n_dead_ift_wafers",         &m_au_n_dead_ift_wafers,     "n_dead_ift_wafers/s");
    m_auditTree->Branch("n_bad_ift_strips",          &m_au_n_bad_ift_strips,      "n_bad_ift_strips/i");
    m_auditTree->Branch("n_events_dumped",           &m_au_n_events_dumped,       "n_events_dumped/l");
    m_auditTree->Branch("n_3st_extrap_ok",           &m_au_n_3st_extrap_ok,       "n_3st_extrap_ok/l");
    m_auditTree->Branch("n_3st_extrap_fail",         &m_au_n_3st_extrap_fail,     "n_3st_extrap_fail/l");

    // Tree 2: s234_wafer_frames (192 rows per (config_id, run_iov_id), St0..St3)
    m_waferTree = new TTree("s234_wafer_frames", "Stage 234 All-Station 192 Wafer Frames (Schema 23401)");
    m_waferTree->Branch("config_id",        &m_wf_config_id,        "config_id/s");
    m_waferTree->Branch("run_iov_id",       &m_wf_run_iov_id,       "run_iov_id/i");
    m_waferTree->Branch("wafer_hash",       &m_wf_wafer_hash,       "wafer_hash/s");
    m_waferTree->Branch("station",          &m_wf_station,          "station/b");
    m_waferTree->Branch("layer",            &m_wf_layer,            "layer/b");
    m_waferTree->Branch("phi_mod",          &m_wf_phi_mod,          "phi_mod/b");
    m_waferTree->Branch("eta_mod",          &m_wf_eta_mod,          "eta_mod/B");
    m_waferTree->Branch("side",             &m_wf_side,             "side/b");
    m_waferTree->Branch("wafer_id64",       &m_wf_wafer_id64,       "wafer_id64/l");
    m_waferTree->Branch("def_center_f",     m_wf_def_center_f,      "def_center_f[3]/D");
    m_waferTree->Branch("center_f",         m_wf_center_f,          "center_f[3]/D");
    m_waferTree->Branch("u_hat_f",          m_wf_u_hat_f,           "u_hat_f[3]/D");
    m_waferTree->Branch("v_hat_f",          m_wf_v_hat_f,           "v_hat_f[3]/D");
    m_waferTree->Branch("n_hat_f",          m_wf_n_hat_f,           "n_hat_f[3]/D");
    m_waferTree->Branch("half_width_u_mm",  &m_wf_half_width_u_mm,  "half_width_u_mm/F");
    m_waferTree->Branch("half_length_v_mm", &m_wf_half_length_v_mm, "half_length_v_mm/F");
    m_waferTree->Branch("pitch_mm",         &m_wf_pitch_mm,         "pitch_mm/F");
    m_waferTree->Branch("wafer_is_good",    &m_wf_wafer_is_good,    "wafer_is_good/b");

    // Tree 3: s234_events (1 row per event — Schema 23401)
    m_eventTree = new TTree("s234_events", "Stage 234 GeoModel Study Event Tomography (Schema 23401)");
    // Block A
    m_eventTree->Branch("uid64",           &m_ev_uid64,           "uid64/l");
    m_eventTree->Branch("event_id",        &m_ev_event_id,        "event_id/l");
    m_eventTree->Branch("run",             &m_ev_run,             "run/i");
    m_eventTree->Branch("dataset_id",      &m_ev_dataset_id,      "dataset_id/s");
    m_eventTree->Branch("config_id",       &m_ev_config_id,       "config_id/s");
    m_eventTree->Branch("is_mc",           &m_ev_is_mc,           "is_mc/b");
    m_eventTree->Branch("sample_kind",     &m_ev_sample_kind,     "sample_kind/b");
    m_eventTree->Branch("stream_tag",      &m_ev_stream_tag,      "stream_tag/b");
    m_eventTree->Branch("era_id",          &m_ev_era_id,          "era_id/b");
    m_eventTree->Branch("run_iov_id",      &m_ev_run_iov_id,      "run_iov_id/i");
    m_eventTree->Branch("dz_geo_mm",       &m_ev_dz_geo_mm,       "dz_geo_mm/F");
    m_eventTree->Branch("flags_s234",      &m_ev_flags_s234,      "flags_s234/i");
    m_eventTree->Branch("event_weight",    &m_ev_event_weight,    "event_weight/D");
    m_eventTree->Branch("mc_truth_p_gev",  &m_ev_mc_truth_p_gev,  "mc_truth_p_gev/F");
    m_eventTree->Branch("mc_truth_q",      &m_ev_mc_truth_q,      "mc_truth_q/B");
    m_eventTree->Branch("mc_truth_tx",     &m_ev_mc_truth_tx,     "mc_truth_tx/F");
    m_eventTree->Branch("mc_truth_ty",     &m_ev_mc_truth_ty,     "mc_truth_ty/F");
    m_eventTree->Branch("mc_truth_pdg",    &m_ev_mc_truth_pdg,    "mc_truth_pdg/I");
    m_eventTree->Branch("n_cl_st0_total",  &m_ev_n_cl_st0_total,  "n_cl_st0_total/s");
    m_eventTree->Branch("n_cl_st0_pl6",    m_ev_n_cl_st0_pl6,     "n_cl_st0_pl6[6]/s");
    m_eventTree->Branch("n_cl_s123_total", &m_ev_n_cl_s123_total, "n_cl_s123_total/s");

    // Block B — Core & TSOS Diagnostics
    m_eventTree->Branch("trk_coll",                 &m_trk_coll);
    m_eventTree->Branch("trk_rank",                 &m_trk_rank);
    m_eventTree->Branch("trk_charge",               &m_trk_charge);
    m_eventTree->Branch("trk_is_fwd",               &m_trk_is_fwd);
    m_eventTree->Branch("trk_is_refit_fallback",    &m_trk_is_refit_fallback);
    m_eventTree->Branch("trk_n_meas",               &m_trk_n_meas);
    m_eventTree->Branch("trk_n_layers",             &m_trk_n_layers);
    m_eventTree->Branch("trk_hit_set",              &m_trk_hit_set);
    m_eventTree->Branch("trk_st0_plane6_mask",      &m_trk_st0_plane6_mask);
    m_eventTree->Branch("trk_st0_layer3_mask",      &m_trk_st0_layer3_mask);
    m_eventTree->Branch("trk_n_hits_st0",           &m_trk_n_hits_st0);
    m_eventTree->Branch("trk_n_hits_st1",           &m_trk_n_hits_st1);
    m_eventTree->Branch("trk_n_hits_st2",           &m_trk_n_hits_st2);
    m_eventTree->Branch("trk_n_hits_st3",           &m_trk_n_hits_st3);
    m_eventTree->Branch("trk_tsos_holes_st0",       &m_trk_tsos_holes_st0);
    m_eventTree->Branch("trk_tsos_holes_st1",       &m_trk_tsos_holes_st1);
    m_eventTree->Branch("trk_tsos_holes_st2",       &m_trk_tsos_holes_st2);
    m_eventTree->Branch("trk_tsos_holes_st3",       &m_trk_tsos_holes_st3);
    m_eventTree->Branch("trk_tsos_outliers_st0",    &m_trk_tsos_outliers_st0);
    m_eventTree->Branch("trk_tsos_outliers_st1",    &m_trk_tsos_outliers_st1);
    m_eventTree->Branch("trk_tsos_outliers_st2",    &m_trk_tsos_outliers_st2);
    m_eventTree->Branch("trk_tsos_outliers_st3",    &m_trk_tsos_outliers_st3);

    // Block B — Tier-B Pre-Refit Shadow & Post-Refit Strained Measurements
    m_eventTree->Branch("trk_preref_matched",              &m_trk_preref_matched);
    m_eventTree->Branch("trk_preref_st0_n_outliers",       &m_trk_preref_st0_n_outliers);
    m_eventTree->Branch("trk_preref_st123_n_outliers",     &m_trk_preref_st123_n_outliers);
    m_eventTree->Branch("trk_preref_st0_n_holes",          &m_trk_preref_st0_n_holes);
    m_eventTree->Branch("trk_preref_st0_out_plane6_mask",  &m_trk_preref_st0_out_plane6_mask);
    m_eventTree->Branch("trk_preref_st0_max_out_chi2",     &m_trk_preref_st0_max_out_chi2);
    m_eventTree->Branch("trk_st0_n_meas_chi2_gt9",         &m_trk_st0_n_meas_chi2_gt9);
    m_eventTree->Branch("trk_st0_n_meas_chi2_gt16",        &m_trk_st0_n_meas_chi2_gt16);
    m_eventTree->Branch("trk_st0_n_meas_chi2_gt25",        &m_trk_st0_n_meas_chi2_gt25);

    // Block B — Uniform Station-1 Kinematics & Bore Radii
    m_eventTree->Branch("trk_p0",         &m_trk_p0);
    m_eventTree->Branch("trk_px0",        &m_trk_px0);
    m_eventTree->Branch("trk_py0",        &m_trk_py0);
    m_eventTree->Branch("trk_pz0",        &m_trk_pz0);
    m_eventTree->Branch("trk_x0",         &m_trk_x0);
    m_eventTree->Branch("trk_y0",         &m_trk_y0);
    m_eventTree->Branch("trk_z0",         &m_trk_z0);
    m_eventTree->Branch("trk_r_max_s123", &m_trk_r_max_s123);
    m_eventTree->Branch("trk_r_max_all",  &m_trk_r_max_all);
    m_eventTree->Branch("trk_s1_x",       &m_trk_s1_x);
    m_eventTree->Branch("trk_s1_y",       &m_trk_s1_y);
    m_eventTree->Branch("trk_s1_tx",      &m_trk_s1_tx);
    m_eventTree->Branch("trk_s1_ty",      &m_trk_s1_ty);
    m_eventTree->Branch("trk_s1_qop",     &m_trk_s1_qop);
    m_eventTree->Branch("trk_s1_p",       &m_trk_s1_p);
    m_eventTree->Branch("trk_s1_qop_err", &m_trk_s1_qop_err);
    m_eventTree->Branch("trk_cov_pd",     &m_trk_cov_pd);

    // Block B — Decomposed chi2/ndf & Matched 3ST Pairing
    m_eventTree->Branch("trk_chi2",                 &m_trk_chi2);
    m_eventTree->Branch("trk_ndof",                 &m_trk_ndof);
    m_eventTree->Branch("trk_chi2_ndf",             &m_trk_chi2_ndf);
    m_eventTree->Branch("trk_chi2_st0",             &m_trk_chi2_st0);
    m_eventTree->Branch("trk_chi2_st1",             &m_trk_chi2_st1);
    m_eventTree->Branch("trk_chi2_st2",             &m_trk_chi2_st2);
    m_eventTree->Branch("trk_chi2_st3",             &m_trk_chi2_st3);
    m_eventTree->Branch("trk_pair_3st_idx",         &m_trk_pair_3st_idx);
    m_eventTree->Branch("trk_shared_s123",          &m_trk_shared_s123);
    m_eventTree->Branch("trk_delta_chi2_43",        &m_trk_delta_chi2_43);
    m_eventTree->Branch("trk_delta_qop_43",         &m_trk_delta_qop_43);
    m_eventTree->Branch("trk_fwd_bwd_exact_24match",&m_trk_fwd_bwd_exact_24match);

    // Block B — Geometric Live-Wafer Holes, 3-Zone Acceptance, & Road-Cluster Outliers
    m_eventTree->Branch("trk_ift_mid_x",                &m_trk_ift_mid_x);
    m_eventTree->Branch("trk_ift_mid_y",                &m_trk_ift_mid_y);
    m_eventTree->Branch("trk_ift_mid_tx",               &m_trk_ift_mid_tx);
    m_eventTree->Branch("trk_ift_mid_ty",               &m_trk_ift_mid_ty);
    m_eventTree->Branch("trk_ift_mid_r",                &m_trk_ift_mid_r);
    m_eventTree->Branch("trk_ift_zone",                 &m_trk_ift_zone);
    m_eventTree->Branch("trk_ift_exp_wafers",           &m_trk_ift_exp_wafers);
    m_eventTree->Branch("trk_ift_exp_live_wafers",      &m_trk_ift_exp_live_wafers);
    m_eventTree->Branch("trk_ift_exp_live_fid1mm",      &m_trk_ift_exp_live_fid1mm);
    m_eventTree->Branch("trk_ift_exp_plane6_mask",      &m_trk_ift_exp_plane6_mask);
    m_eventTree->Branch("trk_ift_dead_plane6_mask",     &m_trk_ift_dead_plane6_mask);
    m_eventTree->Branch("trk_ift_bondgap_plane6_mask",  &m_trk_ift_bondgap_plane6_mask);
    m_eventTree->Branch("trk_ift_geo_holes",            &m_trk_ift_geo_holes);
    m_eventTree->Branch("trk_ift_geo_holes_with_cl",    &m_trk_ift_geo_holes_with_cl);
    m_eventTree->Branch("trk_ift_unatt_road5mm",        &m_trk_ift_unatt_road5mm);
    m_eventTree->Branch("trk_ift_unatt_road10mm",       &m_trk_ift_unatt_road10mm);
    m_eventTree->Branch("trk_ift_unatt_chi2_lt25",      &m_trk_ift_unatt_chi2_lt25);
    m_eventTree->Branch("trk_ift_unatt_chi2_25_100",    &m_trk_ift_unatt_chi2_25_100);
    m_eventTree->Branch("trk_ift_unatt_chi2_ge100",     &m_trk_ift_unatt_chi2_ge100);

    // Block B — Flat Per-Plane (6 * nTrk) 5-Way Conservation State & Pulls
    m_eventTree->Branch("trk_ift_pl6_state",     &m_trk_ift_pl6_state);
    m_eventTree->Branch("trk_ift_pl6_du_mm",     &m_trk_ift_pl6_du_mm);
    m_eventTree->Branch("trk_ift_pl6_pull",      &m_trk_ift_pl6_pull);
    m_eventTree->Branch("trk_ift_pl6_chi2_road", &m_trk_ift_pl6_chi2_road);
    m_eventTree->Branch("trk_ift_pl6_meas_chi2", &m_trk_ift_pl6_meas_chi2);

    // Block B — MC Track Truth
    m_eventTree->Branch("trk_truth_bc_s123",  &m_trk_truth_bc_s123);
    m_eventTree->Branch("trk_truth_pdg_s123", &m_trk_truth_pdg_s123);
    m_eventTree->Branch("trk_truth_bc_st0",   &m_trk_truth_bc_st0);
    m_eventTree->Branch("trk_truth_pur_s123", &m_trk_truth_pur_s123);
    m_eventTree->Branch("trk_truth_pur_st0",  &m_trk_truth_pur_st0);
    m_eventTree->Branch("trk_truth_p_gev",    &m_trk_truth_p_gev);
    m_eventTree->Branch("trk_truth_q",        &m_trk_truth_q);

    return StatusCode::SUCCESS;
}

void S234GeoModelStudyAlg::clearEventBuffers() {
    m_ev_uid64           = 0ULL;
    m_ev_event_id        = 0ULL;
    m_ev_run             = 0u;
    m_ev_dataset_id      = static_cast<UShort_t>(m_datasetId.value());
    m_ev_config_id       = static_cast<UShort_t>(m_configId.value());
    m_ev_is_mc           = m_isMC.value() ? 1u : 0u;
    m_ev_sample_kind     = static_cast<UChar_t>(m_sampleKind.value());
    m_ev_stream_tag      = static_cast<UChar_t>(m_streamTag.value());
    m_ev_era_id          = static_cast<UChar_t>(m_eraId.value());
    m_ev_run_iov_id      = 0u;
    m_ev_dz_geo_mm       = static_cast<Float_t>(m_dzGeoMeasuredMm);
    m_ev_flags_s234      = 0u;
    m_ev_event_weight    = 1.0;
    m_ev_mc_truth_p_gev  = kNaNF;
    m_ev_mc_truth_q      = 0;
    m_ev_mc_truth_tx     = kNaNF;
    m_ev_mc_truth_ty     = kNaNF;
    m_ev_mc_truth_pdg    = 0;
    m_ev_n_cl_st0_total  = 0u;
    std::fill_n(m_ev_n_cl_st0_pl6, 6, static_cast<UShort_t>(0u));
    m_ev_n_cl_s123_total = 0u;

    m_trk_coll.clear();
    m_trk_rank.clear();
    m_trk_charge.clear();
    m_trk_is_fwd.clear();
    m_trk_is_refit_fallback.clear();
    m_trk_n_meas.clear();
    m_trk_n_layers.clear();
    m_trk_hit_set.clear();
    m_trk_st0_plane6_mask.clear();
    m_trk_st0_layer3_mask.clear();
    m_trk_n_hits_st0.clear();
    m_trk_n_hits_st1.clear();
    m_trk_n_hits_st2.clear();
    m_trk_n_hits_st3.clear();
    m_trk_tsos_holes_st0.clear();
    m_trk_tsos_holes_st1.clear();
    m_trk_tsos_holes_st2.clear();
    m_trk_tsos_holes_st3.clear();
    m_trk_tsos_outliers_st0.clear();
    m_trk_tsos_outliers_st1.clear();
    m_trk_tsos_outliers_st2.clear();
    m_trk_tsos_outliers_st3.clear();

    m_trk_preref_matched.clear();
    m_trk_preref_st0_n_outliers.clear();
    m_trk_preref_st123_n_outliers.clear();
    m_trk_preref_st0_n_holes.clear();
    m_trk_preref_st0_out_plane6_mask.clear();
    m_trk_preref_st0_max_out_chi2.clear();
    m_trk_st0_n_meas_chi2_gt9.clear();
    m_trk_st0_n_meas_chi2_gt16.clear();
    m_trk_st0_n_meas_chi2_gt25.clear();

    m_trk_p0.clear();
    m_trk_px0.clear();
    m_trk_py0.clear();
    m_trk_pz0.clear();
    m_trk_x0.clear();
    m_trk_y0.clear();
    m_trk_z0.clear();
    m_trk_r_max_s123.clear();
    m_trk_r_max_all.clear();
    m_trk_s1_x.clear();
    m_trk_s1_y.clear();
    m_trk_s1_tx.clear();
    m_trk_s1_ty.clear();
    m_trk_s1_qop.clear();
    m_trk_s1_p.clear();
    m_trk_s1_qop_err.clear();
    m_trk_cov_pd.clear();

    m_trk_chi2.clear();
    m_trk_ndof.clear();
    m_trk_chi2_ndf.clear();
    m_trk_chi2_st0.clear();
    m_trk_chi2_st1.clear();
    m_trk_chi2_st2.clear();
    m_trk_chi2_st3.clear();
    m_trk_pair_3st_idx.clear();
    m_trk_shared_s123.clear();
    m_trk_delta_chi2_43.clear();
    m_trk_delta_qop_43.clear();
    m_trk_fwd_bwd_exact_24match.clear();

    m_trk_ift_mid_x.clear();
    m_trk_ift_mid_y.clear();
    m_trk_ift_mid_tx.clear();
    m_trk_ift_mid_ty.clear();
    m_trk_ift_mid_r.clear();
    m_trk_ift_zone.clear();
    m_trk_ift_exp_wafers.clear();
    m_trk_ift_exp_live_wafers.clear();
    m_trk_ift_exp_live_fid1mm.clear();
    m_trk_ift_exp_plane6_mask.clear();
    m_trk_ift_dead_plane6_mask.clear();
    m_trk_ift_bondgap_plane6_mask.clear();
    m_trk_ift_geo_holes.clear();
    m_trk_ift_geo_holes_with_cl.clear();
    m_trk_ift_unatt_road5mm.clear();
    m_trk_ift_unatt_road10mm.clear();
    m_trk_ift_unatt_chi2_lt25.clear();
    m_trk_ift_unatt_chi2_25_100.clear();
    m_trk_ift_unatt_chi2_ge100.clear();

    m_trk_ift_pl6_state.clear();
    m_trk_ift_pl6_du_mm.clear();
    m_trk_ift_pl6_pull.clear();
    m_trk_ift_pl6_chi2_road.clear();
    m_trk_ift_pl6_meas_chi2.clear();

    m_trk_truth_bc_s123.clear();
    m_trk_truth_pdg_s123.clear();
    m_trk_truth_bc_st0.clear();
    m_trk_truth_pur_s123.clear();
    m_trk_truth_pur_st0.clear();
    m_trk_truth_p_gev.clear();
    m_trk_truth_q.clear();
}

StatusCode S234GeoModelStudyAlg::ensureWaferFramesForIov(
    const EventContext& ctx,
    const FaserActsGeometryContext& fgctx,
    const Acts::GeometryContext& gctx,
    uint32_t iovId,
    IovCache*& outCache) {
    auto itCache = m_iovCaches.find(iovId);
    if (itCache != m_iovCaches.end()) {
        if (itCache->second.alignStore != fgctx.alignmentStore) {
            ATH_MSG_ERROR("FaserActsAlignmentStore pointer changed under identical run_iov_id="
                          << iovId << " — pass RunIovId=0 for multi-IOV runs so each IOV has its own key!");
            return StatusCode::FAILURE;
        }
        outCache = &itCache->second;
        return StatusCode::SUCCESS;
    }

    const auto* tgTool = m_extrapolationTool->trackingGeometryTool();
    const auto idMap = tgTool ? tgTool->getIdentifierMap() : nullptr;
    const auto trkGeom = tgTool ? tgTool->trackingGeometry() : nullptr;
    const bool activeRotated = fgctx.geometryRotation;

    IovCache cache{};
    cache.alignStore = fgctx.alignmentStore;

    std::array<double, 6> zSum{0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    std::array<int, 6>    zCnt{0, 0, 0, 0, 0, 0};
    int nDumpedTotal = 0;
    int nDumpedSt0 = 0;
    int nFallback = 0;

    for (auto it = m_sctMgr->getDetectorElementBegin();
         it != m_sctMgr->getDetectorElementEnd(); ++it) {
        const TrackerDD::SiDetectorElement* detEl = *it;
        if (!detEl) continue;
        const Identifier wid = detEl->identify();
        const int st = m_sctId->station(wid);
        if (st < 0 || st > 3) continue;

        const int ly    = m_sctId->layer(wid);
        const int phiM  = m_sctId->phi_module(wid);
        const int etaM  = m_sctId->eta_module(wid);
        const int sd    = m_sctId->side(wid);
        const IdentifierHash whash = m_sctId->wafer_hash(wid);

        const Amg::Vector3D defCtr = detEl->defTransform().translation();

        Acts::Transform3 tfFaser = detEl->transform();
        bool usedActsSurf = false;
        if (idMap && trkGeom) {
            const auto found = idMap->find(wid);
            if (found != idMap->end()) {
                const Acts::Surface* surf = trkGeom->findSurface(found->second);
                if (surf) {
                    const Acts::Transform3 surfTrf = surf->transform(gctx);
                    tfFaser = activeRotated ? (FaserActs::actsToFaserTransform() * surfTrf) : surfTrf;
                    usedActsSurf = true;
                }
            }
        }
        if (!usedActsSurf) {
            ++nFallback;
        }

        const Acts::Vector3 ctr  = tfFaser.translation();
        const Acts::Vector3 uHat = tfFaser.rotation().col(0).normalized();
        const Acts::Vector3 vHat = tfFaser.rotation().col(1).normalized();
        const Acts::Vector3 nHat = tfFaser.rotation().col(2).normalized();
        const double halfW = 0.5 * detEl->width();
        const double halfL = 0.5 * detEl->length();
        const double pitch = detEl->phiPitch();

        bool waferGood = true;
        uint32_t nBadStripsWafer = 0u;
        uint32_t nStripsWafer = 0u;
        if (m_condSummaryActive) {
            waferGood = m_condSummaryTool->isGood(whash, ctx);
            const int stripMax = m_sctId->strip_max(wid);
            for (int s = 0; s <= stripMax; ++s) {
                const Identifier sid = m_sctId->strip_id(wid, s);
                if (!sid.is_valid()) continue;
                ++nStripsWafer;
                if (!m_condSummaryTool->isGood(sid, ctx, InDetConditions::SCT_STRIP)) {
                    ++nBadStripsWafer;
                }
            }
            // Stock 92edaf0d FaserSCT_ConfigurationCondAlg populates bad strips via setBadStripId
            // (not setBadWaferId); mark wafer dead if every strip on the wafer is bad!
            if (nStripsWafer > 0u && nBadStripsWafer == nStripsWafer) {
                waferGood = false;
            }
        }

        m_wf_config_id        = static_cast<UShort_t>(m_configId.value());
        m_wf_run_iov_id       = static_cast<UInt_t>(iovId);
        m_wf_wafer_hash       = static_cast<UShort_t>(static_cast<unsigned int>(whash));
        m_wf_station          = static_cast<UChar_t>(st);
        m_wf_layer            = static_cast<UChar_t>(ly);
        m_wf_phi_mod          = static_cast<UChar_t>(phiM);
        m_wf_eta_mod          = static_cast<Char_t>(etaM);
        m_wf_side             = static_cast<UChar_t>(sd);
        m_wf_wafer_id64       = static_cast<ULong64_t>(wid.get_compact());
        for (int k = 0; k < 3; ++k) {
            m_wf_def_center_f[k] = defCtr(k);
            m_wf_center_f[k]     = ctr(k);
            m_wf_u_hat_f[k]      = uHat(k);
            m_wf_v_hat_f[k]      = vHat(k);
            m_wf_n_hat_f[k]      = nHat(k);
        }
        m_wf_half_width_u_mm  = static_cast<Float_t>(halfW);
        m_wf_half_length_v_mm = static_cast<Float_t>(halfL);
        m_wf_pitch_mm         = static_cast<Float_t>(pitch);
        m_wf_wafer_is_good    = waferGood ? 1u : 0u;

        m_waferTree->Fill();
        ++nDumpedTotal;

        if (st == 0) {
            ++nDumpedSt0;
            const int p6 = 2 * ly + sd;
            if (p6 >= 0 && p6 < 6) {
                zSum[p6] += ctr.z();
                zCnt[p6] += 1;

                IftWaferInfo winfo{};
                winfo.waferHash   = static_cast<uint16_t>(static_cast<unsigned int>(whash));
                winfo.plane6      = static_cast<uint8_t>(p6);
                winfo.waferId     = wid;
                winfo.detEl       = detEl;
                winfo.centerF     = ctr;
                winfo.uHatF       = uHat;
                winfo.vHatF       = vHat;
                winfo.nHatF       = nHat;
                winfo.halfWidthU  = halfW;
                winfo.halfLengthV = halfL;
                winfo.pitchMm     = pitch;
                winfo.isGoodWafer = waferGood;
                cache.iftWafersByPl6[p6].push_back(winfo);
            }
            if (!waferGood) {
                ++cache.nDeadIftWafers;
            }
            cache.nBadIftStrips += nBadStripsWafer;
        }
    }

    if (nFallback > 0) {
        ATH_MSG_WARNING("Wafer-frame dump for run_iov_id=" << iovId
                        << " fell back to DetectorStore transform on " << nFallback << " wafer(s)!");
    }
    if (nDumpedTotal != 192 || nDumpedSt0 != 48) {
        ATH_MSG_ERROR("Expected exactly 192 total wafers (48 St0) for run_iov_id=" << iovId
                      << ", dumped total=" << nDumpedTotal << ", st0=" << nDumpedSt0);
        return StatusCode::FAILURE;
    }

    double zMidSum = 0.0;
    int zMidCnt = 0;
    for (int p6 = 0; p6 < 6; ++p6) {
        if (zCnt[p6] > 0) {
            cache.iftPlaneZMm[p6] = zSum[p6] / static_cast<double>(zCnt[p6]);
            zMidSum += cache.iftPlaneZMm[p6];
            ++zMidCnt;
        }
    }
    cache.iftMidZMm = (zMidCnt > 0) ? (zMidSum / static_cast<double>(zMidCnt)) : (kNominalSt0DefZMm + m_dzGeoMeasuredMm);

    auto ins = m_iovCaches.emplace(iovId, std::move(cache));
    m_iovOrder.push_back(iovId);
    outCache = &ins.first->second;

    ATH_MSG_INFO("Dumped 192 aligned wafer frames for run_iov_id=" << iovId
                 << " (dead_ift_wafers=" << outCache->nDeadIftWafers
                 << ", bad_ift_strips=" << outCache->nBadIftStrips
                 << "); IFT side mean z_F [mm] = ["
                 << outCache->iftPlaneZMm[0] << ", " << outCache->iftPlaneZMm[1] << ", "
                 << outCache->iftPlaneZMm[2] << ", " << outCache->iftPlaneZMm[3] << ", "
                 << outCache->iftPlaneZMm[4] << ", " << outCache->iftPlaneZMm[5] << "]");
    return StatusCode::SUCCESS;
}

bool S234GeoModelStudyAlg::extractBoundAtSt1(
    const Acts::GeometryContext& gctx,
    bool activeRotated,
    bool collRot,
    const Trk::Track* trk,
    std::optional<Acts::BoundTrackParameters>& outBound,
    double& outZMeasFaserMm,
    bool& outWaferCovSpd,
    bool& outFrameViolation) const {
    using namespace Acts::UnitLiterals;

    outBound = std::nullopt;
    outZMeasFaserMm = kNaND;
    outWaferCovSpd = false;
    outFrameViolation = false;

    if (!trk || !trk->trackStateOnSurfaces()) {
        return false;
    }

    const auto* tgTool = m_extrapolationTool->trackingGeometryTool();
    if (!tgTool) return false;
    const auto idMap = tgTool->getIdentifierMap();
    const auto trkGeom = tgTool->trackingGeometry();
    if (!idMap || !trkGeom) return false;

    const Trk::TrackParameters* bestTp = nullptr;
    const Acts::Surface* bestWaferSurf = nullptr;
    Acts::Vector3 bestPosF = Acts::Vector3::Zero();
    Acts::Vector3 bestMomF = Acts::Vector3::Zero();
    double bestZF = std::numeric_limits<double>::max();

    for (const Trk::TrackStateOnSurface* tsos : *trk->trackStateOnSurfaces()) {
        if (!tsos || !tsos->type(Trk::TrackStateOnSurface::Measurement)) continue;
        const Trk::TrackParameters* tp = tsos->trackParameters();
        if (!tp || !tp->covariance()) continue;
        const auto* cot = dynamic_cast<const Tracker::FaserSCT_ClusterOnTrack*>(
            tsos->measurementOnTrack());
        if (!cot) continue;

        const Identifier clId = cot->identify();
        if (m_sctId->station(clId) != 1) continue;

        const Acts::Vector3 posF = FaserActs::fromActiveFrame(tp->position(), collRot);
        const Acts::Vector3 momF = FaserActs::fromActiveFrame(tp->momentum(), collRot);
        if (!posF.allFinite() || !momF.allFinite()) continue;

        const Acts::Surface* waferSurf = nullptr;
        if (collRot) {
            const Identifier waferId = m_sctId->wafer_id(clId);
            const auto found = idMap->find(waferId);
            if (found == idMap->end()) continue;
            waferSurf = trkGeom->findSurface(found->second);
            if (!waferSurf) continue;
        }

        if (posF.z() < bestZF) {
            bestZF = posF.z();
            bestTp = tp;
            bestWaferSurf = waferSurf;
            bestPosF = posF;
            bestMomF = momF;
        }
    }

    if (!bestTp || !bestTp->covariance()) {
        return false;
    }

    const double pMeV = bestMomF.norm();
    const double charge = bestTp->charge();
    if (!(std::isfinite(pMeV) && pMeV > 1.0e-3 && std::isfinite(charge) && charge != 0.0)) {
        return false;
    }
    const Acts::Vector3 dirF = bestMomF / pMeV;

    // Fail-closed physical FASER Station-1 frame assertion (catches double-rotation immediately!)
    if (!(std::abs(dirF.z()) > 0.90 && bestPosF.z() > -50.0 && bestPosF.z() < 150.0)) {
        ATH_MSG_ERROR("FAIL-CLOSED St1 frame assertion failed in extractBoundAtSt1 (possible double-rotation!): "
                      << "posF=(" << bestPosF.x() << "," << bestPosF.y() << "," << bestPosF.z()
                      << ") dirF=(" << dirF.x() << "," << dirF.y() << "," << dirF.z()
                      << ") collRot=" << collRot << " activeRotated=" << activeRotated);
        outFrameViolation = true;
        return false;
    }

    if (!collRot) {
        // 92edaf0d Option A path: persisted Trk::Track is physical FASER; pass activeRotated to ACTS!
        auto curvSurf = FaserActs::makeAthenaCurvilinearPlaneSurface(bestPosF, dirF, activeRotated);
        const Acts::Vector3 dirA = FaserActs::toActiveFrame(dirF, activeRotated);
        Acts::BoundVector bv = Acts::BoundVector::Zero();
        bv[Acts::eBoundLoc0]   = 0.0;
        bv[Acts::eBoundLoc1]   = 0.0;
        bv[Acts::eBoundPhi]    = Acts::VectorHelpers::phi(dirA);
        bv[Acts::eBoundTheta]  = Acts::VectorHelpers::theta(dirA);
        bv[Acts::eBoundQOverP] = charge / (pMeV * Acts::UnitConstants::MeV);
        bv[Acts::eBoundTime]   = 0.0;
        if (!bv.allFinite()) {
            return false;
        }

        Acts::BoundSquareMatrix srcCov = FaserActs::faserCurvilinearToActsBoundCovariance(
            *bestTp->covariance(), dirF, activeRotated);
        if (!srcCov.allFinite()) {
            return false;
        }
        const Mat5 cov5 = 0.5 * (srcCov.topLeftCorner<5, 5>() + srcCov.topLeftCorner<5, 5>().transpose());
        srcCov.topLeftCorner<5, 5>() = cov5;
        outWaferCovSpd = isSpd5x5(cov5);
        if (!outWaferCovSpd) {
            return false;
        }
        outBound.emplace(std::move(curvSurf), bv, srcCov, Acts::ParticleHypothesis::muon());
        outZMeasFaserMm = bestZF;
        return true;
    }

    // Legacy rotated-Trk::Track fallback (only if TrackCollectionRotated explicitly set to 1)
    if (!bestWaferSurf) {
        return false;
    }
    const Acts::Vector3 posActive = bestTp->position();
    const Acts::Vector3 momActive = bestTp->momentum();
    const double momNorm = momActive.norm();
    if (!(std::isfinite(momNorm) && momNorm > 1.0e-3)) {
        return false;
    }
    const Acts::Vector3 dirUnit = momActive / momNorm;
    const double qOverPGeV = charge / (momNorm * 1_MeV);

    auto lpRes = bestWaferSurf->globalToLocal(gctx, posActive, dirUnit, 1.0_mm);
    if (!lpRes.ok()) {
        lpRes = bestWaferSurf->globalToLocal(gctx, posActive, dirUnit, 5.0_mm);
        if (!lpRes.ok()) {
            return false;
        }
    }

    const auto& atlasParam = bestTp->parameters();
    Acts::BoundVector bv = Acts::BoundVector::Zero();
    bv(Acts::eBoundLoc0)   = lpRes.value().x();
    bv(Acts::eBoundLoc1)   = lpRes.value().y();
    bv(Acts::eBoundPhi)    = atlasParam[Trk::phi0];
    bv(Acts::eBoundTheta)  = atlasParam[Trk::theta];
    bv(Acts::eBoundQOverP) = qOverPGeV;
    bv(Acts::eBoundTime)   = 0.0;

    Acts::BoundSquareMatrix srcCov = Acts::BoundSquareMatrix::Identity();
    srcCov.topLeftCorner<5, 5>() = *bestTp->covariance();
    for (int i = 0; i < 5; ++i) srcCov(i, 4) /= 1_MeV;
    for (int i = 0; i < 5; ++i) srcCov(4, i) /= 1_MeV;
    const Mat5 cov5 = 0.5 * (srcCov.topLeftCorner<5, 5>() + srcCov.topLeftCorner<5, 5>().transpose());
    srcCov.topLeftCorner<5, 5>() = cov5;

    outWaferCovSpd = isSpd5x5(cov5);
    if (!outWaferCovSpd) {
        return false;
    }

    outBound.emplace(bestWaferSurf->getSharedPtr(), bv, srcCov, Acts::ParticleHypothesis::muon());
    outZMeasFaserMm = bestZF;
    return true;
}

bool S234GeoModelStudyAlg::propagateSt1ToS1Only(
    const EventContext& ctx,
    const Acts::GeometryContext& gctx,
    bool activeRotated,
    const Acts::BoundTrackParameters& st1Bound,
    double zMeasFaserMm,
    std::optional<Acts::BoundTrackParameters>& outS1Bound,
    double outS1State[5],
    double outS1Cov15[15],
    bool& outS1CovSpd) const {
    outS1Bound = std::nullopt;
    outS1CovSpd = false;
    std::fill_n(outS1State, 5, kNaND);
    std::fill_n(outS1Cov15, 15, kNaND);

    const double zS1 = m_zS1AnchorMm.value();
    auto s1Surf = FaserActs::makeTargetPlaneSurface(zS1, activeRotated);
    const Acts::Direction dirToS1 =
        (zMeasFaserMm < zS1 - 1.0e-4) ? Acts::Direction::Forward : Acts::Direction::Backward;
    auto optS1 = m_extrapolationToolNoMat->propagate(ctx, st1Bound, *s1Surf, dirToS1);
    if (!optS1.has_value() || !optS1->covariance().has_value()) {
        return false;
    }

    Vec5 xS1 = Vec5::Zero();
    Mat5 jS1 = Mat5::Zero();
    if (!actsTargetPlaneToFaserPlanar(*optS1, gctx, activeRotated, xS1, jS1)) {
        return false;
    }
    const Mat5 covS1Bound = optS1->covariance()->topLeftCorner<5, 5>();
    const Mat5 covS1Raw = jS1 * covS1Bound * jS1.transpose();
    const Mat5 covS1Planar = 0.5 * (covS1Raw + covS1Raw.transpose());
    outS1CovSpd = isSpd5x5(covS1Planar);
    if (!outS1CovSpd) {
        return false;
    }

    for (int i = 0; i < 5; ++i) {
        outS1State[i] = xS1(i);
    }
    packSym5ToUpper15(covS1Planar, outS1Cov15);
    outS1Bound.emplace(*optS1);
    return true;
}

bool S234GeoModelStudyAlg::propagateS1ToIftPlanes(
    const EventContext& ctx,
    const Acts::GeometryContext& gctx,
    bool activeRotated,
    const Acts::BoundTrackParameters& s1Bound,
    const IovCache& iovCache,
    IftExtrapBundle& outBundle) const {
    outBundle = IftExtrapBundle{};
    outBundle.midX  = kNaNF;
    outBundle.midY  = kNaNF;
    outBundle.midTx = kNaNF;
    outBundle.midTy = kNaNF;
    outBundle.midR  = kNaNF;

    // Step backward with full material interaction (Trigger + Dipole 0 + Veto + Radiator -> IFT)
    auto pbPlusSurf = FaserActs::makeTargetPlaneSurface(m_zPbPlusMm.value(), activeRotated);
    auto optPbPlus = m_extrapolationTool->propagate(ctx, s1Bound, *pbPlusSurf, Acts::Direction::Backward);
    if (!optPbPlus.has_value() || !optPbPlus->covariance().has_value()) {
        return false;
    }

    auto pbMinusSurf = FaserActs::makeTargetPlaneSurface(m_zPbMinusMm.value(), activeRotated);
    auto optPbMinus = m_extrapolationTool->propagate(ctx, *optPbPlus, *pbMinusSurf, Acts::Direction::Backward);
    if (!optPbMinus.has_value() || !optPbMinus->covariance().has_value()) {
        return false;
    }

    std::array<int, 6> planeOrder = {0, 1, 2, 3, 4, 5};
    std::sort(planeOrder.begin(), planeOrder.end(), [&](int a, int b) {
        return iovCache.iftPlaneZMm[a] > iovCache.iftPlaneZMm[b];  // descending z_F: upstream-going
    });

    Acts::BoundTrackParameters curBound(*optPbMinus);
    double curZ = m_zPbMinusMm.value();
    int nOk = 0;

    for (int p6 : planeOrder) {
        const double targetZ = iovCache.iftPlaneZMm[p6];
        auto iftSurf = FaserActs::makeTargetPlaneSurface(targetZ, activeRotated);
        const Acts::Direction stepDir =
            (targetZ <= curZ) ? Acts::Direction::Backward : Acts::Direction::Forward;
        auto optNext = m_extrapolationTool->propagate(ctx, curBound, *iftSurf, stepDir);
        if (!optNext.has_value() || !optNext->covariance().has_value()) {
            break;
        }
        Vec5 xIft = Vec5::Zero();
        Mat5 jIft = Mat5::Zero();
        if (!actsTargetPlaneToFaserPlanar(*optNext, gctx, activeRotated, xIft, jIft)) {
            break;
        }
        const Mat5 covIft = jIft * optNext->covariance()->topLeftCorner<5, 5>() * jIft.transpose();
        if (!covIft.allFinite()) {
            break;
        }

        IftPlanePred pred{};
        pred.valid = true;
        pred.x     = xIft(0);
        pred.y     = xIft(1);
        pred.z     = targetZ;
        pred.tx    = xIft(2);
        pred.ty    = xIft(3);
        pred.qop   = xIft(4);
        pred.covXX = std::max(0.0, covIft(0, 0));
        pred.covXY = 0.5 * (covIft(0, 1) + covIft(1, 0));
        pred.covYY = std::max(0.0, covIft(1, 1));
        outBundle.pl[p6] = pred;
        ++nOk;

        curBound = *optNext;
        curZ = targetZ;
    }

    if (nOk == 0) {
        return false;
    }
    outBundle.anyValid = true;

    // Evaluate mid-IFT state at iovCache.iftMidZMm (exact average of Pl2/Pl3 if both valid,
    // else linear transport from the valid plane closest to iftMidZMm).
    const double zMid = iovCache.iftMidZMm;
    if (outBundle.pl[2].valid && outBundle.pl[3].valid) {
        const double dz2 = zMid - outBundle.pl[2].z;
        const double dz3 = zMid - outBundle.pl[3].z;
        const double x2 = outBundle.pl[2].x + outBundle.pl[2].tx * dz2;
        const double y2 = outBundle.pl[2].y + outBundle.pl[2].ty * dz2;
        const double x3 = outBundle.pl[3].x + outBundle.pl[3].tx * dz3;
        const double y3 = outBundle.pl[3].y + outBundle.pl[3].ty * dz3;
        const double mx = 0.5 * (x2 + x3);
        const double my = 0.5 * (y2 + y3);
        const double mtx = 0.5 * (outBundle.pl[2].tx + outBundle.pl[3].tx);
        const double mty = 0.5 * (outBundle.pl[2].ty + outBundle.pl[3].ty);
        outBundle.midValid = true;
        outBundle.midX  = static_cast<float>(mx);
        outBundle.midY  = static_cast<float>(my);
        outBundle.midTx = static_cast<float>(mtx);
        outBundle.midTy = static_cast<float>(mty);
        outBundle.midR  = static_cast<float>(std::hypot(mx, my));
    } else {
        int bestP = -1;
        double bestAbsDz = std::numeric_limits<double>::max();
        for (int p6 = 0; p6 < 6; ++p6) {
            if (!outBundle.pl[p6].valid) continue;
            const double adz = std::abs(zMid - outBundle.pl[p6].z);
            if (adz < bestAbsDz) {
                bestAbsDz = adz;
                bestP = p6;
            }
        }
        if (bestP >= 0) {
            const auto& pr = outBundle.pl[bestP];
            const double dz = zMid - pr.z;
            const double mx = pr.x + pr.tx * dz;
            const double my = pr.y + pr.ty * dz;
            outBundle.midValid = true;
            outBundle.midX  = static_cast<float>(mx);
            outBundle.midY  = static_cast<float>(my);
            outBundle.midTx = static_cast<float>(pr.tx);
            outBundle.midTy = static_cast<float>(pr.ty);
            outBundle.midR  = static_cast<float>(std::hypot(mx, my));
        }
    }
    return (nOk == 6);
}

void S234GeoModelStudyAlg::extractPreRefitSummaries(
    const std::string& sgKey,
    bool collRot,
    std::vector<PreRefitSummary>& outSummaries) const {
    outSummaries.clear();
    if (sgKey.empty() || !evtStore()->contains<TrackCollection>(sgKey)) {
        return;
    }
    const TrackCollection* tc = nullptr;
    if (evtStore()->retrieve(tc, sgKey).isFailure() || !tc || tc->empty()) {
        return;
    }
    outSummaries.reserve(tc->size());

    for (const Trk::Track* trk : *tc) {
        if (!trk || !trk->trackStateOnSurfaces()) continue;

        PreRefitSummary s{};
        s.st0MaxOutChi2 = kNaNF;
        unsigned int nOutSt0 = 0u;
        unsigned int nOutSt123 = 0u;
        unsigned int nHoleSt0 = 0u;

        for (const Trk::TrackStateOnSurface* tsos : *trk->trackStateOnSurfaces()) {
            if (!tsos) continue;
            const bool isMeas    = tsos->type(Trk::TrackStateOnSurface::Measurement);
            const bool isOutlier = tsos->type(Trk::TrackStateOnSurface::Outlier);
            const bool isHole    = tsos->type(Trk::TrackStateOnSurface::Hole);

            // Ignore synthetic CreateTrkTrackTool target-surface fallback Hole (chi2=-99)
            if (isHole && !isOutlier && !tsos->measurementOnTrack() &&
                tsos->fitQualityOnSurface().chiSquared() < -50.0) {
                continue;
            }

            int st = -1;
            int p6 = -1;
            const auto* cot = dynamic_cast<const Tracker::FaserSCT_ClusterOnTrack*>(
                tsos->measurementOnTrack());
            if (cot) {
                const Identifier cid = cot->identify();
                st = m_sctId->station(cid);
                const int ly = m_sctId->layer(cid);
                const int sd = m_sctId->side(cid);
                if (st == 0 && ly >= 0 && ly <= 2 && sd >= 0 && sd <= 1) {
                    p6 = 2 * ly + sd;
                }
                if (isMeas && st >= 0 && st <= 3) {
                    const uint64_t compact = static_cast<uint64_t>(cid.get_compact());
                    if (st == 0) s.st0Ids.push_back(compact);
                    else         s.s123Ids.push_back(compact);
                }
            } else if (tsos->trackParameters()) {
                const Acts::Vector3 pF = FaserActs::fromActiveFrame(
                    tsos->trackParameters()->position(), collRot);
                st = zFaserToStation(pF.z());
            } else if (tsos->measurementOnTrack()) {
                const Acts::Vector3 sF = tsos->measurementOnTrack()->associatedSurface().center();
                st = zFaserToStation(sF.z());
            }

            if (isOutlier) {
                if (st == 0) {
                    ++nOutSt0;
                    if (p6 >= 0 && p6 < 6) {
                        s.st0OutPlane6Mask |= static_cast<uint8_t>(1u << p6);
                    }
                    const float c2 = static_cast<float>(tsos->fitQualityOnSurface().chiSquared());
                    if (std::isfinite(c2) && (!std::isfinite(s.st0MaxOutChi2) || c2 > s.st0MaxOutChi2)) {
                        s.st0MaxOutChi2 = c2;
                    }
                } else if (st >= 1 && st <= 3) {
                    ++nOutSt123;
                }
            } else if (isHole) {
                if (st == 0) {
                    ++nHoleSt0;
                }
            }
        }

        if (s.s123Ids.empty()) continue;
        std::sort(s.s123Ids.begin(), s.s123Ids.end());
        s.s123Ids.erase(std::unique(s.s123Ids.begin(), s.s123Ids.end()), s.s123Ids.end());
        std::sort(s.st0Ids.begin(), s.st0Ids.end());
        s.st0Ids.erase(std::unique(s.st0Ids.begin(), s.st0Ids.end()), s.st0Ids.end());

        s.st0NOutliers   = static_cast<uint8_t>(std::min<unsigned int>(nOutSt0, 255u));
        s.st123NOutliers = static_cast<uint8_t>(std::min<unsigned int>(nOutSt123, 255u));
        s.st0NHoles      = static_cast<uint8_t>(std::min<unsigned int>(nHoleSt0, 255u));
        outSummaries.push_back(std::move(s));
    }
}

void S234GeoModelStudyAlg::computeTrackTruthSplit(
    const Trk::Track* trk,
    const TrackerSimDataCollection* sdoMap,
    const std::unordered_map<int32_t, TruthParticleInfo>& truthMap,
    int32_t& outBcS123, int32_t& outPdgS123, float& outPurS123,
    int32_t& outBcSt0,  float& outPurSt0,
    float& outTruthPGeV, int8_t& outTruthQ) const {
    outBcS123 = 0; outPdgS123 = 0; outPurS123 = 0.0f;
    outBcSt0  = 0; outPurSt0  = 0.0f;
    outTruthPGeV = kNaNF;
    outTruthQ = 0;

    if (!trk || !trk->measurementsOnTrack() || !sdoMap) {
        return;
    }

    std::unordered_map<int32_t, int> cntS123;
    std::unordered_map<int32_t, int> cntSt0;
    int nClS123 = 0;
    int nClSt0 = 0;

    for (const Trk::MeasurementBase* meas : *trk->measurementsOnTrack()) {
        const auto* cot = dynamic_cast<const Tracker::FaserSCT_ClusterOnTrack*>(meas);
        if (!cot || !cot->prepRawData()) continue;
        const int st = m_sctId->station(cot->identify());
        if (st < 0 || st > 3) continue;

        if (st == 0) ++nClSt0;
        else         ++nClS123;

        std::vector<int32_t> seenBarcodes;
        for (const Identifier& rdoId : cot->prepRawData()->rdoList()) {
            const auto it = sdoMap->find(rdoId);
            if (it == sdoMap->end()) continue;
            for (const TrackerSimData::Deposit& dep : it->second.getdeposits()) {
                const int32_t bc = static_cast<int32_t>(dep.first.barcode());
                if (bc == 0) continue;
                if (std::find(seenBarcodes.begin(), seenBarcodes.end(), bc) == seenBarcodes.end()) {
                    seenBarcodes.push_back(bc);
                    if (st == 0) cntSt0[bc]  += 1;
                    else         cntS123[bc] += 1;
                }
            }
        }
    }

    auto resolveDominant = [&](const std::unordered_map<int32_t, int>& cnts, int nCl,
                               int32_t& bcOut, float& purOut) {
        if (cnts.empty() || nCl <= 0) return;
        int32_t bestBc = 0;
        int bestCnt = -1;
        for (const auto& kv : cnts) {
            if (kv.second > bestCnt || (kv.second == bestCnt && kv.first < bestBc)) {
                bestCnt = kv.second;
                bestBc = kv.first;
            }
        }
        bcOut = bestBc;
        purOut = static_cast<float>(bestCnt) / static_cast<float>(nCl);
    };

    resolveDominant(cntS123, nClS123, outBcS123, outPurS123);
    resolveDominant(cntSt0,  nClSt0,  outBcSt0,  outPurSt0);

    if (outBcS123 != 0) {
        const auto tit = truthMap.find(outBcS123);
        if (tit != truthMap.end()) {
            outPdgS123   = tit->second.pdgId;
            outTruthPGeV = tit->second.pGeV;
            outTruthQ    = tit->second.charge;
        }
    }
}

StatusCode S234GeoModelStudyAlg::execute() {
    const EventContext& ctx = Gaudi::Hive::currentContext();

    SG::ReadHandle<xAOD::EventInfo> eiHandle(m_eventInfoKey, ctx);
    if (!eiHandle.isValid()) {
        ATH_MSG_ERROR("Failed to retrieve EventInfo");
        return StatusCode::FAILURE;
    }

    const auto* tgTool = m_extrapolationTool->trackingGeometryTool();
    if (!tgTool) {
        ATH_MSG_ERROR("Null IFaserActsTrackingGeometryTool from ExtrapolationTool");
        return StatusCode::FAILURE;
    }
    const FaserActsGeometryContext& fgctx = tgTool->getGeometryContext(ctx);
    const Acts::GeometryContext gctx = fgctx.context();
    if (m_rotated.value() != fgctx.geometryRotation) {
        ATH_MSG_ERROR("GeometryRotation mismatch: S234GeoModelStudyAlg.GeometryRotation="
                      << m_rotated.value() << " != FaserActsGeometryContext.geometryRotation="
                      << fgctx.geometryRotation);
        return StatusCode::FAILURE;
    }
    const bool activeRotated = fgctx.geometryRotation;

    const uint32_t runNum = static_cast<uint32_t>(eiHandle->runNumber());
    const uint64_t evNum  = static_cast<uint64_t>(eiHandle->eventNumber());
    const uint32_t iovId  = (m_runIovId.value() > 0u) ? m_runIovId.value() : runNum;

    IovCache* iovCache = nullptr;
    ATH_CHECK(ensureWaferFramesForIov(ctx, fgctx, gctx, iovId, iovCache));

    clearEventBuffers();
    m_ev_run        = static_cast<UInt_t>(runNum);
    m_ev_event_id   = static_cast<ULong64_t>(evNum);
    m_ev_uid64      = (static_cast<ULong64_t>(runNum) << 32) | (static_cast<ULong64_t>(evNum) & 0xFFFFFFFFULL);
    m_ev_run_iov_id = static_cast<UInt_t>(iovId);

    uint32_t evFlags = 0u;
    if (m_isMC.value())                               evFlags |= kFlagIsMC;
    if (m_enablePreRefitShadow.value())               evFlags |= kFlagHasPreRefShadow;
    if (std::abs(m_dzGeoMeasuredMm) > kGeoDefZTolMm)  evFlags |= kFlagDirectGeoModel;
    if (m_isStockGeomLib == 0u)                       evFlags |= kFlagIsC8bPreload;
    if (m_isCleanAlignmentRaw.value())                evFlags |= kFlagIsCleanAlignRaw;

    // -----------------------------------------------------------------------
    // 1. Optional MC Truth Table & Event-Level Primary MC Kinematics
    // -----------------------------------------------------------------------
    const TrackerSimDataCollection* sdoMap = nullptr;
    std::unordered_map<int32_t, TruthParticleInfo> truthMap;
    if (m_isMC.value()) {
        SG::ReadHandle<TrackerSimDataCollection> sdoHandle(m_sdoKey, ctx);
        if (sdoHandle.isValid()) {
            sdoMap = sdoHandle.cptr();
        }
        SG::ReadHandle<xAOD::TruthParticleContainer> truthHandle(m_truthKey, ctx);
        if (truthHandle.isValid()) {
            truthMap.reserve(truthHandle->size());
            double bestMuP = -1.0;
            double bestAnyP = -1.0;
            const xAOD::TruthParticle* bestMuTp = nullptr;
            const xAOD::TruthParticle* bestAnyTp = nullptr;

            for (const xAOD::TruthParticle* tp : *truthHandle) {
                if (!tp) continue;
                const double tpx = static_cast<double>(tp->px());
                const double tpy = static_cast<double>(tp->py());
                const double tpz = static_cast<double>(tp->pz());
                const double pGeV = std::sqrt(tpx * tpx + tpy * tpy + tpz * tpz) * 1.0e-3;
                const int32_t pdg = static_cast<int32_t>(tp->pdgId());
                const int8_t qInt = static_cast<int8_t>(std::lround(tp->charge()));

                truthMap[static_cast<int32_t>(tp->barcode())] = TruthParticleInfo{
                    pdg, static_cast<float>(pGeV), qInt};

                if (tp->status() == 1 && tpz > 0.0 && std::isfinite(pGeV)) {
                    if (std::abs(pdg) == 13 && pGeV > bestMuP) {
                        bestMuP = pGeV;
                        bestMuTp = tp;
                    }
                    if (qInt != 0 && pGeV > bestAnyP) {
                        bestAnyP = pGeV;
                        bestAnyTp = tp;
                    }
                }
            }
            const xAOD::TruthParticle* leadTp = bestMuTp ? bestMuTp : bestAnyTp;
            if (leadTp && leadTp->pz() > 0.0) {
                const double tpx = static_cast<double>(leadTp->px());
                const double tpy = static_cast<double>(leadTp->py());
                const double tpz = static_cast<double>(leadTp->pz());
                m_ev_mc_truth_p_gev = static_cast<Float_t>(std::sqrt(tpx * tpx + tpy * tpy + tpz * tpz) * 1.0e-3);
                m_ev_mc_truth_q     = static_cast<Char_t>(std::lround(leadTp->charge()));
                m_ev_mc_truth_tx    = static_cast<Float_t>(tpx / tpz);
                m_ev_mc_truth_ty    = static_cast<Float_t>(tpy / tpz);
                m_ev_mc_truth_pdg   = static_cast<Int_t>(leadTp->pdgId());
            }
        }
    }

    // -----------------------------------------------------------------------
    // 2. Load Station-0 & Station-1..3 Clusters from SCT_ClusterContainer
    // -----------------------------------------------------------------------
    std::array<std::vector<St0ClusterInfo>, 6> st0ClByPl6;
    std::unordered_map<uint64_t, St0ClusterInfo> st0ClByCompactId;
    unsigned int nClSt0Total = 0u;
    unsigned int nClS123Total = 0u;
    std::array<unsigned int, 6> nClSt0Pl6{0u, 0u, 0u, 0u, 0u, 0u};

    SG::ReadHandle<Tracker::FaserSCT_ClusterContainer> clCont(m_clusterKey, ctx);
    if (clCont.isValid()) {
        for (const Tracker::FaserSCT_ClusterCollection* coll : *clCont) {
            if (!coll) continue;
            const int st = m_sctId->station(coll->identify());
            if (st >= 1 && st <= 3) {
                nClS123Total += static_cast<unsigned int>(coll->size());
                continue;
            }
            if (st != 0) continue;

            for (const Tracker::FaserSCT_Cluster* cl : *coll) {
                if (!cl) continue;
                const Identifier cid = cl->identify();
                const int ly = m_sctId->layer(cid);
                const int sd = m_sctId->side(cid);
                if (ly < 0 || ly > 2 || sd < 0 || sd > 1) continue;
                const int p6 = 2 * ly + sd;
                const Identifier wid = m_sctId->wafer_id(cid);
                const IdentifierHash whash = m_sctId->wafer_hash(wid);

                double sigU = kDefaultSigmaUMm;
                const auto& lcov = cl->localCovariance();
                if (lcov.rows() >= 1 && lcov.cols() >= 1 &&
                    std::isfinite(lcov(0, 0)) && lcov(0, 0) > 1.0e-8) {
                    sigU = std::sqrt(lcov(0, 0));
                }

                St0ClusterInfo info{};
                info.compactId = static_cast<uint64_t>(cid.get_compact());
                info.waferHash = static_cast<uint16_t>(static_cast<unsigned int>(whash));
                info.plane6    = static_cast<uint8_t>(p6);
                info.uLocMm    = cl->localPosition().x();
                info.sigmaUMm  = sigU;
                info.posG      = cl->globalPosition();

                st0ClByPl6[p6].push_back(info);
                st0ClByCompactId.emplace(info.compactId, info);
                ++nClSt0Pl6[p6];
                ++nClSt0Total;
            }
        }
    }
    m_ev_n_cl_st0_total  = static_cast<UShort_t>(std::min<unsigned int>(nClSt0Total, 65535u));
    m_ev_n_cl_s123_total = static_cast<UShort_t>(std::min<unsigned int>(nClS123Total, 65535u));
    for (int p6 = 0; p6 < 6; ++p6) {
        m_ev_n_cl_st0_pl6[p6] = static_cast<UShort_t>(std::min<unsigned int>(nClSt0Pl6[p6], 65535u));
    }

    // -----------------------------------------------------------------------
    // 3. Load Shadow Pre-Refit CKF_PreRefit_{Fwd,Bwd} Summaries (Tier-B)
    // -----------------------------------------------------------------------
    const auto& rotFlags = m_trackCollRotated.value();
    std::vector<PreRefitSummary> preRefitFwd;
    std::vector<PreRefitSummary> preRefitBwd;
    if (m_enablePreRefitShadow.value()) {
        const bool preFwdRot = (1u < rotFlags.size()) ? (rotFlags[1] != 0 && activeRotated) : false;
        const bool preBwdRot = (2u < rotFlags.size()) ? (rotFlags[2] != 0 && activeRotated) : false;
        extractPreRefitSummaries(m_preRefitFwdKey.value(), preFwdRot, preRefitFwd);
        extractPreRefitSummaries(m_preRefitBwdKey.value(), preBwdRot, preRefitBwd);
    }

    auto matchPreRefit = [&](const std::vector<PreRefitSummary>& pool,
                             const std::vector<uint64_t>& s123Ids,
                             const std::vector<uint64_t>& st0Ids) -> const PreRefitSummary* {
        const PreRefitSummary* best = nullptr;
        int bestExact = -1;
        int bestSharedTot = -1;
        int bestDiffMeas = std::numeric_limits<int>::max();
        const int targetMeas = static_cast<int>(s123Ids.size() + st0Ids.size());
        for (const auto& s : pool) {
            const uint8_t sh123 = countSortedIntersection(s123Ids, s.s123Ids);
            if (sh123 < 6u) continue;
            const uint8_t sh0 = countSortedIntersection(st0Ids, s.st0Ids);
            const int exact = (s.s123Ids == s123Ids && s.st0Ids == st0Ids) ? 1 : 0;
            const int sharedTot = static_cast<int>(sh123) + static_cast<int>(sh0);
            const int diffMeas = std::abs(static_cast<int>(s.s123Ids.size() + s.st0Ids.size()) - targetMeas);
            if (exact > bestExact ||
                (exact == bestExact && sharedTot > bestSharedTot) ||
                (exact == bestExact && sharedTot == bestSharedTot && diffMeas < bestDiffMeas)) {
                best = &s;
                bestExact = exact;
                bestSharedTot = sharedTot;
                bestDiffMeas = diffMeas;
            }
        }
        return best;
    };

    // -----------------------------------------------------------------------
    // 4. Collect Long S1&S2&S3 Track Candidates Across All 4+1 Collections
    // -----------------------------------------------------------------------
    struct TrackCandidate {
        const Trk::Track* trk{nullptr};
        uint8_t  collId{0u};
        bool     collRot{false};
        double   pz0{0.0}, p0{0.0}, px0{0.0}, py0{0.0};
        double   x0{0.0}, y0{0.0}, z0{0.0};
        float    chi2{kNaNF}, ndof{kNaNF}, chi2Ndf{kNaNF};
        std::array<float, 4> chi2St{0.0f, 0.0f, 0.0f, 0.0f};
        float    rMaxS123{kNaNF}, rMaxAll{kNaNF};
        int8_t   charge{0};
        int8_t   isFwd{-1};
        uint8_t  isRefitFallback{0u};
        uint16_t nMeas{0u};
        uint8_t  nLayers{0u};
        uint32_t hitSet{0u};
        uint8_t  st0Plane6Mask{0u};
        uint8_t  st0Layer3Mask{0u};
        std::array<uint8_t, 4> nHitsSt{0u, 0u, 0u, 0u};
        std::array<uint8_t, 4> tsosHolesSt{0u, 0u, 0u, 0u};
        std::array<uint8_t, 4> tsosOutliersSt{0u, 0u, 0u, 0u};
        uint8_t  st0NMeasChi2Gt9{0u};
        uint8_t  st0NMeasChi2Gt16{0u};
        uint8_t  st0NMeasChi2Gt25{0u};
        std::array<bool, 6>     attHasPl6{false, false, false, false, false, false};
        std::array<float, 6>    attMeasChi2Pl6{kNaNF, kNaNF, kNaNF, kNaNF, kNaNF, kNaNF};
        std::array<uint64_t, 6> attCompactIdPl6{0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL};
        std::vector<uint64_t>   s123Ids;
        std::vector<uint64_t>   st0Ids;
    };

    const auto& keys = m_trackKeys.value();
    const int maxTrk = std::max(1, m_maxTracksPerColl.value());

    std::array<std::vector<TrackCandidate>, 5> candsByColl;

    for (size_t collId = 0u; collId < keys.size() && collId < 5u; ++collId) {
        const std::string& sgKey = keys[collId];
        if (sgKey.empty() || !evtStore()->contains<TrackCollection>(sgKey)) {
            continue;
        }
        const TrackCollection* tc = nullptr;
        if (evtStore()->retrieve(tc, sgKey).isFailure() || !tc || tc->empty()) {
            continue;
        }

        // Strict Option A separation: collRot defaults to false for all 92edaf0d TrackCollections!
        const bool collRot = (collId < rotFlags.size()) ? (rotFlags[collId] != 0 && activeRotated) : false;
        const bool isMergeColl = (collId == 0u || collId == 3u);

        auto& cands = candsByColl[collId];
        cands.reserve(tc->size());

        for (const Trk::Track* trk : *tc) {
            if (!trk || !trk->trackParameters() || trk->trackParameters()->empty()) {
                continue;
            }

            TrackCandidate c{};
            c.trk = trk;
            c.collId = static_cast<uint8_t>(collId);
            c.collRot = collRot;

            std::array<bool, 4> stSeen{false, false, false, false};
            std::array<bool, 12> layerSeen{};
            std::array<unsigned int, 4> nHitsStU{0u, 0u, 0u, 0u};
            std::array<unsigned int, 4> nHolesStU{0u, 0u, 0u, 0u};
            std::array<unsigned int, 4> nOutStU{0u, 0u, 0u, 0u};
            unsigned int nMeasTot = 0u;
            unsigned int nGt9 = 0u, nGt16 = 0u, nGt25 = 0u;

            c.s123Ids.reserve(18u);
            c.st0Ids.reserve(6u);

            if (trk->trackStateOnSurfaces()) {
                for (const Trk::TrackStateOnSurface* tsos : *trk->trackStateOnSurfaces()) {
                    if (!tsos) continue;
                    const bool isMeas    = tsos->type(Trk::TrackStateOnSurface::Measurement);
                    const bool isOutlier = tsos->type(Trk::TrackStateOnSurface::Outlier);
                    const bool isHole    = tsos->type(Trk::TrackStateOnSurface::Hole);

                    // Sentinel check: CreateTrkTrackTool synthetic target-surface Hole (chi2=-99, ndof=0)
                    if (isHole && !isOutlier && !tsos->measurementOnTrack() &&
                        tsos->fitQualityOnSurface().chiSquared() < -50.0) {
                        c.isRefitFallback = 1u;
                        continue;
                    }

                    const auto* cot = dynamic_cast<const Tracker::FaserSCT_ClusterOnTrack*>(
                        tsos->measurementOnTrack());

                    if (isMeas && cot) {
                        ++nMeasTot;
                        const Identifier cid = cot->identify();
                        const int st = m_sctId->station(cid);
                        const int ly = m_sctId->layer(cid);
                        const int sd = m_sctId->side(cid);
                        if (st >= 0 && st <= 3 && ly >= 0 && ly <= 2 && sd >= 0 && sd <= 1) {
                            stSeen[st] = true;
                            layerSeen[st * 3 + ly] = true;
                            ++nHitsStU[st];
                            c.hitSet |= (1u << (23 - (st * 6 + ly * 2 + sd)));
                            const uint64_t compact = static_cast<uint64_t>(cid.get_compact());
                            const double tsosChi2 = tsos->fitQualityOnSurface().chiSquared();
                            const bool validChi2 = std::isfinite(tsosChi2) && tsosChi2 >= 0.0;
                            if (validChi2) {
                                c.chi2St[st] += static_cast<float>(tsosChi2);
                            }
                            if (st == 0) {
                                c.st0Ids.push_back(compact);
                                const int p6 = 2 * ly + sd;
                                c.st0Plane6Mask |= static_cast<uint8_t>(1u << p6);
                                c.st0Layer3Mask |= static_cast<uint8_t>(1u << ly);
                                if (validChi2) {
                                    if (tsosChi2 >= 9.0)  ++nGt9;
                                    if (tsosChi2 >= 16.0) ++nGt16;
                                    if (tsosChi2 >= 25.0) ++nGt25;
                                }
                                if (!c.attHasPl6[p6] ||
                                    (validChi2 && (!std::isfinite(c.attMeasChi2Pl6[p6]) || tsosChi2 < c.attMeasChi2Pl6[p6]))) {
                                    c.attHasPl6[p6]       = true;
                                    c.attMeasChi2Pl6[p6]  = validChi2 ? static_cast<float>(tsosChi2) : kNaNF;
                                    c.attCompactIdPl6[p6] = compact;
                                }
                            } else {
                                c.s123Ids.push_back(compact);
                            }
                        }
                    } else if (isOutlier || isHole) {
                        int st = -1;
                        if (cot) {
                            st = m_sctId->station(cot->identify());
                        } else if (tsos->trackParameters()) {
                            const Acts::Vector3 pF = FaserActs::fromActiveFrame(
                                tsos->trackParameters()->position(), collRot);
                            st = zFaserToStation(pF.z());
                        } else if (tsos->measurementOnTrack()) {
                            const Acts::Vector3 sF = tsos->measurementOnTrack()->associatedSurface().center();
                            st = zFaserToStation(sF.z());
                        }
                        if (st >= 0 && st <= 3) {
                            if (isOutlier) ++nOutStU[st];
                            if (isHole)    ++nHolesStU[st];
                        }
                    }
                }
            }

            if (!(stSeen[1] && stSeen[2] && stSeen[3])) {
                continue;
            }

            std::sort(c.s123Ids.begin(), c.s123Ids.end());
            c.s123Ids.erase(std::unique(c.s123Ids.begin(), c.s123Ids.end()), c.s123Ids.end());
            std::sort(c.st0Ids.begin(), c.st0Ids.end());
            c.st0Ids.erase(std::unique(c.st0Ids.begin(), c.st0Ids.end()), c.st0Ids.end());

            double rMaxAll = -1.0;
            double rMaxS123 = -1.0;
            for (const Trk::TrackParameters* tp : *trk->trackParameters()) {
                if (!tp) continue;
                const Acts::Vector3 pF = FaserActs::fromActiveFrame(tp->position(), collRot);
                if (!pF.allFinite()) continue;
                const double r = std::hypot(pF.x(), pF.y());
                if (r > rMaxAll) rMaxAll = r;
                if (pF.z() >= kIftZCutMm && r > rMaxS123) rMaxS123 = r;
            }

            const Trk::TrackParameters* tpUp = trk->trackParameters()->front();
            if (!tpUp) continue;
            const Acts::Vector3 pos0F = FaserActs::fromActiveFrame(tpUp->position(), collRot);
            const Acts::Vector3 mom0F = FaserActs::fromActiveFrame(tpUp->momentum() * 1.0e-3, collRot);
            if (!std::isfinite(mom0F.z())) continue;

            c.px0 = mom0F.x();
            c.py0 = mom0F.y();
            c.pz0 = mom0F.z();
            c.p0  = mom0F.norm();
            c.x0  = pos0F.x();
            c.y0  = pos0F.y();
            c.z0  = pos0F.z();
            c.rMaxS123 = (rMaxS123 >= 0.0) ? static_cast<float>(rMaxS123) : kNaNF;
            c.rMaxAll  = (rMaxAll  >= 0.0) ? static_cast<float>(rMaxAll)  : kNaNF;
            c.charge   = static_cast<int8_t>(std::lround(tpUp->charge()));
            c.nMeas    = static_cast<uint16_t>(std::min<unsigned int>(nMeasTot, 65535u));
            c.nLayers  = static_cast<uint8_t>(std::count(layerSeen.begin(), layerSeen.end(), true));
            for (int st = 0; st < 4; ++st) {
                c.nHitsSt[st]        = static_cast<uint8_t>(std::min<unsigned int>(nHitsStU[st], 255u));
                c.tsosHolesSt[st]    = static_cast<uint8_t>(std::min<unsigned int>(nHolesStU[st], 255u));
                c.tsosOutliersSt[st] = static_cast<uint8_t>(std::min<unsigned int>(nOutStU[st], 255u));
            }
            c.st0NMeasChi2Gt9  = static_cast<uint8_t>(std::min<unsigned int>(nGt9, 255u));
            c.st0NMeasChi2Gt16 = static_cast<uint8_t>(std::min<unsigned int>(nGt16, 255u));
            c.st0NMeasChi2Gt25 = static_cast<uint8_t>(std::min<unsigned int>(nGt25, 255u));

            if (trk->fitQuality()) {
                c.chi2 = static_cast<float>(trk->fitQuality()->chiSquared());
                c.ndof = static_cast<float>(trk->fitQuality()->numberDoF());
                if (std::isfinite(c.chi2) && std::isfinite(c.ndof) && c.ndof > 0.0f) {
                    c.chi2Ndf = c.chi2 / c.ndof;
                }
            }

            if (isMergeColl) {
                const auto fitter = trk->info().trackFitter();
                if (fitter == Trk::TrackInfo::KalmanFitter) c.isFwd = 1;
                else if (fitter == Trk::TrackInfo::Unknown) c.isFwd = 0;
                else                                        c.isFwd = -1;
            } else if (collId == 1u) {
                c.isFwd = 1;
            } else if (collId == 2u) {
                c.isFwd = 0;
            } else {
                c.isFwd = (sgKey.find("Backward") != std::string::npos) ? 0 : 1;
            }

            cands.push_back(std::move(c));
        }

        std::sort(cands.begin(), cands.end(), [](const TrackCandidate& a, const TrackCandidate& b) {
            return a.pz0 > b.pz0;
        });
        if (static_cast<int>(cands.size()) > maxTrk) {
            cands.resize(static_cast<size_t>(maxTrk));
        }

        if (!cands.empty()) {
            if (collId == 0u) evFlags |= kFlagHas3R16;
            if (collId == 1u) evFlags |= kFlagHas4STFwd;
            if (collId == 2u) evFlags |= kFlagHas4STBwd;
            if (collId == 3u) evFlags |= (kFlagHas4STBi | kFlagHas4R16);
            if (collId == 4u) evFlags |= kFlagHasOrig4ST;
        }
    }

    // -----------------------------------------------------------------------
    // 5. Extrapolate, Pair to CKF_3ST, Evaluate Exact 5-Way Conservation & Push Block B
    // -----------------------------------------------------------------------
    struct Trk3StCache {
        int      globalIdx{-1};
        float    chi2{kNaNF};
        double   s1Qop{kNaND};
        double   s1Y{kNaND};
        std::vector<uint64_t> s123Ids;
        IftExtrapBundle iftBundle;
    };
    std::vector<Trk3StCache> cache3st;
    cache3st.reserve(candsByColl[0].size());

    auto hasExactHitMatchInColl = [&](size_t targetColl,
                                      const std::vector<uint64_t>& s123Ids,
                                      const std::vector<uint64_t>& st0Ids) -> bool {
        if (st0Ids.empty()) return false;
        for (const auto& o : candsByColl[targetColl]) {
            if (o.s123Ids == s123Ids && o.st0Ids == st0Ids) {
                return true;
            }
        }
        return false;
    };

    const double roadNarrowMm = m_roadWindowNarrowMm.value();
    const double roadWideMm   = m_roadWindowWideMm.value();

    for (size_t collId = 0u; collId < 5u; ++collId) {
        const auto& cands = candsByColl[collId];
        for (size_t rank = 0u; rank < cands.size(); ++rank) {
            const TrackCandidate& c = cands[rank];
            const int curGlobalIdx = static_cast<int>(m_trk_coll.size());

            // (a) Uniform Station-1 canonical transport (z_S1 = +9.36 mm) via ExtrapNoMatTool
            std::optional<Acts::BoundTrackParameters> st1Bound;
            std::optional<Acts::BoundTrackParameters> s1Bound;
            double zMeasF = kNaND;
            bool waferSpd = false;
            bool s1Spd = false;
            bool frameViolation = false;
            double s1State[5]{kNaND, kNaND, kNaND, kNaND, kNaND};
            double s1Cov15[15];
            std::fill_n(s1Cov15, 15, kNaND);

            bool s1Ok = extractBoundAtSt1(
                gctx, activeRotated, c.collRot, c.trk, st1Bound, zMeasF, waferSpd, frameViolation);
            if (frameViolation) {
                return StatusCode::FAILURE;
            }
            if (s1Ok && st1Bound.has_value()) {
                s1Ok = propagateSt1ToS1Only(
                    ctx, gctx, activeRotated, *st1Bound, zMeasF, s1Bound, s1State, s1Cov15, s1Spd);
            }
            const uint8_t covPd = (s1Ok && waferSpd && s1Spd) ? 1u : 0u;
            const double s1Qop = s1State[4];
            const float s1P = (std::isfinite(s1Qop) && std::abs(s1Qop) > 1.0e-12)
                                  ? static_cast<float>(1.0 / std::abs(s1Qop))
                                  : kNaNF;
            const float s1QopErr = (std::isfinite(s1Cov15[14]) && s1Cov15[14] >= 0.0)
                                       ? static_cast<float>(std::sqrt(s1Cov15[14]))
                                       : kNaNF;

            // (b) Matched 3ST pairing & IFT extrapolation bundle
            int16_t pair3stIdx = -1;
            uint8_t sharedS123 = 0u;
            float   deltaChi243 = kNaNF;
            double  deltaQop43 = kNaND;
            IftExtrapBundle iftBundle{};
            iftBundle.midX = kNaNF;
            iftBundle.midY = kNaNF;
            iftBundle.midTx = kNaNF;
            iftBundle.midTy = kNaNF;
            iftBundle.midR = kNaNF;

            if (collId == 0u) {
                pair3stIdx = static_cast<int16_t>(curGlobalIdx);
                sharedS123 = static_cast<uint8_t>(std::min<size_t>(c.s123Ids.size(), 255u));
                bool extrapOk = false;
                if (s1Ok && s1Bound.has_value()) {
                    extrapOk = propagateS1ToIftPlanes(ctx, gctx, activeRotated, *s1Bound, *iovCache, iftBundle);
                }
                if (extrapOk) {
                    ++iovCache->n3stExtrapOk;
                    ++m_n3stExtrapOkTotal;
                } else {
                    ++iovCache->n3stExtrapFail;
                    ++m_n3stExtrapFailTotal;
                }
                Trk3StCache t3c{};
                t3c.globalIdx = curGlobalIdx;
                t3c.chi2      = c.chi2;
                t3c.s1Qop     = s1Qop;
                t3c.s1Y       = s1State[1];
                t3c.s123Ids   = c.s123Ids;
                t3c.iftBundle = iftBundle;
                cache3st.push_back(std::move(t3c));
            } else {
                // Pair to highest-shared-S123 CKF_3ST track (require >= 6 shared St1..3 clusters)
                int bestIdx = -1;
                uint8_t bestShared = 0u;
                double bestDy = std::numeric_limits<double>::max();
                for (size_t k = 0u; k < cache3st.size(); ++k) {
                    const uint8_t sh = countSortedIntersection(c.s123Ids, cache3st[k].s123Ids);
                    if (sh < 6u) continue;
                    const double dy = (std::isfinite(s1State[1]) && std::isfinite(cache3st[k].s1Y))
                                          ? std::abs(s1State[1] - cache3st[k].s1Y)
                                          : 1.0e9;
                    if (sh > bestShared || (sh == bestShared && dy < bestDy)) {
                        bestShared = sh;
                        bestDy = dy;
                        bestIdx = static_cast<int>(k);
                    }
                }
                if (bestIdx >= 0) {
                    const auto& t3 = cache3st[static_cast<size_t>(bestIdx)];
                    pair3stIdx = static_cast<int16_t>(t3.globalIdx);
                    sharedS123 = bestShared;
                    if (std::isfinite(c.chi2) && std::isfinite(t3.chi2)) {
                        deltaChi243 = c.chi2 - t3.chi2;
                    }
                    if (std::isfinite(s1Qop) && std::isfinite(t3.s1Qop)) {
                        deltaQop43 = s1Qop - t3.s1Qop;
                    }
                    // Reuse the 100% IFT-unbiased paired CKF_3ST extrapolation bundle!
                    if (t3.iftBundle.anyValid) {
                        iftBundle = t3.iftBundle;
                    }
                }
                // Fallback if unpaired or paired 3ST failed extrap: extrapolate this track's own St1 bound
                if (!iftBundle.anyValid && s1Ok && s1Bound.has_value()) {
                    propagateS1ToIftPlanes(ctx, gctx, activeRotated, *s1Bound, *iovCache, iftBundle);
                }
            }

            // (c) Fwd == Bwd exact 4-station cluster-set match
            uint8_t fwdBwdExact = 0u;
            if (collId == 1u) {
                fwdBwdExact = hasExactHitMatchInColl(2u, c.s123Ids, c.st0Ids) ? 1u : 0u;
            } else if (collId == 2u) {
                fwdBwdExact = hasExactHitMatchInColl(1u, c.s123Ids, c.st0Ids) ? 1u : 0u;
            } else if (collId == 3u) {
                fwdBwdExact = (hasExactHitMatchInColl(1u, c.s123Ids, c.st0Ids) &&
                               hasExactHitMatchInColl(2u, c.s123Ids, c.st0Ids)) ? 1u : 0u;
            }

            // (d) Tier-B Pre-Refit Shadow Matching
            uint8_t prerefMatched = 0u;
            uint8_t prerefSt0NOut = 0u;
            uint8_t prerefSt123NOut = 0u;
            uint8_t prerefSt0NHoles = 0u;
            uint8_t prerefSt0OutMask = 0u;
            float   prerefSt0MaxOutChi2 = kNaNF;

            if (m_enablePreRefitShadow.value() && (collId == 1u || collId == 2u || collId == 3u)) {
                const PreRefitSummary* matched = nullptr;
                if (collId == 1u) {
                    matched = matchPreRefit(preRefitFwd, c.s123Ids, c.st0Ids);
                } else if (collId == 2u) {
                    matched = matchPreRefit(preRefitBwd, c.s123Ids, c.st0Ids);
                } else {
                    if (c.isFwd == 1) {
                        matched = matchPreRefit(preRefitFwd, c.s123Ids, c.st0Ids);
                        if (!matched) matched = matchPreRefit(preRefitBwd, c.s123Ids, c.st0Ids);
                    } else {
                        matched = matchPreRefit(preRefitBwd, c.s123Ids, c.st0Ids);
                        if (!matched) matched = matchPreRefit(preRefitFwd, c.s123Ids, c.st0Ids);
                    }
                }
                if (matched) {
                    prerefMatched       = 1u;
                    prerefSt0NOut       = matched->st0NOutliers;
                    prerefSt123NOut     = matched->st123NOutliers;
                    prerefSt0NHoles     = matched->st0NHoles;
                    prerefSt0OutMask    = matched->st0OutPlane6Mask;
                    prerefSt0MaxOutChi2 = matched->st0MaxOutChi2;
                }
            }

            // (e) Exact Dead-Channel-Aware Geometric Live-Wafer Holes, Road Audit & 5-Way Conservation
            uint8_t expWafers = 0u;
            uint8_t expLiveWafers = 0u;
            uint8_t expLiveFid1mm = 0u;
            uint8_t expPlane6Mask = 0u;
            uint8_t deadPlane6Mask = 0u;
            uint8_t bondgapPlane6Mask = 0u;
            uint8_t geoHoles = 0u;
            uint8_t geoHolesWithCl = 0u;
            unsigned int unattRoad5mmU = 0u;
            unsigned int unattRoad10mmU = 0u;
            unsigned int unattChi2Lt25U = 0u;
            unsigned int unattChi2_25_100U = 0u;
            unsigned int unattChi2Ge100U = 0u;

            std::array<uint8_t, 6> plState{0u, 0u, 0u, 0u, 0u, 0u};
            std::array<float, 6>   plDuMm{kNaNF, kNaNF, kNaNF, kNaNF, kNaNF, kNaNF};
            std::array<float, 6>   plPull{kNaNF, kNaNF, kNaNF, kNaNF, kNaNF, kNaNF};
            std::array<float, 6>   plChi2Road{kNaNF, kNaNF, kNaNF, kNaNF, kNaNF, kNaNF};
            std::array<float, 6>   plMeasChi2{kNaNF, kNaNF, kNaNF, kNaNF, kNaNF, kNaNF};

            for (int p6 = 0; p6 < 6; ++p6) {
                plMeasChi2[p6] = c.attHasPl6[p6] ? c.attMeasChi2Pl6[p6] : kNaNF;
                const auto& pred = iftBundle.pl[p6];
                if (!pred.valid) {
                    plState[p6] = 0u;
                    continue;
                }

                const Acts::Vector3 pPred(pred.x, pred.y, pred.z);
                const Acts::Vector3 dPred(pred.tx, pred.ty, 1.0);

                // Intersect local trajectory line with all 8 wafers on plane p6
                const IftWaferInfo* wBest = nullptr;
                double bestMargin = -std::numeric_limits<double>::infinity();
                double bestULoc = 0.0;
                double bestVLoc = 0.0;

                for (const auto& w : iovCache->iftWafersByPl6[p6]) {
                    const double denom = dPred.dot(w.nHatF);
                    if (std::abs(denom) < 1.0e-6) continue;
                    const double s = (w.centerF - pPred).dot(w.nHatF) / denom;
                    const Acts::Vector3 pHit = pPred + s * dPred;
                    const Acts::Vector3 rel = pHit - w.centerF;
                    const double uLoc = rel.dot(w.uHatF);
                    const double vLoc = rel.dot(w.vHatF);
                    const Amg::Vector2D lp(uLoc, vLoc);
                    const TrackerDD::SiIntersect isect = w.detEl->inDetector(lp, 0.0, 0.0);
                    if (isect.in()) {
                        const double margin = std::min(w.halfWidthU - std::abs(uLoc),
                                                       w.halfLengthV - std::abs(vLoc));
                        if (!wBest || margin > bestMargin) {
                            wBest = &w;
                            bestMargin = margin;
                            bestULoc = uLoc;
                            bestVLoc = vLoc;
                        }
                    }
                }

                if (!wBest) {
                    plState[p6] = 0u;
                    continue;
                }

                ++expWafers;
                expPlane6Mask |= static_cast<uint8_t>(1u << p6);

                const Amg::Vector2D lpBest(bestULoc, bestVLoc);
                const bool inBondGap = wBest->detEl->nearBondGap(lpBest, 0.5);
                if (inBondGap) {
                    bondgapPlane6Mask |= static_cast<uint8_t>(1u << p6);
                }

                bool isLive = wBest->isGoodWafer;
                if (isLive && m_condSummaryActive) {
                    const Identifier stripId = wBest->detEl->identifierOfPosition(lpBest);
                    if (stripId.is_valid()) {
                        isLive = m_condSummaryTool->isGood(stripId, ctx, InDetConditions::SCT_STRIP);
                    }
                }

                if (!isLive) {
                    deadPlane6Mask |= static_cast<uint8_t>(1u << p6);
                    plState[p6] = 1u;
                    continue;
                }

                ++expLiveWafers;
                if (!inBondGap &&
                    std::abs(bestULoc) <= (wBest->halfWidthU - 1.0) &&
                    std::abs(bestVLoc) <= (wBest->halfLengthV - 1.0)) {
                    ++expLiveFid1mm;
                }

                // Helper to compute exact predicted u variance on a given wafer from pred cov(x,y)
                auto computeVarUPred = [&](const IftWaferInfo& w) -> double {
                    const double denom = dPred.dot(w.nHatF);
                    const Acts::Vector3 gU = (std::abs(denom) > 1.0e-6)
                                                 ? (w.uHatF - (w.uHatF.dot(dPred) / denom) * w.nHatF)
                                                 : w.uHatF;
                    const double gx = gU.x();
                    const double gy = gU.y();
                    const double varU = gx * gx * pred.covXX + 2.0 * gx * gy * pred.covXY + gy * gy * pred.covYY;
                    return std::max(0.0, varU);
                };

                const double varUPredBest = computeVarUPred(*wBest);

                if (c.attHasPl6[p6]) {
                    // Live + attached hit: classify good (state=2, chi2<9) vs strained (state=3, chi2>=9)
                    const float mChi2 = c.attMeasChi2Pl6[p6];
                    plState[p6] = (std::isfinite(mChi2) && mChi2 >= 9.0f) ? 3u : 2u;

                    // Compute unbiased 3ST-extrapolated residual & pull against the attached cluster
                    const auto itAtt = st0ClByCompactId.find(c.attCompactIdPl6[p6]);
                    if (itAtt != st0ClByCompactId.end()) {
                        const St0ClusterInfo& acl = itAtt->second;
                        double uPredForAtt = bestULoc;
                        double varUPredForAtt = varUPredBest;
                        if (acl.waferHash != wBest->waferHash) {
                            for (const auto& wAlt : iovCache->iftWafersByPl6[p6]) {
                                if (wAlt.waferHash == acl.waferHash) {
                                    const double dn = dPred.dot(wAlt.nHatF);
                                    if (std::abs(dn) > 1.0e-6) {
                                        const double sAlt = (wAlt.centerF - pPred).dot(wAlt.nHatF) / dn;
                                        uPredForAtt = ((pPred + sAlt * dPred) - wAlt.centerF).dot(wAlt.uHatF);
                                        varUPredForAtt = computeVarUPred(wAlt);
                                    }
                                    break;
                                }
                            }
                        }
                        const double du = acl.uLocMm - uPredForAtt;
                        const double sigTot = std::sqrt(acl.sigmaUMm * acl.sigmaUMm + varUPredForAtt);
                        if (std::isfinite(du) && std::isfinite(sigTot) && sigTot > 1.0e-6) {
                            const double pull = du / sigTot;
                            plDuMm[p6]     = static_cast<float>(du);
                            plPull[p6]     = static_cast<float>(pull);
                            plChi2Road[p6] = static_cast<float>(pull * pull);
                        }
                    }
                } else {
                    // Live wafer with NO attached hit: geometric live-wafer hole!
                    ++geoHoles;

                    double bestAbsDu = std::numeric_limits<double>::infinity();
                    double bestDu = kNaND;
                    double bestPull = kNaND;
                    double bestChi2Road = kNaND;
                    bool foundInWideRoad = false;

                    for (const auto& cl : st0ClByPl6[p6]) {
                        if (std::binary_search(c.st0Ids.begin(), c.st0Ids.end(), cl.compactId)) {
                            continue;  // already attached to this track
                        }

                        double du = kNaND;
                        double varUPred = varUPredBest;
                        if (cl.waferHash == wBest->waferHash) {
                            du = cl.uLocMm - bestULoc;
                        } else {
                            // Cross-wafer unattached cluster: intersect trajectory directly on the
                            // cluster's own aligned wafer frame (eliminates z-stagger & rotY bias!)
                            const IftWaferInfo* wCl = nullptr;
                            for (const auto& wCand : iovCache->iftWafersByPl6[p6]) {
                                if (wCand.waferHash == cl.waferHash) {
                                    wCl = &wCand;
                                    break;
                                }
                            }
                            if (!wCl) continue;
                            const double dnCl = dPred.dot(wCl->nHatF);
                            if (std::abs(dnCl) < 1.0e-6) continue;
                            const double sCl = (wCl->centerF - pPred).dot(wCl->nHatF) / dnCl;
                            const Acts::Vector3 relCl = (pPred + sCl * dPred) - wCl->centerF;
                            const double vPredCl = relCl.dot(wCl->vHatF);
                            if (std::abs(vPredCl) > wCl->halfLengthV + 5.0) continue;
                            const double uPredCl = relCl.dot(wCl->uHatF);
                            du = cl.uLocMm - uPredCl;
                            varUPred = computeVarUPred(*wCl);
                        }

                        if (!std::isfinite(du)) continue;
                        const double absDu = std::abs(du);
                        if (absDu < roadWideMm && absDu < bestAbsDu) {
                            const double sigTot = std::sqrt(cl.sigmaUMm * cl.sigmaUMm + varUPred);
                            if (std::isfinite(sigTot) && sigTot > 1.0e-6) {
                                const double pull = du / sigTot;
                                bestAbsDu       = absDu;
                                bestDu          = du;
                                bestPull        = pull;
                                bestChi2Road    = pull * pull;
                                foundInWideRoad = true;
                            }
                        }
                    }

                    if (foundInWideRoad && std::isfinite(bestChi2Road)) {
                        ++geoHolesWithCl;
                        if (bestAbsDu < roadNarrowMm) ++unattRoad5mmU;
                        if (bestAbsDu < roadWideMm)   ++unattRoad10mmU;
                        plDuMm[p6]     = static_cast<float>(bestDu);
                        plPull[p6]     = static_cast<float>(bestPull);
                        plChi2Road[p6] = static_cast<float>(bestChi2Road);
                        if (bestChi2Road < 25.0) {
                            plState[p6] = 4u;  // live + unattached in-gate (chi2_road < 25)
                            ++unattChi2Lt25U;
                        } else {
                            plState[p6] = 5u;  // live + unattached outlier (chi2_road >= 25)
                            if (bestChi2Road < 100.0) ++unattChi2_25_100U;
                            else                      ++unattChi2Ge100U;
                        }
                    } else {
                        plState[p6] = 6u;      // live + empty road (true hole)
                    }
                }
            }

            // Fail-closed 100% 5-way conservation check per track!
            uint8_t nLiveStates = 0u;
            for (int p6 = 0; p6 < 6; ++p6) {
                if (plState[p6] >= 2u && plState[p6] <= 6u) ++nLiveStates;
            }
            if (nLiveStates != expLiveWafers) {
                ATH_MSG_ERROR("FAIL-CLOSED 5-WAY CONSERVATION VIOLATION: nLiveStates="
                              << static_cast<int>(nLiveStates) << " != expLiveWafers="
                              << static_cast<int>(expLiveWafers));
                return StatusCode::FAILURE;
            }

            // 3-Zone Acceptance Classification (0=outside bore, 1=Core IFT, 2=Boundary, 3=Out-of-IFT Control)
            // Require full 6-plane extrapolation validity for Zone 1 so partial failure never masquerades as plState=0!
            bool all6Valid = true;
            for (int p6 = 0; p6 < 6; ++p6) {
                if (!iftBundle.pl[p6].valid) {
                    all6Valid = false;
                    break;
                }
            }
            uint8_t iftZone = 0u;
            if (std::isfinite(c.rMaxS123) && c.rMaxS123 < 95.0f && iftBundle.midValid) {
                const float ax = std::abs(iftBundle.midX);
                const float ay = std::abs(iftBundle.midY);
                if (all6Valid && expLiveWafers >= 5u && ax < 110.0f && ay < 110.0f) {
                    iftZone = 1u;
                } else if (all6Valid && expWafers == 0u && std::max(ax, ay) > 135.0f) {
                    iftZone = 3u;
                } else {
                    iftZone = 2u;
                }
            }

            // (f) MC Track Truth
            int32_t bc123 = 0, pdg123 = 0, bc0 = 0;
            float pur123 = 0.0f, pur0 = 0.0f, truthPGeV = kNaNF;
            int8_t truthQ = 0;
            if (m_isMC.value()) {
                computeTrackTruthSplit(
                    c.trk, sdoMap, truthMap, bc123, pdg123, pur123, bc0, pur0, truthPGeV, truthQ);
            }

            // (g) Commit all Block B branches for this track
            m_trk_coll.push_back(static_cast<UChar_t>(collId));
            m_trk_rank.push_back(static_cast<UChar_t>(rank));
            m_trk_charge.push_back(static_cast<Char_t>(c.charge));
            m_trk_is_fwd.push_back(static_cast<Char_t>(c.isFwd));
            m_trk_is_refit_fallback.push_back(static_cast<UChar_t>(c.isRefitFallback));
            m_trk_n_meas.push_back(static_cast<UShort_t>(c.nMeas));
            m_trk_n_layers.push_back(static_cast<UChar_t>(c.nLayers));
            m_trk_hit_set.push_back(static_cast<UInt_t>(c.hitSet));
            m_trk_st0_plane6_mask.push_back(static_cast<UChar_t>(c.st0Plane6Mask));
            m_trk_st0_layer3_mask.push_back(static_cast<UChar_t>(c.st0Layer3Mask));
            m_trk_n_hits_st0.push_back(static_cast<UChar_t>(c.nHitsSt[0]));
            m_trk_n_hits_st1.push_back(static_cast<UChar_t>(c.nHitsSt[1]));
            m_trk_n_hits_st2.push_back(static_cast<UChar_t>(c.nHitsSt[2]));
            m_trk_n_hits_st3.push_back(static_cast<UChar_t>(c.nHitsSt[3]));
            m_trk_tsos_holes_st0.push_back(static_cast<UChar_t>(c.tsosHolesSt[0]));
            m_trk_tsos_holes_st1.push_back(static_cast<UChar_t>(c.tsosHolesSt[1]));
            m_trk_tsos_holes_st2.push_back(static_cast<UChar_t>(c.tsosHolesSt[2]));
            m_trk_tsos_holes_st3.push_back(static_cast<UChar_t>(c.tsosHolesSt[3]));
            m_trk_tsos_outliers_st0.push_back(static_cast<UChar_t>(c.tsosOutliersSt[0]));
            m_trk_tsos_outliers_st1.push_back(static_cast<UChar_t>(c.tsosOutliersSt[1]));
            m_trk_tsos_outliers_st2.push_back(static_cast<UChar_t>(c.tsosOutliersSt[2]));
            m_trk_tsos_outliers_st3.push_back(static_cast<UChar_t>(c.tsosOutliersSt[3]));

            m_trk_preref_matched.push_back(static_cast<UChar_t>(prerefMatched));
            m_trk_preref_st0_n_outliers.push_back(static_cast<UChar_t>(prerefSt0NOut));
            m_trk_preref_st123_n_outliers.push_back(static_cast<UChar_t>(prerefSt123NOut));
            m_trk_preref_st0_n_holes.push_back(static_cast<UChar_t>(prerefSt0NHoles));
            m_trk_preref_st0_out_plane6_mask.push_back(static_cast<UChar_t>(prerefSt0OutMask));
            m_trk_preref_st0_max_out_chi2.push_back(static_cast<Float_t>(prerefSt0MaxOutChi2));
            m_trk_st0_n_meas_chi2_gt9.push_back(static_cast<UChar_t>(c.st0NMeasChi2Gt9));
            m_trk_st0_n_meas_chi2_gt16.push_back(static_cast<UChar_t>(c.st0NMeasChi2Gt16));
            m_trk_st0_n_meas_chi2_gt25.push_back(static_cast<UChar_t>(c.st0NMeasChi2Gt25));

            m_trk_p0.push_back(static_cast<Float_t>(c.p0));
            m_trk_px0.push_back(static_cast<Float_t>(c.px0));
            m_trk_py0.push_back(static_cast<Float_t>(c.py0));
            m_trk_pz0.push_back(static_cast<Float_t>(c.pz0));
            m_trk_x0.push_back(static_cast<Float_t>(c.x0));
            m_trk_y0.push_back(static_cast<Float_t>(c.y0));
            m_trk_z0.push_back(static_cast<Float_t>(c.z0));
            m_trk_r_max_s123.push_back(static_cast<Float_t>(c.rMaxS123));
            m_trk_r_max_all.push_back(static_cast<Float_t>(c.rMaxAll));
            m_trk_s1_x.push_back(static_cast<Float_t>(s1State[0]));
            m_trk_s1_y.push_back(static_cast<Float_t>(s1State[1]));
            m_trk_s1_tx.push_back(static_cast<Double_t>(s1State[2]));
            m_trk_s1_ty.push_back(static_cast<Double_t>(s1State[3]));
            m_trk_s1_qop.push_back(static_cast<Double_t>(s1Qop));
            m_trk_s1_p.push_back(static_cast<Float_t>(s1P));
            m_trk_s1_qop_err.push_back(static_cast<Float_t>(s1QopErr));
            m_trk_cov_pd.push_back(static_cast<UChar_t>(covPd));

            m_trk_chi2.push_back(static_cast<Float_t>(c.chi2));
            m_trk_ndof.push_back(static_cast<Float_t>(c.ndof));
            m_trk_chi2_ndf.push_back(static_cast<Float_t>(c.chi2Ndf));
            m_trk_chi2_st0.push_back(static_cast<Float_t>(c.chi2St[0]));
            m_trk_chi2_st1.push_back(static_cast<Float_t>(c.chi2St[1]));
            m_trk_chi2_st2.push_back(static_cast<Float_t>(c.chi2St[2]));
            m_trk_chi2_st3.push_back(static_cast<Float_t>(c.chi2St[3]));
            m_trk_pair_3st_idx.push_back(static_cast<Short_t>(pair3stIdx));
            m_trk_shared_s123.push_back(static_cast<UChar_t>(sharedS123));
            m_trk_delta_chi2_43.push_back(static_cast<Float_t>(deltaChi243));
            m_trk_delta_qop_43.push_back(static_cast<Double_t>(deltaQop43));
            m_trk_fwd_bwd_exact_24match.push_back(static_cast<UChar_t>(fwdBwdExact));

            m_trk_ift_mid_x.push_back(static_cast<Float_t>(iftBundle.midX));
            m_trk_ift_mid_y.push_back(static_cast<Float_t>(iftBundle.midY));
            m_trk_ift_mid_tx.push_back(static_cast<Float_t>(iftBundle.midTx));
            m_trk_ift_mid_ty.push_back(static_cast<Float_t>(iftBundle.midTy));
            m_trk_ift_mid_r.push_back(static_cast<Float_t>(iftBundle.midR));
            m_trk_ift_zone.push_back(static_cast<UChar_t>(iftZone));
            m_trk_ift_exp_wafers.push_back(static_cast<UChar_t>(expWafers));
            m_trk_ift_exp_live_wafers.push_back(static_cast<UChar_t>(expLiveWafers));
            m_trk_ift_exp_live_fid1mm.push_back(static_cast<UChar_t>(expLiveFid1mm));
            m_trk_ift_exp_plane6_mask.push_back(static_cast<UChar_t>(expPlane6Mask));
            m_trk_ift_dead_plane6_mask.push_back(static_cast<UChar_t>(deadPlane6Mask));
            m_trk_ift_bondgap_plane6_mask.push_back(static_cast<UChar_t>(bondgapPlane6Mask));
            m_trk_ift_geo_holes.push_back(static_cast<UChar_t>(geoHoles));
            m_trk_ift_geo_holes_with_cl.push_back(static_cast<UChar_t>(geoHolesWithCl));
            m_trk_ift_unatt_road5mm.push_back(static_cast<UChar_t>(std::min<unsigned int>(unattRoad5mmU, 255u)));
            m_trk_ift_unatt_road10mm.push_back(static_cast<UChar_t>(std::min<unsigned int>(unattRoad10mmU, 255u)));
            m_trk_ift_unatt_chi2_lt25.push_back(static_cast<UChar_t>(std::min<unsigned int>(unattChi2Lt25U, 255u)));
            m_trk_ift_unatt_chi2_25_100.push_back(static_cast<UChar_t>(std::min<unsigned int>(unattChi2_25_100U, 255u)));
            m_trk_ift_unatt_chi2_ge100.push_back(static_cast<UChar_t>(std::min<unsigned int>(unattChi2Ge100U, 255u)));

            for (int p6 = 0; p6 < 6; ++p6) {
                m_trk_ift_pl6_state.push_back(static_cast<UChar_t>(plState[p6]));
                m_trk_ift_pl6_du_mm.push_back(static_cast<Float_t>(plDuMm[p6]));
                m_trk_ift_pl6_pull.push_back(static_cast<Float_t>(plPull[p6]));
                m_trk_ift_pl6_chi2_road.push_back(static_cast<Float_t>(plChi2Road[p6]));
                m_trk_ift_pl6_meas_chi2.push_back(static_cast<Float_t>(plMeasChi2[p6]));
            }

            m_trk_truth_bc_s123.push_back(static_cast<Int_t>(bc123));
            m_trk_truth_pdg_s123.push_back(static_cast<Int_t>(pdg123));
            m_trk_truth_bc_st0.push_back(static_cast<Int_t>(bc0));
            m_trk_truth_pur_s123.push_back(static_cast<Float_t>(pur123));
            m_trk_truth_pur_st0.push_back(static_cast<Float_t>(pur0));
            m_trk_truth_p_gev.push_back(static_cast<Float_t>(truthPGeV));
            m_trk_truth_q.push_back(static_cast<Char_t>(truthQ));
        }
    }

    m_ev_flags_s234 = static_cast<UInt_t>(evFlags);

    m_eventTree->Fill();
    ++iovCache->nEventsDumped;
    ++m_nEventsTotal;
    return StatusCode::SUCCESS;
}

StatusCode S234GeoModelStudyAlg::finalize() {
    if (m_auditTree) {
        m_au_schema_version        = static_cast<UInt_t>(kSchemaVersion23401);
        m_au_config_id             = static_cast<UShort_t>(m_configId.value());
        m_au_config_name           = m_configName.value();
        m_au_dz_geo_expected_mm    = m_expectedDzGeoMm.value();
        m_au_dz_geo_measured_mm    = m_dzGeoMeasuredMm;
        m_au_geom_lib_path         = m_geomLibPath;
        m_au_is_stock_geom_lib     = static_cast<UChar_t>(m_isStockGeomLib);
        m_au_ift_env_margin_mm     = static_cast<Float_t>(m_iftEnvMarginMm.value());
        m_au_preref_shadow_enabled = m_enablePreRefitShadow.value() ? 1u : 0u;
        m_au_cond_summary_active   = m_condSummaryActive ? 1u : 0u;

        if (m_iovOrder.empty()) {
            m_au_run_iov_id        = static_cast<UInt_t>(m_runIovId.value());
            m_au_n_dead_ift_wafers = 0u;
            m_au_n_bad_ift_strips  = 0u;
            m_au_n_events_dumped   = 0ULL;
            m_au_n_3st_extrap_ok   = 0ULL;
            m_au_n_3st_extrap_fail = 0ULL;
            m_auditTree->Fill();
        } else {
            for (uint32_t iovId : m_iovOrder) {
                const auto& c = m_iovCaches.at(iovId);
                m_au_run_iov_id        = static_cast<UInt_t>(iovId);
                m_au_n_dead_ift_wafers = static_cast<UShort_t>(c.nDeadIftWafers);
                m_au_n_bad_ift_strips  = static_cast<UInt_t>(c.nBadIftStrips);
                m_au_n_events_dumped   = static_cast<ULong64_t>(c.nEventsDumped);
                m_au_n_3st_extrap_ok   = static_cast<ULong64_t>(c.n3stExtrapOk);
                m_au_n_3st_extrap_fail = static_cast<ULong64_t>(c.n3stExtrapFail);
                m_auditTree->Fill();
            }
        }
    }

    ATH_MSG_INFO("S234GeoModelStudyAlg finalize: config=" << m_configName.value()
                 << " (id=" << m_configId.value() << "), dz_geo_measured=" << m_dzGeoMeasuredMm
                 << " mm, dumped " << m_nEventsTotal << " events, unique IOVs=" << m_iovOrder.size()
                 << ", 3ST IFT extrap ok=" << m_n3stExtrapOkTotal
                 << ", fail=" << m_n3stExtrapFailTotal);

    if (m_outTFile && m_outTFile->IsOpen()) {
        TDirectory::TContext dirGuard(m_outTFile.get());
        if (m_auditTree) m_auditTree->Write("", TObject::kOverwrite);
        if (m_waferTree) m_waferTree->Write("", TObject::kOverwrite);
        if (m_eventTree) m_eventTree->Write("", TObject::kOverwrite);
        m_outTFile->Close();
    }
    m_outTFile.reset();
    m_auditTree = nullptr;
    m_waferTree = nullptr;
    m_eventTree = nullptr;
    return StatusCode::SUCCESS;
}

DECLARE_COMPONENT(S234GeoModelStudyAlg)
