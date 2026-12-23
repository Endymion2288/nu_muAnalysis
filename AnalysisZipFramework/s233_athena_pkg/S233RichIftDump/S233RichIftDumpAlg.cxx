#include "S233RichIftDumpAlg.h"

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
#include "FaserActsGeometryInterfaces/IFaserActsTrackingGeometryTool.h"

#include "GaudiKernel/IProperty.h"
#include "Identifier/Identifier.h"
#include "Identifier/IdentifierHash.h"
#include "StoreGate/ReadHandle.h"
#include "TrackerIdentifier/FaserSCT_ID.h"
#include "TrackerPrepRawData/FaserSCT_Cluster.h"
#include "TrackerPrepRawData/FaserSCT_ClusterCollection.h"
#include "TrackerRIO_OnTrack/FaserSCT_ClusterOnTrack.h"
#include "TrackerReadoutGeometry/SCT_DetectorManager.h"
#include "TrackerReadoutGeometry/SiDetectorElement.h"
#include "TrkEventPrimitives/FitQuality.h"
#include "TrkEventPrimitives/ParamDefs.h"
#include "TrkParameters/TrackParameters.h"
#include "TrkTrack/Track.h"
#include "TrkTrack/TrackInfo.h"
#include "TrkTrack/TrackStateOnSurface.h"
#include "xAODTruth/TruthVertex.h"

#include <Compression.h>
#include <TDirectory.h>
#include <TFile.h>
#include <TTree.h>

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <numeric>

namespace {

using Mat5 = Eigen::Matrix<double, 5, 5>;
using Vec5 = Eigen::Matrix<double, 5, 1>;

constexpr double kIftZCutMm = -1000.0;
constexpr double kSt0TsosZCutMm = -100.0;
constexpr double kNaND = std::numeric_limits<double>::quiet_NaN();
constexpr float  kNaNF = std::numeric_limits<float>::quiet_NaN();

// Schema 23301 flags_s233 bit constants (synced 1:1 with S233BlindingAndIdGuard.h)
constexpr uint32_t kFlagIsMC               = 1u << 0;
constexpr uint32_t kFlagHasOrig3ST         = 1u << 8;
constexpr uint32_t kFlagHas4R16            = 1u << 9;
constexpr uint32_t kFlagHas3R16            = 1u << 10;
constexpr uint32_t kFlagHas4STFwd          = 1u << 22;
constexpr uint32_t kFlagHas4STBwd          = 1u << 23;
constexpr uint32_t kFlagHas4STBi           = 1u << 24;
constexpr uint32_t kFlagHasM8GsfSpa        = 1u << 25;
constexpr uint32_t kFlagAlignedS233        = 1u << 26;
constexpr uint32_t kFlagHasM9Hybrid        = 1u << 27;
constexpr uint32_t kFlagIsCleanAlignRaw    = 1u << 28;

// Keep unused flag constants documented without compiler warnings
static_assert(kFlagHasM8GsfSpa == (1u << 25));
static_assert(kFlagHasM9Hybrid == (1u << 27));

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

inline void packSym5ToUpper15F(const Mat5& m, float out15[15]) noexcept {
    int idx = 0;
    for (int r = 0; r < 5; ++r) {
        for (int c = r; c < 5; ++c) {
            out15[idx++] = static_cast<float>(0.5 * (m(r, c) + m(c, r)));
        }
    }
}

inline bool projectSymPsd5x5(const Mat5& m, Mat5& out) noexcept {
    if (!m.allFinite()) {
        return false;
    }
    const Mat5 sym = 0.5 * (m + m.transpose());
    Eigen::SelfAdjointEigenSolver<Mat5> es(sym);
    if (es.info() != Eigen::Success) {
        return false;
    }
    const Vec5 evals = es.eigenvalues().cwiseMax(0.0);
    out = es.eigenvectors() * evals.asDiagonal() * es.eigenvectors().transpose();
    return out.allFinite();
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
        const double cotTh = cTh / sTh;
        const double secPh = 1.0 / cPh;
        const double tanPh = sPh * secPh;
        const double csc2Th = 1.0 / (sTh * sTh);
        const double sec2Ph = secPh * secPh;

        const double tx = -cotTh * secPh;
        const double ty = tanPh;

        outState << posF.x(), posF.y(), tx, ty, qop;
        outJac(0, 1) = 1.0;                       // dx_F / d(loc1)
        outJac(1, 0) = 1.0;                       // dy_F / d(loc0)
        outJac(2, 2) = -cotTh * secPh * tanPh;    // dtx / d(phi_A)
        outJac(2, 3) =  csc2Th * secPh;           // dtx / d(theta_A)
        outJac(3, 2) =  sec2Ph;                   // dty / d(phi_A)
        outJac(4, 4) = 1.0;                       // d(q/p) / d(q/p)
    } else {
        if (std::abs(cTh) < 1.0e-6) {
            return false;
        }
        const double tanTh = sTh / cTh;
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
        outJac(4, 4) = 1.0;
    }
    return outState.allFinite() && outJac.allFinite();
}

/**
 * Inverse map from physical FASER planar (x_F, y_F, tx, ty, q/p_GeV) on
 * makeTargetPlaneSurface(z_F, activeRotated) to Acts::BoundTrackParameters (std::nullopt cov)
 * for exact central finite-difference Jacobian evaluation.
 */
Acts::BoundTrackParameters faserPlanarToActsTargetBound(
    const std::shared_ptr<const Acts::PlaneSurface>& surf,
    const Acts::GeometryContext& gctx,
    bool activeRotated,
    const Vec5& xPlanar,
    double zFaserMm) {
    const double xF  = xPlanar(0);
    const double yF  = xPlanar(1);
    const double tx  = xPlanar(2);
    const double ty  = xPlanar(3);
    const double qop = xPlanar(4);

    const double invNorm = 1.0 / std::sqrt(1.0 + tx * tx + ty * ty);
    const Acts::Vector3 dirF(tx * invNorm, ty * invNorm, invNorm);
    const Acts::Vector3 dirA = FaserActs::toActiveFrame(dirF, activeRotated);

    Acts::BoundVector bv = Acts::BoundVector::Zero();
    if (activeRotated) {
        bv(Acts::eBoundLoc0) = yF;
        bv(Acts::eBoundLoc1) = xF;
    } else {
        const Acts::Vector3 posA(xF, yF, zFaserMm);
        auto lp = surf->globalToLocal(gctx, posA, dirA, 1.0);
        if (lp.ok()) {
            bv(Acts::eBoundLoc0) = lp.value().x();
            bv(Acts::eBoundLoc1) = lp.value().y();
        } else {
            bv(Acts::eBoundLoc0) = xF;
            bv(Acts::eBoundLoc1) = yF;
        }
    }
    bv(Acts::eBoundPhi)    = std::atan2(dirA.y(), dirA.x());
    bv(Acts::eBoundTheta)  = std::acos(std::clamp(dirA.z(), -1.0, 1.0));
    bv(Acts::eBoundQOverP) = qop;
    bv(Acts::eBoundTime)   = 0.0;

    return Acts::BoundTrackParameters(surf, bv, std::nullopt, Acts::ParticleHypothesis::muon());
}

/**
 * Exact 6-code parent-lineage MC hit truth classifier (arch_plan_stage233.md §2.2):
 *   0 = Noise / Ghost (domBc == 0)
 *   1 = Primary Signal Lepton (|pdg|==13 & (domBc == leadSignalMuBc || prod_vz < -1890 mm))
 *   2 = Primary / Target DIS Charged Hadron (|pdg| >= 100 & prod_vz < -1800 mm)
 *   3 = EM Shower / gamma -> e+e- Conversion (|pdg|==11 & prod_vz <= -1800 mm &
 *       (|parent_pdg|==22 || |parent_pdg|==111 || (p >= 0.1 GeV && |parent_pdg| != 13)))
 *   4 = Muon Knock-on delta-ray (|pdg|==11 & prod_vz <= -1800 mm & (|parent_pdg|==13 || p < 0.1 GeV))
 *   5 = Downstream Pb-Wall Albedo / Backscatter (prod_vz > -1800 mm || pz < 0)
 */
inline uint8_t classifyClusterTruthOrigin(
    int32_t domBc,
    int32_t leadSignalMuBc,
    int32_t pdgId,
    float pGeV,
    float pzGeV,
    float prodVzMm,
    int32_t parentPdg) noexcept {
    if (domBc == 0 || pdgId == 0) {
        return 0u;
    }
    const bool hasVz = std::isfinite(prodVzMm);
    if ((hasVz && prodVzMm > -1800.0f) || (std::isfinite(pzGeV) && pzGeV < 0.0f)) {
        return 5u;
    }
    const int32_t absPdg = std::abs(pdgId);
    const int32_t absParent = std::abs(parentPdg);
    if (absPdg == 13) {
        if ((leadSignalMuBc != 0 && domBc == leadSignalMuBc) ||
            (hasVz && prodVzMm < -1890.0f)) {
            return 1u;
        }
        return 0u;
    }
    if (absPdg >= 100) {
        if (!hasVz || prodVzMm < -1800.0f) {
            return 2u;
        }
        return 5u;
    }
    if (absPdg == 11) {
        if (absParent == 22 || absParent == 111) {
            return 3u;
        }
        if (absParent == 13 || (std::isfinite(pGeV) && pGeV < 0.1f)) {
            return 4u;
        }
        return 3u;
    }
    return 0u;
}

}  // namespace

S233RichIftDumpAlg::S233RichIftDumpAlg(const std::string& name, ISvcLocator* pSvcLocator)
    : AthAlgorithm(name, pSvcLocator) {}

S233RichIftDumpAlg::~S233RichIftDumpAlg() {
    if (m_outTFile && m_outTFile->IsOpen()) {
        m_outTFile->Close();
    }
}

StatusCode S233RichIftDumpAlg::initialize() {
    ATH_MSG_INFO("Initializing S233RichIftDumpAlg -> " << m_outFile.value()
                 << " (IsMC=" << m_isMC.value()
                 << ", GeometryRotation=" << m_rotated.value()
                 << ", AlignedS233=" << m_alignedS233.value()
                 << ", IsCleanAlignmentRaw=" << m_isCleanAlignmentRaw.value() << ")");

    ATH_CHECK(m_extrapolationTool.retrieve());
    ATH_CHECK(m_extrapolationToolNoMat.retrieve());

    // Fail-closed distinctness & material-interactor verification (Calypso spelling: InteractionMultiScatering!)
    if (m_extrapolationTool.get() == m_extrapolationToolNoMat.get()) {
        ATH_MSG_ERROR("ExtrapolationTool and ExtrapolationToolNoMat resolved to the SAME tool instance! "
                      "Configure distinct S233ExtrapMatTool (MCS=True,Eloss=True) and S233ExtrapNoMatTool (False,False).");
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

    // Always call initialize(bool) on conditional MC ReadHandleKeys so Data jobs hold zero dangling deps
    ATH_CHECK(m_eventInfoKey.initialize());
    ATH_CHECK(m_clusterKey.initialize());
    ATH_CHECK(m_sdoKey.initialize(m_isMC.value()));
    ATH_CHECK(m_truthKey.initialize(m_isMC.value()));
    ATH_CHECK(detStore()->retrieve(m_sctId, "FaserSCT_ID"));
    ATH_CHECK(detStore()->retrieve(m_sctMgr, "SCT"));

    m_outTFile.reset(TFile::Open(m_outFile.value().c_str(), "RECREATE"));
    if (!m_outTFile || m_outTFile->IsZombie()) {
        ATH_MSG_ERROR("Failed to create output ROOT file: " << m_outFile.value());
        return StatusCode::FAILURE;
    }
    m_outTFile->SetCompressionAlgorithm(ROOT::RCompressionSetting::EAlgorithm::kZSTD);
    m_outTFile->SetCompressionLevel(5);

    TDirectory::TContext dirGuard(m_outTFile.get());

    // 1. Wafer frame tree (48 aligned Station-0 IFT wafers per IOV)
    m_waferTree = new TTree("s233_wafer_frames", "Stage 233 Aligned Station-0 IFT Wafer Frames");
    m_waferTree->Branch("run_iov_id",       &m_wf_run_iov_id,       "run_iov_id/i");
    m_waferTree->Branch("wafer_hash",       &m_wf_wafer_hash,       "wafer_hash/s");
    m_waferTree->Branch("station",          &m_wf_station,          "station/b");
    m_waferTree->Branch("layer",            &m_wf_layer,            "layer/b");
    m_waferTree->Branch("phi_mod",          &m_wf_phi_mod,          "phi_mod/b");
    m_waferTree->Branch("eta_mod",          &m_wf_eta_mod,          "eta_mod/B");
    m_waferTree->Branch("side",             &m_wf_side,             "side/b");
    m_waferTree->Branch("wafer_id64",       &m_wf_wafer_id64,       "wafer_id64/l");
    m_waferTree->Branch("center_f",         m_wf_center_f,          "center_f[3]/D");
    m_waferTree->Branch("u_hat_f",          m_wf_u_hat_f,           "u_hat_f[3]/D");
    m_waferTree->Branch("v_hat_f",          m_wf_v_hat_f,           "v_hat_f[3]/D");
    m_waferTree->Branch("n_hat_f",          m_wf_n_hat_f,           "n_hat_f[3]/D");
    m_waferTree->Branch("half_width_u_mm",  &m_wf_half_width_u_mm,  "half_width_u_mm/F");
    m_waferTree->Branch("half_length_v_mm", &m_wf_half_length_v_mm, "half_length_v_mm/F");
    m_waferTree->Branch("pitch_mm",         &m_wf_pitch_mm,         "pitch_mm/F");

    // 2. Rich-IFT event tree (Schema 23301: strictly NoRedQ compliant!)
    m_eventTree = new TTree("s233_rich_ift", "Stage 233 Rich-IFT Quad-Reco Micro-Vault (Schema 23301)");
    // Block A
    m_eventTree->Branch("uid64",       &m_ev_uid64,       "uid64/l");
    m_eventTree->Branch("event_id",    &m_ev_event_id,    "event_id/l");
    m_eventTree->Branch("run",         &m_ev_run,         "run/i");
    m_eventTree->Branch("dataset_id",  &m_ev_dataset_id,  "dataset_id/s");
    m_eventTree->Branch("is_mc",       &m_ev_is_mc,       "is_mc/b");
    m_eventTree->Branch("sample_kind", &m_ev_sample_kind, "sample_kind/b");
    m_eventTree->Branch("stream_tag",  &m_ev_stream_tag,  "stream_tag/b");
    m_eventTree->Branch("era_id",      &m_ev_era_id,      "era_id/b");
    m_eventTree->Branch("run_iov_id",  &m_ev_run_iov_id,  "run_iov_id/i");
    m_eventTree->Branch("flags_s233",  &m_ev_flags_s233,  "flags_s233/i");
    // Block B
    m_eventTree->Branch("trk_coll",            &m_trk_coll);
    m_eventTree->Branch("trk_rank",            &m_trk_rank);
    m_eventTree->Branch("trk_charge",          &m_trk_charge);
    m_eventTree->Branch("trk_is_fwd",          &m_trk_is_fwd);
    m_eventTree->Branch("trk_n_meas",          &m_trk_n_meas);
    m_eventTree->Branch("trk_n_layers",        &m_trk_n_layers);
    m_eventTree->Branch("trk_n_hits_st0",      &m_trk_n_hits_st0);
    m_eventTree->Branch("trk_n_planes_st0",    &m_trk_n_planes_st0);
    m_eventTree->Branch("trk_st0_n_outliers",  &m_trk_st0_n_outliers);
    m_eventTree->Branch("trk_st0_n_holes",     &m_trk_st0_n_holes);
    m_eventTree->Branch("trk_hit_set",         &m_trk_hit_set);
    m_eventTree->Branch("trk_cov_pd",          &m_trk_cov_pd);
    m_eventTree->Branch("trk_p0",              &m_trk_p0);
    m_eventTree->Branch("trk_px0",             &m_trk_px0);
    m_eventTree->Branch("trk_py0",             &m_trk_py0);
    m_eventTree->Branch("trk_pz0",             &m_trk_pz0);
    m_eventTree->Branch("trk_x0",              &m_trk_x0);
    m_eventTree->Branch("trk_y0",              &m_trk_y0);
    m_eventTree->Branch("trk_z0",              &m_trk_z0);
    m_eventTree->Branch("trk_x1",              &m_trk_x1);
    m_eventTree->Branch("trk_y1",              &m_trk_y1);
    m_eventTree->Branch("trk_z1",              &m_trk_z1);
    m_eventTree->Branch("trk_chi2",            &m_trk_chi2);
    m_eventTree->Branch("trk_ndof",            &m_trk_ndof);
    m_eventTree->Branch("trk_r_max_s123",      &m_trk_r_max_s123);
    m_eventTree->Branch("trk_r_max_all",       &m_trk_r_max_all);
    m_eventTree->Branch("trk_s123_off",        &m_trk_s123_off);
    m_eventTree->Branch("trk_s123_len",        &m_trk_s123_len);
    m_eventTree->Branch("trk_s123_ids",        &m_trk_s123_ids);
    m_eventTree->Branch("trk_st0_off",         &m_trk_st0_off);
    m_eventTree->Branch("trk_st0_len",         &m_trk_st0_len);
    m_eventTree->Branch("trk_st0_ids",         &m_trk_st0_ids);
    m_eventTree->Branch("trk_truth_bc_s123",   &m_trk_truth_bc_s123);
    m_eventTree->Branch("trk_truth_pdg_s123",  &m_trk_truth_pdg_s123);
    m_eventTree->Branch("trk_truth_pur_s123",  &m_trk_truth_pur_s123);
    m_eventTree->Branch("trk_truth_bc_st0",    &m_trk_truth_bc_st0);
    m_eventTree->Branch("trk_truth_pdg_st0",   &m_trk_truth_pdg_st0);
    m_eventTree->Branch("trk_truth_pur_st0",   &m_trk_truth_pur_st0);
    // Block C (CKF_3ST)
    m_eventTree->Branch("t3_s1_state5",        &m_t3_s1_state5);
    m_eventTree->Branch("t3_s1_cov15",         &m_t3_s1_cov15);
    m_eventTree->Branch("t3_pb_state5",        &m_t3_pb_state5);
    m_eventTree->Branch("t3_pb_jac25",         &m_t3_pb_jac25);
    m_eventTree->Branch("t3_pb_qpre15",        &m_t3_pb_qpre15);
    m_eventTree->Branch("t3_ift6_state5",      &m_t3_ift6_state5);
    m_eventTree->Branch("t3_ift6_cov15",       &m_t3_ift6_cov15);
    // Block C2 (CKF_4ST_Bi at z_S1 = +9.36 mm)
    m_eventTree->Branch("t4bi_s1_state5",      &m_t4bi_s1_state5);
    m_eventTree->Branch("t4bi_s1_cov15",       &m_t4bi_s1_cov15);
    // Block D (IFT clusters + Schema 23301 strip span & 6-code parent-lineage truth)
    m_eventTree->Branch("cl_compact_id",       &m_cl_compact_id);
    m_eventTree->Branch("cl_wafer_hash",       &m_cl_wafer_hash);
    m_eventTree->Branch("cl_plane6",           &m_cl_plane6);
    m_eventTree->Branch("cl_strip",            &m_cl_strip);
    m_eventTree->Branch("cl_strip_min",        &m_cl_strip_min);
    m_eventTree->Branch("cl_strip_max",        &m_cl_strip_max);
    m_eventTree->Branch("cl_width",            &m_cl_width);
    m_eventTree->Branch("cl_time_bin",         &m_cl_time_bin);
    m_eventTree->Branch("cl_u_loc",            &m_cl_u_loc);
    m_eventTree->Branch("cl_x_g",              &m_cl_x_g);
    m_eventTree->Branch("cl_y_g",              &m_cl_y_g);
    m_eventTree->Branch("cl_z_g",              &m_cl_z_g);
    m_eventTree->Branch("cl_truth_bc",         &m_cl_truth_bc);
    m_eventTree->Branch("cl_truth_pdg",        &m_cl_truth_pdg);
    m_eventTree->Branch("cl_truth_p_gev",      &m_cl_truth_p_gev);
    m_eventTree->Branch("cl_truth_origin",     &m_cl_truth_origin);
    m_eventTree->Branch("cl_truth_prod_vz_mm", &m_cl_truth_prod_vz_mm);
    m_eventTree->Branch("cl_truth_n_part",     &m_cl_truth_n_part);

    return StatusCode::SUCCESS;
}

void S233RichIftDumpAlg::clearEventBuffers() {
    m_ev_uid64 = 0ULL;
    m_ev_event_id = 0ULL;
    m_ev_run = 0u;
    m_ev_dataset_id = 0u;
    m_ev_is_mc = m_isMC.value() ? 1u : 0u;
    m_ev_sample_kind = 0u;
    m_ev_stream_tag = 0u;
    m_ev_era_id = 0u;
    m_ev_run_iov_id = 0u;
    m_ev_flags_s233 = 0u;

    m_trk_coll.clear();
    m_trk_rank.clear();
    m_trk_charge.clear();
    m_trk_is_fwd.clear();
    m_trk_n_meas.clear();
    m_trk_n_layers.clear();
    m_trk_n_hits_st0.clear();
    m_trk_n_planes_st0.clear();
    m_trk_st0_n_outliers.clear();
    m_trk_st0_n_holes.clear();
    m_trk_hit_set.clear();
    m_trk_cov_pd.clear();
    m_trk_p0.clear();
    m_trk_px0.clear();
    m_trk_py0.clear();
    m_trk_pz0.clear();
    m_trk_x0.clear();
    m_trk_y0.clear();
    m_trk_z0.clear();
    m_trk_x1.clear();
    m_trk_y1.clear();
    m_trk_z1.clear();
    m_trk_chi2.clear();
    m_trk_ndof.clear();
    m_trk_r_max_s123.clear();
    m_trk_r_max_all.clear();
    m_trk_s123_off.clear();
    m_trk_s123_len.clear();
    m_trk_s123_ids.clear();
    m_trk_st0_off.clear();
    m_trk_st0_len.clear();
    m_trk_st0_ids.clear();
    m_trk_truth_bc_s123.clear();
    m_trk_truth_pdg_s123.clear();
    m_trk_truth_pur_s123.clear();
    m_trk_truth_bc_st0.clear();
    m_trk_truth_pdg_st0.clear();
    m_trk_truth_pur_st0.clear();

    m_t3_s1_state5.clear();
    m_t3_s1_cov15.clear();
    m_t3_pb_state5.clear();
    m_t3_pb_jac25.clear();
    m_t3_pb_qpre15.clear();
    m_t3_ift6_state5.clear();
    m_t3_ift6_cov15.clear();

    m_t4bi_s1_state5.clear();
    m_t4bi_s1_cov15.clear();

    m_cl_compact_id.clear();
    m_cl_wafer_hash.clear();
    m_cl_plane6.clear();
    m_cl_strip.clear();
    m_cl_strip_min.clear();
    m_cl_strip_max.clear();
    m_cl_width.clear();
    m_cl_time_bin.clear();
    m_cl_u_loc.clear();
    m_cl_x_g.clear();
    m_cl_y_g.clear();
    m_cl_z_g.clear();
    m_cl_truth_bc.clear();
    m_cl_truth_pdg.clear();
    m_cl_truth_p_gev.clear();
    m_cl_truth_origin.clear();
    m_cl_truth_prod_vz_mm.clear();
    m_cl_truth_n_part.clear();
}

StatusCode S233RichIftDumpAlg::ensureWaferFramesForIov(
    const FaserActsGeometryContext& fgctx,
    const Acts::GeometryContext& gctx,
    uint32_t iovId) {
    const auto itCache = m_iftPlaneZByIov.find(iovId);
    if (itCache != m_iftPlaneZByIov.end()) {
        if (itCache->second.first != fgctx.alignmentStore) {
            ATH_MSG_ERROR("FaserActsAlignmentStore pointer changed under identical run_iov_id="
                          << iovId << " — pass RunIovId=0 for multi-IOV runs so each IOV has its own key!");
            return StatusCode::FAILURE;
        }
        m_iftPlaneZMm = itCache->second.second;
        return StatusCode::SUCCESS;
    }

    const auto* tgTool = m_extrapolationTool->trackingGeometryTool();
    const auto idMap = tgTool ? tgTool->getIdentifierMap() : nullptr;
    const auto trkGeom = tgTool ? tgTool->trackingGeometry() : nullptr;
    const bool activeRotated = fgctx.geometryRotation;

    std::array<double, 6> zSum{0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    std::array<int, 6>    zCnt{0, 0, 0, 0, 0, 0};
    int nDumped = 0;
    int nFallback = 0;

    for (auto it = m_sctMgr->getDetectorElementBegin();
         it != m_sctMgr->getDetectorElementEnd(); ++it) {
        const TrackerDD::SiDetectorElement* detEl = *it;
        if (!detEl) continue;
        const Identifier wid = detEl->identify();
        const int st = m_sctId->station(wid);
        if (st != 0) continue;  // Station 0 = IFT (48 wafers = 3 layers x 8 modules x 2 sides)

        const int ly    = m_sctId->layer(wid);
        const int phiM  = m_sctId->phi_module(wid);
        const int etaM  = m_sctId->eta_module(wid);
        const int sd    = m_sctId->side(wid);
        const IdentifierHash whash = m_sctId->wafer_hash(wid);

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

        m_wf_run_iov_id       = static_cast<UInt_t>(iovId);
        m_wf_wafer_hash       = static_cast<UShort_t>(static_cast<unsigned int>(whash));
        m_wf_station          = static_cast<UChar_t>(st);
        m_wf_layer            = static_cast<UChar_t>(ly);
        m_wf_phi_mod          = static_cast<UChar_t>(phiM);
        m_wf_eta_mod          = static_cast<Char_t>(etaM);
        m_wf_side             = static_cast<UChar_t>(sd);
        m_wf_wafer_id64       = static_cast<ULong64_t>(wid.get_compact());
        for (int k = 0; k < 3; ++k) {
            m_wf_center_f[k] = ctr(k);
            m_wf_u_hat_f[k]  = uHat(k);
            m_wf_v_hat_f[k]  = vHat(k);
            m_wf_n_hat_f[k]  = nHat(k);
        }
        m_wf_half_width_u_mm  = static_cast<Float_t>(0.5 * detEl->width());
        m_wf_half_length_v_mm = static_cast<Float_t>(0.5 * detEl->length());
        m_wf_pitch_mm         = static_cast<Float_t>(detEl->phiPitch());

        m_waferTree->Fill();
        ++nDumped;

        const int p6 = 2 * ly + sd;
        if (p6 >= 0 && p6 < 6) {
            zSum[p6] += ctr.z();
            zCnt[p6] += 1;
        }
    }

    if (nFallback > 0) {
        ATH_MSG_WARNING("Wafer-frame dump for run_iov_id=" << iovId
                        << " fell back to DetectorStore transform on " << nFallback << " IFT wafer(s)!");
    }
    if (nDumped != 48) {
        ATH_MSG_ERROR("Expected exactly 48 IFT wafers for run_iov_id=" << iovId << ", dumped " << nDumped);
        return StatusCode::FAILURE;
    }

    std::array<double, 6> planeZ = m_iftPlaneZMm;
    for (int p6 = 0; p6 < 6; ++p6) {
        if (zCnt[p6] > 0) {
            planeZ[p6] = zSum[p6] / static_cast<double>(zCnt[p6]);
        }
    }
    m_iftPlaneZMm = planeZ;
    m_iftPlaneZByIov.emplace(iovId, std::make_pair(fgctx.alignmentStore, planeZ));

    ATH_MSG_INFO("Dumped " << nDumped << " aligned IFT wafer frames for run_iov_id=" << iovId
                 << "; side mean z_F [mm] = ["
                 << m_iftPlaneZMm[0] << ", " << m_iftPlaneZMm[1] << ", "
                 << m_iftPlaneZMm[2] << ", " << m_iftPlaneZMm[3] << ", "
                 << m_iftPlaneZMm[4] << ", " << m_iftPlaneZMm[5] << "]");
    return StatusCode::SUCCESS;
}

bool S233RichIftDumpAlg::checkNon3stCovSpd(
    const Trk::Track* trk,
    bool collRot,
    bool& outFrameViolation) const {
    using namespace Acts::UnitLiterals;
    outFrameViolation = false;
    if (!trk || !trk->trackStateOnSurfaces()) {
        return false;
    }
    const Trk::TrackParameters* bestTp = nullptr;
    Acts::Vector3 bestPosF = Acts::Vector3::Zero();
    Acts::Vector3 bestMomF = Acts::Vector3::Zero();
    double bestZF = std::numeric_limits<double>::max();
    for (const Trk::TrackStateOnSurface* tsos : *trk->trackStateOnSurfaces()) {
        if (!tsos || !tsos->type(Trk::TrackStateOnSurface::Measurement)) continue;
        const Trk::TrackParameters* tp = tsos->trackParameters();
        if (!tp || !tp->covariance()) continue;
        const auto* cot = dynamic_cast<const Tracker::FaserSCT_ClusterOnTrack*>(
            tsos->measurementOnTrack());
        if (!cot || m_sctId->station(cot->identify()) != 1) continue;
        const Acts::Vector3 posF = FaserActs::fromActiveFrame(tp->position(), collRot);
        const Acts::Vector3 momF = FaserActs::fromActiveFrame(tp->momentum(), collRot);
        if (posF.allFinite() && momF.allFinite() && posF.z() < bestZF) {
            bestZF = posF.z();
            bestTp = tp;
            bestPosF = posF;
            bestMomF = momF;
        }
    }
    if (!bestTp || !bestTp->covariance()) {
        return false;
    }
    const double pMeV = bestMomF.norm();
    if (!(std::isfinite(pMeV) && pMeV > 1.0e-3)) {
        return false;
    }
    const Acts::Vector3 dirF = bestMomF / pMeV;
    if (!(std::abs(dirF.z()) > 0.90 && bestPosF.z() > -50.0 && bestPosF.z() < 150.0)) {
        ATH_MSG_ERROR("FAIL-CLOSED St1 frame assertion failed in checkNon3stCovSpd (possible double-rotation!): "
                      << "posF=(" << bestPosF.x() << "," << bestPosF.y() << "," << bestPosF.z()
                      << ") dirF=(" << dirF.x() << "," << dirF.y() << "," << dirF.z()
                      << ") collRot=" << collRot);
        outFrameViolation = true;
        return false;
    }
    Mat5 cov = *bestTp->covariance();
    for (int i = 0; i < 5; ++i) cov(i, 4) /= 1_MeV;
    for (int i = 0; i < 5; ++i) cov(4, i) /= 1_MeV;
    return isSpd5x5(cov);
}

bool S233RichIftDumpAlg::extractBoundAtSt1(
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

    // Find upstream-most Measurement TSOS in Station 1 (smallest physical z_F).
    const Trk::TrackParameters* bestTp = nullptr;
    const Acts::Surface* bestWaferSurf = nullptr;
    Acts::Vector3 bestPosF = Acts::Vector3::Zero();
    Acts::Vector3 bestMomF = Acts::Vector3::Zero();
    double bestZF = std::numeric_limits<double>::max();

    for (const Trk::TrackStateOnSurface* tsos : *trk->trackStateOnSurfaces()) {
        if (!tsos) continue;
        if (!tsos->type(Trk::TrackStateOnSurface::Measurement)) continue;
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
        // 92edaf0d Option A path (matches KalmanFitterTool.cxx:848-878 verbatim!):
        // Persisted Trk::Track is in physical FASER coordinates with exact physical Athena
        // Trk::CurvilinearParameters 5x5 covariance; construct active-frame curvilinear surface
        // using activeRotated (NEVER collRot!).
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

    // Legacy pre-Option-A fallback (only if TrackCollectionRotated explicitly set to 1)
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

bool S233RichIftDumpAlg::propagateSt1ToS1Only(
    const EventContext& ctx,
    const Acts::GeometryContext& gctx,
    bool activeRotated,
    const Acts::BoundTrackParameters& st1Bound,
    double zMeasFaserMm,
    double outS1State[5],
    double outS1Cov15[15],
    bool& outS1CovSpd) const {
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
    return true;
}

bool S233RichIftDumpAlg::propagateSt1ToPbAndIft6(
    const EventContext& ctx,
    const Acts::GeometryContext& gctx,
    bool activeRotated,
    const Acts::BoundTrackParameters& st1Bound,
    double zMeasFaserMm,
    double outS1State[5],
    double outS1Cov15[15],
    double outPbState[5],
    double outPbJac25[25],
    double outPbQpre15[15],
    float outIft6State[30],
    float outIft6Cov15[90],
    bool& outS1CovSpd,
    bool& outIft6DiagOk) const {
    outS1CovSpd = false;
    outIft6DiagOk = false;
    std::fill_n(outS1State, 5, kNaND);
    std::fill_n(outS1Cov15, 15, kNaND);
    std::fill_n(outPbState, 5, kNaND);
    std::fill_n(outPbJac25, 25, kNaND);
    std::fill_n(outPbQpre15, 15, kNaND);
    std::fill_n(outIft6State, 30, kNaNF);
    std::fill_n(outIft6Cov15, 90, kNaNF);

    // 1. Propagate from upstream-most St1 curvilinear surface to canonical z_S1 = +9.36 mm plane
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

    // 2. Propagate backward from z_S1 to z_Pb+ = -1640.0 mm:
    //    (a) Material-free through Dipole 0 -> mean state x_Pb+ and C_Pb+^nomat
    //    (b) Material-included (Trigger + Dipole0 windows/air + Veto2) -> C_Pb+^mat
    //    -> Exact pre-Pb process noise Q_pre = PSD(C_Pb+^mat - C_Pb+^nomat)
    const double zPbPlus = m_zPbPlusMm.value();
    auto pbPlusSurf = FaserActs::makeTargetPlaneSurface(zPbPlus, activeRotated);

    auto optPbNoMat = m_extrapolationToolNoMat->propagate(
        ctx, *optS1, *pbPlusSurf, Acts::Direction::Backward);
    auto optPbMat = m_extrapolationTool->propagate(
        ctx, *optS1, *pbPlusSurf, Acts::Direction::Backward);
    if (!optPbNoMat.has_value() || !optPbNoMat->covariance().has_value() ||
        !optPbMat.has_value() || !optPbMat->covariance().has_value()) {
        return false;
    }

    Vec5 xPbNoMat = Vec5::Zero();
    Mat5 jPbNoMat = Mat5::Zero();
    Vec5 xPbMat = Vec5::Zero();
    Mat5 jPbMat = Mat5::Zero();
    if (!actsTargetPlaneToFaserPlanar(*optPbNoMat, gctx, activeRotated, xPbNoMat, jPbNoMat) ||
        !actsTargetPlaneToFaserPlanar(*optPbMat, gctx, activeRotated, xPbMat, jPbMat)) {
        return false;
    }

    const Mat5 covPbNoMat = jPbNoMat * optPbNoMat->covariance()->topLeftCorner<5, 5>() * jPbNoMat.transpose();
    const Mat5 covPbMat   = jPbMat   * optPbMat->covariance()->topLeftCorner<5, 5>()   * jPbMat.transpose();
    if (!covPbNoMat.allFinite() || !covPbMat.allFinite()) {
        return false;
    }
    Mat5 qPre = Mat5::Zero();
    if (!projectSymPsd5x5(covPbMat - covPbNoMat, qPre)) {
        return false;
    }

    // 3. Exact 5x5 Dipole-0 transport Jacobian J_{1->Pb+} via central finite differences
    std::array<double, 5> deltas = {1.0e-2, 1.0e-2, 1.0e-4, 1.0e-4, 1.0e-5};
    if (std::abs(xS1(4) + deltas[4]) < 1.0e-7 || std::abs(xS1(4) - deltas[4]) < 1.0e-7) {
        deltas[4] = (std::abs(xS1(4)) > 4.0e-7) ? (0.25 * std::abs(xS1(4))) : 2.5e-5;
    }

    Mat5 jacDip0 = Mat5::Zero();
    for (int col = 0; col < 5; ++col) {
        Vec5 xPlus = xS1;
        Vec5 xMinus = xS1;
        xPlus(col)  += deltas[col];
        xMinus(col) -= deltas[col];
        if (col == 4 && (std::abs(xPlus(4)) < 1.0e-8 || std::abs(xMinus(4)) < 1.0e-8)) {
            return false;
        }

        const auto bpPlus  = faserPlanarToActsTargetBound(s1Surf, gctx, activeRotated, xPlus, zS1);
        const auto bpMinus = faserPlanarToActsTargetBound(s1Surf, gctx, activeRotated, xMinus, zS1);

        auto resPlus = m_extrapolationToolNoMat->propagate(
            ctx, bpPlus, *pbPlusSurf, Acts::Direction::Backward);
        auto resMinus = m_extrapolationToolNoMat->propagate(
            ctx, bpMinus, *pbPlusSurf, Acts::Direction::Backward);
        if (!resPlus.has_value() || !resMinus.has_value()) {
            return false;
        }
        Vec5 yPlus = Vec5::Zero();
        Vec5 yMinus = Vec5::Zero();
        Mat5 jTmp = Mat5::Zero();
        if (!actsTargetPlaneToFaserPlanar(*resPlus, gctx, activeRotated, yPlus, jTmp) ||
            !actsTargetPlaneToFaserPlanar(*resMinus, gctx, activeRotated, yMinus, jTmp)) {
            return false;
        }
        jacDip0.col(col) = (yPlus - yMinus) / (2.0 * deltas[col]);
    }
    if (!jacDip0.allFinite()) {
        return false;
    }

    // Steps 1-3 succeeded: commit S1, Pb+, J_{1->Pb+}, and Q_pre outputs!
    for (int i = 0; i < 5; ++i) {
        outS1State[i] = xS1(i);
        outPbState[i] = xPbNoMat(i);
    }
    packSym5ToUpper15(covS1Planar, outS1Cov15);
    packSym5ToUpper15(qPre, outPbQpre15);
    for (int r = 0; r < 5; ++r) {
        for (int c = 0; c < 5; ++c) {
            outPbJac25[r * 5 + c] = jacDip0(r, c);
        }
    }

    // 4. Diagnostic material-included backward propagation (decoupled from Steps 1-3 validity!):
    //    z_Pb+ (-1640) -> z_Pb- (-1750, crossing 17.82 X0 Pb radiator) -> all 6 IFT side planes.
    auto pbMinusSurf = FaserActs::makeTargetPlaneSurface(m_zPbMinusMm.value(), activeRotated);
    auto optPbMinus = m_extrapolationTool->propagate(
        ctx, *optPbMat, *pbMinusSurf, Acts::Direction::Backward);
    if (!optPbMinus.has_value() || !optPbMinus->covariance().has_value()) {
        return true;  // Steps 1-3 valid; outIft6DiagOk stays false
    }

    std::array<int, 6> planeOrder = {0, 1, 2, 3, 4, 5};
    std::sort(planeOrder.begin(), planeOrder.end(), [&](int a, int b) {
        return m_iftPlaneZMm[a] > m_iftPlaneZMm[b];  // descending z_F: upstream-going
    });

    Acts::BoundTrackParameters curBound(*optPbMinus);
    double curZ = m_zPbMinusMm.value();
    bool allIftOk = true;
    for (int p6 : planeOrder) {
        const double targetZ = m_iftPlaneZMm[p6];
        auto iftSurf = FaserActs::makeTargetPlaneSurface(targetZ, activeRotated);
        const Acts::Direction stepDir =
            (targetZ <= curZ) ? Acts::Direction::Backward : Acts::Direction::Forward;
        auto optNext = m_extrapolationTool->propagate(ctx, curBound, *iftSurf, stepDir);
        if (!optNext.has_value() || !optNext->covariance().has_value()) {
            allIftOk = false;
            break;
        }
        Vec5 xIft = Vec5::Zero();
        Mat5 jIft = Mat5::Zero();
        if (!actsTargetPlaneToFaserPlanar(*optNext, gctx, activeRotated, xIft, jIft)) {
            allIftOk = false;
            break;
        }
        const Mat5 covIft = jIft * optNext->covariance()->topLeftCorner<5, 5>() * jIft.transpose();
        if (!covIft.allFinite()) {
            allIftOk = false;
            break;
        }
        for (int k = 0; k < 5; ++k) {
            outIft6State[p6 * 5 + k] = static_cast<float>(xIft(k));
        }
        packSym5ToUpper15F(covIft, &outIft6Cov15[p6 * 15]);

        curBound = *optNext;
        curZ = targetZ;
    }
    outIft6DiagOk = allIftOk;
    return true;
}

void S233RichIftDumpAlg::computeTrackTruthSplit(
    const Trk::Track* trk,
    const TrackerSimDataCollection* sdoMap,
    const std::unordered_map<int32_t, TruthParticleInfo>& truthMap,
    int32_t& outBcS123, int32_t& outPdgS123, float& outPurS123,
    int32_t& outBcSt0,  int32_t& outPdgSt0,  float& outPurSt0) const {
    outBcS123 = 0; outPdgS123 = 0; outPurS123 = 0.0f;
    outBcSt0  = 0; outPdgSt0  = 0; outPurSt0  = 0.0f;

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
                               int32_t& bcOut, int32_t& pdgOut, float& purOut) {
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
        const auto tit = truthMap.find(bestBc);
        if (tit != truthMap.end()) {
            pdgOut = tit->second.pdgId;
        }
    };

    resolveDominant(cntS123, nClS123, outBcS123, outPdgS123, outPurS123);
    resolveDominant(cntSt0,  nClSt0,  outBcSt0,  outPdgSt0,  outPurSt0);
}

StatusCode S233RichIftDumpAlg::execute() {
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
        ATH_MSG_ERROR("GeometryRotation mismatch: S233RichIftDumpAlg.GeometryRotation="
                      << m_rotated.value() << " != FaserActsGeometryContext.geometryRotation="
                      << fgctx.geometryRotation);
        return StatusCode::FAILURE;
    }
    const bool activeRotated = fgctx.geometryRotation;

    const uint32_t runNum = static_cast<uint32_t>(eiHandle->runNumber());
    const uint64_t evNum  = static_cast<uint64_t>(eiHandle->eventNumber());
    const uint32_t iovId  = (m_runIovId.value() > 0u) ? m_runIovId.value() : runNum;

    ATH_CHECK(ensureWaferFramesForIov(fgctx, gctx, iovId));

    clearEventBuffers();
    m_ev_run        = static_cast<UInt_t>(runNum);
    m_ev_event_id   = static_cast<ULong64_t>(evNum);
    m_ev_run_iov_id = static_cast<UInt_t>(iovId);
    m_ev_is_mc      = m_isMC.value() ? 1u : 0u;

    uint32_t evFlags = 0u;
    if (m_isMC.value())                evFlags |= kFlagIsMC;
    if (m_alignedS233.value())         evFlags |= kFlagAlignedS233;
    if (m_isCleanAlignmentRaw.value()) evFlags |= kFlagIsCleanAlignRaw;

    // Optional MC truth lookup table (SCT_SDO_Map + TruthParticles with parent lineage & prodVtx)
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
            for (const xAOD::TruthParticle* tp : *truthHandle) {
                if (!tp) continue;
                const double tpx = static_cast<double>(tp->px());
                const double tpy = static_cast<double>(tp->py());
                const double tpz = static_cast<double>(tp->pz());
                const double pMeV = std::sqrt(tpx * tpx + tpy * tpy + tpz * tpz);
                const float prodVzMm = tp->prodVtx() ? static_cast<float>(tp->prodVtx()->z()) : kNaNF;
                int32_t parentPdg = 0;
                if (tp->nParents() > 0 && tp->parent(0) != nullptr) {
                    parentPdg = static_cast<int32_t>(tp->parent(0)->pdgId());
                }
                truthMap[static_cast<int32_t>(tp->barcode())] = TruthParticleInfo{
                    static_cast<int32_t>(tp->pdgId()),
                    static_cast<float>(pMeV * 1.0e-3),
                    static_cast<float>(tp->pz() * 1.0e-3),
                    prodVzMm,
                    parentPdg};
            }
        }
    }

    // -----------------------------------------------------------------------
    // Block B, Block C (CKF_3ST), and Block C2 (CKF_4ST_Bi)
    // -----------------------------------------------------------------------
    struct TrackCandidate {
        const Trk::Track* trk{nullptr};
        double pz0{0.0};
        double p0{0.0}, px0{0.0}, py0{0.0};
        double x0{0.0}, y0{0.0}, z0{0.0};
        double x1{0.0}, y1{0.0}, z1{0.0};
        float chi2{kNaNF}, ndof{kNaNF};
        float rMaxS123{kNaNF}, rMaxAll{kNaNF};
        int8_t charge{0};
        int8_t isFwd{-1};
        uint16_t nMeas{0u};
        uint8_t nLayers{0u};
        uint8_t nHitsSt0{0u};
        uint8_t nPlanesSt0{0u};
        uint8_t st0NOutliers{0u};
        uint8_t st0NHoles{0u};
        uint32_t hitSet{0u};
        std::vector<uint64_t> s123Ids;
        std::vector<uint64_t> st0Ids;
    };

    const auto& keys = m_trackKeys.value();
    const auto& rotFlags = m_trackCollRotated.value();
    const int maxTrk = std::max(1, m_maxTracksPerColl.value());

    int32_t leadSignalMuBc3st = 0;
    int32_t leadSignalMuBc4bi = 0;

    for (size_t collId = 0u; collId < keys.size() && collId < 5u; ++collId) {
        std::string sgKey = keys[collId];
        const TrackCollection* tc = nullptr;
        if (evtStore()->contains<TrackCollection>(sgKey)) {
            if (evtStore()->retrieve(tc, sgKey).isFailure()) {
                tc = nullptr;
            }
        } else if (collId == 1u && !m_origFallbackKey.value().empty() &&
                   evtStore()->contains<TrackCollection>(m_origFallbackKey.value())) {
            sgKey = m_origFallbackKey.value();
            if (evtStore()->retrieve(tc, sgKey).isFailure()) {
                tc = nullptr;
            }
        }
        if (!tc || tc->empty()) {
            continue;
        }

        // Strict Option A separation: collRot defaults to false for all 92edaf0d TrackCollections;
        // activeRotated is ALWAYS passed to ACTS surface construction & extrapolation!
        const bool collRot = (collId < rotFlags.size()) ? (rotFlags[collId] != 0 && activeRotated) : false;
        const bool isMergeColl = (collId == 0u || collId == 4u);

        std::vector<TrackCandidate> cands;
        cands.reserve(tc->size());

        for (const Trk::Track* trk : *tc) {
            if (!trk || !trk->trackParameters() || trk->trackParameters()->empty()) {
                continue;
            }

            std::array<bool, 4> stSeen{false, false, false, false};
            std::array<bool, 12> layerSeen{};
            uint32_t hitSet = 0u;
            std::vector<uint64_t> s123Ids;
            std::vector<uint64_t> st0Ids;
            uint16_t nMeas = 0u;

            if (trk->measurementsOnTrack()) {
                nMeas = static_cast<uint16_t>(std::min<size_t>(trk->measurementsOnTrack()->size(), 65535u));
                s123Ids.reserve(18u);
                st0Ids.reserve(6u);
                for (const Trk::MeasurementBase* meas : *trk->measurementsOnTrack()) {
                    const auto* cot = dynamic_cast<const Tracker::FaserSCT_ClusterOnTrack*>(meas);
                    if (!cot) continue;
                    const Identifier cid = cot->identify();
                    const int st = m_sctId->station(cid);
                    const int ly = m_sctId->layer(cid);
                    const int sd = m_sctId->side(cid);
                    if (st >= 0 && st <= 3 && ly >= 0 && ly <= 2 && sd >= 0 && sd <= 1) {
                        stSeen[st] = true;
                        layerSeen[st * 3 + ly] = true;
                        hitSet |= (1u << (23 - (st * 6 + ly * 2 + sd)));
                        const uint64_t compact = static_cast<uint64_t>(cid.get_compact());
                        if (st == 0) st0Ids.push_back(compact);
                        else         s123Ids.push_back(compact);
                    }
                }
            }

            if (!(stSeen[1] && stSeen[2] && stSeen[3])) {
                continue;
            }

            // Schema 23301: count Station-0 Outlier (enum==5) and Hole (enum==6) TSOSs
            unsigned int nOutSt0 = 0u;
            unsigned int nHoleSt0 = 0u;
            if (trk->trackStateOnSurfaces()) {
                for (const Trk::TrackStateOnSurface* tsos : *trk->trackStateOnSurfaces()) {
                    if (!tsos) continue;
                    const bool isOutlier = tsos->type(Trk::TrackStateOnSurface::Outlier);
                    const bool isHole    = tsos->type(Trk::TrackStateOnSurface::Hole);
                    if (!isOutlier && !isHole) continue;

                    // Skip CreateTrkTrackTool synthetic target-surface fittedParamsState (Hole, chi2=-99, ndof=0)
                    // so forward 4ST tracks do not accumulate a spurious +1 Station-0 hole!
                    if (isHole && !isOutlier && !tsos->measurementOnTrack() &&
                        tsos->fitQualityOnSurface().chiSquared() < -50.0) {
                        continue;
                    }

                    bool inSt0 = false;
                    bool stationResolved = false;
                    if (tsos->measurementOnTrack()) {
                        const auto* cot = dynamic_cast<const Tracker::FaserSCT_ClusterOnTrack*>(
                            tsos->measurementOnTrack());
                        if (cot) {
                            inSt0 = (m_sctId->station(cot->identify()) == 0);
                            stationResolved = true;
                        }
                    }
                    if (!stationResolved) {
                        if (tsos->trackParameters()) {
                            const Acts::Vector3 pF = FaserActs::fromActiveFrame(
                                tsos->trackParameters()->position(), collRot);
                            if (pF.allFinite() && pF.z() < kSt0TsosZCutMm) {
                                inSt0 = true;
                            }
                        } else if (tsos->measurementOnTrack()) {
                            const Acts::Vector3 sF = tsos->measurementOnTrack()->associatedSurface().center();
                            if (sF.allFinite() && sF.z() < kSt0TsosZCutMm) {
                                inSt0 = true;
                            }
                        }
                    }
                    if (inSt0) {
                        if (isOutlier) ++nOutSt0;
                        if (isHole)    ++nHoleSt0;
                    }
                }
            }

            std::sort(s123Ids.begin(), s123Ids.end());
            s123Ids.erase(std::unique(s123Ids.begin(), s123Ids.end()), s123Ids.end());
            std::sort(st0Ids.begin(), st0Ids.end());
            st0Ids.erase(std::unique(st0Ids.begin(), st0Ids.end()), st0Ids.end());

            double rMaxAll = -1.0;
            double rMaxS123 = -1.0;
            for (const Trk::TrackParameters* tp : *trk->trackParameters()) {
                if (!tp) continue;
                const Acts::Vector3 pF = FaserActs::fromActiveFrame(tp->position(), collRot);
                const double r = std::hypot(pF.x(), pF.y());
                if (r > rMaxAll) rMaxAll = r;
                if (pF.z() >= kIftZCutMm && r > rMaxS123) rMaxS123 = r;
            }

            const Trk::TrackParameters* tpUp = trk->trackParameters()->front();
            const Trk::TrackParameters* tpDn = trk->trackParameters()->back();
            if (!tpUp || !tpDn) continue;

            const Acts::Vector3 pos0F = FaserActs::fromActiveFrame(tpUp->position(), collRot);
            const Acts::Vector3 mom0F = FaserActs::fromActiveFrame(tpUp->momentum() * 1.0e-3, collRot);
            const Acts::Vector3 pos1F = FaserActs::fromActiveFrame(tpDn->position(), collRot);
            if (!std::isfinite(mom0F.z())) continue;

            TrackCandidate c{};
            c.trk = trk;
            c.px0 = mom0F.x();
            c.py0 = mom0F.y();
            c.pz0 = mom0F.z();
            c.p0  = mom0F.norm();
            c.x0  = pos0F.x();
            c.y0  = pos0F.y();
            c.z0  = pos0F.z();
            c.x1  = pos1F.x();
            c.y1  = pos1F.y();
            c.z1  = pos1F.z();
            c.rMaxS123 = (rMaxS123 >= 0.0) ? static_cast<float>(rMaxS123) : kNaNF;
            c.rMaxAll  = (rMaxAll  >= 0.0) ? static_cast<float>(rMaxAll)  : kNaNF;
            c.charge   = static_cast<int8_t>(std::lround(tpUp->charge()));
            c.nMeas    = nMeas;
            c.hitSet   = hitSet;
            c.nLayers  = static_cast<uint8_t>(std::count(layerSeen.begin(), layerSeen.end(), true));
            c.st0NOutliers = static_cast<uint8_t>(std::min<unsigned int>(nOutSt0, 255u));
            c.st0NHoles    = static_cast<uint8_t>(std::min<unsigned int>(nHoleSt0, 255u));

            const uint32_t s0Mask = (hitSet >> 18) & 0x3Fu;
            c.nHitsSt0 = static_cast<uint8_t>(__builtin_popcount(s0Mask));
            const uint32_t plMask = ((s0Mask & 0x30u) ? 1u : 0u) |
                                    ((s0Mask & 0x0Cu) ? 2u : 0u) |
                                    ((s0Mask & 0x03u) ? 4u : 0u);
            c.nPlanesSt0 = static_cast<uint8_t>(__builtin_popcount(plMask));

            if (trk->fitQuality()) {
                c.chi2 = static_cast<float>(trk->fitQuality()->chiSquared());
                c.ndof = static_cast<float>(trk->fitQuality()->numberDoF());
            }

            if (isMergeColl) {
                const auto fitter = trk->info().trackFitter();
                if (fitter == Trk::TrackInfo::KalmanFitter) c.isFwd = 1;
                else if (fitter == Trk::TrackInfo::Unknown) c.isFwd = 0;
                else                                        c.isFwd = -1;
            } else if (collId == 2u) {
                c.isFwd = 1;
            } else if (collId == 3u) {
                c.isFwd = 0;
            } else {
                c.isFwd = (sgKey.find("Backward") != std::string::npos) ? 0 : 1;
            }

            c.s123Ids = std::move(s123Ids);
            c.st0Ids  = std::move(st0Ids);
            cands.push_back(std::move(c));
        }

        if (cands.empty()) continue;

        std::sort(cands.begin(), cands.end(), [](const TrackCandidate& a, const TrackCandidate& b) {
            return a.pz0 > b.pz0;
        });
        if (static_cast<int>(cands.size()) > maxTrk) {
            cands.resize(static_cast<size_t>(maxTrk));
        }

        if (collId == 0u) evFlags |= kFlagHas3R16;
        if (collId == 1u) evFlags |= kFlagHasOrig3ST;
        if (collId == 2u) evFlags |= kFlagHas4STFwd;
        if (collId == 3u) evFlags |= kFlagHas4STBwd;
        if (collId == 4u) evFlags |= (kFlagHas4STBi | kFlagHas4R16);

        for (size_t rank = 0u; rank < cands.size(); ++rank) {
            const TrackCandidate& c = cands[rank];

            uint8_t covPd = 0u;
            bool frameViolation = false;
            if (collId == 0u) {
                // CKF_3ST: Option A curvilinear reconstruction + ACTS backward propagation
                // CRITICAL: activeRotated (NEVER collRot!) is passed to ACTS geometry & extrapolation!
                std::optional<Acts::BoundTrackParameters> st1Bound;
                double zMeasF = kNaND;
                bool waferSpd = false;
                double s1State[5], s1Cov15[15], pbState[5], pbJac25[25], pbQpre15[15];
                float ift6State[30], ift6Cov15[90];
                bool s1Spd = false;
                bool ift6Ok = false;

                bool steps13Ok = extractBoundAtSt1(
                    gctx, activeRotated, collRot, c.trk, st1Bound, zMeasF, waferSpd, frameViolation);
                if (frameViolation) {
                    return StatusCode::FAILURE;
                }
                if (steps13Ok && st1Bound.has_value()) {
                    steps13Ok = propagateSt1ToPbAndIft6(
                        ctx, gctx, activeRotated, *st1Bound, zMeasF,
                        s1State, s1Cov15, pbState, pbJac25, pbQpre15,
                        ift6State, ift6Cov15, s1Spd, ift6Ok);
                } else {
                    std::fill_n(s1State, 5, kNaND);
                    std::fill_n(s1Cov15, 15, kNaND);
                    std::fill_n(pbState, 5, kNaND);
                    std::fill_n(pbJac25, 25, kNaND);
                    std::fill_n(pbQpre15, 15, kNaND);
                    std::fill_n(ift6State, 30, kNaNF);
                    std::fill_n(ift6Cov15, 90, kNaNF);
                }

                if (steps13Ok && waferSpd && s1Spd) {
                    covPd = 1u;
                    ++m_n3stTracksExtrapOk;
                    if (!ift6Ok) {
                        ++m_n3stIft6DiagFail;
                    }
                } else {
                    ++m_n3stTracksExtrapFail;
                }

                m_t3_s1_state5.insert(m_t3_s1_state5.end(), s1State, s1State + 5);
                m_t3_s1_cov15.insert(m_t3_s1_cov15.end(), s1Cov15, s1Cov15 + 15);
                m_t3_pb_state5.insert(m_t3_pb_state5.end(), pbState, pbState + 5);
                m_t3_pb_jac25.insert(m_t3_pb_jac25.end(), pbJac25, pbJac25 + 25);
                m_t3_pb_qpre15.insert(m_t3_pb_qpre15.end(), pbQpre15, pbQpre15 + 15);
                m_t3_ift6_state5.insert(m_t3_ift6_state5.end(), ift6State, ift6State + 30);
                m_t3_ift6_cov15.insert(m_t3_ift6_cov15.end(), ift6Cov15, ift6Cov15 + 90);
            } else if (collId == 4u) {
                // CKF_4ST_Bi (Block C2): exact Option A state & cov transported to z_S1 = +9.36 mm
                std::optional<Acts::BoundTrackParameters> st1Bound;
                double zMeasF = kNaND;
                bool waferSpd = false;
                double s1State[5], s1Cov15[15];
                bool s1Spd = false;

                bool s1Ok = extractBoundAtSt1(
                    gctx, activeRotated, collRot, c.trk, st1Bound, zMeasF, waferSpd, frameViolation);
                if (frameViolation) {
                    return StatusCode::FAILURE;
                }
                if (s1Ok && st1Bound.has_value()) {
                    s1Ok = propagateSt1ToS1Only(
                        ctx, gctx, activeRotated, *st1Bound, zMeasF, s1State, s1Cov15, s1Spd);
                } else {
                    std::fill_n(s1State, 5, kNaND);
                    std::fill_n(s1Cov15, 15, kNaND);
                }

                if (s1Ok && waferSpd && s1Spd) {
                    covPd = 1u;
                    ++m_n4biTracksExtrapOk;
                } else {
                    ++m_n4biTracksExtrapFail;
                }

                m_t4bi_s1_state5.insert(m_t4bi_s1_state5.end(), s1State, s1State + 5);
                m_t4bi_s1_cov15.insert(m_t4bi_s1_cov15.end(), s1Cov15, s1Cov15 + 15);
            } else {
                // Orig_3ST / CKF_4ST_Fwd / CKF_4ST_Bwd: verify St1 frame & SPD covariance
                if (checkNon3stCovSpd(c.trk, collRot, frameViolation)) {
                    covPd = 1u;
                }
                if (frameViolation) {
                    return StatusCode::FAILURE;
                }
            }

            int32_t bc123 = 0, pdg123 = 0, bc0 = 0, pdg0 = 0;
            float pur123 = 0.0f, pur0 = 0.0f;
            if (m_isMC.value()) {
                computeTrackTruthSplit(
                    c.trk, sdoMap, truthMap, bc123, pdg123, pur123, bc0, pdg0, pur0);
                if (rank == 0u && std::abs(pdg123) == 13 && bc123 != 0) {
                    if (collId == 0u) leadSignalMuBc3st = bc123;
                    if (collId == 4u) leadSignalMuBc4bi = bc123;
                }
            }

            m_trk_coll.push_back(static_cast<UChar_t>(collId));
            m_trk_rank.push_back(static_cast<UChar_t>(rank));
            m_trk_charge.push_back(static_cast<Char_t>(c.charge));
            m_trk_is_fwd.push_back(static_cast<Char_t>(c.isFwd));
            m_trk_n_meas.push_back(static_cast<UShort_t>(c.nMeas));
            m_trk_n_layers.push_back(static_cast<UChar_t>(c.nLayers));
            m_trk_n_hits_st0.push_back(static_cast<UChar_t>(c.nHitsSt0));
            m_trk_n_planes_st0.push_back(static_cast<UChar_t>(c.nPlanesSt0));
            m_trk_st0_n_outliers.push_back(static_cast<UChar_t>(c.st0NOutliers));
            m_trk_st0_n_holes.push_back(static_cast<UChar_t>(c.st0NHoles));
            m_trk_hit_set.push_back(static_cast<UInt_t>(c.hitSet));
            m_trk_cov_pd.push_back(static_cast<UChar_t>(covPd));
            m_trk_p0.push_back(static_cast<Float_t>(c.p0));
            m_trk_px0.push_back(static_cast<Float_t>(c.px0));
            m_trk_py0.push_back(static_cast<Float_t>(c.py0));
            m_trk_pz0.push_back(static_cast<Float_t>(c.pz0));
            m_trk_x0.push_back(static_cast<Float_t>(c.x0));
            m_trk_y0.push_back(static_cast<Float_t>(c.y0));
            m_trk_z0.push_back(static_cast<Float_t>(c.z0));
            m_trk_x1.push_back(static_cast<Float_t>(c.x1));
            m_trk_y1.push_back(static_cast<Float_t>(c.y1));
            m_trk_z1.push_back(static_cast<Float_t>(c.z1));
            m_trk_chi2.push_back(static_cast<Float_t>(c.chi2));
            m_trk_ndof.push_back(static_cast<Float_t>(c.ndof));
            m_trk_r_max_s123.push_back(static_cast<Float_t>(c.rMaxS123));
            m_trk_r_max_all.push_back(static_cast<Float_t>(c.rMaxAll));

            m_trk_s123_off.push_back(static_cast<Int_t>(m_trk_s123_ids.size()));
            m_trk_s123_len.push_back(static_cast<UChar_t>(std::min<size_t>(c.s123Ids.size(), 255u)));
            for (uint64_t cid : c.s123Ids) {
                m_trk_s123_ids.push_back(static_cast<ULong64_t>(cid));
            }

            m_trk_st0_off.push_back(static_cast<Int_t>(m_trk_st0_ids.size()));
            m_trk_st0_len.push_back(static_cast<UChar_t>(std::min<size_t>(c.st0Ids.size(), 255u)));
            for (uint64_t cid : c.st0Ids) {
                m_trk_st0_ids.push_back(static_cast<ULong64_t>(cid));
            }

            m_trk_truth_bc_s123.push_back(static_cast<Int_t>(bc123));
            m_trk_truth_pdg_s123.push_back(static_cast<Int_t>(pdg123));
            m_trk_truth_pur_s123.push_back(static_cast<Float_t>(pur123));
            m_trk_truth_bc_st0.push_back(static_cast<Int_t>(bc0));
            m_trk_truth_pdg_st0.push_back(static_cast<Int_t>(pdg0));
            m_trk_truth_pur_st0.push_back(static_cast<Float_t>(pur0));
        }
    }

    m_ev_flags_s233 = static_cast<UInt_t>(evFlags);
    const int32_t leadSignalMuBc = (leadSignalMuBc3st != 0) ? leadSignalMuBc3st : leadSignalMuBc4bi;

    // -----------------------------------------------------------------------
    // Block D: ALL Station-0 (IFT) Clusters in SCT_ClusterContainer
    // -----------------------------------------------------------------------
    SG::ReadHandle<Tracker::FaserSCT_ClusterContainer> clCont(m_clusterKey, ctx);
    if (clCont.isValid()) {
        for (const Tracker::FaserSCT_ClusterCollection* coll : *clCont) {
            if (!coll) continue;
            if (m_sctId->station(coll->identify()) != 0) continue;

            for (const Tracker::FaserSCT_Cluster* cl : *coll) {
                if (!cl) continue;
                const Identifier cid = cl->identify();
                const int ly = m_sctId->layer(cid);
                const int sd = m_sctId->side(cid);
                const int strip = std::max(0, m_sctId->strip(cid));
                const Identifier wid = m_sctId->wafer_id(cid);
                const IdentifierHash whash = m_sctId->wafer_hash(wid);

                const Amg::Vector2D loc = cl->localPosition();
                const Amg::Vector3D glob = cl->globalPosition();
                const auto& rdoList = cl->rdoList();
                const size_t width = rdoList.size();

                int stripMin = strip;
                int stripMax = strip;
                if (!rdoList.empty()) {
                    stripMin = std::numeric_limits<int>::max();
                    stripMax = std::numeric_limits<int>::min();
                    for (const Identifier& rdoId : rdoList) {
                        const int sIdx = std::max(0, m_sctId->strip(rdoId));
                        if (sIdx < stripMin) stripMin = sIdx;
                        if (sIdx > stripMax) stripMax = sIdx;
                    }
                    if (stripMin > stripMax) {
                        stripMin = strip;
                        stripMax = strip;
                    }
                }

                int32_t domBc = 0;
                int32_t domPdg = 0;
                float domPGeV = 0.0f;
                float domPzGeV = 0.0f;
                float domProdVzMm = kNaNF;
                int32_t domParentPdg = 0;
                uint8_t domOrigin = 0u;
                uint8_t nTruthPart = 0u;

                if (m_isMC.value() && sdoMap) {
                    std::unordered_map<int32_t, float> depCharge;
                    for (const Identifier& rdoId : rdoList) {
                        const auto it = sdoMap->find(rdoId);
                        if (it == sdoMap->end()) continue;
                        for (const TrackerSimData::Deposit& dep : it->second.getdeposits()) {
                            const int32_t bc = static_cast<int32_t>(dep.first.barcode());
                            if (bc == 0) continue;
                            depCharge[bc] += dep.second;
                        }
                    }
                    nTruthPart = static_cast<uint8_t>(std::min<size_t>(depCharge.size(), 255u));
                    float bestQ = -std::numeric_limits<float>::infinity();
                    for (const auto& kv : depCharge) {
                        if (kv.second > bestQ || (kv.second == bestQ && kv.first < domBc)) {
                            bestQ = kv.second;
                            domBc = kv.first;
                        }
                    }
                    if (domBc != 0) {
                        const auto tit = truthMap.find(domBc);
                        if (tit != truthMap.end()) {
                            domPdg       = tit->second.pdgId;
                            domPGeV      = tit->second.pGeV;
                            domPzGeV     = tit->second.pzGeV;
                            domProdVzMm  = tit->second.prodVzMm;
                            domParentPdg = tit->second.parentPdg;
                        }
                        domOrigin = classifyClusterTruthOrigin(
                            domBc, leadSignalMuBc, domPdg, domPGeV, domPzGeV, domProdVzMm, domParentPdg);
                    }
                }

                m_cl_compact_id.push_back(static_cast<ULong64_t>(cid.get_compact()));
                m_cl_wafer_hash.push_back(static_cast<UShort_t>(static_cast<unsigned int>(whash)));
                m_cl_plane6.push_back(static_cast<UChar_t>(2 * ly + sd));
                m_cl_strip.push_back(static_cast<UShort_t>(strip));
                m_cl_strip_min.push_back(static_cast<UShort_t>(stripMin));
                m_cl_strip_max.push_back(static_cast<UShort_t>(stripMax));
                m_cl_width.push_back(static_cast<UChar_t>(std::min<size_t>(width, 255u)));
                m_cl_time_bin.push_back(static_cast<UShort_t>(cl->hitsInThirdTimeBin()));
                m_cl_u_loc.push_back(static_cast<Float_t>(loc.x()));
                m_cl_x_g.push_back(static_cast<Float_t>(glob.x()));
                m_cl_y_g.push_back(static_cast<Float_t>(glob.y()));
                m_cl_z_g.push_back(static_cast<Float_t>(glob.z()));
                m_cl_truth_bc.push_back(static_cast<Int_t>(domBc));
                m_cl_truth_pdg.push_back(static_cast<Int_t>(domPdg));
                m_cl_truth_p_gev.push_back(static_cast<Float_t>(domPGeV));
                m_cl_truth_origin.push_back(static_cast<UChar_t>(domOrigin));
                m_cl_truth_prod_vz_mm.push_back(static_cast<Float_t>(domProdVzMm));
                m_cl_truth_n_part.push_back(static_cast<UChar_t>(nTruthPart));
            }
        }
    }

    m_eventTree->Fill();
    ++m_nEventsDumped;
    return StatusCode::SUCCESS;
}

StatusCode S233RichIftDumpAlg::finalize() {
    ATH_MSG_INFO("S233RichIftDumpAlg finalize: dumped " << m_nEventsDumped
                 << " events, unique IOV wafer sets=" << m_iftPlaneZByIov.size()
                 << ", 3ST ACTS extrap ok=" << m_n3stTracksExtrapOk
                 << ", fail=" << m_n3stTracksExtrapFail
                 << ", ift6_diag_fail=" << m_n3stIft6DiagFail
                 << ", 4ST_Bi S1 extrap ok=" << m_n4biTracksExtrapOk
                 << ", fail=" << m_n4biTracksExtrapFail);
    if (m_outTFile && m_outTFile->IsOpen()) {
        TDirectory::TContext dirGuard(m_outTFile.get());
        if (m_waferTree) m_waferTree->Write("", TObject::kOverwrite);
        if (m_eventTree) m_eventTree->Write("", TObject::kOverwrite);
        m_outTFile->Close();
    }
    m_outTFile.reset();
    m_waferTree = nullptr;
    m_eventTree = nullptr;
    return StatusCode::SUCCESS;
}

DECLARE_COMPONENT(S233RichIftDumpAlg)
