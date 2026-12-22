#ifndef S232RICHIFTDUMP_S232RICHIFTDUMPALG_H
#define S232RICHIFTDUMP_S232RICHIFTDUMPALG_H

// Include GeoPrimitives BEFORE any Acts/Eigen header so ATLAS's EIGEN_MATRIXBASE_PLUGIN
// (.unit(), .perp(), .phi(), .theta(), .mag()) is registered before Eigen/Core is parsed!
#include "GeoPrimitives/GeoPrimitives.h"

#include "AthenaBaseComps/AthAlgorithm.h"
#include "Gaudi/Property.h"
#include "GaudiKernel/EventContext.h"
#include "GaudiKernel/ToolHandle.h"
#include "StoreGate/ReadHandleKey.h"

#include "TrackerPrepRawData/FaserSCT_ClusterContainer.h"
#include "TrackerSimData/TrackerSimDataCollection.h"
#include "TrkTrack/TrackCollection.h"
#include "xAODEventInfo/EventInfo.h"
#include "xAODTruth/TruthParticleContainer.h"

#include "Acts/EventData/TrackParameters.hpp"
#include "Acts/Geometry/GeometryContext.hpp"
#include "FaserActsGeometryInterfaces/IFaserActsExtrapolationTool.h"

#include <RtypesCore.h>

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

class FaserSCT_ID;
class FaserActsAlignmentStore;
class TFile;
class TTree;

namespace TrackerDD {
class SCT_DetectorManager;
}

/**
 * Stage 232 native C++ Athena extractor emitting Schema 23201 (`s232_wafer_frames` +
 * `s232_rich_ift`):
 *   - 48 aligned Station-0 (IFT) wafer frames queried directly from aligned ACTS surfaces
 *   - 5 track collections (CKF_3ST, Orig_3ST, CKF_4ST_Fwd, CKF_4ST_Bwd, CKF_4ST_Bi),
 *     up to MaxTracksPerCollection long S1&S2&S3 tracks each
 *   - Exact uint64_t compact silicon cluster IDs (St1-3 & St0) with split MC truth purity
 *   - Exact Stage-16 CreateTrkTrackTool wafer-bound covariance-bug bypass: recovers the
 *     upstream-most St1 Measurement TSOS bound covariance on its true ACTS wafer surface,
 *     propagates backward via FaserActsExtrapolationTool (both material-included and
 *     material-free) to z_S1=+9.36 mm, z_Pb+=-1640.0 mm, z_Pb-=-1750.0 mm, and all 6
 *     dynamically-queried aligned IFT side planes, transforming to physical FASER planar
 *     (x, y, tx, ty, q/p_GeV) via exact analytic non-singular 5x5 Jacobian plus central
 *     finite-difference Dipole-0 transport Jacobian J_{1->Pb+} and pre-Pb noise Q_pre.
 *   - All Station-0 (IFT) clusters in the event + MC SCT_SDO_Map -> TruthParticles truth.
 *   - Strictly NoRedQ compliant: zero scintillator charge, raw ADC trace, or PMT timing duration branches.
 */
class S232RichIftDumpAlg : public AthAlgorithm {
public:
    S232RichIftDumpAlg(const std::string& name, ISvcLocator* pSvcLocator);
    ~S232RichIftDumpAlg() override;

    StatusCode initialize() override;
    StatusCode execute() override;
    StatusCode finalize() override;

private:
    // Gaudi Properties
    Gaudi::Property<std::string> m_outFile{
        this, "OutputFile", "s232_rich_ift_raw.root",
        "Output ROOT file path for Schema 23201 raw trees"};
    Gaudi::Property<bool> m_isMC{
        this, "IsMC", false,
        "Whether running on MC (enables SCT_SDO_Map -> TruthParticles linkage)"};
    Gaudi::Property<bool> m_rotated{
        this, "GeometryRotation", true,
        "Whether S232_* track collections use rotated ACTS frame (x_A,y_A,z_A)=(z_F,y_F,-x_F)"};
    Gaudi::Property<bool> m_alignedS232{
        this, "AlignedS232", false,
        "Whether TRACKER-ALIGN-S232 is active (recorded in flags_s232 bit 26)"};
    Gaudi::Property<int> m_maxTracksPerColl{
        this, "MaxTracksPerCollection", 12,
        "Maximum number of S1&S2&S3 tracks kept per collection (sorted by pz0 descending)"};
    Gaudi::Property<uint32_t> m_runIovId{
        this, "RunIovId", 0u,
        "Optional explicit run IOV identifier (0 = use EventInfo::runNumber())"};
    Gaudi::Property<std::vector<std::string>> m_trackKeys{
        this, "TrackCollectionKeys",
        {
            "S232_CKFTrackCollectionMergeWithoutIFT",  // coll 0: CKF_3ST
            "CKFTrackCollectionBackwardWithoutIFT",    // coll 1: Orig_3ST (fallback below)
            "S232_CKFTrackCollection",                 // coll 2: CKF_4ST_Fwd
            "S232_CKFTrackCollectionBackward",         // coll 3: CKF_4ST_Bwd
            "S232_CKFTrackCollectionMerge"             // coll 4: CKF_4ST_Bi
        },
        "StoreGate keys for the 5 Stage 232 track collections"};
    Gaudi::Property<std::string> m_origFallbackKey{
        this, "OrigFallbackKey", "CKFTrackCollectionWithoutIFT",
        "Fallback StoreGate key for coll 1 (Orig_3ST) if primary key is absent"};
    Gaudi::Property<std::vector<int>> m_trackCollRotated{
        this, "TrackCollectionRotated", {1, 0, 1, 1, 1},
        "Per-collection frame flag (1 = rotated ACTS frame if GeometryRotation, 0 = physical FASER)"};
    Gaudi::Property<double> m_zS1AnchorMm{
        this, "ZS1AnchorMm", 9.36, "Station 1 L0 reference plane z_F [mm]"};
    Gaudi::Property<double> m_zPbPlusMm{
        this, "ZPbPlusMm", -1640.0, "Downstream face of Pb radiator z_F [mm]"};
    Gaudi::Property<double> m_zPbMinusMm{
        this, "ZPbMinusMm", -1750.0, "Upstream face of Pb radiator z_F [mm]"};

    // Distinct default tool names so the material-included and material-free tools NEVER silently alias!
    ToolHandle<IFaserActsExtrapolationTool> m_extrapolationTool{
        this, "ExtrapolationTool", "FaserActsExtrapolationTool/S232ExtrapMatTool",
        "Material-included ACTS extrapolation tool (InteractionMultiScatering=True, InteractionEloss=True)"};
    ToolHandle<IFaserActsExtrapolationTool> m_extrapolationToolNoMat{
        this, "ExtrapolationToolNoMat", "FaserActsExtrapolationTool/S232ExtrapNoMatTool",
        "Material-free ACTS extrapolation tool for Dipole-0 Jacobian and Q_pre subtraction"};

    SG::ReadHandleKey<xAOD::EventInfo> m_eventInfoKey{
        this, "EventInfoKey", "EventInfo", "EventInfo ReadHandleKey"};
    SG::ReadHandleKey<Tracker::FaserSCT_ClusterContainer> m_clusterKey{
        this, "ClusterKey", "SCT_ClusterContainer", "SCT_ClusterContainer ReadHandleKey"};
    SG::ReadHandleKey<TrackerSimDataCollection> m_sdoKey{
        this, "SDOKey", "SCT_SDO_Map", "SCT_SDO_Map ReadHandleKey (MC only)"};
    SG::ReadHandleKey<xAOD::TruthParticleContainer> m_truthKey{
        this, "TruthKey", "TruthParticles", "TruthParticles ReadHandleKey (MC only)"};

    const FaserSCT_ID* m_sctId{nullptr};
    const TrackerDD::SCT_DetectorManager* m_sctMgr{nullptr};

    // Output ROOT storage (owned)
    std::unique_ptr<TFile> m_outTFile;
    TTree* m_waferTree{nullptr};
    TTree* m_eventTree{nullptr};

    // Cached aligned IFT side plane z_F [mm] per (iovId, alignmentStore)
    std::array<double, 6> m_iftPlaneZMm{-1886.7, -1883.5, -1855.2, -1852.0, -1823.7, -1820.5};
    std::unordered_map<uint32_t, std::pair<const FaserActsAlignmentStore*, std::array<double, 6>>> m_iftPlaneZByIov;
    uint64_t m_nEventsDumped{0ULL};
    uint64_t m_n3stTracksExtrapOk{0ULL};
    uint64_t m_n3stTracksExtrapFail{0ULL};
    uint64_t m_n3stIft6DiagFail{0ULL};

    // Branch buffers for TTree("s232_wafer_frames")
    UInt_t    m_wf_run_iov_id{0u};
    UShort_t  m_wf_wafer_hash{0u};
    UChar_t   m_wf_station{0u};
    UChar_t   m_wf_layer{0u};
    UChar_t   m_wf_phi_mod{0u};
    Char_t    m_wf_eta_mod{0};
    UChar_t   m_wf_side{0u};
    ULong64_t m_wf_wafer_id64{0ULL};
    Double_t  m_wf_center_f[3]{0.0, 0.0, 0.0};
    Double_t  m_wf_u_hat_f[3]{1.0, 0.0, 0.0};
    Double_t  m_wf_v_hat_f[3]{0.0, 1.0, 0.0};
    Double_t  m_wf_n_hat_f[3]{0.0, 0.0, 1.0};
    Float_t   m_wf_half_width_u_mm{0.0f};
    Float_t   m_wf_half_length_v_mm{0.0f};
    Float_t   m_wf_pitch_mm{0.0f};

    // Branch buffers for TTree("s232_rich_ift")
    // Block A
    ULong64_t m_ev_uid64{0ULL};
    ULong64_t m_ev_event_id{0ULL};
    UInt_t    m_ev_run{0u};
    UShort_t  m_ev_dataset_id{0u};
    UChar_t   m_ev_is_mc{0u};
    UChar_t   m_ev_sample_kind{0u};
    UChar_t   m_ev_stream_tag{0u};
    UChar_t   m_ev_era_id{0u};
    UInt_t    m_ev_run_iov_id{0u};
    UInt_t    m_ev_flags_s232{0u};

    // Block B — Multi-track collections
    std::vector<UChar_t>   m_trk_coll;
    std::vector<UChar_t>   m_trk_rank;
    std::vector<Char_t>    m_trk_charge;
    std::vector<Char_t>    m_trk_is_fwd;
    std::vector<UShort_t>  m_trk_n_meas;
    std::vector<UChar_t>   m_trk_n_layers;
    std::vector<UChar_t>   m_trk_n_hits_st0;
    std::vector<UChar_t>   m_trk_n_planes_st0;
    std::vector<UInt_t>    m_trk_hit_set;
    std::vector<UChar_t>   m_trk_cov_pd;
    std::vector<Float_t>   m_trk_p0;
    std::vector<Float_t>   m_trk_px0;
    std::vector<Float_t>   m_trk_py0;
    std::vector<Float_t>   m_trk_pz0;
    std::vector<Float_t>   m_trk_x0;
    std::vector<Float_t>   m_trk_y0;
    std::vector<Float_t>   m_trk_z0;
    std::vector<Float_t>   m_trk_x1;
    std::vector<Float_t>   m_trk_y1;
    std::vector<Float_t>   m_trk_z1;
    std::vector<Float_t>   m_trk_chi2;
    std::vector<Float_t>   m_trk_ndof;
    std::vector<Float_t>   m_trk_r_max_s123;
    std::vector<Float_t>   m_trk_r_max_all;
    std::vector<Int_t>     m_trk_s123_off;
    std::vector<UChar_t>   m_trk_s123_len;
    std::vector<ULong64_t> m_trk_s123_ids;
    std::vector<Int_t>     m_trk_st0_off;
    std::vector<UChar_t>   m_trk_st0_len;
    std::vector<ULong64_t> m_trk_st0_ids;
    std::vector<Int_t>     m_trk_truth_bc_s123;
    std::vector<Int_t>     m_trk_truth_pdg_s123;
    std::vector<Float_t>   m_trk_truth_pur_s123;
    std::vector<Int_t>     m_trk_truth_bc_st0;
    std::vector<Int_t>     m_trk_truth_pdg_st0;
    std::vector<Float_t>   m_trk_truth_pur_st0;

    // Block C — Exact ACTS backward-propagated 3ST states, covs, Jacobians
    std::vector<Double_t> m_t3_s1_state5;
    std::vector<Double_t> m_t3_s1_cov15;
    std::vector<Double_t> m_t3_pb_state5;
    std::vector<Double_t> m_t3_pb_jac25;
    std::vector<Double_t> m_t3_pb_qpre15;
    std::vector<Float_t>  m_t3_ift6_state5;
    std::vector<Float_t>  m_t3_ift6_cov15;

    // Block D — ALL Station-0 (IFT) clusters
    std::vector<ULong64_t> m_cl_compact_id;
    std::vector<UShort_t>  m_cl_wafer_hash;
    std::vector<UChar_t>   m_cl_plane6;
    std::vector<UShort_t>  m_cl_strip;
    std::vector<UChar_t>   m_cl_width;
    std::vector<UShort_t>  m_cl_time_bin;
    std::vector<Float_t>   m_cl_u_loc;
    std::vector<Float_t>   m_cl_x_g;
    std::vector<Float_t>   m_cl_y_g;
    std::vector<Float_t>   m_cl_z_g;
    std::vector<Int_t>     m_cl_truth_bc;
    std::vector<Int_t>     m_cl_truth_pdg;
    std::vector<Float_t>   m_cl_truth_p_gev;

    struct TruthParticleInfo {
        int32_t pdgId{0};
        float pGeV{0.0f};
    };

    void clearEventBuffers();
    StatusCode ensureWaferFramesForIov(const FaserActsGeometryContext& fgctx,
                                       const Acts::GeometryContext& gctx,
                                       uint32_t iovId);
    bool extractBoundAtSt1(const Acts::GeometryContext& gctx,
                           bool rotated,
                           const Trk::Track* trk,
                           std::optional<Acts::BoundTrackParameters>& outBound,
                           double& outZMeasFaserMm,
                           bool& outWaferCovSpd) const;
    bool checkNon3stCovSpd(const Trk::Track* trk, bool collRot) const;
    bool propagateSt1ToPbAndIft6(const EventContext& ctx,
                                 const Acts::GeometryContext& gctx,
                                 bool rotated,
                                 const Acts::BoundTrackParameters& st1WaferBound,
                                 double zMeasFaserMm,
                                 double outS1State[5],
                                 double outS1Cov15[15],
                                 double outPbState[5],
                                 double outPbJac25[25],
                                 double outPbQpre15[15],
                                 float outIft6State[30],
                                 float outIft6Cov15[90],
                                 bool& outS1CovSpd,
                                 bool& outIft6DiagOk) const;
    void computeTrackTruthSplit(
        const Trk::Track* trk,
        const TrackerSimDataCollection* sdoMap,
        const std::unordered_map<int32_t, TruthParticleInfo>& truthMap,
        int32_t& outBcS123, int32_t& outPdgS123, float& outPurS123,
        int32_t& outBcSt0,  int32_t& outPdgSt0,  float& outPurSt0) const;
};

#endif  // S232RICHIFTDUMP_S232RICHIFTDUMPALG_H
