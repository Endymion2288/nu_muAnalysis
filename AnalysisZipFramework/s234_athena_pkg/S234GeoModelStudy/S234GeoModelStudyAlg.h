#ifndef S234GEOMODELSTUDY_S234GEOMODELSTUDYALG_H
#define S234GEOMODELSTUDY_S234GEOMODELSTUDYALG_H

// Include GeoPrimitives BEFORE any Acts/Eigen header so ATLAS's EIGEN_MATRIXBASE_PLUGIN
// (.unit(), .perp(), .phi(), .theta(), .mag()) is registered before Eigen/Core is parsed!
#include "GeoPrimitives/GeoPrimitives.h"

#include "AthenaBaseComps/AthAlgorithm.h"
#include "Gaudi/Property.h"
#include "GaudiKernel/EventContext.h"
#include "GaudiKernel/ToolHandle.h"
#include "StoreGate/ReadHandleKey.h"

#include "FaserSCT_ConditionsTools/ISCT_ConditionsSummaryTool.h"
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

namespace Acts {
class Surface;
}

namespace TrackerDD {
class SCT_DetectorManager;
class SiDetectorElement;
}

/**
 * Stage 234 native C++ Athena extractor targeting stock Calypso HEAD=92edaf0d
 * (Option A physical Trk::Track contract) emitting Schema 23401:
 *   1. TTree("s234_run_audit")    — fail-closed GeoModel dz, dladdr library provenance,
 *                                   dead-wafer/bad-strip summary, and extrap counters.
 *   2. TTree("s234_wafer_frames") — all 192 wafers (St0..St3) with unaligned def_center_f,
 *                                   aligned ACTS frame, bounds, pitch, and wafer_is_good.
 *   3. TTree("s234_events")       — all 4 production collections (CKF_3ST, CKF_4ST_Fwd,
 *                                   CKF_4ST_Bwd, CKF_4ST_Bi) + optional Orig_4ST_Input,
 *                                   matched shadow pre-refit CKF_PreRefit_{Fwd,Bwd} outliers/holes,
 *                                   sentinel-cleaned per-station TSOS holes/outliers,
 *                                   decomposed chi2_st0..st3 & delta_chi2_43 & delta_qop_43,
 *                                   3ST-extrapolated dead-channel-aware live-wafer geometric IFT holes
 *                                   and road-cluster audit obeying the exact 100% 5-way Pl0..Pl5
 *                                   conservation law, plus MC truth.
 *   - Strictly zero scintillator charge, scintillator pulse width, or waveform branches.
 */
class S234GeoModelStudyAlg : public AthAlgorithm {
public:
    S234GeoModelStudyAlg(const std::string& name, ISvcLocator* pSvcLocator);
    ~S234GeoModelStudyAlg() override;

    StatusCode initialize() override;
    StatusCode execute() override;
    StatusCode finalize() override;

private:
    // Gaudi Properties
    Gaudi::Property<std::string> m_outFile{
        this, "OutputFile", "s234_geomodel_study_raw.root",
        "Output ROOT file path for Schema 23401 trees"};
    Gaudi::Property<bool> m_isMC{
        this, "IsMC", false,
        "Whether running on MC (enables SCT_SDO_Map and TruthParticles truth extraction)"};
    Gaudi::Property<bool> m_rotated{
        this, "GeometryRotation", true,
        "Expected active ACTS TrackingGeometry rotation flag (verified against FaserActsGeometryContext)"};
    Gaudi::Property<uint32_t> m_configId{
        this, "ConfigId", 0u,
        "Stage 234 configuration ID (0..16)"};
    Gaudi::Property<std::string> m_configName{
        this, "ConfigName", "C0_BEFORE_OFF",
        "Stage 234 configuration name"};
    Gaudi::Property<double> m_expectedDzGeoMm{
        this, "ExpectedDzGeoMm", 0.0,
        "Expected GeoModel Station-0 dz shift [mm] verified fail-closed in initialize()"};
    Gaudi::Property<double> m_iftEnvMarginMm{
        this, "IftEnvMarginMm", 7.0,
        "Configured FaserActsTrackingGeometrySvc.IFTLayerEnvelopeMarginMm [mm] logged in run_audit"};
    Gaudi::Property<bool> m_expectStockGeomLib{
        this, "ExpectStockGeomLib", true,
        "Fail-closed dladdr guard: true requires stock 92edaf0d libFaserActsGeometryLib.so; false requires C8b S233 preload"};
    Gaudi::Property<bool> m_enablePreRefitShadow{
        this, "EnablePreRefitShadow", true,
        "Whether shadow pre-refit CKF_PreRefit_{Fwd,Bwd} TrackCollections are active"};
    Gaudi::Property<bool> m_isCleanAlignmentRaw{
        this, "IsCleanAlignmentRaw", false,
        "Whether running on Commissioning CleanAlignment/CleanAlignment3ST ByteStream"};
    Gaudi::Property<uint32_t> m_runIovId{
        this, "RunIovId", 0u,
        "Optional explicit run IOV identifier (0 = use EventInfo::runNumber())"};
    Gaudi::Property<uint32_t> m_datasetId{
        this, "DatasetId", 0u,
        "Optional dataset_id metadata written into s234_events"};
    Gaudi::Property<uint32_t> m_sampleKind{
        this, "SampleKind", 0u,
        "Optional sample_kind metadata written into s234_events"};
    Gaudi::Property<uint32_t> m_streamTag{
        this, "StreamTag", 0u,
        "Optional stream_tag metadata written into s234_events"};
    Gaudi::Property<uint32_t> m_eraId{
        this, "EraId", 0u,
        "Optional era_id metadata written into s234_events"};
    Gaudi::Property<int> m_maxTracksPerColl{
        this, "MaxTracksPerCollection", 6,
        "Maximum number of long S1&S2&S3 tracks kept per collection (sorted by pz0 descending)"};
    Gaudi::Property<std::vector<std::string>> m_trackKeys{
        this, "TrackCollectionKeys",
        {
            "S234_CKFTrackCollectionMergeWithoutIFT",  // coll 0: CKF_3ST
            "S234_CKFTrackCollection",                 // coll 1: CKF_4ST_Fwd
            "S234_CKFTrackCollectionBackward",         // coll 2: CKF_4ST_Bwd
            "S234_CKFTrackCollectionMerge",            // coll 3: CKF_4ST_Bi
            "CKFTrackCollection"                       // coll 4: Orig_4ST_Input (optional on data_xaod)
        },
        "StoreGate keys for the 4 production + 1 optional input track collections"};
    Gaudi::Property<std::vector<int>> m_trackCollRotated{
        this, "TrackCollectionRotated", {0, 0, 0, 0, 0},
        "Per-collection persisted Trk::Track frame flag (0 = Option A physical FASER in 92edaf0d; NEVER pass to ACTS geometry!)"};
    Gaudi::Property<std::string> m_preRefitFwdKey{
        this, "PreRefitFwdKey", "S234_CKFTrackCollection_PreRefit",
        "StoreGate key for shadow pre-refit forward 4ST CKF collection"};
    Gaudi::Property<std::string> m_preRefitBwdKey{
        this, "PreRefitBwdKey", "S234_CKFTrackCollectionBackward_PreRefit",
        "StoreGate key for shadow pre-refit backward 4ST CKF collection"};
    Gaudi::Property<double> m_zS1AnchorMm{
        this, "ZS1AnchorMm", 9.36, "Station 1 L0 reference plane z_F [mm]"};
    Gaudi::Property<double> m_zPbPlusMm{
        this, "ZPbPlusMm", -1640.0, "Downstream face of radiator z_F [mm]"};
    Gaudi::Property<double> m_zPbMinusMm{
        this, "ZPbMinusMm", -1750.0, "Upstream face of radiator z_F [mm]"};
    Gaudi::Property<double> m_roadWindowNarrowMm{
        this, "RoadWindowNarrowMm", 5.0, "Narrow unattached IFT road window |du| [mm]"};
    Gaudi::Property<double> m_roadWindowWideMm{
        this, "RoadWindowWideMm", 10.0, "Wide unattached IFT road window |du| [mm]"};

    // Distinct default tool names so Mat and NoMat extrapolation tools NEVER silently alias!
    ToolHandle<IFaserActsExtrapolationTool> m_extrapolationTool{
        this, "ExtrapolationTool", "FaserActsExtrapolationTool/S234ExtrapMatTool",
        "Material-included ACTS extrapolation tool (InteractionMultiScatering=True, InteractionEloss=True)"};
    ToolHandle<IFaserActsExtrapolationTool> m_extrapolationToolNoMat{
        this, "ExtrapolationToolNoMat", "FaserActsExtrapolationTool/S234ExtrapNoMatTool",
        "Material-free ACTS extrapolation tool for Station-1 canonical transport"};
    ToolHandle<ISCT_ConditionsSummaryTool> m_condSummaryTool{
        this, "ConditionsSummaryTool", "FaserSCT_ConditionsSummaryTool/S234SCTCondSummaryTool",
        "SCT wafer/strip conditions summary tool (/SCT/DAQ/NoisyStrips)"};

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
    bool m_condSummaryActive{false};

    // Startup audit values verified fail-closed in initialize()
    double m_dzGeoMeasuredMm{0.0};
    std::string m_geomLibPath;
    uint8_t m_isStockGeomLib{0u};

    // Output ROOT storage (owned)
    std::unique_ptr<TFile> m_outTFile;
    TTree* m_auditTree{nullptr};
    TTree* m_waferTree{nullptr};
    TTree* m_eventTree{nullptr};

    struct IftWaferInfo {
        uint16_t waferHash{0u};
        uint8_t  plane6{0u};
        Identifier waferId{};
        const TrackerDD::SiDetectorElement* detEl{nullptr};
        Acts::Vector3 centerF{Acts::Vector3::Zero()};
        Acts::Vector3 uHatF{Acts::Vector3::UnitX()};
        Acts::Vector3 vHatF{Acts::Vector3::UnitY()};
        Acts::Vector3 nHatF{Acts::Vector3::UnitZ()};
        double halfWidthU{0.0};
        double halfLengthV{0.0};
        double pitchMm{0.08};
        bool isGoodWafer{true};
    };

    struct IovCache {
        const FaserActsAlignmentStore* alignStore{nullptr};
        std::array<double, 6> iftPlaneZMm{-1886.7, -1883.5, -1855.2, -1852.0, -1823.7, -1820.5};
        double iftMidZMm{-1860.15};
        std::array<std::vector<IftWaferInfo>, 6> iftWafersByPl6;
        uint16_t nDeadIftWafers{0u};
        uint32_t nBadIftStrips{0u};
        uint64_t nEventsDumped{0ULL};
        uint64_t n3stExtrapOk{0ULL};
        uint64_t n3stExtrapFail{0ULL};
    };

    std::unordered_map<uint32_t, IovCache> m_iovCaches;
    std::vector<uint32_t> m_iovOrder;
    uint64_t m_nEventsTotal{0ULL};
    uint64_t m_n3stExtrapOkTotal{0ULL};
    uint64_t m_n3stExtrapFailTotal{0ULL};

    // Branch buffers for TTree("s234_run_audit")
    UInt_t      m_au_schema_version{23401u};
    UShort_t    m_au_config_id{0u};
    std::string m_au_config_name;
    UInt_t      m_au_run_iov_id{0u};
    Double_t    m_au_dz_geo_expected_mm{0.0};
    Double_t    m_au_dz_geo_measured_mm{0.0};
    std::string m_au_geom_lib_path;
    UChar_t     m_au_is_stock_geom_lib{0u};
    Float_t     m_au_ift_env_margin_mm{7.0f};
    UChar_t     m_au_preref_shadow_enabled{1u};
    UChar_t     m_au_cond_summary_active{0u};
    UShort_t    m_au_n_dead_ift_wafers{0u};
    UInt_t      m_au_n_bad_ift_strips{0u};
    ULong64_t   m_au_n_events_dumped{0ULL};
    ULong64_t   m_au_n_3st_extrap_ok{0ULL};
    ULong64_t   m_au_n_3st_extrap_fail{0ULL};

    // Branch buffers for TTree("s234_wafer_frames")
    UShort_t  m_wf_config_id{0u};
    UInt_t    m_wf_run_iov_id{0u};
    UShort_t  m_wf_wafer_hash{0u};
    UChar_t   m_wf_station{0u};
    UChar_t   m_wf_layer{0u};
    UChar_t   m_wf_phi_mod{0u};
    Char_t    m_wf_eta_mod{0};
    UChar_t   m_wf_side{0u};
    ULong64_t m_wf_wafer_id64{0ULL};
    Double_t  m_wf_def_center_f[3]{0.0, 0.0, 0.0};
    Double_t  m_wf_center_f[3]{0.0, 0.0, 0.0};
    Double_t  m_wf_u_hat_f[3]{1.0, 0.0, 0.0};
    Double_t  m_wf_v_hat_f[3]{0.0, 1.0, 0.0};
    Double_t  m_wf_n_hat_f[3]{0.0, 0.0, 1.0};
    Float_t   m_wf_half_width_u_mm{0.0f};
    Float_t   m_wf_half_length_v_mm{0.0f};
    Float_t   m_wf_pitch_mm{0.0f};
    UChar_t   m_wf_wafer_is_good{1u};

    // Branch buffers for TTree("s234_events")
    // Block A — Event, Blinding & MC Truth Header
    ULong64_t m_ev_uid64{0ULL};
    ULong64_t m_ev_event_id{0ULL};
    UInt_t    m_ev_run{0u};
    UShort_t  m_ev_dataset_id{0u};
    UShort_t  m_ev_config_id{0u};
    UChar_t   m_ev_is_mc{0u};
    UChar_t   m_ev_sample_kind{0u};
    UChar_t   m_ev_stream_tag{0u};
    UChar_t   m_ev_era_id{0u};
    UInt_t    m_ev_run_iov_id{0u};
    Float_t   m_ev_dz_geo_mm{0.0f};
    UInt_t    m_ev_flags_s234{0u};
    Double_t  m_ev_event_weight{1.0};
    Float_t   m_ev_mc_truth_p_gev{0.0f};
    Char_t    m_ev_mc_truth_q{0};
    Float_t   m_ev_mc_truth_tx{0.0f};
    Float_t   m_ev_mc_truth_ty{0.0f};
    Int_t     m_ev_mc_truth_pdg{0};
    UShort_t  m_ev_n_cl_st0_total{0u};
    UShort_t  m_ev_n_cl_st0_pl6[6]{0u, 0u, 0u, 0u, 0u, 0u};
    UShort_t  m_ev_n_cl_s123_total{0u};

    // Block B — Core & TSOS Diagnostics
    std::vector<UChar_t>  m_trk_coll;
    std::vector<UChar_t>  m_trk_rank;
    std::vector<Char_t>   m_trk_charge;
    std::vector<Char_t>   m_trk_is_fwd;
    std::vector<UChar_t>  m_trk_is_refit_fallback;
    std::vector<UShort_t> m_trk_n_meas;
    std::vector<UChar_t>  m_trk_n_layers;
    std::vector<UInt_t>   m_trk_hit_set;
    std::vector<UChar_t>  m_trk_st0_plane6_mask;
    std::vector<UChar_t>  m_trk_st0_layer3_mask;
    std::vector<UChar_t>  m_trk_n_hits_st0;
    std::vector<UChar_t>  m_trk_n_hits_st1;
    std::vector<UChar_t>  m_trk_n_hits_st2;
    std::vector<UChar_t>  m_trk_n_hits_st3;
    std::vector<UChar_t>  m_trk_tsos_holes_st0;
    std::vector<UChar_t>  m_trk_tsos_holes_st1;
    std::vector<UChar_t>  m_trk_tsos_holes_st2;
    std::vector<UChar_t>  m_trk_tsos_holes_st3;
    std::vector<UChar_t>  m_trk_tsos_outliers_st0;
    std::vector<UChar_t>  m_trk_tsos_outliers_st1;
    std::vector<UChar_t>  m_trk_tsos_outliers_st2;
    std::vector<UChar_t>  m_trk_tsos_outliers_st3;

    // Block B — Tier-B Pre-Refit Shadow CKF & Post-Refit Strained-Measurement Diagnostics
    std::vector<UChar_t>  m_trk_preref_matched;
    std::vector<UChar_t>  m_trk_preref_st0_n_outliers;
    std::vector<UChar_t>  m_trk_preref_st123_n_outliers;
    std::vector<UChar_t>  m_trk_preref_st0_n_holes;
    std::vector<UChar_t>  m_trk_preref_st0_out_plane6_mask;
    std::vector<Float_t>  m_trk_preref_st0_max_out_chi2;
    std::vector<UChar_t>  m_trk_st0_n_meas_chi2_gt9;
    std::vector<UChar_t>  m_trk_st0_n_meas_chi2_gt16;
    std::vector<UChar_t>  m_trk_st0_n_meas_chi2_gt25;

    // Block B — Uniform Station-1 Kinematics & Bore Radii
    std::vector<Float_t>  m_trk_p0;
    std::vector<Float_t>  m_trk_px0;
    std::vector<Float_t>  m_trk_py0;
    std::vector<Float_t>  m_trk_pz0;
    std::vector<Float_t>  m_trk_x0;
    std::vector<Float_t>  m_trk_y0;
    std::vector<Float_t>  m_trk_z0;
    std::vector<Float_t>  m_trk_r_max_s123;
    std::vector<Float_t>  m_trk_r_max_all;
    std::vector<Float_t>  m_trk_s1_x;
    std::vector<Float_t>  m_trk_s1_y;
    std::vector<Double_t> m_trk_s1_tx;
    std::vector<Double_t> m_trk_s1_ty;
    std::vector<Double_t> m_trk_s1_qop;
    std::vector<Float_t>  m_trk_s1_p;
    std::vector<Float_t>  m_trk_s1_qop_err;
    std::vector<UChar_t>  m_trk_cov_pd;

    // Block B — Decomposed chi2/ndf & Matched 3ST Pairing
    std::vector<Float_t>  m_trk_chi2;
    std::vector<Float_t>  m_trk_ndof;
    std::vector<Float_t>  m_trk_chi2_ndf;
    std::vector<Float_t>  m_trk_chi2_st0;
    std::vector<Float_t>  m_trk_chi2_st1;
    std::vector<Float_t>  m_trk_chi2_st2;
    std::vector<Float_t>  m_trk_chi2_st3;
    std::vector<Short_t>  m_trk_pair_3st_idx;
    std::vector<UChar_t>  m_trk_shared_s123;
    std::vector<Float_t>  m_trk_delta_chi2_43;
    std::vector<Double_t> m_trk_delta_qop_43;
    std::vector<UChar_t>  m_trk_fwd_bwd_exact_24match;

    // Block B — Dead-Channel-Aware Geometric Live-Wafer Holes, 3-Zone & Road-Cluster Outliers
    std::vector<Float_t>  m_trk_ift_mid_x;
    std::vector<Float_t>  m_trk_ift_mid_y;
    std::vector<Float_t>  m_trk_ift_mid_tx;
    std::vector<Float_t>  m_trk_ift_mid_ty;
    std::vector<Float_t>  m_trk_ift_mid_r;
    std::vector<UChar_t>  m_trk_ift_zone;
    std::vector<UChar_t>  m_trk_ift_exp_wafers;
    std::vector<UChar_t>  m_trk_ift_exp_live_wafers;
    std::vector<UChar_t>  m_trk_ift_exp_live_fid1mm;
    std::vector<UChar_t>  m_trk_ift_exp_plane6_mask;
    std::vector<UChar_t>  m_trk_ift_dead_plane6_mask;
    std::vector<UChar_t>  m_trk_ift_bondgap_plane6_mask;
    std::vector<UChar_t>  m_trk_ift_geo_holes;
    std::vector<UChar_t>  m_trk_ift_geo_holes_with_cl;
    std::vector<UChar_t>  m_trk_ift_unatt_road5mm;
    std::vector<UChar_t>  m_trk_ift_unatt_road10mm;
    std::vector<UChar_t>  m_trk_ift_unatt_chi2_lt25;
    std::vector<UChar_t>  m_trk_ift_unatt_chi2_25_100;
    std::vector<UChar_t>  m_trk_ift_unatt_chi2_ge100;

    // Block B — Flat Per-Plane (6 * iTrk + p, p in 0..5) 5-Way Conservation State & Pulls
    std::vector<UChar_t>  m_trk_ift_pl6_state;
    std::vector<Float_t>  m_trk_ift_pl6_du_mm;
    std::vector<Float_t>  m_trk_ift_pl6_pull;
    std::vector<Float_t>  m_trk_ift_pl6_chi2_road;
    std::vector<Float_t>  m_trk_ift_pl6_meas_chi2;

    // Block B — MC Track Truth
    std::vector<Int_t>    m_trk_truth_bc_s123;
    std::vector<Int_t>    m_trk_truth_pdg_s123;
    std::vector<Int_t>    m_trk_truth_bc_st0;
    std::vector<Float_t>  m_trk_truth_pur_s123;
    std::vector<Float_t>  m_trk_truth_pur_st0;
    std::vector<Float_t>  m_trk_truth_p_gev;
    std::vector<Char_t>   m_trk_truth_q;

    struct TruthParticleInfo {
        int32_t pdgId{0};
        float   pGeV{0.0f};
        int8_t  charge{0};
    };

    struct St0ClusterInfo {
        uint64_t compactId{0ULL};
        uint16_t waferHash{0u};
        uint8_t  plane6{0u};
        double   uLocMm{0.0};
        double   sigmaUMm{0.02309401076758503};
        Acts::Vector3 posG{Acts::Vector3::Zero()};
    };

    struct IftPlanePred {
        bool   valid{false};
        double x{0.0};
        double y{0.0};
        double z{0.0};
        double tx{0.0};
        double ty{0.0};
        double qop{0.0};
        double covXX{0.0};
        double covXY{0.0};
        double covYY{0.0};
    };

    struct IftExtrapBundle {
        bool anyValid{false};
        bool midValid{false};
        float midX{0.0f};
        float midY{0.0f};
        float midTx{0.0f};
        float midTy{0.0f};
        float midR{0.0f};
        std::array<IftPlanePred, 6> pl;
    };

    struct PreRefitSummary {
        std::vector<uint64_t> s123Ids;
        std::vector<uint64_t> st0Ids;
        uint8_t st0NOutliers{0u};
        uint8_t st123NOutliers{0u};
        uint8_t st0NHoles{0u};
        uint8_t st0OutPlane6Mask{0u};
        float   st0MaxOutChi2{0.0f};
    };

    void clearEventBuffers();
    StatusCode ensureWaferFramesForIov(const EventContext& ctx,
                                       const FaserActsGeometryContext& fgctx,
                                       const Acts::GeometryContext& gctx,
                                       uint32_t iovId,
                                       IovCache*& outCache);
    bool extractBoundAtSt1(const Acts::GeometryContext& gctx,
                           bool activeRotated,
                           bool collRot,
                           const Trk::Track* trk,
                           std::optional<Acts::BoundTrackParameters>& outBound,
                           double& outZMeasFaserMm,
                           bool& outWaferCovSpd,
                           bool& outFrameViolation) const;
    bool propagateSt1ToS1Only(const EventContext& ctx,
                              const Acts::GeometryContext& gctx,
                              bool activeRotated,
                              const Acts::BoundTrackParameters& st1Bound,
                              double zMeasFaserMm,
                              std::optional<Acts::BoundTrackParameters>& outS1Bound,
                              double outS1State[5],
                              double outS1Cov15[15],
                              bool& outS1CovSpd) const;
    bool propagateS1ToIftPlanes(const EventContext& ctx,
                                const Acts::GeometryContext& gctx,
                                bool activeRotated,
                                const Acts::BoundTrackParameters& s1Bound,
                                const IovCache& iovCache,
                                IftExtrapBundle& outBundle) const;
    void extractPreRefitSummaries(const std::string& sgKey,
                                  bool collRot,
                                  std::vector<PreRefitSummary>& outSummaries) const;
    void computeTrackTruthSplit(
        const Trk::Track* trk,
        const TrackerSimDataCollection* sdoMap,
        const std::unordered_map<int32_t, TruthParticleInfo>& truthMap,
        int32_t& outBcS123, int32_t& outPdgS123, float& outPurS123,
        int32_t& outBcSt0,  float& outPurSt0,
        float& outTruthPGeV, int8_t& outTruthQ) const;
};

#endif  // S234GEOMODELSTUDY_S234GEOMODELSTUDYALG_H
