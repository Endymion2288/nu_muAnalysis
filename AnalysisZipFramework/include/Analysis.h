#include <TFile.h>
#include <TTree.h>
#include <TString.h>
#include <TChain.h>
#include <ROOT/RDataFrame.hxx>
#include <iostream>
#include <vector>
#include <stdio.h>
#include <optional>
#include <unordered_map>
#include <atomic>
#include "MessageService.hpp"
#include "GRLUtils.h"
#include "ConfigUtils.h"
#include "TimingCalibration.h"
#include "TimingBlindingGuard.h"
#include "ScannerIoUtils.h"
#include "AuxReducedChargeLoader.h"
#include <memory>
#include <stdexcept>

enum DataType { MC, DATA, ALL, ASIMOV };

class Analysis {
    public:
        Analysis();
        Analysis(TString mainFileTreeName, const std::vector<TString>& mainFiles);
        Analysis(TString mainFileTreeName, TString auxFileTreeName, const std::vector<TString>& mainFiles, const std::vector<TString>& auxFiles);

        Analysis(TString mainFileTreeName, TString mainFiles);
        Analysis(TString mainFileTreeName, TString auxFileTreeName, TString mainFiles, TString auxFiles);
        

        void addMainFiles(TString mainFileTreeName, std::vector<TString> mainFiles);
        void addAuxFiles(TString auxFileTreeName, std::vector<TString> auxFiles);
        
        void addMainFiles(TString mainFileTreeName, TString mainFile);
        void addAuxFiles(TString auxFileTreeName, TString auxFile);
        
        void BuildDataFrame();

        void Run(TString outputFileName = "");

        void setGRL(const std::vector<TString>& grlJsons, const std::vector<TString>& grlCSVs);

        bool isMC{false};

        bool isAsimov{false};

        // If false, the reduced VetoNu charge is not used at all: no aux files are loaded
        // and the VetoNu veto is applied on the raw charge instead (see Run()).
        bool useReducedCharge{true};

        // Controls generation of the per-event `eventID_pass` tree:
        //   Full      (default): independent pass flag per cut for every unblinded event (100% legacy-compatible).
        //   Cascading: cumulative pass flags short-circuiting heavy timing compute on failed prior cuts,
        //              preserving len(eventID_pass) == n_open_events.
        //   Off:       skips eventID_pass entirely so RDataFrame prunes heavy columns on longTracks == 0 events.
        enum class EventIdPassMode { Full, Cascading, Off };
        EventIdPassMode eventIdPassMode{EventIdPassMode::Full};
        void setEventIdPassMode(EventIdPassMode mode) { eventIdPassMode = mode; }

        // Run numbers this job was asked to process. Used to fill the meta tree (lumi),
        // independently of whether any events pass the cuts.
        void setRunNumbers(const std::vector<int>& runs) { m_runNumbers = runs; }

        // Which columns to write to the output nt tree (see config/output_columns.yaml).
        // If not set, all columns are written.
        void setOutputColumns(const ConfigUtils::OutputColumnsConfig& config) { m_outputColumnsConfig = config; }

        // Extra column definitions (see config/definitions.yaml). Required before Run().
        void setDefinitions(const ConfigUtils::DefinitionsConfig& definitions) { m_definitions = definitions; }

        // Cuts and histograms to apply (see config/cuts.yaml). Required before Run().
        void setSelection(const ConfigUtils::SelectionConfig& selection) { m_selection = selection; }

        // Optional Stage T1 Run 3 scintillator timing calibration tables directory.
        // When unset, BuildDataFrame() leaves calibrated timing columns unset while
        // still enforcing the versioned DATA blinding guard and reduced-charge policy.
        void setTimingCalibration(const std::string& calibDir);

        // ── Adding columns ───────────────────────────────────────────────────
        // All new columns (built-in C++ and config/definitions.yaml) go through these methods, so
        // they all get the same data_type handling, name checks, logging and bookkeeping.
        //   dataType: same meaning as in the YAML configs (ALL, DATA, MC = MC but not Asimov,
        //             ASIMOV = all MC)
        //   origin:   where the definition comes from (e.g. "built-in", a config file path),
        //             used in error messages and in the definition log
        // Define returns false (and does nothing) if dataType does not apply to this sample.
        // It throws if a column with that name already exists (use Redefine to replace one).

        // JIT-compiled expression, e.g. Define("pz_GeV", "pz / 1000")
        bool Define(const std::string& name, const std::string& expression,
                    DataType dataType = ALL, const std::string& origin = "built-in");

        // Compiled C++ callable, e.g. Define("x", [](float a) { return 2 * a; }, {"a"})
        template <typename F>
        bool Define(const std::string& name, F function, const ROOT::RDF::ColumnNames_t& columns,
                    DataType dataType = ALL, const std::string& origin = "built-in") {
            if (!appliesTo(dataType)) {
                DEBUG("Skipping definition ", name, " (not for this sample)");
                return false;
            }
            checkNewColumnName(name, origin);
            m_node = m_node->Define(name, function, columns);
            recordDefinition("Define", name, "<compiled C++> of (" + joinColumns(columns) + ")", dataType, origin);
            return true;
        }

        // Replace an existing column (throws if it does not exist)
        template <typename F>
        void Redefine(const std::string& name, F function, const ROOT::RDF::ColumnNames_t& columns,
                      const std::string& origin = "built-in") {
            if (!isColumnDefined(name)) {
                throw std::runtime_error(origin + ": cannot redefine '" + name + "', no column with that name exists");
            }
            m_node = m_node->Redefine(name, function, columns);
            recordDefinition("Redefine", name, "<compiled C++> of (" + joinColumns(columns) + ")", ALL, origin);
        }

        // Does a column (input branch, definition or alias) with this name exist?
        bool isColumnDefined(const std::string& columnName);

        // New name for an existing column (throws if the alias name is already taken)
        void Alias(const std::string& alias, const std::string& column, const std::string& origin = "built-in");

        // Every column added through Define / Redefine / Alias, in order (for provenance / debugging)
        struct DefinitionRecord {
            std::string kind;        // Define, Redefine or Alias
            std::string name;
            std::string expression;  // expression, "<compiled C++> of (inputs)" or the aliased column
            std::string dataType;
            std::string origin;
        };
        const std::vector<DefinitionRecord>& definitionLog() const { return m_definitionLog; }

        // Full 96-bit composite key (32-bit run + 64-bit eventID)
        static ReducedChargePolicy::EventKey makeEventKey(uint32_t run, uint64_t event) noexcept {
            return ReducedChargePolicy::EventKey{run, event};
        }
    
    private:
        TString m_mainFileTreeName;
        TString m_auxFileTreeName;

        bool m_mainChainSet{false};
        bool m_auxChainSet{false};

        std::vector<TString> m_mainFileNames{};
        std::vector<TString> m_auxFileNames{};

        TChain *m_mainChain = nullptr;
        TChain *m_auxChain = nullptr;

        std::unique_ptr<ROOT::RDataFrame> m_df;
        std::optional<ROOT::RDF::RNode> m_node;
        std::optional<ROOT::RDF::RNode> m_eventIDNode;

        std::vector<std::string> m_passedCutColNames;

        std::vector<int> m_runNumbers;

        std::optional<ConfigUtils::OutputColumnsConfig> m_outputColumnsConfig;
        std::vector<std::string> selectOutputColumns();

        // Where the VetoNu reduced charge comes from (decided in BuildDataFrame)
        enum class ReducedChargeSource { None, Aux, Native };
        ReducedChargeSource m_reducedChargeSource{ReducedChargeSource::None};
        void defineNormalizedIdentityColumns();
        void defineReducedChargeFromAux(bool hasNativeRedQ);
        void defineReducedChargeNativeOrNone();
        void applyDataBlindingGuard();

        std::vector<TString> ExpandAndSort(TString pattern);

        std::unordered_map<int, float> m_runLumiDict;
        // Good / excluded time ranges per run from the GRL (used by the GoodTimes / ExcludedTimes columns)
        std::shared_ptr<const GRLUtils::GRLTimes> m_grlTimes;
        void defineGRLTimeColumns();

        // Compatibility between NTuple versions (see Analyis.cxx):
        //   setupVetoCompatibility: old VetoSt* naming, missing Veto11 (2022-2023)
        //   setupCaloCompatibility: 2024 dual calorimeter readout (CaloLo/CaloHi instead of Calo)
        void setupVetoCompatibility();
        void setupCaloCompatibility();
        void reportColumnFallbacks() const;
        struct ColumnFallback {
            std::string target;   // requested column, e.g. Veto11_charge
            std::string source;   // column used instead, e.g. Veto10_charge
            std::string reason;   // why target is missing (for the end-of-job warning)
            std::shared_ptr<std::atomic<ULong64_t>> nUsed;  // events for which the fallback was evaluated (nullptr: not counted)
        };
        std::vector<ColumnFallback> m_columnFallbacks;
        // Define `target` as a copy of `source` that counts how often it is used (reported at the end)
        void addCountedFallback(const std::string& target, const std::string& source,
                                const std::string& origin, const std::string& reason);

        std::size_t m_nAuxDuplicateKeysLoaded{0};

        void applyCut(std::string cutExpression, std::string cutName, DataType dataType = ALL);

        // Bookkeeping for Define / Redefine / Alias
        std::vector<DefinitionRecord> m_definitionLog;
        void checkNewColumnName(const std::string& name, const std::string& origin);
        void recordDefinition(const std::string& kind, const std::string& name, const std::string& expression,
                              DataType dataType, const std::string& origin);
        static std::string joinColumns(const ROOT::RDF::ColumnNames_t& columns);
        static std::string dataTypeName(DataType dataType);

        // Column definitions from the definitions config (config/definitions.yaml)
        std::optional<ConfigUtils::DefinitionsConfig> m_definitions;
        void applyDefinitions();

        // Cuts and histograms from the selection config (config/cuts.yaml)
        std::optional<ConfigUtils::SelectionConfig> m_selection;
        void applySelection();
        void bookHistogram(const ConfigUtils::HistogramConfig& cfg);
        std::size_t m_nHistSkipped{0};

        // Does something with this data_type apply to the current sample (data / MC / Asimov)?
        bool appliesTo(DataType dataType) const;
        static DataType parseDataType(const std::string& dataType);
        // Are all 'requires' conditions met? If not, `why` explains which one is not.
        bool requirementsMet(const std::vector<std::string>& requirements, std::string& why) const;

        std::vector<ROOT::RDF::RResultPtr<TH1>> m_histResults;

        // Optional Stage T1/T2 scintillator timing calibration state (nullptr unless --timing-calib is set)
        std::shared_ptr<const TimingCalib::TimingCalibrator> m_timingCalib;
        std::vector<std::string> m_internalTimingColumns;
        void setupMCTimingCompatibility();
        void defineTimingCalibrationColumns(bool hasNativeVeto11, bool hasPreshower23, bool hasMuon);

        // Lock-free per-rdfslot cache eliminating double calibration between applyDataBlindingGuard()
        // and _timing_event_out / _timing_down_ref on unblinded CR-Prompt events (ZERO blinding leakage).
        struct alignas(64) SlotTimingCache {
            bool valid{false};
            uint32_t run{0u};
            uint64_t eventID{0ull};
            TimingCalib::EventTimingOutput evt{};
            TimingCalib::DownstreamRefResult down{};
        };
        std::shared_ptr<std::vector<SlotTimingCache>> m_timingSlotCache;
        std::shared_ptr<const AuxReducedCharge::AuxLookupTable> m_auxTable;
        std::string m_prevEventIdPassCol;

};
