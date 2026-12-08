#include "Analysis.h"
#include <algorithm>
#include <glob.h>
#include "TInterpreter.h"
#include "TLeaf.h"
#include "MessageService.hpp"
#include <set>
#include <map>
#include <regex>
#include <filesystem>
#include <numeric>
#include <cmath>
#include <limits>
#include <type_traits>
#include "GRLUtils.h"


std::vector<TString> Analysis::ExpandAndSort(TString pattern) {
    glob_t globResult;
    glob(pattern.Data(), GLOB_TILDE, nullptr, &globResult);
    
    std::vector<TString> files;
    for (size_t i = 0; i < globResult.gl_pathc; ++i)
        files.emplace_back(globResult.gl_pathv[i]);
    
    globfree(&globResult);
    std::sort(files.begin(), files.end());
    return files;
}

Analysis::Analysis() {
    ScannerIo::configureOptimalXrootdIo();
}

Analysis::Analysis(TString mainFileTreeName, const std::vector<TString>& mainFiles) 
: m_mainFileTreeName(mainFileTreeName), m_mainFileNames(mainFiles)
{   
    addMainFiles(mainFileTreeName, mainFiles);
}

Analysis::Analysis(TString mainFileTreeName, TString auxFileTreeName, const std::vector<TString>& mainFiles, const std::vector<TString>& auxFiles) 
: m_mainFileTreeName(mainFileTreeName), m_auxFileTreeName(auxFileTreeName), m_mainFileNames(mainFiles), m_auxFileNames(auxFiles)
{
    addMainFiles(mainFileTreeName, mainFiles);
    addAuxFiles(auxFileTreeName, auxFiles);
}

Analysis::Analysis(TString mainFileTreeName, TString mainFiles) 
: m_mainFileTreeName(mainFileTreeName)
{   
    auto files = ExpandAndSort(mainFiles);
    m_mainFileNames = files;
    addMainFiles(mainFileTreeName, files);
}

Analysis::Analysis(TString mainFileTreeName, TString auxFileTreeName, TString mainFiles, TString auxFiles)
: m_mainFileTreeName(mainFileTreeName), m_auxFileTreeName(auxFileTreeName)
{
    auto mainFilesList = ExpandAndSort(mainFiles);
    auto auxFilesList = ExpandAndSort(auxFiles);
    m_mainFileNames = mainFilesList;
    m_auxFileNames = auxFilesList;
    addMainFiles(mainFileTreeName, mainFilesList);
    addAuxFiles(auxFileTreeName, auxFilesList);
}

void Analysis::addMainFiles(TString mainFileTreeName, std::vector<TString> mainFiles) 
{
    ScannerIo::configureOptimalXrootdIo();
    m_mainFileTreeName = mainFileTreeName;
    m_mainFileNames = mainFiles;
    m_mainChain = new TChain(mainFileTreeName);
    INFO("Adding ", mainFiles.size(), " main files to chain:");
    for (const auto& file : mainFiles) {
        const std::string normalized = ScannerIo::normalizeEosToXrootd(file.Data());
        INFO("Adding main file: ", file);
        m_mainChain->Add(normalized.c_str());
    }
    ScannerIo::configureTreeCache(m_mainChain, {}, ScannerIo::kDefaultTreeCacheBytes);
    m_mainChainSet = true;
}

void Analysis::addMainFiles(TString mainFileTreeName, TString mainFiles) 
{   
    auto files = ExpandAndSort(mainFiles);
    addMainFiles(mainFileTreeName, files);
}

void Analysis::addAuxFiles(TString auxFileTreeName, TString auxFiles) 
{
    auto files = ExpandAndSort(auxFiles);
    addAuxFiles(auxFileTreeName, files);
}

void Analysis::addAuxFiles(TString auxFileTreeName, std::vector<TString> auxFiles) 
{

    if (!m_mainChain) {
        std::cerr << "Error: Main chain must be set up before adding aux files." << std::endl;
        return;
    }

    if (m_auxChainSet) {
        std::cerr << "Multiple aux chains not supported" << std::endl;
        return;
    }

    m_auxFileTreeName = auxFileTreeName;
    m_auxFileNames = auxFiles;
    INFO("Registered ", auxFiles.size(), " aux files (tree=", auxFileTreeName, "):");
    for (const auto& file : auxFiles) {
        INFO("Adding aux file: ", file);
    }
    m_auxChain = nullptr;
    m_auxChainSet = true;   
}

void Analysis::setGRL(const std::vector<TString>& grlJsons, const std::vector<TString>& grlCSVs) {
    m_runLumiDict = GRLUtils::getRunNumberLumiDict(grlCSVs);
    m_grlTimes = std::make_shared<const GRLUtils::GRLTimes>(GRLUtils::readGRLTimes(grlJsons));
}

namespace {
    // Define GoodTimes / ExcludedTimes as compiled lookups. Templated on the type of the eventTime
    // branch, because RDataFrame needs the exact column type for a compiled (non-JIT) Define.
    template <typename TTime>
    void defineGRLTimeColumnsImpl(Analysis& analysis, std::shared_ptr<const GRLUtils::GRLTimes> grl) {
        analysis.Define("GoodTimes",
            [grl](UInt_t run, TTime eventTime) { return grl->stable.contains(static_cast<int>(run), static_cast<long long>(eventTime)); },
            {"_run_u32", "eventTime"}, DATA);
        // Always defined (false for every event if the GRL has no excluded periods)
        analysis.Define("ExcludedTimes",
            [grl](UInt_t run, TTime eventTime) { return grl->excluded.contains(static_cast<int>(run), static_cast<long long>(eventTime)); },
            {"_run_u32", "eventTime"}, DATA);
    }

    // Typed normalizers so compiled C++ lambdas work seamlessly regardless of branch storage width.
    void defineAsU64(Analysis& analysis, const std::string& target, const std::string& src,
                     const std::string& type, const std::string& origin) {
        if      (type == "ULong64_t" || type == "unsigned long long" || type == "unsigned long")
            analysis.Define(target, [](ULong64_t v) -> ULong64_t { return v; }, {src}, ALL, origin);
        else if (type == "Long64_t"  || type == "long long"          || type == "long")
            analysis.Define(target, [](Long64_t v)  -> ULong64_t { return static_cast<ULong64_t>(v); }, {src}, ALL, origin);
        else if (type == "UInt_t"    || type == "unsigned int")
            analysis.Define(target, [](UInt_t v)    -> ULong64_t { return static_cast<ULong64_t>(v); }, {src}, ALL, origin);
        else if (type == "Int_t"     || type == "int")
            analysis.Define(target, [](Int_t v)     -> ULong64_t { return static_cast<ULong64_t>(static_cast<uint32_t>(v)); }, {src}, ALL, origin);
        else
            throw std::runtime_error(origin + ": unsupported integer type '" + type + "' for column '" + src + "'");
    }

    void defineAsU32(Analysis& analysis, const std::string& target, const std::string& src,
                     const std::string& type, const std::string& origin) {
        if      (type == "UInt_t"    || type == "unsigned int")
            analysis.Define(target, [](UInt_t v)    -> UInt_t { return v; }, {src}, ALL, origin);
        else if (type == "Int_t"     || type == "int")
            analysis.Define(target, [](Int_t v)     -> UInt_t { return static_cast<UInt_t>(v); }, {src}, ALL, origin);
        else if (type == "ULong64_t" || type == "unsigned long long" || type == "unsigned long")
            analysis.Define(target, [](ULong64_t v) -> UInt_t { return static_cast<UInt_t>(v); }, {src}, ALL, origin);
        else if (type == "Long64_t"  || type == "long long"          || type == "long")
            analysis.Define(target, [](Long64_t v)  -> UInt_t { return static_cast<UInt_t>(v); }, {src}, ALL, origin);
        else
            throw std::runtime_error(origin + ": unsupported integer type '" + type + "' for column '" + src + "'");
    }

    void defineAsI32(Analysis& analysis, const std::string& target, const std::string& src,
                     const std::string& type, const std::string& origin) {
        if      (type == "Int_t"     || type == "int")
            analysis.Define(target, [](Int_t v)     -> Int_t { return v; }, {src}, ALL, origin);
        else if (type == "UInt_t"    || type == "unsigned int")
            analysis.Define(target, [](UInt_t v)    -> Int_t { return static_cast<Int_t>(v); }, {src}, ALL, origin);
        else if (type == "Short_t"   || type == "short")
            analysis.Define(target, [](Short_t v)   -> Int_t { return static_cast<Int_t>(v); }, {src}, ALL, origin);
        else if (type == "UShort_t"  || type == "unsigned short")
            analysis.Define(target, [](UShort_t v)  -> Int_t { return static_cast<Int_t>(v); }, {src}, ALL, origin);
        else if (type == "Long64_t"  || type == "long long" || type == "long")
            analysis.Define(target, [](Long64_t v)  -> Int_t { return static_cast<Int_t>(v); }, {src}, ALL, origin);
        else if (type == "ULong64_t" || type == "unsigned long long" || type == "unsigned long")
            analysis.Define(target, [](ULong64_t v) -> Int_t { return static_cast<Int_t>(v); }, {src}, ALL, origin);
        else
            throw std::runtime_error(origin + ": unsupported integer type '" + type + "' for column '" + src + "'");
    }

    void defineAsDouble(Analysis& analysis, const std::string& target, const std::string& src,
                        const std::string& type, const std::string& origin) {
        if      (type == "Double_t"  || type == "double")
            analysis.Define(target, [](Double_t v)  -> Double_t { return v; }, {src}, ALL, origin);
        else if (type == "Float_t"   || type == "float")
            analysis.Define(target, [](Float_t v)   -> Double_t { return static_cast<Double_t>(v); }, {src}, ALL, origin);
        else if (type == "Int_t"     || type == "int")
            analysis.Define(target, [](Int_t v)     -> Double_t { return static_cast<Double_t>(v); }, {src}, ALL, origin);
        else if (type == "UInt_t"    || type == "unsigned int")
            analysis.Define(target, [](UInt_t v)    -> Double_t { return static_cast<Double_t>(v); }, {src}, ALL, origin);
        else if (type == "Long64_t"  || type == "long long" || type == "long")
            analysis.Define(target, [](Long64_t v)  -> Double_t { return static_cast<Double_t>(v); }, {src}, ALL, origin);
        else if (type == "ULong64_t" || type == "unsigned long long" || type == "unsigned long")
            analysis.Define(target, [](ULong64_t v) -> Double_t { return static_cast<Double_t>(v); }, {src}, ALL, origin);
        else
            throw std::runtime_error(origin + ": unsupported numeric type '" + type + "' for column '" + src + "'");
    }

    void defineAsFloat(Analysis& analysis, const std::string& target, const std::string& src,
                       const std::string& type, const std::string& origin) {
        if      (type == "Float_t"   || type == "float")
            analysis.Define(target, [](Float_t v)   -> Float_t { return v; }, {src}, ALL, origin);
        else if (type == "Double_t"  || type == "double")
            analysis.Define(target, [](Double_t v)  -> Float_t { return static_cast<Float_t>(v); }, {src}, ALL, origin);
        else if (type == "Int_t"     || type == "int")
            analysis.Define(target, [](Int_t v)     -> Float_t { return static_cast<Float_t>(v); }, {src}, ALL, origin);
        else if (type == "UInt_t"    || type == "unsigned int")
            analysis.Define(target, [](UInt_t v)    -> Float_t { return static_cast<Float_t>(v); }, {src}, ALL, origin);
        else
            throw std::runtime_error(origin + ": unsupported float type '" + type + "' for column '" + src + "'");
    }
}

void Analysis::defineGRLTimeColumns() {
    if (isMC) return;  // GRL time cuts are data only
    if (!m_grlTimes) {
        throw std::runtime_error("GRL not set: call Analysis::setGRL() before Run()");
    }
    for (int run : m_runNumbers) {
        if (!m_grlTimes->stable.hasRun(run)) {
            WARNING("Run ", run, " has no stable periods in the GRL: all its events will fail the 'Good times' cut.");
        }
    }
    const std::string timeType = m_node->GetColumnType("eventTime");
    if      (timeType == "Int_t"     || timeType == "int")                defineGRLTimeColumnsImpl<Int_t>(*this, m_grlTimes);
    else if (timeType == "UInt_t"    || timeType == "unsigned int")       defineGRLTimeColumnsImpl<UInt_t>(*this, m_grlTimes);
    else if (timeType == "Long64_t"  || timeType == "long long")          defineGRLTimeColumnsImpl<Long64_t>(*this, m_grlTimes);
    else if (timeType == "ULong64_t" || timeType == "unsigned long long") defineGRLTimeColumnsImpl<ULong64_t>(*this, m_grlTimes);
    else throw std::runtime_error("Unsupported type for the eventTime column: " + timeType);
}



// ── Adding columns ──────────────────────────────────────────────────────────

bool Analysis::Define(const std::string& name, const std::string& expression, DataType dataType, const std::string& origin) {
    if (!appliesTo(dataType)) {
        DEBUG("Skipping definition ", name, " (not for this sample)");
        return false;
    }
    checkNewColumnName(name, origin);
    DEBUG("Defining ", name, " = ", expression, "  [", origin, "]");
    m_node = m_node->Define(name, expression);
    recordDefinition("Define", name, expression, dataType, origin);
    return true;
}

void Analysis::Alias(const std::string& alias, const std::string& column, const std::string& origin) {
    checkNewColumnName(alias, origin);
    if (!isColumnDefined(column)) {
        throw std::runtime_error(origin + ": cannot create alias '" + alias + "' for '" + column + "', no column with that name exists");
    }
    DEBUG("Alias ", alias, " -> ", column, "  [", origin, "]");
    m_node = m_node->Alias(alias, column);
    recordDefinition("Alias", alias, column, ALL, origin);
}

void Analysis::checkNewColumnName(const std::string& name, const std::string& origin) {
    if (isColumnDefined(name)) {
        throw std::runtime_error(origin + ": cannot define '" + name + "', a column with that name already exists "
                                 "(input branch, alias or earlier definition). Please use a different name.");
    }
}

void Analysis::recordDefinition(const std::string& kind, const std::string& name, const std::string& expression,
                                DataType dataType, const std::string& origin) {
    m_definitionLog.push_back({kind, name, expression, dataTypeName(dataType), origin});
}

std::string Analysis::joinColumns(const ROOT::RDF::ColumnNames_t& columns) {
    std::string out;
    for (const auto& c : columns) out += (out.empty() ? "" : ", ") + c;
    return out;
}

std::string Analysis::dataTypeName(DataType dataType) {
    switch (dataType) {
        case ALL:    return "ALL";
        case DATA:   return "DATA";
        case MC:     return "MC";
        case ASIMOV: return "ASIMOV";
    }
    return "?";
}

bool Analysis::isColumnDefined(const std::string& columnName) {
    auto columnNames = m_node->GetColumnNames();
    return std::find(columnNames.begin(), columnNames.end(), columnName) != columnNames.end();
}

// ── Selection helpers ───────────────────────────────────────────────────────

// data_type semantics (see config/cuts.yaml):
//   ALL:    every sample
//   DATA:   data only
//   MC:     MC, but not in Asimov mode (truth selection)
//   ASIMOV: all MC, including Asimov mode
bool Analysis::appliesTo(DataType dataType) const {
    switch (dataType) {
        case ALL:    return true;
        case DATA:   return !isMC;
        case MC:     return isMC && !isAsimov;
        case ASIMOV: return isMC;
    }
    return true;
}

DataType Analysis::parseDataType(const std::string& dataType) {
    if (dataType == "ALL")    return ALL;
    if (dataType == "DATA")   return DATA;
    if (dataType == "MC")     return MC;
    if (dataType == "ASIMOV") return ASIMOV;
    throw std::runtime_error("Unknown data_type '" + dataType + "'");
}

bool Analysis::requirementsMet(const std::vector<std::string>& requirements, std::string& why) const {
    auto sourceName = [this]() -> std::string {
        switch (m_reducedChargeSource) {
            case ReducedChargeSource::Aux:    return "aux files";
            case ReducedChargeSource::Native: return "input NTuple";
            case ReducedChargeSource::None:   return "none (--no-reduced-charge)";
        }
        return "?";
    };
    for (const auto& r : requirements) {
        bool ok = true;
        if      (r == "reduced_charge")        ok = m_reducedChargeSource != ReducedChargeSource::None;
        else if (r == "aux_reduced_charge")    ok = m_reducedChargeSource == ReducedChargeSource::Aux;
        else if (r == "native_reduced_charge") ok = m_reducedChargeSource == ReducedChargeSource::Native;
        else if (r == "no_reduced_charge")     ok = m_reducedChargeSource == ReducedChargeSource::None;
        else throw std::runtime_error("Unknown requirement '" + r + "'");
        if (!ok) {
            why = "requires " + r + ", reduced charge source is " + sourceName();
            return false;
        }
    }
    return true;
}

// Book a 1D or 2D histogram at the current point of the selection
void Analysis::bookHistogram(const ConfigUtils::HistogramConfig& cfg) {
    if (!appliesTo(parseDataType(cfg.dataType))) {
        DEBUG("Skipping histogram ", cfg.name, " (data_type ", cfg.dataType, ")");
        ++m_nHistSkipped;
        return;
    }
    std::string why;
    if (!requirementsMet(cfg.requirements, why)) {
        DEBUG("Skipping histogram ", cfg.name, " (", why, ")");
        ++m_nHistSkipped;
        return;
    }
    for (const auto* axis : {&cfg.x, cfg.y ? &*cfg.y : nullptr}) {
        if (axis && !isColumnDefined(axis->variable)) {
            WARNING("Histogram '", cfg.name, "': column '", axis->variable, "' does not exist in the dataframe. Histogram not booked.");
            ++m_nHistSkipped;
            return;
        }
    }

    const auto& x = cfg.x;
    if (!cfg.y) {
        DEBUG("Booking 1D histogram ", cfg.name, " of ", x.variable);
        const auto model = x.hasEdges()
            ? ROOT::RDF::TH1DModel(cfg.name.c_str(), cfg.title.c_str(), static_cast<int>(x.edges.size()) - 1, x.edges.data())
            : ROOT::RDF::TH1DModel(cfg.name.c_str(), cfg.title.c_str(), x.nBins, x.min, x.max);
        m_histResults.push_back(m_node->Histo1D(model, x.variable));
        return;
    }

    const auto& y = *cfg.y;
    DEBUG("Booking 2D histogram ", cfg.name, " of ", y.variable, " vs ", x.variable);
    const char* n = cfg.name.c_str();
    const char* ti = cfg.title.c_str();
    const int nxe = static_cast<int>(x.edges.size()) - 1, nye = static_cast<int>(y.edges.size()) - 1;
    ROOT::RDF::TH2DModel model;
    if      (!x.hasEdges() && !y.hasEdges()) model = ROOT::RDF::TH2DModel(n, ti, x.nBins, x.min, x.max, y.nBins, y.min, y.max);
    else if ( x.hasEdges() && !y.hasEdges()) model = ROOT::RDF::TH2DModel(n, ti, nxe, x.edges.data(), y.nBins, y.min, y.max);
    else if (!x.hasEdges() &&  y.hasEdges()) model = ROOT::RDF::TH2DModel(n, ti, x.nBins, x.min, x.max, nye, y.edges.data());
    else                                     model = ROOT::RDF::TH2DModel(n, ti, nxe, x.edges.data(), nye, y.edges.data());
    m_histResults.push_back(m_node->Histo2D(model, x.variable, y.variable));
}

// Define the columns of the definitions config, in file order
void Analysis::applyDefinitions() {
    if (!m_definitions) {
        throw std::runtime_error("No definitions config set: call Analysis::setDefinitions() before Run()");
    }
    // Position of each definition in the file, to catch expressions using a definition from further down
    const auto& defs = m_definitions->definitions;
    std::unordered_map<std::string, std::size_t> position;
    for (std::size_t i = 0; i < defs.size(); ++i) position[defs[i].name] = i;
    const std::regex identifier(R"([A-Za-z_][A-Za-z0-9_]*)");

    std::size_t nDefined = 0, nSkipped = 0;
    for (std::size_t i = 0; i < defs.size(); ++i) {
        const auto& d = defs[i];
        std::string why;
        if (!requirementsMet(d.requirements, why)) {
            DEBUG("Skipping definition ", d.name, " (", why, ")");
            ++nSkipped;
            continue;
        }
        for (auto it = std::sregex_iterator(d.expression.begin(), d.expression.end(), identifier); it != std::sregex_iterator(); ++it) {
            const std::string token = it->str();
            auto pos = position.find(token);
            if (pos != position.end() && pos->second > i && !isColumnDefined(token)) {
                throw std::runtime_error(m_definitions->sourcePath + ": definition '" + d.name + "' uses '" + token +
                                         "', which is defined further down the file. Definitions are created in file order: move '" +
                                         token + "' above '" + d.name + "'.");
            }
        }
        if (Define(d.name, d.expression, parseDataType(d.dataType), m_definitions->sourcePath)) ++nDefined;
        else ++nSkipped;
    }
    INFO("Defined ", nDefined, " columns from ", m_definitions->sourcePath, " (", nSkipped,
         " skipped for this sample / reduced charge source; use -v for details).");
}

// Apply the cuts and book the histograms of the selection config, in file order
void Analysis::applySelection() {
    if (!m_selection) {
        throw std::runtime_error("No selection config set: call Analysis::setSelection() before Run()");
    }
    INFO("Applying selection from ", m_selection->sourcePath, "...");

    for (const auto& h : m_selection->histograms) bookHistogram(h);  // before any cut

    for (const auto& cut : m_selection->cuts) {
        std::string why;
        if (!requirementsMet(cut.requirements, why)) {
            INFO("Skipping cut: ", cut.name, " (", why, ")");
        } else {
            applyCut(cut.expression, cut.name, parseDataType(cut.dataType));
        }
        // Histograms attached to a cut are booked at this point of the selection even if the cut
        // itself is not applied to this sample; they have their own data_type / requires.
        for (const auto& h : cut.histograms) bookHistogram(h);
    }

    INFO("Booked ", m_histResults.size(), " histograms (", m_nHistSkipped, " skipped for this sample / reduced charge source; use -v for details).");
}

void Analysis::defineNormalizedIdentityColumns() {
    const std::string origin = "identity normalization";
    defineAsU32(*this, "_run_u32", "run", m_node->GetColumnType("run"), origin);
    m_internalTimingColumns.push_back("_run_u32");

    defineAsU64(*this, "_eventID_u64", "eventID", m_node->GetColumnType("eventID"), origin);
    m_internalTimingColumns.push_back("_eventID_u64");

    if (isColumnDefined("BCID")) {
        defineAsI32(*this, "_bcid_i32", "BCID", m_node->GetColumnType("BCID"), origin);
    } else {
        Define("_bcid_i32", [](UInt_t) -> Int_t { return -1; }, {"_run_u32"}, ALL, origin);
    }
    m_internalTimingColumns.push_back("_bcid_i32");

    if (isColumnDefined("longTracks")) {
        defineAsI32(*this, "_longTracks_i32", "longTracks", m_node->GetColumnType("longTracks"), origin);
    } else {
        Define("_longTracks_i32", [](UInt_t) -> Int_t { return 0; }, {"_run_u32"}, ALL, origin);
    }
    m_internalTimingColumns.push_back("_longTracks_i32");

    if (isColumnDefined("VetoNu0_status")) {
        defineAsI32(*this, "_vn0_status_i32", "VetoNu0_status", m_node->GetColumnType("VetoNu0_status"), origin);
    } else {
        Define("_vn0_status_i32", [](UInt_t) -> Int_t { return 0; }, {"_run_u32"}, ALL, origin);
    }
    m_internalTimingColumns.push_back("_vn0_status_i32");

    if (isColumnDefined("VetoNu1_status")) {
        defineAsI32(*this, "_vn1_status_i32", "VetoNu1_status", m_node->GetColumnType("VetoNu1_status"), origin);
    } else {
        Define("_vn1_status_i32", [](UInt_t) -> Int_t { return 0; }, {"_run_u32"}, ALL, origin);
    }
    m_internalTimingColumns.push_back("_vn1_status_i32");

    if (isColumnDefined("VetoNu0_raw_charge")) {
        defineAsFloat(*this, "_vn0_raw_f32", "VetoNu0_raw_charge", m_node->GetColumnType("VetoNu0_raw_charge"), origin);
    } else {
        Define("_vn0_raw_f32", [](UInt_t) -> Float_t { return std::numeric_limits<Float_t>::quiet_NaN(); }, {"_run_u32"}, ALL, origin);
    }
    m_internalTimingColumns.push_back("_vn0_raw_f32");

    if (isColumnDefined("VetoNu1_raw_charge")) {
        defineAsFloat(*this, "_vn1_raw_f32", "VetoNu1_raw_charge", m_node->GetColumnType("VetoNu1_raw_charge"), origin);
    } else {
        Define("_vn1_raw_f32", [](UInt_t) -> Float_t { return std::numeric_limits<Float_t>::quiet_NaN(); }, {"_run_u32"}, ALL, origin);
    }
    m_internalTimingColumns.push_back("_vn1_raw_f32");
}

// Main setup function that builds the dataframe and sets up the aux chain if present
void Analysis::BuildDataFrame() {

    if (!m_mainChainSet) {
        ERROR("Error: Main chain not set up.");
        return;
    }

    // Allow shorter use of vecops functions in strings
    // e.g. DeltaPhi rather than ROOT::VecOps::DeltaPhi 
    gInterpreter->Declare("using namespace ROOT::VecOps;");

    // C++ defines (must not rely on anything defined below)
    gInterpreter->AddIncludePath(PROJECT_INCLUDE_DIR);
    gInterpreter->Declare("#include \"RDFDefines.h\"");

    m_df   = std::make_unique<ROOT::RDataFrame>(*m_mainChain);
    m_node = *m_df;

    const bool hasNativeVeto11 = isColumnDefined("Veto11_raw_charge") || isColumnDefined("VetoSt11_raw_charge");
    const bool hasPreshower23  = isColumnDefined("Preshower2_raw_charge") && isColumnDefined("Preshower3_raw_charge");
    const bool hasMuon         = isColumnDefined("Muon0_raw_charge") && isColumnDefined("Muon1_raw_charge") &&
                                 isColumnDefined("Track_X_atMuon1") && isColumnDefined("Track_X_atMuon2");

    // Backwards compatibility with older NTuples: VetoSt* naming, missing Veto11
    setupVetoCompatibility();
    // 2024 dual calorimeter readout: Calo* -> CaloLo* if there is no single-readout Calo
    setupCaloCompatibility();

    // Normalized 64-bit eventID, 32-bit run, BCID, and VetoNu status/raw columns
    defineNormalizedIdentityColumns();

    // ── Built-in definitions ────────────────────────────────────────────────
    // These stay in C++ because the built-in reduced-charge code relies on them.
    // All other definitions are in config/definitions.yaml (applied at the end of this function).
    // Run periods (strictly non-overlapping across 2022–2026 DATA and MC families;
    // 2023/2024 boundary unified at 14000 across Analyis.cxx and TimingCalibration.cxx).
    const bool hasNativeReducedCharge = isColumnDefined("VetoNu0_reduced_charge") && isColumnDefined("VetoNu1_reduced_charge");
    Define("isCaloNuPeriod", "15821 <= run  && run <= 16924", DATA);
    Define("isCaloNuPeriod", "(200137 <= run && run <= 200147) || (200172 <= run && run <= 200183)", ASIMOV);  // all MC
    Define("is2022Period", "run < 10000", DATA);
    Define("is2022Period", "(200080 <= run && run <= 200090) || (200104 <= run && run <= 200115)", ASIMOV);
    Define("is2023Period", "10000 <= run && run < 14000", DATA);
    Define("is2023Period", "false", ASIMOV);
    Define("is2024Period", "14000 <= run && run <= 18499", DATA);
    Define("is2024Period", "(200091 <= run && run <= 200101) || (200137 <= run && run <= 200147) || (200160 <= run && run <= 200183)", ASIMOV);  // all MC
    Define("is2025Period", "18500 <= run && run < 21500", DATA);
    Define("is2025Period", "false", ASIMOV);
    Define("is2026Period", "run >= 21500", DATA);
    Define("is2026Period", "false", ASIMOV);
    Define("isDeadVetoNuRun", "run == 20667 || run == 20668 || run == 20675 || run == 20677", DATA);
    Define("isDeadVetoNuRun", "false", ASIMOV);
    Define("isBrokenPsP0013Run", hasNativeReducedCharge ? "false" : "(19413 <= run && run <= 20142)", DATA);
    Define("isBrokenPsP0013Run", "false", ASIMOV);

    // Unified p0013 Preshower effective charge (AUDIT-006, identical across Analyis.cxx & scanners)
    if (isColumnDefined("Preshower0_charge")) {
        defineAsFloat(*this, "_ps0_fit_f32", "Preshower0_charge", m_node->GetColumnType("Preshower0_charge"), "p0013 PS");
        m_internalTimingColumns.push_back("_ps0_fit_f32");
        if (isColumnDefined("Preshower0_raw_charge")) {
            defineAsFloat(*this, "_ps0_raw_f32", "Preshower0_raw_charge", m_node->GetColumnType("Preshower0_raw_charge"), "p0013 PS");
        } else {
            Define("_ps0_raw_f32", [](UInt_t) -> Float_t { return std::numeric_limits<Float_t>::quiet_NaN(); }, {"_run_u32"}, ALL, "p0013 PS");
        }
        m_internalTimingColumns.push_back("_ps0_raw_f32");
        Define("Preshower0_charge_eff",
            [](bool brokenPs, Float_t qFit, Float_t qRaw) -> Float_t {
                return ReducedChargePolicy::computeEffectivePreshowerCharge(brokenPs, qFit, qRaw);
            },
            {"isBrokenPsP0013Run", "_ps0_fit_f32", "_ps0_raw_f32"}, DATA, "p0013 PS");
        Define("Preshower0_charge_eff",
            [](Float_t qFit) -> Float_t {
                return ReducedChargePolicy::computeEffectivePreshowerCharge(false, qFit, qFit);
            },
            {"_ps0_fit_f32"}, ASIMOV, "p0013 PS");
    }
    if (isColumnDefined("Preshower1_charge")) {
        defineAsFloat(*this, "_ps1_fit_f32", "Preshower1_charge", m_node->GetColumnType("Preshower1_charge"), "p0013 PS");
        m_internalTimingColumns.push_back("_ps1_fit_f32");
        if (isColumnDefined("Preshower1_raw_charge")) {
            defineAsFloat(*this, "_ps1_raw_f32", "Preshower1_raw_charge", m_node->GetColumnType("Preshower1_raw_charge"), "p0013 PS");
        } else {
            Define("_ps1_raw_f32", [](UInt_t) -> Float_t { return std::numeric_limits<Float_t>::quiet_NaN(); }, {"_run_u32"}, ALL, "p0013 PS");
        }
        m_internalTimingColumns.push_back("_ps1_raw_f32");
        Define("Preshower1_charge_eff",
            [](bool brokenPs, Float_t qFit, Float_t qRaw) -> Float_t {
                return ReducedChargePolicy::computeEffectivePreshowerCharge(brokenPs, qFit, qRaw);
            },
            {"isBrokenPsP0013Run", "_ps1_fit_f32", "_ps1_raw_f32"}, DATA, "p0013 PS");
        Define("Preshower1_charge_eff",
            [](Float_t qFit) -> Float_t {
                return ReducedChargePolicy::computeEffectivePreshowerCharge(false, qFit, qFit);
            },
            {"_ps1_fit_f32"}, ASIMOV, "p0013 PS");
    }

    // Scintillator status flags (data only; used by the built-in GoodScintillatorStatus & CaloNu cleaning)
    if (!isMC) {
        Define("BadVetoStatus", "Veto20_status == 528 || Veto21_status == 528", DATA);
        Define("GoodVetoNuStatus", "((VetoNu0_status == 0 || VetoNu0_status == 1) && (VetoNu1_status == 0 || VetoNu1_status == 1)) || (VetoNu0_status == 0 && VetoNu1_status == 16)", DATA);
    }

    // ── VetoNu reduced charge ─────────────────────────────────────────────
    // Priority: 1) aux (waveform) NTuples, 2) branches already in the input NTuple, 3) stop with an error.
    // --no-reduced-charge skips all of this and the VetoNu veto uses the raw charge instead.
    if (!useReducedCharge) {
        m_reducedChargeSource = ReducedChargeSource::None;
        INFO("Reduced charge disabled (--no-reduced-charge): VetoNu veto will use the raw charge.");
        defineReducedChargeNativeOrNone();
    } else if (m_auxChainSet) {
        m_reducedChargeSource = ReducedChargeSource::Aux;
        if (hasNativeReducedCharge) {
            WARNING("Input NTuple already contains VetoNu*_reduced_charge, but aux files were provided: the aux values take priority and will overwrite them.");
        }
        INFO("Reduced charge source: aux (waveform) NTuples.");
        defineReducedChargeFromAux(hasNativeReducedCharge);
    } else if (hasNativeReducedCharge) {
        m_reducedChargeSource = ReducedChargeSource::Native;
        INFO("Reduced charge source: branches in the input NTuple.");
        if (!isMC) {
            WARNING("Collision data is using native NTuple VetoNu*_reduced_charge without aux waveform override; ensure file_config_run3.yaml is passed for calibrated Run 3 reduced charge.");
        }
        defineReducedChargeNativeOrNone();
    } else {
        ERROR("The selection uses the VetoNu reduced charge, but no aux (waveform) files were provided and the input NTuple has no VetoNu*_reduced_charge branches.");
        ERROR("Either add 'waveform_paths' for this run to the file config, or run with --no-reduced-charge to veto on the raw VetoNu charge.");
        throw std::runtime_error("Reduced charge not available");
    }


    defineGRLTimeColumns();  // GoodTimes / ExcludedTimes (data only)

    if (m_timingCalib) {
        if (isMC) {
            setupMCTimingCompatibility();
        }
        defineTimingCalibrationColumns(hasNativeVeto11, hasPreshower23, hasMuon);
    }

    // ── Definitions from config/definitions.yaml ────────────────────────────
    // After all built-in columns, so they can use them (period flags, reduced charge, GoodTimes, ...)
    applyDefinitions();

    // ── MANDATORY COLLISION DATA BLINDING GUARD (AUDIT-001) ─────────────────
    // Enforced as a single, conservative, versioned unnamed RDataFrame filter on DATA
    // BEFORE m_eventIDNode, BEFORE nEventsBeforeCuts, BEFORE any pre-cut histograms,
    // BEFORE cutflow, and BEFORE snapshots. Masked SR-ZoneB mock DATA events disappear
    // with exact zero diff from every persisted output and count.
    applyDataBlindingGuard();

    // Summary of all added columns (full list with -v)
    std::map<std::string, int> perOrigin;
    for (const auto& r : m_definitionLog) perOrigin[r.origin]++;
    std::string summary;
    for (const auto& [origin, n] : perOrigin) summary += (summary.empty() ? "" : ", ") + std::to_string(n) + " " + origin;
    INFO("Added ", m_definitionLog.size(), " columns: ", summary, ".");
    for (const auto& r : m_definitionLog) DEBUG("  ", r.kind, " ", r.name, " = ", r.expression, "  [", r.dataType, ", ", r.origin, "]");


    // This needs to go AFTER all definitions AND AFTER applyDataBlindingGuard() so
    // eventID_pass inherits the blinding filter and never contains blinded SR-ZoneB rows.
    m_prevEventIdPassCol.clear();
    if (eventIdPassMode != EventIdPassMode::Off) {
        m_eventIDNode = m_node;
    } else {
        m_eventIDNode.reset();
    }
}

// Load the reduced VetoNu charge from the aux (waveform) NTuples via the shared
// multi-threaded flat sorted 96-bit (uint32_t run, uint64_t eventID) table, detect
// duplicate keys fail-closed, cross-check BCID when available, and evaluate the
// unified ReducedChargePolicy state machine.
void Analysis::defineReducedChargeFromAux(bool hasNativeRedQ) {
    std::vector<std::string> auxPaths;
    auxPaths.reserve(m_auxFileNames.size());
    for (const auto& f : m_auxFileNames) {
        auxPaths.emplace_back(f.Data());
    }
    const int nAuxThreads = static_cast<int>(std::max(1u, ROOT::GetThreadPoolSize()));
    const std::string auxTreeName = m_auxFileTreeName.Length() > 0 ? std::string(m_auxFileTreeName.Data()) : std::string("tree");

    auto auxTable = std::make_shared<AuxReducedCharge::AuxLookupTable>(
        AuxReducedCharge::AuxLookupTable::load(auxPaths, nAuxThreads, auxTreeName, ScannerIo::kDefaultTreeCacheBytes));
    if (auxTable->nTotalEntriesRead == 0) {
        ERROR("Warning: Aux chain has no entries. Check aux file paths and tree name.");
        throw std::runtime_error("Unable to open aux files.");
    }
    m_auxTable = auxTable;
    m_nAuxDuplicateKeysLoaded = auxTable->nDuplicateKeys;

    INFO("Loaded ", auxTable->size(), " unique 64-bit (run, eventID) aux keys from ", auxTable->nTotalEntriesRead,
         " entries (event type=", auxTable->firstEventType,
         ", has_bcid=", (auxTable->anyHasBcid ? 1 : 0),
         ", has_flags=", (auxTable->anyHasMetaFlags ? 1 : 0),
         ", threads=", nAuxThreads, ").");
    if (m_nAuxDuplicateKeysLoaded > 0) {
        ERROR("Detected ", m_nAuxDuplicateKeysLoaded,
              " duplicate (run, eventID) entries in aux chain! All conflicting keys marked FAIL-CLOSED.");
    }

    // Strict reference waveform status: passes ONLY 0 and 512 (rejects bit 4 = 16 GFIT_FAILED,
    // bit 1 = 2 SECONDARY, bit 2 = 4 WAVE_OVERFLOW, negative sentinels, unknown bits).
    Define("GoodVeto20Hit",     [](int status) { return ReducedChargePolicy::isStrictGoodTimingStatus(status); }, {"Veto20_status"});
    Define("GoodVeto21Hit",     [](int status) { return ReducedChargePolicy::isStrictGoodTimingStatus(status); }, {"Veto21_status"});
    Define("GoodPreshower0Hit", [](int status) { return ReducedChargePolicy::isStrictGoodTimingStatus(status); }, {"Preshower0_status"});
    Define("GoodPreshower1Hit", [](int status) { return ReducedChargePolicy::isStrictGoodTimingStatus(status); }, {"Preshower1_status"});
    if (isColumnDefined("Timing0_status") && isColumnDefined("Timing1_status") &&
        isColumnDefined("Timing2_status") && isColumnDefined("Timing3_status")) {
        Define("GoodTimingHit",
            [](int s0, int s1, int s2, int s3) {
                return ReducedChargePolicy::isStrictGoodTimingStatus(s0) ||
                       ReducedChargePolicy::isStrictGoodTimingStatus(s1) ||
                       ReducedChargePolicy::isStrictGoodTimingStatus(s2) ||
                       ReducedChargePolicy::isStrictGoodTimingStatus(s3);
            },
            {"Timing0_status", "Timing1_status", "Timing2_status", "Timing3_status"});
    } else {
        Define("GoodTimingHit", "false");
    }

    Define("TimingOK",
        [hasNativeRedQ](UInt_t runNum, bool v20, bool v21, bool ps0, bool ps1, bool trig) -> bool {
            const bool brokenP0013PS = (!hasNativeRedQ) && (runNum >= 19413u && runNum <= 20142u);
            return AuxReducedCharge::AuxLookupTable::evaluateTimingOK(
                static_cast<uint32_t>(runNum), brokenP0013PS, v20, v21, ps0, ps1, trig);
        },
        {"_run_u32", "GoodVeto20Hit", "GoodVeto21Hit", "GoodPreshower0Hit", "GoodPreshower1Hit", "GoodTimingHit"});
    if (!isMC) Define("GoodScintillatorStatus", "TimingOK && GoodVetoNuStatus && !BadVetoStatus", DATA);

    const bool sampleIsMC = isMC;
    auto makeEvalFn = [auxTable, sampleIsMC](bool isLayer0) {
        return [auxTable, sampleIsMC, isLayer0](UInt_t runNum, ULong64_t eventID64, Int_t physBcid,
                                                Int_t longTracks, bool timingOK, Int_t vnStatus,
                                                Float_t rawCharge) -> ReducedChargePolicy::LayerEvaluation {
            ReducedChargePolicy::LayerInput in;
            in.useReducedCharge = true;
            in.isAuxSource = true;
            in.isMC = sampleIsMC;
            in.timingOK = timingOK;
            in.longTracks = longTracks;
            in.vnStatus = vnStatus;
            in.qRaw = rawCharge;

            const AuxReducedCharge::AuxLookupRow* row =
                auxTable->find(static_cast<uint32_t>(runNum), static_cast<uint64_t>(eventID64));
            if (row != nullptr) {
                in.auxFound = true;
                in.auxDuplicateConflict = row->duplicateConflict;
                in.hasAuxMetaFlags = row->hasMetaFlags;
                in.auxMetaFlags = isLayer0 ? row->flags0 : row->flags1;
                in.qRedIn = isLayer0 ? row->q0 : row->q1;
                in.auxBcidMismatch = AuxReducedCharge::AuxLookupTable::isBcidMismatch(physBcid, *row);
            } else {
                in.auxFound = false;
                in.qRedIn = std::numeric_limits<float>::quiet_NaN();
            }
            return ReducedChargePolicy::evaluateLayer(in);
        };
    };

    Define("_rc_eval_vn0", makeEvalFn(true),
           {"_run_u32", "_eventID_u64", "_bcid_i32", "_longTracks_i32", "TimingOK", "_vn0_status_i32", "_vn0_raw_f32"},
           ALL, "aux reduced charge");
    Define("_rc_eval_vn1", makeEvalFn(false),
           {"_run_u32", "_eventID_u64", "_bcid_i32", "_longTracks_i32", "TimingOK", "_vn1_status_i32", "_vn1_raw_f32"},
           ALL, "aux reduced charge");
    m_internalTimingColumns.push_back("_rc_eval_vn0");
    m_internalTimingColumns.push_back("_rc_eval_vn1");

    // If the input also has native reduced-charge branches, Redefine them with the unified aux state
    auto defineOrRedefine = [this](const std::string& name, auto f, const ROOT::RDF::ColumnNames_t& cols) {
        if (isColumnDefined(name)) Redefine(name, f, cols, "aux reduced charge");
        else                       Define(name, f, cols, ALL, "aux reduced charge");
    };

    defineOrRedefine("VetoNu0_reduced_charge",
                     [](const ReducedChargePolicy::LayerEvaluation& e) -> Float_t { return e.effectiveRedQ; },
                     {"_rc_eval_vn0"});
    defineOrRedefine("VetoNu1_reduced_charge",
                     [](const ReducedChargePolicy::LayerEvaluation& e) -> Float_t { return e.effectiveRedQ; },
                     {"_rc_eval_vn1"});

    Define("AuxLookupSuccess",
        [auxTable](UInt_t runNum, ULong64_t eventID64, Int_t physBcid, Int_t longTracks) -> bool {
            if (longTracks <= 0) return true;
            const AuxReducedCharge::AuxLookupRow* row =
                auxTable->find(static_cast<uint32_t>(runNum), static_cast<uint64_t>(eventID64));
            if (row == nullptr) return false;
            if (row->duplicateConflict) return false;
            if (AuxReducedCharge::AuxLookupTable::isBcidMismatch(physBcid, *row)) return false;
            return true;
        },
        {"_run_u32", "_eventID_u64", "_bcid_i32", "_longTracks_i32"}, ALL, "aux reduced charge");

    Define("validReducedVetoNu0Charge",
           [](const ReducedChargePolicy::LayerEvaluation& e) -> bool { return e.valid; },
           {"_rc_eval_vn0"}, ALL, "aux reduced charge");
    Define("validReducedVetoNu1Charge",
           [](const ReducedChargePolicy::LayerEvaluation& e) -> bool { return e.valid; },
           {"_rc_eval_vn1"}, ALL, "aux reduced charge");

    // Side-effect-free fallback columns (post-guard counters computed lazily in Run()).
    // Fail-closed: if fallback is required AND zoneA is false (e.g., duplicate/missing aux,
    // nonfinite raw, missing waveform), return +99999.f so legacy cuts.yaml '< 40' rejects it.
    Define("fallbackVetoNu0Charge",
        [](const ReducedChargePolicy::LayerEvaluation& e, Float_t qRaw) -> Float_t {
            if (!e.usedFallback) return -1234.f;
            if (!e.zoneA && (!std::isfinite(qRaw) || qRaw < ReducedChargePolicy::kRawChargeFallbackZoneACutPC)) {
                return 99999.f;
            }
            return qRaw;
        }, {"_rc_eval_vn0", "_vn0_raw_f32"}, ALL, "aux reduced charge");
    Define("fallbackVetoNu1Charge",
        [](const ReducedChargePolicy::LayerEvaluation& e, Float_t qRaw) -> Float_t {
            if (!e.usedFallback) return -1234.f;
            if (!e.zoneA && (!std::isfinite(qRaw) || qRaw < ReducedChargePolicy::kRawChargeFallbackZoneACutPC)) {
                return 99999.f;
            }
            return qRaw;
        }, {"_rc_eval_vn1", "_vn1_raw_f32"}, ALL, "aux reduced charge");

    Define("VetoNu0_rc_reason",
           [](const ReducedChargePolicy::LayerEvaluation& e) -> uint8_t { return static_cast<uint8_t>(e.reason); },
           {"_rc_eval_vn0"}, ALL, "aux reduced charge");
    Define("VetoNu1_rc_reason",
           [](const ReducedChargePolicy::LayerEvaluation& e) -> uint8_t { return static_cast<uint8_t>(e.reason); },
           {"_rc_eval_vn1"}, ALL, "aux reduced charge");
    Define("VetoNu0_rc_flags",
           [](const ReducedChargePolicy::LayerEvaluation& e) -> uint32_t { return e.flags; },
           {"_rc_eval_vn0"}, ALL, "aux reduced charge");
    Define("VetoNu1_rc_flags",
           [](const ReducedChargePolicy::LayerEvaluation& e) -> uint32_t { return e.flags; },
           {"_rc_eval_vn1"}, ALL, "aux reduced charge");
    Define("VetoNu0_rc_saturated",
           [](const ReducedChargePolicy::LayerEvaluation& e) -> bool { return e.saturated; },
           {"_rc_eval_vn0"}, ALL, "aux reduced charge");
    Define("VetoNu1_rc_saturated",
           [](const ReducedChargePolicy::LayerEvaluation& e) -> bool { return e.saturated; },
           {"_rc_eval_vn1"}, ALL, "aux reduced charge");
    Define("VetoNu0_zone_a",
           [](const ReducedChargePolicy::LayerEvaluation& e) -> bool { return e.zoneA; },
           {"_rc_eval_vn0"}, ALL, "aux reduced charge");
    Define("VetoNu1_zone_a",
           [](const ReducedChargePolicy::LayerEvaluation& e) -> bool { return e.zoneA; },
           {"_rc_eval_vn1"}, ALL, "aux reduced charge");
}

// Unified reduced-charge state machine for Native NTuple branches and --no-reduced-charge
// across ALL eras (2022-2026) and MC.
void Analysis::defineReducedChargeNativeOrNone() {
    const bool useRed = (m_reducedChargeSource == ReducedChargeSource::Native);
    const bool sampleIsMC = isMC;
    const std::string origin = useRed ? "native reduced charge" : "raw charge (--no-reduced-charge)";

    if (useRed) {
        defineAsFloat(*this, "_vn0_native_red_f32", "VetoNu0_reduced_charge", m_node->GetColumnType("VetoNu0_reduced_charge"), origin);
        defineAsFloat(*this, "_vn1_native_red_f32", "VetoNu1_reduced_charge", m_node->GetColumnType("VetoNu1_reduced_charge"), origin);
        m_internalTimingColumns.push_back("_vn0_native_red_f32");
        m_internalTimingColumns.push_back("_vn1_native_red_f32");

        auto evalNative = [sampleIsMC](Int_t longTracks, Int_t vnStatus, Float_t qRedIn, Float_t qRaw) -> ReducedChargePolicy::LayerEvaluation {
            ReducedChargePolicy::LayerInput in;
            in.useReducedCharge = true;
            in.isAuxSource = false;
            in.isMC = sampleIsMC;
            in.longTracks = longTracks;
            in.vnStatus = vnStatus;
            in.qRedIn = qRedIn;
            in.qRaw = qRaw;
            return ReducedChargePolicy::evaluateLayer(in);
        };

        Define("_rc_eval_vn0", evalNative, {"_longTracks_i32", "_vn0_status_i32", "_vn0_native_red_f32", "_vn0_raw_f32"}, ALL, origin);
        Define("_rc_eval_vn1", evalNative, {"_longTracks_i32", "_vn1_status_i32", "_vn1_native_red_f32", "_vn1_raw_f32"}, ALL, origin);
        m_internalTimingColumns.push_back("_rc_eval_vn0");
        m_internalTimingColumns.push_back("_rc_eval_vn1");

        Redefine("VetoNu0_reduced_charge",
                 [](const ReducedChargePolicy::LayerEvaluation& e) -> Float_t { return e.effectiveRedQ; },
                 {"_rc_eval_vn0"}, origin);
        Redefine("VetoNu1_reduced_charge",
                 [](const ReducedChargePolicy::LayerEvaluation& e) -> Float_t { return e.effectiveRedQ; },
                 {"_rc_eval_vn1"}, origin);

        Define("validReducedVetoNu0Charge",
               [](const ReducedChargePolicy::LayerEvaluation& e) -> bool { return e.valid; },
               {"_rc_eval_vn0"}, ALL, origin);
        Define("validReducedVetoNu1Charge",
               [](const ReducedChargePolicy::LayerEvaluation& e) -> bool { return e.valid; },
               {"_rc_eval_vn1"}, ALL, origin);
    } else {
        auto evalNone = [sampleIsMC](Int_t longTracks, Int_t vnStatus, Float_t qRaw) -> ReducedChargePolicy::LayerEvaluation {
            ReducedChargePolicy::LayerInput in;
            in.useReducedCharge = false;
            in.isAuxSource = false;
            in.isMC = sampleIsMC;
            in.longTracks = longTracks;
            in.vnStatus = vnStatus;
            in.qRedIn = -1.0f;
            in.qRaw = qRaw;
            return ReducedChargePolicy::evaluateLayer(in);
        };

        Define("_rc_eval_vn0", evalNone, {"_longTracks_i32", "_vn0_status_i32", "_vn0_raw_f32"}, ALL, origin);
        Define("_rc_eval_vn1", evalNone, {"_longTracks_i32", "_vn1_status_i32", "_vn1_raw_f32"}, ALL, origin);
        m_internalTimingColumns.push_back("_rc_eval_vn0");
        m_internalTimingColumns.push_back("_rc_eval_vn1");
    }

    Define("VetoNu0_rc_reason",
           [](const ReducedChargePolicy::LayerEvaluation& e) -> uint8_t { return static_cast<uint8_t>(e.reason); },
           {"_rc_eval_vn0"}, ALL, origin);
    Define("VetoNu1_rc_reason",
           [](const ReducedChargePolicy::LayerEvaluation& e) -> uint8_t { return static_cast<uint8_t>(e.reason); },
           {"_rc_eval_vn1"}, ALL, origin);
    Define("VetoNu0_rc_flags",
           [](const ReducedChargePolicy::LayerEvaluation& e) -> uint32_t { return e.flags; },
           {"_rc_eval_vn0"}, ALL, origin);
    Define("VetoNu1_rc_flags",
           [](const ReducedChargePolicy::LayerEvaluation& e) -> uint32_t { return e.flags; },
           {"_rc_eval_vn1"}, ALL, origin);
    Define("VetoNu0_rc_saturated",
           [](const ReducedChargePolicy::LayerEvaluation& e) -> bool { return e.saturated; },
           {"_rc_eval_vn0"}, ALL, origin);
    Define("VetoNu1_rc_saturated",
           [](const ReducedChargePolicy::LayerEvaluation& e) -> bool { return e.saturated; },
           {"_rc_eval_vn1"}, ALL, origin);
    Define("VetoNu0_zone_a",
           [](const ReducedChargePolicy::LayerEvaluation& e) -> bool { return e.zoneA; },
           {"_rc_eval_vn0"}, ALL, origin);
    Define("VetoNu1_zone_a",
           [](const ReducedChargePolicy::LayerEvaluation& e) -> bool { return e.zoneA; },
           {"_rc_eval_vn1"}, ALL, origin);
}

namespace {
    // Column `target` that returns `source` and counts how often it is evaluated.
    // Typed (compiled) Define, so it needs the exact column type.
    template <typename T>
    void defineCountedFallback(Analysis& analysis, const std::string& target, const std::string& source,
                               std::shared_ptr<std::atomic<ULong64_t>> counter, const std::string& origin) {
        analysis.Define(target,
            [counter](T value) { counter->fetch_add(1, std::memory_order_relaxed); return value; },
            {source}, ALL, origin);
    }
}

// Backwards compatibility with older NTuples:
//  1) Old NTuples name the veto scintillator branches VetoSt<N>_<var> instead of Veto<N>_<var>.
//     Every VetoSt<N>_<var> gets an alias Veto<N>_<var>, so the code can always use the new names.
//  2) Veto11 was not read out in 2022-2023 (no free digitiser channel).
//    If the input has no Veto11_* branches at all, every Veto11_<var> is defined
//     as the corresponding Veto10_<var>. Its use is counted, and reportColumnFallbacks() prints a
//     warning at the end of the job for every Veto11 column that was actually used.
void Analysis::setupVetoCompatibility() {
    // 1) VetoSt<N>_<var> -> Veto<N>_<var>
    const std::regex oldVetoName(R"(^VetoSt(\d+)_(.+)$)");
    std::vector<std::string> aliased;
    for (const auto& col : m_node->GetColumnNames()) {
        std::smatch m;
        if (!std::regex_match(col, m, oldVetoName)) continue;
        const std::string newName = "Veto" + m[1].str() + "_" + m[2].str();
        if (isColumnDefined(newName)) continue;
        Alias(newName, col, "Veto compatibility (old VetoSt naming)");
        aliased.push_back(col + " -> " + newName);
    }
    if (!aliased.empty()) {
        INFO("Old NTuple naming: aliased ", aliased.size(), " VetoSt* branches to the Veto* names (e.g. ", aliased.front(), ").");
        for (const auto& a : aliased) DEBUG("  alias: ", a);
    }

    // 2) Veto11 -> Veto10 fallback if the input has no Veto11 branches
    const auto columns = m_node->GetColumnNames();  // includes the aliases above
    const bool hasVeto11 = std::any_of(columns.begin(), columns.end(),
                                       [](const std::string& c) { return c.rfind("Veto11_", 0) == 0; });
    if (hasVeto11) return;

    std::size_t nVeto11 = 0;
    for (const auto& source : columns) {
        if (source.rfind("Veto10_", 0) != 0) continue;
        addCountedFallback("Veto11_" + source.substr(7), source,
                           "Veto compatibility (Veto11 fallback)", "no Veto11 in 2022-2023");
        ++nVeto11;
    }

    if (nVeto11 > 0) {
        INFO("No Veto11 branches in the input (Veto11 was not read out in 2022-2023): ", nVeto11,
             " Veto11_* columns will fall back to the Veto10_* values if used. A warning is printed at the end if they are.");
    }
}

// Define `target` as a counted copy of `source` (see ColumnFallback)
void Analysis::addCountedFallback(const std::string& target, const std::string& source,
                                  const std::string& origin, const std::string& reason) {
    const std::string type = m_node->GetColumnType(source);
    auto counter = std::make_shared<std::atomic<ULong64_t>>(0);

    if      (type == "Float_t"  || type == "float")  defineCountedFallback<Float_t >(*this, target, source, counter, origin);
    else if (type == "Double_t" || type == "double") defineCountedFallback<Double_t>(*this, target, source, counter, origin);
    else if (type == "Int_t"    || type == "int")    defineCountedFallback<Int_t   >(*this, target, source, counter, origin);
    else if (type == "UInt_t"   || type == "unsigned int") defineCountedFallback<UInt_t>(*this, target, source, counter, origin);
    else if (type == "Bool_t"   || type == "bool")   defineCountedFallback<Bool_t  >(*this, target, source, counter, origin);
    else {
        // Unexpected type: plain copy, use not counted
        Define(target, source, ALL, origin);
        counter = nullptr;
    }
    m_columnFallbacks.push_back({target, source, reason, counter});
}

// 2024 dual calorimeter readout: from 2024 the calorimeter PMTs are read out with a low- and a
// high-gain channel, CaloLo<N>_<var> / CaloHi<N>_<var> (and CaloLo_total_<var> / CaloHi_total_<var>),
// instead of the single readout Calo<N>_<var> / Calo_total_<var> of earlier data (and of the MC).
void Analysis::setupCaloCompatibility() {
    const auto columns = m_node->GetColumnNames();
    const std::regex singleReadout(R"(^Calo(\d+|_total)_.+$)");   // Calo0_charge, Calo_total_E_EM (not CaloNu*, CaloLo*, CaloHi*)
    const std::regex loReadout(R"(^CaloLo(\d+|_total)_(.+)$)");    // CaloLo0_charge, CaloLo_total_E_EM

    const bool hasSingleReadout = std::any_of(columns.begin(), columns.end(),
                                              [&](const std::string& c) { return std::regex_match(c, singleReadout); });
    if (hasSingleReadout) return;

    std::vector<std::string> added;
    for (const auto& source : columns) {
        std::smatch m;
        if (!std::regex_match(source, m, loReadout)) continue;
        const std::string target = "Calo" + m[1].str() + "_" + m[2].str();
        if (isColumnDefined(target)) continue;
        addCountedFallback(target, source, "Calo compatibility (2024 CaloLo readout)",
                           "2024 dual calorimeter readout, CaloLo stands in for Calo");
        added.push_back(source + " -> " + target);
    }
    if (!added.empty()) {
        INFO("2024 dual calorimeter readout (CaloLo/CaloHi) and no single-readout Calo branches: ", added.size(),
             " Calo* columns will use the CaloLo values if used (e.g. ", added.front(), "). A warning is printed at the end if they are.");
    }
}

// Warn about every fallback column that was actually used in the event loop
void Analysis::reportColumnFallbacks() const {
    for (const auto& fb : m_columnFallbacks) {
        if (!fb.nUsed) {
            WARNING("'", fb.target, "' is not in the input NTuple (", fb.reason, ") and was defined as '", fb.source,
                    "' (use not counted for this column type).");
        } else if (fb.nUsed->load() > 0) {
            WARNING("'", fb.target, "' is not in the input NTuple (", fb.reason, "): '", fb.source,
                    "' was used instead for ", fb.nUsed->load(), " events.");
        }
    }
}

// Columns written to the output nt tree, from the output columns config (all columns if no config set)
std::vector<std::string> Analysis::selectOutputColumns() {
    auto allColumns = m_node->GetColumnNames();
    const std::set<std::string> internalTiming(m_internalTimingColumns.begin(), m_internalTimingColumns.end());
    if (!internalTiming.empty()) {
        allColumns.erase(
            std::remove_if(allColumns.begin(), allColumns.end(),
                           [&](const std::string& c) { return internalTiming.count(c) > 0; }),
            allColumns.end());
    }
    if (!m_outputColumnsConfig) {
        INFO("No output columns config set: saving all ", allColumns.size(), " columns to ", m_mainFileTreeName, ".");
        return allColumns;
    }
    // Fallback columns (e.g. Veto11 -> Veto10) are compatibility shims, not real branches or framework
    // variables: they are never included by the save_all_* switches, only if a keep entry asks for them
    std::vector<std::string> fallbackColumns = m_internalTimingColumns;
    for (const auto& fb : m_columnFallbacks) fallbackColumns.push_back(fb.target);
    const auto columns = ConfigUtils::selectOutputColumns(allColumns, m_node->GetDefinedColumnNames(), *m_outputColumnsConfig, isMC, fallbackColumns);
    INFO("Saving ", columns.size(), " of ", allColumns.size(), " columns to ", m_mainFileTreeName,
         " (config: ", m_outputColumnsConfig->sourcePath, "). Use -v to list them.");
    for (const auto& c : columns) DEBUG("  saving column: ", c);
    return columns;
}

void replaceAll(std::string& str, const std::string& from, const std::string& to) {
    if (from.empty()) return;
    size_t pos = 0;
    while ((pos = str.find(from, pos)) != std::string::npos) {
        str.replace(pos, from.length(), to);
        pos += to.length();
    }
}

void Analysis::applyCut(std::string cutExpression, std::string cutName, DataType dataType) {

    if (!appliesTo(dataType)) {
        INFO("Skipping cut for ", (isAsimov ? "Asimov" : (isMC ? "MC" : "data")), ": ", cutName);
        return;
    }

    INFO("Applying cut: ", cutName, " (", cutExpression, ")");

    std::string pass_cut_name = "passed_" + cutName;
    const std::vector<std::pair<std::string, std::string>> replacements = {
        {"<=", "leq"}, {">=", "geq"}, {"==", "eq"}, {"=", "eq"},
        {"<",  "lt"},  {">",  "gt"},
        {" ",  "_"}, {"&&", "and"}, {"||", "or"}, {"&", "and"}, {"|", "or"}, {"!", "not"},
        {"(", ""}, {")", ""}, {".", "_"}, {"/", "_"}, {"\\", "_"}, {"[", "_"}, {"]", "_"}, 
        {"-", "minus"}, {"+", "plus"}, {"*", "times"}, {"%", "percent"}, {"^", "caret"}
    };

    for (const auto& [from, to] : replacements) {
        replaceAll(pass_cut_name, from, to);
    }
    
    if (std::find(m_passedCutColNames.begin(), m_passedCutColNames.end(), pass_cut_name) != m_passedCutColNames.end()) {
        throw std::runtime_error("Cut name '" + cutName + "' gives the eventID_pass flag '" + pass_cut_name +
                                 "', which is already used by another cut. Please rename one of the cuts.");
    }
    m_passedCutColNames.push_back(pass_cut_name);
    if (eventIdPassMode == EventIdPassMode::Full) {
        m_eventIDNode = m_eventIDNode->Define(pass_cut_name, cutExpression);
    } else if (eventIdPassMode == EventIdPassMode::Cascading) {
        const std::string cascExpr = m_prevEventIdPassCol.empty()
            ? ("static_cast<bool>(" + cutExpression + ")")
            : (m_prevEventIdPassCol + " && static_cast<bool>(" + cutExpression + ")");
        m_eventIDNode = m_eventIDNode->Define(pass_cut_name, cascExpr);
        m_prevEventIdPassCol = pass_cut_name;
    }
    
    m_node = m_node->Filter(cutExpression, cutName);

}

namespace {

using RawInputArray = std::array<TimingCalib::RawChannelInput, TimingCalib::kNumChannels>;

struct StationPairInput {
    TimingCalib::RawChannelInput ch0;
    TimingCalib::RawChannelInput ch1;
};

struct NoSmearTimingRef {
    double t0DownNoSmear{std::numeric_limits<double>::quiet_NaN()};
    double vn0DtNoSmear{std::numeric_limits<double>::quiet_NaN()};
    double vn1DtNoSmear{std::numeric_limits<double>::quiet_NaN()};
};

inline void extractPosAtIdx(Int_t idx,
                            const ROOT::VecOps::RVec<double>& tkX,
                            const ROOT::VecOps::RVec<double>& tkY,
                            double& xOut,
                            double& yOut,
                            bool& validOut) noexcept {
    xOut = 999999.0;
    yOut = 999999.0;
    validOut = false;
    if (idx < 0 || idx >= static_cast<Int_t>(tkX.size()) || idx >= static_cast<Int_t>(tkY.size())) return;
    const double x = tkX[static_cast<std::size_t>(idx)];
    const double y = tkY[static_cast<std::size_t>(idx)];
    if (!std::isfinite(x) || !std::isfinite(y) || std::abs(x) >= 1000.0 || std::abs(y) >= 1000.0) return;
    xOut = x;
    yOut = y;
    validOut = true;
}

inline TimingCalib::RawChannelInput makeRawSingleData(Int_t st,
                                                      Float_t bcid,
                                                      Float_t trig,
                                                      Float_t loc,
                                                      Float_t qRaw,
                                                      Float_t width,
                                                      double xMm,
                                                      double yMm,
                                                      bool validPos) noexcept {
    TimingCalib::RawChannelInput slot;
    slot.present = true;
    slot.goodStatus = TimingCalib::TimingCalibrator::isGoodTimingWaveformStatus(st);
    slot.rawStatus = st;
    slot.isDigitizer2 = TimingCalib::TimingCalibrator::isDigitizer2Status(st);
    slot.bcidTime = static_cast<double>(bcid);
    slot.triggerTime = static_cast<double>(trig);
    slot.localTime = static_cast<double>(loc);
    slot.rawCharge = static_cast<double>(qRaw);
    slot.width = static_cast<double>(width);
    slot.xMm = xMm;
    slot.yMm = yMm;
    slot.validPos = validPos;
    return slot;
}

inline TimingCalib::RawChannelInput makeRawSingleMC(Int_t st,
                                                    Float_t loc,
                                                    Float_t qRaw,
                                                    Float_t width,
                                                    double xMm,
                                                    double yMm,
                                                    bool validPos) noexcept {
    TimingCalib::RawChannelInput slot;
    slot.present = true;
    slot.goodStatus = TimingCalib::TimingCalibrator::isGoodTimingWaveformStatus(st);
    slot.rawStatus = st;
    slot.isDigitizer2 = TimingCalib::TimingCalibrator::isDigitizer2Status(st);
    slot.localTime = static_cast<double>(loc);
    slot.rawCharge = static_cast<double>(qRaw);
    slot.width = static_cast<double>(width);
    slot.xMm = xMm;
    slot.yMm = yMm;
    slot.validPos = validPos;
    return slot;
}

inline bool hasSingleChannelCols(Analysis& owner,
                                 bool sampleIsMC,
                                 const std::string& pfx,
                                 const std::string& xCol,
                                 const std::string& yCol) {
    if (!owner.isColumnDefined(pfx + "_status") ||
        !owner.isColumnDefined(pfx + "_localtime") ||
        !owner.isColumnDefined(pfx + "_raw_charge") ||
        !owner.isColumnDefined(pfx + "_width") ||
        !owner.isColumnDefined(xCol) ||
        !owner.isColumnDefined(yCol)) {
        return false;
    }
    if (!sampleIsMC &&
        (!owner.isColumnDefined(pfx + "_bcidtime") || !owner.isColumnDefined(pfx + "_triggertime"))) {
        return false;
    }
    return true;
}

void defineSharedPosStationPair(Analysis& owner,
                                bool sampleIsMC,
                                const std::string& colName,
                                const std::string& pfx0,
                                bool allow0,
                                const std::string& pfx1,
                                bool allow1,
                                const std::string& xCol,
                                const std::string& yCol,
                                const std::string& origin) {
    const bool has0 = allow0 && hasSingleChannelCols(owner, sampleIsMC, pfx0, xCol, yCol);
    const bool has1 = allow1 && hasSingleChannelCols(owner, sampleIsMC, pfx1, xCol, yCol);

    if (!has0 && !has1) {
        owner.Define(colName, [](UInt_t) -> StationPairInput { return StationPairInput{}; }, {"_run_u32"}, ALL, origin);
        return;
    }

    if (!sampleIsMC) {
        if (has0 && has1) {
            owner.Define(colName,
                [](Int_t idx,
                   const ROOT::VecOps::RVec<double>& tkX,
                   const ROOT::VecOps::RVec<double>& tkY,
                   Int_t st0, Float_t bcid0, Float_t trig0, Float_t loc0, Float_t q0, Float_t w0,
                   Int_t st1, Float_t bcid1, Float_t trig1, Float_t loc1, Float_t q1, Float_t w1) -> StationPairInput {
                    double xMm = 999999.0, yMm = 999999.0;
                    bool validPos = false;
                    extractPosAtIdx(idx, tkX, tkY, xMm, yMm, validPos);
                    return StationPairInput{
                        makeRawSingleData(st0, bcid0, trig0, loc0, q0, w0, xMm, yMm, validPos),
                        makeRawSingleData(st1, bcid1, trig1, loc1, q1, w1, xMm, yMm, validPos)
                    };
                },
                {"_timing_lead_trk_idx", xCol, yCol,
                 pfx0 + "_status", pfx0 + "_bcidtime", pfx0 + "_triggertime",
                 pfx0 + "_localtime", pfx0 + "_raw_charge", pfx0 + "_width",
                 pfx1 + "_status", pfx1 + "_bcidtime", pfx1 + "_triggertime",
                 pfx1 + "_localtime", pfx1 + "_raw_charge", pfx1 + "_width"},
                ALL, origin);
        } else {
            const std::string& pfx = has0 ? pfx0 : pfx1;
            const bool fillFirst = has0;
            owner.Define(colName,
                [fillFirst](Int_t idx,
                            const ROOT::VecOps::RVec<double>& tkX,
                            const ROOT::VecOps::RVec<double>& tkY,
                            Int_t st, Float_t bcid, Float_t trig, Float_t loc, Float_t q, Float_t w) -> StationPairInput {
                    double xMm = 999999.0, yMm = 999999.0;
                    bool validPos = false;
                    extractPosAtIdx(idx, tkX, tkY, xMm, yMm, validPos);
                    StationPairInput out;
                    const auto slot = makeRawSingleData(st, bcid, trig, loc, q, w, xMm, yMm, validPos);
                    if (fillFirst) out.ch0 = slot;
                    else           out.ch1 = slot;
                    return out;
                },
                {"_timing_lead_trk_idx", xCol, yCol,
                 pfx + "_status", pfx + "_bcidtime", pfx + "_triggertime",
                 pfx + "_localtime", pfx + "_raw_charge", pfx + "_width"},
                ALL, origin);
        }
    } else {
        if (has0 && has1) {
            owner.Define(colName,
                [](Int_t idx,
                   const ROOT::VecOps::RVec<double>& tkX,
                   const ROOT::VecOps::RVec<double>& tkY,
                   Int_t st0, Float_t loc0, Float_t q0, Float_t w0,
                   Int_t st1, Float_t loc1, Float_t q1, Float_t w1) -> StationPairInput {
                    double xMm = 999999.0, yMm = 999999.0;
                    bool validPos = false;
                    extractPosAtIdx(idx, tkX, tkY, xMm, yMm, validPos);
                    return StationPairInput{
                        makeRawSingleMC(st0, loc0, q0, w0, xMm, yMm, validPos),
                        makeRawSingleMC(st1, loc1, q1, w1, xMm, yMm, validPos)
                    };
                },
                {"_timing_lead_trk_idx", xCol, yCol,
                 pfx0 + "_status", pfx0 + "_localtime", pfx0 + "_raw_charge", pfx0 + "_width",
                 pfx1 + "_status", pfx1 + "_localtime", pfx1 + "_raw_charge", pfx1 + "_width"},
                ALL, origin);
        } else {
            const std::string& pfx = has0 ? pfx0 : pfx1;
            const bool fillFirst = has0;
            owner.Define(colName,
                [fillFirst](Int_t idx,
                            const ROOT::VecOps::RVec<double>& tkX,
                            const ROOT::VecOps::RVec<double>& tkY,
                            Int_t st, Float_t loc, Float_t q, Float_t w) -> StationPairInput {
                    double xMm = 999999.0, yMm = 999999.0;
                    bool validPos = false;
                    extractPosAtIdx(idx, tkX, tkY, xMm, yMm, validPos);
                    StationPairInput out;
                    const auto slot = makeRawSingleMC(st, loc, q, w, xMm, yMm, validPos);
                    if (fillFirst) out.ch0 = slot;
                    else           out.ch1 = slot;
                    return out;
                },
                {"_timing_lead_trk_idx", xCol, yCol,
                 pfx + "_status", pfx + "_localtime", pfx + "_raw_charge", pfx + "_width"},
                ALL, origin);
        }
    }
}

void defineSplitPosStationPair(Analysis& owner,
                               bool sampleIsMC,
                               const std::string& colName,
                               const std::string& pfx0,
                               const std::string& xCol0,
                               const std::string& yCol0,
                               bool allow0,
                               const std::string& pfx1,
                               const std::string& xCol1,
                               const std::string& yCol1,
                               bool allow1,
                               const std::string& origin) {
    const bool has0 = allow0 && hasSingleChannelCols(owner, sampleIsMC, pfx0, xCol0, yCol0);
    const bool has1 = allow1 && hasSingleChannelCols(owner, sampleIsMC, pfx1, xCol1, yCol1);

    if (!has0 && !has1) {
        owner.Define(colName, [](UInt_t) -> StationPairInput { return StationPairInput{}; }, {"_run_u32"}, ALL, origin);
        return;
    }

    if (!sampleIsMC) {
        if (has0 && has1) {
            owner.Define(colName,
                [](Int_t idx,
                   const ROOT::VecOps::RVec<double>& tkX0, const ROOT::VecOps::RVec<double>& tkY0,
                   Int_t st0, Float_t bcid0, Float_t trig0, Float_t loc0, Float_t q0, Float_t w0,
                   const ROOT::VecOps::RVec<double>& tkX1, const ROOT::VecOps::RVec<double>& tkY1,
                   Int_t st1, Float_t bcid1, Float_t trig1, Float_t loc1, Float_t q1, Float_t w1) -> StationPairInput {
                    double x0 = 999999.0, y0 = 999999.0;
                    double x1 = 999999.0, y1 = 999999.0;
                    bool v0 = false, v1 = false;
                    extractPosAtIdx(idx, tkX0, tkY0, x0, y0, v0);
                    extractPosAtIdx(idx, tkX1, tkY1, x1, y1, v1);
                    return StationPairInput{
                        makeRawSingleData(st0, bcid0, trig0, loc0, q0, w0, x0, y0, v0),
                        makeRawSingleData(st1, bcid1, trig1, loc1, q1, w1, x1, y1, v1)
                    };
                },
                {"_timing_lead_trk_idx",
                 xCol0, yCol0,
                 pfx0 + "_status", pfx0 + "_bcidtime", pfx0 + "_triggertime",
                 pfx0 + "_localtime", pfx0 + "_raw_charge", pfx0 + "_width",
                 xCol1, yCol1,
                 pfx1 + "_status", pfx1 + "_bcidtime", pfx1 + "_triggertime",
                 pfx1 + "_localtime", pfx1 + "_raw_charge", pfx1 + "_width"},
                ALL, origin);
        } else {
            const std::string& pfx = has0 ? pfx0 : pfx1;
            const std::string& xCol = has0 ? xCol0 : xCol1;
            const std::string& yCol = has0 ? yCol0 : yCol1;
            const bool fillFirst = has0;
            owner.Define(colName,
                [fillFirst](Int_t idx,
                            const ROOT::VecOps::RVec<double>& tkX,
                            const ROOT::VecOps::RVec<double>& tkY,
                            Int_t st, Float_t bcid, Float_t trig, Float_t loc, Float_t q, Float_t w) -> StationPairInput {
                    double xMm = 999999.0, yMm = 999999.0;
                    bool validPos = false;
                    extractPosAtIdx(idx, tkX, tkY, xMm, yMm, validPos);
                    StationPairInput out;
                    const auto slot = makeRawSingleData(st, bcid, trig, loc, q, w, xMm, yMm, validPos);
                    if (fillFirst) out.ch0 = slot;
                    else           out.ch1 = slot;
                    return out;
                },
                {"_timing_lead_trk_idx", xCol, yCol,
                 pfx + "_status", pfx + "_bcidtime", pfx + "_triggertime",
                 pfx + "_localtime", pfx + "_raw_charge", pfx + "_width"},
                ALL, origin);
        }
    } else {
        if (has0 && has1) {
            owner.Define(colName,
                [](Int_t idx,
                   const ROOT::VecOps::RVec<double>& tkX0, const ROOT::VecOps::RVec<double>& tkY0,
                   Int_t st0, Float_t loc0, Float_t q0, Float_t w0,
                   const ROOT::VecOps::RVec<double>& tkX1, const ROOT::VecOps::RVec<double>& tkY1,
                   Int_t st1, Float_t loc1, Float_t q1, Float_t w1) -> StationPairInput {
                    double x0 = 999999.0, y0 = 999999.0;
                    double x1 = 999999.0, y1 = 999999.0;
                    bool v0 = false, v1 = false;
                    extractPosAtIdx(idx, tkX0, tkY0, x0, y0, v0);
                    extractPosAtIdx(idx, tkX1, tkY1, x1, y1, v1);
                    return StationPairInput{
                        makeRawSingleMC(st0, loc0, q0, w0, x0, y0, v0),
                        makeRawSingleMC(st1, loc1, q1, w1, x1, y1, v1)
                    };
                },
                {"_timing_lead_trk_idx",
                 xCol0, yCol0, pfx0 + "_status", pfx0 + "_localtime", pfx0 + "_raw_charge", pfx0 + "_width",
                 xCol1, yCol1, pfx1 + "_status", pfx1 + "_localtime", pfx1 + "_raw_charge", pfx1 + "_width"},
                ALL, origin);
        } else {
            const std::string& pfx = has0 ? pfx0 : pfx1;
            const std::string& xCol = has0 ? xCol0 : xCol1;
            const std::string& yCol = has0 ? yCol0 : yCol1;
            const bool fillFirst = has0;
            owner.Define(colName,
                [fillFirst](Int_t idx,
                            const ROOT::VecOps::RVec<double>& tkX,
                            const ROOT::VecOps::RVec<double>& tkY,
                            Int_t st, Float_t loc, Float_t q, Float_t w) -> StationPairInput {
                    double xMm = 999999.0, yMm = 999999.0;
                    bool validPos = false;
                    extractPosAtIdx(idx, tkX, tkY, xMm, yMm, validPos);
                    StationPairInput out;
                    const auto slot = makeRawSingleMC(st, loc, q, w, xMm, yMm, validPos);
                    if (fillFirst) out.ch0 = slot;
                    else           out.ch1 = slot;
                    return out;
                },
                {"_timing_lead_trk_idx", xCol, yCol,
                 pfx + "_status", pfx + "_localtime", pfx + "_raw_charge", pfx + "_width"},
                ALL, origin);
        }
    }
}

void defineTimingPairNode(Analysis& owner,
                          bool sampleIsMC,
                          const std::string& colName,
                          int pairIdx,
                          const std::string& prefix0,
                          const std::string& prefix1,
                          const std::shared_ptr<const TimingCalib::TimingCalibrator>& calib,
                          const std::string& origin) {
    const bool hasBoth =
        hasSingleChannelCols(owner, sampleIsMC, prefix0, "Track_X_atTrig", "Track_Y_atTrig") &&
        hasSingleChannelCols(owner, sampleIsMC, prefix1, "Track_X_atTrig", "Track_Y_atTrig");
    if (!hasBoth) {
        owner.Define(colName,
            [](UInt_t) -> TimingCalib::RawChannelInput { return TimingCalib::RawChannelInput{}; },
            {"_run_u32"}, ALL, origin);
        return;
    }

    if (!sampleIsMC) {
        owner.Define(colName,
            [calib, pairIdx](UInt_t run,
                             Int_t idx,
                             const ROOT::VecOps::RVec<double>& tkX,
                             const ROOT::VecOps::RVec<double>& tkY,
                             Int_t st0, Float_t bcid0, Float_t trig0, Float_t loc0, Float_t q0, Float_t w0,
                             Int_t st1, Float_t bcid1, Float_t trig1, Float_t loc1, Float_t q1, Float_t w1) -> TimingCalib::RawChannelInput {
                double xMm = 999999.0, yMm = 999999.0;
                bool validPos = false;
                extractPosAtIdx(idx, tkX, tkY, xMm, yMm, validPos);
                const std::string period = TimingCalib::TimingCalibrator::periodForDataRun(static_cast<int>(run));
                const TimingCalib::TimingPairCalib* pairCal = calib->getDataTimingPairCalib(period, pairIdx);
                return TimingCalib::TimingCalibrator::combineTimingPairWithStatus(
                    st0, bcid0, trig0, loc0, q0, w0,
                    st1, bcid1, trig1, loc1, q1, w1,
                    xMm, yMm, validPos, pairCal);
            },
            {"_run_u32", "_timing_lead_trk_idx", "Track_X_atTrig", "Track_Y_atTrig",
             prefix0 + "_status", prefix0 + "_bcidtime", prefix0 + "_triggertime",
             prefix0 + "_localtime", prefix0 + "_raw_charge", prefix0 + "_width",
             prefix1 + "_status", prefix1 + "_bcidtime", prefix1 + "_triggertime",
             prefix1 + "_localtime", prefix1 + "_raw_charge", prefix1 + "_width"},
            ALL, origin);
    } else {
        owner.Define(colName,
            [calib, pairIdx](UInt_t run,
                             Int_t idx,
                             const ROOT::VecOps::RVec<double>& tkX,
                             const ROOT::VecOps::RVec<double>& tkY,
                             Int_t st0, Float_t loc0, Float_t q0, Float_t w0,
                             Int_t st1, Float_t loc1, Float_t q1, Float_t w1) -> TimingCalib::RawChannelInput {
                double xMm = 999999.0, yMm = 999999.0;
                bool validPos = false;
                extractPosAtIdx(idx, tkX, tkY, xMm, yMm, validPos);
                const TimingCalib::TimingPairCalib* pairCal = calib->getMcTimingPairCalib(static_cast<int>(run), pairIdx);
                return TimingCalib::TimingCalibrator::combineTimingPairMCWithStatus(
                    st0, loc0, q0, w0,
                    st1, loc1, q1, w1,
                    xMm, yMm, validPos, pairCal);
            },
            {"_run_u32", "_timing_lead_trk_idx", "Track_X_atTrig", "Track_Y_atTrig",
             prefix0 + "_status", prefix0 + "_localtime", prefix0 + "_raw_charge", prefix0 + "_width",
             prefix1 + "_status", prefix1 + "_localtime", prefix1 + "_raw_charge", prefix1 + "_width"},
            ALL, origin);
    }
}

inline std::string resolveEventPeriod(const TimingCalib::EventTimingOutput& evt, UInt_t run, bool sampleIsMC) {
    if (!evt.resolvedTargetPeriod.empty()) return evt.resolvedTargetPeriod;
    return sampleIsMC ? std::string{} : TimingCalib::TimingCalibrator::periodForDataRun(static_cast<int>(run));
}

inline TimingCalib::DownstreamRefResult fitDownstreamRefFromEvt(
    const TimingCalib::TimingCalibrator& calib,
    UInt_t run,
    bool sampleIsMC,
    const TimingCalib::EventTimingOutput& evt,
    const RawInputArray& inputs) {
    const auto& t01In = inputs[static_cast<int>(TimingCalib::TimingChannel::Timing01)];
    const auto& t23In = inputs[static_cast<int>(TimingCalib::TimingChannel::Timing23)];
    const double leadYTrig = t01In.validPos ? t01In.yMm
                                            : (t23In.validPos ? t23In.yMm : std::numeric_limits<double>::quiet_NaN());
    const std::string period = resolveEventPeriod(evt, run, sampleIsMC);
    const TimingCalib::TimingCovarianceModel cov = calib.periodCovarianceModel(period);
    return TimingCalib::TimingCalibrator::fitDownstreamReferenceMode(
        evt, TimingCalib::DownstreamMode::Trimmed3Sigma, leadYTrig, &inputs,
        TimingCalib::TimingCalibrator::defaultDownstreamMask(), 0u, cov);
}

} // namespace

void Analysis::setTimingCalibration(const std::string& calibDir) {
    auto cal = std::make_shared<TimingCalib::TimingCalibrator>();
    cal->loadFromDirectory(calibDir);
    m_timingCalib = std::move(cal);
    INFO("Loaded Stage T1/T2 scintillator timing calibration from ", calibDir);
}

void Analysis::setupMCTimingCompatibility() {
    const std::array<const char*, 16> prefixes = {{
        "VetoNu0", "VetoNu1", "Veto10", "Veto11", "Veto20", "Veto21",
        "Timing0", "Timing1", "Timing2", "Timing3",
        "Preshower0", "Preshower1", "Preshower2", "Preshower3",
        "Muon0", "Muon1"
    }};
    std::vector<std::string> aliased;
    for (const char* p : prefixes) {
        const std::string pfx(p);
        const std::string locName = pfx + "_localtime";
        const std::string oldName = pfx + "_time";
        if (!isColumnDefined(locName) && isColumnDefined(oldName)) {
            Alias(locName, oldName, "MC timing compatibility (old *_time naming)");
            aliased.push_back(oldName + " -> " + locName);
        }
    }
    if (!aliased.empty()) {
        INFO("MC timing compatibility: aliased ", aliased.size(), " *_time branches to *_localtime (e.g. ", aliased.front(), ").");
    }
}

void Analysis::defineTimingCalibrationColumns(bool hasNativeVeto11, bool hasPreshower23, bool hasMuon) {
    const std::string origin = isMC ? "timing calibration (Stage T2)" : "timing calibration (Stage T1)";
    if (!isMC) {
        if (!isColumnDefined("VetoNu0_bcidtime") || !isColumnDefined("VetoNu0_triggertime")) {
            WARNING("TimingCalibration: DATA input lacks *_bcidtime / *_triggertime branches; skipping calibrated timing columns.");
            return;
        }
    } else {
        if (!isColumnDefined("VetoNu0_localtime")) {
            WARNING("TimingCalibration: MC input lacks *_localtime (*_time) branches; skipping calibrated timing columns.");
            return;
        }
        if (!m_timingCalib->hasMcCalib()) {
            WARNING("TimingCalibration: mc_timing_calib.json not loaded; skipping MC timing columns.");
            return;
        }
    }

    const auto calib = m_timingCalib;
    const bool sampleIsMC = isMC;

    // Cached lead track index evaluated ONCE per event (avoids redundant ArgMax across 14+ channels)
    if (isColumnDefined("Track_pz0")) {
        Define("_timing_lead_trk_idx",
            [](const ROOT::VecOps::RVec<double>& tkPz) -> Int_t {
                return tkPz.empty() ? -1 : static_cast<Int_t>(ROOT::VecOps::ArgMax(tkPz));
            },
            {"Track_pz0"}, ALL, origin);
    } else {
        Define("_timing_lead_trk_idx", [](UInt_t) -> Int_t { return -1; }, {"_run_u32"}, ALL, origin);
    }
    m_internalTimingColumns.push_back("_timing_lead_trk_idx");

    // Compact station-level raw input packing (no repeated full-array Redefine copies)
    defineSharedPosStationPair(
        *this, sampleIsMC, "_timing_st_vn",
        "VetoNu0", true, "VetoNu1", true,
        "Track_X_atVetoNu", "Track_Y_atVetoNu", origin);
    defineSharedPosStationPair(
        *this, sampleIsMC, "_timing_st_v1",
        "Veto10", true, "Veto11", hasNativeVeto11,
        "Track_X_atVetoStation1", "Track_Y_atVetoStation1", origin);
    defineSharedPosStationPair(
        *this, sampleIsMC, "_timing_st_v2",
        "Veto20", true, "Veto21", true,
        "Track_X_atVetoStation2", "Track_Y_atVetoStation2", origin);
    defineTimingPairNode(
        *this, sampleIsMC, "_timing_ch_t01", 0, "Timing0", "Timing1", calib, origin);
    defineTimingPairNode(
        *this, sampleIsMC, "_timing_ch_t23", 1, "Timing2", "Timing3", calib, origin);
    defineSplitPosStationPair(
        *this, sampleIsMC, "_timing_st_ps01",
        "Preshower0", "Track_X_atPreshower1", "Track_Y_atPreshower1", true,
        "Preshower1", "Track_X_atPreshower2", "Track_Y_atPreshower2", true,
        origin);
    defineSplitPosStationPair(
        *this, sampleIsMC, "_timing_st_ps23",
        "Preshower2", "Track_X_atPreshower1", "Track_Y_atPreshower1", hasPreshower23,
        "Preshower3", "Track_X_atPreshower2", "Track_Y_atPreshower2", hasPreshower23,
        origin);
    defineSplitPosStationPair(
        *this, sampleIsMC, "_timing_st_mu01",
        "Muon0", "Track_X_atMuon1", "Track_Y_atMuon1", hasMuon,
        "Muon1", "Track_X_atMuon2", "Track_Y_atMuon2", hasMuon,
        origin);

    for (const char* stCol : {"_timing_st_vn", "_timing_st_v1", "_timing_st_v2",
                              "_timing_ch_t01", "_timing_ch_t23",
                              "_timing_st_ps01", "_timing_st_ps23", "_timing_st_mu01"}) {
        m_internalTimingColumns.push_back(stCol);
    }

    Define("_timing_raw_inputs",
        [](const StationPairInput& vn,
           const StationPairInput& v1,
           const StationPairInput& v2,
           const TimingCalib::RawChannelInput& t01,
           const TimingCalib::RawChannelInput& t23,
           const StationPairInput& ps01,
           const StationPairInput& ps23,
           const StationPairInput& mu01) -> RawInputArray {
            RawInputArray out{};
            out[static_cast<int>(TimingCalib::TimingChannel::VetoNu0)]    = vn.ch0;
            out[static_cast<int>(TimingCalib::TimingChannel::VetoNu1)]    = vn.ch1;
            out[static_cast<int>(TimingCalib::TimingChannel::Veto10)]     = v1.ch0;
            out[static_cast<int>(TimingCalib::TimingChannel::Veto11)]     = v1.ch1;
            out[static_cast<int>(TimingCalib::TimingChannel::Veto20)]     = v2.ch0;
            out[static_cast<int>(TimingCalib::TimingChannel::Veto21)]     = v2.ch1;
            out[static_cast<int>(TimingCalib::TimingChannel::Timing01)]   = t01;
            out[static_cast<int>(TimingCalib::TimingChannel::Timing23)]   = t23;
            out[static_cast<int>(TimingCalib::TimingChannel::Preshower0)] = ps01.ch0;
            out[static_cast<int>(TimingCalib::TimingChannel::Preshower1)] = ps01.ch1;
            out[static_cast<int>(TimingCalib::TimingChannel::Preshower2)] = ps23.ch0;
            out[static_cast<int>(TimingCalib::TimingChannel::Preshower3)] = ps23.ch1;
            out[static_cast<int>(TimingCalib::TimingChannel::Muon0)]      = mu01.ch0;
            out[static_cast<int>(TimingCalib::TimingChannel::Muon1)]      = mu01.ch1;
            return out;
        },
        {"_timing_st_vn", "_timing_st_v1", "_timing_st_v2",
         "_timing_ch_t01", "_timing_ch_t23",
         "_timing_st_ps01", "_timing_st_ps23", "_timing_st_mu01"},
        ALL, origin);
    m_internalTimingColumns.push_back("_timing_raw_inputs");

    const bool hasRedQ = (m_reducedChargeSource != ReducedChargeSource::None);
    const std::string q0Col = hasRedQ ? "VetoNu0_reduced_charge" : "_vn0_raw_f32";
    const std::string q1Col = hasRedQ ? "VetoNu1_reduced_charge" : "_vn1_raw_f32";
    const bool cascadingShortCircuit = (eventIdPassMode == EventIdPassMode::Cascading);
    const unsigned int nSlots = std::max(1u, ROOT::GetThreadPoolSize());
    m_timingSlotCache = std::make_shared<std::vector<SlotTimingCache>>(nSlots);
    const auto slotCache = m_timingSlotCache;

    if (!sampleIsMC) {
        Define("_timing_event_out",
            [calib, slotCache, cascadingShortCircuit](unsigned int slot,
                                                      UInt_t run,
                                                      ULong64_t eventID64,
                                                      Int_t longTracks,
                                                      const RawInputArray& inputs) -> TimingCalib::EventTimingOutput {
                if (slotCache && slot < slotCache->size()) {
                    const auto& sc = (*slotCache)[slot];
                    if (sc.valid && sc.run == static_cast<uint32_t>(run) &&
                        sc.eventID == static_cast<uint64_t>(eventID64)) {
                        return sc.evt;
                    }
                }
                if (cascadingShortCircuit && longTracks <= 0) {
                    return TimingCalib::EventTimingOutput{};
                }
                return calib->calibrateDataEvent(static_cast<int>(run), inputs, calib->hasTofMaps(), true);
            },
            {"rdfslot_", "_run_u32", "_eventID_u64", "_longTracks_i32", "_timing_raw_inputs"}, ALL, origin);
    } else {
        Define("_timing_event_out",
            [calib, cascadingShortCircuit](UInt_t run,
                                           ULong64_t eventID64,
                                           Int_t longTracks,
                                           const RawInputArray& inputs) -> TimingCalib::EventTimingOutput {
                if (cascadingShortCircuit && longTracks <= 0) {
                    return TimingCalib::EventTimingOutput{};
                }
                return calib->calibrateMCEvent(static_cast<int>(run), static_cast<int64_t>(eventID64), inputs, true, true);
            },
            {"_run_u32", "_eventID_u64", "_longTracks_i32", "_timing_raw_inputs"}, ALL, origin);
    }
    m_internalTimingColumns.push_back("_timing_event_out");

    Define("_timing_down_ref",
        [calib, slotCache, sampleIsMC, cascadingShortCircuit](unsigned int slot,
                                                              UInt_t run,
                                                              ULong64_t eventID64,
                                                              Int_t longTracks,
                                                              const TimingCalib::EventTimingOutput& evt,
                                                              const RawInputArray& inputs) -> TimingCalib::DownstreamRefResult {
            if (!sampleIsMC && slotCache && slot < slotCache->size()) {
                const auto& sc = (*slotCache)[slot];
                if (sc.valid && sc.run == static_cast<uint32_t>(run) &&
                    sc.eventID == static_cast<uint64_t>(eventID64)) {
                    return sc.down;
                }
            }
            if (cascadingShortCircuit && longTracks <= 0) {
                return TimingCalib::DownstreamRefResult{};
            }
            return fitDownstreamRefFromEvt(*calib, run, sampleIsMC, evt, inputs);
        },
        {"rdfslot_", "_run_u32", "_eventID_u64", "_longTracks_i32", "_timing_event_out", "_timing_raw_inputs"}, ALL, origin);
    m_internalTimingColumns.push_back("_timing_down_ref");

    Define("_timing_speed_fit",
        [calib, sampleIsMC, cascadingShortCircuit](UInt_t run,
                                                   Int_t longTracks,
                                                   const TimingCalib::EventTimingOutput& evt) -> TimingCalib::SpeedFitResult {
            if (cascadingShortCircuit && longTracks <= 0) {
                return TimingCalib::SpeedFitResult{};
            }
            const std::string period = resolveEventPeriod(evt, run, sampleIsMC);
            const TimingCalib::TimingCovarianceModel cov = calib->periodCovarianceModel(period);
            return TimingCalib::TimingCalibrator::fitSpeedAndArrival(
                evt, TimingCalib::TimingCalibrator::defaultPrimaryMask(), cov);
        },
        {"_run_u32", "_longTracks_i32", "_timing_event_out"}, ALL, origin);
    m_internalTimingColumns.push_back("_timing_speed_fit");

    Define("_timing_back_hypo",
        [calib, sampleIsMC, cascadingShortCircuit](UInt_t run,
                                                   Int_t longTracks,
                                                   const TimingCalib::EventTimingOutput& evt,
                                                   const TimingCalib::DownstreamRefResult& down,
                                                   bool za0, bool za1) -> TimingCalib::BackwardHypoResult {
            if (cascadingShortCircuit && longTracks <= 0) {
                return TimingCalib::BackwardHypoResult{};
            }
            const std::string period = resolveEventPeriod(evt, run, sampleIsMC);
            const TimingCalib::TimingCovarianceModel cov = calib->periodCovarianceModel(period);
            return TimingCalib::TimingCalibrator::evaluateBackwardHypothesis(evt, down, !za0, !za1, cov);
        },
        {"_run_u32", "_longTracks_i32", "_timing_event_out", "_timing_down_ref", "VetoNu0_zone_a", "VetoNu1_zone_a"},
        ALL, origin);
    m_internalTimingColumns.push_back("_timing_back_hypo");

    Define("_timing_back_cone",
        [calib, sampleIsMC, cascadingShortCircuit](UInt_t run,
                                                   Int_t longTracks,
                                                   const TimingCalib::EventTimingOutput& evt,
                                                   const TimingCalib::DownstreamRefResult& down,
                                                   const RawInputArray& inputs,
                                                   bool za0, bool za1) -> TimingCalib::BackwardHypoResult {
            if (cascadingShortCircuit && longTracks <= 0) {
                return TimingCalib::BackwardHypoResult{};
            }
            constexpr double kConeRadiusMm = 30.0;
            constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
            const auto& in0 = inputs[static_cast<int>(TimingCalib::TimingChannel::VetoNu0)];
            const auto& in1 = inputs[static_cast<int>(TimingCalib::TimingChannel::VetoNu1)];
            const std::string period = resolveEventPeriod(evt, run, sampleIsMC);
            const TimingCalib::TimingCovarianceModel cov = calib->periodCovarianceModel(period);
            return calib->evaluateBackwardHypothesisCone(
                evt, down, period,
                in0.rawCharge, in0.validPos ? in0.xMm : kNaN, in0.validPos ? in0.yMm : kNaN,
                in1.rawCharge, in1.validPos ? in1.xMm : kNaN, in1.validPos ? in1.yMm : kNaN,
                kConeRadiusMm, !za0, !za1, cov);
        },
        {"_run_u32", "_longTracks_i32", "_timing_event_out", "_timing_down_ref", "_timing_raw_inputs", "VetoNu0_zone_a", "VetoNu1_zone_a"},
        ALL, origin);
    m_internalTimingColumns.push_back("_timing_back_cone");

    Define("_timing_nosmear_ref",
        [sampleIsMC](const TimingCalib::EventTimingOutput& evt,
                     const TimingCalib::DownstreamRefResult& down) -> NoSmearTimingRef {
            NoSmearTimingRef out;
            if (!down.valid) return out;
            constexpr int iVN0 = static_cast<int>(TimingCalib::TimingChannel::VetoNu0);
            constexpr int iVN1 = static_cast<int>(TimingCalib::TimingChannel::VetoNu1);
            if (!sampleIsMC) {
                out.t0DownNoSmear = down.t0Ns;
                if (evt.channels[iVN0].valid && std::isfinite(evt.channels[iVN0].tCalNs)) {
                    out.vn0DtNoSmear = evt.channels[iVN0].tCalNs - down.t0Ns;
                }
                if (evt.channels[iVN1].valid && std::isfinite(evt.channels[iVN1].tCalNs)) {
                    out.vn1DtNoSmear = evt.channels[iVN1].tCalNs - down.t0Ns;
                }
                return out;
            }
            double t0NoSmear = 0.0;
            double wSum = 0.0;
            for (int c = 0; c < TimingCalib::kNumChannels; ++c) {
                if ((down.usedMask & (1u << c)) == 0u) continue;
                const double tns = evt.channels[c].tCalNoSmearNs;
                const double w = down.glsWeights[static_cast<std::size_t>(c)];
                if (!std::isfinite(tns) || !std::isfinite(w)) {
                    return out;
                }
                t0NoSmear += w * tns;
                wSum += w;
            }
            if (!std::isfinite(wSum) || std::abs(wSum - 1.0) > 1e-3 || !std::isfinite(t0NoSmear)) {
                return out;
            }
            out.t0DownNoSmear = t0NoSmear;
            if (evt.channels[iVN0].valid && std::isfinite(evt.channels[iVN0].tCalNoSmearNs)) {
                out.vn0DtNoSmear = evt.channels[iVN0].tCalNoSmearNs - t0NoSmear;
            }
            if (evt.channels[iVN1].valid && std::isfinite(evt.channels[iVN1].tCalNoSmearNs)) {
                out.vn1DtNoSmear = evt.channels[iVN1].tCalNoSmearNs - t0NoSmear;
            }
            return out;
        },
        {"_timing_event_out", "_timing_down_ref"}, ALL, origin);
    m_internalTimingColumns.push_back("_timing_nosmear_ref");

    Define("Timing_anchor_ch", [](const TimingCalib::EventTimingOutput& evt) { return evt.anchorChannel; },
           {"_timing_event_out"}, ALL, origin);
    Define("t0_down", [](const TimingCalib::DownstreamRefResult& down) {
        return down.valid ? down.t0Ns : std::numeric_limits<double>::quiet_NaN();
    }, {"_timing_down_ref"}, ALL, origin);
    Define("sigma_t0_down", [](const TimingCalib::DownstreamRefResult& down) {
        return down.valid ? down.sigmaT0Ns : std::numeric_limits<double>::quiet_NaN();
    }, {"_timing_down_ref"}, ALL, origin);
    Define("chi2_down", [](const TimingCalib::DownstreamRefResult& down) {
        return down.valid ? down.chi2 : std::numeric_limits<double>::quiet_NaN();
    }, {"_timing_down_ref"}, ALL, origin);
    Define("ndof_down", [](const TimingCalib::DownstreamRefResult& down) { return down.ndof; },
           {"_timing_down_ref"}, ALL, origin);
    Define("n_down_used", [](const TimingCalib::DownstreamRefResult& down) { return down.nUsed; },
           {"_timing_down_ref"}, ALL, origin);
    Define("n_down_stations", [](const TimingCalib::DownstreamRefResult& down) { return down.nStationsUsed; },
           {"_timing_down_ref"}, ALL, origin);
    Define("down_passes_station_guard", [](const TimingCalib::DownstreamRefResult& down) { return down.passesStationGuard; },
           {"_timing_down_ref"}, ALL, origin);

    Define("t0_down_untrimmed", [](const TimingCalib::DownstreamRefResult& down) -> double {
        return (down.nUsedUntrimmed > 0) ? down.t0UntrimmedNs : std::numeric_limits<double>::quiet_NaN();
    }, {"_timing_down_ref"}, ALL, origin);
    Define("chi2_down_untrimmed", [](const TimingCalib::DownstreamRefResult& down) -> double {
        return (down.nUsedUntrimmed > 0) ? down.chi2Untrimmed : std::numeric_limits<double>::quiet_NaN();
    }, {"_timing_down_ref"}, ALL, origin);
    Define("n_down_trimmed", [](const TimingCalib::DownstreamRefResult& down) -> int {
        return down.nTrimmed;
    }, {"_timing_down_ref"}, ALL, origin);
    Define("down_split_valid", [](const TimingCalib::DownstreamRefResult& down) -> bool {
        return down.splitValid;
    }, {"_timing_down_ref"}, ALL, origin);
    Define("down_split_diff", [](const TimingCalib::DownstreamRefResult& down) -> double {
        return down.splitValid ? down.splitDiffNs : std::numeric_limits<double>::quiet_NaN();
    }, {"_timing_down_ref"}, ALL, origin);
    Define("down_split_pull", [](const TimingCalib::DownstreamRefResult& down) -> double {
        return down.splitValid ? down.splitPull : std::numeric_limits<double>::quiet_NaN();
    }, {"_timing_down_ref"}, ALL, origin);

    // Stage 220 (BUG-1): Post-trim unwrap & +-16 ns flags plus pre-trim diagnostics
    Define("Timing_unwrap_anomaly", [](const TimingCalib::DownstreamRefResult& down) -> bool {
        return down.postTrimUnwrapAnomaly;
    }, {"_timing_down_ref"}, ALL, origin);
    Define("Timing_suspect_16ns", [](const TimingCalib::DownstreamRefResult& down) -> bool {
        return down.postTrimSuspect16Ns;
    }, {"_timing_down_ref"}, ALL, origin);
    Define("Timing_pretrim_unwrap_anomaly", [](const TimingCalib::EventTimingOutput& evt) -> bool {
        return evt.unwrapInterStationAnomaly;
    }, {"_timing_event_out"}, ALL, origin);
    Define("Timing_pretrim_suspect_16ns", [](const TimingCalib::EventTimingOutput& evt) -> bool {
        return evt.hasSuspect16NsShift;
    }, {"_timing_event_out"}, ALL, origin);

    Define("timing_beta", [](const TimingCalib::SpeedFitResult& speed) {
        return speed.valid ? speed.beta : std::numeric_limits<double>::quiet_NaN();
    }, {"_timing_speed_fit"}, ALL, origin);
    Define("timing_sigma_beta", [](const TimingCalib::SpeedFitResult& speed) {
        return speed.valid ? speed.sigmaBeta : std::numeric_limits<double>::quiet_NaN();
    }, {"_timing_speed_fit"}, ALL, origin);
    Define("timing_speed_chi2", [](const TimingCalib::SpeedFitResult& speed) {
        return speed.valid ? speed.chi2 : std::numeric_limits<double>::quiet_NaN();
    }, {"_timing_speed_fit"}, ALL, origin);
    Define("timing_speed_ndof", [](const TimingCalib::SpeedFitResult& speed) { return speed.ndof; },
           {"_timing_speed_fit"}, ALL, origin);

    Define("VetoNu_dt_comb", [](const TimingCalib::BackwardHypoResult& back) {
        return back.valid ? back.dtCombNs : std::numeric_limits<double>::quiet_NaN();
    }, {"_timing_back_hypo"}, ALL, origin);
    Define("VetoNu_z_comb", [](const TimingCalib::BackwardHypoResult& back) {
        return back.valid ? back.zComb : std::numeric_limits<double>::quiet_NaN();
    }, {"_timing_back_hypo"}, ALL, origin);
    Define("VetoNu_dt10", [](const TimingCalib::BackwardHypoResult& back) {
        return back.dt10Ns;
    }, {"_timing_back_hypo"}, ALL, origin);
    Define("delta_chi2_back", [](const TimingCalib::BackwardHypoResult& back) {
        return back.valid ? back.deltaChi2Back : std::numeric_limits<double>::quiet_NaN();
    }, {"_timing_back_hypo"}, ALL, origin);

    // Stage 220 (P1-5b): Opt-in circular-cone backward hypothesis columns (leave frozen columns untouched)
    Define("VetoNu_z_comb_cone", [](const TimingCalib::BackwardHypoResult& backCone) {
        return backCone.valid ? backCone.zComb : std::numeric_limits<double>::quiet_NaN();
    }, {"_timing_back_cone"}, ALL, origin);
    Define("delta_chi2_back_cone", [](const TimingCalib::BackwardHypoResult& backCone) {
        return backCone.valid ? backCone.deltaChi2Back : std::numeric_limits<double>::quiet_NaN();
    }, {"_timing_back_cone"}, ALL, origin);

    // Stage 220 (P0-4): Non-overloaded unsmeared MC reference diagnostics (equal to calibrated values on Data)
    Define("t0_down_noSmear", [](const NoSmearTimingRef& nsRef) -> double {
        return nsRef.t0DownNoSmear;
    }, {"_timing_nosmear_ref"}, ALL, origin);
    Define("VetoNu0_dt_noSmear", [](const NoSmearTimingRef& nsRef) -> double {
        return nsRef.vn0DtNoSmear;
    }, {"_timing_nosmear_ref"}, ALL, origin);
    Define("VetoNu1_dt_noSmear", [](const NoSmearTimingRef& nsRef) -> double {
        return nsRef.vn1DtNoSmear;
    }, {"_timing_nosmear_ref"}, ALL, origin);

    Define("VetoNu_charge_asym", [](Float_t q0, Float_t q1) -> double {
        if (!std::isfinite(q0) || !std::isfinite(q1)) return std::numeric_limits<double>::quiet_NaN();
        const double a0 = std::max(0.0, static_cast<double>(q0));
        const double a1 = std::max(0.0, static_cast<double>(q1));
        const double sum = a0 + a1;
        return (sum > 0.0) ? ((a1 - a0) / sum) : std::numeric_limits<double>::quiet_NaN();
    }, {q0Col, q1Col}, ALL, origin);

    auto defineVetoNuDiff = [&](int chIdx, const std::string& baseName) {
        Define(baseName + "_dt",
            [chIdx](const TimingCalib::EventTimingOutput& evt,
                    const TimingCalib::DownstreamRefResult& down) -> double {
                const auto& cr = evt.channels[chIdx];
                if (!down.valid || !cr.valid) return std::numeric_limits<double>::quiet_NaN();
                return cr.tCalNs - down.t0Ns;
            },
            {"_timing_event_out", "_timing_down_ref"}, ALL, origin);
        Define(baseName + "_pull",
            [chIdx](const TimingCalib::EventTimingOutput& evt,
                    const TimingCalib::DownstreamRefResult& down,
                    const TimingCalib::BackwardHypoResult& back) -> double {
                const auto& cr = evt.channels[chIdx];
                if (!down.valid || !cr.valid) return std::numeric_limits<double>::quiet_NaN();
                const double sig = (chIdx == static_cast<int>(TimingCalib::TimingChannel::VetoNu0))
                    ? back.sigmaDt0Ns : back.sigmaDt1Ns;
                return (std::isfinite(sig) && sig > 0.0)
                    ? ((cr.tCalNs - down.t0Ns) / sig)
                    : std::numeric_limits<double>::quiet_NaN();
            },
            {"_timing_event_out", "_timing_down_ref", "_timing_back_hypo"}, ALL, origin);
    };
    defineVetoNuDiff(static_cast<int>(TimingCalib::TimingChannel::VetoNu0), "VetoNu0");
    defineVetoNuDiff(static_cast<int>(TimingCalib::TimingChannel::VetoNu1), "VetoNu1");

    const auto& meta = TimingCalib::TimingCalibrator::channelMetadata();
    for (int c = 0; c < TimingCalib::kNumChannels; ++c) {
        const std::string cname = meta[c].name;
        Define(cname + "_timing_valid", [c](const TimingCalib::EventTimingOutput& evt) {
            return evt.channels[c].valid;
        }, {"_timing_event_out"}, ALL, origin);
        Define(cname + "_t1", [c](const TimingCalib::EventTimingOutput& evt) {
            return evt.channels[c].valid ? evt.channels[c].t1Ns : std::numeric_limits<double>::quiet_NaN();
        }, {"_timing_event_out"}, ALL, origin);
        Define(cname + "_t2", [c](const TimingCalib::EventTimingOutput& evt) {
            return evt.channels[c].valid ? evt.channels[c].t2Ns : std::numeric_limits<double>::quiet_NaN();
        }, {"_timing_event_out"}, ALL, origin);
        Define(cname + "_r_unwrap", [c](const TimingCalib::EventTimingOutput& evt) {
            const auto& cr = evt.channels[c];
            return (cr.valid || cr.unwrapFailed) ? cr.rUnwrapNs : std::numeric_limits<double>::quiet_NaN();
        }, {"_timing_event_out"}, ALL, origin);
        Define(cname + "_caltime", [c](const TimingCalib::EventTimingOutput& evt) {
            return evt.channels[c].valid ? evt.channels[c].tCalNs : std::numeric_limits<double>::quiet_NaN();
        }, {"_timing_event_out"}, ALL, origin);
        Define(cname + "_cal_sigma", [c](const TimingCalib::EventTimingOutput& evt) {
            return evt.channels[c].valid ? evt.channels[c].sigmaCalNs : std::numeric_limits<double>::quiet_NaN();
        }, {"_timing_event_out"}, ALL, origin);
        Define(cname + "_mc_sigma_smear", [c](const TimingCalib::EventTimingOutput& evt) {
            return evt.channels[c].valid ? evt.channels[c].sigmaSmearNs : std::numeric_limits<double>::quiet_NaN();
        }, {"_timing_event_out"}, ALL, origin);
    }

    // Orthogonal blinding lock for YAML timing selection configs
    Define("Timing_Allow_SR_ZoneB", [](UInt_t) -> bool { return false; }, {"_run_u32"}, DATA, origin);
    Define("Timing_Allow_SR_ZoneB", [](UInt_t) -> bool { return true; }, {"_run_u32"}, ASIMOV, origin);
}

// Single, conservative, versioned DATA blinding guard enforced BEFORE any pre-cut
// histograms, cutflow, eventID_pass ledger, counts, or output snapshots (AUDIT-001).
void Analysis::applyDataBlindingGuard() {
    if (isMC) {
        INFO("TimingBlindingGuard ", TimingBlinding::kGuardVersion,
             ": MC/ASIMOV mode (unblinded; SR-ZoneB open for simulation).");
        return;
    }

    const std::string origin = std::string("TimingBlindingGuard ") + TimingBlinding::kGuardVersion;
    const std::vector<std::string> requiredCols = {
        "longTracks",
        "Veto20_charge", "Veto21_charge",
        "Timing_charge_top", "Timing_charge_bottom",
        "Preshower0_charge", "Preshower1_charge",
        "Lead_Track_Y_atTrig", "LeadTrack_pz0", "LeadTrack_nLayers",
        "LeadTrack_nDoF", "LeadTrack_Chi2_NDF",
        "LeadTrack_r_atMaxRadius", "LeadTrack_rIFT", "LeadTrack_rVetoNu", "LeadTrack_Theta",
        "VetoNu0_raw_charge", "VetoNu1_raw_charge"
    };
    for (const auto& col : requiredCols) {
        if (!isColumnDefined(col)) {
            throw std::runtime_error(
                origin + ": fail-closed refusal on collision DATA because required blinding column '" +
                col + "' is not defined. Provide full definitions config.");
        }
    }

    // Normalize input column types cleanly for compiled EventKinematicsAndVeto construction
    if (isColumnDefined("distanceToCollidingBCID")) {
        defineAsI32(*this, "_bg_distBCID", "distanceToCollidingBCID", m_node->GetColumnType("distanceToCollidingBCID"), origin);
    } else {
        // Fail-closed: if distanceToCollidingBCID is absent on DATA, treat conservatively as colliding (0)
        Define("_bg_distBCID", [](UInt_t) -> Int_t { return 0; }, {"_run_u32"}, DATA, origin);
    }
    m_internalTimingColumns.push_back("_bg_distBCID");

    auto normD = [&](const std::string& dst, const std::string& src) {
        defineAsDouble(*this, dst, src, m_node->GetColumnType(src), origin);
        m_internalTimingColumns.push_back(dst);
    };
    auto normF = [&](const std::string& dst, const std::string& src) {
        defineAsFloat(*this, dst, src, m_node->GetColumnType(src), origin);
        m_internalTimingColumns.push_back(dst);
    };

    normF("_bg_v20", "Veto20_charge");
    normF("_bg_v21", "Veto21_charge");
    normF("_bg_ttop", "Timing_charge_top");
    normF("_bg_tbot", "Timing_charge_bottom");
    normF("_bg_ps0", "Preshower0_charge");
    normF("_bg_ps1", "Preshower1_charge");
    if (isColumnDefined("Preshower0_charge_eff") && isColumnDefined("Preshower1_charge_eff")) {
        normF("_bg_ps0_eff", "Preshower0_charge_eff");
        normF("_bg_ps1_eff", "Preshower1_charge_eff");
    } else {
        Define("_bg_ps0_eff", [](UInt_t) -> Float_t { return -1.0f; }, {"_run_u32"}, DATA, origin);
        Define("_bg_ps1_eff", [](UInt_t) -> Float_t { return -1.0f; }, {"_run_u32"}, DATA, origin);
        m_internalTimingColumns.push_back("_bg_ps0_eff");
        m_internalTimingColumns.push_back("_bg_ps1_eff");
    }
    normD("_bg_yTrig", "Lead_Track_Y_atTrig");
    normD("_bg_pz0", "LeadTrack_pz0");
    normD("_bg_nLay", "LeadTrack_nLayers");
    normD("_bg_nDoF", "LeadTrack_nDoF");
    normD("_bg_chi2", "LeadTrack_Chi2_NDF");
    normD("_bg_rMax", "LeadTrack_r_atMaxRadius");
    normD("_bg_rIFT", "LeadTrack_rIFT");
    normD("_bg_rVN", "LeadTrack_rVetoNu");
    normD("_bg_theta", "LeadTrack_Theta");

    if (m_reducedChargeSource != ReducedChargeSource::None &&
        isColumnDefined("VetoNu0_reduced_charge") && isColumnDefined("VetoNu1_reduced_charge")) {
        normF("_bg_vn0_red", "VetoNu0_reduced_charge");
        normF("_bg_vn1_red", "VetoNu1_reduced_charge");
    } else {
        Define("_bg_vn0_red", [](UInt_t) -> Float_t { return -1.0f; }, {"_run_u32"}, DATA, origin);
        Define("_bg_vn1_red", [](UInt_t) -> Float_t { return -1.0f; }, {"_run_u32"}, DATA, origin);
        m_internalTimingColumns.push_back("_bg_vn0_red");
        m_internalTimingColumns.push_back("_bg_vn1_red");
    }

    Define("_bg_ev_kin",
        [](Int_t distBcid, Int_t longTracks,
           Float_t v20, Float_t v21, Float_t tTop, Float_t tBot,
           Float_t ps0, Float_t ps1, Float_t ps0Eff, Float_t ps1Eff,
           Double_t yTrig, Double_t pz0, Double_t nLay, Double_t nDoF, Double_t chi2Ndf,
           Double_t rMax, Double_t rIFT, Double_t rVN, Double_t theta,
           Float_t vn0Raw, Float_t vn1Raw, Float_t vn0Red, Float_t vn1Red,
           bool vn0ZoneA, bool vn1ZoneA) -> TimingBlinding::EventKinematicsAndVeto {
            TimingBlinding::EventKinematicsAndVeto ev;
            ev.isMC = false;
            ev.distanceToCollidingBCID = distBcid;
            ev.longTracks = longTracks;
            ev.veto20Charge = v20;
            ev.veto21Charge = v21;
            ev.timingChargeTop = tTop;
            ev.timingChargeBottom = tBot;
            ev.preshower0Charge = ps0;
            ev.preshower1Charge = ps1;
            ev.preshower0ChargeEff = ps0Eff;
            ev.preshower1ChargeEff = ps1Eff;
            ev.leadYatTrig = yTrig;
            ev.leadPz0GeV = pz0;
            ev.leadNLayers = (std::isfinite(nLay) && nLay >= 0.0) ? static_cast<uint32_t>(nLay) : 0u;
            ev.leadNDoF = nDoF;
            ev.leadChi2NDF = chi2Ndf;
            ev.leadRMax = rMax;
            ev.leadRIFT = rIFT;
            ev.leadRVetoNu = rVN;
            ev.leadThetaMrad = theta;
            ev.vetoNu0RawCharge = vn0Raw;
            ev.vetoNu1RawCharge = vn1Raw;
            // Fail-closed: if the reduced-charge state machine already rejected Zone A
            // (e.g. duplicate/missing aux, BCID mismatch, missing waveform), force Zone-B active.
            ev.vetoNu0ReducedCharge = (!vn0ZoneA && std::isfinite(vn0Red) && vn0Red < 30.0f)
                ? std::numeric_limits<float>::quiet_NaN() : vn0Red;
            ev.vetoNu1ReducedCharge = (!vn1ZoneA && std::isfinite(vn1Red) && vn1Red < 30.0f)
                ? std::numeric_limits<float>::quiet_NaN() : vn1Red;
            return ev;
        },
        {"_bg_distBCID", "_longTracks_i32",
         "_bg_v20", "_bg_v21", "_bg_ttop", "_bg_tbot",
         "_bg_ps0", "_bg_ps1", "_bg_ps0_eff", "_bg_ps1_eff",
         "_bg_yTrig", "_bg_pz0", "_bg_nLay", "_bg_nDoF", "_bg_chi2",
         "_bg_rMax", "_bg_rIFT", "_bg_rVN", "_bg_theta",
         "_vn0_raw_f32", "_vn1_raw_f32", "_bg_vn0_red", "_bg_vn1_red",
         "VetoNu0_zone_a", "VetoNu1_zone_a"},
        DATA, origin);
    m_internalTimingColumns.push_back("_bg_ev_kin");

    const bool hasCalibTiming =
        (m_timingCalib != nullptr) && isColumnDefined("_timing_raw_inputs") &&
        isColumnDefined("_timing_event_out") && isColumnDefined("_timing_down_ref");
    if (hasCalibTiming) {
        INFO("Enforcing ", origin,
             " on collision DATA (calibrated timing mode: SR-ZoneB masked before all histograms, cutflow, eventID_pass, counts, and snapshots).");
        const auto calib = m_timingCalib;
        const auto slotCache = m_timingSlotCache;
        // UNNAMED filter (no cut name string) so cutflow/Report() NEVER exposes a blinded count side-channel.
        // Algebraically identical lazy pre-check mirrors TimingBlinding::isBlindedSRZoneB() lines 124-130 so
        // calibrateDataEvent + Trimmed3Sigma GLS run ONLY on colliding kinematic-SR Zone-B candidates (<1% of events).
        // Unblinded CR-Prompt results are stored in per-rdfslot SlotTimingCache (zero double calibration);
        // blinded events leave slotCache[slot].valid == false and return false immediately (ZERO blinding leakage).
        m_node = m_node->Filter(
            [calib, slotCache](unsigned int slot,
                               const TimingBlinding::EventKinematicsAndVeto& ev,
                               UInt_t run,
                               ULong64_t eventID64,
                               const RawInputArray& inputs) -> bool {
                if (slotCache && slot < slotCache->size()) {
                    (*slotCache)[slot].valid = false;
                }
                if (ev.isMC || ev.distanceToCollidingBCID != 0 || !TimingBlinding::isKinematicSignalRegion(ev)) {
                    return true;
                }
                const bool act0 = TimingBlinding::isVetoNuZoneBActive(ev.vetoNu0RawCharge, ev.vetoNu0ReducedCharge);
                const bool act1 = TimingBlinding::isVetoNuZoneBActive(ev.vetoNu1RawCharge, ev.vetoNu1ReducedCharge);
                if (!act0 && !act1) {
                    return true;
                }
                const TimingCalib::EventTimingOutput evt =
                    calib->calibrateDataEvent(static_cast<int>(run), inputs, calib->hasTofMaps(), true);
                const TimingCalib::DownstreamRefResult down =
                    fitDownstreamRefFromEvt(*calib, run, false, evt, inputs);
                constexpr int iVN0 = static_cast<int>(TimingCalib::TimingChannel::VetoNu0);
                constexpr int iVN1 = static_cast<int>(TimingCalib::TimingChannel::VetoNu1);
                const bool validDownRef = down.valid && down.nUsed >= 2 && std::isfinite(down.t0Ns);
                const bool c0V = evt.channels[iVN0].valid;
                const bool c1V = evt.channels[iVN1].valid;
                const double dt0 = (validDownRef && c0V) ? (evt.channels[iVN0].tCalNs - down.t0Ns)
                                                         : std::numeric_limits<double>::quiet_NaN();
                const double dt1 = (validDownRef && c1V) ? (evt.channels[iVN1].tCalNs - down.t0Ns)
                                                         : std::numeric_limits<double>::quiet_NaN();
                if (TimingBlinding::isBlindedSRZoneB(ev, true, validDownRef, c0V, dt0, c1V, dt1)) {
                    return false;
                }
                if (slotCache && slot < slotCache->size()) {
                    auto& sc = (*slotCache)[slot];
                    sc.valid = true;
                    sc.run = static_cast<uint32_t>(run);
                    sc.eventID = static_cast<uint64_t>(eventID64);
                    sc.evt = evt;
                    sc.down = down;
                }
                return true;
            },
            {"rdfslot_", "_bg_ev_kin", "_run_u32", "_eventID_u64", "_timing_raw_inputs"});
    } else {
        INFO("Enforcing ", origin,
             " on collision DATA (uncalibrated/conservative mode: ALL SR-ZoneB masked before all histograms, cutflow, eventID_pass, counts, and snapshots).");
        m_node = m_node->Filter(
            [](const TimingBlinding::EventKinematicsAndVeto& ev) -> bool {
                constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
                return !TimingBlinding::isBlindedSRZoneB(ev, false, false, false, kNaN, false, kNaN, kNaN);
            },
            {"_bg_ev_kin"});
    }
}

// Main analysis function that runs the analysis and applies cuts, then saves the output to a file if specified.
void Analysis::Run(TString outputFileName) {

    BuildDataFrame();

    if (!m_df) {
        ERROR("Error: DataFrame not built. Call BuildDataFrame() first.");
        throw std::runtime_error("DataFrame not built");
        return;
    }

    // All actions below attach strictly to the post-guard m_node (never unguarded m_df).
    auto nEventsBeforeCuts = m_node->Count();
    auto inputRunMin = m_node->Min<UInt_t>("_run_u32");
    auto inputRunMax = m_node->Max<UInt_t>("_run_u32");

    // Lazy post-guard reduced-charge diagnostic counts (booked on post-guard node so
    // masked SR-ZoneB DATA events never contribute to counters or logs, in the same single event loop).
    const bool trackAuxCounters = (m_reducedChargeSource == ReducedChargeSource::Aux);
    ROOT::RDF::RResultPtr<ULong64_t> nFb0Res, nFb1Res, nMiss0Res, nMiss1Res, nDup0Res, nDup1Res, nBcid0Res, nBcid1Res;
    if (trackAuxCounters) {
        ROOT::RDF::RNode diagNode = *m_node;
        nFb0Res = diagNode.Filter([](bool v) { return !v; }, {"validReducedVetoNu0Charge"}).Count();
        nFb1Res = diagNode.Filter([](bool v) { return !v; }, {"validReducedVetoNu1Charge"}).Count();
        nMiss0Res = diagNode.Filter([](uint8_t r) { return r == static_cast<uint8_t>(ReducedChargePolicy::ValidityReason::AuxMissingKey); }, {"VetoNu0_rc_reason"}).Count();
        nMiss1Res = diagNode.Filter([](uint8_t r) { return r == static_cast<uint8_t>(ReducedChargePolicy::ValidityReason::AuxMissingKey); }, {"VetoNu1_rc_reason"}).Count();
        nDup0Res = diagNode.Filter([](uint8_t r) { return r == static_cast<uint8_t>(ReducedChargePolicy::ValidityReason::AuxDuplicateKey); }, {"VetoNu0_rc_reason"}).Count();
        nDup1Res = diagNode.Filter([](uint8_t r) { return r == static_cast<uint8_t>(ReducedChargePolicy::ValidityReason::AuxDuplicateKey); }, {"VetoNu1_rc_reason"}).Count();
        nBcid0Res = diagNode.Filter([](uint8_t r) { return r == static_cast<uint8_t>(ReducedChargePolicy::ValidityReason::AuxBcidOrRunMismatch); }, {"VetoNu0_rc_reason"}).Count();
        nBcid1Res = diagNode.Filter([](uint8_t r) { return r == static_cast<uint8_t>(ReducedChargePolicy::ValidityReason::AuxBcidOrRunMismatch); }, {"VetoNu1_rc_reason"}).Count();
    }

    // ── Cuts and histograms from the selection config ──────────────────
    applySelection();

    // ── Book ALL actions before triggering any event loop ──────────────────
    // TODO: Move to a Finalise() function
    auto cutReport = m_node->Report();

    if (outputFileName != "") {
        INFO("Saving snapshot to ", outputFileName, "...");

        // Both snapshots are booked lazily so that they are filled in ONE event loop together with
        // the cutflow, histograms and counters booked above.
        // RDataFrame cannot write two trees to the same file in one event loop, so the eventID_pass
        // tree is written to a temporary file next to the output and copied in afterwards
        // (a fast, basket-level copy: no re-reading of the input).
        auto opts = ROOT::RDF::RSnapshotOptions();
        opts.fMode = "RECREATE";
        opts.fLazy = true;
        opts.fCompressionAlgorithm = ROOT::RCompressionSetting::EAlgorithm::kZSTD;
        opts.fCompressionLevel = 3;
        const auto columns = selectOutputColumns();
        auto ntSnapshot = m_node->Snapshot(m_mainFileTreeName, outputFileName, columns, opts);

        const bool writeEventIdPass = (eventIdPassMode != EventIdPassMode::Off) && m_eventIDNode.has_value();
        const std::string eventIDTmpFile = std::string(outputFileName.Data()) + ".eventID_pass.tmp.root";
        if (writeEventIdPass) {
            m_passedCutColNames.push_back("run");
            m_passedCutColNames.push_back("eventID");
            auto eventIDSnapshot = m_eventIDNode->Snapshot("eventID_pass", eventIDTmpFile, m_passedCutColNames, opts);

            // ── THE event loop ──────────────────────────────────────────────────
            INFO("Running the event loop: writing ", columns.size(), " columns to ", m_mainFileTreeName, " and ",
                 m_passedCutColNames.size(), " columns to eventID_pass...");
            ntSnapshot.GetValue();       // triggers the (single) event loop
            eventIDSnapshot.GetValue();  // already filled by the same loop
        } else {
            INFO("Running the event loop (--eventid-pass off): writing ", columns.size(), " columns to ",
                 m_mainFileTreeName, " (skipping eventID_pass tree)...");
            ntSnapshot.GetValue();       // triggers the (single) event loop
        }

        // ── Post-processing to save metadata and cutflow info ───────────────
        TFile *file = TFile::Open(outputFileName, "UPDATE");

        // ── Metadata tree ────────────────────────────────────────────────────
        // Filled from the run numbers this job was asked to process (m_runNumbers), NOT from the
        // events that pass the cuts, so the lumi is correct even if no events are selected.
        TTree *meta_tree = new TTree("meta", "Metadata tree");

        ULong64_t nEventsInput = nEventsBeforeCuts.GetValue();
        if (m_runNumbers.empty()) {
            WARNING("No run numbers set (Analysis::setRunNumbers). The meta tree will have no runs.");
        }
        if (nEventsInput == 0) {
            WARNING("No events in the input files (post blinding guard). The nt tree will be empty.");
        } else {
            // Sanity check: the input files should only contain the requested run(s)
            const std::set<int> requested(m_runNumbers.begin(), m_runNumbers.end());
            const int rMin = static_cast<int>(*inputRunMin);
            const int rMax = static_cast<int>(*inputRunMax);
            if (!requested.count(rMin) || !requested.count(rMax)) {
                WARNING("Input files contain run numbers in [", rMin, ", ", rMax,
                        "] which are not all in the requested run list. Check the file config!");
            }
        }

        std::vector<int>   runBranch(m_runNumbers.begin(), m_runNumbers.end());
        std::vector<float> lumiBranch;
        for (const auto& run : runBranch) {
            auto it = m_runLumiDict.find(run);
            lumiBranch.push_back(it != m_runLumiDict.end() ? it->second : -1.f);

            if (it == m_runLumiDict.end()) {
                if (isMC) INFO("MC run ", run, " has no GRL lumi. Setting lumi to -1.");
                else      WARNING("Run ", run, " not found in GRL! Setting lumi to -1.");
            }
        }

        float totalLumi = std::accumulate(lumiBranch.begin(), lumiBranch.end(), 0.f);
        INFO("Total integrated luminosity for this job: ", totalLumi, " /pb");

        std::string guardVersion = isMC
            ? (std::string(TimingBlinding::kGuardVersion) + " (MC-unblinded)")
            : std::string(TimingBlinding::kGuardVersion);

        meta_tree->Branch("run_number",             &runBranch);
        meta_tree->Branch("lumi",                   &lumiBranch);
        meta_tree->Branch("n_events_input",         &nEventsInput);
        meta_tree->Branch("blinding_guard_version", &guardVersion);
        meta_tree->Fill();
        meta_tree->Write();
        INFO("Saved metadata tree with ", runBranch.size(), " run(s), guard=", guardVersion, ".");

        // ── Cutflow tree (uses cached cutReport) ────────────────────────────
        TTree *cutflow_tree = new TTree("cutflow", "Cutflow tree");
        std::string cut_name;
        ULong64_t   all, passed;
        double      efficiency;

        cutflow_tree->Branch("cut_name",   &cut_name);
        cutflow_tree->Branch("all",        &all);
        cutflow_tree->Branch("passed",     &passed);
        cutflow_tree->Branch("efficiency", &efficiency);

        for (auto&& cut : *cutReport) {
            cut_name   = cut.GetName();
            all        = cut.GetAll();
            passed     = cut.GetPass();
            efficiency = cut.GetEff();
            INFO("Cut: ", cut_name, ", All: ", all, ", Passed: ", passed, ", Efficiency: ", efficiency);
            cutflow_tree->Fill();
        }
        cutflow_tree->Write();
        file->Close();
        INFO("Wrote cutflow tree");

        // ── Histograms ────────────────────────────
        if (!m_histResults.empty()) {
            INFO("Writing histograms to file...");
            // make TDirectory for histograms
            TFile *histFile = TFile::Open(outputFileName, "UPDATE");
            histFile->mkdir("histograms");
            histFile->cd("histograms");
            for (auto&& hist : m_histResults) {
                hist->Write();
            }
            histFile->Close();
            INFO("Wrote ", m_histResults.size(), " histograms to file.");
        }

        // ── Event ID pass tree: copy from the temporary file into the output ─
        if (writeEventIdPass) {
            {
                std::unique_ptr<TFile> tmpFile(TFile::Open(eventIDTmpFile.c_str(), "READ"));
                std::unique_ptr<TFile> outFile(TFile::Open(outputFileName, "UPDATE"));
                if (!tmpFile || tmpFile->IsZombie() || !outFile || outFile->IsZombie()) {
                    throw std::runtime_error("Could not open " + eventIDTmpFile + " or " + std::string(outputFileName.Data()) + " to copy the eventID_pass tree");
                }
                auto* eventIDTree = tmpFile->Get<TTree>("eventID_pass");
                if (!eventIDTree) {
                    throw std::runtime_error("eventID_pass tree not found in " + eventIDTmpFile);
                }
                outFile->cd();
                TTree* copy = eventIDTree->CloneTree(-1, "fast");
                copy->Write();
                INFO("Wrote eventID_pass tree with ", copy->GetEntries(), " entries.");
                outFile->Close();
                tmpFile->Close();
            }
            std::filesystem::remove(eventIDTmpFile);
        }

    } else {
        cutReport->Print();
    }

    INFO("Total event loop runs: ", m_node->GetNRuns());
    if (m_node->GetNRuns() > 1) {  // should be exactly 1
        WARNING("Event loop ran multiple times. This is inefficient.");
    }

    // Veto11 -> Veto10 and Calo -> CaloLo fallbacks (only reported if used)
    reportColumnFallbacks();

    // Post-guard aux diagnostic summary (evaluated lazily in the same single event loop)
    if (trackAuxCounters) {
        const ULong64_t nFb0 = nFb0Res.GetValue();
        const ULong64_t nFb1 = nFb1Res.GetValue();
        const ULong64_t nMiss0 = nMiss0Res.GetValue();
        const ULong64_t nMiss1 = nMiss1Res.GetValue();
        const ULong64_t nDup0 = nDup0Res.GetValue();
        const ULong64_t nDup1 = nDup1Res.GetValue();
        const ULong64_t nBcid0 = nBcid0Res.GetValue();
        const ULong64_t nBcid1 = nBcid1Res.GetValue();
        INFO("Number of VetoNu0 reduced charge fallbacks: ", nFb0);
        INFO("Number of VetoNu1 reduced charge fallbacks: ", nFb1);
        if (nMiss0 > 0) {
            ERROR(nMiss0, " unblinded events had missing VetoNu0 auxiliary data (fail-closed). Check aux files.");
        }
        if (nMiss1 > 0) {
            ERROR(nMiss1, " unblinded events had missing VetoNu1 auxiliary data (fail-closed). Check aux files.");
        }
        if (nDup0 > 0 || nDup1 > 0) {
            ERROR("Duplicate (run, eventID) aux conflicts hit by unblinded events: VN0=", nDup0, ", VN1=", nDup1, " (fail-closed).");
        }
        if (nBcid0 > 0 || nBcid1 > 0) {
            ERROR("RAW/PHYS BCID mismatches hit by unblinded events: VN0=", nBcid0, ", VN1=", nBcid1, " (fail-closed).");
        }
    }
}
