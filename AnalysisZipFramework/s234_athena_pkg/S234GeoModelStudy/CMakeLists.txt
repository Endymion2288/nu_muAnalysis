atlas_subdir(S234GeoModelStudy)

find_package(Eigen REQUIRED)
find_package(nlohmann_json REQUIRED)
find_package(Acts REQUIRED COMPONENTS Core PluginJson)
find_package(ROOT REQUIRED COMPONENTS Core Tree RIO)

atlas_add_component(S234GeoModelStudy
    S234GeoModelStudyAlg.h
    S234GeoModelStudyAlg.cxx
    INCLUDE_DIRS
        ${EIGEN_INCLUDE_DIRS}
        ${ROOT_INCLUDE_DIRS}
    LINK_LIBRARIES
        ${EIGEN_LIBRARIES}
        ${ROOT_LIBRARIES}
        ${CMAKE_DL_LIBS}
        nlohmann_json::nlohmann_json
        ActsCore
        ActsPluginJson
        AthenaBaseComps
        StoreGateLib
        xAODEventInfo
        xAODTruth
        GeneratorObjects
        TrkTrack
        TrkParameters
        TrkMeasurementBase
        TrkEventPrimitives
        GeoPrimitives
        Identifier
        TrackerIdentifier
        TrackerPrepRawData
        TrackerRIO_OnTrack
        TrackerReadoutGeometry
        TrackerSimData
        FaserSCT_ConditionsToolsLib
        InDetConditionsSummaryService
        FaserActsGeometryLib
        FaserActsGeometryInterfacesLib
)
