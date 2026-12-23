atlas_subdir(S233RichIftDump)

find_package(Eigen REQUIRED)
find_package(Acts REQUIRED COMPONENTS Core)
find_package(ROOT REQUIRED COMPONENTS Core Tree RIO)

atlas_add_component(S233RichIftDump
    S233RichIftDumpAlg.h
    S233RichIftDumpAlg.cxx
    INCLUDE_DIRS
        ${EIGEN_INCLUDE_DIRS}
        ${ROOT_INCLUDE_DIRS}
    LINK_LIBRARIES
        ${EIGEN_LIBRARIES}
        ${ROOT_LIBRARIES}
        ActsCore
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
        FaserActsGeometryLib
        FaserActsGeometryInterfacesLib
)
