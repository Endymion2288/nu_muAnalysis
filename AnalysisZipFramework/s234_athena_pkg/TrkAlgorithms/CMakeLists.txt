atlas_subdir(TrkAlgorithms)

# Stage 234 overlay builds ONLY the TrkAlgorithms C++ MODULE plugin (porting Stage 16b
# MergeTracksHelpers.h compact-Identifier dedup fixes BUG-M2..M5 onto stock 92edaf0d).
# CRITICAL: Uses atlas_add_library(... MODULE) + atlas_generate_componentslist() instead of
# atlas_add_component() so Gaudi::genconf NEVER installs python/TrkAlgorithms/{__init__.py,
# TrkAlgorithmsConf.py} — eliminating PYTHONPATH shadowing of round2_validation_92edaf0d's
# MergeTracksConfig.py!
atlas_add_library(TrkAlgorithms
    src/MergeTracksAlg.h
    src/MergeTracksHelpers.h
    src/MergeTracksAlg.cxx
    src/components/TrkAlgorithms_entries.cxx
    NO_PUBLIC_HEADERS
    MODULE
    PRIVATE_LINK_LIBRARIES
        AthenaBaseComps
        TrackerIdentifier
        TrkTrack
        TrackerRIO_OnTrack
        Gaudi::GaudiPluginService
)

atlas_generate_componentslist(TrkAlgorithms)
