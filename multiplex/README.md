# Multiplex Immunofluorescence / Spatial Proteomics WSI Module (Planned)

> **Status:** Future module — placeholder reserved for upcoming multiplex whole-slide analysis pipelines.

## Planned Scope
- Single-cell segmentation (`Cellpose` / `Mesmer` / `InstanSeg`) guided by nuclear (DAPI/Hoechst) + membrane markers.
- Multi-channel marker gating and antibody-intensity phenotyping (e.g., `Pan-CK`, `CD3`, `CD8`, `CD20`, `CD68`, `CD163`, `alpha-SMA`, `CD31`, `CD235a`) across CODEX / PhenoCycler, Imaging Mass Cytometry (IMC), and mIF WSIs.
- Cross-modality alignment against routine H&E foundation model predictions (`HistoPLUS`, `Phikon-v2`) using consecutive tissue registration.
- Export of per-cell spatial phenotype tables and QuPath-compatible multi-channel GeoJSON annotations.
