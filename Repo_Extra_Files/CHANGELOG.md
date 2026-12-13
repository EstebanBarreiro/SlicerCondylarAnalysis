# Changelog

All notable changes to `SlicerCondylarAnalysis` (`CondyleWorkflow`) will be documented in this file.

## [0.3.0] - 2026-12-13
### Added
- Modular package architecture (`CondyleWorkflowLib/`) separating configuration, environment checks, VTK geometry helpers, anatomical ROI detection, remeshing, pole correspondence, distance color maps, and reporting.
- Repository documentation (`README.md`, `TROUBLESHOOTING.md`, `LICENSE`, `.gitignore`) with mandatory pre-processing steps (`SlicerElastix`, `DentalSegmentator`, and `Data` module model export).
- Explicit user confirmation dialog prior to installing optional `openpyxl` dependency.
- CPU logical/physical core reporting in the compatibility panel.

### Changed
- Standardized codebase, UI labels, comments, and output tables to English for open-source collaboration.
- Targeted 3D Slicer 5.12.4+ exclusively.
- Configured `qMRMLNodeComboBox` input selectors with `noneEnabled=True` and no automatic node-name fallback.

## [0.1.0] - 2026-12-01
### Added
- Initial monolithic prototype validated on pilot Class III orthognathic surgery CBCT datasets.
