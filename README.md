# How a Related Neighbor Shapes Which Word Starts Free Recall

- `supplement.pdf`: Supplementary material (Sections S1--S12, including the descriptive decomposition of eventual recall into starts and later first recalls in Section S4, Table S11).
- `Reproduction/`: Reproduction scripts, archived model predictions, and summary outputs (`python -B run.py --verify`, `python -B run.py --quick`, and `python -B later_table.py`; see `Reproduction/README.md` and `Reproduction/SOURCES.md` for full data provenance and verification commands).
- Note on file size: `Reproduction/inputs/ext_metrics.npz` (39.1 MB) is split byte-for-byte into `ext_metrics.npz.part1` and `ext_metrics.npz.part2` (< 20 MB each) to fit repository single-file upload limits. Running `run.py` or `later_table.py` automatically reassembles `ext_metrics.npz` and verifies its SHA-256 checksum.
