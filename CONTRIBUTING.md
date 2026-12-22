# Contributing

## Dataset reports

Results from your own data help most, especially multispectral, RTK, GCP and large surveys.
Open a **Dataset report** issue and attach `qa_report.md` and `manifest.json`.

## Bugs

Open a **Bug report** issue and attach `pipeline_log.txt`. Remove private Drive links first.

## Code changes

1. Edit `kaggle_odm_pipeline.py` (the single source of truth).
2. Run `python tools/build_notebook.py` (updates `colab_uav_mapper.py` and the three notebooks).
3. Run the automatic checks: `pip install requests numpy rasterio pyproj scipy matplotlib pillow pyyaml pytest ipykernel nbclient`, then
   `python -m pytest tests`. GitHub runs them on every push (Actions tab).
4. Test on Kaggle (and Colab if possible) with GPU on, first with `CHECK_ONLY = True`.
5. Open a pull request with the relevant log lines.

Rules:
- The pipeline stays one notebook cell that works with Save & Run All. The generated notebooks add only a small
  STEP 1 cell with the Drive link in front of it.
- Users only edit the `SETTINGS` block. Errors are plain English.
- Every workaround exists because of a real failure. Read [CLAUDE.md](CLAUDE.md) before changing one.
