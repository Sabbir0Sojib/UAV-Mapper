# Changelog

## 2.3.1 (2026-12-22)

Bug fixes from a full code review. Every fix has an automatic test; not yet run on Kaggle or Colab.

**Fixed**
- **Heights with RTK photos and a GCP file:** the sea-level (geoid) correction was applied on top of the GCP heights, which could shift them by tens of metres. Heights now follow the GCP file. If your GCP heights are ellipsoidal, set `HEIGHT_REF = "ellipsoid"`
- **Old results are never overwritten:** if a folder already holds maps, the new run is saved as `my_survey_2`, `my_survey_3`... (Colab: also in Google Drive, where a second survey used to replace the first one)
- GCP file with photos of several flights: the photo names in the file now follow the renamed photos. A GCP file is used only with at least 3 control points, each marked in 2 or more photos (and for every flight, if photo names repeat); otherwise the log says why and the drone's GPS is used
- A short internet problem no longer switches to an untested OpenDroneMap build, and a lost connection during the OpenDroneMap download is repeated instead of stopping the run
- A failed run now says **FAILED** and the reason in the last lines
- Memory retries no longer repeat about 1 hour of finished work (728-photo run); out-of-memory during texturing gets its own message, which names separate flights

## 2.3.0 (2026-12-06)

First real multispectral run: DJI Mavic 3M, 421 captures (1684 band images), Kaggle, 2 h 1 min. Regression run with this version: 53 photos, Kaggle GPU, 26 min, 0.58 px (same as before).

**Added**
- **STEP 1 box** at the top of every notebook: just paste the Google Drive link, no quotes or code to edit (Kaggle: a plain box with a small hidden helper cell; Colab: a text box, and the program cell is hidden)
- Links are read forgivingly: quotation marks (also curly ones), commas and extra words around a link are ignored; text without a link gives a plain-English error
- **Open in Kaggle Multispectral** button: the Kaggle notebook with `MODE = "multispectral"` already set, generated from the same code
- Automatic checks on GitHub for every change: the output step is tested on synthetic RGB and multispectral data, and the notebooks, settings and version numbers are checked

**Changed**
- `ndvi.tif`, `ndre.tif`, `gndvi.tif` about 3 times smaller (LERC compression, 0.001 precision, like `vari.tif`); the Methods draft states the precision

**Fixed**
- Out-of-memory retry stopped at once with "unrecognized arguments: --pc-tile" (OpenDroneMap 3.6.2 no longer has this option; seen in a 728-photo Kaggle run). If texturing runs out of memory, the second retry now uses 1 parallel job and skips colour balancing between photos. A new check compares every option with OpenDroneMap 3.6.2's list
- Multispectral time estimate counted every band photo (4.3 h instead of about 2 h for 421 Mavic 3M captures), so a large multispectral job could be skipped as "does not fit in the remaining time"
- Multispectral previews, overview and full-size JPG: the area outside the map was black and the colours were washed out, because OpenDroneMap's float transparency band was ignored. Index values were not affected
- Full-size JPG world file: no longer uses a map-coordinate operation that newer library versions are removing
- Running the notebook again after stopping it during the OpenDroneMap download no longer reuses a half-unpacked copy

## 2.2.0 (2026-12-04)

First complete runs on Google Colab (53 images) and with this version on Kaggle (188 images).

**Added**
- QA warning when heights are below sea level (the drone's altitude is not true elevation)

**Changed**
- `vari.tif` about 3 times smaller (LERC compression, same 0.001 precision)
- Colab: waits until Google Drive has saved every file, then says the tab can be closed; files already in Drive are not copied again

**Fixed**
- Single-file Drive links (e.g. a zip) failed with gdown 6 ("unexpected keyword argument 'fuzzy'"); the file ID is now read from the link
- Settings are checked at the start: a typo (e.g. `QUALITY = "medium"`) stops at once with a clear message; upper case is accepted
- `PROJECT_NAME` with spaces or other characters is converted to a safe name
- Running the notebook again in the same session no longer mixes old and new photos
- Memory retry no longer restarts from a stage whose files `--optimize-disk-space` already deleted
- Rerun after an RGB + multispectral run downloads the photos again instead of using an incomplete set
- Unusual characters in the ODM log no longer stop the run

## 2.1.0 (2026-11-30)

**Added**
- Google Colab support (beta): automatic platform detection, Drive folder paths as input, results copied to MyDrive/UAV_Mapper
- Colab notebook and Open in Kaggle / Open in Colab buttons
- Lighter automatic quality on machines with less than 24 GB RAM

**Changed**
- NVIDIA driver libraries are found on Kaggle, Colab and other Linux machines
- New logo

**Fixed**
- Sea-level DSM/DTM for RTK data: the geoid model could not be downloaded on Ubuntu (Kaggle, Colab) because of a certificate path; errors are now shown instead of skipped silently
- Unsupported files (PNG, HEIC, video) in a Drive folder path are now reported
- Colab: the Google Drive copy now includes the complete log

## 2.0.0 (2026-11-30)

**Added**
- Multispectral processing with NDVI, NDRE and GNDVI (beta)
- RGB and multispectral jobs from one input
- `CHECK_ONLY` mode
- zip, 7z, rar, tar, multiple links and Kaggle dataset input
- Automatic `gcp_list.txt` detection
- RTK detection and sea-level heights (EGM2008)
- Out-of-memory recovery and 12 h time guard
- QA report, Methods draft, previews and manifest
- Plain-English failure messages
- Importable Kaggle notebook

**Changed**
- OpenDroneMap GPU build pinned by digest, layers verified by SHA-256
- QA detects split models from the OpenDroneMap log
- Smaller `vari.tif`

## 1.0.0

- RGB processing on Kaggle CPU and GPU without Docker
