# CLAUDE.md – Free drone photogrammetry pipeline on Kaggle

## 1. Project goal
A single Kaggle notebook cell (Python) that turns drone photos into research-grade mapping
products for free, for researchers without powerful computers (author is a researcher in Bangladesh).
The user pastes a Google Drive link (folder of any size, zip/7z/rar/tar, single image, or a list of
links; empty = attached Kaggle dataset), clicks "Save & Run All", and gets:
orthomosaic, DSM, DTM (GeoTIFF), point cloud (LAZ), ODM report (PDF), sea-level DSM/DTM when RTK is
detected, vegetation indices (NDVI/NDRE/GNDVI for multispectral, VARI for RGB), full-res JPG with
world file, PNG/JPG previews, overview image, QA report, methods_draft.md, manifest.json.
Planned release: public GitHub repo, MIT license, NOTICE crediting OpenDroneMap (AGPL-3.0),
CITATION.cff + Zenodo DOI.

The notebook cell is stored in this repository as `kaggle_odm_pipeline.py` (single source of truth).
`colab_uav_mapper.py`, `notebook/uav_mapper_kaggle.ipynb`, `notebook/uav_mapper_colab.ipynb` and
`notebook/uav_mapper_kaggle_multispectral.ipynb` (same code, MODE preset to "multispectral") are GENERATED from it: after every edit of the .py file run
`python tools/build_notebook.py` and commit both files together.
Public-repo files: README.md, LICENSE (MIT), NOTICE, CITATION.cff, CHANGELOG.md, CONTRIBUTING.md,
.github/RELEASE_NOTES.md (text of the newest release, pasted into GitHub Releases), .github/ISSUE_TEMPLATE/, tests/test_pipeline.py + .github/workflows/checks.yml (GitHub Actions: pyflakes + pytest on every push). Author: Md Sabbir Islam (ORCID 0009-0001-9474-9287, Geography and Environment, PUST);
public repo github.com/Sabbir0Sojib/UAV-Mapper (default branch main). README style (user's choice): short and clean, centered header (.github/assets/logo.svg, title,
one-line tagline, Open in Kaggle/Colab shields badges, icon row = .github/assets/platforms.svg
(Kaggle + Colab tiles drawn in skillicons style, Simple Icons CC0 paths; skillicons.dev has no Kaggle/Colab)
immediately followed, with no whitespace, by the skillicons.dev row).
Logo: flat, no container, NO green (user rejected gradient/"AI-looking" and green logos): three stacked
isometric map layers (slate, light slate, orange top) with a white survey flight path, orange dot = drone, no em dashes, no long explanations. Project name: "UAV Mapper".

## 2. Hard constraints (do not break)
- The pipeline MUST stay ONE notebook cell, runnable with "Save & Run All" (background mode).
  The generated notebooks put only a small STEP 1 cell (DRIVE_LINK) in front of it (see 7i).
- Users are non-programmers: only the SETTINGS block should need editing; errors must be plain English.
- The code cannot be tested by you: it only runs on Kaggle. The user tests and pastes logs back.
  Make small, careful, well-explained changes. Never rewrite working parts without a reason.
- Do NOT re-paste or rewrite the whole code in chat. Edit `kaggle_odm_pipeline.py` with small
  targeted changes and explain them as "find this → replace with this".

## 3. Kaggle environment (measured, not assumed)
- 4 vCPU, ~31 GB RAM, optional 2x Tesla T4 (driver 580, CUDA 13.0), 12 h session limit,
  ~30 GPU h/week, ~57 GB session disk (/tmp), 20 GB saved output (/kaggle/working).
- Notebook runs as root inside a container.
- NOT available: Docker, `mount` (permission denied), `unshare`/user namespaces.
- KILLS THE SESSION (exit 137): any ptrace-based tool (proot, udocker). Never use them.
- Available: chroot, mknod, gcc, internet (must be switched on), Python 3.13.

## 4. Architecture and WHY each workaround exists (each was found by debugging a real failure)
1. Input: gdown (upgraded; versions after April 2026 list Drive folders with >50 files via
   /embeddedfolderview) with a fallback parser of that page. Parallel downloads, retries.
   A `.download_complete` sentinel prevents processing a partial download after a rerun.
2. Pre-flight: ignore non-images, hidden files, thumbnails, IGNORE_FOLDERS, GeoTIFF map files
   (TIFF tags 33922/34735/33550 or >15000 px). Group by band count: 3 bands = RGB, 1 = multispectral,
   other = unsupported. Reads DJI XMP (first + last 300 KB): GimbalPitchDegree, RtkFlag, BandName,
   Irradiance. Oblique share >20% → --auto-boundary. Duplicate file names across flights get a
   folder-hash prefix. Optional gcp_list.txt is auto-detected and used if its image names match.
3. ODM without Docker: download image layers from the Docker Hub registry API (token refresh on 401,
   sha256 verification of every layer), apply whiteouts (incl. opaque) safely inside the root,
   extract with tar, run with `chroot`. GPU build pinned by digest
   sha256:8d18013af663e2bf7f7a88cbcedb0c87f203a2c4747842ed323f5d90ff665ce7 (ODM 3.6.2, tested).
   CPU build = tag 3.6.2.
4. Inside the chroot:
   - Static copies of some /proc files; mknod /dev/null, zero, random, urandom; /dev/shm dir.
   - HOME=/root, USER, TMPDIR (PDAL failed with "No home directory found").
   - GDAL_CACHEMAX=4096: rasterio's bundled GDAL SEGFAULTED when it computed the cache size
     automatically (fixed value works; percentage values also crashed).
   - exifread patch: `printable = str(values[0])` → guarded (newer DJI MakerNote has an empty field).
   - Copy /etc/resolv.conf and /etc/hosts (ODM downloads its OpenPointClass model).
   - CUDA needs LIVE /proc/self/maps (cuInit returned 304 without it). Solution: procfix.c,
     an LD_PRELOAD library compiled at runtime, redirecting /proc/... opens to the real /proc via
     fd 99 opened before chroot. A .pth file (zz_keep_proc_fd.pth) patches subprocess.Popen to pass
     fd 99 to child processes. (sitecustomize.py did NOT work: Ubuntu's own one shadows it.)
   - GPU: recreate /dev/nvidia* with mknod; copy driver libs ONLY from /usr/local/nvidia/lib64
     (copies from cuda compat / Julia folders caused a libcuda version mismatch).
5. Self-tests before processing: ODM starts, sub-processes see real /proc, cuInit OK, popsift OK.
   EXIF check of every image with ODM's own reader (tab-separated bad list; >5% bad → job skipped).
6. ODM run: process group + timer kill before the 12 h limit. Recovery:
   OOM (exit 137 or markers) → retry from the failed stage with 2 jobs + --auto-boundary,
   then 1 job + lower --pc-quality (rerun from openmvs if the failure was later); if the failure was in
   mvs_texturing: 1 job + --texturing-skip-global-seam-leveling, rerun from mvs_texturing (see 7j).
   Multispectral: if camera+sun calibration fails → retry once with camera.
7. Post-processing on the host: RTK fixed+float >50% → ellipsoidal heights → geoid correction
   (EGM2008, fallback EGM96, N on a 17x17 grid, bilinear) with datum tags; otherwise heights are
   labelled "as recorded by the drone (vertical datum not verified)". Full-res JPG capped at
   250 MP. Indices with fixed colour scales; unstable denominators masked. QA (missing metric = WARN,
   never a silent PASS). methods_draft.md with the run's real values. Manifest written after each job.

## 5. Things a reviewer claimed that are WRONG (do not "fix" them)
- (CORRECTED 2026-12-06: `--pc-tile` is NOT accepted by ODM 3.6.2, see 7j. The old docs page is for older ODM.)
- ODM's --pc-filter default is already 2.5.
- ANSI colour codes do not break the "Running X stage" regex (codes are outside the phrase).
- Python zipfile already strips ".." and absolute paths; tar uses filter="data".
- OOM was correctly detected in the real log (exit code 137 + "You ran out of memory!").

## 6. Test results
| Dataset | HW | Result |
|---|---|---|
| 53 img, DJI FC6310 4864x3648, no RTK | CPU | 76.7 min, 53/53 aligned, 0.67 px, 12.1 M pts |
| same 53 | GPU | 38.8 min (OpenMVS 36.3→3.7 min), 0.58 px, 10.9 M pts, deeper water/edge holes |
| 420 img, DJI M3M RGB 5280x3956, RTK-like (GPS res. 0.18 m) | GPU | ~2 h, 420/420, 0.82 px, 23.6 M pts, GSD 1.9 cm; two runs reproduced (CE90 0.267 vs 0.269 m) |
| 209 img, FC6310 5472x3648 | GPU | OOM in OpenMVS (30/31 GB), "scene unbounded", 8 components (main 172). Fixed in v2 by retries + --auto-boundary: NOT yet re-tested |
| same 209, **v2 code** | GPU | 2026-11-30: 39.0 min total (ODM 33.7), NO OOM this time, 193/209 aligned (92.3%), 0.66 px, GSD 0.52 cm, GNSS res. 1.26 m (CE90 1.98 / LE90 0.87). OpenSfM log: 4 reconstructions (177/12/2/2) but QA said "1 component" (stats.json under-reports) → fixed by reading the log. vari.tif 286 MB vs ortho 238 MB. OOM ladder still NOT exercised |
| same 420 M3M, **v2 code** | GPU | 2026-11-29: 130.5 min total (ODM 122.6), 420/420, 0.82 px, 1 component, GSD 1.90 cm, GNSS res. 0.18 m, CE90 0.27 / LE90 0.23 m — identical to earlier runs. RtkFlag = 16 (single GPS) in all 420 → heights left "as recorded" (DSM median −26.9 m). QA: PASS WITH WARNINGS (DSM/DTM outliers only). vari.tif = 1.86 GB (larger than the 1.05 GB ortho) |
| 188 img FC6310 4864x3648 (Drive folder), **v2.1 + 7e code** | Kaggle GPU | 2026-12-04: 67.7 min total (ODM 58.9, estimate 1.2 h), QUALITY auto = balanced (>80 img), 186/188 (98.9%), 0.54 px, 1 component, 34.6 M dense pts, GSD 1.75 cm, GNSS res. 4.31 m (CE90 8.71 / LE90 0.79), peak RAM 17/31 GB, OpenMVS used GPU (88%). QA: PASS WITH WARNINGS (DSM/DTM outliers; DSM min 37 m below p1 = pond). Heights 'as recorded' are NEGATIVE (DSM median -17.05 m): drone altitude reference, not a bug. vari.tif 1.80 GB vs ortho 1.15 GB (1.6x); output 3.5 GB. Kaggle now reports ~2.7 TB free disk |
| same 53 (zip link), **v2.1 + 7e code** | **Colab** free T4, 2 CPU, 12 GB | 2026-12-04: FIRST COLAB RUN, all self-tests OK (chroot/mknod/CUDA work on Colab). 44.4 min total (ODM 37.5), QUALITY auto = balanced, 53/53, 0.59 px, 1 component, 10.9 M dense pts, GSD 2.64 cm, GNSS res. 6.45 m (CE90 10.87 / LE90 2.31), peak RAM 6/12 GB. QA: PASS WITH WARNINGS (DSM outliers only). Full JPG reduced to 60% (120 MP cap). vari.tif 468 MB vs ortho 285 MB (1.6x). Results copied to MyDrive |
| 1684 band img = 421 captures x 4 (G/R/RE/NIR), DJI M3M MS 2592x1944, 17 GB zip (single-file link), **v2.2 MS notebook** | Kaggle GPU | 2026-12-05: FIRST REAL MULTISPECTRAL RUN. Download 3.6 min, extract to 7.2 min. 120.7 min total (ODM 104.1, estimate 4.3 h: too high, counts band images). ODM "Reconstruction will use 421 images from auto band"; 420/421 (99.8%), 0.77 px, 1 component, 21.0 M dense pts, GSD 3.18 cm, GNSS res. 0.66 m (CE90 0.80 / LE90 0.52), area 0.154 km2, peak RAM 14/31 GB, no memory retry. RtkFlag single GPS = 1684. camera+sun calibration worked (no fallback). NDVI/NDRE/GNDVI written = band roles found in the real ODM MS ortho. QA: PASS WITH WARNINGS (only Height reference: DSM median -26.65 m). Ortho 2.9 GB float32; ndvi/ndre/gndvi ~600 MB each (float32 deflate); full JPG false colour NIR-R-G 16944x14754 (98%, 250 MP cap); output 5.2 GB. ODM report's own ortho preview shows vegetation blue (ODM band rendering, not ours) |
| 728 img FC6310 5472x3648 (Drive folder, new STEP 1 box), **v2.3 code** | Kaggle GPU | 2026-12-05: download 3.3 min, estimate 4.6 h, balanced, --optimize-disk-space. opensfm 120.6 min (GPU only ~5 min for SIFT, RAM ≤12 GB), OpenSfM split into 3 reconstructions: 412 / 308 / 4 images. openmvs 16.7 min (GPU 83%, RAM 18 GB), meshing 4.3, mvs_texturing KILLED after ~7 min at RAM 26/31 GB (exit 137, ODM 'You ran out of memory'). Retry 1 failed at once: `run.py: error: unrecognized arguments: --pc-tile` → no outputs, 157.8 min lost. Fixed in 7j; NOT yet re-run |
| same 53 (UAV.zip single-file link, STEP 1 box), **v2.3 code = release regression run** | Kaggle GPU | 2026-12-06: 25.6 min total (ODM 21.1; estimate 0.5 h), QUALITY auto = high (<=80 img, 31 GB), 53/53, 0.58 px (same as the 2026-11 GPU run), 1 component, 11.0 M dense pts, GSD 2.64 cm, GNSS res. 6.40 m (CE90 10.88 / LE90 2.22), peak RAM 4/31 GB, no memory retry. QA: PASS WITH WARNINGS (DSM outliers only). Full JPG 15379x16254 (88%, 250 MP cap). vari.tif 148 MB vs ortho 281 MB (0.53x: LERC works on Kaggle). Output 0.8 GB. Report: 0.101 km2, relative CE90 0.10 / LE90 0.22 m |
| same 728 (rerun, 7j code) | Kaggle GPU | 2026-12-06: FAILED again, 336 min, no outputs. User: photos are from DIFFERENT flights. opensfm 131.5 min: Reconstruction 0 = 412 img, 1 = 312 (4 lost). openmvs 16 min, mvs_texturing OOM 3 times, always in texrecon 'Generating texture patches' (BEFORE seam leveling): 4 jobs (RAM 18+ GB), retry 1 (2 jobs + auto-boundary), retry 2 (1 job + skip seam leveling, RAM 30/31 GB). Each retry re-ran opensfm feature extraction + matching (~60 min) because --optimize-disk-space had deleted features/ and matches/. Fixed in 7k |
Note: CE90/LE90 from ODM = residuals vs the drone's own GNSS, NOT independent accuracy.

## 7. Status of v2 (current code)
Tested earlier versions: RGB GPU path, folder download (213 files), map-file ignore, exifread fix.
CONFIRMED on Kaggle with v2 (420-image M3M RGB run, GPU): digest-pinned download + sha256 checks,
whiteout handling in the new unpacker, all self-tests, Drive folder containing a zip → extraction,
EXIF check, stats.json key names (all metrics were found), RTK flag reading, geoid step correctly
skipped for non-RTK, VARI, previews, overview, QA report, methods_draft, manifest.
CONFIRMED on Kaggle with v2.2 (2026-12-05, 421-capture M3M MS run): multispectral path, ODM band grouping,
camera+sun calibration, band-role detection, NDVI/NDRE/GNDVI, false-colour JPG, 17 GB single-file zip link.
NOT yet tested on Kaggle: camera+sun -> camera fallback, GCP auto-detect, OOM retry ladder (OOM DETECTION confirmed
2026-12-05; retry 1 was broken by --pc-tile, fixed in 7j), time guard,
geoid correction (needs RTK data), CPU path in final form, 7z/rar/tar, Kaggle-dataset input.

## 7b. Changes after the first v2 test (2026-11-30, NOT yet run on Kaggle)
- New setting CHECK_ONLY: downloads, checks images, sets up ODM and runs the EXIF check, then skips
  ODM processing (job recorded as skipped "CHECK_ONLY"). Used to test input types without GPU hours.
- Step 1 now lists ignored file types and warns about PNG/HEIC/DNG/raw/video; the "No usable images"
  error says what was found instead.
- vari.tif values rounded to 0.001 (digits=3) so it compresses better (was 1.86 GB). NDVI/NDRE/GNDVI unchanged.
  (Confirmed working in the 209 run; size gain is modest: vari ≈ 1.2× ortho size instead of 1.8×.)
- QA "Single connected model" now also counts the "Reconstruction N: X images" lines in the ODM log
  (RECON_PARTS), because stats.json reported 1 component when OpenSfM had 4. Not yet run on Kaggle.
- RtkFlag 0 is now labelled "no RTK (flag 0)" instead of "no position" (photos do have GPS).
- Single-file Drive links: 3 download tries; plain-English error about Google's daily download limit.
- explain_failure(): when ODM fails, a "WHY IT STOPPED" line in plain English (time limit, disk full,
  out of memory after retries, photos could not be connected, other) before the last 60 log lines.
- QA "Images aligned" (<95%) and "Single connected model" (>1 part) now suggest
  EXTRA_ODM = "--min-num-features 20000 --matcher-neighbors 16" (an experiment, not yet verified).
- 209-image report: the separate 12-image part appears as a raised block (3-5 m) in the bottom-right
  of DSM/DTM; median only 363 reconstructed features per image (uniform crop field).

## 7c. v2.1: Google Colab support (2026-11-30, NOT yet run on Colab or Kaggle)
- Platform detection: ON_KAGGLE (/kaggle/working), ON_COLAB (COLAB_RELEASE_TAG or /content/sample_data).
  WORK = /kaggle/working/<project> | /content/<project> | ~/<project>. Kaggle behaviour must stay identical.
- Colab: Drive mounted at start when SAVE_TO_DRIVE; results copied to MyDrive/UAV_Mapper/<project>
  after each job and at the end (save_to_drive). DRIVE_LINK may be a local path ("/content/drive/...");
  a string starting with "/" is one path (spaces allowed); copy_local() copies photos/GCP/archives.
- GPU libs: first of /usr/local/nvidia/lib64 (Kaggle), /usr/lib64-nvidia (Colab), else ldconfig -p
  (excluding compat). On Kaggle this is the same folder as before.
- RAM < 24 GB (free Colab ~12 GB): QUALITY auto = balanced (<=80 images) / fast; full JPG capped 120 MP.
- CONFIRMED 2026-12-04 (53-image run): chroot, mknod, CUDA and popsift all work on free Colab; see section 6.
- Messages no longer mention Kaggle-only limits when not on Kaggle; methods_draft names the platform.

## 7d. Final local check (2026-11-30, run outside Kaggle with synthetic data)
- Steps 0-2 ran for real on a plain Linux machine with a local folder input (path with a space):
  PANORAMA skipped, .png/.MRK reported, camera/GPS/size detected.
- postprocess() ran on synthetic ODM-like outputs: previews, full JPG + world file, VARI (0.001 steps),
  QA (4 parts from RECON_PARTS, hints), overview, methods_draft all OK.
- BUG FOUND + FIXED: geoid download failed silently. pyproj's PROJ uses a built-in CA path
  (/etc/pki/tls/certs/ca-bundle.crt) that does not exist on Ubuntu. geoid_grid() now calls
  pyproj.network.set_ca_bundle_path(SSL_CERT_FILE / REQUESTS_CA_BUNDLE / CURL_CA_BUNDLE / certifi /
  /etc/ssl/certs/ca-certificates.crt) and uses errcheck=True so failures are logged. Verified: EGM2008
  N = -50.3 m for the test area, *_msl_egm2008.tif written with datum tags.
- Multispectral postprocess verified on a synthetic float32 ortho with band descriptions
  Green/Red/RedEdge/NIR + Alpha: false colour, NDVI/NDRE/GNDVI values exactly as expected.
  RESOLVED 2026-12-05: ODM's real MS orthophoto (M3M) carries the band descriptions; indices were written.
- Low-RAM option choice and lower_opt verified. ODM itself, chroot, GPU and Colab were NOT run here.

## 7e. Code review fixes (2026-12-04, NOT yet run on Kaggle or Colab)
- Settings validated right after the imports (_choice): MODE/QUALITY/HEIGHT_REF/RADIOMETRIC/ODM_BUILD are
  lower-cased, MODE "ms" = "multispectral", invalid values raise a plain-English error before any download.
- PROJECT_NAME is sanitised to [A-Za-z0-9_-] (it is used unquoted in the ODM shell command).
- Before linking a job's photos, the ODM project folder (P) is deleted: a rerun after a crash in the same
  session used to keep old photos and reuse old ODM stage results.
- OOM retry 2: if the failure came after openmvs and --optimize-disk-space is on (>300 images), rerun from
  opensfm, because ODM 3.6.2 deletes undistorted/reconstruction.json and the dense files after openmvs.
- The download sentinel is removed when a job's raw photos are deleted (two-job runs); the Kaggle-dataset
  sentinel key now includes the names of the attached datasets.
- subprocess output decoded with errors="replace" (sh, run_cmd, ODM log reader).
- BUG FOUND on Colab (2026-12-04): single-file links failed, gdown 6.5.2 removed download(fuzzy=...).
  Now the file ID is read with a regex (/d/ID or id=ID) and passed as gdown.download(id=...); tested that
  gdown 6.5.2 and 5.2.0 both accept the call. Folder download (download(id=...), download_folder) unaffected.
- 7e code CONFIRMED end-to-end on Kaggle (188-image folder) and Colab (53-image zip, single-file link): see section 6.
- Repo moved to the public account: README badges and CITATION repository-code point to
  github.com/Sabbir0Sojib/UAV-Mapper (branch main). Author details filled in LICENSE and CITATION.cff.

## 7f. v2.2 (2026-12-04, tested locally only, NOT yet run on Kaggle or Colab)
- write_index(digits=3) (VARI only) stores float32 with LERC_DEFLATE, MAX_Z_ERROR = 0.0005 (same precision
  as the old rounding, values stay real VARI numbers, ~3x smaller: 4.2 vs 13.0 MB on a synthetic test).
  lerc_ok() writes a 16x16 test file once; without LERC support the old rounding + deflate is used.
  NDVI/NDRE/GNDVI unchanged (still float32 deflate, not rounded).
- QA "Height reference" WARN when a DEM median < -5 m and no geoid/ellipsoid reference (drone altitude).
  CONFIRMED on Kaggle (2026-12-05 MS run: fired for DSM median -26.65 m, the only warning).
- Colab end: save_to_drive() copies only new/changed files (size + mtime), then
  google.colab.drive.flush_and_unmount() blocks until Drive has every file, then "You can close this tab now".
  (Before: 1.1 GB "copied" in 6 s while Drive was still uploading in the background.)
- Verified locally: postprocess() on synthetic negative-height ortho/DSM/DTM with LERC on and off; copy helper.
- Version 2.2.0 (CHANGELOG, CITATION, manifest notebook_version). README benchmarks have a Platform column.

## 7g. After the first MS run (2026-12-05, tested locally only, NOT yet run on Kaggle)
- Version 2.3.0 prepared (header, manifest notebook_version v2.3, CITATION 2.3.0, CHANGELOG). GitHub release + Zenodo DOI
  to be done by the user after a 53-image Kaggle regression run (guide given as a zip, not in the repo).
- 2026-12-05: Zenodo plan PAUSED by the user. Zenodo GitHub sync showed "You have no Repositories on GitHub" even after
  re-authorizing (GitHub shows Zenodo's token as "Never used"): likely Zenodo-side. A release made while Zenodo is
  off gets NO DOI; the DOI can come with a later release (e.g. v2.3.1) once the switch is on.
- estimate_min("ms"): per photo SET, not per band image: n = images / number of distinct BandNames (4 if unknown),
  0.25 min/set GPU (0.8 CPU, unmeasured). 421x4 M3M → 2.3 h (was 4.3 h; real ODM 104 min). RGB formula unchanged.
  Matters because the estimate decides "Skipping ... does not fit in the remaining time" (e.g. MS job after RGB in auto mode).
- NDVI/NDRE/GNDVI now also write_index(digits=3): LERC_DEFLATE MAX_Z_ERROR 0.0005 (fallback: rounded + deflate).
  Synthetic NDVI 3000x3000: 26.0 → 8.9 MB, nodata -9999 exact, max error 0.0005. Real run had ~600 MB each.
  methods_draft (MS) says indices are "stored with 3-decimal precision (maximum error 0.0005)".
- Local check note: GDAL ignores a FLOAT32 alpha band in dataset_mask(); NDVI nodata outside the map comes from the
  denominator test (ODM writes 0 there). Synthetic MS orthos for tests must be 0 outside the map.

## 7h. Code review + automatic checks (2026-12-05, tested locally only, NOT yet run on Kaggle)
- BUG FIXED (seen in ODM 3.6.2 source): the MS orthophoto is 4 float32 bands + float32 alpha (gdalwarp -dstalpha),
  no nodata. GDAL's mask uses an alpha band only for 2/4-band Byte/UInt16 images, so dataset_mask() said every
  pixel was valid: MS previews/overview/full JPG had a black outside area and a washed-out stretch (2% percentile = 0).
  New valid_mask(s, **kw) reads the alpha band itself (colorinterp alpha or description "Alpha") unless GDAL
  already handles it; used in read_preview, full_res_jpg, write_index. RGB outputs byte-identical (checked);
  NDVI/NDRE/GNDVI byte-identical (den = 0 outside already made them nodata).
- full_res_jpg: world-file transform built with rasterio.Affine(a*fx, b*fy, c, d*fx, e*fy, f) instead of
  `transform * transform.scale()` (affine 3 warns that `*` composition is deprecated). .jgw byte-identical.
- ODM unpack: marker file ROOT/.uav_mapper_unpacked written after all layers; without it ROOT is deleted and
  downloaded again (was: code/VERSION existed = reuse, even if a stopped run left a half-unpacked root).
- zipfile closed with `with`; plain-English error if the ODM image has no venv site-packages.
- tests/test_pipeline.py (pytest, ~30 s): default SETTINGS safe to publish (empty DRIVE_LINK, auto, CHECK_ONLY False),
  generated files byte-identical to a fresh build, one code cell, MODE per notebook, versions agree (CITATION.cff,
  CHANGELOG newest heading + date, manifest notebook_version, header), _choice, estimate_min, band_role, and
  postprocess() on synthetic ODM-like RGB (LERC and rounded) and MS orthos (values, nodata, white outside, QA,
  methods). Tests exec code between the section markers ("Helpers for outputs and verification" ... "4) Run each
  job"): keep those headings. Remaining ResourceWarnings (open(...).write pattern) are harmless; CI runs without -W error.

## 7i. STEP 1 link box (2026-12-05, user request, tested locally only, NOT yet run on Kaggle or Colab)
- Generated notebooks = intro + STEP 1 cell. Colab: `DRIVE_LINK = ""  # @param {type:"string"}` text box, cellView "form".
  Kaggle (no forms; user found `DRIVE_LINK = ""` and then a triple-quoted box too complex): a HELPER cell (metadata
  _kg_hide-input + jupyter.source_hidden) registers an IPython input_transformers_cleanup function; the STEP 1 box holds
  only one comment line + an empty line. A cell with no ast.Name/ast.Call (or a SyntaxError) that contains "google.com"
  becomes `DRIVE_LINK = <cell text>`; the program cell (has names) and shell `!` cells are untouched. Keep "google.com"
  out of the box text. Verified in a real kernel (nbclient) by tests: link on next line / on the comment line /
  replacing it, quotes, curly quotes, 2 links, empty box (= Kaggle dataset). Kaggle hiding the helper is NOT verified.
  CONFIRMED 2026-12-05 on Kaggle: the box read a pasted Drive folder link (728-photo run).
- Last cell = STEP 2 (whole pipeline; Colab: hidden form with a title). kaggle_odm_pipeline.py and
  colab_uav_mapper.py stay ONE cell with DRIVE_LINK in SETTINGS (people who paste the file by hand).
- build_notebook.py link_from_step1(): in STEP 2 the line becomes `DRIVE_LINK = globals().get("DRIVE_LINK", "")`,
  so the STEP 1 value is used and STEP 2 alone still runs. The source line must stay exactly `DRIVE_LINK       = ""`.
- "No input" errors say "DRIVE_LINK at the top of the notebook".
- parse_links(DRIVE_LINK) replaced the old split: per line, a line starting with "/" = local path (spaces allowed); else
  tokens split on whitespace/commas/quotes (" ' “ ” ‘ ’ ` < >), https?:// URLs kept (trailing .;:)] stripped),
  drive/docs.google.com/... without scheme get https://, other words ignored; only words and no link = plain-English error.
  A list/tuple still works. Tested with pytest (test_link_reading_forgives_mistakes).

## 7j. Memory retry fix (2026-12-06, after the 728-photo run; tested locally only)
- ODM 3.6.2 has NO --pc-tile (checked opendm/config.py at tag v3.6.2: 91 options; OpenMVS splits scenes itself with
  --sub-scene-area). Retry 1 = 2 jobs + --auto-boundary only.
- Retry 2 for an OOM in mvs_texturing: 1 job (texrecon --num_threads = max-concurrency) +
  --texturing-skip-global-seam-leveling, rerun from mvs_texturing (lower pc-quality does not shrink the mesh; going
  back to opensfm would cost ~2 h). Rerun from mvs_texturing is safe with --optimize-disk-space: openmvs only deletes
  scene_dense*.mvs/.ply, undistorted tracks.csv/reconstruction.json and depthmaps; texturing needs
  undistorted/reconstruction.nvm, undistorted/images (deleted only after texturing) and the mesh;
  scene_dense_dense_filtered.ply is kept, so the openmvs stage is skipped.
- tests: test_only_real_odm_options_are_used: all "--x" options in string literals of the .py (not comments) must be in
  ODM_362_OPTIONS (frozen copy of the 91 options) except tar/nvidia-smi flags. It fails on the old code (--pc-tile).

## 7k. After the failed 728-photo rerun (2026-12-06, tested locally only, NOT yet run on Kaggle)
- Read in ODM 3.6.2 source (stages/run_opensfm.py, opendm/osfm.py): --optimize-disk-space deletes opensfm/features,
  matches, reports and tracks.csv; on ANY rerun feature_matching() sees no features/ dir and redoes detect_features +
  match_features (~60 min for 728 photos), create_tracks too (reconstruction.json is kept, so reconstruct is skipped).
  (The first fix, option off when > 200 GB free, was replaced in 7l: Kaggle's reported free space is not proven usable.)
- 7j assumption WRONG for this case: texrecon ran out of memory in "Generating texture patches", which comes BEFORE
  global seam leveling, so --texturing-skip-global-seam-leveling and fewer threads did not help (patches hold float
  pixels of the whole area). Undistorted image size = ODM gsd.image_max_size: scale = smallest power of 2 >=
  1.5 x GSD / --orthophoto-resolution, capped at 1 -> with our 1 cm and GSD > 0.33 cm images stay FULL size.
  Retries kept (cheap now: they rerun only texturing), but they rarely help a texturing OOM.
- explain_failure(): texturing OOM gets its own message: names RECON_PARTS ("2 separate groups of photos (412 / 312),
  probably separate flights") and says to process each flight separately. Test: test_texturing_out_of_memory_message_names_the_flights.
- Idea NOT done (needs a Kaggle test): ODM --split / --split-overlap (submodels textured separately), or automatic one
  job per flight (time gaps / subfolders).

## 7l. v2.3.1: full code review, all found bugs fixed (2026-12-22, tested locally only, NOT yet run on Kaggle or Colab)
Every item has a test at the end of tests/test_pipeline.py.
- Heights: a GCP file (no --use-exif) → HEIGHT_REF auto = "gcp": label "height in the height system of the GCP file", NO geoid
  step (before: RTK + GCP subtracted N on top of GCP heights). Ellipsoidal GCP heights: user sets HEIGHT_REF = "ellipsoid".
- GCP choice (gcp_rows, choose_gcp): ODM sets bundle_use_gps: no with a GCP file, so a part without triangulated GCPs gets
  scale 1 / shift 0. Therefore a file needs >= 3 points, each in >= 2 photos; if photo names repeat (folder codes), it must give
  that for EVERY folder and be unambiguous, else GPS is used and the log says to process flights separately. A file inside a
  flight's folder belongs to that flight (also when it was set aside). QA warns when a GCP run has more than one part.
- Folders: free_folder() adds _2, _3... if rgb/ or ms/ already holds .tif/.laz (WORK, and separately the Drive folder,
  DRIVE_OUT): the second Colab survey with the default PROJECT_NAME used to overwrite the first in MyDrive. Kaggle warns
  when /kaggle/working already holds > 10 GB. All of ROOT/datasets is deleted before a job. A full output disk while copying
  no longer crashes the cell (copy_error).
- Docker Hub: reg_get repeats network errors/401/408/429/5xx (about 2 min in total); fallback to the newest build ONLY on 404;
  a lost connection inside a layer is repeated (5 tries).
- --optimize-disk-space is on again for every job > 300 photos. keep_finished_stages(P, rerun) makes empty placeholders
  (features/, matches/, tracks.csv; after filterpoints also the dense cloud; after georeferencing also the filtered cloud and
  meshes, only if the .laz exists), because ODM 3.6.2 only checks that they exist. Checked with ODM's real stage files and
  fake programs: 8 rerun stages x RGB/MS all pass and finished work is not repeated.
- Last lines: result_line() prints FAILED / FINISHED WITH AN ERROR + WHY (failure_reason is also in run_info.json).

## 8. Planned test order
0. NEXT: 53-image zip on Kaggle GPU as regression run of v2.3.1, then the user makes the GitHub release v2.3.1.
1. DONE 2026-12-06: 53-image zip, GPU regression (0.58 px, 25.6 min, see section 6). v2.3.0 may be released.
2. Small M3M subset (~30 captures: 30 _D.JPG + 120 _MS_*.TIF), MODE="auto" → RGB + MS jobs.
3. 209-image folder (OOM recovery + auto-boundary).
Input-type checks with CHECK_ONLY = True: direct zip file link, 7z, rar, folder of loose JPGs,
several links, attached Kaggle dataset.

## 9. Open ideas / TODO (after tests pass)
- Measured stage times (from pasted logs). 188 img Kaggle GPU, 67.7 min: setup 4.3, opensfm 19.2 (CPU; GPU only
  briefly for popsift), openmvs 11.5 (GPU 88%), filterpoints+meshing 5.0, mvs_texturing 10.6 (RAM peak 17 GB),
  georef 4.1, dem 2.8, ortho 4.4, report+our postprocess 5.8. MS 421x4: opensfm 62 of 121 min. So the 4 vCPU are the
  bottleneck; ODM 3.6.2 uses ONE GPU and only for feature extraction + OpenMVS; the second T4 and spare RAM idle.
- Kaggle TPU host (more CPU/RAM) was suggested 2026-12-05; the user said no need: do not re-propose.
- Make the README beginner guide (Kaggle Internet/GPU toggles, sharing links, GCP format).
- Optional filter to use only nadir photos for mapping.
- GPU vs CPU comparison on medians/central area (not min values) for the paper.
- Consider consistent --feature-type across CPU/GPU for comparability.

## 10. How to work with me (the user)
- I am a researcher, not a software engineer; explain changes simply.
- When I paste a Kaggle log, find the exact failing step first, then propose the smallest fix.
- Give a short list of what changed and why after every edit.
- Commit author must be the user (GitHub Contributors list): before committing run
  git config user.name "Md Sabbir Islam" && git config user.email "50649622+Sabbir0Sojib@users.noreply.github.com"
- Commit messages: very short, 2 to 5 words (e.g. "Fix geoid download"). GitHub shows them next to
  every file and the user dislikes long ones. History was squashed to one "Initial release" commit.
