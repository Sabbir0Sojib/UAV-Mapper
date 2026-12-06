<div align="center">
  <img src=".github/assets/logo.svg" width="96" alt="UAV Mapper logo">
  <h1>UAV Mapper</h1>
  <p>Drone photos to orthomosaics, elevation models and QA reports, free on Kaggle and Google Colab</p>
  <p>
    <a href="https://www.kaggle.com/kernels/welcome?src=https://github.com/Sabbir0Sojib/UAV-Mapper/blob/main/notebook/uav_mapper_kaggle.ipynb"><img src="https://img.shields.io/badge/Open%20in-Kaggle-20BEFF?logo=kaggle&logoColor=white" alt="Open in Kaggle"></a>
    <a href="https://www.kaggle.com/kernels/welcome?src=https://github.com/Sabbir0Sojib/UAV-Mapper/blob/main/notebook/uav_mapper_kaggle_multispectral.ipynb"><img src="https://img.shields.io/badge/Open%20in-Kaggle%20Multispectral-20BEFF?logo=kaggle&logoColor=white" alt="Open in Kaggle Multispectral"></a>
    <a href="https://colab.research.google.com/github/Sabbir0Sojib/UAV-Mapper/blob/main/notebook/uav_mapper_colab.ipynb"><img src="https://img.shields.io/badge/Open%20in-Colab-F9AB00?logo=googlecolab&logoColor=white" alt="Open in Colab"></a>
  </p>
  <img src=".github/assets/platforms.svg" alt="Kaggle, Google Colab"><img src="https://skillicons.dev/icons?i=py,c,bash,linux,ubuntu,opencv" alt="Python, C, Bash, Linux, Ubuntu, OpenCV">
</div>

<br>

Runs [OpenDroneMap](https://github.com/OpenDroneMap/ODM) inside a single notebook cell on a free cloud GPU. No installation, no Docker, no powerful computer.

## Features

- Orthomosaic, DSM, DTM, point cloud and the OpenDroneMap PDF report
- RGB and multispectral (NDVI, NDRE, GNDVI) in one run
- Heights above sea level when RTK is detected (EGM2008)
- Automatic QA report and a Methods paragraph with your run's numbers
- Google Drive folders, zip, 7z, rar, tar or an attached Kaggle dataset
- Ground control points from `gcp_list.txt`
- Recovers from out-of-memory errors and stops safely before the 12 h limit

## Quick start

### Kaggle (recommended)

1. Share your photos on Google Drive as **Anyone with the link**.
2. Click **Open in Kaggle** above, or paste [`kaggle_odm_pipeline.py`](kaggle_odm_pipeline.py) into one Kaggle cell.
3. **Settings:** Accelerator **GPU T4 x2**, Internet **On**.
4. Paste your link into the **STEP 1** box at the top. No quotes needed.
5. **Save Version → Save & Run All**. Results appear in the **Output** tab.

### Multispectral (Kaggle)

Click **Open in Kaggle Multispectral** above: the same notebook with `MODE = "multispectral"` already set. Follow the Kaggle steps and keep all band files (`_MS_G`, `_MS_R`, `_MS_RE`, `_MS_NIR`) with their original names. Free Colab has too little memory for most multispectral surveys.

### Google Colab

1. Click **Open in Colab** above, or paste [`colab_uav_mapper.py`](colab_uav_mapper.py) into one Colab cell.
2. **Runtime → Change runtime type → T4 GPU**.
3. Paste a Drive link into the **STEP 1** box (`DRIVE_LINK`), or a folder in your Drive such as `/content/drive/MyDrive/flight1`.
4. **Runtime → Run all** and allow Google Drive access. Keep the tab open.
5. Results are saved to **MyDrive/UAV_Mapper/**. Close the tab only after **You can close this tab now**.

STEP 2 is the program: nothing needs to be changed there. Set `CHECK_ONLY = True` in its settings to test your link and photos in about 5 minutes without processing.

### Which one?

| | Kaggle | Colab (free) |
|---|---|---|
| RAM | 31 GB | about 12 GB |
| Runs with the browser closed | Yes | No |
| GPU time | about 30 h per week | varies |
| Best for | Large surveys | Small surveys, quick tests |

## Settings

| Setting | Default | Options |
|---|---|---|
| `DRIVE_LINK` | `""` | In the STEP 1 box: Drive link, several links (one per line), Drive folder path (Colab), or empty for a Kaggle dataset |
| `MODE` | `auto` | `rgb`, `multispectral` |
| `QUALITY` | `auto` | `fast`, `balanced`, `high` |
| `HEIGHT_REF` | `auto` | `ellipsoid`, `msl` |
| `RADIOMETRIC` | `auto` | `camera+sun`, `camera`, `none` |
| `EXTRA_ODM` | `""` | Any [OpenDroneMap option](https://docs.opendronemap.org/arguments/) |
| `CHECK_ONLY` | `False` | `True` checks input only |
| `SAVE_TO_DRIVE` | `True` | Colab: copy results to MyDrive/UAV_Mapper |

## Outputs

```
my_survey/
├── rgb/  or  ms/
│   ├── odm_orthophoto.tif
│   ├── dsm.tif, dtm.tif
│   ├── point_cloud.laz
│   ├── vari.tif  or  ndvi.tif, ndre.tif, gndvi.tif
│   ├── report.pdf, qa_report.md, methods_draft.md
│   └── overview.png, previews, orthophoto_full.jpg
├── manifest.json
└── pipeline_log.txt
```

## Benchmarks

Free tier, Tesla T4.

| Platform | Camera | Images | Time | Aligned | Reprojection | GSD |
|---|---|---|---|---|---|---|
| Kaggle | DJI Phantom 4 Pro | 53 | 26 min | 100% | 0.58 px | 2.6 cm |
| Kaggle | DJI Mavic 3M | 420 | 2 h 10 min | 100% | 0.82 px | 1.9 cm |
| Kaggle | DJI Mavic 3M multispectral | 421 × 4 bands | 2 h 1 min | 99.8% | 0.77 px | 3.2 cm |
| Kaggle | DJI Phantom 4 Pro | 209 | 39 min | 92% | 0.66 px | 0.5 cm |
| Kaggle | DJI Phantom 4 Pro | 188 | 1 h 8 min | 99% | 0.54 px | 1.8 cm |
| Kaggle | DJI Phantom 4 Pro | 53 | 39 min | 100% | 0.58 px | 2.6 cm |
| Colab | DJI Phantom 4 Pro | 53 | 44 min | 100% | 0.59 px | 2.6 cm |

## Limitations

- QA values are internal indicators. Measure independent check points to report positional accuracy.
- Without RTK or GCPs, absolute position follows the drone GPS (about 1 to 3 m).
- Water and uniform crops reconstruct poorly.
- Kaggle allows 12 h per session and about 30 GPU hours per week.
- Free Colab has about 12 GB RAM; quality is lowered automatically.
- Multispectral is tested on one DJI Mavic 3M survey so far. Other multispectral cameras are untested.

## Troubleshooting

| Problem | Fix |
|---|---|
| No internet | Settings → Internet → On (phone-verified account) |
| No images found | Share the Drive folder as Anyone with the link |
| Download failed | Google's daily limit on large files. Retry later or share a folder |
| Stuck in Queued (Kaggle) | Stop other GPU sessions under View Active Events |
| Colab disconnected | Results already copied are in MyDrive/UAV_Mapper. Rerun to continue |
| Low alignment or split model | `EXTRA_ODM = "--min-num-features 20000 --matcher-neighbors 16"` |

Failed runs print a **WHY IT STOPPED** line. [Open an issue](../../issues/new/choose) with `pipeline_log.txt` if you need help.

## Contributing

Edit `kaggle_odm_pipeline.py` only, then rebuild the Colab file and the three notebooks and run the checks:

```bash
python tools/build_notebook.py
python -m pytest tests
```

See [CONTRIBUTING.md](CONTRIBUTING.md). Dataset reports, especially multispectral and RTK, are very welcome.

## Citation

Use the **Cite this repository** button ([CITATION.cff](CITATION.cff)) and cite [OpenDroneMap](https://github.com/OpenDroneMap/ODM).

## License

[MIT](LICENSE). OpenDroneMap (AGPL-3.0) is downloaded at run time and not included. See [NOTICE](NOTICE).
