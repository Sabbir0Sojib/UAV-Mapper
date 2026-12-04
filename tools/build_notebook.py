"""Build the Kaggle and Colab notebooks and colab_uav_mapper.py from kaggle_odm_pipeline.py.

The .py file is the single source of truth. After every change to it, run:

    python tools/build_notebook.py

Each notebook has one short instruction cell and ONE code cell with the whole pipeline.
The multispectral notebook is the Kaggle notebook with MODE already set to "multispectral".
The code detects Kaggle or Colab by itself, so both notebooks contain the same code.
"""
import json
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC = ROOT / "kaggle_odm_pipeline.py"
COLAB_PY = ROOT / "colab_uav_mapper.py"

COLAB_HEADER = """# ─────────────────────────────────────────────────────────────────────────────
# GOOGLE COLAB VERSION (generated from kaggle_odm_pipeline.py, do not edit by hand)
# 1. Runtime → Change runtime type → T4 GPU
# 2. Paste this whole file into ONE cell and set DRIVE_LINK below
#    (a Drive link, or a folder in your Drive such as "/content/drive/MyDrive/flight1")
# 3. Runtime → Run all, allow Google Drive access, keep the tab open
# Results: MyDrive/UAV_Mapper/<PROJECT_NAME> and /content/<PROJECT_NAME>
# ─────────────────────────────────────────────────────────────────────────────
"""

KAGGLE_INTRO = """# UAV Mapper (Kaggle)
Drone photos to orthomosaic, DSM, DTM, point cloud and QA report with OpenDroneMap.

1. **Settings:** Accelerator **GPU T4 x2**, Internet **On**.
2. Paste your Google Drive link into `DRIVE_LINK` below (shared as Anyone with the link).
3. **Save Version → Save & Run All**. You can close the browser.
4. Results appear in the **Output** tab.

Set `CHECK_ONLY = True` to test your input in about 5 minutes.
"""

COLAB_INTRO = """# UAV Mapper (Google Colab)
Drone photos to orthomosaic, DSM, DTM, point cloud and QA report with OpenDroneMap.

1. **Runtime → Change runtime type → T4 GPU**.
2. Set `DRIVE_LINK` below to a Google Drive link, or to a folder in your Drive such as
   `"/content/drive/MyDrive/flight1"`.
3. **Runtime → Run all**, allow Google Drive access, and keep this tab open.
4. Results are saved to **MyDrive/UAV_Mapper/** and `/content/my_survey`.

Free Colab has about 12 GB RAM, so quality is lowered automatically. For large surveys use the Kaggle notebook.
Set `CHECK_ONLY = True` to test your input in about 5 minutes.
"""

MS_INTRO = """# UAV Mapper: Multispectral (Kaggle)
Multispectral drone photos (for example DJI Mavic 3 Multispectral) to a multispectral orthomosaic,
NDVI, NDRE and GNDVI maps, DSM, DTM and QA report with OpenDroneMap.

`MODE` is already set to `"multispectral"`: only the single-band images (`_MS_G`, `_MS_R`, `_MS_RE`, `_MS_NIR`)
are processed. For RGB photos use the main UAV Mapper notebook.

1. **Settings:** Accelerator **GPU T4 x2**, Internet **On**.
2. Paste your Google Drive link into `DRIVE_LINK` below (shared as Anyone with the link).
   Keep all band files of every photo, with their original names.
3. **Save Version → Save & Run All**. You can close the browser.
4. Results appear in the **Output** tab, in the `ms` folder.

Multispectral support is new: please report your results. Set `CHECK_ONLY = True` to test your input first.
"""


def preset_mode(code, mode):
    """The same pipeline code with MODE already set (no second copy of the code to maintain)."""
    new, n = re.subn(r'^(MODE\s*=\s*)"auto"', rf'\1"{mode}"', code, count=1, flags=re.M)
    if n != 1:
        raise SystemExit('Could not find the line MODE = "auto" in kaggle_odm_pipeline.py')
    return new


KERNEL = {"display_name": "Python 3", "language": "python", "name": "python3"}
KAGGLE_META = {
    "kernelspec": KERNEL, "language_info": {"name": "python"},
    "kaggle": {"accelerator": "nvidiaTeslaT4", "isGpuEnabled": True,
               "isInternetEnabled": True, "language": "python", "sourceType": "notebook"}}
TARGETS = {
    "uav_mapper_kaggle_multispectral.ipynb": (MS_INTRO, KAGGLE_META),
    "uav_mapper_kaggle.ipynb": (KAGGLE_INTRO, {
        "kernelspec": KERNEL, "language_info": {"name": "python"},
        "kaggle": {"accelerator": "nvidiaTeslaT4", "isGpuEnabled": True,
                   "isInternetEnabled": True, "language": "python", "sourceType": "notebook"}}),
    "uav_mapper_colab.ipynb": (COLAB_INTRO, {
        "kernelspec": KERNEL, "language_info": {"name": "python"},
        "accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"}}),
}


def cell_lines(text):
    lines = text.splitlines(keepends=True)
    if lines and lines[-1].endswith("\n"):
        lines[-1] = lines[-1][:-1]
    return lines


def main():
    code = SRC.read_text(encoding="utf-8")
    colab_code = COLAB_HEADER + code
    COLAB_PY.write_text(colab_code, encoding="utf-8")
    print(f"Wrote {COLAB_PY.relative_to(ROOT)}")
    for name, (intro, meta) in TARGETS.items():
        nb = {
            "cells": [
                {"cell_type": "markdown", "metadata": {}, "source": cell_lines(intro)},
                {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                 "source": cell_lines(colab_code if "colab" in name else
                                      preset_mode(code, "multispectral") if "multispectral" in name else code)},
            ],
            "metadata": meta,
            "nbformat": 4,
            "nbformat_minor": 4,
        }
        out = ROOT / "notebook" / name
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
