"""Build the Kaggle and Colab notebooks and colab_uav_mapper.py from kaggle_odm_pipeline.py.

The .py file is the single source of truth. After every change to it, run:

    python tools/build_notebook.py

Each notebook has a short instruction cell, a small STEP 1 cell for the Google Drive link (a text box on Colab;
on Kaggle a plain box made possible by a small hidden helper cell), and STEP 2: one code cell with the whole pipeline, which takes DRIVE_LINK from STEP 1.
colab_uav_mapper.py stays a single cell (header + code) for people who paste it by hand.
The multispectral notebook is the Kaggle notebook with MODE already set to "multispectral".
The code detects Kaggle or Colab by itself, so all notebooks contain the same code.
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
2. **STEP 1:** paste your Google Drive link into the **STEP 1** box below (no quotes needed). Share it as
   *Anyone with the link*. Several links: one per line. Empty box = use an attached Kaggle dataset.
3. **Save Version → Save & Run All**. You can close the browser.
4. Results appear in the **Output** tab.

STEP 2 is the program itself: nothing needs to be changed there. Its SETTINGS block has optional settings,
for example `CHECK_ONLY = True` to test your link and photos in about 5 minutes.
"""

COLAB_INTRO = """# UAV Mapper (Google Colab)
Drone photos to orthomosaic, DSM, DTM, point cloud and QA report with OpenDroneMap.

1. **Runtime → Change runtime type → T4 GPU**.
2. **STEP 1:** paste a Google Drive link into the box below, or a folder in your Drive such as
   `/content/drive/MyDrive/flight1`.
3. **Runtime → Run all**, allow Google Drive access, and keep this tab open.
4. Results are saved to **MyDrive/UAV_Mapper/** and `/content/my_survey`.

Free Colab has about 12 GB RAM, so quality is lowered automatically. For large surveys use the Kaggle notebook.
STEP 2 is the program itself (hidden): nothing needs to be changed. Double-click it to see optional settings,
for example `CHECK_ONLY = True` to test your link and photos in about 5 minutes.
"""

MS_INTRO = """# UAV Mapper: Multispectral (Kaggle)
Multispectral drone photos (for example DJI Mavic 3 Multispectral) to a multispectral orthomosaic,
NDVI, NDRE and GNDVI maps, DSM, DTM and QA report with OpenDroneMap.

`MODE` is already set to `"multispectral"`: only the single-band images (`_MS_G`, `_MS_R`, `_MS_RE`, `_MS_NIR`)
are processed. For RGB photos use the main UAV Mapper notebook.

1. **Settings:** Accelerator **GPU T4 x2**, Internet **On**.
2. **STEP 1:** paste your Google Drive link into the **STEP 1** box below (no quotes needed). Share it as
   *Anyone with the link*. Keep all band files of every photo, with their original names.
3. **Save Version → Save & Run All**. You can close the browser.
4. Results appear in the **Output** tab, in the `ms` folder.

STEP 2 is the program itself: nothing needs to be changed there. To test your link and photos first, set
`CHECK_ONLY = True` in its SETTINGS block. Please report your multispectral results.
"""

# Kaggle has no form fields. This small hidden cell lets the STEP 1 box be a plain box: whatever is pasted there
# (a link with or without quotes, several links) becomes DRIVE_LINK, so nobody can break the Python with a quote.
# Only cells without any Python names/calls that contain "google.com" are changed; the program cell is not.
# Keep "google.com" out of the STEP 1 box text, or an empty box would be read as a link.
KAGGLE_HELPER = """# Helper for the STEP 1 box below: lets it take a plain link. Nothing to change here.
import ast
def _step1_box(lines):
    text = "".join(lines)
    try:
        code = any(isinstance(n, (ast.Name, ast.Call)) for n in ast.walk(ast.parse(text)))
    except SyntaxError:
        code = False
    return lines if code or "google.com" not in text else [f"DRIVE_LINK = {text!r}\\n"]
get_ipython().input_transformers_cleanup.append(_step1_box)
"""

KAGGLE_STEP1 = "# STEP 1: paste your Google Drive link on the next line (a folder, a zip file, or several links)\n\n"

COLAB_STEP1 = """# @title STEP 1: paste your Google Drive link, then Runtime → Run all
# @markdown A folder or zip / 7z / rar / tar link shared as "Anyone with the link", several links separated by commas,
# @markdown or a folder in your Drive such as `/content/drive/MyDrive/flight1`.
DRIVE_LINK = ""  # @param {type:"string"}
"""

KAGGLE_STEP2 = "# ══════════ STEP 2: the program. Nothing needs to be changed (optional settings below) ══════════\n"
COLAB_STEP2 = "# @title STEP 2: the program (runs everything, nothing needs to be changed; double-click for optional settings)\n"



def link_from_step1(code):
    """STEP 2 cell: use the link typed in STEP 1 (and still run if STEP 1 was skipped)."""
    new, n = re.subn(r'^DRIVE_LINK(\s*)=\s*""\s*$',
                     r'DRIVE_LINK\1= globals().get("DRIVE_LINK", "")   # from the STEP 1 cell above', code,
                     count=1, flags=re.M)
    if n != 1:
        raise SystemExit('Could not find the line DRIVE_LINK = "" in kaggle_odm_pipeline.py')
    return new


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
        colab = "colab" in name
        step2 = link_from_step1(preset_mode(code, "multispectral") if "multispectral" in name else code)
        form = {"cellView": "form"} if colab else {}      # Colab: show a text box / a title instead of the code
        nb = {
            "cells": [
                {"cell_type": "markdown", "metadata": {}, "source": cell_lines(intro)},
            ] + ([] if colab else [
                {"cell_type": "code", "execution_count": None, "outputs": [], "source": cell_lines(KAGGLE_HELPER),
                 "metadata": {"_kg_hide-input": True, "jupyter": {"source_hidden": True}}},   # hidden where supported
            ]) + [
                {"cell_type": "code", "execution_count": None, "metadata": dict(form), "outputs": [],
                 "source": cell_lines(COLAB_STEP1 if colab else KAGGLE_STEP1)},
                {"cell_type": "code", "execution_count": None, "metadata": dict(form), "outputs": [],
                 "source": cell_lines((COLAB_STEP2 if colab else KAGGLE_STEP2) + step2)},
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
