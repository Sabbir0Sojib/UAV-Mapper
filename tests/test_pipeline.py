"""Automatic checks for UAV Mapper (run by GitHub on every push, or locally with `python -m pytest tests`).

OpenDroneMap itself only runs on Kaggle or Colab, so these tests check everything else:
- the settings block, versions and generated notebooks are consistent;
- small helpers (settings check, time estimate, band names);
- the output step (previews, full JPG, VARI / NDVI / NDRE / GNDVI, QA report, Methods draft)
  on small synthetic orthophotos and elevation models that look like OpenDroneMap's outputs.
"""
import glob
import hashlib
import json
import os
import pathlib
import re
import shutil
import textwrap
import time
import types
from collections import Counter

import numpy as np
import pytest
import rasterio
import rasterio.transform
import requests
from PIL import Image
from rasterio.enums import ColorInterp
from rasterio.transform import from_origin
from scipy.ndimage import gaussian_filter

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC = (ROOT / "kaggle_odm_pipeline.py").read_text(encoding="utf-8")
H = W = 800                                   # synthetic raster size (pixels)


def setting(name, text=SRC):
    """Value of a line `NAME = value` in the SETTINGS block."""
    m = re.search(rf"^{name}\s*=\s*(.+?)\s*(#.*)?$", text, re.M)
    assert m, f"setting {name} not found"
    return eval(m.group(1))                    # the settings are plain Python literals


def code_block(start, end):
    """Source between two marker lines of the notebook (start included, end excluded)."""
    i, j = SRC.index(start), SRC.index(end)
    return SRC[i:j]


# ─────────────── settings, versions, generated files ───────────────

def test_default_settings_are_safe_to_publish():
    assert setting("DRIVE_LINK") == "", "do not commit a personal Drive link"
    assert setting("PROJECT_NAME") == "my_survey"
    for name in ["MODE", "QUALITY", "HEIGHT_REF", "RADIOMETRIC"]:
        assert setting(name) == "auto", f"{name} should be \"auto\" in the published notebook"
    assert setting("ODM_BUILD") == "tested"
    assert setting("CHECK_ONLY") is False
    assert setting("SAVE_TO_DRIVE") is True


GENERATED = ["colab_uav_mapper.py", "notebook/uav_mapper_kaggle.ipynb", "notebook/uav_mapper_colab.ipynb",
             "notebook/uav_mapper_kaggle_multispectral.ipynb"]


def test_generated_files_match_the_source(tmp_path):
    """tools/build_notebook.py must have been run (and its files committed) after the last change of the .py."""
    (tmp_path / "tools").mkdir()
    shutil.copy(ROOT / "tools" / "build_notebook.py", tmp_path / "tools")
    shutil.copy(ROOT / "kaggle_odm_pipeline.py", tmp_path)
    import subprocess
    import sys
    subprocess.run([sys.executable, str(tmp_path / "tools" / "build_notebook.py")], check=True, capture_output=True)
    for rel in GENERATED:
        assert (tmp_path / rel).read_bytes() == (ROOT / rel).read_bytes(), \
            f"{rel} is out of date: run  python tools/build_notebook.py  and commit the result"


def parse_links():
    g = {"re": re}
    exec(re.search(r"^def parse_links\(.*?(?=^\S)", SRC, re.S | re.M).group(0), g)
    return g["parse_links"]


SETTINGS_START, SETTINGS_END = "# ============================ SETTINGS ============================", "# " + "=" * 66 + "\n"
LINK = "https://drive.google.com/drive/folders/AbC123?usp=sharing"
LINK2 = "https://drive.google.com/file/d/XyZ789/view?usp=sharing"


def notebook_cells(rel):
    nb = json.loads((ROOT / rel).read_text(encoding="utf-8"))
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    step2 = code[-1]
    i = step2.index(SETTINGS_START)
    return code, step2, step2[i:step2.index(SETTINGS_END, i + len(SETTINGS_START))]


def kaggle_box_cases(box):
    """What people paste into the Kaggle STEP 1 box, and the links the program must get."""
    return {"nothing (attached dataset)": (box, []),
            "box cleared": ("", []),
            "next line": (box + LINK, [LINK]),
            "on the instruction line": (box.rstrip("\n") + " " + LINK, [LINK]),
            "instead of the instruction": (LINK, [LINK]),
            "with quotes": (box + f'"{LINK}"', [LINK]),
            "with curly quotes": (box + f"“{LINK}”", [LINK]),
            "two links, two lines": (box + LINK + "\n" + LINK2, [LINK, LINK2]),
            "two quoted links, comma": (box + f'"{LINK}", "{LINK2}"', [LINK, LINK2]),
            "old style": (f'DRIVE_LINK = "{LINK}"', [LINK])}


def test_notebooks_have_link_box_and_one_program_cell():
    """STEP 1 = the Drive link box; STEP 2 = the whole pipeline, which uses that link."""
    read = parse_links()
    for rel in GENERATED[1:]:
        code, step2, settings = notebook_cells(rel)
        colab = "colab" in rel
        assert len(code) == (2 if colab else 3), f"{rel}: (helper,) STEP 1 box, ONE program cell"
        assert setting("MODE", step2) == ("multispectral" if "multispectral" in rel else "auto"), rel
        assert len(step2) > 0.9 * len(SRC), f"{rel}: STEP 2 must contain the whole pipeline"
        g = {}
        exec(settings, g)
        assert g["DRIVE_LINK"] == "", rel                # STEP 2 alone still works
        if colab:
            box = code[0]
            assert [l for l in box.splitlines() if not l.startswith("#")] == ['DRIVE_LINK = ""  # @param {type:"string"}']
            g = {}
            exec(box.replace('DRIVE_LINK = ""', f'DRIVE_LINK = "{LINK}"', 1), g)
            exec(settings, g)
            assert read(g["DRIVE_LINK"]) == [LINK]
            continue
        helper, box = code[0], code[1]
        assert "google.com" not in box, "an empty STEP 1 box would be read as a link"
        assert all(l.startswith("#") or not l.strip() for l in box.splitlines()), "the box holds no Python"

        class FakeIPython:                               # the real kernel is used in the next test
            input_transformers_cleanup = []
        g = {"get_ipython": FakeIPython}
        exec(helper, g)
        transform = FakeIPython.input_transformers_cleanup[-1]
        assert transform(step2.splitlines(keepends=True)) == step2.splitlines(keepends=True), "program changed"
        for name, (pasted, links) in kaggle_box_cases(box).items():
            g = {}
            exec("".join(transform(pasted.splitlines(keepends=True))), g)
            exec(settings, g)
            assert read(g["DRIVE_LINK"]) == links, (rel, name)


def test_kaggle_link_box_in_a_real_notebook_kernel():
    """The helper relies on Jupyter (IPython) input transformers: run the real cells in a real kernel, as Kaggle does."""
    nbclient = pytest.importorskip("nbclient")
    nbformat = pytest.importorskip("nbformat")
    pytest.importorskip("ipykernel")
    code, step2, settings = notebook_cells("notebook/uav_mapper_kaggle.ipynb")
    helper, box = code[0], code[1]
    reader = re.search(r"^def parse_links\(.*?(?=^\S)", SRC, re.S | re.M).group(0)
    cases = kaggle_box_cases(box)
    cells = [nbformat.v4.new_code_cell(helper)]
    for name, (pasted, _) in cases.items():
        cells += [nbformat.v4.new_code_cell(pasted),
                  nbformat.v4.new_code_cell("import json, re\n" + settings + reader +
                                            f"print('RESULT', json.dumps([{name!r}, parse_links(DRIVE_LINK)]))\n"
                                            "globals().pop('DRIVE_LINK', None)\n")]
    cells.append(nbformat.v4.new_code_cell("!echo shell commands still work"))
    nb = nbformat.v4.new_notebook(cells=cells)
    nbclient.NotebookClient(nb, kernel_name="python3", timeout=120).execute()
    text = "".join(o.get("text", "") for c in nb.cells for o in c.get("outputs", []))
    got = dict(json.loads(l[7:]) for l in text.splitlines() if l.startswith("RESULT "))
    assert got == {name: links for name, (_, links) in cases.items()}
    assert "shell commands still work" in text


def test_texturing_out_of_memory_message_names_the_flights():
    """728-photo run (2026-12-06): texturing ran out of memory 3 times; the message must point to the real fix."""
    g = {"RECON_PARTS": {0: 412, 1: 312}}
    exec(re.search(r"^def explain_failure\(.*?(?=^\S)", SRC, re.S | re.M).group(0), g)
    tail = 'Generating texture patches:\n\tRunning... Killed\n  File "/code/stages/mvstex.py", line 120\nChild returned 137\n'
    msg = g["explain_failure"](tail, False, True)
    assert "texturing" in msg and "412 / 312" in msg and "each flight separately" in msg
    g["RECON_PARTS"] = {0: 700}
    assert "separate groups" not in g["explain_failure"](tail, False, True)
    assert "texturing" not in g["explain_failure"]("openmvs Killed\nChild returned 137\n", False, True)


def test_link_reading_forgives_mistakes():
    read = parse_links()
    a = "https://drive.google.com/drive/folders/1AbC_d-9?usp=drive_link"
    b = "https://drive.google.com/file/d/1XyZ/view?usp=sharing"
    assert read("") == [] and read("\n  \n") == []
    assert read(a) == [a]
    assert read(f'"{a}"') == read(f"'{a}'") == read(f"“{a}”") == read(f"‘{a}’") == read(f"<{a}>") == [a]
    assert read(f"{a}, {b}") == read(f"{a}\n{b}") == read(f"{a} {b}") == read(f'"{a}","{b}"') == [a, b]
    assert read([a, b]) == [a, b]                       # the old list form still works
    assert read(f"Here is my link: {a}.") == [a]
    assert read(a.replace("https://", "")) == [a]
    assert read("/content/drive/MyDrive/my flight 1") == ["/content/drive/MyDrive/my flight 1"]
    assert read('\n"/content/drive/MyDrive/my flight 1"\n') == ["/content/drive/MyDrive/my flight 1"]
    with pytest.raises(RuntimeError, match="does not contain a Google Drive link"):
        read("my photos")


def test_version_numbers_agree():
    import yaml
    cff = yaml.safe_load((ROOT / "CITATION.cff").read_text(encoding="utf-8"))
    major_minor = ".".join(str(cff["version"]).split(".")[:2])
    assert f'"notebook_version": "v{major_minor}"' in SRC, "manifest notebook_version differs from CITATION.cff"
    assert re.search(rf"GPU or CPU · v{re.escape(major_minor)}\s", SRC), "header version differs from CITATION.cff"
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    first_release = re.search(r"^## (\d+\.\d+\.\d+) \((\d{4}-\d{2}-\d{2})\)", changelog, re.M)
    assert first_release, "CHANGELOG.md needs a heading like '## 2.3.0 (2026-12-05)'"
    assert first_release.group(1) == str(cff["version"]), "newest CHANGELOG version differs from CITATION.cff"
    assert first_release.group(2) == str(cff["date-released"]), "release date differs from CITATION.cff"
    for key in ["title", "authors", "license", "repository-code"]:
        assert key in cff


def test_one_cell_layout_markers_exist():
    """The tests and tools rely on these section headings: keep them when editing."""
    for marker in ["# ============================ SETTINGS ============================",
                   "# ═════════════ Helpers for outputs and verification",
                   "# ═════════════ Post-processing + verification for one job",
                   "# ═════════════ 4) Run each job"]:
        assert marker in SRC


# Every option of OpenDroneMap 3.6.2 (opendm/config.py of the tested build). An option that is not here stops ODM at once
# with "unrecognized arguments" (this happened with --pc-tile in a memory retry on Kaggle, 2026-12-05).
ODM_362_OPTIONS = set("""
    --3d-tiles --align --auto-boundary --auto-boundary-distance --bg-removal --boundary --build-overviews
    --camera-lens --cameras --cog --copy-to --crop --dem-decimation --dem-euclidean-map --dem-gapfill-steps
    --dem-resolution --dsm --dtm --end-with --fast-orthophoto --feature-quality --feature-type --force-gps --gcp
    --geo --gltf --gps-accuracy --gps-z-offset --ignore-gsd --matcher-neighbors --matcher-order --matcher-type
    --max-concurrency --merge --merge-skip-blending --mesh-octree-depth --mesh-size --min-num-features --no-gpu
    --optimize-disk-space --orthophoto-compression --orthophoto-cutline --orthophoto-kmz --orthophoto-no-tiled
    --orthophoto-png --orthophoto-resolution --pc-classify --pc-copc --pc-csv --pc-ept --pc-filter --pc-las
    --pc-quality --pc-rectify --pc-sample --pc-skip-geometric --primary-band --project-path
    --radiometric-calibration --rerun --rerun-all --rerun-from --rolling-shutter --rolling-shutter-readout
    --sfm-algorithm --sfm-no-partial --skip-3dmodel --skip-band-alignment --skip-orthophoto --skip-report
    --sky-removal --sm-cluster --sm-no-align --smrf-scalar --smrf-slope --smrf-threshold --smrf-window --split
    --split-image-groups --split-overlap --texturing-keep-unseen-faces --texturing-single-material
    --texturing-skip-global-seam-leveling --tiles --use-3dmesh --use-exif --use-fixed-camera-params
    --use-hybrid-bundle-adjustment --version --video-limit --video-resolution
""".split())
NOT_ODM = {"--exclude", "--no-same-owner", "--format", "--query-gpu", "--help"}   # tar, nvidia-smi


def test_only_real_odm_options_are_used():
    import io
    import tokenize
    strings = " ".join(t.string for t in tokenize.generate_tokens(io.StringIO(SRC).readline)
                       if t.type in (tokenize.STRING, tokenize.FSTRING_MIDDLE))     # not comments
    used = set(re.findall(r"(?<![\w-])(--[a-z][a-z0-9-]+)", strings)) - NOT_ODM
    assert used <= ODM_362_OPTIONS, f"not ODM 3.6.2 options: {sorted(used - ODM_362_OPTIONS)}"
    assert {"--texturing-skip-global-seam-leveling", "--rerun-from", "--max-concurrency"} <= used


# ─────────────── small helpers ───────────────

def test_settings_check():
    g = {}
    exec(re.search(r"def _choice\(.*?\n    return v\n", SRC, re.S).group(0), g)
    choice = g["_choice"]
    assert choice("MODE", " MS ", ["auto", "rgb", "multispectral"], {"ms": "multispectral"}) == "multispectral"
    assert choice("QUALITY", "High", ["auto", "fast", "balanced", "high"]) == "high"
    with pytest.raises(RuntimeError, match='QUALITY = "medium" is not valid'):
        choice("QUALITY", "medium", ["auto", "fast", "balanced", "high"])


def test_time_estimate():
    block = re.search(r"def estimate_min\(kind, items\):.*?return 1\.2 \* \(12 \+ per \* n\)\n", SRC, re.S).group(0)
    g = {"GPU": True}
    exec(block, g)
    est = g["estimate_min"]
    ms = [{"size": (2592, 1944), "band": b} for b in ["Green", "Red", "RedEdge", "NIR"] for _ in range(421)]
    assert 2.0 < est("ms", ms) / 60 < 2.6               # real run: ODM 104 min for 421 Mavic 3M photo sets
    no_names = [{"size": (2592, 1944), "band": None}] * 1684
    assert est("ms", no_names) == pytest.approx(est("ms", ms))   # 4 bands assumed when names are unknown
    rgb = [{"size": (5280, 3956)}] * 420
    assert 2.0 < est("rgb", rgb) / 60 < 3.2              # real run: ODM 123 min for 420 Mavic 3M photos


# ─────────────── output step on synthetic data ───────────────

@pytest.fixture(scope="module")
def pipe(tmp_path_factory):
    """The output helpers and postprocess() of the notebook, with a stand-in for the rest of the run."""
    work = tmp_path_factory.mktemp("work")
    import pyproj
    g = dict(np=np, os=os, re=re, json=json, time=time, shutil=shutil, rasterio=rasterio, Image=Image,
             pyproj=pyproj, Counter=Counter, RAM_GB=31, PREVIEW_PX=600, PROJECT_NAME="test", WORK=str(work),
             ON_KAGGLE=False, ON_COLAB=False, SAVE_TO_DRIVE=False, HEIGHT_REF="auto", GPU=True, PLATFORM="Kaggle",
             gpu_name="Tesla T4", ODM_VERSION="3.6.2", ODM_DIGEST="sha256:test",
             step=lambda m: None, fmt=lambda v, f="{:.2f}", none="n/a": none if v is None else f.format(v),
             job_meta={"rgb": {"label": "RGB", "oblique_share": 0.0, "camera": "test camera", "size": (4000, 3000)},
                       "ms": {"label": "Multispectral", "oblique_share": 0.0, "camera": "test camera",
                              "size": (2592, 1944), "radiometric": "camera+sun"}})
    exec(code_block("# ═════════════ Helpers for outputs and verification", "# ═════════════ 4) Run each job"), g)
    return g


def field(rng, sigma, amp):
    return gaussian_filter(rng.standard_normal((H, W)), sigma) * amp


def profile():
    return dict(driver="GTiff", width=W, height=H, crs="EPSG:32646",
                transform=from_origin(400000, 2650000, 0.03, 0.03), tiled=True)


def inside_map():
    yy, xx = np.mgrid[:H, :W]
    return (xx + yy) >= 300                      # top-left corner is outside the mapped area


def write_dems(out, rng, median=-26.0):
    z = (median + field(rng, 20, 150)).astype("float32")
    z[~inside_map()] = -9999.0
    for dem in ("dsm", "dtm"):
        with rasterio.open(f"{out}/{dem}.tif", "w", count=1, dtype="float32", nodata=-9999.0, **profile()) as d:
            d.write(z, 1)


def write_stats(out, shots, total):
    stats = {"reconstruction_statistics": {"reconstructed_shots_count": shots, "initial_shots_count": total,
                                           "reprojection_error_pixels": 0.7, "components": 1},
             "gps_errors": {"average_error": 0.66, "ce90": 0.8, "le90": 0.52},
             "odm_processing_statistics": {"average_gsd": 3.18}}
    pathlib.Path(f"{out}/stats.json").write_text(json.dumps(stats), encoding="utf-8")


def run_info(n, opts="--dsm"):
    return dict(code=0, timed_out=False, retries=0, opts=opts, n_used=n, recon_parts=[n], gcp=None,
                set_aside=[], radiometric_used="camera+sun" if "camera+sun" in opts else "none")


def make_rgb(out, rng):
    """Like ODM's RGB orthophoto: uint8 red, green, blue + alpha."""
    base, veg = field(rng, 8, 500) + field(rng, 40, 800), field(rng, 15, 800)
    rgb = [np.clip(c + base + k * veg + rng.normal(0, 4, (H, W)), 0, 255).astype("uint8")
           for c, k in ((110, -.6), (120, .5), (95, -.3))]
    alpha = np.where(inside_map(), 255, 0).astype("uint8")
    with rasterio.open(f"{out}/odm_orthophoto.tif", "w", count=4, dtype="uint8", photometric="RGB", alpha="YES",
                       **profile()) as d:
        d.write(np.stack(rgb + [alpha]))
    return rgb


def make_ms(out, rng):
    """Like ODM's multispectral orthophoto: 4 float32 reflectance bands with names + float32 alpha, 0 outside."""
    veg = field(rng, 15, 6)
    g_ = np.clip(0.06 + field(rng, 8, .4) + veg * .01, .005, 1)
    r_ = np.clip(0.08 + field(rng, 8, .6) - veg * .03, .005, 1)
    re_ = np.clip(0.20 + field(rng, 8, .8) + veg * .05, .005, 1)
    n_ = np.clip(0.30 + field(rng, 8, 1.5) + veg * .15, .01, 1)
    inside = inside_map()
    bands = [np.where(inside, b, 0) for b in (g_, r_, re_, n_)] + [np.where(inside, 255.0, 0)]
    with rasterio.open(f"{out}/odm_orthophoto.tif", "w", count=5, dtype="float32", **profile()) as d:
        d.write(np.stack(bands).astype("float32"))
        for i, name in enumerate(["Green", "Red", "RedEdge", "NIR", "Alpha"], 1):
            d.set_band_description(i, name)
    with rasterio.open(f"{out}/odm_orthophoto.tif", "r+") as d:
        d.colorinterp = [ColorInterp.gray] * 4 + [ColorInterp.alpha]
    return dict(green=g_, red=r_, re=re_, nir=n_)


def qa_lines(out):
    return (pathlib.Path(out) / "qa_report.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("lerc", [True, False], ids=["lerc", "rounded"])
def test_rgb_outputs(pipe, tmp_path, lerc):
    pipe["_LERC"].clear()
    if not lerc:
        pipe["_LERC"]["ok"] = False
    elif not pipe["lerc_ok"]():
        pytest.skip("this GDAL cannot write LERC")
    rng = np.random.default_rng(1)
    out = str(tmp_path)
    r, g, b = [x.astype("float32") for x in make_rgb(out, rng)]
    write_dems(out, rng)
    write_stats(out, 53, 53)
    summary = pipe["postprocess"]("rgb", out, [{"rtk": 16}] * 53, run_info(53))
    for f in ["orthophoto_preview.png", "orthophoto_full.jpg", "orthophoto_full.jgw", "orthophoto_full.prj",
              "vari.tif", "vari_preview.png", "dsm_preview.png", "dtm_preview.png", "overview.png",
              "qa_report.md", "methods_draft.md"]:
        assert (tmp_path / f).exists(), f
    with rasterio.open(tmp_path / "vari.tif") as s:
        v, nod = s.read(1), s.nodata
        assert s.tags()["PRECISION"].endswith("LERC compression)" if lerc else "rounded)")
    inside = inside_map()
    assert (v[~inside] == nod).all()
    den = g + r - b
    ok = inside & (den > 10)
    assert np.abs(v[ok] - np.clip((g - r)[ok] / den[ok], -1, 1)).max() <= 0.0005 + 1e-6
    assert summary["qa_overall"] == "PASS WITH WARNINGS"            # negative heights: "Height reference" warning
    assert "| Height reference | WARN |" in qa_lines(out)
    assert "| Images aligned | PASS | 53 of 53 (100.0%) |" in qa_lines(out)
    corner = np.asarray(Image.open(tmp_path / "orthophoto_preview.png"))[2, 2]
    assert corner.tolist() == [255, 255, 255, 0]                     # outside the map: white and transparent


def test_multispectral_outputs(pipe, tmp_path):
    pipe["_LERC"].clear()
    rng = np.random.default_rng(2)
    out = str(tmp_path)
    b = make_ms(out, rng)
    write_dems(out, rng)
    write_stats(out, 420, 421)
    summary = pipe["postprocess"]("ms", out, [{"rtk": 16}] * 1684,
                                  run_info(1684, "--dsm --radiometric-calibration camera+sun"))
    inside = inside_map()
    expected = {"ndvi": (b["nir"] - b["red"]) / (b["nir"] + b["red"]),
                "ndre": (b["nir"] - b["re"]) / (b["nir"] + b["re"]),
                "gndvi": (b["nir"] - b["green"]) / (b["nir"] + b["green"])}
    for name, e in expected.items():
        with rasterio.open(tmp_path / f"{name}.tif") as s:
            v = s.read(1)
            assert (v[~inside] == s.nodata).all(), name
            assert np.abs(v[inside] - e[inside]).max() <= 0.0005 + 1e-6, name
    for img in ["orthophoto_preview.png", "orthophoto_full.jpg"]:
        px = np.asarray(Image.open(tmp_path / img))[2, 2]
        assert px[:3].tolist() == [255, 255, 255], f"{img}: area outside the map must be white"
    assert "| Radiometric calibration | PASS | camera+sun |" in qa_lines(out)
    assert "| Images aligned | PASS | 420 of 421 (99.8%) |" in qa_lines(out)
    assert summary["qa_overall"] == "PASS WITH WARNINGS"
    methods = (tmp_path / "methods_draft.md").read_text(encoding="utf-8")
    assert "3-decimal precision (maximum error 0.0005)" in methods


def test_band_names(pipe):
    role = pipe["band_role"]
    assert [role(n) for n in ["NIR", "Red", "RedEdge", "Green", "Blue", "Alpha", "", None, "Panchro"]] == \
        ["nir", "red", "re", "green", "blue", "alpha", None, None, None]


# ─────────────── bugs found in the code review of 2026-12-22 ───────────────

def functions(*names, **g):
    """Single functions of the notebook, with stand-ins for the rest of the run."""
    g = {"os": os, "re": re, "glob": glob, "shutil": shutil, "json": json, **g}
    for name in names:
        exec(re.search(rf"^def {name}\(.*?(?=^[^\s#)])", SRC, re.S | re.M).group(0), g)
    return g


def test_gcp_heights_are_not_geoid_corrected(pipe, tmp_path, monkeypatch):
    monkeypatch.setitem(pipe, "geoid_grid", lambda path, n=17: (np.full((n, n), -50.0), "EGM2008", "test"))

    def run(name, rtk, gcp, height_ref="auto", median=12.0, parts=(53,)):
        out = tmp_path / name
        out.mkdir()
        monkeypatch.setitem(pipe, "HEIGHT_REF", height_ref)
        rng = np.random.default_rng(3)
        make_rgb(out, rng)
        write_dems(out, rng, median=median)
        write_stats(out, 53, 53)
        info = {**run_info(53), "gcp": gcp, "recon_parts": list(parts)}
        s = pipe["postprocess"]("rgb", str(out), [{"rtk": rtk}] * 53, info)
        return s, (out / "dsm_msl_egm2008.tif").exists(), qa_lines(out), \
            (out / "methods_draft.md").read_text(encoding="utf-8")
    s, corrected, qa, methods = run("rtk_gcp", 50, "gcp_list.txt")
    assert not corrected and "GCP file" in s["height_label"] and "Height reference" not in qa
    assert "height system of the ground control points" in methods
    assert "GCP file" in run("gcp", 16, "gcp_list.txt")[0]["height_label"]
    assert run("rtk", 50, None)[1], "RTK without GCPs still gets sea-level heights"
    assert run("ellipsoidal_gcp", 16, "gcp_list.txt", "ellipsoid")[1], "the user can say that GCP heights are ellipsoidal"
    assert 'HEIGHT_REF = "ellipsoid"' in run("low_gcp", 16, "gcp_list.txt", median=-40.0)[2]
    assert "WRONG position" in run("two_parts", 16, "gcp_list.txt", parts=(30, 23))[2]
    assert "WRONG position" not in run("two_parts_gps", 16, None, parts=(30, 23))[2]


def test_gcp_file_with_several_flights(tmp_path):
    g = functions("gcp_rows", "choose_gcp", IMG_DIR=str(tmp_path))

    def case(flights, gcp_files, aside=()):
        """flights: {folder: photo numbers}; gcp_files: {folder: {point: photo numbers}}; aside: folders not in the job."""
        photos = [{"path": str(tmp_path / f / f"DJI_{n:04d}.JPG")} for f, ns in flights.items() for n in ns]
        items = [x for x in photos if os.path.basename(os.path.dirname(x["path"])) not in aside]
        clash = len({os.path.basename(x["path"]) for x in items}) < len(items)
        for x in items:
            folder, name = os.path.split(x["path"])
            x["odm_name"] = f"{os.path.basename(folder)}code_{name}" if clash else name
        files = []
        for f, points in gcp_files.items():
            path = tmp_path / f / "gcp_list.txt"
            path.parent.mkdir(exist_ok=True)
            path.write_text("\ufeffEPSG:32646\n# comment\n" + "".join(
                f"{p} 2 3 10 20 DJI_{n:04d}.JPG gcp{p}\n" for p, ns in points.items() for n in ns), encoding="utf-8")
            files.append(os.path.normpath(path))
        best, notes = g["choose_gcp"](sorted(files), photos, items, clash)
        return best and (os.path.relpath(best[0], tmp_path), best[2], best[1]), " ".join(notes)
    three = {1: [1, 2], 2: [3, 4], 3: [5, 6]}
    best, notes = case({"a": range(1, 9)}, {".": three})
    assert best[:2] == ("gcp_list.txt", 3) and not notes
    assert best[2][:2] == ["EPSG:32646", "1 2 3 10 20 DJI_0001.JPG gcp1"]
    best, notes = case({"a": range(1, 9)}, {".": {1: [1, 2], 2: [3, 4], 3: [5]}})      # 3rd point in 1 photo only
    assert best is None and "only 2 usable" in notes
    best, notes = case({"a": range(1, 9), "b": range(20, 29)}, {".": {1: [1, 2]}, "a": three})
    assert best[0] == os.path.join("a", "gcp_list.txt") and "only 1 usable" in notes      # the better file wins
    # several flights with the same photo names: only a file that clearly covers every flight is used
    two = {"a": range(1, 9), "b": range(1, 40)}
    for files in [{".": {**three, 4: [30, 31]}}, {"a": three}, {"a": three, "b": three}]:
        best, notes = case(two, files)
        assert best is None and "Process each flight separately" in notes
    unique = {"a": range(1, 20), "b": range(19, 40)}                                      # only photo 19 repeats
    best, notes = case(unique, {".": {**three, 4: [21, 22], 5: [23, 24], 6: [25, 26]}})
    assert best[1] == 6 and "1 2 3 10 20 acode_DJI_0001.JPG gcp1" in best[2]
    # the GCP file of a flight that was set aside is never used for the other flight's photos
    best, notes = case({"a": range(1, 9), "b": range(1, 40)}, {"a": three}, aside=("a",))
    assert best is None and "don't match" in notes
    assert case({"a": range(1, 9)}, {".": {1: [90, 91]}})[0] is None
    # small copies of the photos with the same names (set aside) must not hide the real photos
    for place in (".", "a"):
        best, notes = case({"a": range(1, 9), "small": range(1, 8)}, {place: three}, aside=("small",))
        assert best[1] == 3 and len(best[2]) == 7 and not notes


def test_old_results_are_never_overwritten(tmp_path):
    work, drive = tmp_path / "work", tmp_path / "MyDrive"
    drive.mkdir()

    def survey(text, index=False):                        # one Colab session: same PROJECT_NAME, empty /content
        shutil.rmtree(work, ignore_errors=True)
        (work / "rgb").mkdir(parents=True)
        (work / "rgb" / "odm_orthophoto.tif").write_text(text)
        if index:
            (work / "rgb" / "vari.tif").write_text(text)
        src = SRC[SRC.index("DRIVE_OUT = {}"):SRC.index("def working_gb():")].replace("/content/drive/MyDrive", str(drive))
        g = functions("has_maps", "free_folder", ON_COLAB=True, SAVE_TO_DRIVE=True, WORK=str(work),
                      PROJECT_NAME="my_survey", step=lambda m: None)
        exec(src, g)
        assert g["save_to_drive"]() and g["save_to_drive"]()          # several copies in one run: same folder
    survey("flight 1", index=True)
    survey("flight 2")
    base = drive / "UAV_Mapper"
    assert sorted(p.name for p in base.iterdir()) == ["my_survey", "my_survey_2"]
    assert (base / "my_survey" / "rgb" / "odm_orthophoto.tif").read_text() == "flight 1"
    assert [p.name for p in (base / "my_survey_2" / "rgb").iterdir()] == ["odm_orthophoto.tif"]
    free = functions("has_maps", "free_folder")["free_folder"]
    assert free(str(tmp_path / "new")) == str(tmp_path / "new")
    assert free(str(work)) == str(work) + "_2"


class Reply:
    def __init__(self, status=200, data=None, chunks=(), digest=None):
        self.status_code, self.data, self.chunks = status, data or {}, chunks
        self.headers = {"Docker-Content-Digest": digest}

    def json(self):
        return self.data

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code}", response=self)

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def iter_content(self, n):
        for c in self.chunks:
            if isinstance(c, Exception):
                raise c
            yield c


def registry(answers):
    """The Docker Hub code with prepared answers instead of the internet."""
    log = []

    def get(url, **kw):
        if "auth.docker.io" in url:
            return Reply(data={"token": "t"})
        a = answers.pop(0)
        if isinstance(a, Exception):
            raise a
        return a
    fake = types.SimpleNamespace(get=get, RequestException=requests.RequestException, HTTPError=requests.HTTPError)
    g = dict(GPU=True, ODM_BUILD="tested", requests=fake, step=log.append, hashlib=hashlib,
             time=types.SimpleNamespace(sleep=lambda s: None))
    exec(code_block("TESTED_GPU_DIGEST = ", "ROOT_REAL = None"), g)
    return g, log


def choose_build(g):
    exec(textwrap.dedent(code_block("    try:\n        digest, m = resolve_manifest(REF)", '    open(DIG, "w")')), g)
    return g["digest"]


def test_network_problem_does_not_change_the_odm_build():
    ok = Reply(data={"layers": []}, digest="sha256:tested")
    g, log = registry([requests.ConnectionError("reset"), Reply(401), Reply(429), Reply(503), ok])
    assert choose_build(g) == "sha256:tested" and not log
    g, log = registry([requests.ReadTimeout("slow")] * 50)
    with pytest.raises(RuntimeError, match="temporary internet problem"):
        choose_build(g)
    assert not log
    g, log = registry([Reply(404), Reply(data={"layers": []}, digest="sha256:latest")])
    assert choose_build(g) == "sha256:latest" and "no longer available" in log[0]     # really gone: use the newest


def test_odm_download_continues_after_a_lost_connection(tmp_path):
    lost = requests.exceptions.ChunkedEncodingError("Connection broken")
    good = "sha256:" + hashlib.sha256(b"abcdef").hexdigest()
    code = textwrap.dedent(code_block('    for i, l in enumerate(m["layers"], 1):', "    cfg_bytes = reg_get"))
    g, log = registry([Reply(chunks=[b"abc", lost]), Reply(chunks=[b"wrong"]), Reply(chunks=[b"abc", b"def"])])
    g.update(m={"layers": [{"digest": good}]}, LAY=str(tmp_path))
    exec(code, g)
    assert (tmp_path / "layer01.tar.gz").read_bytes() == b"abcdef" and len(log) == 2
    g, log = registry([Reply(chunks=[lost]) for _ in range(9)])
    g.update(m={"layers": [{"digest": good}]}, LAY=str(tmp_path))
    with pytest.raises(RuntimeError, match="could not be downloaded"):
        exec(code, g)


def test_summary_says_failed():
    line = functions("result_line")["result_line"]
    base = {"job": "RGB", "processing_minutes": 328.7, "memory_retries": 2}
    failed = line({**base, "odm_exit_code": 137, "failure_reason": "Out of memory"})
    assert "FAILED" in failed and "WHY: Out of memory" in failed and "QA" not in failed
    assert "FINISHED WITH AN ERROR" in line({**base, "odm_exit_code": 0, "failure_reason": "x"})
    assert "QA: PASS | 328.7 min" in line({**base, "odm_exit_code": 0, "qa_overall": "PASS"})
    assert "skipped (time budget)" in line({"job": "RGB", "skipped": "time budget"})


def test_full_output_folder_keeps_the_finished_maps(tmp_path):
    """The real end of the job loop, with a disk that is full after the first map."""
    P, OUT, images = tmp_path / "odm", tmp_path / "out", tmp_path / "odm" / "images"
    for f in ["odm_orthophoto/odm_orthophoto.tif", "odm_dem/dsm.tif", "images/a.jpg"]:
        (P / f).parent.mkdir(parents=True, exist_ok=True)
        (P / f).write_text("map")
    OUT.mkdir()

    def copy(src, dst):
        pathlib.Path(dst).write_text("m")                 # half a file
        if "ortho" in dst:
            raise OSError(28, "No space left on device")
    log, results = [], []
    body = textwrap.dedent(code_block("    # Copy the outputs\n", "    if ji < len(jobs) - 1:"))
    g = dict(os=os, re=re, json=json, hashlib=hashlib, P=str(P), OUT=str(OUT), img_dst=str(images), step=log.append,
             shutil=types.SimpleNamespace(copy=copy, rmtree=shutil.rmtree), code=0, timed_out=False, retries=0, opts="--dsm",
             n_used=1, RECON_PARTS={}, gcp_used=None, set_aside=[], label="RGB", conc=4, rad_fallback=False, why=None,
             job_min=1.0, results=results, save_manifest=lambda: None, save_to_drive=lambda: None)
    exec("for _ in [0]:\n" + textwrap.indent(body, "    "), g)
    assert (P / "odm_orthophoto" / "odm_orthophoto.tif").read_text() == "map", "the only complete map must be kept"
    assert not (OUT / "odm_orthophoto.tif").exists() and (OUT / "dsm.tif").exists()
    assert str(P) in results[0]["failure_reason"]
    g = functions("result_line", results=results, WORK="/w", mins=lambda: 1.0, step=log.append)
    exec(code_block("for r in results:\n    step(result_line(r))", "for dp, _, files in sorted(os.walk(WORK)):"), g)
    assert "FINISHED WITH AN ERROR" in log[-2] and "All results" not in log[-1]


def test_memory_retry_keeps_finished_stages(tmp_path):
    g = {}
    exec(code_block("STAGES = [", "OOM_MARKERS"), g)
    g = functions("keep_finished_stages", "odm_options", STAGES=g["STAGES"], QUALITY="auto", RAM_GB=31, GPU=True,
                  EXTRA_ODM="", job_meta={"rgb": {"oblique_share": 0.0}})
    assert "--optimize-disk-space" in g["odm_options"]("rgb", 301)
    assert "--optimize-disk-space" not in g["odm_options"]("rgb", 300)
    keep, osfm = g["keep_finished_stages"], tmp_path / "opensfm"
    assert not keep(str(tmp_path), "mvs_texturing") and not osfm.exists()             # opensfm never finished
    for f in ["opensfm/reconstruction.json", "opensfm/stats/stats.json", "opensfm/undistorted/reconstruction.nvm",
              "openmvs/scene.mvs", "odm_filterpoints/point_cloud.ply"]:
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / f).write_text("x")
    assert not keep(str(tmp_path), "opensfm") and not (osfm / "features").exists()    # opensfm itself must run again
    dense = tmp_path / "openmvs" / "scene_dense_dense_filtered.ply"
    assert keep(str(tmp_path), "openmvs") and not dense.exists()
    assert (osfm / "features").is_dir() and (osfm / "matches").is_dir() and (osfm / "tracks.csv").exists()
    (osfm / "tracks.csv").write_text("real")
    assert keep(str(tmp_path), "mvs_texturing") and dense.exists()
    assert (osfm / "tracks.csv").read_text() == "real", "never replace a real file"
    # after odm_georeferencing the filtered cloud and the mesh are gone too; only the .laz is needed then
    cloud, laz = tmp_path / "odm_filterpoints" / "point_cloud.ply", tmp_path / "odm_georeferencing/odm_georeferenced_model.laz"
    for f in (cloud, dense):
        f.unlink()
    assert keep(str(tmp_path), "odm_dem") and not cloud.exists()                      # no .laz: ODM must do the work
    laz.parent.mkdir()
    laz.write_text("x")
    assert keep(str(tmp_path), "odm_georeferencing") and not cloud.exists()           # the .laz may be incomplete
    assert keep(str(tmp_path), "odm_dem")
    assert cloud.exists() and dense.exists() and (tmp_path / "odm_meshing" / "odm_25dmesh.ply").exists()
