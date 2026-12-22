# ─────────────────────────────────────────────────────────────────────────────
# GOOGLE COLAB VERSION (generated from kaggle_odm_pipeline.py, do not edit by hand)
# 1. Runtime → Change runtime type → T4 GPU
# 2. Paste this whole file into ONE cell and set DRIVE_LINK below
#    (a Drive link, or a folder in your Drive such as "/content/drive/MyDrive/flight1")
# 3. Runtime → Run all, allow Google Drive access, keep the tab open
# Results: MyDrive/UAV_Mapper/<PROJECT_NAME> and /content/<PROJECT_NAME>
# ─────────────────────────────────────────────────────────────────────────────
# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  UAV Mapper: drone images → orthomosaic, DSM, DTM, indices, QA report    ║
# ║  OpenDroneMap 3.6.2 · Kaggle or Google Colab · GPU or CPU · v2.3         ║
# ╚══════════════════════════════════════════════════════════════════════════╝
# ============================ SETTINGS ============================
# DRIVE_LINK: Google Drive link to a folder (any number of files), a zip / 7z / rar / tar file,
#             or a single image. Several links: "link1, link2". Empty "" = attached Kaggle dataset.
#             Colab: a folder path in your mounted Drive also works, e.g. "/content/drive/MyDrive/flight1".
#             Share as "Anyone with the link". A file named gcp_list.txt (ODM format) is used automatically.
DRIVE_LINK       = ""
PROJECT_NAME     = "my_survey"   # name of the output folder (if it already holds maps, a number is added: my_survey_2)
MODE             = "auto"        # "auto" = every image type found | "rgb" | "multispectral"
QUALITY          = "auto"        # "auto" | "fast" | "balanced" | "high"
HEIGHT_REF       = "auto"        # "auto" (GCP heights if a GCP file is used, ellipsoid if RTK) | "ellipsoid" | "msl" (only if you know it)
RADIOMETRIC      = "auto"        # multispectral: "auto" | "camera+sun" | "camera" | "none"
ODM_BUILD        = "tested"      # "tested" = exact ODM build validated with this notebook | "latest"
EXTRA_ODM        = ""            # optional extra ODM options
IGNORE_FOLDERS   = ["PANORAMA", "__MACOSX", "thumbnail", "thumbnails"]   # folders to skip (any level)
DOWNLOAD_THREADS = 8             # parallel Google Drive downloads for folder links
TIME_BUDGET_H    = 11.3          # Kaggle and Colab stop sessions at about 12 h
PREVIEW_PX       = 4000          # long side of preview images (pixels)
CHECK_ONLY       = False         # True = only download and check the images (~5 min), no ODM processing
SAVE_TO_DRIVE    = True          # Colab only: also copy results to MyDrive/UAV_Mapper (Colab deletes files on disconnect)
# ==================================================================

import os, re, glob, json, time, html, signal, shutil, zipfile, tarfile, hashlib, threading, subprocess
import traceback, requests
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np

# Check the settings first, so a typo stops the run at once with a clear message
def _choice(name, value, allowed, aliases=None):
    v = str(value).strip().lower()
    v = (aliases or {}).get(v, v)
    if v not in allowed:
        raise RuntimeError(f'{name} = "{value}" is not valid. Use one of: ' + ", ".join(f'"{a}"' for a in allowed))
    return v
MODE = _choice("MODE", MODE, ["auto", "rgb", "multispectral"], {"ms": "multispectral"})
QUALITY = _choice("QUALITY", QUALITY, ["auto", "fast", "balanced", "high"])
HEIGHT_REF = _choice("HEIGHT_REF", HEIGHT_REF, ["auto", "ellipsoid", "msl"])
RADIOMETRIC = _choice("RADIOMETRIC", RADIOMETRIC, ["auto", "camera+sun", "camera", "none"])
ODM_BUILD = _choice("ODM_BUILD", ODM_BUILD, ["tested", "latest"])
_name = re.sub(r"[^A-Za-z0-9_-]+", "_", str(PROJECT_NAME).strip()).strip("_") or "my_survey"
if _name != PROJECT_NAME:
    print(f'NOTE: PROJECT_NAME changed to "{_name}" (only letters, numbers, - and _ can be used).')
    PROJECT_NAME = _name

T_START = time.time()
DEADLINE = T_START + TIME_BUDGET_H * 3600
ON_KAGGLE = os.path.isdir("/kaggle/working")
ON_COLAB = not ON_KAGGLE and ("COLAB_RELEASE_TAG" in os.environ or os.path.isdir("/content/sample_data"))
PLATFORM = "Kaggle" if ON_KAGGLE else ("Colab" if ON_COLAB else "Linux")
OUT_ROOT = "/kaggle/working" if ON_KAGGLE else ("/content" if ON_COLAB else os.path.expanduser("~"))
def has_maps(folder):
    return any(glob.glob(f"{glob.escape(folder)}/{k}/{f}") for k in ("rgb", "ms") for f in ("*.tif", "*.laz"))

def free_folder(folder):
    """The folder itself, or folder_2, folder_3... if it already holds maps: old results are never overwritten."""
    n, out = 2, folder
    while has_maps(out):
        out, n = f"{folder}_{n}", n + 1
    return out
WORK = free_folder(f"{OUT_ROOT}/{PROJECT_NAME}")
if os.path.basename(WORK) != PROJECT_NAME:
    print(f'NOTE: "{PROJECT_NAME}" already holds maps, so this run is saved as "{os.path.basename(WORK)}".')
    PROJECT_NAME = os.path.basename(WORK)
os.makedirs(WORK, exist_ok=True)
_LOG = open(f"{WORK}/pipeline_log.txt", "a")

def sh(cmd, timeout=3600):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, errors="replace", timeout=timeout)
        return (r.stdout + r.stderr).strip()
    except subprocess.TimeoutExpired:
        return "[timed out]"

def run_cmd(args, timeout=3600):
    """Run a command without a shell (safe with any file name)."""
    try:
        r = subprocess.run(args, capture_output=True, text=True, errors="replace", timeout=timeout)
        return r.returncode, (r.stdout + r.stderr).strip()
    except Exception as e:
        return -1, str(e)

def mins():
    return (time.time() - T_START) / 60

def step(msg):
    line = f"[{mins():6.1f} min] {msg}"
    print(line, flush=True)
    _LOG.write(line + "\n"); _LOG.flush()

def fmt(v, f="{:.2f}", none="n/a"):
    return none if v is None else f.format(v)

manifest = {"project": PROJECT_NAME, "notebook_version": "v2.3", "platform": PLATFORM,
            "started_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
            "settings": {"MODE": MODE, "QUALITY": QUALITY, "HEIGHT_REF": HEIGHT_REF, "RADIOMETRIC": RADIOMETRIC,
                         "ODM_BUILD": ODM_BUILD, "EXTRA_ODM": EXTRA_ODM, "IGNORE_FOLDERS": IGNORE_FOLDERS,
                         "CHECK_ONLY": CHECK_ONLY, "SAVE_TO_DRIVE": SAVE_TO_DRIVE}}

def save_manifest():
    manifest["total_minutes"] = round(mins(), 1)
    json.dump(manifest, open(f"{WORK}/manifest.json", "w"), indent=2, default=str)

# ═════════════ 0) Environment checks ═════════════
def internet_ok():
    for url in ("https://www.google.com/generate_204", "https://pypi.org/simple/"):
        try:
            if requests.get(url, timeout=15).status_code < 400:
                return True
        except Exception:
            pass
    return False
if not internet_ok():
    raise RuntimeError("No internet connection. " + ("In the right panel set Settings → Internet → On, then run again."
                       if ON_KAGGLE else "Check the runtime's internet connection and run again."))

def mount_drive():
    """Colab: connect Google Drive (asks for permission once)."""
    if ON_COLAB and not os.path.isdir("/content/drive/MyDrive"):
        from google.colab import drive
        drive.mount("/content/drive")
    return os.path.isdir("/content/drive/MyDrive")
pip_out = sh("pip install -q -U gdown 2>&1; pip install -q rasterio pyproj scipy matplotlib 2>&1")
try:
    import gdown, rasterio, pyproj, scipy
except ImportError as e:
    raise RuntimeError(f"Could not install required packages ({e}).\n{pip_out[-800:]}")
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
manifest["host_packages"] = {"gdown": getattr(gdown, "__version__", "?"), "rasterio": rasterio.__version__,
                             "pyproj": pyproj.__version__, "numpy": np.__version__, "scipy": scipy.__version__}
GPU = "GPU" in sh("nvidia-smi -L 2>/dev/null")
RAM_GB = int(sh("free -g | awk '/Mem/{print $2}'") or 0)
gpu_name = sh("nvidia-smi --query-gpu=name --format=csv,noheader | head -1") if GPU else "none"
step(f"0) {PLATFORM} | GPU = {gpu_name} | {os.cpu_count()} CPU cores | {RAM_GB} GB RAM | internet OK")
if ON_COLAB:
    step("   Colab: keep this browser tab open until the run finishes.")
    if SAVE_TO_DRIVE:
        try:
            if mount_drive():
                step("   Google Drive connected: results will also be copied to MyDrive/UAV_Mapper/")
        except Exception as e:
            step(f"   Google Drive not connected ({str(e)[:80]}); results stay in /content only.")
if ON_KAGGLE:
    old_gb = int(sh("du -sb /kaggle/working 2>/dev/null | cut -f1") or 0) / 1e9
    if old_gb > 10:
        step(f"   WARNING: /kaggle/working already holds {old_gb:.0f} of 20 GB (old results). This run may not fit: "
             "download old results and delete their folders first.")
manifest["hardware"] = {"gpu": gpu_name, "cpu_cores": os.cpu_count(), "ram_gb": RAM_GB}

# ═════════════ 1) Get the images (folders, archives, single files, or Kaggle dataset) ═════════════
IMG_DIR = "/tmp/uav/raw"
EXTS = (".jpg", ".jpeg", ".tif", ".tiff")
ARCH_EXTS = (".zip", ".7z", ".rar", ".tar", ".tgz", ".gz", ".bz2", ".xz")
GCP_NAMES = {"gcp_list.txt"}
SKIP = {s.lower() for s in IGNORE_FOLDERS}

def list_imgs(folder, follow=False):
    """All usable images in all subfolders; skips ignored/hidden folders, non-images, thumbnails."""
    out = []
    for dp, dirs, files in os.walk(folder, followlinks=follow):
        dirs[:] = [d for d in dirs if d.lower() not in SKIP and not d.startswith(".")]
        for f in files:
            if f.startswith(".") or not f.lower().endswith(EXTS):
                continue
            p = os.path.join(dp, f)
            if os.path.getsize(p) < 10_000:
                continue
            out.append(p)
    return sorted(out)

def find_gcp_files(folder, follow=False):
    out = []
    for dp, dirs, files in os.walk(folder, followlinks=follow):
        dirs[:] = [d for d in dirs if d.lower() not in SKIP and not d.startswith(".")]
        out += [os.path.join(dp, f) for f in files if f.lower() in GCP_NAMES]
    return sorted(out)

def file_kind(path):
    """Detect the real file type from its content, not its name."""
    try:
        with open(path, "rb") as f:
            sig = f.read(8)
    except OSError:
        return "unknown"
    if sig.startswith(b"7z\xbc\xaf\x27\x1c"):
        return "7z"
    if sig.startswith(b"Rar!\x1a\x07"):
        return "rar"
    if sig[:3] == b"\xff\xd8\xff" or sig[:4] in (b"II*\x00", b"MM\x00*"):
        return "image"
    if zipfile.is_zipfile(path):
        return "zip"
    try:
        if tarfile.is_tarfile(path):
            return "tar"
    except Exception:
        pass
    return "unknown"

def extract_archive(path, dest, kind):
    os.makedirs(dest, exist_ok=True)
    if kind == "zip":
        with zipfile.ZipFile(path) as z:
            z.extractall(dest)                            # strips absolute paths and ".." itself
    elif kind == "tar":
        with tarfile.open(path) as t:
            try:
                t.extractall(dest, filter="data")         # blocks path traversal
            except TypeError:
                t.extractall(dest)
    elif kind == "7z":
        sh("pip install -q py7zr")
        import py7zr
        with py7zr.SevenZipFile(path, "r") as z:
            if any(n.startswith("/") or ".." in n.replace("\\", "/").split("/") for n in z.getnames()):
                raise RuntimeError(f"Unsafe paths inside {os.path.basename(path)}; archive refused.")
            z.extractall(dest)
    elif kind == "rar":
        if not shutil.which("unrar") and not shutil.which("7z"):
            sh("apt-get update -qq && (apt-get install -y -qq unrar || apt-get install -y -qq p7zip-full p7zip-rar)",
               timeout=900)
        if shutil.which("unrar"):
            run_cmd(["unrar", "x", "-o+", "-inul", path, dest + "/"])
        elif shutil.which("7z"):
            run_cmd(["7z", "x", "-y", f"-o{dest}", path])
        if not os.listdir(dest):
            raise RuntimeError(f"Could not open {os.path.basename(path)} (.rar). Please re-upload it as .zip.")

def expand_archives(folder, rounds=3):
    """Extract every archive found (also archives inside archives), then delete it to save disk."""
    for _ in range(rounds):
        todo = []
        for dp, _, files in os.walk(folder):
            for f in files:
                p = os.path.join(dp, f)
                if f.lower().endswith(EXTS) or f.lower() in GCP_NAMES or f.startswith("."):
                    continue
                k = file_kind(p)
                if k in ("zip", "7z", "rar", "tar"):
                    todo.append((p, k))
        if not todo:
            return
        for p, k in todo:
            step(f"   Extracting {os.path.basename(p)} ({k}, {os.path.getsize(p) / 1e6:.0f} MB)...")
            base = re.sub(r"(\.tar)?\.[A-Za-z0-9]+$", "", p)
            extract_archive(p, base + "_extracted", k)
            os.remove(p)

# --- Google Drive folders of any size (no API key needed) ---
def copy_local(src, dest):
    """Copy photos, GCP files and archives from a local folder (e.g. mounted Google Drive)."""
    imgs = list_imgs(src, follow=True)
    more = find_gcp_files(src, follow=True) + \
        [os.path.join(dp, f) for dp, _, fs in os.walk(src, followlinks=True)
         for f in fs if file_kind(os.path.join(dp, f)) in ("zip", "7z", "rar", "tar")]
    for p in imgs + more:
        d = os.path.join(dest, os.path.relpath(p, src))
        os.makedirs(os.path.dirname(d), exist_ok=True)
        shutil.copy2(p, d)
    copied = set(imgs + more)
    skipped = Counter(os.path.splitext(f)[1].lower() or "(no extension)"
                      for dp, dirs, fs in os.walk(src, followlinks=True)
                      if not any(x.lower() in SKIP or x.startswith(".")
                                 for x in os.path.relpath(dp, src).split(os.sep) if x != ".")
                      for f in fs if not f.startswith(".") and os.path.join(dp, f) not in copied)
    if skipped:
        step("   Not copied (not photos): " + ", ".join(f"{e} ({n})" for e, n in skipped.most_common(10)))
        bad = sorted(e for e in skipped if e in {".png", ".heic", ".heif", ".dng", ".raw", ".cr2", ".cr3",
                                                 ".nef", ".arw", ".mp4", ".mov"})
        if bad:
            step(f"   NOTE: {', '.join(bad)} files cannot be used. Convert photos to JPG first.")
    return len(imgs), len(more)

def download_drive_folder(url, dest):
    import inspect
    m = re.search(r"/folders/([A-Za-z0-9_-]+)", url) or re.search(r"[?&]id=([A-Za-z0-9_-]+)", url)
    if not m:
        raise RuntimeError(f"Could not read the folder ID from the link: {url}")
    folder_id = m.group(1)
    new_gdown = "remaining_ok" not in inspect.signature(gdown.download_folder).parameters

    def gdown_listing():
        res = gdown.download_folder(url, output=dest, quiet=True, skip_download=True) or []
        return [(f.id, os.path.relpath(f.local_path, dest)) for f in res]

    def page_listing(fid=folder_id, path=""):
        page = requests.get(f"https://drive.google.com/embeddedfolderview?id={fid}", timeout=120).text
        out = []
        for eid, href, title in re.findall(
                r'<div class="flip-entry" id="entry-([^"]+)".*?<a href="([^"]+)".*?'
                r'<div class="flip-entry-title">(.*?)</div>', page, re.S):
            name = html.unescape(title).replace("/", "_").strip()
            if "/folders/" in href:
                if name.lower() not in SKIP and not name.startswith("."):
                    out += page_listing(eid, os.path.join(path, name))
            else:
                out.append((eid, os.path.join(path, name)))
        return out

    def listing():
        if new_gdown:
            try:
                return gdown_listing()
            except Exception as e:
                step(f"   gdown listing failed ({str(e)[:80]}), reading the folder page directly...")
        return page_listing()

    step("   Listing the folder (big folders can take a few minutes)...")
    files = listing()
    for _ in range(6):                    # Google may still be indexing a big folder: list again until stable
        if len(files) < 50:
            break
        time.sleep(30)
        again = listing()
        if len(again) <= len(files):
            break
        step(f"   Folder still being indexed by Google: {len(files)} → {len(again)} files, checking again...")
        files = again

    def wanted(rel):
        parts = [p.lower() for p in rel.split(os.sep)[:-1]]
        ok_name = rel.lower().endswith(EXTS + ARCH_EXTS) or os.path.basename(rel).lower() in GCP_NAMES
        return ok_name and not any(p in SKIP or p.startswith(".") for p in parts)
    todo, seen = [], set()
    for fid, rel in files:
        rel = os.path.normpath(rel)
        if rel.startswith("..") or os.path.isabs(rel) or not wanted(rel):
            continue
        if rel in seen:
            stem_, ext_ = os.path.splitext(rel)
            rel = f"{stem_}_{fid[:6]}{ext_}"
        seen.add(rel)
        todo.append((fid, rel))
    if not todo:
        raise RuntimeError("No images or archives found in the folder. Is it shared as 'Anyone with the link'?")
    step(f"   Folder has {len(files)} files: downloading {len(todo)}, {DOWNLOAD_THREADS} at a time...")

    def dl_one(fid, rel):
        out = os.path.join(dest, rel)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        for attempt in range(6):
            try:
                try:
                    gdown.download(id=fid, output=out, quiet=True, use_cookies=False)
                except TypeError:
                    gdown.download(id=fid, output=out, quiet=True)
                if os.path.exists(out) and os.path.getsize(out) > 0 and \
                        (file_kind(out) != "unknown" or os.path.basename(out).lower() in GCP_NAMES):
                    return True
            except Exception:
                pass
            if os.path.exists(out):
                os.remove(out)
            time.sleep(3 * (attempt + 1))
        return False

    done = failed = 0
    with ThreadPoolExecutor(DOWNLOAD_THREADS) as ex:
        futs = [ex.submit(dl_one, fid, rel) for fid, rel in todo]
        for fu in as_completed(futs):
            done += 1
            failed += 0 if fu.result() else 1
            if done % 250 == 0 or done == len(todo):
                step(f"   downloaded {done}/{len(todo)} ({failed} failed)")
    if failed > 0.05 * len(todo):
        raise RuntimeError(f"{failed} of {len(todo)} downloads failed. Google may be limiting downloads "
                           "right now: try again in a few hours, lower DOWNLOAD_THREADS, or share a zip instead.")
    if failed:
        step(f"   WARNING: {failed} file(s) could not be downloaded and were skipped.")
    return len(todo) - failed

def parse_links(value):
    """Links in DRIVE_LINK. Forgiving: quotes (also curly ones), commas, new lines and extra words are ignored."""
    text = "\n".join(map(str, value)) if isinstance(value, (list, tuple)) else str(value)
    links, other = [], []
    for line in text.splitlines():
        line = line.strip().strip("\"'“”‘’`<>").strip()
        if line.startswith("/") and "://" not in line:
            links.append(line)                         # a folder path (Colab); it may contain spaces
            continue
        for tok in re.split(r"[\s,\"'“”‘’`<>]+", line):
            tok = tok.rstrip(".;:)]")
            m = re.search(r"https?://\S+", tok)
            if m:
                links.append(m.group(0))
            elif re.match(r"(drive|docs)\.google\.com/", tok):
                links.append("https://" + tok)
            elif tok:
                other.append(tok)
    if other and not links:
        raise RuntimeError(f'DRIVE_LINK does not contain a Google Drive link (it has: "{" ".join(other)[:80]}"). '
                           "In Google Drive click Share → Copy link and paste it; it starts with https://drive.google.com/")
    return links

links = parse_links(DRIVE_LINK)
SENTINEL = f"{IMG_DIR}/.download_complete"
link_key = hashlib.sha256(json.dumps(links or ["kaggle-input"] + (sorted(os.listdir("/kaggle/input"))
                          if os.path.isdir("/kaggle/input") else [])).encode()).hexdigest()
if os.path.exists(SENTINEL) and open(SENTINEL).read().strip() == link_key:
    step("1) Using the images already downloaded in this session")
else:
    shutil.rmtree(IMG_DIR, ignore_errors=True)
    os.makedirs(IMG_DIR)
    if links:
        for i, url in enumerate(links, 1):
            dest = f"{IMG_DIR}/link{i:02d}"
            os.makedirs(dest, exist_ok=True)
            if url.startswith("/"):
                if url.startswith("/content/drive"):
                    mount_drive()
                if os.path.isdir(url):
                    step(f"1) Copying photos from {url} ...")
                    ni, nm = copy_local(url, dest)
                    step(f"   {ni} images and {nm} other files copied")
                elif os.path.isfile(url):
                    shutil.copy2(url, dest)
                    step(f"1) Copied {os.path.basename(url)}")
                else:
                    raise RuntimeError(f"Folder or file not found: {url}")
            elif "/folders/" in url or "folderview" in url:
                step(f"1) Downloading Google Drive folder {i}/{len(links)}...")
                n = download_drive_folder(url, dest)
                step(f"   {n} files downloaded from the folder")
            else:
                step(f"1) Downloading file {i}/{len(links)} from Google Drive...")
                got, err = None, ""
                # Read the file ID from the link ourselves: gdown 6 removed the old "fuzzy" option
                m_id = re.search(r"/d/([A-Za-z0-9_-]{10,})", url) or re.search(r"[?&]id=([A-Za-z0-9_-]{10,})", url)
                for attempt in range(3):
                    try:
                        got = (gdown.download(id=m_id.group(1), output=dest + "/", quiet=True) if m_id
                               else gdown.download(url, output=dest + "/", quiet=True))
                    except Exception as e:
                        err = str(e)[:200]
                    if got and os.path.exists(got):
                        break
                    step(f"   download attempt {attempt + 1} failed, trying again...")
                    time.sleep(20 * (attempt + 1))
                if not got or not os.path.exists(got):
                    raise RuntimeError(
                        "Download failed after 3 tries. Check that the file is shared as 'Anyone with the link'. "
                        "If it is a very large file, Google may be blocking downloads for today ('too many users "
                        "have viewed or downloaded this file'): try again later, or share a FOLDER of smaller "
                        "files instead." + (f"\nGoogle said: {err}" if err else ""))
                step(f"   {os.path.basename(got)} ({os.path.getsize(got) / 1e6:.0f} MB, type: {file_kind(got)})")
    else:
        if not ON_KAGGLE:
            raise RuntimeError("No input. Paste a Google Drive link into DRIVE_LINK at the top of the notebook"
                               + (' or a Drive folder path like "/content/drive/MyDrive/flight1".' if ON_COLAB else "."))
        src_imgs = list_imgs("/kaggle/input", follow=True)
        src_more = find_gcp_files("/kaggle/input", follow=True) + \
            [os.path.join(dp, f) for dp, _, fs in os.walk("/kaggle/input", followlinks=True)
             for f in fs if file_kind(os.path.join(dp, f)) in ("zip", "7z", "rar", "tar")]
        if not src_imgs and not src_more:
            raise RuntimeError("No images found. Paste a Google Drive link into DRIVE_LINK at the top of the notebook, "
                               "or attach a Kaggle dataset of images.")
        step(f"1) Copying {len(src_imgs)} images and {len(src_more)} other files from the attached Kaggle dataset...")
        for p in src_imgs + src_more:
            d = os.path.join(IMG_DIR, os.path.relpath(p, "/kaggle/input"))
            os.makedirs(os.path.dirname(d), exist_ok=True)
            shutil.copy2(p, d)
    expand_archives(IMG_DIR)
    open(SENTINEL, "w").write(link_key)
manifest["input"] = {"links": links} if links else "attached Kaggle dataset"

all_imgs = list_imgs(IMG_DIR)
gcp_files = find_gcp_files(IMG_DIR)
n_files = sum(len([f for f in fs if not f.startswith(".")]) for _, _, fs in os.walk(IMG_DIR))
step(f"1) {len(all_imgs)} images kept ({n_files - len(all_imgs)} other files ignored)"
     + (f" | GCP file(s): {', '.join(os.path.relpath(g, IMG_DIR) for g in gcp_files)}" if gcp_files else ""))
# Tell the user which file types were ignored, and warn about photo formats that are not supported
other_types = Counter()
for dp, dirs, fs in os.walk(IMG_DIR):
    dirs[:] = [d for d in dirs if d.lower() not in SKIP and not d.startswith(".")]
    for f in fs:
        if not f.startswith(".") and not f.lower().endswith(EXTS) and f.lower() not in GCP_NAMES:
            other_types[os.path.splitext(f)[1].lower() or "(no extension)"] += 1
if other_types:
    step("   Ignored file types: " + ", ".join(f"{e} ({n})" for e, n in other_types.most_common(10)))
UNSUPPORTED_PHOTOS = {".png", ".heic", ".heif", ".dng", ".raw", ".cr2", ".cr3", ".nef", ".arw", ".mp4", ".mov"}
bad_types = sorted(e for e in other_types if e in UNSUPPORTED_PHOTOS)
if bad_types:
    step(f"   NOTE: {', '.join(bad_types)} files cannot be used. Only .jpg/.jpeg/.tif/.tiff photos work; "
         "convert other photos to JPG first (videos cannot be used).")
if not all_imgs:
    raise RuntimeError("No usable images found (only .jpg/.jpeg/.tif/.tiff are used)."
                       + (f" Found instead: {', '.join(f'{e} ({n})' for e, n in other_types.most_common(5))}."
                          if other_types else ""))

# ═════════════ 2) Inspect and group the images (pre-flight checks) ═════════════
def read_meta_bytes(p, n=300_000):
    """First and last part of the file: DJI XMP metadata can be at either end."""
    size = os.path.getsize(p)
    with open(p, "rb") as f:
        head = f.read(n)
        tail = b""
        if size > 2 * n:
            f.seek(size - n)
            tail = f.read(n)
        elif size > n:
            tail = f.read()
    return head + tail

def xmp_val(blob, key):
    m = re.search(key.encode() + rb'\s*(?:=\s*"|>)\s*([-+\w.]+)', blob)
    return m.group(1).decode(errors="ignore") if m else None

def to_num(v, cast=float):
    try:
        return cast(float(v))
    except (TypeError, ValueError):
        return None

def inspect_img(p):
    try:
        with Image.open(p) as im:
            nb, size = len(im.getbands()), im.size
            tags = getattr(im, "tag_v2", {}) or {}
            # GeoTIFF map files (orthomosaic, DSM, DTM...) have map-coordinate tags; drone photos don't
            if 33922 in tags or 34735 in tags or 33550 in tags or max(size) > 15000:
                return {"path": p, "kind": "map", "size": size}
            ex = im.getexif()
            cam = f"{ex.get(271, '')} {ex.get(272, '')}".replace("\x00", "").strip()
            try:
                gps = bool(ex.get_ifd(0x8825))
            except Exception:
                gps = False
        meta = read_meta_bytes(p)
        kind = "ms" if nb == 1 else ("rgb" if nb == 3 else "unsupported")
        return {"path": p, "kind": kind, "size": size, "camera": cam or "unknown", "gps": gps,
                "pitch": to_num(xmp_val(meta, "GimbalPitchDegree")),
                "rtk": to_num(xmp_val(meta, "RtkFlag"), int),
                "band": xmp_val(meta, "BandName"), "irradiance": b"Irradiance" in meta}
    except Exception as e:
        return {"path": p, "kind": "bad", "error": repr(e)[:80]}

info = [inspect_img(p) for p in all_imgs]
for k_, msg in [("map", "map/GeoTIFF file(s) that are not drone photos"),
                ("unsupported", "image(s) with an unsupported band layout (e.g. stacked multi-band TIFF)"),
                ("bad", "unreadable file(s)")]:
    lst = [x for x in info if x["kind"] == k_]
    if lst:
        step(f"   Ignored {len(lst)} {msg}, e.g. {os.path.basename(lst[0]['path'])}")

photos = sorted(x["path"] for x in info if x["kind"] in ("rgb", "ms"))
h = hashlib.sha256()
for p in photos:
    h.update(os.path.basename(p).encode())
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
manifest["input_images_sha256"] = h.hexdigest()
step(f"   Input fingerprint (sha256 of {len(photos)} photos): {h.hexdigest()[:16]}...")

groups, job_meta = {}, {}
for kind, label in [("rgb", "RGB"), ("ms", "Multispectral")]:
    items = [x for x in info if x["kind"] == kind]
    if not items:
        continue
    aside = []
    if kind == "rgb":
        sizes = Counter(x["size"] for x in items)
        main = sizes.most_common(1)[0][0]
        if len(sizes) > 1:
            aside = [{"file": os.path.basename(x["path"]), "reason": "different image size"}
                     for x in items if x["size"] != main]
            step(f"   WARNING: RGB images have {len(sizes)} different sizes; using the "
                 f"{sizes[main]} images of {main[0]}x{main[1]}, setting {len(aside)} aside")
        items = [x for x in items if x["size"] == main]
    cams = Counter(x["camera"] for x in items)
    gps_share = sum(x["gps"] for x in items) / len(items)
    step(f"2) {label}: {len(items)} images | camera: {', '.join(f'{c} ({n})' for c, n in cams.most_common(3))} "
         f"| size {items[0]['size'][0]}x{items[0]['size'][1]} | GPS in {gps_share:.0%}")
    pitches = [x["pitch"] for x in items if x.get("pitch") is not None]
    oblique_share = 0.0
    if pitches:
        nadir = sum(pt <= -70 for pt in pitches)
        oblique_share = (len(pitches) - nadir) / len(pitches)
        step(f"   Camera angle: {nadir} nadir (pointing down), {len(pitches) - nadir} oblique (tilted)")
        if oblique_share > 0.2:
            step("   NOTE: many tilted photos → --auto-boundary will be used to limit the reconstruction area "
                 "(saves memory, removes far-away background).")
    if kind == "ms":
        bands = Counter(x["band"] for x in items if x.get("band"))
        if bands:
            step(f"   Bands: {', '.join(f'{b} ({n})' for b, n in bands.most_common())}")
    irr_share = sum(x["irradiance"] for x in items) / len(items)
    rad = RADIOMETRIC if RADIOMETRIC != "auto" else ("camera+sun" if irr_share > 0.8 else "camera")
    if kind == "ms":
        step(f"   Radiometric calibration: {rad} (sunlight-sensor data found in {irr_share:.0%} of images)")
    if gps_share < 0.9:
        step(f"   WARNING: only {gps_share:.0%} of {label} images have GPS. Results may not be georeferenced.")
    if len(items) < 5:
        step(f"   Skipping {label}: at least 5 images are needed.")
        continue
    groups[kind] = items
    job_meta[kind] = {"label": label, "oblique_share": oblique_share, "radiometric": rad, "set_aside": aside,
                      "camera": cams.most_common(1)[0][0], "size": items[0]["size"]}

wanted_jobs = {"auto": ["rgb", "ms"], "rgb": ["rgb"], "multispectral": ["ms"]}[MODE]
jobs = [k for k in wanted_jobs if k in groups]
if not jobs:
    raise RuntimeError(f"No usable images for MODE='{MODE}'. Found: {list(groups) or 'nothing'}")
manifest["images"] = {k: {"count": len(v), "cameras": dict(Counter(x["camera"] for x in v)),
                          "size": list(v[0]["size"])} for k, v in groups.items()}

def estimate_min(kind, items):
    mp = items[0]["size"][0] * items[0]["size"][1] / 1e6
    n = len(items)
    if kind == "rgb":
        per = (0.30 if GPU else 1.3) * max(mp / 20, 0.3)
    else:                    # multispectral: time grows with photo sets (one photo per band), not band images
        per = 0.25 if GPU else 0.8          # measured: 421 Mavic 3M sets x 4 bands, GPU, ODM 104 min
        n /= len({x["band"] for x in items if x.get("band")}) or 4      # 4 bands if names are unknown
    return 1.2 * (12 + per * n)
for k in jobs:
    step(f"   Estimated time for {k.upper()}: about {estimate_min(k, groups[k]) / 60:.1f} h")
if not GPU and sum(len(groups[k]) for k in jobs) > 80:
    step("   NOTE: GPU is off. Processing will be much slower; consider Settings → Accelerator → GPU T4 x2.")

# ═════════════ 3) Set up OpenDroneMap (no Docker needed) ═════════════
TESTED_GPU_DIGEST = "sha256:8d18013af663e2bf7f7a88cbcedb0c87f203a2c4747842ed323f5d90ff665ce7"
TAG, REPO = ("gpu" if GPU else "3.6.2"), "opendronemap/odm"
REF = TESTED_GPU_DIGEST if (GPU and ODM_BUILD == "tested") else TAG
LAY, ROOT = f"/tmp/odm_layers_{TAG}", f"/tmp/odm_root_{TAG}"
CFG, DIG = f"/tmp/odm_config_{TAG}.json", f"/tmp/odm_digest_{TAG}.txt"
REG = f"https://registry-1.docker.io/v2/{REPO}"
ACCEPT = ", ".join(["application/vnd.oci.image.index.v1+json",
                    "application/vnd.docker.distribution.manifest.list.v2+json",
                    "application/vnd.oci.image.manifest.v1+json",
                    "application/vnd.docker.distribution.manifest.v2+json"])
_tok = {"t": None}

def reg_get(path, stream=False):
    """Docker Hub registry request; refreshes the access token and tries again after short network problems."""
    problem = ""
    for attempt in range(7):
        if attempt > 1:                                   # the first repeat is immediate (expired access token)
            time.sleep(min(60, 5 * 2 ** (attempt - 2)))
        try:
            if not _tok["t"]:
                t = requests.get("https://auth.docker.io/token", timeout=60, params={
                    "service": "registry.docker.io", "scope": f"repository:{REPO}:pull"})
                _tok["t"] = t.json()["token"]
            r = requests.get(f"{REG}/{path}", stream=stream, timeout=300,
                             headers={"Authorization": f"Bearer {_tok['t']}", "Accept": ACCEPT})
        except (requests.RequestException, ValueError, KeyError) as e:
            problem = f"{type(e).__name__}: {str(e)[:100]}"
            continue
        if r.status_code == 401:
            _tok["t"] = None
        if r.status_code in (401, 408, 429) or r.status_code >= 500:
            problem = f"HTTP {r.status_code}" + (" (too many downloads from this address)" if r.status_code == 429 else "")
            r.close()
            continue
        r.raise_for_status()                              # e.g. 404: this build does not exist
        return r
    raise RuntimeError(f"Could not download OpenDroneMap from Docker Hub after several tries ({problem}). "
                       "This is a temporary internet problem, not a problem with your photos: run again later.")

def resolve_manifest(ref):
    r = reg_get(f"manifests/{ref}")
    digest, m = r.headers.get("Docker-Content-Digest"), r.json()
    if "manifests" in m:
        digest = next(x["digest"] for x in m["manifests"]
                      if x.get("platform", {}).get("architecture") == "amd64"
                      and x.get("platform", {}).get("os") == "linux")
        m = reg_get(f"manifests/{digest}").json()
    return digest, m

ROOT_REAL = None
def inside_root(path):
    rp = os.path.realpath(path)
    return rp == ROOT_REAL or rp.startswith(ROOT_REAL + os.sep)

def remove_in_root(path):
    parent = os.path.dirname(path)
    if not inside_root(parent):
        return
    t = os.path.join(os.path.realpath(parent), os.path.basename(path))
    if os.path.islink(t) or os.path.isfile(t):
        os.remove(t)
    elif os.path.isdir(t):
        shutil.rmtree(t, ignore_errors=True)

def apply_layer(layer):
    """Apply Docker whiteouts (deleted files, opaque folders) first, then extract the layer."""
    rc, listing = run_cmd(["tar", "-tf", layer])
    for n in listing.splitlines():
        n = n.strip()
        n = n[2:] if n.startswith("./") else n
        if not n or n.startswith("..") or n.startswith("/"):
            continue
        base, d = os.path.basename(n.rstrip("/")), os.path.dirname(n.rstrip("/"))
        if base == ".wh..wh..opq":
            target = os.path.join(ROOT, d)
            if inside_root(target) and os.path.isdir(target):
                for e in os.listdir(target):
                    remove_in_root(os.path.join(target, e))
        elif base.startswith(".wh."):
            remove_in_root(os.path.join(ROOT, d, base[4:]))
    run_cmd(["tar", "-xf", layer, "-C", ROOT, "--no-same-owner", "--exclude=dev/*", "--exclude=.wh.*"])

UNPACKED = f"{ROOT}/.uav_mapper_unpacked"                # written only after every layer is unpacked
if not os.path.exists(UNPACKED):
    step(f"3) Downloading ODM ({'GPU' if GPU else 'CPU'} version, build: {ODM_BUILD})...")
    shutil.rmtree(ROOT, ignore_errors=True)               # never reuse a half-unpacked ODM from a stopped run
    os.makedirs(LAY, exist_ok=True)
    try:
        digest, m = resolve_manifest(REF)
    except requests.HTTPError as e:                       # only if Docker Hub says that this build does not exist
        if REF == TAG or e.response is None or e.response.status_code != 404:
            raise
        step(f"   WARNING: the tested ODM build is no longer available ({str(e)[:80]}); using the current '{TAG}' build")
        digest, m = resolve_manifest(TAG)
    open(DIG, "w").write(str(digest))
    for i, l in enumerate(m["layers"], 1):
        path = f"{LAY}/layer{i:02d}.tar.gz"
        for attempt in range(5):
            hsh = hashlib.sha256()
            try:
                with reg_get(f"blobs/{l['digest']}", stream=True) as rr, open(path, "wb") as f:
                    for chunk in rr.iter_content(8 << 20):
                        f.write(chunk); hsh.update(chunk)
                if "sha256:" + hsh.hexdigest() == l["digest"]:
                    break
                step(f"   layer {i}: checksum mismatch, downloading again...")
            except requests.RequestException as e:        # connection lost in the middle of the file
                step(f"   layer {i}: connection lost ({type(e).__name__}), downloading again...")
                time.sleep(10 * (attempt + 1))
        else:
            raise RuntimeError(f"ODM layer {i} could not be downloaded correctly after 5 tries. "
                               "This is a temporary internet problem: run again later.")
    cfg_bytes = reg_get(f"blobs/{m['config']['digest']}").content
    if "sha256:" + hashlib.sha256(cfg_bytes).hexdigest() != m["config"]["digest"]:
        raise RuntimeError("ODM configuration failed checksum verification.")
    open(CFG, "wb").write(cfg_bytes)
    step(f"   All {len(m['layers'])} layers verified (sha256). Unpacking ODM...")
    os.makedirs(ROOT, exist_ok=True)
    ROOT_REAL = os.path.realpath(ROOT)
    for lay in sorted(glob.glob(f"{LAY}/layer*.tar.gz")):
        apply_layer(lay)
    shutil.rmtree(LAY, ignore_errors=True)
    open(UNPACKED, "w").write(str(digest))
ROOT_REAL = os.path.realpath(ROOT)
ODM_VERSION = open(f"{ROOT}/code/VERSION").read().strip()
ODM_DIGEST = open(DIG).read()
step(f"3) ODM {ODM_VERSION} ({TAG}) | image ID {ODM_DIGEST}"
     + (" (tested build)" if ODM_DIGEST == TESTED_GPU_DIGEST else ""))
manifest["odm"] = {"version": ODM_VERSION, "tag": TAG, "image_id": ODM_DIGEST,
                   "tested_build": ODM_DIGEST == TESTED_GPU_DIGEST if GPU else None}

# System folders, devices, internet access inside ODM's system
for f in ["cpuinfo", "meminfo", "stat", "version", "loadavg", "uptime",
          "filesystems", "mounts", "sys/vm/mmap_min_addr"]:
    os.makedirs(os.path.dirname(f"{ROOT}/proc/{f}"), exist_ok=True)
    sh(f"cat /proc/{f} > {ROOT}/proc/{f}")
os.makedirs(f"{ROOT}/sys/devices/system/cpu", exist_ok=True)
for f in ["online", "possible", "present"]:
    sh(f"cp /sys/devices/system/cpu/{f} {ROOT}/sys/devices/system/cpu/{f}")
for d in ["dev/shm", "tmp", "root", "etc"]:
    os.makedirs(f"{ROOT}/{d}", exist_ok=True)
sh(f"chmod 1777 {ROOT}/dev/shm {ROOT}/tmp")
for name, major, minor in [("null", 1, 3), ("zero", 1, 5), ("random", 1, 8), ("urandom", 1, 9)]:
    if not os.path.exists(f"{ROOT}/dev/{name}"):
        sh(f"mknod -m 666 {ROOT}/dev/{name} c {major} {minor}")
sh(f"cp -L /etc/resolv.conf /etc/hosts {ROOT}/etc/")

# Connect the GPU (only in GPU sessions)
if GPU:
    for f in sh("find /proc/driver/nvidia -type f 2>/dev/null").split():
        os.makedirs(os.path.dirname(f"{ROOT}{f}"), exist_ok=True)
        sh(f"cat {f} > {ROOT}{f}")
    for dev in glob.glob("/dev/nvidia*") + glob.glob("/dev/nvidia-caps/*"):
        if os.path.isdir(dev) or os.path.exists(f"{ROOT}{dev}"):
            continue
        st = os.stat(dev)
        os.makedirs(os.path.dirname(f"{ROOT}{dev}"), exist_ok=True)
        sh(f"mknod -m 666 {ROOT}{dev} c {os.major(st.st_rdev)} {os.minor(st.st_rdev)}")
    LIBDIR = f"{ROOT}/usr/lib/x86_64-linux-gnu"
    for pat in ["libcuda.so*", "libnvidia-*.so*", "libcudadebugger.so*"]:
        for f in glob.glob(f"{LIBDIR}/{pat}"):
            os.remove(f)
    host_lib = next((d for d in ["/usr/local/nvidia/lib64", "/usr/lib64-nvidia"]
                     if glob.glob(f"{d}/libcuda.so*")), None)
    if host_lib is None:                                  # other machines: ask the dynamic linker
        m_ = re.search(r"=>\s*(\S+/libcuda\.so\.1)", sh("ldconfig -p | grep 'libcuda.so.1 ' | grep -v compat"))
        host_lib = os.path.dirname(m_.group(1)) if m_ else None
    if host_lib:
        sh(f"cp -a {host_lib}/. {LIBDIR}/")
    else:
        step("   WARNING: NVIDIA driver libraries not found; ODM will use the CPU.")
    smi = sh("which nvidia-smi")
    if smi:
        sh(f"cp -L {smi} {ROOT}/usr/bin/nvidia-smi")
    sh(f"chroot {ROOT} ldconfig")

# Settings + real /proc access (a small library redirects /proc reads to the real /proc)
env = json.load(open(CFG))["config"].get("Env", [])
env += ["HOME=/root", "USER=root", "TMPDIR=/tmp", "GDAL_CACHEMAX=4096"]
ENVS = " ".join(f"'{e}'" for e in env)
open("/tmp/procfix.c", "w").write(r'''
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <stdarg.h>
#include <stdlib.h>
#include <fcntl.h>
#include <errno.h>
#include <string.h>
#include <dirent.h>
#include <unistd.h>
#include <sys/stat.h>
static int pfd(void) {
    static int fd = -2;
    if (fd == -2) { const char *e = getenv("PROC_FD"); fd = e ? atoi(e) : -1; }
    return (fd >= 0 && fcntl(fd, F_GETFD) != -1) ? fd : -1;
}
static const char *rel(const char *p) {
    if (!p || strncmp(p, "/proc", 5) != 0) return NULL;
    if (p[5] == 0) return ".";
    if (p[5] == '/') return p[6] ? p + 6 : ".";
    return NULL;
}
static int real_openat(int d, const char *p, int f, mode_t m) {
    static int (*r)(int, const char*, int, ...);
    if (!r) r = dlsym(RTLD_NEXT, "openat");
    return r(d, p, f, m);
}
#define GETMODE(f) mode_t m = 0; if ((f) & (O_CREAT | O_TMPFILE)) { va_list a; va_start(a, f); m = va_arg(a, int); va_end(a); }
#define REDIRECT_OPEN(p, f, m) { const char *r_ = rel(p); int d_ = pfd(); if (r_ && d_ >= 0) return real_openat(d_, r_, f, m); }
int open(const char *p, int f, ...) { GETMODE(f) REDIRECT_OPEN(p, f, m)
    static int (*real)(const char*, int, ...); if (!real) real = dlsym(RTLD_NEXT, "open"); return real(p, f, m); }
int open64(const char *p, int f, ...) { GETMODE(f) REDIRECT_OPEN(p, f, m)
    static int (*real)(const char*, int, ...); if (!real) real = dlsym(RTLD_NEXT, "open64"); return real(p, f, m); }
int openat(int d, const char *p, int f, ...) { GETMODE(f) REDIRECT_OPEN(p, f, m) return real_openat(d, p, f, m); }
int openat64(int d, const char *p, int f, ...) { GETMODE(f) REDIRECT_OPEN(p, f, m) return real_openat(d, p, f, m); }
int __open_2(const char *p, int f) { return open(p, f); }
int __open64_2(const char *p, int f) { return open(p, f); }
static FILE *proc_fopen(const char *r, const char *md, int d) {
    int fl = (md[0] == 'r') ? O_RDONLY : (md[0] == 'a' ? O_WRONLY | O_APPEND : O_WRONLY);
    if (strchr(md, '+')) fl = (fl & ~(O_WRONLY | O_RDONLY)) | O_RDWR;
    int x = real_openat(d, r, fl | O_CLOEXEC, 0);
    if (x < 0) return NULL;
    FILE *f = fdopen(x, md); if (!f) close(x); return f;
}
FILE *fopen(const char *p, const char *md) { const char *r = rel(p); int d = pfd();
    if (r && d >= 0) return proc_fopen(r, md, d);
    static FILE *(*real)(const char*, const char*); if (!real) real = dlsym(RTLD_NEXT, "fopen"); return real(p, md); }
FILE *fopen64(const char *p, const char *md) { const char *r = rel(p); int d = pfd();
    if (r && d >= 0) return proc_fopen(r, md, d);
    static FILE *(*real)(const char*, const char*); if (!real) real = dlsym(RTLD_NEXT, "fopen64"); return real(p, md); }
DIR *opendir(const char *p) { const char *r = rel(p); int d = pfd();
    if (r && d >= 0) { int x = real_openat(d, r, O_RDONLY | O_DIRECTORY | O_CLOEXEC, 0); return x < 0 ? NULL : fdopendir(x); }
    static DIR *(*real)(const char*); if (!real) real = dlsym(RTLD_NEXT, "opendir"); return real(p); }
ssize_t readlink(const char *p, char *b, size_t s) { const char *r = rel(p); int d = pfd(); ssize_t n;
    if (r && d >= 0) {
        n = readlinkat(d, r, b, s);
        const char *pre = getenv("CHROOT_PREFIX");
        if (n > 0 && pre) { size_t L = strlen(pre);
            if ((size_t)n > L && strncmp(b, pre, L) == 0) { memmove(b, b + L, n - L); n -= L; } }
        return n; }
    static ssize_t (*real)(const char*, char*, size_t); if (!real) real = dlsym(RTLD_NEXT, "readlink"); return real(p, b, s); }
int access(const char *p, int md) { const char *r = rel(p); int d = pfd();
    if (r && d >= 0) return faccessat(d, r, md, 0);
    static int (*real)(const char*, int); if (!real) real = dlsym(RTLD_NEXT, "access"); return real(p, md); }
int stat(const char *p, struct stat *s) { const char *r = rel(p); int d = pfd();
    if (r && d >= 0) return fstatat(d, r, s, 0);
    static int (*real)(const char*, struct stat*); if (!real) real = dlsym(RTLD_NEXT, "stat"); return real(p, s); }
int lstat(const char *p, struct stat *s) { const char *r = rel(p); int d = pfd();
    if (r && d >= 0) return fstatat(d, r, s, AT_SYMLINK_NOFOLLOW);
    static int (*real)(const char*, struct stat*); if (!real) real = dlsym(RTLD_NEXT, "lstat"); return real(p, s); }
''')
rc, build = run_cmd(["gcc", "-shared", "-fPIC", "-O2", "-o", f"{ROOT}/tmp/procfix.so", "/tmp/procfix.c", "-ldl"])
if rc != 0:
    raise RuntimeError("procfix build failed:\n" + build)
sites = glob.glob(f"{ROOT}/code/venv/lib/python3*/site-packages")
if not sites:
    raise RuntimeError('This ODM build has an unexpected layout (no Python packages folder). Use ODM_BUILD = "tested".')
site = sites[0]
open(f"{site}/keep_proc_fd.py", "w").write('''
import os, subprocess
_orig = subprocess.Popen.__init__
def _init(self, *a, **k):
    fd = int(os.environ.get("PROC_FD", "-1"))
    if fd >= 0:
        try:
            os.fstat(fd)
            k["pass_fds"] = tuple(set(k.get("pass_fds", ())) | {fd})
        except OSError:
            pass
    _orig(self, *a, **k)
subprocess.Popen.__init__ = _init
''')
open(f"{site}/zz_keep_proc_fd.pth", "w").write("import keep_proc_fd\n")
open("/tmp/odm_run.sh", "w").write(f'''#!/bin/bash
exec 99</proc
exec chroot {ROOT} /usr/bin/env -i {ENVS} PROC_FD=99 CHROOT_PREFIX={ROOT} \\
     LD_PRELOAD=/tmp/procfix.so /bin/bash -c "$1"
''')
os.chmod("/tmp/odm_run.sh", 0o755)

# Fix: exifread crash on newer DJI metadata (empty MakerNote field)
exif_files = glob.glob(f"{site}/exifread/core/exif_header.py")
if exif_files:
    txt = open(exif_files[0]).read()
    open(exif_files[0], "w").write(txt.replace("printable = str(values[0])",
                                               "printable = str(values[0]) if len(values) else ''"))
else:
    step("   NOTE: exifread file not found (newer ODM?); DJI metadata patch skipped.")

# Self-tests
open(f"{ROOT}/tmp/subtest.py", "w").write('''
import subprocess
r = subprocess.run(["head", "-1", "/proc/self/maps"], capture_output=True, text=True)
print("real_proc_ok", bool(r.stdout.strip()))
''')
tests = {"odm_starts": "usage" in sh("/tmp/odm_run.sh 'cd /code && python3 run.py --help 2>&1 | head -2'"),
         "real_proc": "True" in sh("/tmp/odm_run.sh 'python3 /tmp/subtest.py 2>&1 | tail -1'")}
if GPU:
    first = groups[jobs[0]][0]["size"]
    open(f"{ROOT}/tmp/cuinit.py", "w").write('''
import ctypes
lib = ctypes.CDLL("libcuda.so.1"); n = ctypes.c_int()
rc = lib.cuInit(0); lib.cuDeviceGetCount(ctypes.byref(n))
print("cuda", rc, n.value)
''')
    open(f"{ROOT}/tmp/gputest.py", "w").write(f'''
import sys; sys.path.insert(0, "/code")
from opendm import gpu
print("popsift", gpu.has_popsift_and_can_handle_texsize({first[0]}, {first[1]}))
''')
    tests["cuda"] = "cuda 0" in sh("/tmp/odm_run.sh 'python3 /tmp/cuinit.py 2>&1 | tail -1'")
    tests["gpu_features"] = "popsift True" in sh("/tmp/odm_run.sh 'cd /code && python3 /tmp/gputest.py 2>&1 | tail -1'")
step("3) Self-tests: " + " | ".join(f"{k}: {'OK' if v else 'FAILED'}" for k, v in tests.items()))
manifest["self_tests"] = tests
save_manifest()
if not tests["odm_starts"]:
    raise RuntimeError("ODM could not start. Send this log.")
if GPU and not all(tests.values()):
    step("   WARNING: GPU not fully usable; ODM will use the CPU for some steps (slower).")

# ═════════════ Helpers for outputs and verification ═════════════
from rasterio.enums import Resampling
from rasterio.windows import Window
from pyproj import Transformer
from scipy.ndimage import map_coordinates
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource, Normalize
from matplotlib.cm import ScalarMappable

MAX_JPG_PIXELS = 250_000_000 if RAM_GB >= 24 else 120_000_000   # keeps the full-size JPG within RAM

def iter_windows(W, H, size=1024):
    for r0 in range(0, H, size):
        for c0 in range(0, W, size):
            yield Window(c0, r0, min(size, W - c0), min(size, H - r0))

def norm_name(d):
    return re.sub(r"[^a-z0-9]", "", str(d or "").lower())

def band_role(name):
    d = norm_name(name)
    if not d:
        return None
    if "rededge" in d or d in ("re", "redge"):
        return "re"
    if "nir" in d or "nearinfrared" in d or "infrared" in d:
        return "nir"
    if d.startswith("red") or d == "r":
        return "red"
    if d.startswith("green") or d == "g":
        return "green"
    if d.startswith("blue") or d == "b":
        return "blue"
    if "alpha" in d:
        return "alpha"
    return None

def ortho_bands(path):
    """Data bands (no alpha) and their roles (nir, red, re, green, blue) from names and band tags."""
    with rasterio.open(path) as s:
        roles, data = {}, []
        for i in range(1, s.count + 1):
            names = [s.descriptions[i - 1] or ""] + [str(v) for v in s.tags(i).values()]
            role = next((r for r in map(band_role, names) if r), None)
            if s.colorinterp[i - 1].name == "alpha" or role == "alpha":
                continue
            data.append(i)
            if role and role not in roles:
                roles[role] = i
        return data, roles, s.dtypes[0]

def valid_mask(s, **kw):
    """True inside the map. GDAL uses an alpha band only in 8/16-bit gray+alpha or RGBA images, so for ODM's
    multispectral orthophoto (4 float32 bands + float32 alpha) it calls every pixel valid: read the alpha band here."""
    a = next((i for i in range(1, s.count + 1) if s.colorinterp[i - 1].name == "alpha"
              or band_role(s.descriptions[i - 1]) == "alpha"), None)
    if a is None or (s.count in (2, 4) and s.dtypes[a - 1] in ("uint8", "uint16")):
        return s.dataset_mask(**kw) > 0                  # GDAL handles this case (e.g. RGB orthophoto)
    return s.read(a, resampling=Resampling.nearest, **kw) > 0

def read_preview(path, bands, resampling=Resampling.average):
    with rasterio.open(path) as s:
        sc = min(1.0, PREVIEW_PX / max(s.width, s.height))
        h, w = max(1, round(s.height * sc)), max(1, round(s.width * sc))
        a = s.read(bands, out_shape=(len(bands), h, w), resampling=resampling).astype("float32")
        mk = valid_mask(s, out_shape=(h, w))
        return a, mk, s.res[0] / sc

def stretch_params(a, mk, dtype):
    if dtype == "uint8":
        return [(0.0, 255.0)] * a.shape[0]
    return [tuple(np.percentile(b[mk], [2, 98])) if mk.any() else (0.0, 1.0) for b in a]

def to_uint8(band, lo, hi):
    return np.clip((band.astype("float32") - lo) / max(hi - lo, 1e-9) * 255, 0, 255).astype("uint8")

def save_world_file(stem, T, crs):
    with open(f"{stem}.jgw", "w") as f:
        f.write("\n".join(f"{v:.10f}" for v in
                          [T.a, T.d, T.b, T.e, T.c + T.a / 2 + T.b / 2, T.f + T.d / 2 + T.e / 2]))
    open(f"{stem}.prj", "w").write(crs.to_wkt())

def full_res_jpg(path, bands, params, stem):
    with rasterio.open(path) as s:
        sc = min(1.0, 65000 / max(s.width, s.height), (MAX_JPG_PIXELS / (s.width * s.height)) ** 0.5)
        h, w = max(1, int(s.height * sc)), max(1, int(s.width * sc))
        img = np.empty((h, w, 3), "uint8")
        for j, b in enumerate(bands):
            band = s.read(b, out_shape=(h, w), resampling=Resampling.average)
            img[..., j] = band if s.dtypes[b - 1] == "uint8" else to_uint8(band, *params[j])
            del band
        img[~valid_mask(s, out_shape=(h, w))] = 255
        fx, fy, t = s.width / w, s.height / h, s.transform       # pixel size of the smaller JPG
        T = rasterio.Affine(t.a * fx, t.b * fy, t.c, t.d * fx, t.e * fy, t.f)
        crs = s.crs
    Image.fromarray(img).save(f"{stem}.jpg", quality=90)
    if crs is not None:
        save_world_file(stem, T, crs)
    return w, h, sc

def save_fig(fig, stem):
    fig.savefig(f"{stem}.png", dpi=200, bbox_inches="tight")
    fig.savefig(f"{stem}.jpg", dpi=200, bbox_inches="tight", pil_kwargs={"quality": 92})
    plt.close(fig)

def dem_preview(path, title, stem):
    a, mk, res_m = read_preview(path, [1], Resampling.nearest)
    z = a[0]
    with rasterio.open(path) as s:
        nod = s.nodata
    valid = mk & np.isfinite(z)
    if nod is not None:
        valid &= (z != nod)
    if not valid.any():
        return None, None
    lo, hi = np.percentile(z[valid], [2, 98])
    if hi <= lo:
        hi = lo + 1e-3
    shaded = LightSource(azdeg=315, altdeg=45).shade(
        np.where(valid, z, lo), cmap=plt.cm.terrain, vert_exag=1, dx=res_m, dy=res_m,
        blend_mode="overlay", vmin=lo, vmax=hi)
    shaded[~valid] = [1, 1, 1, 1]
    fig, ax = plt.subplots(figsize=(10, 10 * z.shape[0] / z.shape[1] + 0.8))
    ax.imshow(shaded); ax.set_axis_off(); ax.set_title(title, fontsize=11)
    fig.colorbar(ScalarMappable(norm=Normalize(lo, hi), cmap=plt.cm.terrain),
                 ax=ax, fraction=0.035, pad=0.02, label="Elevation (m), 2–98% range")
    save_fig(fig, stem)
    zs = z[valid]
    stats = {k: round(float(v), 2) for k, v in zip(
        ["min", "p1", "median", "p99", "max"], [zs.min(), *np.percentile(zs, [1, 50, 99]), zs.max()])}
    stats["valid_fraction"] = round(float(valid.mean()), 3)
    return shaded, stats

_LERC = {}
def lerc_ok():
    """True if this GDAL can write LERC-compressed GeoTIFFs (index files about 3x smaller)."""
    if "ok" not in _LERC:
        try:
            with rasterio.open("/tmp/lerc_test.tif", "w", driver="GTiff", width=16, height=16, count=1,
                               dtype="float32", compress="LERC_DEFLATE", MAX_Z_ERROR=0.001,
                               transform=rasterio.transform.from_origin(0, 16, 1, 1)) as d:
                d.write(np.zeros((1, 16, 16), "float32"))
            with rasterio.open("/tmp/lerc_test.tif") as s:
                _LERC["ok"] = s.tags(ns="IMAGE_STRUCTURE").get("COMPRESSION", "").upper().startswith("LERC")
        except Exception:
            _LERC["ok"] = False
    return _LERC["ok"]

def write_index(ortho, dst, num_den, bands, min_den, title, stem, vrange, digits=None):
    """Index GeoTIFF; pixels with a too-small denominator become nodata. Preview uses a FIXED scale.
    digits: keep values to this precision (3 = within 0.0005). Stored with LERC compression, which keeps
    normal float values and makes the file about 3x smaller; without LERC the values are rounded instead."""
    lerc = digits is not None and lerc_ok()
    with rasterio.open(ortho) as s:
        prof = s.profile.copy()
        for k in ["photometric", "alpha", "blockxsize", "blockysize", "interleave", "compress", "predictor"]:
            prof.pop(k, None)
        prof.update(count=1, dtype="float32", nodata=-9999.0, tiled=True, blockxsize=512, blockysize=512,
                    BIGTIFF="IF_SAFER", **({"compress": "LERC_DEFLATE", "MAX_Z_ERROR": 0.5 * 10 ** -digits} if lerc
                                           else {"compress": "deflate", "predictor": 3}))
        with rasterio.open(dst, "w", **prof) as d:
            for w in iter_windows(s.width, s.height):
                arr = {k: s.read(i, window=w).astype("float32") for k, i in bands.items()}
                ok = valid_mask(s, window=w)
                num, den = num_den(arr)
                good = ok & np.isfinite(num) & np.isfinite(den) & (den > min_den)
                v = np.full(num.shape, -9999.0, "float32")
                v[good] = np.clip(num[good] / den[good], -1, 1)
                if digits is not None and not lerc:
                    v[good] = np.round(v[good], digits)
                d.write(v, 1, window=w)
            d.update_tags(INDEX=title, **({"PRECISION": f"{digits} decimals (max error {0.5 * 10 ** -digits:g}"
                                                        + (", LERC compression)" if lerc else ", rounded)")}
                                          if digits else {}))
    a, mk, _ = read_preview(dst, [1], Resampling.nearest)
    v = a[0]; valid = mk & (v > -9998)
    if not valid.any():
        return None
    lo, hi = vrange
    rgba = plt.cm.RdYlGn(Normalize(lo, hi, clip=True)(v)); rgba[~valid] = [1, 1, 1, 1]
    fig, ax = plt.subplots(figsize=(10, 10 * v.shape[0] / v.shape[1] + 0.8))
    ax.imshow(rgba); ax.set_axis_off(); ax.set_title(title, fontsize=11)
    fig.colorbar(ScalarMappable(norm=Normalize(lo, hi), cmap=plt.cm.RdYlGn),
                 ax=ax, fraction=0.035, pad=0.02, label=f"Index value (fixed scale {lo} to {hi})")
    save_fig(fig, stem)
    return rgba

def geoid_grid(path, n=17):
    """Geoid undulation N on an n x n grid over the raster (EGM2008, fallback EGM96)."""
    # pyproj's built-in certificate path does not exist on Ubuntu (Kaggle, Colab): give it one that does
    import certifi
    ca = next((c for c in [os.environ.get("SSL_CERT_FILE"), os.environ.get("REQUESTS_CA_BUNDLE"),
                           os.environ.get("CURL_CA_BUNDLE"), certifi.where(),
                           "/etc/ssl/certs/ca-certificates.crt"] if c and os.path.isfile(c)), None)
    if ca:
        pyproj.network.set_ca_bundle_path(ca)
    pyproj.network.set_network_enabled(True)
    with rasterio.open(path) as s:
        bb, crs = s.bounds, s.crs
    if crs is None:
        return None, None, None
    X, Y = np.meshgrid(np.linspace(bb.left, bb.right, n), np.linspace(bb.top, bb.bottom, n))
    lon, lat = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(X, Y)
    for gname, code_ in [("EGM2008", 3855), ("EGM96", 5773)]:
        try:
            t = Transformer.from_crs("EPSG:4979", f"EPSG:4326+{code_}", always_xy=True, only_best=True)
            _, _, H0 = t.transform(lon, lat, np.zeros_like(lon), errcheck=True)
            H0 = np.asarray(H0, dtype="float64")
            if np.all(np.isfinite(H0)) and np.abs(H0).max() < 150:
                desc = t.description if "unavailable" not in t.description else f"WGS 84 to {gname} height"
                return -H0, gname, f"EPSG:4979 -> EPSG:4326+{code_} ({desc}, PROJ {pyproj.proj_version_str} network grid)"
        except Exception as e:
            step(f"   {gname} not available: {str(e)[:80]}")
    return None, None, None

def apply_geoid(src_path, dst_path, Ngrid, gname, definition):
    n = Ngrid.shape[0]
    with rasterio.open(src_path) as s:
        prof = s.profile.copy()
        for k in ["blockxsize", "blockysize", "interleave"]:
            prof.pop(k, None)
        prof.update(compress="deflate", predictor=3, tiled=True, blockxsize=512, blockysize=512, BIGTIFF="IF_SAFER")
        nod, W, H = s.nodata, s.width, s.height
        with rasterio.open(dst_path, "w", **prof) as d:
            for w in iter_windows(W, H):
                a = s.read(1, window=w)
                rows = (np.arange(w.row_off, w.row_off + w.height) + 0.5) / H * (n - 1)
                cols = (np.arange(w.col_off, w.col_off + w.width) + 0.5) / W * (n - 1)
                GY, GX = np.meshgrid(rows, cols, indexing="ij")
                Nb = map_coordinates(Ngrid, [GY, GX], order=1, mode="nearest")
                ok = np.isfinite(a) if nod is None else (a != nod)
                d.write(np.where(ok, a - Nb, a).astype(a.dtype), 1, window=w)
            d.update_tags(VERTICAL_DATUM=f"{gname} orthometric height (height above mean sea level)",
                          SOURCE="WGS84 ellipsoidal height minus geoid undulation N (bilinear on a 17x17 grid)",
                          GEOID_N_MIN_M=f"{Ngrid.min():.3f}", GEOID_N_MAX_M=f"{Ngrid.max():.3f}",
                          TRANSFORMATION=definition[:500])

def stats_get(d, *paths):
    for p in paths:
        cur = d
        for k in p:
            cur = cur.get(k) if isinstance(cur, dict) else None
        if cur is not None:
            return cur
    return None

DRIVE_OUT = {}                    # the Drive folder of this run, chosen at the first copy
def save_to_drive():
    """Colab: copy the results folder to MyDrive/UAV_Mapper (Colab deletes /content on disconnect)."""
    if not (ON_COLAB and SAVE_TO_DRIVE and os.path.isdir("/content/drive/MyDrive")):
        return False
    def copy_if_changed(src, dst, *, follow_symlinks=True):      # files already in Drive are not copied again
        try:
            if os.path.getsize(src) == os.path.getsize(dst) and os.path.getmtime(src) <= os.path.getmtime(dst):
                return dst
        except OSError:
            pass
        return shutil.copy2(src, dst)
    try:
        if "path" not in DRIVE_OUT:                       # never overwrite the maps of an earlier survey
            DRIVE_OUT["path"] = free_folder(f"/content/drive/MyDrive/UAV_Mapper/{PROJECT_NAME}")
            step(f"   Google Drive folder for this run: MyDrive/UAV_Mapper/{os.path.basename(DRIVE_OUT['path'])}")
        shutil.copytree(WORK, DRIVE_OUT["path"], dirs_exist_ok=True, copy_function=copy_if_changed)
        return True
    except Exception as e:
        step(f"   Could not copy results to Google Drive: {str(e)[:100]}")
        return False

def working_gb():
    root = OUT_ROOT if ON_KAGGLE else WORK                # Kaggle's 20 GB limit counts everything in /kaggle/working
    return sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(root) for f in fs
               if os.path.exists(os.path.join(dp, f))) / 1e9

# ═════════════ Post-processing + verification for one job ═════════════
def postprocess(kind, OUT, items, run):
    job = job_meta[kind]
    label = job["label"]
    summary = {}

    # a) RTK status and height reference
    flags = Counter(x.get("rtk") for x in items)
    NAMES = {50: "RTK fixed", 34: "RTK float", 16: "single GPS", 0: "no RTK (flag 0)", None: "no RTK tag"}
    rtk_txt = ", ".join(f"{NAMES.get(k, k)} = {v}" for k, v in flags.most_common())
    n_all = sum(flags.values())
    rtk_share = (flags.get(50, 0) + flags.get(34, 0)) / max(1, n_all)
    float_share = flags.get(34, 0) / max(1, n_all)
    step(f"   RTK status: {rtk_txt}")
    href = HEIGHT_REF if HEIGHT_REF != "auto" else (
        "gcp" if run["gcp"] else ("ellipsoid" if rtk_share > 0.5 else "as_recorded"))
    if href == "gcp":                                     # ODM fits the model to the GCPs: no geoid correction on top
        step("   Heights follow your GCP file, so no sea-level correction is applied. "
             'If your GCP heights are ellipsoidal (GNSS heights), set HEIGHT_REF = "ellipsoid".')
    summary.update(rtk_status=rtk_txt, height_reference=href)

    # b) Sea-level DSM/DTM if heights are ellipsoidal (geoid grid over the whole site)
    dems = {d: f"{OUT}/{d}.tif" for d in ["dsm", "dtm"] if os.path.exists(f"{OUT}/{d}.tif")}
    geoid, Nrange = None, None
    if href == "ellipsoid" and dems:
        Ngrid, geoid, definition = geoid_grid(next(iter(dems.values())))
        if Ngrid is not None:
            Nrange = (float(Ngrid.min()), float(Ngrid.max()))
            step(f"   Geoid ({geoid}) N = {Nrange[0]:.2f} to {Nrange[1]:.2f} m → creating sea-level DSM/DTM")
            for dem, path in list(dems.items()):
                dst = f"{OUT}/{dem}_msl_{geoid.lower()}.tif"
                apply_geoid(path, dst, Ngrid, geoid, definition)
                dems[dem] = dst
        else:
            step("   Geoid model not available; DSM/DTM stay as WGS84 ellipsoidal heights.")
    summary.update(geoid_model=geoid, geoid_N_range_m=Nrange)
    if geoid:
        height_label = f"height above mean sea level ({geoid})"
    elif href == "ellipsoid":
        height_label = "WGS84 ellipsoidal height"
    elif href == "msl":
        height_label = "height above sea level (as stated by user)"
    elif href == "gcp":
        height_label = "height in the height system of the GCP file"
    else:
        height_label = "height as recorded by the drone (vertical datum not verified)"
    summary["height_label"] = height_label

    # c) Orthomosaic: full-resolution JPG + previews
    ortho = f"{OUT}/odm_orthophoto.tif"
    ortho_rgb, index_img = None, None
    if os.path.exists(ortho):
        data, roles, dtype = ortho_bands(ortho)
        if kind == "ms" and all(r in roles for r in ("nir", "red", "green")):
            disp, disp_name = [roles["nir"], roles["red"], roles["green"]], "false color (NIR-Red-Green)"
        elif kind == "ms":
            disp, disp_name = (data + data + data)[:3], "bands 1-3"
        else:
            disp, disp_name = (data + data + data)[:3], "true color"
        a, mk, _ = read_preview(ortho, disp)
        params = stretch_params(a, mk, dtype)
        ortho_rgb = np.stack([to_uint8(a[i], *params[i]) for i in range(3)], -1)
        ortho_rgb[~mk] = 255
        Image.fromarray(np.dstack([ortho_rgb, (mk * 255).astype("uint8")])).save(f"{OUT}/orthophoto_preview.png")
        Image.fromarray(ortho_rgb).save(f"{OUT}/orthophoto_preview.jpg", quality=92)
        if working_gb() < 16:
            w_, h_, sc_ = full_res_jpg(ortho, disp, params, f"{OUT}/orthophoto_full")
            note = "" if sc_ >= 0.999 else f" (reduced to {sc_:.0%} to fit memory; use the GeoTIFF for full detail)"
            step(f"   ✓ orthophoto_full.jpg ({w_}x{h_}, {disp_name}){note} + previews")
        else:
            step("   Output space nearly full: full-resolution JPG skipped (the GeoTIFF has full detail).")

        # d) Vegetation indices (fixed colour scales; unstable pixels masked)
        min_den = 1e-4 if dtype.startswith("float") else 1.0
        idx_defs = []
        if kind == "ms":
            if "nir" in roles and "red" in roles:
                idx_defs.append(("ndvi", "NDVI", lambda b: (b["nir"] - b["red"], b["nir"] + b["red"]),
                                 {"nir": roles["nir"], "red": roles["red"]}, min_den, (-0.2, 0.9)))
            if "nir" in roles and "re" in roles:
                idx_defs.append(("ndre", "NDRE", lambda b: (b["nir"] - b["re"], b["nir"] + b["re"]),
                                 {"nir": roles["nir"], "re": roles["re"]}, min_den, (-0.1, 0.6)))
            if "nir" in roles and "green" in roles:
                idx_defs.append(("gndvi", "GNDVI", lambda b: (b["nir"] - b["g"], b["nir"] + b["g"]),
                                 {"nir": roles["nir"], "g": roles["green"]}, min_den, (-0.2, 0.9)))
            if not idx_defs:
                step(f"   Band roles found: {roles or 'none'}; NIR/Red not identified, so indices were skipped.")
        elif len(data) >= 3:
            idx_defs.append(("vari", "VARI (visible-band greenness proxy, uncalibrated)",
                             lambda b: (b["g"] - b["r"], b["g"] + b["r"] - b["b"]),
                             {"r": data[0], "g": data[1], "b": data[2]},
                             10.0 if dtype == "uint8" else 0.02, (-0.5, 0.5)))
        for stem, title, fn, bmap, md_, vr in idx_defs:
            img_ = write_index(ortho, f"{OUT}/{stem}.tif", fn, bmap, md_, title, f"{OUT}/{stem}_preview", vr,
                               digits=3)   # within 0.0005: far below sensor noise, files about 3x smaller
            if index_img is None and img_ is not None:
                index_img = (title.split(" (")[0], img_)
            step(f"   ✓ {stem}.tif + preview")

    # e) DSM/DTM previews
    dem_imgs, dem_stats = {}, {}
    for dem, path in dems.items():
        img_, st_ = dem_preview(path, f"{dem.upper()} – {height_label}", f"{OUT}/{dem}_preview")
        if img_ is not None:
            dem_imgs[dem], dem_stats[dem] = img_, st_
            step(f"   ✓ {dem}_preview  (median {st_['median']} m, range {st_['min']} to {st_['max']} m)")

    # f) QA checks (internal quality indicators, not an independent accuracy assessment)
    stats = {}
    for fn_ in ["stats_opensfm.json", "stats.json"]:          # ODM report statistics take priority
        if os.path.exists(f"{OUT}/{fn_}"):
            try:
                stats.update(json.load(open(f"{OUT}/{fn_}")))
            except Exception:
                pass
    shots = stats_get(stats, ["reconstruction_statistics", "reconstructed_shots_count"])
    total = stats_get(stats, ["reconstruction_statistics", "initial_shots_count"]) or run["n_used"]
    reproj = stats_get(stats, ["reconstruction_statistics", "reprojection_error_pixels"])
    comps = stats_get(stats, ["reconstruction_statistics", "components"])
    gps_err = stats_get(stats, ["gps_errors", "average_error"])
    ce90 = stats_get(stats, ["gps_errors", "ce90"])
    le90 = stats_get(stats, ["gps_errors", "le90"])
    gsd = stats_get(stats, ["odm_processing_statistics", "average_gsd"])
    HINT = "try EXTRA_ODM = \"--min-num-features 20000 --matcher-neighbors 16\""
    checks = []
    def add(name, status, detail):
        checks.append({"check": name, "status": status, "detail": detail})
    def missing(name):
        add(name, "WARN", "metric not found in ODM statistics")
    add("ODM finished", "PASS" if run["code"] == 0 else "FAIL",
        "stopped at the time limit" if run["timed_out"] else f"exit code {run['code']}")
    for f_ in ["odm_orthophoto.tif", "dsm.tif", "dtm.tif"]:
        ok_ = os.path.exists(f"{OUT}/{f_}")
        add(f"Output {f_}", "PASS" if ok_ else "FAIL", "present" if ok_ else "missing")
    if shots is not None and total:
        pct = 100 * shots / total
        add("Images aligned", "PASS" if pct >= 95 else ("WARN" if pct >= 80 else "FAIL"),
            f"{shots} of {total} ({pct:.1f}%)" + ("" if pct >= 95 else
                f"; unused photos often show water or uniform crops, or have little overlap ({HINT})"))
    else:
        missing("Images aligned")
    parts = run.get("recon_parts") or []
    if len(parts) > 1 and (comps is None or comps < len(parts)):
        comps = len(parts)                       # the ODM log showed more separate parts than stats.json
    if comps is not None:
        add("Single connected model", "PASS" if comps == 1 else "WARN",
            f"{comps} component(s)" + (f" (images per part: {', '.join(map(str, parts))})" if len(parts) > 1 else "")
            + ("" if comps == 1 else "; with a GCP file the drone's GPS is not used, so a part without control points can have a "
               "WRONG position and size: process each flight separately" if run["gcp"] else
               f"; small parts are placed only by GPS and may be less accurate ({HINT})"))
    else:
        missing("Single connected model")
    if reproj is not None:
        add("Reprojection error", "PASS" if reproj <= 1 else ("WARN" if reproj <= 2 else "FAIL"),
            f"{reproj:.2f} px (internal indicator; ≤ 1 px is good)")
    else:
        missing("Reprojection error")
    if gps_err is not None:
        extra = f", CE90 {ce90:.2f} m / LE90 {le90:.2f} m" if ce90 is not None and le90 is not None else ""
        add("Camera GNSS residuals", "INFO",
            f"{gps_err:.2f} m average{extra}: consistency with the drone's own GPS, "
            f"NOT independent positional accuracy ({rtk_txt})")
    else:
        missing("Camera GNSS residuals")
    if gsd is not None:
        add("Ground sampling distance", "INFO", f"{gsd:.2f} cm/px")
    add("Ground control", "INFO", f"GCP file used: {run['gcp']}" if run["gcp"] else
        "no GCPs: absolute accuracy is limited to the drone's GNSS; use independent check points to report it")
    if job["oblique_share"] > 0.2:
        add("Camera angles", "WARN", f"{job['oblique_share']:.0%} of photos are tilted; --auto-boundary was used")
    if float_share > 0.2:
        add("RTK fix quality", "WARN", f"{float_share:.0%} of photos are RTK float (lower accuracy than fixed)")
    add("Memory recovery", "PASS" if run["retries"] == 0 else "WARN",
        "not needed" if run["retries"] == 0 else f"{run['retries']} retry(ies); final options: {run['opts']}")
    if run["set_aside"]:
        add("Images set aside", "INFO", f"{len(run['set_aside'])} (listed in run_info.json)")
    if kind == "ms":
        add("Radiometric calibration", "PASS" if "camera+sun" in run["opts"] else "WARN",
            run["radiometric_used"] + ("" if "camera+sun" in run["opts"] else
                                       ": no sunlight-sensor correction; indices are relative, not reflectance"))
    for dem, st_ in dem_stats.items():
        holes, spikes = st_["p1"] - st_["min"], st_["max"] - st_["p99"]
        add(f"{dem.upper()} outliers", "PASS" if holes <= 10 and spikes <= 10 else "WARN",
            f"lowest point {holes:.1f} m below the 1st percentile, highest {spikes:.1f} m above the 99th"
            + ("; often water, edges or sky: mask them" if holes > 10 or spikes > 10 else ""))
    low = [d_ for d_, st_ in dem_stats.items() if st_["median"] < -5]
    if low and href == "gcp":
        add("Height reference", "WARN",
            f"{low[0].upper()} median height is {dem_stats[low[0]]['median']} m, below sea level: your GCP heights may be "
            'ellipsoidal (GNSS heights). If so, set HEIGHT_REF = "ellipsoid" to get sea-level heights')
    elif low and not geoid and href != "ellipsoid":
        add("Height reference", "WARN",
            f"{low[0].upper()} median height is {dem_stats[low[0]]['median']} m, below sea level: the drone's recorded "
            "altitude is not the true elevation here. Height differences inside the map (buildings, trees) are fine; "
            "use GCPs or RTK for real elevations")
    overall = "FAIL" if any(c["status"] == "FAIL" for c in checks) else (
        "PASS WITH WARNINGS" if any(c["status"] == "WARN" for c in checks) else "PASS")
    summary.update(qa_overall=overall, qa_checks=checks, dem_stats=dem_stats,
                   metrics={"aligned": shots, "total": total, "reprojection_px": reproj, "components": comps,
                            "gnss_residual_m": gps_err, "ce90_m": ce90, "le90_m": le90, "gsd_cm": gsd})
    with open(f"{OUT}/qa_report.md", "w") as f:
        f.write(f"# QA report – {PROJECT_NAME} ({label})\n\n**Overall: {overall}**\n\n"
                "These are internal processing quality indicators. They are not an independent accuracy "
                "assessment; positional accuracy must be reported with independent check points.\n\n"
                "| Check | Status | Detail |\n|---|---|---|\n")
        for c in checks:
            f.write(f"| {c['check']} | {c['status']} | {c['detail']} |\n")
    step(f"   QA ({label}): {overall}")
    for c in checks:
        step(f"      {c['status']:5s} {c['check']}: {c['detail']}")

    # g) Overview image (orthomosaic | DSM | index or DTM)
    panels = [("Orthomosaic", ortho_rgb)]
    if "dsm" in dem_imgs:
        panels.append(("DSM", dem_imgs["dsm"]))
    if index_img is not None:
        panels.append(index_img)
    elif "dtm" in dem_imgs:
        panels.append(("DTM", dem_imgs["dtm"]))
    panels = [p for p in panels if p[1] is not None]
    if panels:
        fig, axs = plt.subplots(1, len(panels), figsize=(6 * len(panels), 6.5))
        axs = np.atleast_1d(axs)
        for ax, (t_, im_) in zip(axs, panels):
            ax.imshow(im_); ax.set_title(t_, fontsize=12); ax.set_axis_off()
        sub = f"{run['n_used']} images" + (f" | GSD {gsd:.1f} cm" if gsd is not None else "") + \
              (f" | reprojection {reproj:.2f} px" if reproj is not None else "")
        fig.suptitle(f"{PROJECT_NAME} – {label}\n{sub} | QA: {overall}", fontsize=13)
        save_fig(fig, f"{OUT}/overview")
        step("   ✓ overview.png / .jpg")

    # h) Methods draft with this run's real values
    sz = job["size"]
    aligned = f"{shots} of {total} images were aligned" if shots is not None else "Image alignment statistics were unavailable"
    geo_txt = ("ground control points (gcp_list.txt)" if run["gcp"] else
               "onboard GNSS positions" + (f" (RTK: {rtk_txt})" if rtk_share > 0 else ""))
    if geoid:
        h_txt = (f"Elevations were converted from WGS84 ellipsoidal heights to orthometric heights using the "
                 f"{geoid} geoid (N = {Nrange[0]:.2f} to {Nrange[1]:.2f} m, bilinear interpolation on a 17x17 grid).")
    elif href == "ellipsoid":
        h_txt = "Elevations are WGS84 ellipsoidal heights."
    elif href == "gcp":
        h_txt = "Elevations are in the height system of the ground control points (gcp_list.txt)."
    elif href == "msl":
        h_txt = "Elevations are heights above sea level, as stated by the user; the vertical datum was not verified."
    else:
        h_txt = "Elevations are reported as recorded by the drone; the vertical datum was not independently verified."
    rad_txt = (f" Multispectral images were radiometrically corrected in OpenDroneMap "
               f"(--radiometric-calibration {run['radiometric_used']}); vegetation indices were computed from the "
               f"corrected bands and stored with 3-decimal precision (maximum error 0.0005)." if kind == "ms" else
               " A visible-band greenness proxy (VARI) was computed for visual interpretation only.")
    with open(f"{OUT}/methods_draft.md", "w") as f:
        f.write(f"# Methods draft – {PROJECT_NAME} ({label})\n\n"
                f"{run['n_used']} {'multispectral band images' if kind == 'ms' else 'RGB images'} "
                f"({job['camera']}, {sz[0]}x{sz[1]} px) were processed with OpenDroneMap v{ODM_VERSION} "
                f"({'GPU' if GPU else 'CPU'} container build, image digest {ODM_DIGEST}) on a {PLATFORM} cloud notebook "
                f"({os.cpu_count()} vCPU, {RAM_GB} GB RAM{', ' + gpu_name if GPU else ''}). Processing options: "
                f"`{run['opts']}`. {aligned}, with a mean reprojection error of {fmt(reproj)} px and an average "
                f"ground sampling distance of {fmt(gsd)} cm. Georeferencing used {geo_txt}. Camera position residuals "
                f"relative to the onboard GNSS averaged {fmt(gps_err)} m; these describe internal consistency with the "
                f"drone's positioning, not independent positional accuracy. {h_txt}{rad_txt} Internal quality "
                f"indicators were checked automatically (overall: {overall}; see qa_report.md).\n")
    step("   ✓ methods_draft.md (Methods paragraph with this run's values)")
    return summary

# ═════════════ 4) Run each job (with time guard and automatic recovery) ═════════════
STAGES = ["dataset", "split", "merge", "opensfm", "openmvs", "odm_filterpoints", "odm_meshing",
          "mvs_texturing", "odm_georeferencing", "odm_dem", "odm_orthophoto", "odm_report", "odm_postprocess"]
OOM_MARKERS = ("out of memory", "child returned 137", "exit code 137", "return code -9",
               "std::bad_alloc", "cannot allocate memory", "memoryerror", "cudaerrormemoryallocation")

def odm_options(kind, n):
    if QUALITY != "auto":
        q = QUALITY
    elif RAM_GB >= 24:
        q = "high" if n <= 80 else "balanced"
    else:                                                 # e.g. free Colab (~12 GB RAM)
        q = "balanced" if n <= 80 else "fast"
    pc = {"fast": "low", "balanced": "medium", "high": "high"}[q]
    fq = {"fast": "medium", "balanced": "high", "high": "high"}[q]
    o = (f"--dsm --dtm --orthophoto-resolution 1 --dem-resolution 5 --feature-quality {fq} "
         f"--pc-quality {pc} --skip-3dmodel")
    if GPU:
        o += " --feature-type sift"
    if n > 300:                            # (always: the free disk space that Kaggle reports may not be usable)
        o += " --optimize-disk-space"
    if job_meta[kind]["oblique_share"] > 0.2:
        o += " --auto-boundary"
    if kind == "ms" and job_meta[kind]["radiometric"] != "none":
        o += f" --radiometric-calibration {job_meta[kind]['radiometric']}"
    return (o + " " + EXTRA_ODM).strip()

def lower_opt(o, flag):
    levels = ["ultra", "high", "medium", "low", "lowest"]
    m = re.search(rf"{flag} (\w+)", o)
    if m and m.group(1) in levels[:-1]:
        return o.replace(f"{flag} {m.group(1)}", f"{flag} {levels[levels.index(m.group(1)) + 1]}")
    return o

def keep_finished_stages(P, rerun):
    """--optimize-disk-space deletes the features, matches and tracks when the opensfm stage is finished. On a retry
    ODM 3.6.2 only looks whether they exist, and would spend about 1 h making them again although no later stage
    reads them. Empty placeholders make it skip that work. Returns True if finished work is kept."""
    O, st = f"{P}/opensfm", STAGES.index(rerun)
    done = [f"{O}/reconstruction.json", f"{O}/stats/stats.json", f"{O}/undistorted/reconstruction.nvm"]
    if st <= STAGES.index("opensfm") or not all(os.path.isfile(f) for f in done):
        return False
    for d in ("features", "matches"):
        os.makedirs(f"{O}/{d}", exist_ok=True)
    empty = [f"{O}/tracks.csv"]
    dense, cloud = f"{P}/openmvs/scene_dense_dense_filtered.ply", f"{P}/odm_filterpoints/point_cloud.ply"
    if st > STAGES.index("odm_georeferencing") and os.path.isfile(f"{P}/odm_georeferencing/odm_georeferenced_model.laz"):
        empty += [f"{O}/reconstruction.ply", dense, cloud,        # the .laz replaces all of these
                  f"{P}/odm_meshing/odm_25dmesh.ply", f"{P}/odm_meshing/odm_mesh.ply"]
    elif st > STAGES.index("odm_filterpoints") and os.path.isfile(cloud):
        empty += [f"{O}/reconstruction.ply", dense]               # the filtered point cloud replaces these
    for f in empty:
        if not os.path.exists(f):
            os.makedirs(os.path.dirname(f), exist_ok=True)
            open(f, "w").close()
    return True

def gcp_rows(path, photos):
    """Read a GCP file. Photos of several flights get a folder code in their name: use the new names here too.
    photos: all photos of this type; only those in the job have an "odm_name". Returns the lines, the control points
    {(x, y, z): {photo name: folder}} and the number of lines whose photo name fits several flights."""
    by_name = {}
    for x in photos:
        for nm in {x.get("odm_name"), os.path.basename(x["path"])} - {None}:
            by_name.setdefault(nm, []).append(x)
    lines = open(path, encoding="utf-8", errors="ignore").read().replace("\ufeff", "").strip().splitlines()
    out, points, unclear = lines[:1], {}, 0
    for line in lines[1:]:
        r = line.split()
        if len(r) < 6 or r[0].startswith("#"):
            continue
        fits = by_name.get(r[5], [])
        # a GCP file inside a flight's folder belongs to that flight, also if this flight was set aside
        fits = [x for x in fits if x["path"].startswith(os.path.dirname(path) + os.sep)] or fits
        fits = [x for x in fits if "odm_name" in x] or fits      # e.g. small copies with the same names are set aside
        if len(fits) > 1:
            unclear += 1
        elif fits and "odm_name" in fits[0]:
            nm = fits[0]["odm_name"]
            out.append(" ".join(r[:5] + [nm] + r[6:]))
            points.setdefault(tuple(r[:3]), {})[nm] = os.path.dirname(fits[0]["path"])
    return out, points, unclear

def choose_gcp(files, photos, items, clash):
    """The GCP file with the most usable control points (each marked in 2 or more photos), or None. With a GCP file ODM
    ignores the drone's GPS, so a file with too few points, or with none for one of the flights, would spoil the map."""
    best, notes = None, []
    for path in files:
        name = os.path.relpath(path, IMG_DIR)
        rows, points, unclear = gcp_rows(path, photos)
        def usable(folder=None):
            return sum(sum(f == folder or folder is None for f in seen.values()) >= 2 for seen in points.values())
        if not points and not unclear:
            notes.append(f"{name}: its image names don't match this job's photos")
        elif clash and (unclear or any(usable(f) < 3 for f in {os.path.dirname(x["path"]) for x in items})):
            notes.append(f"{name}: several folders (flights) have photos with the same names, and the file does not clearly "
                         "give at least 3 control points for each one. Process each flight separately with its own gcp_list.txt")
        elif usable() < 3:
            notes.append(f"{name}: only {usable()} usable control point(s); at least 3 are needed, each marked in 2 or more photos")
        elif best and best[2] >= usable():
            notes.append(f"{name}: only one GCP file can be used, and another one has as many or more points")
        else:
            if best:
                notes.append(f"{os.path.relpath(best[0], IMG_DIR)}: only one GCP file can be used, and another one has more points")
            best = (path, rows, usable())
    return best, notes

def monitor(ev):
    while not ev.wait(300):
        g = sh("nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader -i 0") if GPU else "-"
        ram = sh("free -g | awk '/Mem/{print $3\"/\"$2\" GB\"}'")
        free = shutil.disk_usage("/tmp").free / 1e9
        step(f"   STATUS | GPU: {g} | RAM: {ram} | free disk: {free:.0f} GB")

def explain_failure(tail_txt, timed_out, oom):
    """Plain-English reason for an ODM failure, from the last log lines."""
    t = tail_txt.lower()
    if timed_out:
        return ("Stopped before the 12-hour session limit. Use fewer images, QUALITY = \"fast\", "
                "or split the area into smaller parts.")
    if "no space left" in t:
        return ("The disk is full. Use fewer images or split the area into parts; "
                "EXTRA_ODM = \"--optimize-disk-space\" also helps.")
    if oom and "mvstex" in t:
        parts = sorted(RECON_PARTS.values(), reverse=True)
        sep = (f" ODM found {len(parts)} separate groups of photos ({' / '.join(map(str, parts))}), "
               "probably separate flights." if len(parts) > 1 else "")
        return ("Out of memory while colouring the 3D model (texturing), even after the automatic retries. "
                "This step holds the photos of the whole area at full size, so its memory grows with the number "
                f"of photos.{sep} Process each flight separately (one Drive folder per flight, one run each), "
                "or use fewer images.")
    if oom:
        return ("Out of memory, even after the automatic retries. Use fewer images, QUALITY = \"fast\", "
                "or split the area into smaller parts.")
    if "could not process this dataset" in t or "not enough" in t or "reconstruction" in t and "fail" in t:
        return ("ODM could not connect the photos. Check that they overlap well (about 70-80%), are sharp, and "
                "show textured ground. You can try EXTRA_ODM = \"--min-num-features 20000 --matcher-neighbors 16\".")
    return "ODM stopped with an error. The last log lines are below; send them for help."

RECON_PARTS = {}                  # "Reconstruction N: X images" lines from the last opensfm run

def run_odm(name, opts, conc, OUT, deadline):
    """Run ODM once. Returns exit code, last log lines, last stage started, OOM flag, time-out flag, minutes."""
    t0, stop_ev = time.time(), threading.Event()
    threading.Thread(target=monitor, args=(stop_ev,), daemon=True).start()
    state = {"tail": [], "stage": None, "timed_out": False}
    cmd = (f"/tmp/odm_run.sh 'cd /code && python3 run.py --project-path /datasets {name} "
           f"{opts} --max-concurrency {conc}'")
    with open(f"{OUT}/odm_log.txt", "a") as log:
        p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, errors="replace", start_new_session=True)
        def _stop():
            state["timed_out"] = True
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except Exception:
                pass
        timer = threading.Timer(max(60, deadline - time.time()), _stop)
        timer.daemon = True
        timer.start()
        for line in p.stdout:
            clean = re.sub(r"\x1b\[[0-9;]*m", "", line)
            log.write(clean); log.flush()
            state["tail"] = (state["tail"] + [clean])[-60:]
            ms_ = re.search(r"Running (\w+) stage", clean)
            if ms_ and ms_.group(1) in STAGES:
                state["stage"] = ms_.group(1)
            mr_ = re.search(r"Reconstruction (\d+): (\d+) images", clean)
            if mr_:
                if mr_.group(1) == "0":
                    RECON_PARTS.clear()
                RECON_PARTS[int(mr_.group(1))] = int(mr_.group(2))
            if "Extracting ROOT_SIFT" in clean:
                continue
            if any(k in clean for k in ("Running", "ERROR", "Error", "Finished", "Using GPU", "Reconstruction ")):
                step("   " + clean.rstrip()[:170])
        code = p.wait()
        timer.cancel()
    stop_ev.set()
    txt = "".join(state["tail"]).lower()
    oom = code != 0 and not state["timed_out"] and (code == 137 or any(k in txt for k in OOM_MARKERS))
    return code, state["tail"], state["stage"], oom, state["timed_out"], (time.time() - t0) / 60

open(f"{ROOT}/tmp/exiftest.py", "w").write('''
import sys, os, glob
sys.path.insert(0, "/code")
from opendm import types
d = sys.argv[1]
files = sorted(glob.glob(d + "/images/*"))
bad = []
for f in files:
    try:
        types.ODM_Photo(f)
    except Exception as e:
        bad.append(os.path.basename(f) + "\\t" + repr(e)[:100].replace("\\t", " "))
open(d + "/bad_images.txt", "w").write("\\n".join(bad))
print("EXIF check:", len(files) - len(bad), "of", len(files), "images OK")
''')

results = []
manifest["jobs"] = results
for ji, kind in enumerate(jobs):
    job, items = job_meta[kind], groups[kind]
    label = job["label"]
    est = estimate_min(kind, items)
    if not CHECK_ONLY and mins() + est > TIME_BUDGET_H * 60:
        step(f"\n4) Skipping {label}: estimated {est / 60:.1f} h does not fit in the remaining time.")
        results.append({"job": label, "skipped": "time budget"}); save_manifest()
        continue
    name = f"{PROJECT_NAME}_{kind}"
    P, OUT = f"{ROOT}/datasets/{name}", f"{WORK}/{kind}"
    img_dst = f"{P}/images"
    shutil.rmtree(f"{ROOT}/datasets", ignore_errors=True)   # start clean: no photos or results left from an earlier run
    os.makedirs(img_dst, exist_ok=True); os.makedirs(OUT, exist_ok=True)

    # Link images; if names repeat (several flights), add a code for each source folder
    counts = Counter(os.path.basename(x["path"]) for x in items)
    clash = any(v > 1 for v in counts.values())
    if clash:
        step("   Some photos share the same file name (e.g. several flights): adding a folder code to their names")
    for x in items:
        nm = os.path.basename(x["path"])
        if clash:
            nm = hashlib.md5(os.path.dirname(x["path"]).encode()).hexdigest()[:6] + "_" + nm
        x["odm_name"] = nm
        d = os.path.join(img_dst, nm)
        if not os.path.exists(d):
            try:
                os.link(x["path"], d)
            except OSError:
                shutil.copy2(x["path"], d)

    # Ground control points: use a gcp_list.txt whose image names match this job's photos
    gcp_used = None
    if gcp_files and "--use-exif" in EXTRA_ODM:
        step("   NOTE: the GCP file is ignored because EXTRA_ODM contains --use-exif.")
    elif gcp_files:
        best, notes = choose_gcp(gcp_files, [x for x in info if x["kind"] == kind], items, clash)
        for note in notes:
            step(f"   WARNING: GCP file not used: {note}.")
        if best:
            open(f"{P}/gcp_list.txt", "w").write("\n".join(best[1]) + "\n")
            gcp_used = os.path.relpath(best[0], IMG_DIR)
            step(f"   Ground control points: using {gcp_used} ({best[2]} points, {len(best[1]) - 1} measurements)")
        else:
            step("   No ground control points are used: the position comes from the drone's GPS.")

    # Metadata check with ODM's own reader (fails fast instead of hours later)
    res = sh(f"/tmp/odm_run.sh 'cd /code && python3 /tmp/exiftest.py /datasets/{name} 2>&1 | tail -2'")
    step(f"\n4) {label}: {res}")
    bad = [l for l in open(f"{P}/bad_images.txt").read().splitlines() if l.strip()] \
        if os.path.exists(f"{P}/bad_images.txt") else []
    if len(bad) > 0.05 * len(items):
        step(f"   {len(bad)} images have unreadable metadata, so {label} was skipped. Example: {bad[0]}")
        results.append({"job": label, "skipped": "unreadable metadata"}); save_manifest()
        continue
    set_aside = list(job["set_aside"])
    for b_ in bad:
        fname, _, reason = b_.partition("\t")
        if os.path.exists(os.path.join(img_dst, fname)):
            os.remove(os.path.join(img_dst, fname))
        set_aside.append({"file": fname, "reason": "unreadable metadata: " + reason})
    n_used = len(os.listdir(img_dst))
    if CHECK_ONLY:
        step(f"   CHECK_ONLY: {label} input is OK ({n_used} images ready, {len(set_aside)} set aside). "
             "ODM processing skipped. Set CHECK_ONLY = False to process.")
        results.append({"job": label, "skipped": f"CHECK_ONLY: input OK, {n_used} images ready",
                        "images": n_used, "images_set_aside": set_aside, "gcp_file": gcp_used})
        save_manifest()
        shutil.rmtree(P, ignore_errors=True)
        continue

    # Run ODM with time guard; recover from out-of-memory and radiometric-calibration failures
    RECON_PARTS.clear()
    base_opts, conc, retries, job_min, rad_fallback = odm_options(kind, n_used), os.cpu_count(), 0, 0.0, False
    opts = base_opts
    while True:
        step(f"   Processing {n_used} images | parallel jobs: {conc} | options: {opts}")
        code, tail, last_stage, oom, timed_out, m_ = run_odm(name, opts, conc, OUT, DEADLINE - 15 * 60)
        job_min += m_
        step(f"   ODM finished: exit code {code} after {m_:.1f} min" + (" (time limit reached)" if timed_out else ""))
        if code == 0 or timed_out:
            break
        if kind == "ms" and not oom and "camera+sun" in base_opts and not rad_fallback:
            rad_fallback = True
            base_opts = base_opts.replace("--radiometric-calibration camera+sun", "--radiometric-calibration camera")
            opts = base_opts + " --rerun-all"
            step("   ODM failed with sunlight-sensor calibration; retrying with camera-only calibration...")
            continue
        if not oom or retries >= 2 or DEADLINE - time.time() < 45 * 60:
            break
        retries += 1
        stage = last_stage if last_stage in STAGES else "opensfm"
        if retries == 1:
            conc = 2              # (ODM 3.6.2 has no --pc-tile: OpenMVS splits big scenes by itself)
            extra = "" if "--auto-boundary" in base_opts else " --auto-boundary"
            rerun = stage
        elif stage == "mvs_texturing":
            conc = 1              # texturing: lower point quality would not help; skip the colour balancing instead
            extra += " --texturing-skip-global-seam-leveling"
            rerun = stage
        else:
            conc = 1
            base_opts = lower_opt(base_opts, "--pc-quality")
            if STAGES.index(stage) <= STAGES.index("opensfm"):
                base_opts = lower_opt(base_opts, "--feature-quality")
            rerun = stage if STAGES.index(stage) <= STAGES.index("openmvs") else "openmvs"
            if rerun == "openmvs" and stage != "openmvs" and "--optimize-disk-space" in base_opts:
                rerun = "opensfm"         # --optimize-disk-space already deleted the files OpenMVS needs
        opts = f"{base_opts}{extra} --rerun-from {rerun}"
        if "--optimize-disk-space" in base_opts:
            keep_finished_stages(P, rerun)
        time.sleep(10)
        how = ("no colour balancing between photos" if "seam-leveling" in extra else "lower quality") \
            if retries == 2 else "auto-boundary"
        step(f"   OUT OF MEMORY during '{stage}'. Retry {retries}/2 from '{rerun}' with less memory "
             f"(parallel jobs {conc}, {how})...")
    why = None
    if code != 0:
        why = explain_failure("".join(tail), timed_out, oom)
        step("   WHY IT STOPPED: " + why)
        step("   ---- last 60 log lines ----\n" + "".join(tail))

    # Copy the outputs
    copy_error = None
    for rel_path, out_name in [("odm_orthophoto/odm_orthophoto.tif", "odm_orthophoto.tif"),
                               ("odm_dem/dsm.tif", "dsm.tif"), ("odm_dem/dtm.tif", "dtm.tif"),
                               ("odm_report/report.pdf", "report.pdf"),
                               ("odm_georeferencing/odm_georeferenced_model.laz", "point_cloud.laz"),
                               ("odm_report/stats.json", "stats.json"),
                               ("opensfm/stats/stats.json", "stats_opensfm.json")]:
        if os.path.exists(f"{P}/{rel_path}"):
            try:
                shutil.copy(f"{P}/{rel_path}", f"{OUT}/{out_name}")
            except OSError as e:
                if os.path.exists(f"{OUT}/{out_name}"):
                    os.remove(f"{OUT}/{out_name}")        # never leave half a map
                copy_error = (f"{out_name} could not be saved ({e.strerror}). The output folder is probably full. "
                              f"The finished maps are still in {P} until you run the program again: "
                              "delete old results, then copy them from there.")
                step("   ERROR: " + copy_error)

    hp = hashlib.sha256()
    for fn_ in sorted(os.listdir(img_dst)):
        hp.update(fn_.encode())
        with open(os.path.join(img_dst, fn_), "rb") as f:
            for chunk in iter(lambda: f.read(8 << 20), b""):
                hp.update(chunk)
    run = {"code": code, "timed_out": timed_out, "retries": retries, "opts": opts, "n_used": n_used,
           "recon_parts": [RECON_PARTS[k] for k in sorted(RECON_PARTS)],
           "gcp": gcp_used, "set_aside": set_aside,
           "radiometric_used": (re.search(r"--radiometric-calibration (\S+)", opts) or [None, "none"])[1]}
    summary = {"job": label, "images": n_used, "processed_images_sha256": hp.hexdigest(),
               "images_set_aside": set_aside, "options_final": opts, "parallel_jobs_final": conc,
               "memory_retries": retries, "radiometric_fallback": rad_fallback, "gcp_file": gcp_used,
               "odm_exit_code": code, "failure_reason": why or copy_error, "timed_out": timed_out, "processing_minutes": round(job_min, 1)}
    if code == 0 and not copy_error:
        try:
            step("   Creating outputs and verifying...")
            summary.update(postprocess(kind, OUT, items, run))
        except Exception:
            summary["failure_reason"] = "The maps were made, but the previews or the quality check stopped with an error."
            step("   Post-processing error (ODM outputs are still saved):\n" + traceback.format_exc())
    json.dump(summary, open(f"{OUT}/run_info.json", "w"), indent=2, default=str)
    results.append(summary)
    save_manifest()
    if copy_error:                                       # keep the finished maps in P; a next job would delete them
        save_to_drive()
        break
    shutil.rmtree(P, ignore_errors=True)                 # free disk for the next job
    if ji < len(jobs) - 1:                               # raw photos of this job are no longer needed
        if os.path.exists(SENTINEL):
            os.remove(SENTINEL)                          # photos are deleted, so a rerun must download again
        for x in items:
            try:
                os.remove(x["path"])
            except OSError:
                pass
    step(f"   Output folder size: {working_gb():.1f} GB" + (" of 20 GB" if ON_KAGGLE else ""))
    save_to_drive()

# ═════════════ 5) Final summary ═════════════
save_manifest()
with open(f"{WORK}/README.txt", "w") as f:
    f.write(f"""{PROJECT_NAME}: drone processing results (OpenDroneMap {ODM_VERSION}, {TAG} build, image {ODM_DIGEST})

Each folder (rgb/ and/or ms/) contains:
  odm_orthophoto.tif      orthomosaic (GeoTIFF, for GIS)
  dsm.tif / dtm.tif       surface / terrain elevation models (GeoTIFF, heights as processed)
  *_msl_egm2008.tif       the same, converted to height above mean sea level (only if RTK was detected)
  point_cloud.laz         dense point cloud
  ndvi/ndre/gndvi.tif     vegetation indices (multispectral) | vari.tif (RGB greenness proxy, uncalibrated)
  orthophoto_full.jpg     orthomosaic as JPG (+ .jgw/.prj to open it in QGIS)
  *_preview.png / .jpg    previews for slides and papers (indices use fixed colour scales)
  overview.png / .jpg     one-page summary image
  report.pdf              ODM quality report
  qa_report.md            automatic internal quality checks (not an independent accuracy assessment)
  methods_draft.md        Methods paragraph filled with this run's values
  run_info.json           settings, metrics, images set aside, processed-image fingerprint
manifest.json    = input fingerprint, ODM image ID, hardware, package versions, settings
pipeline_log.txt = full log of this run
""")
step("\n" + "═" * 70)
def result_line(r):
    if "skipped" in r:
        txt = f"skipped ({r['skipped']})"
    else:
        txt = f"{r.get('processing_minutes')} min | memory retries: {r.get('memory_retries', 0)}"
        if r.get("odm_exit_code"):
            txt = f"FAILED, the maps are missing or incomplete | {txt}\n   WHY: {r.get('failure_reason')}"
        elif "qa_overall" not in r:
            txt = f"FINISHED WITH AN ERROR | {txt}\n   WHY: {r.get('failure_reason')}"
        else:
            txt = f"QA: {r['qa_overall']} | {txt}"
    return f"{r['job']:14s} → {txt}"
for r in results:
    step(result_line(r))
step((f"Logs and any finished files are in {WORK}" if any("skipped" not in r and (r.get("odm_exit_code") or "qa_overall" not in r) for r in results)
      else f"All results are in {WORK}") + f"  (total {mins():.1f} min)")
for dp, _, files in sorted(os.walk(WORK)):
    for f in sorted(files):
        step(f"   {os.path.relpath(os.path.join(dp, f), WORK):38s} {os.path.getsize(os.path.join(dp, f)) / 1e6:9.1f} MB")
if ON_COLAB and SAVE_TO_DRIVE:
    step("   Copying results to Google Drive...")
    if save_to_drive():
        step("   Waiting until Google Drive has saved every file (large results can take several minutes)...")
        save_to_drive()                                   # once more so the Drive log has the last lines
        try:
            from google.colab import drive
            drive.flush_and_unmount()                     # returns only when every file is uploaded
            step(f"   ✓ Saved to Google Drive: MyDrive/UAV_Mapper/{os.path.basename(DRIVE_OUT['path'])}. "
                 "You can close this tab now.")
        except Exception as e:
            step(f"   Could not confirm the Google Drive upload ({str(e)[:80]}). Check MyDrive/UAV_Mapper/"
                 f"{os.path.basename(DRIVE_OUT['path'])} before closing this tab.")
