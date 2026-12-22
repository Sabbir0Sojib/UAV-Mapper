# UAV Mapper 2.3.1

Bug fixes from a full code review. Every fix has an automatic test. A full run on Kaggle or Colab with this version is still to be done.

**Please update if you**
- use RTK photos together with a GCP file: elevations made with 2.3.0 or older can be wrong by tens of metres
- map more than one survey on Colab: a new survey could replace the old one in Google Drive

**Fixed**
- **Heights with RTK photos and a GCP file:** heights now follow the GCP file, without an extra sea-level correction. If your GCP heights are ellipsoidal, set `HEIGHT_REF = "ellipsoid"`
- **Old results are never overwritten:** a new run is saved as `my_survey_2`, `my_survey_3`... if the folder already holds maps, also in Google Drive
- **GCP file with several flights:** it now works when flights have the same photo names, if it gives at least 3 control points for every flight
- **OpenDroneMap download:** a lost connection is repeated, and a short internet problem no longer switches to an untested build
- **Failed runs** now end with **FAILED** and the reason. If texturing runs out of memory, the message names separate flights
- **Memory retries** no longer repeat finished work (about 1 hour in a 728-photo run)
- If the output folder is full, the finished maps are kept and the log says where they are

**Changed**
- A GCP file needs at least 3 control points, each marked in 2 or more photos. Otherwise the drone's GPS is used and the log says why

**Open:** [Kaggle](https://www.kaggle.com/kernels/welcome?src=https://github.com/Sabbir0Sojib/UAV-Mapper/blob/main/notebook/uav_mapper_kaggle.ipynb) · [Kaggle Multispectral](https://www.kaggle.com/kernels/welcome?src=https://github.com/Sabbir0Sojib/UAV-Mapper/blob/main/notebook/uav_mapper_kaggle_multispectral.ipynb) · [Colab](https://colab.research.google.com/github/Sabbir0Sojib/UAV-Mapper/blob/main/notebook/uav_mapper_colab.ipynb)

Uses OpenDroneMap 3.6.2 (AGPL-3.0), see [NOTICE](https://github.com/Sabbir0Sojib/UAV-Mapper/blob/main/NOTICE).
