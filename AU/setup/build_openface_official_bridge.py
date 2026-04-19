from __future__ import annotations

from pathlib import Path

from setuptools import Extension, setup

import pybind11


BASE_DIR = Path(__file__).parent.resolve()
AU_DIR = BASE_DIR.parent
OPENFACE_ROOT = (AU_DIR.parent / "OpenFace-master").resolve()

if not OPENFACE_ROOT.exists():
    raise RuntimeError(f"OpenFace-master not found: {OPENFACE_ROOT}")

local_lib = OPENFACE_ROOT / "lib" / "local"
fa_src = local_lib / "FaceAnalyser" / "src"
ld_src = local_lib / "LandmarkDetector" / "src"
utils_src = local_lib / "Utilities" / "src"
fa_inc = local_lib / "FaceAnalyser" / "include"
ld_inc = local_lib / "LandmarkDetector" / "include"
ut_inc = local_lib / "Utilities" / "include"

sources = [
    str(BASE_DIR / "openface_official_bridge.cpp"),
    str(fa_src / "FaceAnalyser.cpp"),
    str(fa_src / "FaceAnalyserParameters.cpp"),
    str(fa_src / "Face_utils.cpp"),
    str(fa_src / "SVM_dynamic_lin.cpp"),
    str(fa_src / "SVM_static_lin.cpp"),
    str(fa_src / "SVR_dynamic_lin_regressors.cpp"),
    str(fa_src / "SVR_static_lin_regressors.cpp"),
    str(ld_src / "LandmarkDetectorModel.cpp"),
    str(ld_src / "LandmarkDetectorFunc.cpp"),
    str(ld_src / "LandmarkDetectorUtils.cpp"),
    str(ld_src / "LandmarkDetectorParameters.cpp"),
    str(ld_src / "PDM.cpp"),
    str(ld_src / "Patch_experts.cpp"),
    str(ld_src / "CCNF_patch_expert.cpp"),
    str(ld_src / "CEN_patch_expert.cpp"),
    str(ld_src / "SVR_patch_expert.cpp"),
    str(ld_src / "PAW.cpp"),
    str(ld_src / "FaceDetectorMTCNN.cpp"),
    str(ld_src / "LandmarkDetectionValidator.cpp"),
    str(ld_src / "CNN_utils.cpp"),
]

include_dirs = [
    pybind11.get_include(),
    str(fa_inc),
    str(ld_inc),
    str(ut_inc),
    str(OPENFACE_ROOT / "lib" / "3rdParty" / "OpenCV" / "include"),
    str(OPENFACE_ROOT / "lib" / "3rdParty" / "OpenBLAS" / "include"),
    str(OPENFACE_ROOT / "lib" / "3rdParty" / "dlib" / "include"),
]

extra_compile_args = ["/std:c++17", "/O2"] if True else []
library_dirs = [
    str(OPENFACE_ROOT / "lib" / "3rdParty" / "OpenCV" / "x64" / "v141" / "lib" / "Release"),
    str(OPENFACE_ROOT / "lib" / "3rdParty" / "OpenBLAS" / "lib" / "x64"),
    str(OPENFACE_ROOT / "lib" / "3rdParty" / "dlib" / "lib" / "x64" / "v140" / "Release"),
]
libraries = [
    "opencv_world410",
    "openblas",
    "dlib",
]

ext_modules = [
    Extension(
        "openface_official_bridge",
        sources=sources,
        include_dirs=include_dirs,
        library_dirs=library_dirs,
        libraries=libraries,
        language="c++",
        extra_compile_args=extra_compile_args,
    )
]


setup(
    name="openface_official_bridge",
    version="0.1.0",
    ext_modules=ext_modules,
)
