from __future__ import annotations

import shutil
from pathlib import Path


BASE_DIR = Path(__file__).parent.resolve()
AU_DIR = BASE_DIR.parent
DEFAULT_OPENFACE_ROOT = AU_DIR.parent / "OpenFace-master"
ASSETS_DIR = AU_DIR / "deps" / "openface_assets"


def copy_tree(src: Path, dst: Path) -> None:
    if not src.exists():
        raise FileNotFoundError(f"missing source: {src}")
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def main() -> int:
    openface_root = DEFAULT_OPENFACE_ROOT
    if not openface_root.exists():
        raise FileNotFoundError(
            f"未找到 OpenFace-master: {openface_root}\n"
            "请先把 OpenFace-master 放到项目根目录。"
        )

    src_landmark_model = openface_root / "lib" / "local" / "LandmarkDetector" / "model"
    src_landmark_classifiers = openface_root / "lib" / "3rdParty" / "OpenCV" / "classifiers"
    src_au_predictors = openface_root / "lib" / "local" / "FaceAnalyser" / "AU_predictors"
    src_au_model_files = openface_root / "lib" / "local" / "FaceAnalyser" / "model"

    dst_landmark_model = ASSETS_DIR / "LandmarkDetector" / "model"
    dst_landmark_classifiers = ASSETS_DIR / "LandmarkDetector" / "classifiers"
    dst_au_predictors = ASSETS_DIR / "FaceAnalyser" / "AU_predictors"
    dst_au_model_files = ASSETS_DIR / "FaceAnalyser" / "model"

    copy_tree(src_landmark_model, dst_landmark_model)
    copy_tree(src_landmark_classifiers, dst_landmark_classifiers)
    copy_tree(src_au_predictors, dst_au_predictors)
    if src_au_model_files.exists():
        copy_tree(src_au_model_files, dst_au_model_files)

    print("OpenFace assets copied to:")
    print(f"  {ASSETS_DIR}")
    print("你现在可以开始构建 Python 绑定，构建成功后可移除 OpenFace-master。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
