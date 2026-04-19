// Minimal Python bridge for official OpenFace tracking + AU inference.
// Build this as a pybind11 extension module named: openface_official_bridge

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>

#include "LandmarkCoreIncludes.h"
#include "FaceAnalyser.h"

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <memory>
#include <vector>
#include <string>

namespace py = pybind11;

class OpenFaceOfficialRuntime {
public:
    OpenFaceOfficialRuntime(
        const std::string& landmark_model_path,
        const std::string& landmark_root_dir,
        const std::string& au_root_dir
    )
        : det_params_(std::vector<std::string>{
            landmark_root_dir + "/runner.exe",
            "-mloc", landmark_model_path,
            "-fdloc", landmark_root_dir + "/classifiers/haarcascade_frontalface_alt.xml"
          }),
          clnf_(landmark_model_path)
    {
        if (!clnf_.loaded_successfully) {
            throw std::runtime_error("failed loading CLNF landmark model");
        }

        std::vector<std::string> au_args{
            au_root_dir + "/runner.exe",
            // Use dynamic AU model to leverage temporal context.
        };
        FaceAnalysis::FaceAnalyserParameters face_params(au_args);
        analyser_ = std::make_unique<FaceAnalysis::FaceAnalyser>(face_params);
    }

    py::dict process_bgr(py::array_t<uint8_t> image_bgr, double timestamp_seconds, bool online) {
        auto buf = image_bgr.request();
        if (buf.ndim != 3 || buf.shape[2] != 3) {
            throw std::runtime_error("image must be HxWx3 uint8 BGR");
        }
        int h = static_cast<int>(buf.shape[0]);
        int w = static_cast<int>(buf.shape[1]);
        cv::Mat bgr(h, w, CV_8UC3, buf.ptr);
        cv::Mat gray;
        cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);

        bool success = LandmarkDetector::DetectLandmarksInVideo(bgr, clnf_, det_params_, gray);
        analyser_->AddNextFrame(bgr, clnf_.detected_landmarks, success, timestamp_seconds, online);

        auto reg = analyser_->GetCurrentAUsReg();
        auto cls = analyser_->GetCurrentAUsClass();

        py::dict out;
        out["success"] = success;

        py::dict reg_dict;
        for (const auto& kv : reg) {
            reg_dict[py::str(kv.first)] = kv.second;
        }
        py::dict cls_dict;
        for (const auto& kv : cls) {
            cls_dict[py::str(kv.first)] = kv.second;
        }

        out["au_reg"] = reg_dict;
        out["au_cls"] = cls_dict;
        return out;
    }

    void reset() {
        clnf_.Reset();
        analyser_->Reset();
    }

private:
    LandmarkDetector::FaceModelParameters det_params_;
    LandmarkDetector::CLNF clnf_;
    std::unique_ptr<FaceAnalysis::FaceAnalyser> analyser_;
};

PYBIND11_MODULE(openface_official_bridge, m) {
    m.doc() = "OpenFace official tracking + AU bridge";
    py::class_<OpenFaceOfficialRuntime>(m, "OpenFaceOfficialRuntime")
        .def(py::init<const std::string&, const std::string&, const std::string&>(),
             py::arg("landmark_model_path"),
             py::arg("landmark_root_dir"),
             py::arg("au_root_dir"))
        .def("process_bgr", &OpenFaceOfficialRuntime::process_bgr,
             py::arg("image_bgr"),
             py::arg("timestamp_seconds"),
             py::arg("online") = true)
        .def("reset", &OpenFaceOfficialRuntime::reset);
}
