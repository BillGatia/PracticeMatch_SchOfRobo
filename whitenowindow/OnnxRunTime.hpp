#include <opencv2/opencv.hpp>
//#include <onnxruntime/onnxruntime_cxx_api.h>
#include <onnxruntime_cxx_api.h>
#include <string>

class OnnxRunTime
{
private:
    std::string window_name_;
    cv::Mat frame_;
    std::string path_;
    double threshodeConf_;

    std::vector<Ort::Value> outputs_;
    int input_height_;
    int input_width_;

    // to record the result of the analysis
    int BestID = -1;
    float BestSco = 0.0;

    // 成员变量，只初始化一次
    Ort::Env env_;
    Ort::SessionOptions session_options_;
    Ort::Session session_;

    // 存储输入输出名称的字符串
    std::vector<std::string> input_name_strings_;
    std::vector<std::string> output_name_strings_;

    // 存储指向名称的指针
    std::vector<const char *> input_names_;
    std::vector<const char *> output_names_;

public:
    OnnxRunTime();
    OnnxRunTime(std::string path, std::string window_name, double threshodeConf = 0.5);

    void OnnxRun(cv::Mat frame);
    std::string analyzeOutput(cv::Mat frame);
};
