#include <iostream>
#include <vector>
#include <opencv2/opencv.hpp>
//#include <onnxruntime/onnxruntime_cxx_api.h>
#include <onnxruntime_cxx_api.h>
#include "OnnxRunTime.hpp"
#include <string>

using namespace std;
using namespace cv;

OnnxRunTime::OnnxRunTime() : env_(ORT_LOGGING_LEVEL_WARNING, "OnnxRunTimeEnv"),
                             session_options_(),
                             session_(nullptr) // 空构造函数，需要后续初始化
{
}

OnnxRunTime::OnnxRunTime(std::string path, std::string window_name, double threshodeConf) : env_(ORT_LOGGING_LEVEL_WARNING, "OnnxRunTimeEnv"),
                                                                                            session_options_(),
                                                                                            session_(env_, path.c_str(), session_options_),
                                                                                            window_name_(window_name),
                                                                                            path_(path),
                                                                                            threshodeConf_(threshodeConf)
{
    // 配置会话选项以优化内存使用
    session_options_.SetGraphOptimizationLevel(ORT_ENABLE_BASIC);
    session_options_.SetIntraOpNumThreads(1); // 树莓派上使用单线程

    // 获取输入输出名称和形状
    Ort::AllocatorWithDefaultOptions allocator;
    auto input_name = session_.GetInputNameAllocated(0, allocator);
    auto output_name = session_.GetOutputNameAllocated(0, allocator);

    // 存储输入输出名称的字符串
    input_name_strings_.push_back(std::string(input_name.get()));
    output_name_strings_.push_back(std::string(output_name.get()));

    // 存储指向名称的指针
    input_names_.push_back(input_name_strings_.back().c_str());
    output_names_.push_back(output_name_strings_.back().c_str());

    // 获取输入形状
    auto input_shape = session_.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    if (input_shape.size() == 4)
    {
        input_height_ = static_cast<int>(input_shape[2]);
        input_width_ = static_cast<int>(input_shape[3]);
    }
}

void OnnxRunTime::OnnxRun(Mat frame)
{
    // --- 1. 图像预处理 ---
    Mat blob;
    Size target_size(input_width_, input_height_);
    resize(frame, blob, target_size);
    cvtColor(blob, blob, COLOR_BGR2RGB);
    blob.convertTo(blob, CV_32F, 1.0 / 255.0);

    // HWC -> CHW 转换
    int num_elements = 1 * 3 * input_height_ * input_width_;
    vector<float> input_tensor_values(num_elements);
    for (int c = 0; c < 3; c++)
    {
        for (int h = 0; h < input_height_; h++)
        {
            for (int w = 0; w < input_width_; w++)
            {
                input_tensor_values[c * input_height_ * input_width_ + h * input_width_ + w] = blob.at<Vec3f>(h, w)[c];
            }
        }
    }

    // --- 2. 执行推理 ---
    auto memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::vector<int64_t> input_shape = {1, 3, input_height_, input_width_};
    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(memory_info, input_tensor_values.data(), input_tensor_values.size(), input_shape.data(), input_shape.size());

    try
    {
        outputs_ = session_.Run(Ort::RunOptions{nullptr}, input_names_.data(), &input_tensor, 1, output_names_.data(), 1);
    }
    catch (const Ort::Exception &e)
    {
        std::cerr << "Error during inference: " << e.what() << std::endl;
    }
}

std::string OnnxRunTime::analyzeOutput(Mat frame)
{
    if (outputs_.empty())
    {
        std::cerr << "Error: No output available for analysis" << std::endl;
        return "no output";
    }

    // reset the result
    BestID = -1;
    BestSco = 0.0;

    // --- 5. 解析输出 ---
    float *raw_output = outputs_[0].GetTensorMutableData<float>();
    auto output_shape_info = outputs_[0].GetTensorTypeAndShapeInfo();
    std::vector<int64_t> output_shape = output_shape_info.GetShape();

    // std::cout << "Analyzing output with shape: [";
    // for (size_t i = 0; i < output_shape.size(); i++)
    // {
    //     std::cout << output_shape[i];
    //     if (i < output_shape.size() - 1)
    //         std::cout << ", ";
    // }
    // std::cout << "]" << std::endl;

    if (output_shape.size() == 3)
    {
        int num_classes = static_cast<int>(output_shape[1]) - 4;
        int num_detections = static_cast<int>(output_shape[2]);
        int input_size = (input_height_, input_width_); // 默认输入尺寸，实际应从模型获取

        // std::cout << "Number of classes: " << num_classes << std::endl;
        // std::cout << "Number of detections: " << num_detections << std::endl;

        // 收集所有有效检测结果
        struct Detection
        {
            float confidence;
            int class_id;
            int left;
            int top;
            int width;
            int height;
        };
        std::vector<Detection> detections;

        for (int i = 0; i < num_detections; i++)
        {
            float max_score = 0;
            int class_id = -1;

            // 查找最高置信度的类别
            for (int c = 0; c < num_classes; c++)
            {
                float score = raw_output[(4 + c) * num_detections + i];
                if (score > max_score)
                {
                    max_score = score;
                    class_id = c;
                }
            }

            if (max_score > threshodeConf_)
            { // 置信度阈值
                float x = raw_output[0 * num_detections + i];
                float y = raw_output[1 * num_detections + i];
                float w = raw_output[2 * num_detections + i];
                float h = raw_output[3 * num_detections + i];

                // 还原回原图坐标
                int left = int((x - 0.5 * w) * frame.cols / input_width_);
                int top = int((y - 0.5 * h) * frame.rows / input_height_);
                int width = int(w * frame.cols / input_width_);
                int height = int(h * frame.rows / input_height_);

                // 确保坐标在有效范围内
                left = std::max(0, left);
                top = std::max(0, top);
                width = std::min(width, frame.cols - left);
                height = std::min(height, frame.rows - top);

                detections.push_back({max_score, class_id, left, top, width, height});
            }
        }

        // 按置信度降序排序
        std::sort(detections.begin(), detections.end(), [](const Detection &a, const Detection &b)
                  { return a.confidence > b.confidence; });

        // 应用非极大值抑制 (NMS),and there every detection will skip the NMS
        std::vector<bool> suppressed(detections.size(), false); // if write false, it will work NMS normally
        std::vector<Detection> nms_detections;
        float iou_threshold = 0.45; // NMS IoU阈值

        for (size_t i = 0; i < detections.size(); i++)
        {
            if (suppressed[i])
                continue;

            nms_detections.push_back(detections[i]);

            for (size_t j = i + 1; j < detections.size(); j++)
            {
                if (suppressed[j])
                    continue;

                // 计算IoU
                int x1 = std::max(detections[i].left, detections[j].left);
                int y1 = std::max(detections[i].top, detections[j].top);
                int x2 = std::min(detections[i].left + detections[i].width, detections[j].left + detections[j].width);
                int y2 = std::min(detections[i].top + detections[i].height, detections[j].top + detections[j].height);

                int intersection_area = std::max(0, x2 - x1) * std::max(0, y2 - y1);
                int area1 = detections[i].width * detections[i].height;
                int area2 = detections[j].width * detections[j].height;
                float iou = static_cast<float>(intersection_area) / (area1 + area2 - intersection_area);

                if (iou > iou_threshold)
                {
                    suppressed[j] = true;
                }
            }
        }

        // 绘制NMS后的检测结果
        for (const auto &detection : nms_detections)
        {
            rectangle(frame, Rect(detection.left, detection.top, detection.width, detection.height), Scalar(0, 255, 0), 2);
            string label = "ID:" + to_string(detection.class_id) + " " + to_string(detection.confidence).substr(0, 4);
            putText(frame, label, Point(detection.left, detection.top - 5), FONT_HERSHEY_SIMPLEX, 0.5, Scalar(0, 255, 0), 1);
            std::cout << "Detection: ID=" << detection.class_id << ", Score=" << detection.confidence << std::endl;

            if (detection.confidence > BestSco)
            {
                BestID = detection.class_id + 1;
                BestSco = detection.confidence;
            }
        }
    }
    else
    {
        std::cerr << "Error: Unexpected output shape format" << std::endl;
    }

    std::string window_name = window_name_;
    //imshow(window_name, frame);

    std::string result = "b_" + std::to_string(BestID); // this is the number literally because "BestID" have been + 1
    return result;
}
