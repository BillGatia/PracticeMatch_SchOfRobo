#include "opencv2/opencv.hpp"
#include "OnnxRunTime.hpp"
#include "Operation.hpp"
#include "QRcode.hpp"
#include "Uart.hpp"

using namespace std;
using namespace cv;

int main()
{

    cv::VideoCapture cap(0); // 打开默认摄像头
    
    OnnxRunTime ort01("../yolo11_0421_blackonly.onnx", "01", 0.5);
    //OnnxRunTime ort01("../20260401_04_best.onnx", "01", 0.5);
    
    // OnnxRunTime ort02("../20260401_04_best.onnx", "02", 0.3);
    Operation op01;
    // Operation op02;
    QRcode qrCode01;
    Uart uart01;

    Mat Camera;
    while (1)
    {
        // uart to send log
        // const char *log = "okkkkk";
        // uart01.Send(log);

        // 从摄像头读取一帧，并存储进Operation类中
        cap >> Camera;
        resize(Camera, Camera, Size(640, 480));
        //imshow("Camera", Camera);
        // op02.SetFrame(Camera);

        if (qrCode01.QRflag == 1)
        {
            // 识别二维码
            string QRresult = qrCode01.Read(Camera);
            if (QRresult != "a_")
            {
                uart01.Send(QRresult.c_str());
                cout << QRresult.c_str() << endl;
            }
        }

        // 如果识别到二维码,才开始数字识别
        if (qrCode01.QRflag == 1)
        {
            // 对Operation01预处理，并作为白箱子输入推理

            op01.SetFrame(Camera);
            op01.Gray();
            op01.PlaceOnWhiteBackground(800, 600, 0.5);
            // start to detect the number
            Mat processed01 = op01.ReturnFrame();
            ort01.OnnxRun(processed01);
            std::string result01 = ort01.analyzeOutput(processed01);
            // to send the result through uart
            if (result01 != "b_-1")
            {
                char temp[6];
                sprintf(temp, "b_%C%C%C%C", result01[2], result01[2], result01[2], result01[2]);
                uart01.Send(temp);
                cout << temp << endl;
            }

            // // 对Operation01预处理，并作为黑箱子输入推理
            // op01.SetFrame(Camera);
            // op01.Cut(50, 50, 590, 420);
            // op01.Gray();
            // op01.bitwiseNot();
            // op01.PlaceOnWhiteBackground();
            // // start to detect the number
            // Mat processed02 = op01.ReturnFrame();
            // ort01.OnnxRun(processed02);
            // std::string result02 = ort01.analyzeOutput(processed02);
            // // to send the result through uart
            // if (result02 != "b_-1")
            // {
            //     char temp[6];
            //     sprintf(temp, "b_%C%C%C%C", result02[2], result02[2], result02[2], result02[2]);
            //     uart01.Send(temp);
            //     cout << temp << endl;
            // }

            // // ##对Operation02预处理，并作为黑箱子输入推理 //**haved been given up!!DONT USE IT */
            // Mat processed02;
            // op02.Gray();
            // op02.bitwiseNot();
            // op02.PlaceOnWhiteBackground();
            // processed02 = op02.ReturnFrame();

            // ort02.OnnxRun(processed02);
            // ort02.analyzeOutput(processed02);
        }

        int key = waitKey(1);
        if (key == 27) // 按下'q'键退出
        {
            break;
        }
    }
}
