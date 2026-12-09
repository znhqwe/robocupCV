#include <fstream>
#include <iostream>
#include <vector>
#include <opencv2/opencv.hpp>
#include <libobsensor/ObSensor.hpp>

static bool encode_jpeg(const cv::Mat& bgr, std::vector<uchar>& buf, int quality = 85) {
    std::vector<int> params = { cv::IMWRITE_JPEG_QUALITY, quality };
    return cv::imencode(".jpg", bgr, buf, params);
}

int main() {
    // 1. 获取彩色帧
    ob::Pipeline pipe;
    auto config = std::make_shared<ob::Config>();
    config->enableVideoStream(OB_STREAM_COLOR);
    pipe.start(config);

    // 等待一帧彩色
    auto colorFrameSet = pipe.waitForFrames(2000);
    if (!colorFrameSet || !colorFrameSet->colorFrame()) {
        std::cerr << "Failed to get color frame" << std::endl;
        return -1;
    }
    auto colorFrame = colorFrameSet->colorFrame();

    // 将 MJPG 转为 BGR，再编码为 JPEG
    ob::FormatConvertFilter converter;
    converter.setFormatConvertType(FORMAT_MJPEG_TO_RGB888);
    auto converted = converter.process(colorFrame);
    auto video = converted->as<ob::VideoFrame>();
    int w = video->width(), h = video->height();
    uint8_t* rgb = (uint8_t*)video->data();

    cv::Mat bgr(h, w, CV_8UC3);
    for (int r = 0; r < h; r++) {
        uint8_t* src = rgb + r * w * 3;
        uint8_t* dst = bgr.ptr<uint8_t>(r);
        for (int c = 0; c < w; c++) {
            dst[c*3] = src[c*3+2]; dst[c*3+1] = src[c*3+1]; dst[c*3+2] = src[c*3];
        }
    }
    std::vector<uchar> jpg;
    if (!encode_jpeg(bgr, jpg)) {
        std::cerr << "JPEG encode failed" << std::endl;
        return -1;
    }
    std::ofstream("color.jpg", std::ios::binary).write((const char*)jpg.data(), jpg.size());
    pipe.stop();

    // 2. 获取深度帧（需要单独的 Pipeline，因为 USB 2.0 不支持同时打开）
    ob::Pipeline depthPipe;
    auto depthConfig = std::make_shared<ob::Config>();
    depthConfig->enableVideoStream(OB_STREAM_DEPTH);
    depthPipe.start(depthConfig);

    auto depthFrameSet = depthPipe.waitForFrames(2000);
    if (!depthFrameSet || !depthFrameSet->depthFrame()) {
        std::cerr << "Failed to get depth frame" << std::endl;
        return -1;
    }
    auto depthFrame = depthFrameSet->depthFrame();
    int dw = depthFrame->width(), dh = depthFrame->height();
    uint16_t* dptr = (uint16_t*)depthFrame->data();

    std::ofstream depthOut("depth.raw", std::ios::binary);
    depthOut.write((const char*)&dw, sizeof(dw));
    depthOut.write((const char*)&dh, sizeof(dh));
    depthOut.write((const char*)dptr, dw * dh * sizeof(uint16_t));
    depthOut.close();
    depthPipe.stop();

    std::cerr << "Captured color " << w << "x" << h << " and depth " << dw << "x" << dh << std::endl;
    return 0;
}

