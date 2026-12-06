#include "distance_filter.h"

#include <iostream>
#include <fstream>
#include <filesystem>
#include <algorithm>
#include <cmath>
#include <opencv2/opencv.hpp>

using namespace std;
using namespace cv;

// 获取更新后的滤波距离
double DistanceFilter::update(double distance) {
    // 保留最近的5个距离样本
    if (distances.empty()) {
        distances.push_back(distance);
        distance_filter=distance;
        return distance_filter;
    }
    else if (distances.size()==5) {
        distances.erase(distances.begin());
        distances.push_back(distance);
    }
    else {
        distances.push_back(distance);
    }

    // 得到更新后距离样本的中位数，并算出新的滤波距离
    double distance_mid;
    vector<double> distances_sorted=distances;
    sort(distances_sorted.begin(),distances_sorted.end());

    if (distances.size()%2==1) {
        distance_mid=distances_sorted[(distances.size()-1)/2];
    }
    else {
        distance_mid=(distances_sorted[(distances.size()/2)-1]+distances_sorted[distances.size()/2])/2;
    }

    distance_filter+=0.2*(distance_mid-distance_filter);
    return distance_filter;
}


// 距离滤波测试主流程
int run_filter_test() {
    DistanceFilter distance_filter;

    const string csv_path = "output_filter/filter_test.csv";
    filesystem::create_directories("output_filter");

    ofstream csv(csv_path);
    if (!csv) {
        cerr << "无法打开 " << csv_path << '\n';
        return 1;
    }
    csv << "n,time_s,reference_m,observed_m,filtered_m\n";

    // 统计两个部分的滤波前后误差
    double part1_before_error_sum=0;
    double part1_after_error_sum=0;
    double part2_before_error_sum=0;
    double part2_after_error_sum=0;

    // 记录阶跃响应延迟相关数据
    int in_range_count = 0;     // 连续落在范围内的样本数
    int response_start_n = -1;  // 首次连续达标的起始序号，-1表示尚未找到

    // 测试主循环
    for (int n=0;n<601;n++) {

        // 获取采样点序号、时间、参考距离、观测距离、滤波距离
        const double t=n/100.0;
        const double reference_distance= n < 200 ? 2.50 : 3.00;
        double observed_distance = reference_distance+ 0.02 * std::sin(6 * CV_PI * t)
                                                     + 0.01 * std::sin(34 * CV_PI * t);
        // 异常点
        if (n == 150) {
            observed_distance += 0.40;
        }

        const double filtered_distance=distance_filter.update(observed_distance);

        // 计算当前采样点滤波前后的绝对误差
        const double before_filter_error = abs(observed_distance - reference_distance);
        const double after_filter_error  = abs(filtered_distance - reference_distance);

        // 异常点误差
        if (n == 150) {
            cout << "异常点（n = " << n << "）"
                 << "  滤波前绝对误差 = " << before_filter_error << " m"
                 << "  滤波后绝对误差 = " << after_filter_error << " m\n";
        }

        // 找到阶跃延迟最初响应点
        if (n>=200 && response_start_n==-1) {
            // 要求连续3个误差小于0.05的点
            if (after_filter_error<=0.05) {
                in_range_count++;
                if (in_range_count==3) {
                    response_start_n=n-2;
                }
            }
            else {
                in_range_count=0;
            }
        }

        // 统计part1段
        if (n<100) {
            part1_before_error_sum+=before_filter_error;
            part1_after_error_sum +=after_filter_error;
        }

        // 统计part2段
        if (n>=300&&n<400) {
            part2_before_error_sum+=before_filter_error;
            part2_after_error_sum +=after_filter_error;
        }

        // 写入csv
        csv << n << ',' << t << ',' << reference_distance << ','
            << observed_distance << ',' << filtered_distance << '\n';

    }

    // 打印两段MAE（平均绝对误差）和阶跃延迟响应数据
    cout << "第 1 段（0–99）"
         << "  滤波前 MAE = " << part1_before_error_sum / 100.0 << " m"
         << "  滤波后 MAE = " << part1_after_error_sum / 100.0 << " m\n";

    cout << "第 2 段（300–399）"
         << "  滤波前 MAE = " << part2_before_error_sum / 100.0 << " m"
         << "  滤波后 MAE = " << part2_after_error_sum / 100.0 << " m\n";

    if (response_start_n == -1) {
        cout << "阶跃响应延迟：未达到" << endl;
    }
    else {
        const double response_delay_s = (response_start_n - 200) / 100.0;
        cout << "首次连续达标起点n = " << response_start_n
             << "，阶跃响应延迟" << response_delay_s << " s" << endl;
    }

    return 0;
}
