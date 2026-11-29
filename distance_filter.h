#pragma once

#include <vector>

class DistanceFilter {
public:
    double update(double distance);

private:
    std::vector<double> distances;
    double distance_filter;
};

// 距离滤波测试主流程
int run_filter_test();