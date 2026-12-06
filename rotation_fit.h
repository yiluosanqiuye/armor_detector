#pragma once

#include <vector>
#include <opencv2/opencv.hpp>

// 存放拟合所需的观测数据
struct Observation {
    int frame_id;
    cv::Vec3d position;  // 相机坐标系下的三维位置
    int candidate_id;
    double reprojection_error;
};

// 拟合点分组
struct HeightRangeGroup {
    std::vector<int>        frames_id;
    std::vector<double>     angles;
    std::vector<cv::Vec3d>  positions;
};

// 保存同一次轨迹拟合得到的参数和误差
struct RotationFit {
    double    omega;      // 角速度（rad/s）
    double    angle;      // 参考帧的参照角（rad）
    cv::Vec3d center;     // 拟合圆心（m）
    double    rmse;       // 三维位置均方根误差（m）
};


// PCA估轴
bool pca(const std::vector<cv::Vec3d> &middle_ty_positions,
         cv::Vec3d &aver_position,
         cv::Vec3d &fit_axis_u,
         cv::Vec3d &fit_axis_v,
         cv::Vec3d &fit_axis_w);


// 旋转拟合主流程函数
int rotation_fit(
    const std::vector<Observation> &observations,
    double fps,
    const cv::Vec3d &average_position,
    const cv::Vec3d &axis_u,
    const cv::Vec3d &axis_v,
    const cv::Vec3d &axis_w,
    RotationFit &result,
    int current_frame_id,
    int &group_idx,
    std::vector<int> &candidate_groups,
    double &last_omega);