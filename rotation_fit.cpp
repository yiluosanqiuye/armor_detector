#include "rotation_fit.h"

using namespace cv;
using namespace std;

// PCA估轴
bool pca(const vector<Vec3d> &middle_ty_positions,Vec3d &aver_position,
                Vec3d &fit_axis_u, Vec3d &fit_axis_v, Vec3d &fit_axis_w) {

    if (middle_ty_positions.size()<3) {                      // 至少收集三个点才能确定一个平面
        cerr << "点数过少，拟合失败" << endl;
        return false;
    }

    // 1.获取平均位置点
    Vec3d sum_positions(0.0,0.0,0.0);
    for (const Vec3d &position : middle_ty_positions) {
        sum_positions += position;
    }
    aver_position = sum_positions / static_cast<double>(middle_ty_positions.size());

    // 2.获取协方差矩阵（反映点云分布情况）
    Matx33d covariance = Matx33d::zeros();
    for (const Vec3d &position : middle_ty_positions) {
        // delta反映该点相对平均位置点的偏移情况
        const Vec3d delta = position - aver_position;
        for (int i=0;i<3;i++) {
            for (int j=0;j<3;j++) {
                covariance(i,j) += delta[i] * delta[j];
            }
        }
    }
    covariance /= static_cast<double>(middle_ty_positions.size());

    // 3.构建拟合坐标系
    Mat eigenvalues, eigenvectors;
    // 用eigen函数求出协方差矩阵的特征值（反映方差）和特征向量组（正交基向量）
    if (eigen(Mat(covariance),eigenvalues,eigenvectors)==true)
    {
        // 三个特征向量依据特征值（反映方差或者说点云宽度）从大到小排序，构成拟合新直角坐标系的u、v、w轴的单位向量
        // 原平均位置点是新坐标系（uvw坐标系）下的原点
        Vec3d axis_u(eigenvectors.at<double>(0,0),     // u轴
                           eigenvectors.at<double>(0,1),
                           eigenvectors.at<double>(0,2));
        Vec3d axis_v(eigenvectors.at<double>(1,0),     // v轴
                           eigenvectors.at<double>(1,1),
                           eigenvectors.at<double>(1,2));
        Vec3d axis_w(eigenvectors.at<double>(2,0),     // w轴
                           eigenvectors.at<double>(2,1),
                           eigenvectors.at<double>(2,2));

        // 按约定统一旋转轴朝向
        for (int i : {1,0,2}) {          // 依次检查法向量的y、x、z分量值
            if (abs(axis_w[i])>1e-6) {   // 若其大于阈值1e-6且为正则将整个法向量反向
                if (axis_w[i]>0) {
                    axis_w = -axis_w;
                }
                break;                   // 朝向统一，直接退出
            }
        }

        fit_axis_u = axis_u;
        fit_axis_v = axis_v;
        fit_axis_w = axis_w;
        return true;
    }
    return false;
}


// 计算从圆心到板中心的位移（需提供板的旋转角）
static Vec3d calculate_offset(const Vec3d &axis_w,const Vec3d &e0, const Vec3d &e90,double theta, double height) {
    const double radius = 0.275;

    // 沿旋转轴移动到板所在的高度
    const Vec3d height_offset = height * axis_w;

    // 在这一层的旋转平面内，分别沿e0和e90移动
    const Vec3d e0_offset  = radius * cos(theta) * e0;
    const Vec3d e90_offset = radius * sin(theta) * e90;

    // 三次移动相加，即是偏移位移
    return height_offset + e0_offset + e90_offset;
}


// 位置预测
static Vec3d predict_position(const Vec3d &center,const Vec3d &axis_w,const Vec3d &e0,const Vec3d &e90,
                              double theta, double height) {
    // 将圆心坐标加上相对位移，得到板中心的相机坐标
    const Vec3d predict_position = center + calculate_offset(axis_w, e0, e90, theta, height);
    return predict_position;
}


// 拟合圆心（需提供参考帧对应的参照角）
static bool fit_center(const HeightRangeGroup (&groups)[3],const Vec3d &axis_w, const Vec3d &e0, const Vec3d &e90,
                       double fps, int reference_frame, double reference_angle, double omega,Vec3d &fitted_center) {

    const string group_names[]        = {"轴向高组","轴向中组","轴向低组"};
    const double group_heights[]       = {0.102, 0.0, -0.102};
    const double group_phase_offsets[] = {-2.0 * CV_PI / 3.0, 0.0, 2.0 * CV_PI / 3.0};

    Vec3d sum_center(0.0, 0.0, 0.0);
    int  point_count = 0;

    for (int i = 0; i < 3; i++) {
        const auto &group = groups[i];

        for (int j = 0; j < group.frames_id.size(); j++) {
            // 从参考帧的参照角推算当前帧观测的角度，再加上这组的相位偏移
            const double delta_seconds = (group.frames_id[j] - reference_frame) / fps;
            const double theta = reference_angle + omega * delta_seconds + group_phase_offsets[i];
            const Vec3d offset = calculate_offset(axis_w, e0, e90, theta, group_heights[i]);

            // 观测位置减去相对位移，得到这个点估出的圆心（逆用位置预测函数的原理）
            Vec3d center =  group.positions[j] - offset;
            sum_center += center;
            point_count++;
        }
    }

    if (point_count == 0) {
        return false;
    }

    // 所有观测点估出的圆心取平均
    fitted_center = sum_center / point_count;
    return true;
}


// 计算RMSE
static double calculate_position_rmse(const HeightRangeGroup (&groups)[3],const Vec3d &center,const Vec3d &axis_w,
    const Vec3d &e0, const Vec3d &e90,double fps, int reference_frame, double reference_angle,double omega)
{
    const string group_names[]        = {"轴向高组","轴向中组","轴向低组"};
    const double group_heights[]      = {0.102, 0.0, -0.102};
    const double group_phase_offset[] = {-2.0 * CV_PI / 3.0 , 0 , 2.0 * CV_PI / 3.0};

    double sum_squared_error = 0.0;
    int    point_count = 0;

    for (int i = 0; i < 3; i++) {
        const auto &group = groups[i];

        for (int j = 0; j < group.frames_id.size(); j++) {
            // 用拟合参数预测该点位置
            const double delta_seconds = (group.frames_id[j] - reference_frame) / fps;
            const double theta = reference_angle + omega * delta_seconds + group_phase_offset[i];
            const Vec3d predicted_position = predict_position(center, axis_w, e0, e90, theta, group_heights[i]);

            // 计算预测位置与观测位置之前的误差
            const Vec3d error = predicted_position - group.positions[j];
            sum_squared_error += error.dot(error);
            point_count++;
        }
    }

    // 计算拟合的均方根误差（rmse）
    double rmse = sqrt(sum_squared_error / point_count);
    return rmse;
}


// 寻找最佳参照角并对应圆心（需提供角速度）
static RotationFit search_reference_angle(const HeightRangeGroup (&groups)[3],const Vec3d &axis_w, const Vec3d &e0,
                                   const Vec3d &e90,double fps, int reference_frame,double omega) {

    // 先用0°拟合，建立比较基准。
    RotationFit best{omega, 0.0, Vec3d{}, 0.0};

    fit_center(groups, axis_w, e0, e90, fps, reference_frame,best.angle, omega, best.center);

    best.rmse = calculate_position_rmse(groups, best.center, axis_w, e0, e90,
                                        fps, reference_frame,best.angle, omega);

    // 0°已经算过了，从5°开始，每次换角度都重新拟合圆心
    for (int deg = 5; deg < 360; deg += 5) {
        const double angle = deg * CV_PI / 180.0;
        Vec3d center;
        fit_center(groups, axis_w, e0, e90, fps, reference_frame,
                   angle, omega, center);

        const double rmse = calculate_position_rmse(
            groups, center, axis_w, e0, e90, fps, reference_frame,angle, omega);

        if (rmse < best.rmse) {
            best = RotationFit{omega, angle, center, rmse};
        }
    }

    return best;
}


// 寻找最佳角速度（需提供初建立的角速度）
 RotationFit search_best_omega(const HeightRangeGroup (&groups)[3],const Vec3d &axis_w,
    const Vec3d &e0, const Vec3d &e90,double fps, int reference_frame, double initial_omega,
    double omega_step, int steps_each_side)
{
    // 先试试 initial_omega，作为比较基准。
    RotationFit best_fit = search_reference_angle(groups, axis_w, e0, e90, fps, reference_frame, initial_omega);

    // 以 initial_omega 为中心，左右各试 steps_each_side 档，相邻两档相差 omega_step（rad/s）。
    for (int step = -steps_each_side; step <= steps_each_side; ++step) {
        if (step == 0) {
            continue;
        }

        const double omega = initial_omega + step * omega_step;

        // 每个候选转速都重新拟合参考角和圆心，再比较 RMSE。
        const RotationFit trial = search_reference_angle(
            groups, axis_w, e0, e90, fps, reference_frame, omega);

        if (trial.rmse < best_fit.rmse) {
            best_fit = trial;
        }
    }

    return best_fit;
}


// 点的坐标转换（xyz->uvw）
static Vec3d xyz_to_uvw(const Vec3d &position_xyz,const Vec3d &aver_position,
                        const Vec3d &axis_u,const Vec3d &axis_v,const Vec3d &axis_w) {
    const Vec3d delta  = position_xyz - aver_position;
    // 将偏移向量与各轴单位向量点乘（dot）得到其位置投影
    Vec3d position_uvw = Vec3d(delta.dot(axis_u),delta.dot(axis_v),delta.dot(axis_w));
    return position_uvw;
}


// 点的坐标转换（uvw->xyz）
static Vec3d uvw_to_xyz(const Vec3d &position_uvw,const Vec3d &aver_position,
                        const Vec3d &axis_u,const Vec3d &axis_v,const Vec3d &axis_w) {
    // 从原点出发向三个方向各自三步
    Vec3d position_xyz=aver_position
                      +position_uvw[0] * axis_u
                      +position_uvw[1] * axis_v
                      +position_uvw[2] * axis_w;
    return position_xyz;
}


// ---------------------------------旋转拟合主流程函数--------------------------------------------

int rotation_fit(const vector<Observation> &observations,double fps,const Vec3d &average_position,
                 const Vec3d &axis_u,const Vec3d &axis_v, const Vec3d &axis_w,RotationFit &result,
                 int current_frame_id,int &group_idx,vector<int> &candidate_groups,double &last_omega) {

    // 统一旋转角
    const Vec3d camera_x(1.0, 0.0, 0.0);
    Vec3d e0 = camera_x - axis_w * camera_x.dot(axis_w); // 旋转起始轴（X方向在旋转平面里的投影）

    if (norm(e0) < 1e-6) {                               // 若投影太小，改用Z方向投影
        const Vec3d camera_z(0.0, 0.0, 1.0);
        e0 = camera_z - axis_w * camera_z.dot(axis_w);
    }
    e0 /= norm(e0);                         // 单位化
    const Vec3d e90 = axis_w.cross(e0);     // 旋转+90度基准

    // 分组
    const string group_names[] = {"轴向高组","轴向中组","轴向低组"};
    HeightRangeGroup groups[3];

    group_idx = -1;                                   // 当前帧选中的组号（-1表示未分组）
    const Observation *best_observation = nullptr;    // 当前帧最好观测候选

    for (const auto &observation : observations) {
        // 统一高度
        const Vec3d &position    = observation.position;
        const Vec3d position_uvw = xyz_to_uvw(position, average_position, axis_u, axis_v, axis_w);
        const double height      = position_uvw[2];

        // 下标 0、1、2 分别对应高、中、低组
        int group_index;
        if (height > 0.05) {
            group_index = 0;
        }
        else if (height < -0.05) {
            group_index = 2;
        }
        else {
            group_index = 1;
        }

        // 收集该组信息
        auto &group = groups[group_index];
        group.frames_id.push_back(observation.frame_id);
        group.positions.push_back(position);


        // 确定组号
        if (observation.frame_id == current_frame_id) {
            // 每个候选都记录自己的组号，下面再从中挑主候选
            candidate_groups[observation.candidate_id] = group_index;
            // 只从当前帧选，有多个候选选重投影误差小的，重投影误差相同时，选编号较小的候选来决定组号
            if (best_observation == nullptr ||
                observation.reprojection_error < best_observation->reprojection_error ||
                (observation.reprojection_error == best_observation->reprojection_error &&
                 observation.candidate_id < best_observation->candidate_id))
            {
                best_observation = &observation;
                group_idx = group_index;
                 }
        }
    }

    // a————高、中、低组各至少有10个观测，才开始搜索拟合参数

    cout << "高/中/低组点数："
    << groups[0].frames_id.size() << " / "
    << groups[1].frames_id.size() << " / "
    << groups[2].frames_id.size() << '\n';

    for (const auto &group : groups) {
        if (group.frames_id.size() < 10) {
            cerr << "点数过少，拟合失败" << endl;
            return 1;
        }
    }


    // b————三组合计的观测时间跨度至少为0.5秒，才开始搜索拟合参数。

    // 以中组首尾帧为初值，再遍历三组找出整个拟合窗口的首尾帧。
    int first_frame = groups[1].frames_id.front();
    int last_frame  = groups[1].frames_id.back();

    for (const auto &group : groups) {
        first_frame = min(first_frame, group.frames_id.front());
        last_frame  = max(last_frame, group.frames_id.back());
    }

    const double duration = (last_frame - first_frame) / fps;
    if (duration < 0.5) {
        cerr << "观测时间太短，拟合失败" << endl;
        return 1;
    }


    // 三组观测已收集完，用全部观测搜索最佳拟合参数（寻找最佳角速度同时会得到最佳的参考角和拟合圆心）
    const int reference_frame = 0;       // 参考帧默认为0帧

    // 以0为搜索中心，在-5 到 +5 rad/s 内粗搜，每隔 0.25 rad/s 试一档，整个过程只粗搜一次
    if (last_omega == 0.0) {
        const RotationFit coarse = search_best_omega(
        groups, axis_w, e0, e90, fps, reference_frame,
        0.0, 0.25, 20);
        last_omega = coarse.omega;
    }

    // 在上一个角速度结果左右各0.03 rad/s 内细搜，每隔 0.01 rad/s 试一档
    const RotationFit fit = search_best_omega(
        groups, axis_w, e0, e90, fps, reference_frame,
        last_omega, 0.01, 3);

    cout << "拟合角速度：" << fit.omega                 << " rad/s\n"
         << "拟合圆心："   << fit.center                << "（m）\n"
         //<< "拟合参考角：" << fit.angle * 180/CV_PI     << " 度\n"
         << "RMSE："     << fit.rmse * 100.0          << " cm\n";


    // 用这次拟合出的圆心，把各组观测位置转换成角度。
    for (auto &group : groups) {
        for (const Vec3d &position : group.positions) {
            const Vec3d offset = position - fit.center;
            group.angles.push_back(atan2(offset.dot(e90), offset.dot(e0)));
        }
    }

    // 计算旋转展开跨度和角速度
    bool  all_spans_ok = true;
    for (int i=0;i<3;i++)
    {
        if (!groups[i].angles.empty()) {
            double current_angle   = groups[i].angles.front();
            double min_angle       = current_angle;
            double max_angle       = current_angle;
            double max_span        = max_angle-min_angle;

            // 计算旋转展开跨度
            for (int j = 1; j < groups[i].angles.size(); j++) {
                if (groups[i].frames_id[j] - groups[i].frames_id[j-1] == 1)
                {
                    double delta = groups[i].angles[j] - groups[i].angles[j-1];

                    if (delta > CV_PI) {              // 假设相邻两次观测之间实际转动不到半圈，atan2会在±π处跳变。
                        delta -= 2.0 * CV_PI;         // 加减2π以修复旋转角的正负对计算delta的影响
                    }
                    if (delta < -CV_PI) {
                        delta += 2.0 * CV_PI;
                    }

                    current_angle += delta;                         // 当前展开后的角度

                    if (current_angle < min_angle) {
                        min_angle = current_angle;
                    }
                    if (current_angle > max_angle) {
                        max_angle = current_angle;
                    }

                    const double span = max_angle - min_angle;      // 寻找最大跨度
                    if (span > max_span) {
                        max_span = span;
                    }

                }
                else {                                              // 遇到断帧重新算跨度
                    current_angle = groups[i].angles[j];
                    min_angle = max_angle = current_angle;
                }

            }

            if (max_span < CV_PI / 2.0) {            // 只有有一组跨度小于90度就视为拟合无效
                all_spans_ok = false;
            }


        }

    }

    // c————有一组跨度小于90度,则继续初始化
    if (!all_spans_ok) {
        cerr << "有组的展开角跨度不足 90 度，继续初始化" << endl;
        return 1;
    }

    result = fit;
    return 0;  // 本次拟合通过点数、时长和跨度检查
}

