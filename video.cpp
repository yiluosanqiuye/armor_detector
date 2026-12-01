#include "video.h"
#include "detector.h"
#include "pose.h"

#include <opencv2/opencv.hpp>
#include <iostream>
#include <fstream>
#include <sstream>
#include <algorithm>
#include <iomanip>

using namespace std;
using namespace cv;


// 视频基本属性
struct Video {
    int    width       = 0;
    int    height      = 0;
    double fps         = 0.0;
    int    frame_count = 0;
};


// 视频位姿统计（跨帧累计）
struct VideoPoseStats {

    double tz_min            = 1e9;
    double tz_max            = -1e9;
    double tz_sum            = 0.0;

    int    pnp_ok            = 0;
    int    pnp_fail          = 0;

    int    processed_frames  = 0;
    int    frames_with_armor = 0;
    int    total_armors      = 0;

    // 统计位姿数据（一个候选）
    void update_pose_stats(const Pose &p);

    // 统计视频数据（一帧）
    void update_video_stats(int candidate_count,int frame_id);

    // 打印汇总
    void print_information() const;
};


// 候选对象
struct Candidate {
    int   frame_id=-1;
    int   candidate_id=-1;
    Armor armor;
    Pose  pose;

    Candidate(){};
    Candidate(int f,int c,Armor a,Pose p):frame_id(f),candidate_id(c),armor(a),pose(p){}
};


// 装甲板组排序
bool armor_center_cmp(const Armor &a,const Armor &b) {
    //中心点从左到右排序
    if ( a.center.x != b.center.x) {
        return a.center.x < b.center.x;
    }
    else {
        return a.center.y < b.center.y;
    }
}

//-----------------------------------------主流程函数----------------------------------------------


// 打开视频
static bool open_video(VideoCapture &cap, const string &path) {
    cap.open(path, CAP_FFMPEG);

    if (!cap.isOpened()) {
        cerr << "FFmpeg 后端打不开，尝试默认后端..." << endl;
        cap.open(path);

        if (!cap.isOpened()) {
            cerr << "视频打开失败：" << path << endl;

            //还是打开失败，那就打印当前OpenCV支持的视频后端，方便排查
            string information = getBuildInformation();
            size_t position = information.find("Video I/O");

            if (position != string::npos) {
                cerr << endl;
                cerr << "当前OpenCV的视频后端：" << endl;
                cerr << information.substr(position, 200) << endl;
            }
            return false;
        }
    }
    return true;
}


// 读取视频属性
static Video read_video_information(VideoCapture &cap) {
    Video video;

    video.width       = (int)cap.get(CAP_PROP_FRAME_WIDTH);
    video.height      = (int)cap.get(CAP_PROP_FRAME_HEIGHT);
    video.fps         =      cap.get(CAP_PROP_FPS);
    video.frame_count = (int)cap.get(CAP_PROP_FRAME_COUNT);

    //读不到时回退到默认值
    if (video.width <= 0 || video.height <= 0) {
        video.width  = 1280;
        video.height = 1024;
        cerr << "警告：宽高读取失败，回退 1280x1024" << endl;
    }
    if (video.fps <= 0) {
        video.fps = 120.0;
        cerr << "警告：fps 读取失败，回退 120" << endl;
    }
    return video;
}


// 打印视频属性
static void print_video_information(const string &path, const Video &video) {
    cout << left << "视频路径：" << path << endl;
    cout << "----------------------------视频属性--------------------------------" << endl;
    cout << setw(18) << "width"       << video.width       << endl;
    cout << setw(18) << "height"      << video.height      << endl;
    cout << setw(18) << "fps"         << video.fps         << endl;
    cout << setw(18) << "frame_count" << video.frame_count << endl;
    cout << right << endl;
}


// 创建csv文件
static bool create_csv(ofstream &pose_log_csv,ofstream &observations_csv,ofstream &states_csv) {
    // 打开文件
    if (!pose_log_csv.is_open()) {
        cerr << "无法创建 output/pose_log.csv\n";
        return false;
    }
    if (!observations_csv.is_open()) {
        cerr << "无法创建 output/observations.csv\n";
        return false;
    }

    if (!states_csv.is_open()) {
        cerr << "无法创建 output/states.csv\n";
        return false;
    }

    // 写逐帧位姿日志的表头
    pose_log_csv << "frame_id,time_s,candidate_id,detect_valid,pnp_valid,"
           "tx_m,ty_m,tz_m,distance_m,rx_rad,ry_rad,rz_rad,reprojection_error_px"
        << endl;
    pose_log_csv << fixed << setprecision(6);

    // 写观测表的表头
    observations_csv
        << "frame_id,time_s,candidate_id,"
           "corner0_u_px,corner0_v_px,corner1_u_px,corner1_v_px,"
           "corner2_u_px,corner2_v_px,corner3_u_px,corner3_v_px,"
           "center_u_px,center_v_px,plate_id,pnp_valid,"
           "tvec_x_m,tvec_y_m,tvec_z_m,reprojection_error_px,"
           "used_for_state,used_for_distance_filter,"
           "distance_raw_m,distance_filtered_m,reason\n";
    observations_csv << fixed << setprecision(6);

    // 写逐帧状态表的表头
    states_csv
        << "frame_id,time_s,state_status,segment_id,primary_plate_id,"
           "rotation_center_x_m,rotation_center_y_m,rotation_center_z_m,"
           "axis_x,axis_y,axis_z,theta_rad,omega_rad_s\n";
    states_csv << fixed << setprecision(6);


    return true;
}


// 统计位姿数据
void VideoPoseStats:: update_pose_stats(const Pose &p) {
    if (p.valid==false) {
        pnp_fail++;
    }
    else {
        pnp_ok++;
        double tz = p.tvec[2];
        tz_min = min(tz_min, tz);
        tz_max = max(tz_max, tz);
        tz_sum += tz;
    }
}


// 在图上标注候选板编号
static void draw_candidate_id(Mat &canva, const Armor &armor, int candidate_id) {
    putText(canva,
            "#" + to_string(candidate_id),
            Point(armor.center.x - 8, armor.corners[0].y - 8),
            FONT_HERSHEY_SIMPLEX, 0.6, Scalar(0, 255, 255), 2);
}


// 在图上标注位姿信息
static void draw_information_panel(Mat &canva, int frame_id, const Video &video,
                                  const vector<Candidate> &candidates) {

    const int x      = 16;      // 左边距
    const int y0     = 34;      // 第一行字的纵坐标
    const int line_h = 26;      // 行距

    int y = y0;                 // 当前行的纵坐标

    //第一行————帧号和时间
    {
        ostringstream oss;
        oss << "frame " << frame_id << "    t = "
            << fixed << setprecision(2) << (frame_id / video.fps) << " s";

        putText(canva, oss.str(), Point(x, y),
                FONT_HERSHEY_SIMPLEX, 0.55, Scalar(230, 230, 230), 1, LINE_AA);

        y += line_h;
    }

    //第二行————候选数量
    putText(canva,
            "candidates: " + to_string((int)candidates.size()),
            Point(x, y),
            FONT_HERSHEY_SIMPLEX, 0.55, Scalar(230, 230, 230), 1, LINE_AA);

    y += line_h;

    //第三行————编号+状态+距离
    for (const auto& c:candidates) {
        const Armor &armor = c.armor;
        const Pose  &pose  = c.pose;

        string text;
        Scalar color;

        //检测失败（四角点不可用）
        if (armor.valid == false) {
            text  = "#" + to_string(c.candidate_id) + "   DET FAIL";
            color = Scalar(0, 0, 255);
        }
        //检测和位姿解算都成功
        else if (pose.valid == true) {
            ostringstream oss;
            oss << "#" << c.candidate_id << "   PnP OK   distance = "
                << fixed << setprecision(2) << pose.distance << " m";
            text  = oss.str();
            color = Scalar(0, 255, 0);
        }
        //检测成功但位姿解算失败
        else {
            text  = "#" + to_string(c.candidate_id) + "   PnP FAIL";
            color = Scalar(0, 0, 255);
        }

        putText(canva, text, Point(x, y),
                FONT_HERSHEY_SIMPLEX, 0.55, color, 1, LINE_AA);

        y += line_h;
    }
}


// 画重投影效果图
static void draw_reproject_compare(Mat &canva,const Candidate &c){
    //原图像角点用红色实心点显示，重投影角点用绿色空心圈显示
    for (int i=0;i<4;i++) {
        circle(canva,c.armor.corners[i],2,Scalar(0,0,255),-1);
        circle(canva,c.pose.reproject_corners[i],5,Scalar(0,255,0),1);
    }

}


// 打印粗略深度核对数据
static void print_depth_comparison(int frame_id,const Candidate &c) {

    double top_corners_px    =norm(c.armor.corners[0]-c.armor.corners[1]);
    double bottom_corners_px =norm(c.armor.corners[3]-c.armor.corners[2]);
    double armor_width_px    =(top_corners_px+bottom_corners_px)/2;
    const double rough_tz_m  = 1781.053454 * 0.135 / armor_width_px;

    cout << "---------------------粗略深度核对---------------------------" << endl;
    cout << left << "帧号-" << frame_id << '\n'
         << setw(18) << "armor_width_px" << armor_width_px << '\n'
         << setw(18) << "rough_tz_m"     << rough_tz_m     << '\n'
         << setw(18) << "pnp_tz_m"       << c.pose.tvec[2] << '\n'
         << right;
    cout << endl;
}


// 做敏感性实验
static void pose_sensitivity_test(int frame_id,const Candidate &c) {
    // 定义扰动后的角点组
    auto perturbed_corners = c.armor.corners;
    perturbed_corners[0].x += 2.0f;

    const Pose& original_pose   = c.pose;
    const Pose  perturbed_pose = estimate_pose(perturbed_corners);

    if (perturbed_pose.valid==false) {
        cerr <<  "敏感性实验：角点0向右偏移2px 后，未得到有效位姿，跳过本次对比。" << endl;
        return;
    }

    cout << endl;
    cout << "-------------------敏感性实验-------------------------" << endl;
    cout << "帧号-" << frame_id << endl;
    cout << left
         << setw(28) << "tz (m)" << setw(8) << original_pose.tvec[2]
         << " -> " << setw(18) << perturbed_pose.tvec[2]
         << "变化 " << perturbed_pose.tvec[2] - original_pose.tvec[2] << '\n'
         << setw(28) << "distance (m)" << setw(8) << original_pose.distance
         << " -> " << setw(18) << perturbed_pose.distance
         << "变化 " << perturbed_pose.distance - original_pose.distance << '\n'
         << setw(28) << "reproject_error (px)" << setw(8) << original_pose.reproject_error
         << " -> " << setw(18) << perturbed_pose.reproject_error
         << "变化 "  << perturbed_pose.reproject_error - original_pose.reproject_error << '\n';
    cout << right << endl;

}


// 统计视频数据
void VideoPoseStats::update_video_stats(int candidate_count,int frame_id) {
    if (candidate_count > 0) {
        frames_with_armor++;
        total_armors += candidate_count;
    }
    processed_frames=frame_id+1;
}



// 打印汇总
void VideoPoseStats::print_information() const{
    cout << "=========================" << endl;
    cout << "总帧数     " << processed_frames << endl;
    cout << "有检出的帧  " << frames_with_armor << endl;
    cout << "装甲板总数  " << total_armors << endl;

    if (processed_frames > 0) {
        cout << "检出率     "
             << (100.0 * frames_with_armor / processed_frames) << " %" << endl;
    }

    cout << endl;
    cout << "位姿解算成功: " << pnp_ok   << " 次" << endl;
    cout << "位姿解算失败: " << pnp_fail << " 次" << endl;

    if (pnp_ok > 0) {
        cout << "tz 范围: " << tz_min << " ~ " << tz_max
             << " 米，平均 " << tz_sum / pnp_ok << " 米" << endl;
    }
}


//------------------------------------处理单帧图像函数-----------------------------------------

//处理后返回这一帧的候选数量
static int process_frame(Mat &frame, int frame_id,vector<Candidate> &candidates_history,const Video &video,
                         ofstream &pose_log_csv,ofstream &observations_csv,ofstream &states_csv,
                         VideoPoseStats &stats, Mat &canva) {

    //检测
    vector<Armor> armors = detect_armors(frame);
    sort(armors.begin(),armors.end(),armor_center_cmp);       // 将装甲板按中心点位置排序，以便编号

    canva = frame.clone();

    vector<Candidate> candidates;

    //没有候选————写一行空记录
    if (armors.empty()) {
        pose_log_csv << frame_id << "," << (frame_id / video.fps) << ",,0,0,,,,,,,," << endl;
        states_csv   << frame_id << ',' << (frame_id / video.fps)
                     << ',' << "no_observation" << ",,,,,,,,,,\n";
        draw_information_panel(canva, frame_id, video, candidates);
        return 0;
    }

    Photo photo;
    bool have_pose_valid=false;

    for (const Armor &armor : armors) {

        int detect_ok = armor.valid ? 1 : 0;           //检测装甲板是否有效（四角点是否可用）

        //解算位姿（有效才解算————位姿有效必定装甲板有效，但装甲板有效不一定位姿有效）
        Pose pose;
        if (detect_ok == 1) {
            pose = estimate_pose(armor.corners);
            if (pose.valid==true) have_pose_valid=true;
            stats.update_pose_stats(pose);
        }

        //打包成候选（只要有候选装甲板就连同位姿存入候选（无论装甲板有效与否））
        Candidate candidate(frame_id,candidates.size(),armor,pose);
        candidates.push_back(candidate);

        //检查重投影误差
        if (pose.valid==true&&pose.reproject_error>0.50) {
            cerr << "警告：" << "帧号-" << frame_id << "  candidate-#" << candidate.candidate_id
            << "重投影误差" << pose.reproject_error << "px，超过 0.50 px，请复核角点。" << endl;
        }

        //画框+标号
        photo.draw_armor(canva, armor);
        draw_candidate_id(canva, armor, candidate.candidate_id);

        //写入CSV（observations_csv一个候选写一次，states_csv一帧写一次）
        pose_log_csv << frame_id << "," << (frame_id / video.fps) << ","    // 1.pose_log_csv
                     << candidate.candidate_id << "," << detect_ok << ",";

        if (detect_ok == true && pose.valid == true) {
            pose_log_csv << "1,"
                << pose.tvec[0] << "," << pose.tvec[1] << "," << pose.tvec[2] << ","
                << pose.distance << ","
                << pose.rvec[0] << "," << pose.rvec[1] << "," << pose.rvec[2] << ","
                << pose.reproject_error
                << endl;
        }
        else {
            pose_log_csv << "0,,,,,,,," << endl;
        }



        observations_csv << frame_id << ',' << (frame_id / video.fps)      // 2.observations_csv
                 << ',' << candidate.candidate_id;

        for (const auto &corner : armor.corners) {
            observations_csv << ',' << corner.x << ',' << corner.y;
        }
        observations_csv << ',' << armor.center.x << ',' << armor.center.y
                 << ",unknown," << (pose.valid==true ? 1 : 0);

        if (pose.valid==true) {
            observations_csv << ',' << pose.tvec[0] << ',' << pose.tvec[1] << ',' << pose.tvec[2]
                             << ',' << pose.reproject_error;
        }
        else{
            observations_csv << ",,,,";
        }

        observations_csv << ",0,0,";  // 暂未参与状态估计或距离滤波

        if(pose.valid==true) {
            observations_csv << pose.distance;
        }

        observations_csv << ",,";    // 滤波距离留空,下面写reason
        if(armor.valid==false) {
            observations_csv << "invalid_corners";
        }
        else if(pose.valid==false) {
            observations_csv << "invalid_pose";
        }
        else{
            observations_csv << "plate_unknown";
        }
        observations_csv << '\n';

    }


    const string state_status = have_pose_valid==true? "association_uncertain":"no_observation";
    states_csv << frame_id << ',' << (frame_id / video.fps)             // 3.states_csv
               << ',' << state_status << ",,,,,,,,,,\n";


    // 画信息面板
    draw_information_panel(canva, frame_id, video, candidates);

    // 画重投影误差效果图、打印粗略深度核对数据
    if (frame_id%333==0) {
        Mat reproject_canva=canva.clone();
        bool have_valid_pose=false;

        for (const auto& c:candidates) {
            if (c.pose.valid==false) {
                continue;
            }
            have_valid_pose=true;
            // 位姿有效才操作
            draw_reproject_compare(reproject_canva,c);
            print_depth_comparison(frame_id,c);
        }
        // 保存重投影误差效果图
        if (have_valid_pose==true) {
            imwrite("output/reproject_"+to_string(frame_id)+".png",reproject_canva);
        }
    }

    // 做敏感性实验
    if (frame_id == 0 || frame_id == 2331 || frame_id == 3330) {
        for (const auto &c:candidates) {
            if (c.pose.valid==false) {
                continue;
            }
            pose_sensitivity_test(frame_id,c);
        }
    }

    // 将候选组装进历史候选，并返回本帧的候选数
    candidates_history.insert(candidates_history.end(),candidates.begin(), candidates.end());
    return (int)candidates.size();
}


// --------------------------------------处理视频函数----------------------------------------------
static int process_video(VideoCapture &cap,Video &video,VideoWriter &video_writer,
                ofstream &pose_log_csv,ofstream &observations_csv,ofstream &states_csv,VideoPoseStats &stats) {

    const int MAX_DEBUG_FRAMES = 0;      // 调试用：只跑前N帧，0=跑全部

    Mat frame, canva;
    int frame_id = 0;
    vector<Candidate> candidates_history;

    while (cap.read(frame)) {
        if (MAX_DEBUG_FRAMES > 0 && frame_id >= MAX_DEBUG_FRAMES) {
            break;                                               // 正常退出
        }

        if (frame.empty()) {
            cerr << "读到空帧，frame_id = " << frame_id << endl;   // 空帧退出
            break;
        }

        if (frame.cols!=1280||frame.rows!=1024) {
            cerr << "帧 " << frame_id << " 的尺寸为 "<< frame.cols << " × " << frame.rows
                 << "，与标定尺寸 1280 × 1024 不符，停止位姿解算。" << endl;
            return 1;
        }

        //处理这一帧（检测、位姿统计、画框、写入CSV、位姿解算验证），获得返回候选数量
        int candidate_count = process_frame(frame, frame_id, candidates_history,video,
            pose_log_csv,observations_csv, states_csv,stats, canva);

        //每333帧存一张结果图，以便检查
        if (frame_id % 333 == 0) {
            string name = "frame_" + to_string(frame_id) + ".png";
            imwrite("output/" + name, canva);
            cout << endl;
            cout << "存图 " << name << "（候选 " << candidate_count << " 个）" << endl;
            cout << endl;
        }

        //把该帧写出到结果视频上
        video_writer.write(canva);

        //更新视频统计数据
        stats.update_video_stats(candidate_count,frame_id);

        frame_id++;
    }

    // 判断视频是否提前结束
    const bool reached_debug_limit = MAX_DEBUG_FRAMES > 0 && frame_id >= MAX_DEBUG_FRAMES;
    if (!reached_debug_limit && video.frame_count>0 && frame_id<video.frame_count) {
        cerr << "视频疑似提前结束，报告帧数 " << video.frame_count
             << "，实际处理帧数 " << frame_id << "。" << endl;

        if (frame_id > 0) {
            cerr << "最后成功处理的帧号为 " << frame_id - 1 << "。" << endl;
        }
        else {
            cerr << "没有成功处理任何帧。" << endl;
        }
    }

    return 0;
}

// ---------------------------------------视频主流程------------------------------------------------
int run_video(const string &path) {

    // 1.打开视频
    VideoCapture cap;
    if (!open_video(cap, path)) {
        return 1;
    }


    // 2.读取并打印属性
    Video video = read_video_information(cap);
    print_video_information(path, video);


    // 3.创建输出视频和csv文件
    string out_path = "output/result.mp4";
    VideoWriter video_writer(out_path,VideoWriter::fourcc('m', 'p', '4', 'v'),video.fps,Size(video.width, video.height));
    
    if (!video_writer.isOpened()) {
        cerr << "输出视频创建失败：" << out_path << endl;
        return 1;
    }
    cout << "输出视频：" << out_path << endl;
    cout << endl;


    ofstream pose_log_csv("output/pose_log.csv");
    ofstream observations_csv("output/observations.csv");
    ofstream states_csv("output/states.csv");
    if (create_csv(pose_log_csv, observations_csv,states_csv)==false) {
        return 1;
    }


    // 4.处理视频
    VideoPoseStats stats;
    if (process_video(cap, video,video_writer,
        pose_log_csv,observations_csv,states_csv,stats) != 0) {
        return 1;
    }


    // 5.打印统计结果
    stats.print_information();
    video_writer.release();
    pose_log_csv.close();
    cout << "逐帧数据：output/pose_log.csv" << endl;


    return 0;
}