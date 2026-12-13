#include <windows.h>
#include "detector.h"
#include "video.h"
#include "distance_filter.h"
#include <filesystem>


int main(int argc,char *argv[]) {
    SetConsoleOutputCP(CP_UTF8);
    //输入路径：命令行优先，默认用项目内相对路径
    string imagePath;
    if (argc>1) {
        imagePath=argv[1];                       // argc大于1，用你传的图片/视频（argv[1]）
    }
    else {
        imagePath="images/outpost_frame.png";    // argc等于1，用默认图片
    }



    //------------------------------视频分支-----------------------------------------
     if (filesystem::path(imagePath).extension()==".avi") {
         const bool mask_enabled = argc>2 && string(argv[2])=="--mask";
         mask_enabled? cout << "屏蔽视频模式运行\n" : cout << "正常视频模式运行\n";
         return run_video(imagePath,mask_enabled);
     }

    //----------------------------距离滤波实验分支--------------------------------------
     if (imagePath=="--filter-test") {
         cout << "滤波实验运行\n";
         return run_filter_test();
     }

    //------------------------------静态图分支-----------------------------------------
    filesystem::create_directories("output");
         cout << "静态图模式运行\n";
         return run_image(imagePath);
}