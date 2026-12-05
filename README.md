# RoboMaster 前哨站装甲板检测与位姿解算

用 C++17 和 OpenCV 检测前哨站的装甲板。程序从两根灯条提取有序四角点，再逐帧解算装甲板相对相机的位置和朝向。

[构建与运行](#构建与运行) · [检测与位姿流程](#从图像到位姿) · [第二阶段验收](#第二阶段验收) · [第三阶段验收](#第三阶段验收)

## 视频演示

![前哨站视频中的装甲板检测框和候选编号](output/result_demo.gif)

| 材料 | 内容 |
| --- | --- |
| [完整标注视频](output/result.mp4) | 4210 帧，1280×1024，约 120 fps |
| [逐帧位姿 CSV](output/pose_log.csv) | 候选编号、检测和解算状态、位姿、距离与重投影误差 |

## 构建与运行

本项目在 Windows 上使用 **CLion、MinGW、CMake 3.16+ 和 OpenCV 4.12.0** 构建。视频读取优先使用 FFmpeg 后端。

1. 用 CLion 打开项目根目录，在 [CMakeLists.txt](CMakeLists.txt) 中把 `OpenCV_DIR` 指向本机的 OpenCV 安装目录。OpenCV 库应与项目使用的工具链匹配。
2. 在运行配置的 `PATH` 中加入 OpenCV DLL 和相应运行时库的目录。当前环境使用 `D:\opencv_work\build\install\x64\mingw\bin` 和 `D:\msys64\mingw64\bin`。
3. 构建后，从项目根目录运行。下例使用 CLion 的 `cmake-build-debug` 构建目录。

```powershell
# 静态图检测。弹窗获得焦点后按任意键结束
.\cmake-build-debug\armor_detector.exe images/outpost_frame.png

# 逐帧检测和位姿解算
.\cmake-build-debug\armor_detector.exe videos/outpost.avi
```

入口按小写 `.avi` 扩展名选择视频流程。省略参数时读取 `images/outpost_frame.png`。输出写到工作目录下的 `output/`。

## 从图像到位姿

| 阶段 | 当前实现 |
| --- | --- |
| 提取灯条 | 灰度化、模糊和亮度阈值生成掩膜，用竖向闭运算补断口，再按轮廓面积和长宽比筛选。HSV 色相辅助判断颜色。 |
| 构造候选 | 按颜色兼容、灯条长度、倾角、上下偏差和相对间距配对。用两根灯条的顶点求旋转外接矩形，再生成左上、右上、右下、左下四个角点。 |
| 逐帧解算 | 视频保留原始像素坐标。候选按中心 `x`、再按 `y` 排序并在帧内编号。角点有效时调用 `solvePnP()`。 |
| 核对与输出 | 用 `projectPoints()` 把四个模型点投回图像，取四组对应点的平均像素距离。逐帧写 CSV 和标注视频，按间隔保存验证图。 |

入口、检测、位姿解算和视频流程分别在 [main.cpp](main.cpp)、[detector.cpp](detector.cpp)、[pose.cpp](pose.cpp) 和 [video.cpp](video.cpp)。

## 坐标与输出

装甲板模型以板中心为原点，尺寸为 **0.135 m × 0.056 m**。模型四角顺序与检测一致。相机坐标系的 `x` 向右、`y` 向下、`z` 向前。当前相机参数对应原始的 `1280×1024` 视频帧。完整参数以 [pose.cpp](pose.cpp) 为准。

```text
K = [[1781.053454, 0, 510.5751561],
     [0, 1781.686873, 472.9735763],
     [0, 0, 1]]
D = [-0.04420740074, -0.1081537096, -0.0006506219039,
      0.0002357380215, 0.466737247]
```

- `tvec` 表示装甲板中心相对相机光心的三维位置，单位为米。`tz` 是沿光轴的深度，`distance` 是中心到光心的直线距离。
- `rvec` 是罗德里格斯旋转向量。向量方向表示旋转轴，模长表示旋转角，单位为弧度。
- `detect_valid` 表示角点是否可用，`pnp_valid` 表示是否得到有效位姿。一帧中每个候选各占一行，无候选帧也保留帧号和时间。无有效位姿时，CSV 的位姿和误差字段留空。

| 输出 | 用途 |
| --- | --- |
| [静态图结果](output/result.png)、[掩膜](output/target_mask.png)和[灯条图](output/lights.png) | 检查静态图的分割、配对和角点顺序 |
| `output/result.mp4` | MPEG-4 Part 2（`mp4v`）标注视频，显示帧号、候选编号、状态和距离 |
| `output/pose_log.csv` | 按帧复核有效状态、位置、朝向和平均重投影误差 |
| `output/reproject_*.png` | 对照检测角点（红色实心点）和重投影角点（绿色空心圈） |

## 第二阶段验收

指定视频共 **4210 帧**，其中 **1719 帧**检出候选。对这些候选的 PnP 解算成功 **1719 次**、失败 **0 次**。完整标注视频可以解码全部 4210 帧，分辨率为 **1280×1024**，帧率约 **119.998 fps**。

角点横移 2 像素的实验中，有两帧的重投影误差变小，深度仍偏移约 2.5 cm。复核深度时还要结合角点质量和成像条件。固定阈值和双灯条配对会受到光照、侧视和遮挡影响。

- [第二阶段验收记录](docs/验收记录.md)包含五帧重投影验证、三帧深度核对、敏感性实验、可信度判据和回归结果。
- [问题记录](docs/问题记录.md)汇总两阶段的故障现象、排查过程和修复结果。
- [第一阶段测试截图](docs/问题记录.md#第一阶段测试截图)记录静态图正常运行、无候选和读图失败。

## 第三阶段验收

### 复现运行

在 CLion 中按前面的环境配置构建 C++17 和 OpenCV 版本。全片验收用 Release 构建。在 Windows CMD 中运行下列命令。将 `EXE` 改为本机生成的 Release 可执行文件路径，并为每轮复跑选择一个新的 `CHECK` 目录。

```cmd
set "PROJECT=D:\CLION\armor_detector"
set "EXE=%PROJECT%\cmake-build-release\armor_detector.exe"
set "VIDEO=%PROJECT%\videos\outpost.avi"
set "CHECK=%PROJECT%\verification\rerun-01"
set "PATH=D:\opencv_work\build\install\x64\mingw\bin;D:\msys64\mingw64\bin;%PATH%"
mkdir "%CHECK%\normal" "%CHECK%\masked" "%CHECK%\filter"
cd /d "%CHECK%\normal"
"%EXE%" "%VIDEO%" > run.log 2>&1
cd /d "%CHECK%\masked"
"%EXE%" "%VIDEO%" --mask > run.log 2>&1
cd /d "%CHECK%\filter"
"%EXE%" --filter-test > run.log 2>&1
```

正常和屏蔽模式各生成 `output/result.mp4`、`output/observations.csv` 和 `output/states.csv`。观测表每个候选一行，状态表每个解码帧一行。屏蔽模式在进入检测和估计前跳过第 1200～1259 帧的观测，保留帧号和时间。人工测试生成 `output/filter_test.csv`。

### 当前实现

- **质量检查。** 使用检测角点执行 PnP，要求解算成功、位姿各分量有限且深度为正。四角点的平均重投影误差超过 0.50 px 时打印复核提示，程序仍保留通过位姿有效性检查的观测。
- **板号和相位。** 对相机 Y 坐标在 `[0.33, 0.45) m` 的有效位置做 PCA 估计旋转轴，以轴向投影高于 `0.05 m`、低于 `−0.05 m`、其余分别标记 `plus`、`minus`、`middle`。主板取当前帧中重投影误差最小的参与候选，误差相同取较小的候选编号。正式运行固定使用先前离线对照后选定的相位映射，`plus` 为 `−2π/3`，`minus` 为 `+2π/3`，`middle` 为 `0`。发布版本没有在初始化时重新比较两种映射。
- **初始化与状态更新。** 每组至少 10 个观测、三组合计跨度至少 0.5 秒，各组连续展开角跨度至少 90°。拟合使用本估计段起点到当前帧的观测，PCA 累积此前的中组点。角速度在 `−5` 到 `+5 rad/s` 以 `0.25 rad/s` 粗搜，再以最优粗搜值为中心，左右各搜 13 档、每档 `0.01 rad/s`。每档按 `5°` 间隔搜索参考角、估计圆心，按三维位置 RMSE 选取结果。内部以视频第 0 帧为计时基准。距离最近的 `valid` 超过 1 秒时，从新的有效观测重新收集，下一段首次输出 `valid` 时增加段号。
- **距离滤波。** 视频按物理板分别保留最近 5 个有效距离样本，首个样本直接作为输出，之后每次向窗口中位数移动差值的 20%。缺测时该候选的滤波距离留空。100 Hz 人工测试使用同样的窗口和系数。

### 结果和提交材料

| 项目 | 本次结果 | 文件 |
| --- | --- | --- |
| 正常运行 | 4210 帧，1713 帧 `valid`，有效率 40.69%。1713 条参与观测的三维残差中位数为 7.56 cm。 | [正常输出](verification/acceptance-20261205-235904-116112/normal/output/) |
| 屏蔽运行 | 60 帧均为 `masked`。第 1260 帧恢复 `valid`，恢复延迟 0 秒，沿用第 0 段。 | [屏蔽输出](verification/acceptance-20261205-235904-116112/masked/output/) · [逐帧对照表](verification/acceptance-20261205-235904-116112/mask-comparison-1080-1379.csv) |
| 距离滤波 | 人工测试 601 点，两段 MAE 和异常点误差均下降，阶跃延迟 0.11 秒。 | [滤波测试](verification/acceptance-20261205-235904-116112/filter/output/filter_test.csv) · [中层板距离曲线](docs/media/middle-plate-distance-filter.png) |
| 换板示例 | 同段相邻 `valid` 的主板变化有 40 次，最短间隔约 0.442 秒。本次未取得满足 0.10 秒要求的样例。对照图和投影图作为补充材料。 | [验收记录](docs/验收记录.md#第三阶段换板样例检查) |

提交源码、`CMakeLists.txt`、本说明和表中结果。开发期间使用 Codex 辅助理解题目、讨论实现、检查源码、运行程序并整理验收数据与图表。
