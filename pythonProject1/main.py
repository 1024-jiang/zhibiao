import pandas as pd
import numpy as np
from scipy.signal import medfilt
import matplotlib.pyplot as plt


file_path = r"C:\Users\Administrator\Documents\syj_7_xieshi_data.csv"



def calculate_saccade_metrics():
    # 1. 加载数据
    # file_path = r"C:\Users\Administrator\Documents\syj_7_xieshi_data.csv"
    df = pd.read_csv(file_path)

    # 2. 筛选有效数据
    # 使用双眼注视点数据进行计算
    df_valid = df[df['bino_eye_valid'] == 1].copy()

    if len(df_valid) < 10:
        print("有效数据量不足，无法计算。")
        return

    # 3. 计算时间戳 (转换为秒)
    # 假设 timestamp 单位为纳秒 (ns)
    df_valid['time_s'] = df_valid['timestamp'] / 1e9          #纳秒换成秒
    dt = df_valid['time_s'].diff()                             #相邻行值的差

    # 4. 计算位移 (度)
    # 获取像素每度 (PPD) 的平均值
    ppd = (df_valid['left_eye_pixels_per_degree_x'] + df_valid['left_eye_pixels_per_degree_y']) / 2

    dx = df_valid['bino_eye_gaze_position_x'].diff()
    dy = df_valid['bino_eye_gaze_position_y'].diff()  # 计算相邻位置的位移量
    dist_px = np.sqrt(dx ** 2 + dy ** 2)
    dist_deg = dist_px / ppd  # 像素换算角度

    # 5. 计算瞬时速度 (deg/s)
    velocity = dist_deg / dt

    # 6. 数据平滑与过滤
    # 使用 5 帧窗口进行中值滤波以减少噪声影响
    velocity_smooth = velocity.rolling(window=5, center=True).median().dropna() # 取五个值中的中位数过滤突刺值

    # 7. 识别扫视片段并提取峰值
    threshold = 30.0  # 扫视起始速度阈值规定 (30 deg/s)
    max_limit = 1000.0  # 排除异常值 (如眨眼)

    peak_velocities = []
    current_saccade = []
    in_saccade = False

    for v in velocity_smooth:
        if v > threshold and v < max_limit:
            in_saccade = True
            current_saccade.append(v)           # 将处于扫视状态的帧的瞬时速度写入列表
        else:
            if in_saccade:
                if len(current_saccade) >= 3:  # 扫视通常持续至少几帧
                    peak_velocities.append(max(current_saccade))            # 将该扫视时间段的最大扫视速度写入peak_velocities
                current_saccade = []        # 列表清空
                in_saccade = False

    # 8. 输出结果
    if peak_velocities:
        mean_peak_vel = np.mean(peak_velocities)        # 所有扫视时间段峰值速度的平均值
        max_peak_vel = np.max(peak_velocities)          # 所有扫视时间短速度的最大值
        print(f"--- 扫视速度分析报告 ---")
        print(f"检测到的扫视次数: {len(peak_velocities)}")
        print(f"平均扫视峰值速度: {mean_peak_vel:.2f} deg/s")
        print(f"最大扫视峰值速度: {max_peak_vel:.2f} deg/s")
    else:
        print("未检测到明显的扫视行为。")


# 使用示例
calculate_saccade_metrics()



# def calculate_saccade_latency():  # 扫视潜伏期
#     # 1. 读取数据
#     # file_path = r"C:\Users\Administrator\Documents\syj_7_xieshi_data.csv"
#     df = pd.read_csv(file_path)
#     df_valid = df[df['bino_eye_valid'] == 1].copy()
#     # 2. 预处理：计算时间（秒）和速度 (deg/s)
#     # 计算采样间隔
#     df_valid['time_s'] = df_valid['timestamp'] / 1e9
#     dt = df_valid['time_s'].diff()
#
#     # 计算位移（度）
#     ppd = (df_valid['left_eye_pixels_per_degree_x'] + df_valid['right_eye_pixels_per_degree_x']) / 2
#     dx = df_valid['bino_eye_gaze_position_x'].diff()
#     dy = df_valid['bino_eye_gaze_position_y'].diff()   # 相邻位置的位移量
#     dist_deg = np.sqrt(dx ** 2 + dy ** 2) / ppd
#
#     # 计算速度并使用中值滤波平滑（窗口大小5）
#     raw_velocity = (dist_deg / dt).fillna(0)
#     # 使用 scipy 的 medfilt 处理数组
#     smooth_velocity = medfilt(raw_velocity.values, kernel_size=5)
#     df_valid['velocity'] = smooth_velocity
#
#     # 3. 提取触发事件 (Trigger > 0)
#     # 寻找 trigger 变化的时刻
#     trigger_indices = df_valid[df_valid['trigger'] > 0].index.tolist()
#
#     # 如果 trigger 是持续性的，只取起始点
#     actual_triggers = []
#     if trigger_indices:
#         actual_triggers.append(trigger_indices[0])
#         for i in range(1, len(trigger_indices)):
#             if trigger_indices[i] != trigger_indices[i - 1] + 1:
#                 actual_triggers.append(trigger_indices[i])
#
#     # 4. 计算每个触发后的潜伏期
#     latencies = []
#     velocity_threshold = 30.0  # 判定扫视开始的速度阈值
#     search_window_s = 0.6  # 触发后 600ms 内寻找扫视
#
#     for start_idx in actual_triggers:
#         t0 = df_valid.loc[start_idx, 'time_s']
#
#         # 定义搜索范围（从触发开始往后看）
#         search_range = df_valid.iloc[start_idx: start_idx + 200]  # 假设 200 帧内必有反应
#
#         saccade_start_time = None
#         for i, row in search_range.iterrows():
#             # 只有在有效数据且速度超过阈值时才判定
#             if row['bino_eye_valid'] == 1 and row['velocity'] > velocity_threshold:
#                 # 排除极短时间内的反应（小于80ms通常被视为预期性扫视，而非反应）
#                 if (row['time_s'] - t0) > 0.08:
#                     saccade_start_time = row['time_s']
#                     break
#
#         if saccade_start_time:
#             latency_ms = (saccade_start_time - t0) * 1000  # 转换为毫秒
#             if latency_ms < search_window_s * 1000:
#                 latencies.append(latency_ms)
#
#     # 5. 输出统计结果
#     if latencies:
#         print(f"--- 扫视潜伏期分析 ---")
#         print(f"有效触发次数: {len(actual_triggers)}")
#         print(f"成功捕获扫视次数: {len(latencies)}")
#         print(f"平均潜伏期: {np.mean(latencies):.2f} ms")
#         print(f"最短潜伏期: {np.min(latencies):.2f} ms")
#         print(f"最长潜伏期: {np.max(latencies):.2f} ms")
#     else:
#         print("未能在触发后检测到有效的扫视动作。")
#
#
# # 执行函数
# calculate_saccade_latency()


# '''扫视潜伏期一般表示为从图片开始呈现到眼睛扫视幅度超过阈值的时间间隔'''
def calculate_strabismus_latency():
    # 加载数据
    df = pd.read_csv(file_path)

    # 提取所有触发信号
    triggers = df[df['trigger'] > 0]['trigger'].unique()
    image_starts = sorted([t for t in triggers if t % 10 == 1])  # 取余操作，取个位数为1，表示图片开始呈现

    results = []

    # 位移阈值（像素），用于定义眼睛开始“反应”
    # 如果位移超过该值，则认为产生了扫视反应
    MOVEMENT_THRESHOLD = 30  # 离起始点偏移超过三十像素则认为发生了扫视

    for start_trig in image_starts:
        img_idx = start_trig // 10      # 触发图片的序号，商取整
        end_trig = img_idx * 10 + 2  # 图片结束触发值

        # 获取图片开始的时间戳
        start_row = df[df['trigger'] == start_trig]  # 开始时间对应的行
        if start_row.empty:
            continue
        start_time = start_row['timestamp'].iloc[0]     # 取开始列的第一作为图片呈现时间

        # 获取该图片的持续数据段（从 X1 到 X2）
        end_row = df[df['trigger'] == end_trig]
        if not end_row.empty:
            end_time = end_row['timestamp'].iloc[0]     # 图片结束呈现的时间
            segment = df[(df['timestamp'] >= start_time) & (df['timestamp'] <= end_time)].copy()        # 挑选出一个图片呈现开始到结束的眼动数据
        else:
            # 如果没有结束标志，取之后的所有数据
            segment = df[df['timestamp'] >= start_time].copy()

        if segment.empty:
            continue

        # 计算相对于起始点的位移 (使用双眼中心 gaze position)
        base_x = segment['bino_eye_gaze_position_x'].iloc[0]
        base_y = segment['bino_eye_gaze_position_y'].iloc[0]    # 起始眼睛凝视坐标

        segment['dist_from_start'] = np.sqrt(
            (segment['bino_eye_gaze_position_x'] - base_x) ** 2 +
            (segment['bino_eye_gaze_position_y'] - base_y) ** 2
        )           # 计算距离并将其填入

        # 寻找第一次超过阈值的时刻
        reaction_points = segment[segment['dist_from_start'] > MOVEMENT_THRESHOLD]

        if not reaction_points.empty:
            reaction_time = reaction_points['timestamp'].iloc[0]
            # 潜伏期 = (反应时间 - 开始时间)，假设时间戳单位是微秒，转换为毫秒
            latency_ms = (reaction_time - start_time) / 1000.0
        else:
            latency_ms = None  # 未检测到明显反应

        results.append({
            'Image_Index': img_idx,
            'Start_Trigger': start_trig,
            'Latency_ms': latency_ms
        })

    return pd.DataFrame(results)


# 执行计算
latency_df = calculate_strabismus_latency()
print("各图片斜视潜伏期计算结果：")
print(latency_df)

# 保存结果
latency_df.to_csv('strabismus_latency_results.csv', index=False)



def plot_velocity_and_events() :
    # 1. 加载并计算数据
    # file_path = r"C:\Users\Administrator\Documents\syj_7_xieshi_data.csv"
    df = pd.read_csv(file_path)
    df['time_s'] = (df['timestamp'] - df['timestamp'].iloc[0]) / 1e9
    dt = df['time_s'].diff()

    # 转换像素位移为度数位移 (PPD转换)
    ppd = (df['left_eye_pixels_per_degree_x'] + df['right_eye_pixels_per_degree_x']) / 2
    dx = df['bino_eye_gaze_position_x'].diff()
    dy = df['bino_eye_gaze_position_y'].diff()
    dist_deg = np.sqrt(dx ** 2 + dy ** 2) / ppd

    # 计算速度并进行中值滤波平滑处理
    velocity = (dist_deg / dt).fillna(0)
    velocity[velocity > 1200] = 0  # 剔除极端的异常噪点
    smooth_velocity = medfilt(velocity.values, kernel_size=5)
    df['velocity'] = smooth_velocity

    # 2. 识别 Trigger 时刻 (Trigger 信号从 0 变到 非0 的点)
    trigger_mask = (df['trigger'] > 0) & (df['trigger'].shift(1) == 0)
    trigger_times = df.loc[trigger_mask, 'time_s']

    # 3. 识别 Saccade Start (Trigger 后 80ms-600ms 内第一个速度 > 30 deg/s 的点)
    saccade_starts = []
    v_threshold = 30.0
    for t_time in trigger_times:
        # 在触发后的时间窗口内搜索
        future_df = df[(df['time_s'] > t_time + 0.08) & (df['time_s'] < t_time + 0.6)]
        candidates = future_df[future_df['velocity'] > v_threshold]
        if not candidates.empty:
            saccade_starts.append(candidates.iloc[0]['time_s'])

    # 4. 绘图
    plt.figure(figsize=(16, 6))

    # 绘制速度曲线
    plt.plot(df['time_s'], df['velocity'], color='gray', alpha=0.4, label='Gaze Velocity (deg/s)')

    # 标记 Trigger (红色虚线)
    for i, t in enumerate(trigger_times):
        plt.axvline(x=t, color='red', linestyle='--', alpha=0.6,
                    label='Trigger Start' if i == 0 else "")

    # 标记检测到的扫视起始点 (蓝色散点)
    if saccade_starts:
        plt.scatter(saccade_starts, [v_threshold] * len(saccade_starts),
                    color='blue', marker='o', s=40, zorder=5, label='Saccade Start')

    # 图形装饰
    plt.title('Eye Tracking: Velocity vs Time (with Trigger & Saccade Detection)')
    plt.xlabel('Time (seconds)')
    plt.ylabel('Velocity (deg/s)')
    plt.ylim(0, 800)  # 限制纵轴范围，方便观察扫视波峰
    plt.legend()
    plt.grid(True, which='both', linestyle=':', alpha=0.5)
    plt.tight_layout()

    plt.savefig('saccade_velocity_plot.png', dpi=300)
    print("曲线图已保存为: saccade_velocity_plot.png")


# 运行绘图
plot_velocity_and_events()