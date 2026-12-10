
import time, os, sys, gc
from machine import Pin
from media.sensor import *     # 摄像头接口 / Camera interface
from media.display import *    # 显示接口 / Display interface
from media.media import *      # 媒体资源管理器 / Media manager
import _thread
import cv_lite                 # cv_lite扩展模块 / cv_lite extension (C bindings)
import ulab.numpy as np        # MicroPython NumPy类库


# ========== 配置区 ==========
PICTURE_WIDTH = 400
PICTURE_HEIGHT = 240
DISPLAY_MODE = "LCD"  # "VIRT" / "LCD" / "HDMI"
canny_thresh1      = 50        # Canny 边缘检测低阈值 / Canny low threshold
canny_thresh2      = 150       # Canny 边缘检测高阈值 / Canny high threshold
approx_epsilon     = 0.04      # 多边形拟合精度比例（越小拟合越精确）/ Polygon approximation accuracy
area_min_ratio     = 0.001     # 最小面积比例（相对于图像总面积）/ Min area ratio
max_angle_cos      = 0.3       # 最大角度余弦（越小越接近矩形）/ Max cosine of angle between edges
gaussian_blur_size = 5        
image_shape = [480, 640]  


if DISPLAY_MODE == "VIRT":
    DISPLAY_WIDTH, DISPLAY_HEIGHT = ALIGN_UP(1920, 16), 1080
elif DISPLAY_MODE == "LCD":
    DISPLAY_WIDTH, DISPLAY_HEIGHT = 640, 480
elif DISPLAY_MODE == "HDMI":
    DISPLAY_WIDTH, DISPLAY_HEIGHT = 1920, 1080

def init_sensor():
    sensor = Sensor(id=2)
    sensor.reset()
    sensor.set_framesize(width=PICTURE_WIDTH, height=PICTURE_HEIGHT, chn=CAM_CHN_ID_0)
    sensor.set_pixformat(Sensor.RGB565, chn=CAM_CHN_ID_0)
    return sensor

def init_display():
    if DISPLAY_MODE == "VIRT":
        Display.init(Display.VIRT, width=DISPLAY_WIDTH, height=DISPLAY_HEIGHT, fps=60)
    elif DISPLAY_MODE == "LCD":
        Display.init(Display.ST7701, width=DISPLAY_WIDTH, height=DISPLAY_HEIGHT, to_ide=True, fps=60);

    elif DISPLAY_MODE == "HDMI":
        Display.init(Display.LT9611, width=DISPLAY_WIDTH, height=DISPLAY_HEIGHT, to_ide=True)

sensor = None








try:
    sensor = init_sensor()
    init_display()
    MediaManager.init()
    sensor.run()

    clock = time.clock()

    while True:
        clock.tick()
        os.exitpoint()


        img = sensor.snapshot()

        img_np = img.to_numpy_ref()
        img = cv_lite.grayscale_find_rectangles(
        image_shape, img_np,
        canny_thresh1, canny_thresh2,
        approx_epsilon,
        area_min_ratio,
        max_angle_cos,
        gaussian_blur_size
    )



        
        
        imggray = img.to_grayscale(copy=True) #先写上copy=true
    
        imggray = imggray.binary([(67,102)])

        rects = imggray.find_rects(threshold=3000)

        for rect in rects:
            corner = rect.corners()
            # [[x1, y1], [x2, y2], [x3, y3], [x4, y4]]
            img.draw_line(corner[2][0], corner[2][1], corner[1][0], corner[1][1], color=(0, 0,255), thickness=3)
            img.draw_line(corner[0][0], corner[0][1], corner[1][0], corner[1][1], color=(0, 0,255), thickness=3)
            img.draw_line(corner[2][0], corner[2][1], corner[3][0], corner[3][1], color=(0, 0,255), thickness=3)
            img.draw_line(corner[0][0], corner[0][1], corner[3][0], corner[3][1], color=(0, 0,255), thickness=3)

        img.draw_string_advanced(
            10, 10, 24, "fps: {}".format(clock.fps()),
            color=(255, 0, 0), scale=1, thickness=1
        )
        img.compressed_for_ide();
        Display.show_image(img)
        print("fps: {}".format(clock.fps()))
except KeyboardInterrupt as e:
    print("用户中断: ", e)
except Exception as e:
    print(f"发生错误: {e}")
finally:
     if isinstance(sensor, Sensor):
        sensor.stop()
        Display.deinit()
        os.exitpoint(os.EXITPOINT_ENABLE_SLEEP)
        time.sleep_ms(100)
        MediaManager.deinit()

# 几个让代码更稳的小技巧
# snapshot() 判空：虽然例程没写，但更稳妥的做法是 img = sensor.snapshot() 后检查 if img:
#
# 防止极少数情况下返回 None 导致崩溃。

# find_circles 提速：如果帧率偏低，优先设置 r_min / r_max 限定半径范围，
# 以及用 roi 限定检测区域，这两个参数对性能影响最直接。

# threshold 从高往低调：先设 4000 左右，确保只检测到“确信”的圆，再逐步降低，
# 找到稳定检测与误检之间的平衡点。

# 显示偏移：x_offset / y_offset 的计算只在采集分辨率与屏幕分辨率不一致时需要。
# 如果两者相同（比如都设 640×480），偏移量就是 0，show_image 不传 x/y 也行
