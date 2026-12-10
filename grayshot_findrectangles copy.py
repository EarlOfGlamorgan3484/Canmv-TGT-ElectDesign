
import time, os, sys, gc
from machine import Pin
from media.sensor import *     # 摄像头接口 / Camera interface
from media.display import *    # 显示接口 / Display interface
from media.media import *      # 媒体资源管理器 / Media manager
import _thread
import cv_lite                 # cv_lite扩展模块 / cv_lite extension (C bindings)
import ulab.numpy as np        # MicroPython NumPy类库

 
from media.sensor import *
from media.display import *
from media.media import *
 
# 摄像头处理分辨率
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
 
# LCD 分辨率
LCD_WIDTH = 800
LCD_HEIGHT = 480
 
# 常见 LCD：ST7701
# 如果你的屏不是这个，改成对应面板类型，比如 Display.NT35516 / Display.GC9503
DISPLAY_TYPE = Display.ST7701
 
# Canny thresholds
CANNY_LOW = 50
CANNY_HIGH = 150
 
# Contour approximation accuracy
APPROX_RATIO = 0.02
 
# Rectangle filter
MIN_AREA = 800
MAX_AREA = 60000
MIN_RECT_WIDTH = 40
MIN_RECT_HEIGHT = 40


canny_thresh1      = 50        # Canny 边缘检测低阈值 / Canny low threshold
canny_thresh2      = 150       # Canny 边缘检测高阈值 / Canny high threshold
approx_epsilon     = 0.04      # 多边形拟合精度比例（越小拟合越精确）/ Polygon approximation accuracy
area_min_ratio     = 0.001     # 最小面积比例（相对于图像总面积）/ Min area ratio
max_angle_cos      = 0.3       # 最大角度余弦（越小越接近矩形）/ Max cosine of angle between edges
gaussian_blur_size = 5         

 
 
def is_target_rectangle(approx, area):
    x, y, w, h = cv2.boundingRect(approx)
    if w <= 0 or h <= 0:
        return False
 
    if w < MIN_RECT_WIDTH or h < MIN_RECT_HEIGHT:
        return False
 
    if area < MIN_AREA or area > MAX_AREA:
        return False
 
    rect_area = w * h
    if rect_area <= 0:
        return False
 
    fill_ratio = area / rect_area
    if fill_ratio < 0.50:
        return False
 
    return True
 
 
def main():
    sensor = None
    clock = time.clock()
 
    try:
        os.exitpoint(os.EXITPOINT_ENABLE)
 
        sensor = Sensor(width=1280, height=960, fps=90)
        sensor.reset()
        sensor.set_framesize(width=FRAME_WIDTH, height=FRAME_HEIGHT)
        sensor.set_pixformat(Sensor.RGB888)
 
        Display.init(DISPLAY_TYPE, width=LCD_WIDTH, height=LCD_HEIGHT, to_ide=True)
        MediaManager.init()
 
        sensor.run()
        time.sleep(0.5)
 
        while True:
            os.exitpoint()
            clock.tick()
 
            img = sensor.snapshot()
            frame = img.to_numpy_ref()
 
            # 检测用灰度图
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            blur = cv2.GaussianBlur(gray, (5, 5), 0)
            edges = cv2.Canny(blur, CANNY_LOW, CANNY_HIGH)
 
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
 
            rect_count = 0
            best_area = 0
            best_pts = None
            best_rect = None
 
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area < MIN_AREA or area > MAX_AREA:
                    continue
 
                epsilon = APPROX_RATIO * cv2.arcLength(cnt, True)
                approx = cv2.approxPolyDP(cnt, epsilon, True)
 
                if len(approx) != 4:
                    continue
 
                if not is_target_rectangle(approx, area):
                    continue
 
                if area > best_area:
                    best_area = area
                    best_pts = approx
                    best_rect = cv2.boundingRect(approx)
 
            if best_pts is not None:
                rect_count = 1
                cv2.drawContours(frame, [best_pts], -1, (0, 255, 0), 2)
 
                x, y, rw, rh = best_rect
                center_x = x + rw // 2
                center_y = y + rh // 2
                img_center_x = FRAME_WIDTH // 2
                img_center_y = FRAME_HEIGHT // 2
                offset_x = center_x - img_center_x
                offset_y = center_y - img_center_y
 
                cv2.circle(frame, (center_x, center_y), 6, (0, 0, 255), -1)
                cv2.line(frame, (img_center_x, img_center_y), (center_x, center_y), (0, 255, 255), 2)
                cv2.putText(frame, "Center:(%d,%d)" % (center_x, center_y),
                            (max(center_x - 80, 10), max(center_y - 12, 20)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
                cv2.putText(frame, "Offset:(%d,%d)" % (offset_x, offset_y),
                            (30, 145),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
 
            fps = clock.fps()
            cv2.putText(frame, "FPS: %.1f" % fps, (30, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
            cv2.putText(frame,
                        "Rectangles:%d Area:%d-%d Size>%dx%d" % (
                            rect_count, MIN_AREA, MAX_AREA, MIN_RECT_WIDTH, MIN_RECT_HEIGHT
                        ),
                        (30, 110),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
 
            # 为了铺满 800x480 LCD，这里把 640x480 放大显示
            show_np = cv2.resize(frame, (LCD_WIDTH, LCD_HEIGHT))
            show_img = image.Image(LCD_WIDTH, LCD_HEIGHT, image.RGB888,
                                   alloc=image.ALLOC_REF, data=show_np)
 
            Display.show_image(show_img)
            gc.collect()
 
    except KeyboardInterrupt:
        print("user stop")
    except BaseException as e:
        print("Exception:", e)
    finally:
        if isinstance(sensor, Sensor):
            sensor.stop()
        Display.deinit()
        os.exitpoint(os.EXITPOINT_ENABLE_SLEEP)
        time.sleep_ms(100)
        MediaManager.deinit()
 
 
if __name__ == "__main__":
    main()