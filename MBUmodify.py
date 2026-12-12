import os
import gc
import time
import cv2
import image
from ulab import numpy as np

from media.sensor import *
from media.display import *
from media.media import *

# 调试显示模式："COLOR" / "GRAY" / "BLUR" / "EDGES" / "MASK"
DEBUG_VIEW = "EDGES"

# 摄像头和LCD处理分辨率
FRAME_WIDTH = 800
FRAME_HEIGHT = 480
LCD_WIDTH = 800
LCD_HEIGHT = 480

DISPLAY_TYPE = Display.ST7701

CANNY_LOW = 50
CANNY_HIGH = 150

MORPH_OPEN_ENABLE = True
MORPH_KERNEL_SIZE = 3

# Contour函数的预测精度
APPROX_RATIO = 0.02

# 矩形检测定义参数
MIN_AREA = 800
MAX_AREA = 6000000
MIN_RECT_WIDTH = 40
MIN_RECT_HEIGHT = 40

MIN_FILL_RATIO = 0.50
ASPECT_RATIO_MIN = 0.2
ASPECT_RATIO_MAX = 5.0



def convert_lab_thresholds(openmv_thresholds):
    l_min, l_max, a_min, a_max, b_min, b_max = openmv_thresholds
    lower_bound = np.array([int(l_min * 2.55), int(a_min + 128), int(b_min + 128)])
    upper_bound = np.array([int(l_max * 2.55), int(a_max + 128), int(b_max + 128)])
    return lower_bound, upper_bound




# lower_bound = convert_lab_thresholds([12,24,-7,5,-8,8]) 
# upper_bound = convert_lab_thresholds([12,24,-7,5,-8,8])
lower_, upper_= convert_lab_thresholds([12, 24, -7, 5, -8, 8])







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
    if fill_ratio < MIN_FILL_RATIO:
        return False

    aspect_ratio = w / float(h)
    if aspect_ratio < ASPECT_RATIO_MIN or aspect_ratio > ASPECT_RATIO_MAX:
        return False

    return True


def main():
    sensor = None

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

        kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT, (MORPH_KERNEL_SIZE, MORPH_KERNEL_SIZE)
        )

        frame_cnt = 0
        GC_INTERVAL = 100  # ← 修复 1：初始化
        fps_time = time.ticks_ms()
        fps_frame_cnt = 0

        while True:
            os.exitpoint()

            img = sensor.snapshot()
            frame = img.to_numpy_ref()

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            blur = cv2.GaussianBlur(gray, (5, 5), 0)

            if MORPH_OPEN_ENABLE:                      # ← 修复 3：先开运算
                blur = cv2.morphologyEx(blur, cv2.MORPH_OPEN, kernel)

            edges = cv2.Canny(blur, CANNY_LOW, CANNY_HIGH)   # ← 再 Canny

            contours, _ = cv2.findContours(
                edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )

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
                cv2.line(frame, (img_center_x, img_center_y),
                         (center_x, center_y), (0, 255, 255), 2)
                cv2.putText(frame, "Center:(%d,%d)" % (center_x, center_y),
                            (max(center_x - 80, 10), max(center_y - 12, 20)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
                cv2.putText(frame, "Offset:(%d,%d)" % (offset_x, offset_y),
                            (30, 145),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            # FPS 统计（替代废弃的 time.clock）
            fps_frame_cnt += 1
            now = time.ticks_ms()
            if time.ticks_diff(now, fps_time) >= 1000:
                fps = fps_frame_cnt
                fps_frame_cnt = 0
                fps_time = now
                cv2.putText(frame, "FPS: %.1f" % fps, (30, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (128, 26, 255), 2)

            # ← 修复 2：用 frame（ndarray）包装，不是 img（Image 对象）
            show_img = image.Image(FRAME_WIDTH, FRAME_HEIGHT, image.RGB888,
                                   alloc=image.ALLOC_REF, data=frame)
            Display.show_image(show_img)

            frame_cnt += 1
            if frame_cnt >= GC_INTERVAL:
                frame_cnt = 0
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
