from ulab import numpy as np
import os
import gc
import time
import cv2
import image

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

# Contour函数的预测精度
APPROX_RATIO = 0.02

# 矩形检测定义参数
MIN_AREA = 800
MAX_AREA = 6000000
MIN_RECT_WIDTH = 40
MIN_RECT_HEIGHT = 40



#!!!!!!!!!!!!!!!
def convert_lab_thresholds(openmv_thresholds):
    l_min, l_max, a_min, a_max, b_min, b_max = openmv_thresholds
    lower_bound = np.array([int(l_min * 2.55), int(a_min + 128), int(b_min + 128)])
    upper_bound = np.array([int(l_max * 2.55), int(a_max + 128), int(b_max + 128)])
    return lower_bound, upper_bound


# frame_drawn = cv2.cvtColor( cv2.COLOR_BGR2LAB)  # Convert RGB to BGR for OpenCV

# lower_bound = convert_lab_thresholds([32,49,19,0,0,11]) 
# upper_bound = convert_lab_thresholds([32,49,19,0,0,11])


lower_bound, upper_bound = convert_lab_thresholds([0, 100, 1, 50, 0, 127])



#!!!!!!!!!!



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
    if fill_ratio < 0.82:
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


               #!!!!!!!!!!!!!!!
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                        
            lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
            red_slayer = cv2.inRange(lab, lower_bound, upper_bound)
            #red_slayer = cv2.dilate(red_slayer, kernel, iterations=1)
            #red_slayer = cv2.morphologyEx(red_slayer, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))
            
            # edges[red_slayer > 0] = 0
            
            not_red_mask = cv2.bitwise_not(red_slayer)
           
            
                      
                        #!!!!!!!!!!!!!!!
            




            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            not_red_mask = cv2.bitwise_not(red_slayer)
            gray = cv2.bitwise_and(gray, not_red_mask)  # 红圈位置变纯黑，其他不变

            # 4. 此时再做模糊和 Canny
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
                # cv2.line(frame, (img_center_x, img_center_y), (center_x, center_y), (0, 255, 255), 2)
                cv2.putText(frame, "Center:(%d,%d)" % (center_x, center_y),
                            (max(center_x - 80, 10), max(center_y - 12, 20)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
                cv2.putText(frame, "Offset:(%d,%d)" % (offset_x, offset_y),
                            (30, 145),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            fps = clock.fps()
            cv2.putText(frame, "FPS: %.1f" % fps, (30, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (128, 26, 255), 2)
            # cv2.putText(frame,
            #             "Rectangles:%d Area:%d-%d Size>%dx%d" % (
            #                 rect_count, MIN_AREA, MAX_AREA, MIN_RECT_WIDTH, MIN_RECT_HEIGHT
            #             ),
            #             (30, 110),
            #             cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)

            if DEBUG_VIEW == "COLOR":
             show_np = cv2.resize(frame, (LCD_WIDTH, LCD_HEIGHT))
             show_img = image.Image(LCD_WIDTH, LCD_HEIGHT, image.RGB888,
                           alloc=image.ALLOC_REF, data=show_np)
            
            if DEBUG_VIEW == "GRAY":
             show_np = cv2.resize(gray, (LCD_WIDTH, LCD_HEIGHT))
             show_img = image.Image(LCD_WIDTH, LCD_HEIGHT, image.GRAYSCALE,
                           alloc=image.ALLOC_REF, data=show_np)
            if DEBUG_VIEW == "BLUR":
             show_np = cv2.resize(blur, (LCD_WIDTH, LCD_HEIGHT))
             show_img = image.Image(LCD_WIDTH, LCD_HEIGHT, image.GRAYSCALE,
                           alloc=image.ALLOC_REF, data=show_np)
            if DEBUG_VIEW == "EDGES":
             show_np = cv2.resize(edges, (LCD_WIDTH, LCD_HEIGHT))
             show_img = image.Image(LCD_WIDTH, LCD_HEIGHT, image.GRAYSCALE,
                           alloc=image.ALLOC_REF, data=show_np)
            if DEBUG_VIEW == "MASK":
                # if COLOR_FILTER_ENABLE:
                #     show_np = cv2.resize(mask, (LCD_WIDTH, LCD_HEIGHT))
                #     show_img = image.Image(LCD_WIDTH, LCD_HEIGHT, image.GRAYSCALE,
                #                alloc=image.ALLOC_REF, data=show_np)
                # else:
                 show_np = cv2.resize(frame, (LCD_WIDTH, LCD_HEIGHT))
                 show_img = image.Image(LCD_WIDTH, LCD_HEIGHT, image.RGB888,
                               alloc=image.ALLOC_REF, data=show_np)

            Display.show_image(show_img)




            # # 为了铺满 800x480 LCD，这里把 640x480 放大显示
            # show_np = cv2.resize(frame, (LCD_WIDTH, LCD_HEIGHT))
            # show_img = image.Image(LCD_WIDTH, LCD_HEIGHT, image.RGB888,
            #                        alloc=image.ALLOC_REF, data=show_np)

            # Display.show_image(show_img)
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
