import time, os, gc, sys
from media.sensor import *
from media.display import *
from media.media import *
import cv2
from ulab import numpy as np

DETECT_WIDTH  = 320
DETECT_HEIGHT = 240

sensor = None

def init_camera():
    global sensor
    sensor = Sensor(width=1280, height=960, fps=90)
    sensor.reset()
    sensor.set_framesize(width=DETECT_WIDTH, height=DETECT_HEIGHT)
    sensor.set_pixformat(Sensor.RGB888)
    # sensor.run()
    time.sleep(0.5)
    return sensor

def convert_lab_thresholds(openmv_thresholds):
    l_min, l_max, a_min, a_max, b_min, b_max = openmv_thresholds
    lower_bound = np.array([int(l_min * 2.55), int(a_min + 128), int(b_min + 128)])
    upper_bound = np.array([int(l_max * 2.55), int(a_max + 128), int(b_max + 128)])
    return lower_bound, upper_bound




# lower_bound = convert_lab_thresholds([12,24,-7,5,-8,8]) 
# upper_bound = convert_lab_thresholds([12,24,-7,5,-8,8])
lower_, upper_= convert_lab_thresholds([12, 24, -7, 5, -8, 8])




def find_rectangles(img_np):
    """检测矩形轮廓并绘制"""
    gray = cv2.cvtColor(img_np, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    binary = cv2.adaptiveThreshold( blurred,255,
                                    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                    cv2.THRESH_BINARY_INV, 11, 2)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    rect_count = 0
    min_area = 300

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue

        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.03 * peri, True)

        if len(approx) == 4:
            cv2.drawContours(img_np, [approx], -1, (0, 255, 0), 3)
            x, y, w, h = cv2.boundingRect(cnt)
            cv2.rectangle(img_np, (x, y), (x + w, y + h), (0, 0, 255), 2)
            cv2.putText(img_np, f"{w}x{h}", (x, y - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
            rect_count += 1

    return rect_count

def main():
    sensor = init_camera()
    Display.init(Display.ST7701, width=800, height=480, to_ide=True)
    MediaManager.init()
    sensor.run()





    fps_time = time.ticks_ms()
    frame_cnt = 0
    n=0


    try:
        while True:
            img = sensor.snapshot()
            img_np = img.to_numpy_ref()
            # n = find_rectangles(img_np)
            # gc.collect()
            frame_drawn = img_np.copy()  # Create a copy of the image to draw on
            frame_drawn = cv2.cvtColor(frame_drawn, cv2.COLOR_BGR2LAB)  # Convert RGB to BGR for OpenCV
            frame_drawn = cv2.inRange(frame_drawn, lower_, upper_)  # Apply color thresholding

            
            # kernel = np.ones((5, 5), np.uint8)
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
            frame_drawn = cv2.morphologyEx(frame_drawn, cv2.MORPH_OPEN, kernel)
            frame_drawn = cv2.morphologyEx(frame_drawn, cv2.MORPH_CLOSE, kernel)
            
                    # 检测边缘
            frame_drawn = cv2.Canny(frame_drawn, 50, 150)
            
                    # 检测多边形轮廓点，每个闭合轮廓的点放在一个cnt里面，最后组合为多维列表
            contours, _ = cv2.findContours(frame_drawn, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            
                    # 遍历每一个封闭图形
            for cnt in contours:
                        # 计算面积
                        area = cv2.contourArea(cnt)
            
                        # 我们都矩形很大，太小的当然就不符合要求了
                        if area < 2000:
                            continue
                        
                        # 计算周长
                        perimeter = cv2.arcLength(cnt, True)
            
                        # 拟合多边形，得到顶点多维列表
                        approx = cv2.approxPolyDP(cnt, 0.02 * perimeter, True)
            
                        # 矩形只有四个顶点，多余的也不行
                        if not len(approx) == 4:
                            continue
            
                        # 拿到4个顶点的坐标
                        p_0 = approx[0][0] # [796,344]
                        p_1 = approx[1][0] # [796,344]
                        p_2 = approx[2][0] # [796,344]
                        p_3 = approx[3][0] # [796,344]
            
            
                        # 画线
                        cv2.line(img, p_0, p_1, (0, 255, 0), 2)
                        cv2.line(img, p_1, p_2, (0, 255, 0), 2)
                        cv2.line(img, p_2, p_3, (0, 255, 0), 2)
                        cv2.line(img, p_3, p_0, (0, 255, 0), 2)
                        n+=1













            Display.show_image(img)

            frame_cnt += 1
            if time.ticks_diff(time.ticks_ms(), fps_time) >= 1000:
                fps = frame_cnt
                frame_cnt = 0
                fps_time = time.ticks_ms()
                print(f"FPS: {fps}, 检测到矩形: {n}")
                # print(f"FPS: {fps}, 检测到矩形: {0}")
    finally:
        if isinstance(sensor, Sensor):
            sensor.stop()
        Display.deinit()
        os.exitpoint(os.EXITPOINT_ENABLE_SLEEP)
        time.sleep_ms(100)
        MediaManager.deinit()

if __name__ == "__main__":
    main()
