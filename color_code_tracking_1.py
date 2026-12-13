import sensor
import lcd
import time


sensor.reset()
sensor.set_pixformat(sensor.RGB565)
sensor.set_framesize(sensor.QVGA)


lcd.init()

clock=time.clock()


thresholds = [(30, 100, 0, 127, 3, 30)] 
             
while True:

    clock.tick()

    img=sensor.snapshot()

    blobs = img.find_blobs([thresholds])
    if blobs != None:
        for each in blobs:
            tmp=img.draw_rectangle(each[0:4])
            tmp=img.draw_cross(each[5], each[6])

    lcd.display(img)     
    print(clock.fps())  