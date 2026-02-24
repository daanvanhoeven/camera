import depthai as dai
import cv2

pipeline = dai.Pipeline()

cam = pipeline.createColorCamera()
cam.setPreviewSize(640, 480)
cam.setInterleaved(False)
cam.setColorOrder(dai.ColorCameraProperties.ColorOrder.BGR)

xout = pipeline.createXLinkOut()
xout.setStreamName("video")
cam.preview.link(xout.input)

with dai.Device(pipeline) as device:
    q = device.getOutputQueue("video", maxSize=4, blocking=False)

    print("Druk op Q om te stoppen")

    while True:
        frame = q.get().getCvFrame()
        cv2.imshow("OAK-D S2 Live", frame)

        if cv2.waitKey(1) == ord('q'):
            break

cv2.destroyAllWindows()