import cv2
import depthai as dai
import numpy as np
import blobconverter

pipeline = dai.Pipeline()

# ---- CAMERA ----
cam = pipeline.createColorCamera()
cam.setPreviewSize(300, 300)
cam.setInterleaved(False)
cam.setColorOrder(dai.ColorCameraProperties.ColorOrder.BGR)

# ---- MONO CAMS VOOR DIEPTE ----
monoLeft = pipeline.createMonoCamera()
monoRight = pipeline.createMonoCamera()

monoLeft.setBoardSocket(dai.CameraBoardSocket.LEFT)
monoRight.setBoardSocket(dai.CameraBoardSocket.RIGHT)
monoLeft.setResolution(dai.MonoCameraProperties.SensorResolution.THE_400_P)
monoRight.setResolution(dai.MonoCameraProperties.SensorResolution.THE_400_P)

# ---- STEREO DEPTH ----
stereo = pipeline.createStereoDepth()
monoLeft.out.link(stereo.left)
monoRight.out.link(stereo.right)

# ---- NEURAL NETWORK ----
nn = pipeline.createMobileNetDetectionNetwork()
nn.setConfidenceThreshold(0.5)

blob_path = blobconverter.from_zoo(
    name="mobilenet-ssd",
    shaves=6
)

nn.setBlobPath(blob_path)
cam.preview.link(nn.input)

# ---- OUTPUTS ----
xout_rgb = pipeline.createXLinkOut()
xout_rgb.setStreamName("rgb")
cam.preview.link(xout_rgb.input)

xout_nn = pipeline.createXLinkOut()
xout_nn.setStreamName("nn")
nn.out.link(xout_nn.input)

xout_depth = pipeline.createXLinkOut()
xout_depth.setStreamName("depth")
stereo.depth.link(xout_depth.input)

# ---- RUN ----
with dai.Device(pipeline) as device:
    q_rgb = device.getOutputQueue("rgb", maxSize=4, blocking=False)
    q_nn = device.getOutputQueue("nn", maxSize=4, blocking=False)
    q_depth = device.getOutputQueue("depth", maxSize=4, blocking=False)

    while True:
        frame = q_rgb.get().getCvFrame()
        depthFrame = q_depth.get().getFrame()
        detections = q_nn.get().detections

        for det in detections:
            # Alleen personen
            if det.label != 15:
                continue

            x1 = int(det.xmin * frame.shape[1])
            y1 = int(det.ymin * frame.shape[0])
            x2 = int(det.xmax * frame.shape[1])
            y2 = int(det.ymax * frame.shape[0])

            # Diepte uit bounding box midden halen
            centerX = int((x1 + x2) / 2)
            centerY = int((y1 + y2) / 2)

            distance = depthFrame[centerY, centerX] / 1000  # mm → meters

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
            cv2.putText(frame, f"{distance:.2f} m",
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0,255,0),
                        2)

        cv2.imshow("Person Distance", frame)

        if cv2.waitKey(1) == ord('q'):
            break

cv2.destroyAllWindows()