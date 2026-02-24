import cv2
import depthai as dai
import blobconverter

# Pipeline
pipeline = dai.Pipeline()

# Color camera
cam = pipeline.createColorCamera()
cam.setPreviewSize(300, 300)
cam.setInterleaved(False)
cam.setColorOrder(dai.ColorCameraProperties.ColorOrder.BGR)

# Neural Network
nn = pipeline.createMobileNetDetectionNetwork()
nn.setConfidenceThreshold(0.5)

# Download model automatisch via blobconverter
blob_path = blobconverter.from_zoo(
    name="mobilenet-ssd",
    shaves=6
)

nn.setBlobPath(blob_path)

cam.preview.link(nn.input)

# Outputs
xout_rgb = pipeline.createXLinkOut()
xout_rgb.setStreamName("rgb")
cam.preview.link(xout_rgb.input)

xout_nn = pipeline.createXLinkOut()
xout_nn.setStreamName("nn")
nn.out.link(xout_nn.input)

# Run
with dai.Device(pipeline) as device:
    q_rgb = device.getOutputQueue("rgb", maxSize=4, blocking=False)
    q_nn = device.getOutputQueue("nn", maxSize=4, blocking=False)

    print("Druk op Q om te stoppen")

    while True:
        frame = q_rgb.get().getCvFrame()
        detections = q_nn.get().detections

        for det in detections:
            x1 = int(det.xmin * frame.shape[1])
            y1 = int(det.ymin * frame.shape[0])
            x2 = int(det.xmax * frame.shape[1])
            y2 = int(det.ymax * frame.shape[0])

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
            cv2.putText(frame, f"{int(det.confidence*100)}%",
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0,255,0),
                        1)

        cv2.imshow("Object Detection", frame)

        if cv2.waitKey(1) == ord('q'):
            break

cv2.destroyAllWindows()