import depthai as dai
import cv2
import time
import os
import blobconverter

# map voor foto's
if not os.path.exists("photos"):
    os.makedirs("photos")

pipeline = dai.Pipeline()

# camera
cam = pipeline.create(dai.node.ColorCamera)
cam.setPreviewSize(300, 300)
cam.setInterleaved(False)

# AI model
nn = pipeline.create(dai.node.MobileNetDetectionNetwork)

blob_path = blobconverter.from_zoo(
    name="face-detection-retail-0004",
    zoo_type="intel",
    shaves=6
)

nn.setBlobPath(blob_path)
nn.setConfidenceThreshold(0.5)

# links
cam.preview.link(nn.input)

xout_cam = pipeline.create(dai.node.XLinkOut)
xout_cam.setStreamName("cam")
cam.preview.link(xout_cam.input)

xout_nn = pipeline.create(dai.node.XLinkOut)
xout_nn.setStreamName("nn")
nn.out.link(xout_nn.input)

# run
with dai.Device(pipeline) as device:
    q_cam = device.getOutputQueue("cam", maxSize=4, blocking=False)
    q_nn = device.getOutputQueue("nn", maxSize=4, blocking=False)

    countdown_active = False
    countdown_start = 0
    countdown_time = 5

    while True:
        in_cam = q_cam.get()
        in_nn = q_nn.get()

        frame = in_cam.getCvFrame()
        detections = in_nn.detections

        faces = []

        for det in detections:
            x1 = int(det.xmin * frame.shape[1])
            y1 = int(det.ymin * frame.shape[0])
            x2 = int(det.xmax * frame.shape[1])
            y2 = int(det.ymax * frame.shape[0])

            faces.append((x1, y1, x2, y2))
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)

        # start countdown
        if 1 <= len(faces) <= 2:
            if not countdown_active:
                countdown_active = True
                countdown_start = time.time()
        else:
            countdown_active = False

        # countdown logic
        if countdown_active:
            elapsed = time.time() - countdown_start
            remaining = int(countdown_time - elapsed)

            if remaining > 0:
                cv2.putText(frame, str(remaining),
                            (120, 160),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            4, (0,0,255), 5)
            else:
                # foto maken
                for i, (x1, y1, x2, y2) in enumerate(faces):
                    y1_big = max(0, y1 - 60)
                    y2_big = min(frame.shape[0], y2 + 100)
                    x1_big = max(0, x1 - 20)
                    x2_big = min(frame.shape[1], x2 + 20)

                    crop = frame[y1_big:y2_big, x1_big:x2_big]

                    filename = f"photos/face_{int(time.time())}_{i}.jpg"
                    cv2.imwrite(filename, crop)

                    print(f"📸 opgeslagen: {filename}")

                countdown_active = False
                time.sleep(1)

        cv2.imshow("Photobooth", frame)

        if cv2.waitKey(1) == ord('q'):
            break