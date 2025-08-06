
# ARTIFICIAL INTELLIGENCE (AI)
# Copyright (c) 2021, JABATAN PERTANIAN MALAYSIA

import cv2
import numpy as np
import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--webcam', help="True/False", default=True)
parser.add_argument('--play_video', help="True/False", default=True)
parser.add_argument('--image', help="True/False", default=True)
parser.add_argument('--video_path', help="Path of video file", default="videos/orange_example.mp4")
parser.add_argument('--image_path', help="Path of image to detect objects", default="cd/Home/banana.jpg")
args = parser.parse_args()


# Load yolo
def load_yolo():
    net = cv2.dnn.readNet("yolov3.weights", "yolov3.cfg")
    classes = []
    with open("coco.names", "r") as f:
        classes = [line.strip() for line in f.readlines()]

    output_layers = [layer_name for layer_name in net.getUnconnectedOutLayersNames()]
    colors = np.random.uniform(0, 255, size=(len(classes), 3))
    return net, classes, colors, output_layers


def load_image(img_path):
    # image loading
    img = cv2.imread(img_path)
    img = cv2.resize(img, None, fx=0.4, fy=0.4)
    height, width, channels = img.shape
    return img, height, width, channels


def start_webcam():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    return cap
#3 camera webcam usb je
#0 camera webcam laptop

def display_blob(blob):
    # Three images each for RED, GREEN, BLUE channel
    for b in blob:
        for n, imgb in enumerate(b):
            cv2.imshow(str(n), imgb)


def detect_objects(img, net, outputLayers):
    blob = cv2.dnn.blobFromImage(img, scalefactor=0.00392, size=(320, 320), mean=(0, 0, 0), swapRB=True, crop=False)
    net.setInput(blob)
    outputs = net.forward(outputLayers)
    return blob, outputs


def get_box_dimensions(outputs, height, width):
    boxes = []
    confs = []
    class_ids = []
    for output in outputs:
        for detect in output:
            scores = detect[5:]
            class_id = np.argmax(scores)
            conf = scores[class_id]
            if conf > 0.3:
                center_x = int(detect[0] * width)
                center_y = int(detect[1] * height)
                w = int(detect[2] * width)
                h = int(detect[3] * height)
                x = int(center_x - w / 2)
                y = int(center_y - h / 2)
                boxes.append([x, y, w, h])
                confs.append(float(conf))
                class_ids.append(class_id)
    # print (class_ids)
    # print (boxes)
    # print (confs)
    return boxes, confs, class_ids


def draw_labels(boxes, confs, colors, class_ids, classes, img):
    indexes = cv2.dnn.NMSBoxes(boxes, confs, 0.5, 0.4)
    font = cv2.FONT_HERSHEY_COMPLEX_SMALL
    count_apple = 0
    count_orange = 0
    count_banana = 0
    count_car = 0

    for i in range(len(boxes)):
        if i in indexes:
            x, y, w, h = boxes[i]
            label = str(classes[class_ids[i]])
            color = colors[i]
            cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(img, label, (x, y - 5), font, 1, (0, 0, 255), 2)
            if label == 'epal':
                count_apple = count_apple + 1
            if label == 'oren':
                count_orange = count_orange + 1
            if label == 'pisang':
                count_banana = count_banana + 1
        # if label == 'car':
        # count_car = count_car + 1

    # return count_car, count_apple, count_orange, count_banana
    return count_apple, count_orange, count_banana


def image_detect(img_path):
    model, classes, colors, output_layers = load_yolo()
    image, height, width, channels = load_image(img_path)
    blob, outputs = detect_objects(image, model, output_layers)
    boxes, confs, class_ids = get_box_dimensions(outputs, height, width)
    draw_labels(boxes, confs, colors, class_ids, classes, image)
    while True:
        key = cv2.waitKey(1)
        if key == 27:
            break


def webcam_detect():
    model, classes, colors, output_layers = load_yolo()
    cap = start_webcam()
    font = cv2.FONT_HERSHEY_COMPLEX_SMALL
    # save_name = "output.mp4"
    # fps = 20
    width = 1920
    height = 1080
    output_size = (width, height)
    # out = cv2.VideoWriter(save_name, cv2.VideoWriter_fourcc('M', 'J', 'P', 'G'), fps, output_size)
    while True:
        _, frame = cap.read()
        height, width, channels = frame.shape
        blob, outputs = detect_objects(frame, model, output_layers)
        boxes, confs, class_ids = get_box_dimensions(outputs, height, width)
        # count_car, count_apple, count_orange, count_banana = draw_labels(boxes, confs, colors, class_ids, classes, frame)
        count_apple, count_orange, count_banana = draw_labels(boxes, confs, colors, class_ids, classes, frame)

        pose_count = 120
        cv2.rectangle(frame, (0, 0), (200, 150), (1, 1, 1), -1)
        cv2.putText(frame, "--- Buah ---", (10, 20), font, 0.8, (128, 255, 0), 1)
        cv2.putText(frame, "--- Dikesan ---", (1, 40), font, 0.8, (128, 255, 0), 1)
        cv2.putText(frame, "Epal:", (35, 70), font, 1, (51, 25, 255), 2)
        cv2.putText(frame, str(count_apple), (pose_count, 70), font, 1, (51, 255, 51), 2)
        cv2.putText(frame, "Oren:", (30, 100), font, 1, (51, 153, 255), 2)
        cv2.putText(frame, str(count_orange), (pose_count, 100), font, 1, (51, 255, 51), 2)
        cv2.putText(frame, "Pisang:", (5, 130), font, 1, (0, 255, 255), 2)
        cv2.putText(frame, str(count_banana), (pose_count, 130), font, 1, (51, 255, 51), 2)

        # print("Car:", count_car)
        # print("Apple:", count_apple)
        # print("Orange:", count_orange)
        # print("Banana:", count_banana)

        # out.write(cv2.resize(frame, output_size))
        # frame = cv2.resize(frame, output_size)
        cv2.imshow("Output_Frame", frame)
        key = cv2.waitKey(1)
        if key == 27:
            break

    cap.release()


def start_video(video_path):
    model, classes, colors, output_layers = load_yolo()
    cap = cv2.VideoCapture(video_path)
    font = cv2.FONT_HERSHEY_COMPLEX_SMALL
    save_name = "output.mp4"
    fps = 25
    width = 1280
    height = 720
    output_size = (width, height)
    out = cv2.VideoWriter(save_name, cv2.VideoWriter_fourcc('M', 'J', 'P', 'G'), fps, output_size)

    while True:
        _, frame = cap.read()
        height, width, channels = frame.shape
        blob, outputs = detect_objects(frame, model, output_layers)
        boxes, confs, class_ids = get_box_dimensions(outputs, height, width)
        # count_car, count_apple, count_orange, count_banana = draw_labels(boxes, confs, colors, class_ids, classes, frame)
        count_apple, count_orange, count_banana = draw_labels(boxes, confs, colors, class_ids, classes, frame)

        pose_count = 120
        cv2.rectangle(frame, (0, 730), (200, 580), (1, 1, 1), -1)
        cv2.putText(frame, "--- Fruits ---", (10, 600), font, 0.8, (128, 255, 0), 1)
        cv2.putText(frame, "--- Detected ---", (1, 620), font, 0.8, (128, 255, 0), 1)
        cv2.putText(frame, "Epal:", (35, 650), font, 1, (51, 25, 255), 2)
        cv2.putText(frame, str(count_apple), (pose_count, 650), font, 1, (51, 255, 51), 2)
        cv2.putText(frame, "Oren:", (30, 680), font, 1, (51, 153, 255), 2)
        cv2.putText(frame, str(count_orange), (pose_count, 680), font, 1, (51, 255, 51), 2)
        cv2.putText(frame, "Pisang:", (5, 710), font, 1, (0, 255, 255), 2)
        cv2.putText(frame, str(count_banana), (pose_count, 710), font, 1, (51, 255, 51), 2)

        # print("Car:", count_car)
        # print("Apple:", count_apple)
        # print("Orange:", count_orange)
        # print("Banana:", count_banana)

        out.write(cv2.resize(frame, output_size))
        frame = cv2.resize(frame, output_size)
        cv2.imshow("Output_Frame", frame)

        key = cv2.waitKey(1)
        if key == 27:
            break

    cap.release()
    out.release()


if __name__ == '__main__':
    webcam = args.webcam
    video_play = args.play_video
    image = args.image

    if webcam:
        #if args.verbose:
        print('')
        print('-------- Release Version Mark III --------')
        print('Instruction: CTRL+C over terminal to close')
        webcam_detect()
    if video_play:
        video_path = args.video_path
        if args.verbose:
            print('-------- Release Version Mark III --------')
            print('Opening ' + video_path + " .... ")
        start_video(video_path)
    if image:
        image_path = args.image_path
        if args.verbose:
            print('-------- Release Version Mark III --------')
            print("Opening " + image_path + " .... ")
        image_detect(image_path)

    cv2.destroyAllWindows()
