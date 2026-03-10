import argparse
import sys

import cv2


def parse_args():
    parser = argparse.ArgumentParser(
        description="Cool wonky ascii art in python with boxes to movement"
    )
    parser.add_argument(
        "--source",
        default="0",
    )
    parser.add_argument(
        "--min-area",
        type=int,
        default=700,
    )
    parser.add_argument(
        "--width",
        type=int,
        default=960,
    )
    parser.add_argument(
        "--history",
        type=int,
        default=50,
    )
    parser.add_argument(
        "--var-threshold",
        type=float,
        default=11.0,
    )
    parser.add_argument(
        "--no-shadow",
        action="store_true",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
    )
    parser.add_argument(
        "--mask-threshold",
        type=int,
        default=100,
    )
    parser.add_argument(
        "--mask-blur",
        type=int,
        default=3,
    )
    parser.add_argument(
        "--ascii-cell",
        type=int,
        default=5,
    )
    return parser.parse_args()


def open_source(source):
    if source.isdigit():
        return cv2.VideoCapture(int(source))
    return cv2.VideoCapture(source)


def resize_frame(frame, target_width):
    if target_width <= 0:
        return frame
    h, w = frame.shape[:2]
    if w == target_width:
        return frame
    scale = target_width / float(w)
    new_h = int(h * scale)
    return cv2.resize(frame, (target_width, new_h), interpolation=cv2.INTER_AREA)


def ascii_background(gray, cell_size):
    if cell_size <= 0:
        return gray
    charset = " .:-=+*#%@"
    h, w = gray.shape[:2]
    cols = max(1, w // cell_size)
    rows = max(1, h // cell_size)
    small = cv2.resize(gray, (cols, rows), interpolation=cv2.INTER_AREA)

    background = (small * 0).astype("uint8")
    background = cv2.resize(background, (w, h), interpolation=cv2.INTER_NEAREST)

    font = cv2.FONT_HERSHEY_COMPLEX
    scale = max(0.25, min(0.7, cell_size / 18.0))
    thickness = 1
    color = 120

    for y in range(rows):
        for x in range(cols):
            val = small[y, x]
            idx = int((val / 255.0) * (len(charset) - 1))
            ch = charset[idx]
            org = (x * cell_size, y * cell_size + cell_size)
            cv2.putText(background, ch, org, font, scale, color, thickness, cv2.LINE_AA)

    return background


def main():
    args = parse_args()

    cap = open_source(args.source)
    if not cap.isOpened():
        print("Error: could not open video source.")
        sys.exit(1)

    back_sub = cv2.createBackgroundSubtractorMOG2(
        history=args.history,
        varThreshold=args.var_threshold,
        detectShadows=not args.no_shadow,
    )

    writer = None
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0 or fps > 120:
        fps = 30.0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = resize_frame(frame, args.width)
        color = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(color, (3, 3), 1)
        fg_mask = back_sub.apply(blurred)

        _, thresh = cv2.threshold(fg_mask, args.mask_threshold, 230, cv2.THRESH_BINARY)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        cleaned = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)
        cleaned = cv2.dilate(cleaned, kernel, iterations=2)
        if args.mask_blur > 0:
            k = args.mask_blur if args.mask_blur % 2 == 1 else args.mask_blur + 1
            cleaned = cv2.GaussianBlur(cleaned, (k, k), 0)

        ascii_bg = ascii_background(color, args.ascii_cell)
        display_gray = ascii_bg.copy()
        display_gray[cleaned > 0] = 255
        display = cv2.cvtColor(display_gray, cv2.COLOR_GRAY2BGR)

        contours, _ = cv2.findContours(
            cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        boxes = []
        boxcounter = -1
        for contour in contours:
            if cv2.contourArea(contour) < args.min_area:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            cv2.rectangle(display, (x, y), (x + w, y + h), (255, 255, 255), 2)
            rectangle_area = display[y : y + h, x : x + w]

            inverted_area = cv2.bitwise_not(rectangle_area)

            display[y : y + h, x : x + w] = inverted_area

            if boxcounter > 0:
                cv2.line(
                    display,
                    (boxes[boxcounter - 1][0], boxes[boxcounter - 1][1]),
                    (
                        boxes[boxcounter][0] + boxes[boxcounter][2],
                        boxes[boxcounter][1] + boxes[boxcounter][3],
                    ),
                    (250, 250, 250),
                    2,
                )
            boxes.append([x, y, w, h])
            boxcounter += 1

        if not args.no_display:
            cv2.imshow("Motion Detection", display)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break

        boxcounter = 0
        boxes = []
    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
