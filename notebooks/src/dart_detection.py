import cv2
import numpy as np


def calculate_difference(
    reference,
    new,
    timestamp,
    mean_change_threshold: float = 4,
    pixel_threshold: int = 30
):
    """
    Measures how much NEW blue there is compared with the reference image.

    Only pixels that are blue now AND have changed colour count (the same rule as in
    find_dart). This stays at about 0 until a dart lands, also for dark darts in shadow.
    """
    new_blue = cv2.bitwise_and(blue_mask(new), colour_change(reference, new))
    difference_blue = clean_mask(new_blue)

    mean_difference = float(np.mean(difference_blue))
    max_pixel_difference = int(np.max(difference_blue))

    changed_percentage = float(
        np.mean(difference_blue > pixel_threshold) * 100
    )

    change_detected = (
        mean_difference > mean_change_threshold
    )

    return {
        "time": round(timestamp, 3),
        "change_detected": change_detected,
        "mean_difference": round(mean_difference, 3),
        "max_pixel_difference": max_pixel_difference,
        "changed_percentage": round(changed_percentage, 3),
        "persistent_change": np.nan,
        "dart_landed": 0,
        "dart_missed": 0
    }



# --- Blue-dart tip detection: HSV, colour change, morphology, skeleton ---
# The whole dart (barrel, shaft and flights) is painted blue. The idea:
#   1. Blue pixels (HSV) that have also CHANGED colour since the frame before the throw
#      are the new dart. Requiring a change lets the blue limits be loose, so flights
#      in shadow (dark blue) and in light (pale blue) are both found.
#   2. Clean the mask and keep the largest blob (the flights) plus the smaller pieces
#      close to it (the thin shaft often breaks where it crosses the wires).
#   3. Thin the dart to a one pixel wide line (skeleton).
#   4. The back is the thickest point of the dart (the middle of the flights).
#   5. The shaft is the longest straight part of the skeleton (found with RANSAC).
#      The tip is the end of that line. Noise next to the dart is not on the line,
#      so it cannot be mistaken for the tip.
# calculate_difference() above (used for throw detection) uses the same step 1.

BLUE_HUE = (90, 135)     # blue is around 120 in OpenCV (hue 0-179)
MIN_SATURATION = 40      # loose: the colour-change test removes the board's own pixels
MIN_VALUE = 25           # dark blue flights in shadow are still kept
MIN_COLOUR_CHANGE = 30   # a pixel must change this much (0-255, any colour channel)


def ellipse_mask(shape, ellipse):
    """Returns a mask that is 255 inside the ellipse and 0 outside."""
    mask = np.zeros(shape[:2], np.uint8)
    (cx, cy), (width, height), angle = ellipse
    cv2.ellipse(mask, (int(cx), int(cy)),
                (int(width / 2), int(height / 2)), angle, 0, 360, 255, -1)
    return mask


def blue_mask(image, hue=BLUE_HUE,
              min_saturation=MIN_SATURATION, min_value=MIN_VALUE):
    """Returns a mask (0/255) of the blue pixels in a BGR image."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    blue = ((h >= hue[0]) & (h <= hue[1]) &
            (s >= min_saturation) & (v >= min_value))
    return blue.astype(np.uint8) * 255


def colour_change(before, after, threshold=MIN_COLOUR_CHANGE):
    """Returns a mask (0/255) of the pixels where any colour channel changed more than 'threshold'."""
    difference = cv2.absdiff(before, after).max(axis=2)
    return (difference > threshold).astype(np.uint8) * 255


def frame_movement(previous, new):
    """
    Returns how much changed between two frames in a row (0 = nothing moves).

    Small changes (camera noise and video compression) are ignored, so unlike the
    mean difference this is close to 0 when the board and the darts are still.
    """
    changed = cv2.morphologyEx(colour_change(previous, new), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return float(np.mean(changed))


def clean_mask(mask, open_size=2, close_size=5):
    """Remove noisy pixels (opening) and connect small gaps (closing)."""
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                              np.ones((open_size, open_size), np.uint8))
    return cv2.morphologyEx(opened, cv2.MORPH_CLOSE,
                            np.ones((close_size, close_size), np.uint8))


def dart_blobs(mask, near=40, min_piece=5):
    """
    Returns a mask with the dart, and the area of its largest blob.

    The largest blob is the flights and the barrel. The shaft is thin and often breaks
    into pieces, so every other blob of at least 'min_piece' pixels that lies within
    'near' pixels of the largest blob is kept as part of the dart.
    """
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count <= 1:                      # label 0 is the background, so there is no blob
        return np.zeros_like(mask), 0

    areas = stats[1:, cv2.CC_STAT_AREA]
    biggest = 1 + int(np.argmax(areas))
    dart = (labels == biggest).astype(np.uint8) * 255

    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * near + 1, 2 * near + 1))
    close_by = cv2.dilate(dart, disk) > 0
    for label in range(1, count):
        piece = labels == label
        if label != biggest and stats[label, cv2.CC_STAT_AREA] >= min_piece and close_by[piece].any():
            dart[piece] = 255
    return dart, int(areas.max())


def skeletonize(mask):
    """Zhang-Suen thinning: reduce the dart blob to its one-pixel centreline."""
    skeleton = (mask > 0).astype(np.uint8)
    while True:
        removed_any = False
        for sub_step in (0, 1):
            p = np.pad(skeleton, 1)
            P2, P3, P4, P5 = p[:-2, 1:-1], p[:-2, 2:], p[1:-1, 2:], p[2:, 2:]
            P6, P7, P8, P9 = p[2:, 1:-1], p[2:, :-2], p[1:-1, :-2], p[:-2, :-2]
            neighbours = [P2, P3, P4, P5, P6, P7, P8, P9]
            B = sum(n.astype(int) for n in neighbours)
            A = sum(((neighbours[i] == 0) &
                     (neighbours[(i + 1) % 8] == 1)).astype(int)
                    for i in range(8))
            if sub_step == 0:
                side = (P2 * P4 * P6 == 0) & (P4 * P6 * P8 == 0)
            else:
                side = (P2 * P4 * P8 == 0) & (P2 * P6 * P8 == 0)
            remove = (skeleton == 1) & (B >= 2) & (B <= 6) & (A == 1) & side
            if remove.any():
                skeleton[remove] = 0
                removed_any = True
        if not removed_any:
            return skeleton * 255


def thickest_point(mask):
    """
    Returns the (x, y) point deepest inside the mask (largest distance to the background).
    For a dart this is the middle of the flights, the widest part.
    """
    distance = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    y, x = np.unravel_index(np.argmax(distance), distance.shape)
    return np.array([x, y])


def shaft_line(skeleton, dart, back, tolerance=1.5, tries=6000, max_gap=40):
    """
    Finds the straight line through the shaft of the dart (RANSAC).

    Returns a point on the line and the painted end of the dart on that line,
    or None if there is no line.
    """
    ys, xs = np.nonzero(skeleton)
    points = np.column_stack([xs, ys]).astype(np.float64)

    # 1. Lines through pairs of skeleton points (all pairs, or `tries` random ones)
    i, j = np.triu_indices(len(points), 1)
    if len(i) > tries:
        chosen = np.random.default_rng(0).choice(len(i), tries, replace=False)
        i, j = i[chosen], j[chosen]
    lengths = np.linalg.norm(points[j] - points[i], axis=1)
    i, j, lengths = i[lengths >= 5], j[lengths >= 5], lengths[lengths >= 5]
    if len(i) == 0:
        return None
    directions = (points[j] - points[i]) / lengths[:, None]
    normals = np.column_stack([-directions[:, 1], directions[:, 0]])

    # 2. Count the points close to each line, separately on each side of the back. The shaft
    #    is only on one side, while a line across the flights is split between both sides.
    close = np.abs(points @ normals.T - np.sum(points[i] * normals, axis=1)) < tolerance
    along = points @ directions.T - directions @ back
    ahead = np.sum(close & (along > 0), axis=0)
    behind = np.sum(close & (along < 0), axis=0)
    best = int(np.argmax(np.maximum(ahead, behind)))

    # 3. Fit the final line through the points that agree, pointing away from the back
    sign = 1 if ahead[best] >= behind[best] else -1
    agree = points[close[:, best] & (sign * along[:, best] > 0)]
    vx, vy, x0, y0 = cv2.fitLine(agree.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
    direction, start = np.array([vx, vy], float), np.array([x0, y0], float)
    if direction @ directions[best] * sign < 0:
        direction = -direction
    normal = np.array([-direction[1], direction[0]])

    # 4. Follow the skeleton along the line. Gaps up to `max_gap` are allowed, because
    #    the thin part between the flights and the barrel is not always found.
    position = (points - start) @ direction
    on_line = (np.abs((points - start) @ normal) < tolerance + 0.5) & (position > (back - start) @ direction)
    position = np.sort(position[on_line])
    if len(position) == 0:
        return None
    gaps = np.flatnonzero(np.diff(position) > max_gap)
    end = position[gaps[0]] if len(gaps) else position[-1]

    # 5. Thinning makes the line a little too short, so continue to the edge of the dart
    height, width = dart.shape
    while True:
        x, y = np.rint(start + (end + 0.5) * direction).astype(int)
        if not (0 <= x < width and 0 <= y < height and dart[y, x]):
            break
        end += 0.5

    return start, start + end * direction


def extend_tip(tip, back, pixels):
    """Extend the blue end of the dart towards the unpainted steel point."""
    tip, back = np.asarray(tip, float), np.asarray(back, float)
    norm = np.linalg.norm(tip - back)
    if norm == 0:
        return tip
    direction = (tip - back) / norm
    return tip + pixels * direction


def find_dart(before, after, board_mask, min_pixels=40, tip_extension=1):
    """Detect a NEW blue dart in two full-size frames; return diagnostic masks and tip."""
    if before.shape != after.shape or board_mask.shape != after.shape[:2]:
        raise ValueError("before, after and board_mask must have the same image dimensions")

    steps = {}
    steps["blue_after"] = cv2.bitwise_and(blue_mask(after), board_mask)
    steps["changed"] = colour_change(before, after)
    steps["new_blue"] = cv2.bitwise_and(steps["blue_after"], steps["changed"])
    steps["cleaned"] = clean_mask(steps["new_blue"])
    steps["dart"], steps["area"] = dart_blobs(steps["cleaned"])
    steps["found"] = steps["area"] >= min_pixels
    if not steps["found"]:
        return steps

    # Thinning only needs the box around the dart (plus a 1 pixel border of background),
    # which is much faster than thinning the full frame and gives the same skeleton
    ys, xs = np.nonzero(steps["dart"])
    y1, y2 = max(ys.min() - 1, 0), ys.max() + 2
    x1, x2 = max(xs.min() - 1, 0), xs.max() + 2
    steps["skeleton"] = np.zeros_like(steps["dart"])
    steps["skeleton"][y1:y2, x1:x2] = skeletonize(steps["dart"][y1:y2, x1:x2])

    # Back = middle of the flights, tip = the end of the straight line through the shaft
    steps["back"] = thickest_point(steps["dart"])
    line = shaft_line(steps["skeleton"], steps["dart"], steps["back"])
    if line is None:
        steps["found"] = False
        return steps

    start, steps["blue_end"] = line
    steps["tip"] = extend_tip(steps["blue_end"], start, tip_extension)
    return steps


def draw_dart(image, steps, colour=(0, 255, 0)):
    """Draw the detected dart, skeleton and estimated tip."""
    output = image.copy()
    if not steps.get("found"):
        return output
    output[steps["dart"] > 0] = (255, 128, 0)
    output[steps["skeleton"] > 0] = (0, 0, 255)
    cv2.circle(output, tuple(int(v) for v in steps["back"]), 6, (0, 255, 255), 2)
    cv2.circle(output, tuple(int(v) for v in steps["tip"]), 6, colour, 2)
    return output
