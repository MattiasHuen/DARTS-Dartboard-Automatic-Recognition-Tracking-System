from src.config import *
from src.geometry import (to_column, rows_between, board_homography,
                          board_points, unroll_homography)
from src.scoring import build_fields, build_field_map
import cv2
import numpy as np
import time
from pathlib import Path

# The flattened number ring of our board, starting at the first row of sector 20
NUMBER_RING_FILE = Path(__file__).parent / "number_ring.png"

def boundary_profile(gray):
    """Returns how strongly each row looks like a sector boundary."""
    # Blur along the columns and slightly along the rows, then take the slope along the rows
    slope = np.abs(cv2.Sobel(cv2.blur(gray, (5, 3)), cv2.CV_32F, 0, 1, ksize=5))

    # Average over the two single areas, the parts of the board with a clean pattern
    inner_single = slope[:, to_column(0.15):to_column(0.55)].mean(axis=1)
    outer_single = slope[:, to_column(0.65):to_column(0.90)].mean(axis=1)
    return inner_single + outer_single


def find_sector_rows(profile, search=8):
    """Returns the 20 rows of the sector boundaries, sorted from low to high."""
    # Comb: for each starting row, add up the profile at 20 evenly spaced rows
    teeth = ROWS_PER_SECTOR * np.arange(N_SECTORS)
    comb_score = [profile[(start + teeth) % N_ROWS].sum() for start in range(ROWS_PER_SECTOR)]
    best_start = int(np.argmax(comb_score))

    # Move each tooth to the highest peak close to it.
    # % N_ROWS wraps around, because row 720 is the same direction as row 0.
    rows = []
    for tooth in best_start + teeth:
        window = np.arange(tooth - search, tooth + search + 1) % N_ROWS
        rows.append(int(window[np.argmax(profile[window])]))

    return np.sort(rows)


def equalise_sectors(rows):
    """Moves the boundaries so that every second sector has the same average width as the others."""
    # Width of each sector. rows[0] + N_ROWS closes the circle.
    widths = np.diff(np.r_[rows, rows[0] + N_ROWS])

    # Sectors alternate between dark and bright, so compare every second sector. Moving all
    # boundaries by `shift` changes the difference by 4 * shift (2 * shift for each type of sector).
    shift = (widths[0::2].mean() - widths[1::2].mean()) / 4

    # Even boundaries start the even sectors, so moving them forward and the
    # odd boundaries backward makes the even sectors narrower
    moved = rows.astype(np.float64)
    moved[0::2] += shift
    moved[1::2] -= shift

    return np.sort(np.round(moved).astype(int) % N_ROWS)

def find_rings(gray, search=0.03):
    """Returns the measured position of each ring and the profile they were found in."""
    # Top-hat along the columns: only thin bright lines are left
    opened = cv2.morphologyEx(gray, cv2.MORPH_OPEN, np.ones((1, 15), np.uint8))

    # The median over all directions keeps what goes all the way round the board
    wire_profile = np.median(gray - opened, axis=0)

    rings = {}
    for name, guess in RING_GUESSES.items():
        window = np.arange(to_column(guess - search), to_column(guess + search) + 1)
        rings[name] = float(window[np.argmax(wire_profile[window])] / (N_COLUMNS - 1))

    # rings["double_outer"] = 1.0
    return rings, wire_profile

def flatten_number_ring(image, homography, first_row=0):
    """Returns the ring with the printed numbers as a flat grey image, one row per direction."""
    rows, fractions = np.meshgrid(np.arange(N_ROWS) + first_row, np.linspace(1.03, 1.23, 40), indexing="ij")
    points = board_points(rows, fractions).reshape(-1, 1, 2)
    mapped = cv2.perspectiveTransform(points, homography).reshape(N_ROWS, 40, 2).astype(np.float32)
    ring = cv2.remap(image, mapped[..., 0], mapped[..., 1], cv2.INTER_LINEAR)
    return cv2.GaussianBlur(cv2.cvtColor(ring, cv2.COLOR_BGR2GRAY), (0, 0), 1.5)


def match_number_ring(image, homography, first_row, slack=12):
    """
    Returns how well the printed numbers match the reference if sector 20 starts at `first_row`.

    Template matching with normalised correlation (1 = perfect match), so it does not depend
    on the brightness. `slack` is how many rows the numbers may be turned relative to the fields.
    """
    reference = cv2.imread(str(NUMBER_RING_FILE), cv2.IMREAD_GRAYSCALE)
    if reference is None or reference.shape != (N_ROWS, 40):
        return 0.0      # no usable reference image
    ring = flatten_number_ring(image, homography, first_row)
    ring = np.vstack([ring[-slack:], ring, ring[:slack]])   # close the circle
    return float(cv2.matchTemplate(ring, reference, cv2.TM_CCOEFF_NORMED).max())


def name_sectors(gray, sector_rows, image=None, homography=None, min_match=0.5):
    """
    Finds which sector is 20.

    Sector 20 is dark, so there are 10 candidates. The printed numbers decide between them, so
    the board may be turned. Without a good match, the dark sector closest to the top is used.

    Returns a list with one (number, first row, last row) for each sector, and the
    brightness of the sectors, in the order they are found in the unrolled image.
    """
    # Sector i goes from boundary i to boundary i + 1. % N_ROWS wraps around for the last one.
    starts = sector_rows
    stops = np.roll(sector_rows, -1)

    # Brightness of each sector, measured in the outer single area
    # (a few rows are skipped at each end to stay away from the boundaries)
    outer_single = gray[:, to_column(0.65):to_column(0.90)]
    brightness = []
    for start, stop in zip(starts, stops):
        rows = np.arange(start + 6, start + (stop - start) % N_ROWS - 6) % N_ROWS
        brightness.append(outer_single[rows].mean())
    brightness = np.array(brightness)

    # The middle row of each sector, as the distance in rows from straight up
    # (half a sector, because row 0 is 9 degrees to the left of straight up)
    middles = starts + ((stops - starts) % N_ROWS) / 2
    distance_to_top = np.abs((middles - ROWS_PER_SECTOR / 2 + N_ROWS / 2) % N_ROWS - N_ROWS / 2)

    # Sector 20 is the dark sector that is closest to the top
    dark = brightness < np.median(brightness)
    first = int(np.argmin(np.where(dark, distance_to_top, np.inf)))

    if homography is not None:
        matches = [match_number_ring(image, homography, starts[i]) if dark[i] else -1.0
                   for i in range(N_SECTORS)]
        if max(matches) >= min_match:
            first = int(np.argmax(matches))

    # Sectors go clockwise, which is the direction of increasing rows
    sectors = []
    for k, number in enumerate(SECTOR_NUMBERS):
        i = (first + k) % N_SECTORS
        sectors.append((number, int(starts[i]), int(stops[i])))

    return sectors, brightness


def sector_step(gray, start, stop, half=12):
    """
    Returns how much brighter the rows just after each row are than the rows just before it.

    `start` and `stop` are the columns to average over. Boundaries between a dark and a
    bright sector give a strong step, positive or negative depending on which comes first.
    """
    brightness = gray[:, start:stop].mean(axis=1)
    padded = np.r_[brightness[-half:], brightness, brightness[:half]]   # close the circle
    total = np.r_[0, np.cumsum(padded)]
    i = np.arange(N_ROWS) + half
    return (total[i + half] - 2 * total[i] + total[i - half]) / half


def first_boundary(gray):
    """
    Returns the row of the first sector boundary and the sign of the brightness step there.

    Dark and bright sectors alternate, so the steps do too: up, down, up, ... Adding up
    20 steps with alternating signs is strongest when all 20 lie on the boundaries.
    """
    step = (sector_step(gray, to_column(0.65), to_column(0.90))
            + sector_step(gray, to_column(0.15), to_column(0.55)))
    signs = np.tile([1, -1], N_SECTORS // 2)
    teeth = ROWS_PER_SECTOR * np.arange(N_SECTORS)
    score = np.array([np.sum(signs * step[start + teeth]) for start in range(ROWS_PER_SECTOR)])

    best = int(np.argmax(np.abs(score)))
    return best, np.sign(score[best])


def refine_homography(image, homography, rounds=12, search=14, reach=1.1):
    """
    Adjusts the homography until the flattened board looks like a real dartboard.

    Each round flattens the board, measures how far the sector boundaries and the
    red/green rings are from where they should be, and fits a new homography to that.
    Returns the homography and the row of the first sector boundary.
    """
    unrolled, _, _ = unroll_homography(image, homography)
    start, sign = first_boundary(cv2.cvtColor(unrolled, cv2.COLOR_BGR2GRAY).astype(np.float32))
    boundaries = start + ROWS_PER_SECTOR * np.arange(N_SECTORS)
    signs = sign * np.tile([1, -1], N_SECTORS // 2)
    offsets = np.arange(-search, search + 1)

    def column(fraction):
        return to_column(fraction / reach)

    for _ in range(rounds):
        unrolled, _, _ = unroll_homography(image, homography, reach)
        gray = cv2.cvtColor(unrolled, cv2.COLOR_BGR2GRAY).astype(np.float32)
        # The a channel of Lab goes from green to red with grey (128) in the middle, so
        # this is high on red and green fields and low on black and cream ones
        colour = np.abs(cv2.cvtColor(unrolled, cv2.COLOR_BGR2LAB)[:, :, 1].astype(np.float32) - 128)
        expected, found = [], []

        # Sector boundaries: the strongest brightness step with the correct sign
        for inner, outer in [(0.20, 0.35), (0.38, 0.53), (0.66, 0.78), (0.78, 0.90)]:
            step = sector_step(gray, column(inner), column(outer))
            for row, s in zip(boundaries, signs):
                best = row + offsets[np.argmax(s * step[(row + offsets) % N_ROWS])]
                expected.append(board_points(row, (inner + outer) / 2))
                found.append(board_points(best, (inner + outer) / 2))

        # Rings: where a window as wide as the ring contains the most red/green
        for ring in ("treble", "double"):
            inner, outer = TRUE_RINGS[ring + "_inner"], TRUE_RINGS[ring + "_outer"]
            centre = (inner + outer) / 2
            window = cv2.blur(colour, (column(outer - inner), 1))
            columns = np.arange(column(centre - 0.04), column(centre + 0.04) + 1)
            for row in boundaries + ROWS_PER_SECTOR // 2:
                rows = np.arange(row - 12, row + 13) % N_ROWS
                best = columns[np.argmax(window[rows][:, columns].mean(axis=0))]
                expected.append(board_points(row, centre))
                found.append(board_points(row, best * reach / (N_COLUMNS - 1)))

        # Move the found points to the image and fit. RANSAC ignores the wrong ones.
        in_image = cv2.perspectiveTransform(np.array(found).reshape(-1, 1, 2), homography)
        new, _ = cv2.findHomography(np.array(expected).reshape(-1, 1, 2), in_image, cv2.RANSAC, 2.0)
        if new is None:
            break
        homography = new

    return homography, start


def detect_fields(image, board):
    """Runs steps 2-6 on one image and returns everything that was found."""
    homography = board_homography(board["inner"], board["bullseye"])        # step 2
    homography, start = refine_homography(image, homography)
    unrolled, map_x, map_y = unroll_homography(image, homography)
    gray = cv2.cvtColor(unrolled, cv2.COLOR_BGR2GRAY).astype(np.float32)

    # On the flattened board all sectors have the same width
    sector_rows = np.sort((start + ROWS_PER_SECTOR * np.arange(N_SECTORS)) % N_ROWS)   # step 3
    # ... and the rings are where they are on every dartboard, so there is no need to search
    rings = dict(TRUE_RINGS)                                                # step 4
    sectors, brightness = name_sectors(gray, sector_rows, image, homography)   # step 5
    fields = build_fields(sectors, rings, map_x, map_y)                     # step 6
    field_map = build_field_map(fields, image.shape)

    return dict(image=image, sector_rows=sector_rows, rings=rings, sectors=sectors,
                brightness=brightness, fields=fields, field_map=field_map, homography=homography)
