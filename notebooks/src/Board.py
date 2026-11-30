import cv2
import numpy as np
import time

from src.config import *
from src.calibration import calibrate_from_video
from src.visualization import draw_fields
from src.field_detection import detect_fields
from src.dart_detection import find_dart, ellipse_mask
from src.scoring import field_at

class DartBoard:
    """Detect and manage a dartboard."""

    def __init__(self):
        # Frames
        self.frame = None
        self.frame_gray = None

        # Calibration results
        self.calibrated = False
        self.board_homography = None
        self.bullseye = None
        self.outer_ellipse = None
        self.inner_ellipse = None

        #Scoring Results
        self.fields_detected = False
        self.rings = None
        self.sectors = None
        self.fields = None
        self.field_map = None

    def update_frame(self, frame):
        """
        Update frame.

        Once the fields are found, the frame is first moved so that the board lies exactly
        where it was during calibration. Returns the frame that is used from here on.
        """
        if frame is None or frame.size == 0:
            raise ValueError("Invalid Frame Provided")

        if self.fields_detected:
            frame = self._align(frame)

        self.frame = frame
        self.frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return frame

    def _prepare_alignment(self, margin=30):
        """Picks corner points on the board that can be followed from frame to frame."""
        x, y, w, h = self.board_rect
        x1, y1 = max(x - margin, 0), max(y - margin, 0)
        self.align_box = (x1, y1, x + w + margin, y + h + margin)
        self.align_gray = self.frame_gray[y1:y + h + margin, x1:x + w + margin].copy()

        mask = ellipse_mask(self.frame_gray.shape, self.outer_ellipse)
        mask = mask[y1:y + h + margin, x1:x + w + margin]
        self.align_points = cv2.goodFeaturesToTrack(self.align_gray, 200, 0.02, 8, mask=mask)
        self.movement = np.eye(2, 3)

    def _align(self, frame, max_shift=15, min_agreement=0.6):
        """
        Undoes small movements of the board (it shakes and shifts when a dart hits it).

        The corner points are found again with optical flow, and RANSAC fits the shift,
        rotation and scale that most of them agree on. If too few agree (for example
        because someone is standing in front of the board), the last movement is kept.
        """
        x1, y1, x2, y2 = self.align_box
        gray = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
        found, status, _ = cv2.calcOpticalFlowPyrLK(
            self.align_gray, gray, self.align_points, None, winSize=(21, 21), maxLevel=3)

        ok = status.ravel() == 1
        if ok.sum() >= 10:
            offset = np.array([x1, y1], np.float32)
            movement, inliers = cv2.estimateAffinePartial2D(
                self.align_points[ok] + offset, found[ok] + offset,
                method=cv2.RANSAC, ransacReprojThreshold=1.5)

            if movement is not None and inliers.sum() >= min_agreement * len(self.align_points):
                centre = np.array([(x1 + x2) / 2, (y1 + y2) / 2, 1])
                if np.linalg.norm(movement @ centre - centre[:2]) <= max_shift:
                    self.movement = movement

        # WARP_INVERSE_MAP: fetch each pixel from where the board is now
        height, width = frame.shape[:2]
        return cv2.warpAffine(frame, self.movement, (width, height),
                              flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_REPLICATE)

    def calibrate(self, frame):
        """ Calibrate from frame """
        if frame is None or frame.size == 0:
            raise ValueError("Invalid Frame Provided")

        if not self.calibrated:
            result =  calibrate_from_video(frame)
            self.board_homography = result
            self.bullseye  = result["bullseye"]
            self.outer_ellipse = result["outer"]
            self.inner_ellipse = result["inner"]
            self.calibrated = True
        return True

    def detect_scoring_fields(self):
        if self.calibrated is False:
            raise ValueError("Board must be calibrated first")

        if not self.fields_detected:
            result = detect_fields(self.frame, self.board_homography)

            self.rings = result["rings"]
            self.sectors = result["sectors"]
            self.fields = result["fields"]
            self.field_map = result["field_map"]

            self.fields_detected = True
            self._prepare_board_crop()
            self._prepare_alignment()

        return True

    def _prepare_board_crop(self):
        """
        Computes everything about the board area that does not change between frames:
        the bounding box of the outer ellipse, the ellipse mask inside that box, and
        the fields moved into the box. Then every frame only has to be cropped and drawn
        on (about 400x400 pixels instead of the full 1920x1080 frame).
        """
        mask = ellipse_mask(self.frame.shape, self.outer_ellipse)
        x, y, w, h = cv2.boundingRect(cv2.findNonZero(mask))

        self.board_rect = (x, y, w, h)
        self.roi_mask = mask[y:y+h, x:x+w]
        self.roi_field_map = self.field_map[y:y+h, x:x+w]
        self.roi_fields = [
            {**field, "outline": field["outline"] - np.array([x, y], dtype=field["outline"].dtype)}
            for field in self.fields
        ]

    
    def draw_fields(self):
        if self.fields_detected is False:
            raise ValueError("Fields must be found first")
        
        return draw_fields(self.frame, self.fields, self.field_map)

    def get_angle(self):
        _, (width, height), _ = self.outer_ellipse

        major = max(width, height)
        minor = min(width, height)

        theta = np.arccos(minor / major)

        return np.degrees(theta)

    def detect_dart(self, before, tip_extension=1):
        """Locate a newly landed blue dart and score its estimated tip.

        `before` must be a FULL-SIZE frame from before this throw.
        Current frame is `self.frame`, set using update_frame().
        """
        if not self.fields_detected:
            raise ValueError("Detect the scoring fields first")

        # Allow the shaft and flights to extend past the board boundary. The same amount is
        # added to both axes: seen from the side the board gets narrow, but the darts do not.
        center, (width, height), angle = self.outer_ellipse
        padding = 0.25 * max(width, height)
        padded_ellipse = (center, (width + padding, height + padding), angle)
        mask = ellipse_mask(self.frame.shape, padded_ellipse)

        result = find_dart(before, self.frame, mask, tip_extension=tip_extension)
        result["field"] = None
        result["score"] = None

        if result["found"]:
            x, y = np.rint(result["tip"]).astype(int)
            height, width = self.field_map.shape
            if 0 <= x < width and 0 <= y < height:
                result["field"], result["score"] = field_at(
                    x, y, self.fields, self.field_map
                )
            else:
                result["field"], result["score"] = "Miss", 0

        return result

    def inner_drawn_fields(self, with_fields: bool = True):
        if self.fields_detected is False:
            raise ValueError("Fields must be found first")

        output = self.draw_fields()

        mask = (self.field_map >= 0).astype(np.uint8) * 255
        
        isolated = cv2.bitwise_and(output, output, mask=mask)

        x, y, w, h = cv2.boundingRect(cv2.findNonZero(mask))
        if with_fields:
            return isolated[y:y+h, x:x+w]
        else:
            return self.frame[y:y+h, x:x+w]

    def outer_drawn_fields(self, with_fields: bool = True):
        if self.fields_detected is False:
            raise ValueError("Fields must be found first")

        # Crop first, then draw: the box and mask were computed once in _prepare_board_crop()
        x, y, w, h = self.board_rect
        crop = self.frame[y:y+h, x:x+w]
        if with_fields:
            crop = draw_fields(crop, self.roi_fields, self.roi_field_map)

        isolated = cv2.bitwise_and(crop, crop, mask=self.roi_mask)
        return isolated, (x, y)
        
    

        

   