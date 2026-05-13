import numpy as np
import cv2
from skimage import morphology

EPS = 1e-6
TYPE = np.float64


def normalize_input(pred: np.ndarray, gt: np.ndarray):
    """Normalize input to 0-1 range and ensure binary GT."""
    if pred.shape != gt.shape:
        pred = cv2.resize(pred, gt.shape[::-1], interpolation=cv2.INTER_LINEAR)

    pred = pred.astype(TYPE)
    pred_min, pred_max = pred.min(), pred.max()
    if pred_max != pred_min:
        pred = (pred - pred_min) / (pred_max - pred_min + EPS)

    gt = (gt > 127) if gt.max() > 1 else (gt > 0.5)
    return pred, gt


class TMeasure:
    def __init__(self, alpha: float = 0.8):
        """
        Args:
            alpha (float): Weight for topology (vs boundary). Default is 0.8.
        """
        self.scores = []
        self.alpha = alpha

    def _get_threshold(self, img):
        return 0.5

    def _get_adaptive_threshold(self, img):
        return min(2 * img.mean(), 0.95)

    def _cal_soft_iou(self, pred, gt):
        gt_float = gt.astype(TYPE)
        inter = pred * gt_float
        union = pred + gt_float - inter
        return np.sum(inter) / (np.sum(union) + EPS)

    def _cal_connectivity(self, pred, gt):
        th = self._get_threshold(pred)
        bin_pred = (pred > th)

        # Connected Component Analysis for GT
        num_gt, labels_gt, stats_gt, _ = cv2.connectedComponentsWithStats(gt.astype(np.uint8), connectivity=8)

        if num_gt <= 1:
            return 1.0 if bin_pred.sum() == 0 else 0.0

        score_sum = 0
        gt_total = np.sum(gt)

        # Iterate over each GT component
        for i in range(1, num_gt):
            x, y, w, h, area = stats_gt[i]

            # ROI processing for efficiency
            gt_roi_labels = labels_gt[y:y + h, x:x + w]
            pred_roi_bin = bin_pred[y:y + h, x:x + w]

            gt_mask_roi = (gt_roi_labels == i)
            pred_in_region_roi = pred_roi_bin & gt_mask_roi

            inter_area = np.sum(pred_in_region_roi)

            if inter_area == 0:
                ratio = 0
            else:
                # Internal connectivity check
                region_u8 = pred_in_region_roi.astype(np.uint8)
                num_labels, _, stats, _ = cv2.connectedComponentsWithStats(region_u8, connectivity=8)

                if num_labels <= 1:
                    ratio = 0
                else:
                    max_area = stats[1:, cv2.CC_STAT_AREA].max()
                    ratio = max_area / inter_area

            score_sum += ratio * (area / gt_total)

        return score_sum

    def _cal_boundary(self, pred, gt):
        h, w = gt.shape
        diagonal = np.sqrt(h ** 2 + w ** 2)
        tolerance_r = int(min(max(1, diagonal * 0.005), 5))

        # Gradient calculation
        pred_float = pred.astype(TYPE)
        grad_mag_p = np.sqrt(
            cv2.Sobel(pred_float, cv2.CV_64F, 1, 0, ksize=3) ** 2 +
            cv2.Sobel(pred_float, cv2.CV_64F, 0, 1, ksize=3) ** 2
        )

        gt_float = gt.astype(TYPE)
        grad_mag_g = np.sqrt(
            cv2.Sobel(gt_float, cv2.CV_64F, 1, 0, ksize=3) ** 2 +
            cv2.Sobel(gt_float, cv2.CV_64F, 0, 1, ksize=3) ** 2
        )

        # Tolerance band generation
        gt_edge_binary = (grad_mag_g > 0.5)
        mask_gt_tolerance = cv2.dilate(gt_edge_binary.astype(np.uint8), morphology.disk(tolerance_r), iterations=1) > 0

        pred_edge_binary = (grad_mag_p > 0.5)
        mask_pred_tolerance = cv2.dilate(pred_edge_binary.astype(np.uint8), morphology.disk(tolerance_r),
                                         iterations=1) > 0

        # Precision & Recall
        tp_precision = np.sum(grad_mag_p[mask_gt_tolerance])
        total_pred_energy = np.sum(grad_mag_p)

        tp_recall = np.sum(grad_mag_g[mask_pred_tolerance])
        total_gt_energy = np.sum(grad_mag_g)

        if total_pred_energy == 0 and total_gt_energy == 0:
            return 1.0
        elif total_pred_energy == 0 or total_gt_energy == 0:
            return 0.0

        precision = tp_precision / (total_pred_energy + EPS)
        recall = tp_recall / (total_gt_energy + EPS)

        return 2 * precision * recall / (precision + recall + EPS)

    def step(self, pred: np.ndarray, gt: np.ndarray):
        """
        Update state with a single pair of prediction and ground truth.
        """
        pred, gt = normalize_input(pred, gt)

        iou = self._cal_soft_iou(pred, gt)
        conn = self._cal_connectivity(pred, gt)
        bnd = self._cal_boundary(pred, gt)

        tm = iou * (self.alpha * conn + (1 - self.alpha) * bnd)
        self.scores.append(tm)

    def get_results(self):
        """Return the mean Tm score."""

        return {"Tm": np.mean(self.scores) if self.scores else 0.0}
