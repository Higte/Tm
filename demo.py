import cv2
import numpy as np
from t_measure import TMeasure


def main():
    # Load your sample images
    pred = cv2.imread('examples/pred2.png', cv2.IMREAD_GRAYSCALE)
    gt = cv2.imread('examples/GT.png', cv2.IMREAD_GRAYSCALE)

    # Initialize metric
    metric = TMeasure(alpha=0.8)

    # Calculate
    metric.step(pred, gt)

    # Get result
    result = metric.get_results()
    print(f"Tm Score: {result['Tm']:.4f}")


if __name__ == "__main__":
    main()