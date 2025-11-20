import cv2
import numpy as np

def order_points(pts):
    # Initializes a list of coordinates that will be ordered 
    # such that the first entry is the top-left, the second is 
    # the top-right, the third is the bottom-right, and the 
    # fourth is the bottom-left.
    rect = np.zeros((4, 2), dtype="float32")
    
    # Sum of coordinates: top-left has the smallest sum, bottom-right has the largest sum
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)] # Top-Left
    rect[2] = pts[np.argmax(s)] # Bottom-Right

    # Difference of coordinates: top-right has the smallest difference, bottom-left has the largest
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)] # Top-Right
    rect[3] = pts[np.argmax(diff)] # Bottom-Left

    return rect

def four_point_transform(image, pts):
    # 1. Get ordered coordinates
    rect = order_points(pts)
    (tl, tr, br, bl) = rect

    # 2. Determine the dimensions of the new image
    # Calculate the width of the new image (max distance between bottom/top x-coordinates)
    widthA = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
    widthB = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
    maxWidth = max(int(widthA), int(widthB))

    # Calculate the height of the new image (max distance between right/left y-coordinates)
    heightA = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))
    heightB = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
    maxHeight = max(int(heightA), int(heightB))
    
    # 3. Define the destination points for the perspective transform (a perfect rectangle)
    dst = np.array([
        [0, 0], 
        [maxWidth - 1, 0], 
        [maxWidth - 1, maxHeight - 1], 
        [0, maxHeight - 1]], dtype="float32")

    # 4. Get the transformation matrix and apply the warp
    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, M, (maxWidth, maxHeight))
    
    return warped

def scan_document(image_path):
    # Load the image
    image = cv2.imread(image_path)
    
    # Pre-processing steps
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edged = cv2.Canny(blurred, 50, 100)

    # Find the contours
    contours, _ = cv2.findContours(edged.copy(), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    
    # Sort and filter the contours to find the largest one with 4 points (the document)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5] 
    screenCnt = None
    
    for c in contours:
        # Approximate the contour
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.04 * peri, True)
        
        # If the approximated contour has 4 points, we found the document
        if len(approx) == 4:
            screenCnt = approx
            break
            
    if screenCnt is not None:
        print("4-point document boundary found. Applying perspective transform.")
        
        # Apply the four point perspective transform to get the 'close view'
        warped = four_point_transform(image, screenCnt.reshape(4, 2))
        
        # Apply final OCR enhancements (Binarization)
        warped_gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
        final_scan = cv2.adaptiveThreshold(warped_gray, 255, 
                                           cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                           cv2.THRESH_BINARY, 11, 2)
    else:
        print("Could not find a clear 4-point document boundary. Applying global enhancement as fallback.")
        
        # FALLBACK: Apply enhancements to the entire original image
        fallback_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Use adaptive thresholding for high contrast/binarization
        final_scan = cv2.adaptiveThreshold(fallback_gray, 255, 
                                           cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                           cv2.THRESH_BINARY, 11, 2)
        
    # Save or convert to bytes for API
    if final_scan is not None:
        cv2.imwrite("scanned_or_enhanced.png", final_scan)
        print("Processing complete. Check 'scanned_or_enhanced.png'.")
        return final_scan
    
    return None

# Example Usage
final_image = scan_document('licencia_mia.jpeg')