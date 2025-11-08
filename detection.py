import cv2
import numpy as np
import math

def check_color_percentage(mask, area_total, area_threshold=0.20):
    """
    check if color fills up at least area_threshold of the total_circle_area
    """
    # count # of non-zero pixels in the color mask
    num_pixels = cv2.countNonZero(mask)
    # calculate what percentage of the circle this color fills
    p = num_pixels / area_total
    
    #print(f"Percent: {p:.2f}")
    
    if p >= area_threshold:
        return True
    return False


def main_webcam():
    """
    runs the detection logic on a webcam
    """
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error opening webcam")
        return

    # HSV ranges - adjust later with gui
    lower_red1 = np.array([0, 70, 50])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([170, 70, 50])
    upper_red2 = np.array([179, 255, 255])
    
    lower_green = np.array([40, 70, 50])
    upper_green = np.array([80, 255, 255])
    
    lower_blue = np.array([100, 70, 50])
    upper_blue = np.array([140, 255, 255])
    
    # noise removal kernel
    kernel = np.ones((5, 5), np.uint8)

    while True:
        # read a frame from the webcam
        # ret holds boolean -> frame successful?
        ret, image = cap.read()
        if not ret:
            print("Failed to get frames")
            break
            
        # flip image (mirror view)
        image = cv2.flip(image, 1)
        # make copy (detection on the image, drawing on the output_image)
        output_image = image.copy()

        # find circle
        # convert to grayscale and blur to help circle detection
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray_blurred = cv2.medianBlur(gray, 5)
        
        circles = cv2.HoughCircles(
            gray_blurred, 
            cv2.HOUGH_GRADIENT, 
            dp=1.2, 
            minDist=100,
            param1=100, 
            # maybe higher param2 -> only detects perfect circle
            param2=80, 
            minRadius=10, 
            maxRadius=200
        )
        
        # default
        status_text = "FAILURE"
        status_color = (0, 0, 255) # Red
        detections = [False, False, False]

        if circles is not None:
            # (x, y, radius) to integers
            circles = np.round(circles[0, :]).astype("int")
            
            # for now, only process the *first* circle found
            (x, y, r) = circles[0]
            
            # isolate circle
            # create black image (mask)
            circle_mask = np.zeros(image.shape[:2], dtype="uint8")
            # white, filled-in circle on the mask
            cv2.circle(circle_mask, (x, y), r, 255, -1)
            # cut the circle from the main image
            isolated_circle = cv2.bitwise_and(image, image, mask=circle_mask)

            # color analysis inside the circle
            # isolated circle to HSV
            hsv_isolated = cv2.cvtColor(isolated_circle, cv2.COLOR_BGR2HSV)

            # create color masks
            mask_red1 = cv2.inRange(hsv_isolated, lower_red1, upper_red1)
            mask_red2 = cv2.inRange(hsv_isolated, lower_red2, upper_red2)
            mask_red = cv2.bitwise_or(mask_red1, mask_red2)
            mask_green = cv2.inRange(hsv_isolated, lower_green, upper_green)
            mask_blue = cv2.inRange(hsv_isolated, lower_blue, upper_blue)

            # clean masks (remove noise)
            clean_mask_red = cv2.morphologyEx(mask_red, cv2.MORPH_OPEN, kernel)
            clean_mask_green = cv2.morphologyEx(mask_green, cv2.MORPH_OPEN, kernel)
            clean_mask_blue = cv2.morphologyEx(mask_blue, cv2.MORPH_OPEN, kernel)
            
            # check
            total_area = math.pi * (r ** 2)
            
            is_red_found = check_color_percentage(clean_mask_red, total_area)
            is_green_found = check_color_percentage(clean_mask_green, total_area)
            is_blue_found = check_color_percentage(clean_mask_blue, total_area)

            detections = [is_red_found, is_green_found, is_blue_found]
            detection_count = sum(detections)

            # status text update
            if detection_count >= 2:
                status_text = "SUCCESS"
                status_color = (0, 255, 0)
            else:
                status_text = "FAILURE"
                status_color = (0, 165, 255)

            # draw detected circle and center on the output image
            cv2.circle(output_image, (x, y), r, status_color, 4)
            cv2.circle(output_image, (x, y), 2, (0, 128, 255), 3)
            
            # show the isolated circle in a new window
            cv2.imshow("Isolated Target", isolated_circle)
            # cv2.imshow("Red Mask", clean_mask_red)
            # cv2.imshow("Blue Mask", clean_mask_blue)
            # cv2.imshow("Green Mask", clean_mask_green)

        (r_found, g_found, b_found) = detections
        cv2.putText(output_image, status_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, status_color, 2, cv2.LINE_AA)
        cv2.putText(output_image, f"R:{r_found}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
        cv2.putText(output_image, f"G:{g_found}", (10, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(output_image, f"B:{b_found}", (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2, cv2.LINE_AA)

        cv2.imshow("view", output_image)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main_webcam()