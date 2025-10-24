import os
import pickle #serializing, deserializing, it lets you save Python objects to a file and load them back later.
import cv2
import mediapipe as mp #provides ready-to-use, fast, and efficient computer vision models

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands #handles hand detection and tracking
mp_drawing = mp.solutions.drawing_utils #used to draw landmarks and lines
mp_drawing_style = mp.solutions.drawing_styles #loads pre-existing styles for visuals

hands = mp_hands.Hands(static_image_mode=False, min_detection_confidence=0.4, max_num_hands=2, model_complexity=1)

# Dataset Directory
DATA_DIR = './data'

# Storage for training data
data = []
labels = []

for dir_ in os.listdir(DATA_DIR):  # Iterate over each subfolder in data folder (class labels)
    for img_path in os.listdir(os.path.join(DATA_DIR, dir_)):  # Iterate over images in the subfolder
        data_aux = []
        x_ = []
        y_ = []

        # Read Image
        img = cv2.imread(os.path.join(DATA_DIR, dir_, img_path)) #reads each image from 0-199
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) #for cv2 as it reads only in BGR format, but mediapipe expects in RGB format

        results = hands.process(img_rgb) #contains detected hands, each with 21 landmarks

        if results.multi_hand_landmarks: #runs the next block if one or more hands were found in the image
            for hand_landmarks in results.multi_hand_landmarks: #hand_landmarks represents 21 keypoints for hand
                hand_x = [] #x-coordinates
                hand_y = [] #y-coordinates

                # Extract landmark positions for each hand
                for i in range(len(hand_landmarks.landmark)):  # 21 landmarks per hand
                    
                    #Gets the x and y coordinates of each landmark.
                    x = hand_landmarks.landmark[i].x 
                    y = hand_landmarks.landmark[i].y

                    #adds coordinates to list
                    hand_x.append(x)
                    hand_y.append(y)

                # Normalize coordinates within each hand , makes the model independent of hand position and scale.
                # Subtracts the minimum x and minimum y from the current x and y to normalize the hand’s position.

                for i in range(len(hand_landmarks.landmark)):
                    data_aux.append(hand_x[i] - min(hand_x))
                    data_aux.append(hand_y[i] - min(hand_y))

                # Store x, y for bounding box calculation
                x_.extend(hand_x)
                y_.extend(hand_y)

        # If no hands detected, store an empty frame to maintain dataset integrity
        if len(data_aux) == 0:
            data_aux = [0] * 42  # Placeholder if no hand is detected (21 landmarks * 2)

        # Save data and labels
        data.append(data_aux)
        labels.append(dir_)

        print(f"Processed Image: {img_path} | Label: {dir_} | Hands Detected: {len(results.multi_hand_landmarks) if results.multi_hand_landmarks else 0}")

# Save data to a pickle file
with open('data.pickle', 'wb') as f:
    pickle.dump({'data': data, 'labels': labels}, f)

print("Data collection complete. Saved to 'data.pickle'.")

# pickle.dump() - This function serializes (converts to bytes) a Python object and writes it to a file
# f - This is the file object opened in write-binary mode ('wb').
