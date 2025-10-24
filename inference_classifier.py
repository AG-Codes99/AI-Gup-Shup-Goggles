import pickle
import cv2
import mediapipe as mp
import numpy as np
import pygame
from gtts import gTTS #google text to speech

# Load trained model
model_dict = pickle.load(open('./model.p', 'rb'))
model = model_dict['model']

# Initialize MediaPipe for hands
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles
hands = mp_hands.Hands(static_image_mode=False, min_detection_confidence=0.4, max_num_hands=1)

# Label dictionary
labels_dict = {
    0: 'A', 1: 'B', 2: 'C', 3: 'D', 4: 'E', 5: 'F', 6: 'G', 7: 'H', 8: 'I', 9: 'J',
    10: 'K', 11: 'L', 12: 'M', 13: 'N', 14: 'O', 15: 'P', 16: 'Q', 17: 'R', 18: 'S', 19: 'T',
    20: 'U', 21: 'V', 22: 'W', 23: 'X', 24: 'Y', 25: 'Z', 26: '1', 27: '2', 28: '3',
    29: '4', 30: '5', 31: '6', 32: '7', 33: '8', 34: '9', 35: '10'
}

# Initialize camera
cap = cv2.VideoCapture(0)
xname = ''
last_char = None

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Convert BGR to RGB for MediaPipe
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(frame_rgb)

    x_, y_ = [], []
    data_aux = []

    if results.multi_hand_landmarks:
        hand_landmarks = results.multi_hand_landmarks[0]  # Use only the first detected hand

        for lm in hand_landmarks.landmark:
            x_.append(lm.x)
            y_.append(lm.y)

        # Normalize landmarks
        min_x, min_y = min(x_), min(y_)
        for i in range(len(x_)):
            data_aux.append(x_[i] - min_x)
            data_aux.append(y_[i] - min_y)

        # Ensure correct length (1 hand = 21 landmarks × 2)
        TARGET_FEATURES = 42
        if len(data_aux) > TARGET_FEATURES:
            data_aux = data_aux[:TARGET_FEATURES]
        else:
            while len(data_aux) < TARGET_FEATURES:
                data_aux.append(0)

        # Make prediction
        prediction = model.predict([np.asarray(data_aux)])[0]
        probas = model.predict_proba([np.asarray(data_aux)])

        # Find class index properly (no np.argmax)
        class_index = list(model.classes_).index(prediction)
        confidence = probas[0][class_index] * 100

        predicted_character = labels_dict[int(prediction)]
        prediction_text = f"{predicted_character} {confidence:.2f}%"

        # Draw bounding box
        H, W, _ = frame.shape
        x1, y1 = int(min(x_) * W) - 10, int(min(y_) * H) - 10
        x2, y2 = int(max(x_) * W) + 10, int(max(y_) * H) + 10
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 4)

        # Put text
        cv2.putText(frame, prediction_text, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 255), 3, cv2.LINE_AA)

        # Draw landmarks
        mp_drawing.draw_landmarks(
            frame, hand_landmarks, mp_hands.HAND_CONNECTIONS,
            mp_drawing_styles.get_default_hand_landmarks_style(),
            mp_drawing_styles.get_default_hand_connections_style()
        )

        # Speak only on change
        if predicted_character != last_char: #prevents repetition of same character again and again
            xname += predicted_character #adds new predicted character to old set of predictions
            last_char = predicted_character #latest prediction will be the current prediction

            print(f"Predicted: {predicted_character} ({confidence:.2f}%)")

            myobj = gTTS(text=predicted_character, lang='en') #Specifies the text to be converted into speech
            audio_file = f"{predicted_character}.mp3" #makes audiofile
            myobj.save(audio_file) #saves audiofile

            pygame.mixer.init() #This prepares the system to play sounds.
            pygame.mixer.music.load(audio_file) #loads the saved audiofile for playing
            pygame.mixer.music.play() #plays the audio

    # Show frame
    cv2.imshow('frame', frame)
    if cv2.waitKey(20) & 0xFF == 27:  # Using bitwise (&) operator, only the lower 8 bits of the return value are considered, which correspond to the key pressed , 27 is the ASCII value for the Escape (ESC) key
        break

# Release resources
cap.release()
cv2.destroyAllWindows()
