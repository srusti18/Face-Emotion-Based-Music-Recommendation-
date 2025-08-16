from tensorflow.keras.models import load_model
from tensorflow.keras.utils import img_to_array
import cv2
import numpy as np
import random
import pygame
import time
import os
import tkinter as tk
from tkinter import messagebox

# Emotion labels and corresponding music genres
emotion_labels = ['Angry', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']
emotion_music_map = {
    'Angry': 'D:/project 6th sem/angry',
    'Fear': 'D:/project 6th sem/fear',
    'Happy': 'D:/project 6th sem/happy',
    'Neutral': 'D:/project 6th sem/neutral',
    'Sad': 'D:/project 6th sem/sad',
    'Surprise': 'D:/project 6th sem/surprise'
}

# Load emotion detection model
classifier = load_model(r'D:\project 6th sem\Emotion_Detection_CNN-main\model.h5')

# Load Haar cascade classifier for face detection
face_classifier = cv2.CascadeClassifier(r'D:\project 6th sem\Emotion_Detection_CNN-main'
                                        r'\haarcascade_frontalface_default.xml')

# Initialize pygame mixer for music playback
pygame.mixer.init()

# Function to play random music from the given emotion folder
def play_music(emotion):
    if emotion in emotion_music_map:
        music_directory = emotion_music_map[emotion]
        music_files = os.listdir(music_directory)
        if music_files:
            music_file = random.choice(music_files)
            music_path = os.path.join(music_directory, music_file)
            pygame.mixer.music.load(music_path)
            pygame.mixer.music.play()

# Quit button event handler
'''def quit_button_event(event, x, y, flags, param):
    global should_quit
    if event == cv2.EVENT_LBUTTONDOWN:
        if x >= quit_button_x and x <= quit_button_x + quit_button_width and \
           y >= quit_button_y and y <= quit_button_y + quit_button_height:
            should_quit = True'''

# Main program
cap = cv2.VideoCapture(0)
emotion = None
should_quit = False
emotion_locked = False  # Flag to indicate if the emotion is locked

# Create OpenCV window
cv2.namedWindow('Emotion Detector')
#cv2.setMouseCallback('Emotion Detector', quit_button_event)

# lock button dimensions
'''quit_button_x = 10
quit_button_y = 10
quit_button_width = 150
quit_button_height = 30'''

# # Create OpenCV window
#cv2.namedWindow('Emotion Detector')

while True:
    _, frame = cap.read()
    labels = []
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_classifier.detectMultiScale(gray)
    #or_message = "OR"
   # or_position = (20, 80)

    # Display "Press q to lock" message in the top-left corner
    quit_message = "Press 'q' to lock"
    quit_message_position = (2, 25)  
    cv2.putText(frame, quit_message, quit_message_position, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
   # cv2.putText(frame, or_message, or_position, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)

    # lock button code
    #cv2.rectangle(frame, (10, 10), (160, 40), (150, 123, 182), -1)
   # cv2.putText(frame, 'Tap to Lock', (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (100, 0, 255), 2)
        roi_gray = gray[y:y + h, x:x + w]
        roi_gray = cv2.resize(roi_gray, (48, 48), interpolation=cv2.INTER_AREA)

        if np.sum([roi_gray]) != 0:
            roi = roi_gray.astype('float') / 255.0
            roi = img_to_array(roi)
            roi = np.expand_dims(roi, axis=0)
            prediction = classifier.predict(roi)[0]
            label = emotion_labels[prediction.argmax()]
            label_position = (x, y)
            cv2.putText(frame, label, label_position, cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            emotion = label
        else:
            cv2.putText(frame, 'No Faces', (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow('Emotion Detector', frame)

    # Check if the lock button was clicked
    if should_quit or cv2.waitKey(1) & 0xFF == ord('q'):
        # Release the video capture and close the OpenCV window
        cap.release()
      #  cv2.destroyAllWindows()

        # Lock the emotion and play music
        if emotion is not None and not emotion_locked:
            emotion_locked = True
            play_music(emotion)

        # tkinter interface 
        if emotion_locked:
            root = tk.Tk()
            root.title("Music Playback")
            label_font = ("Helvetica", 20)
            message = f"Music is played from the emotion: {emotion}"
            label = tk.Label(root, text=message, padx=100, pady=100,font=label_font,background="purple")
            label.pack()

            def close_window():
                root.destroy()

            close_button = tk.Button(root, text="Close", command=close_window,padx=50,pady=5)
            close_button.pack()

            root.mainloop()

            break