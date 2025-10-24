import os #interact with operating system
import cv2 #computer vision


DATA_DIR = './data' #folder called data
if not os.path.exists(DATA_DIR): #if the folder does not exist
    os.makedirs(DATA_DIR) #make this folder called data

number_of_classes = 36 #number of items/subfolders
dataset_size = 200 #no. of pictures it has to click

cap = cv2.VideoCapture(0) #0 refers to default camera in laptop, to access another camera, put 1

for j in range(number_of_classes): #for each folder out of 36 folders
    if not os.path.exists(os.path.join(DATA_DIR, str(j))): #if the subfolder does not exist,
        os.makedirs(os.path.join(DATA_DIR, str(j))) #make the subfolder

    print('Collecting data for class {}'.format(j)) #print that you've created the folder and are collecting pics

    done = False
    while True:
        ret, frame = cap.read() #ret is a boolean which tells if the frame was successfully read or not, frame contains captured image
        cv2.putText(frame, 'Ready? Press "Q" ! :)', (100, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 255, 0), 3,
                    cv2.LINE_AA)
        cv2.imshow('frame', frame) #shows the current frame window by the name frame
        if cv2.waitKey(25) == ord('q'): #if a "q" key is pressed for 25 milliseconds, the loop breaks , ord-ascii value
            break

    counter = 0
    while counter < dataset_size: 
        ret, frame = cap.read()
        cv2.imshow('frame', frame) #Helps the user visually see what is being recorded in real-time.
        cv2.waitKey(25) #Waits 25 milliseconds before capturing the next frame.
        cv2.imwrite(os.path.join(DATA_DIR, str(j), '{}.jpg'.format(counter)), frame) #saves the image to disk

        counter += 1

cap.release() #close the camera
cv2.destroyAllWindows() #CLOSE EVERYTHING
