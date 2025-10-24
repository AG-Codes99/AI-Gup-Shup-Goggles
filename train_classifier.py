import pickle
import numpy as np
from sklearn.ensemble import RandomForestClassifier #machine learning algorithm that builds decision trees and combines their results for accuracy
from sklearn.model_selection import train_test_split #split your dataset into training and testing data
from sklearn.metrics import accuracy_score #measure how accurate your model is

# Load the processed dataset
data_dict = pickle.load(open('./data.pickle', 'rb')) #loads the dataset which has coordinates and corressponding labels
data = data_dict['data'] #contains normalized coordinates for each label (42 coordinates)
labels = data_dict['labels'] #contains gesture labels (A,B,C)

# Adjust for 1 hand only: 21 landmarks * 2 (x, y) = 42
TARGET_LENGTH = 21 * 2  # total coordinates

data_padded = []
for d in data: #for each set of 42 normalized coordinate in data
    if len(d) < TARGET_LENGTH:
        d = d + [0] * (TARGET_LENGTH - len(d))  # Pad with zeros if fewer features
    else:
        d = d[:TARGET_LENGTH]  # Trim if more
    
    data_padded.append(d) #consistent set of data

# Convert to NumPy arrays for training the model with scikit-learn
data_padded = np.array(data_padded)
labels = np.array(labels)

# Train/test split
x_train, x_test, y_train, y_test = train_test_split(
    data_padded, labels, test_size=0.2, stratify=labels, shuffle=True, random_state=42) #80% training, 20% testing
    # random_state=42 , every time you run the code, the shuffling and splitting will happen in exactly the same way.

# Train the model
model = RandomForestClassifier(n_estimators=200, random_state=42) #200 decision trees, same each time
model.fit(x_train, y_train) #trains the model on x and y coordinates

# Evaluate
y_predict = model.predict(x_test) #predicts from testing data and stores result in y_predict
score = accuracy_score(y_test, y_predict) #compares real value with predicted value and calculate accuracy score
print(f"Model Accuracy: {score * 100:.2f}%") # :.2f signifies that percentage should be upto 2 decimal places

# Save model which is trained here
with open('model.p', 'wb') as f:
    pickle.dump({'model': model}, f)
