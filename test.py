import os

import cv2 as cv
import numpy as np
import scipy.io as sio
from tqdm import tqdm

from re_train_car import load_mode
from train_car import model_type

num_samples, predictions_model = 8041, []
model = load_mode(model_type, 0)

for i in tqdm(range(num_samples)):
    filename = os.path.join('data/test', '%05d.jpg' % (i + 1))
    bgr_img = cv.imread(filename)
    rgb_img = cv.resize(cv.cvtColor(bgr_img, cv.COLOR_BGR2RGB) / 255, (224, 224))
    rgb_img = np.expand_dims(rgb_img, 0)
    predicts = model.predict(rgb_img)
    class_id = np.argmax(predicts)
    predictions_model.append(class_id)

from sklearn.metrics import accuracy_score

labels = sio.loadmat('data/cars_test_annos_withlabels.mat')
predictions_test = np.array(labels['annotations']['class'], dtype=np.int) - 1
predictions_test = predictions_test.squeeze()
predictions_model = np.array(predictions_model)
score = accuracy_score(predictions_test, predictions_model)
print(str("percentage eval:" + "%.2f" % score + "%"))
