import os
from datetime import datetime

import numpy as np
from keras.preprocessing.image import ImageDataGenerator

from data_size import load_data_train_size
from fine_tune_dennet121 import fine_tune
from model_define import model_define
from model_visualize import model_plot

def train_model(model, steps_per_epoch, nEpochs, trainGenerator, valGenerator, validation_steps, resultPath, model_type='VGG16'):

    history = model.fit_generator(generator=trainGenerator, steps_per_epoch=steps_per_epoch, epochs=nEpochs,
                                  validation_data=valGenerator, validation_steps=validation_steps, shuffle=True,
                                  verbose=1, use_multiprocessing=True, workers=5)

    # Save model
    history_path = os.path.join(resultPath, '%s_Stanford_Cars2_modelHistory.npy' % (model_type))
    # serialize model to JSON
    model_json_path = os.path.join(resultPath, '%s_Stanford_Cars2_model_json.json' % (model_type))
    model_path = os.path.join(resultPath, '%s_Stanford_Cars2_modelArchitecture.h5' % (model_type))
    weights_path = os.path.join(resultPath, '%s_Stanford_Cars2_modelWeights.h5' % (model_type))

    np.save(history_path, history.history)
    model_json = model.to_json()
    with open(model_json_path, "w") as json_file:
        json_file.write(model_json)
        json_file.close()
    model.save(model_path)
    model.save_weights(weights_path)
    return history, model


model_type = 'DenseNet121'
train_data = 'data/train'
valid_data = 'data/valid'
NUM_TRAIN, NUM_TEST = load_data_train_size()
epochs = 20
batch_size = 32

if __name__ == "__main__":

    # pretrained
    model_base = model_define(modeltype=model_type, inputshape=(224, 224, 3))

    # fully connected layers for learning weights (fine-tune)
    modelUntrained = fine_tune(base_model=model_base)

    print(modelUntrained.summary())

    # Data Preprocessing and rescaling
    train_data_gen = ImageDataGenerator(rescale=1. / 255, rotation_range=30, width_shift_range=0.2,
                                        height_shift_range=0.2, shear_range=0.2, zoom_range=0.2,
                                        horizontal_flip=True, fill_mode='nearest')
    validation_data_gen = ImageDataGenerator(rescale=1. / 255)
    test_data_gen = ImageDataGenerator(rescale=1. / 255)

    train_generator = train_data_gen.flow_from_directory(train_data, target_size=(224, 224),
                                                         batch_size=batch_size, class_mode='categorical')

    validation_generator = validation_data_gen.flow_from_directory(valid_data, target_size=(224, 224),
                                                                   batch_size=batch_size, class_mode='categorical')
    steps_per_epoch = NUM_TRAIN // batch_size
    validation_steps = NUM_TEST // batch_size

    # model_plot(modelUntrained)

    history, modelTrained = train_model(model=modelUntrained, steps_per_epoch=steps_per_epoch, nEpochs=epochs,
                                        trainGenerator=train_generator, valGenerator=validation_generator,
                                        validation_steps=validation_steps, resultPath='model_save/', model_type=model_type)

    # evaluate(modelTrained, validation_generator, train_generator, batch_size)