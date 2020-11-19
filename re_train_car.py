import keras
from keras.models import model_from_json
from keras.preprocessing.image import ImageDataGenerator

from data_size import load_data_train_size
from evaluation import evaluate
from train_car import train_model, model_type

model_type = model_type
train_data = 'data/train'
valid_data = 'data/valid'
NUM_TRAIN, NUM_TEST = load_data_train_size()
epochs = 20
batch_size = 32

def load_reconstructed_mode(model_type='VGG16', method=0):
    if method == 0:
        loaded_model = keras.models.load_model("model_save/%s_Stanford_Cars2_modelArchitecture.h5" % (model_type))
        return loaded_model
    else:
        json_file = open('model_save/%s_Stanford_Cars2_model_json.json' % (model_type), 'r')
        loaded_model_json = json_file.read()
        json_file.close()
        loaded_model = model_from_json(loaded_model_json)
        loaded_model.load_weights("model_save/%s_Stanford_Cars2_modelWeights.h5" % (model_type))
        return loaded_model

if __name__ == "__main__":

    # It can be used to reconstruct the model identically.

    reconstructed_model = load_reconstructed_mode()

    print('Model compiled!')
    print(reconstructed_model.summary())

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

    history, modelTrained = train_model(model=reconstructed_model, steps_per_epoch=steps_per_epoch, nEpochs=epochs,
                                        trainGenerator=train_generator, valGenerator=validation_generator,
                                        validation_steps=validation_steps, resultPath='model_save/')
    # Evaluate on validation data
    evaluate(modelTrained, validation_generator, train_generator, batch_size)

