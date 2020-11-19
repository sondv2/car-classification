import efficientnet.keras as efn
from keras.applications.inception_v3 import InceptionV3
from keras.applications.vgg16 import VGG16
from keras.applications.vgg19 import VGG19
from keras.applications import densenet

def freeze_layers(model, pos=0):
    for layer in model.layers[:pos]:
        layer.trainable = False

def model_define(modeltype, inputshape):
    if modeltype == 'VGG16':
        model = VGG16(include_top=False, weights='imagenet', input_tensor=None, input_shape=inputshape, pooling=None)
        freeze_layers(model)
        print('Model: VGG 16, weights loaded!')

    elif modeltype == 'InceptionV3':
        model = InceptionV3(include_top=False, weights='imagenet', input_shape=inputshape)
        freeze_layers(model)
        print('Model:InceptionV3, weights loaded!')
    elif modeltype == 'VGG19':
        model = VGG19(include_top=False, weights='imagenet', input_tensor=None, input_shape=inputshape, pooling=None)
        freeze_layers(model)
        print('Model: VGG 19, weights loaded!')
    elif modeltype == 'EfficientNetB3':
        model = efn.EfficientNetB3(include_top=False, weights='imagenet', input_tensor=None, input_shape=inputshape, pooling=None)
        freeze_layers(model)
        print('Model: EfficientNetB3, weights loaded!')
    elif modeltype == 'DenseNet121':
        model = densenet.DenseNet121(include_top=False, weights='imagenet', input_shape=inputshape, pooling='avg')
        freeze_layers(model)
        print('Model: DenseNet121, weights loaded!')
    else:
        pass

    return model
