from keras import optimizers
from keras.layers import Flatten, Dense, Dropout
from keras.models import Model


def fine_tune(base_model, method=0):

    if method == 0:
        x = base_model.output
        x = Flatten()(x)
        x = Dense(1024, activation="relu")(x)
        x = Dropout(0.5)(x)
        predictions = Dense(units=196, activation="softmax")(x)
        model = Model(inputs=base_model.input, outputs=predictions)
        print('efficientnet fine tune, success!')
        model.compile(optimizers.rmsprop(lr=0.0001, decay=1e-6), loss='categorical_crossentropy', metrics=['accuracy'])
        return model
    else:
        return base_model
