import keras
from keras.layers import Flatten, Dense, BatchNormalization
from keras.models import Model


def fine_tune(base_model, method=0):

    if method == 0:
        x = base_model.output
        x = Flatten()(x)
        x = BatchNormalization(axis=-1, momentum=0.99, epsilon=0.01, center=True, scale=True)(x)
        x = Dense(1024, activation='relu')(x)
        predictions = Dense(196, activation='softmax')(x)
        model = Model(inputs=base_model.input, outputs=predictions)
        print('Inception V3 fine tune, success!')
        adam = keras.optimizers.Adam(lr=0.0001, beta_1=0.9, beta_2=0.999, epsilon=None, decay=0.0, amsgrad=False)

        model.compile(loss='categorical_crossentropy', optimizer=adam, metrics=['categorical_accuracy'])
        print('Model compiled!')
        return model
    else:
        return base_model
