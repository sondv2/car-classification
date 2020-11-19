import keras
from keras.layers import Flatten, Dense, Dropout, BatchNormalization
from keras.models import Model

def fine_tune(base_model, method=0):

    # Some adjustments can be made in this function
    if method == 0:
        # fully connected layers for learning weights (fine-tune)
        x = base_model.output
        x = Flatten()(x)
        x = BatchNormalization(axis=-1, momentum=0.99, epsilon=0.01, center=True, scale=True)(x)
        x = Dense(4096, activation='relu')(x)
        x = Dropout(0.7)(x)
        x = Dense(512, activation='relu')(x)
        x = Dropout(0.7)(x)
        pred = Dense(196, activation='softmax')(x)
        model = Model(inputs=base_model.input, outputs=pred)

        adam = keras.optimizers.Adam(lr=0.0001, beta_1=0.9, beta_2=0.999, epsilon=None, decay=0.0, amsgrad=False)

        model.compile(loss='categorical_crossentropy', optimizer=adam, metrics=['categorical_accuracy'])
        print('Model compiled!')
        # model = multi_gpu_model(model, gpus=5)
        return model

    else:
        return base_model