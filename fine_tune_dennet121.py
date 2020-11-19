from keras.layers import Dense, GlobalAveragePooling2D
from keras.models import Model
from keras.utils import multi_gpu_model

def fine_tune(base_model, method=0):

    if method == 0:
        x = base_model.output
        x = GlobalAveragePooling2D()(x)
        x = Dense(1024, activation='relu')(x)
        predictions = Dense(196, activation='softmax')(x)

        model = Model(inputs=base_model.input, outputs=predictions)

        model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
        print('Model compiled!')
        model = multi_gpu_model(model, gpus=5)
        return model
    else:
        return base_model
