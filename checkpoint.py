from datetime import datetime

import numpy as np
from keras.callbacks import ModelCheckpoint, EarlyStopping, CSVLogger, ReduceLROnPlateau

from clr_callback import CyclicLR


def checkpoint(train_size, batch_size):

    train_steps = np.ceil(float(train_size) / float(batch_size))
    BEST_WEIGHTS = 'checkpoints/weight_fold_%s.hdf5' % (datetime.now().strftime('%Y-%m-%d_%H-%M-%S'))
    TRAINING_LOG = 'logs/trainlog_fold_%s.csv' % (datetime.now().strftime('%Y-%m-%d_%H-%M-%S'))

    clr = CyclicLR(base_lr=1e-7, max_lr=2e-4, step_size=4 * train_steps, mode='exp_range', gamma=0.99994)
    early_stop = EarlyStopping(monitor='val_acc', patience=20, verbose=1, mode='max')
    save_checkpoint = ModelCheckpoint(BEST_WEIGHTS, monitor='val_acc', verbose=1, save_weights_only=True,
                                      save_best_only=True, mode='max')
    csv_logger = CSVLogger(TRAINING_LOG, append=False)
    callbacks = [early_stop, save_checkpoint, csv_logger, clr]
    return callbacks
def checkpoint_v2():
    early_stop = EarlyStopping(monitor='val_loss', patience=8, verbose=1, min_delta=1e-4)
    reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.1, patience=4, verbose=1, min_delta=1e-4)
    callbacks = [early_stop, reduce_lr]
    return callbacks
