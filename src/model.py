import tensorflow as tf
from tensorflow.keras import layers, models

def build_cnn_model(input_shape=(224, 224, 3)):
    REGULARIZATION_FACTOR = 0.001 
    DROPOUT_RATE = 0.6          

    # Data Augmentation
    data_augmentation = tf.keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.1),
    ])

    model = models.Sequential([
        layers.InputLayer(input_shape=input_shape),
        layers.Rescaling(1./255),
        data_augmentation,


        layers.Conv2D(16, (3, 3), padding='same', use_bias=False),
        layers.BatchNormalization(), 
        layers.Activation('relu'),
        layers.MaxPooling2D((2, 2)),


        layers.Conv2D(32, (3, 3), padding='same', use_bias=False),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D((2, 2)),


        layers.Flatten(),
        layers.Dropout(DROPOUT_RATE),
        
        layers.Dense(
            64,
            use_bias=False,
            kernel_regularizer=tf.keras.regularizers.l2(REGULARIZATION_FACTOR) 
        ),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        
        layers.Dense(1, activation='sigmoid')
    ])
    
    return model