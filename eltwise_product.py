"""Learned, smoothly upsampled multiplicative spatial prior."""

import tensorflow as tf
from tensorflow import keras


@keras.utils.register_keras_serializable(package="MLNet")
class EltWiseProduct(keras.layers.Layer):
    def __init__(self, downsampling_factor=10, **kwargs):
        super().__init__(**kwargs)
        self.downsampling_factor = int(downsampling_factor)

    def build(self, input_shape):
        height, width = input_shape[1:3]
        if height is None or width is None:
            raise ValueError("EltWiseProduct requires fixed spatial dimensions")
        self.prior = self.add_weight(
            name="prior",
            shape=(1, height // self.downsampling_factor,
                   width // self.downsampling_factor, 1),
            initializer="zeros",
            regularizer=keras.regularizers.l2(
                1.0 / ((height // self.downsampling_factor) *
                       (width // self.downsampling_factor))
            ),
            trainable=True,
        )
        super().build(input_shape)

    def call(self, inputs):
        prior = tf.image.resize(
            1.0 + self.prior,
            tf.shape(inputs)[1:3],
            method="bilinear",
            antialias=False,
        )
        return inputs * prior

    def get_config(self):
        config = super().get_config()
        config.update({"downsampling_factor": self.downsampling_factor})
        return config
