"""TensorFlow/Keras implementation of the original ML-Net architecture."""

import math
import os

import h5py
import tensorflow as tf
from tensorflow import keras

from config import shape_c_gt, shape_r_gt
from eltwise_product import EltWiseProduct


def get_weights_vgg16(h5_file, layer_id):
    group = h5_file["layer_{}".format(layer_id)]
    return [group["param_{}".format(i)][()]
            for i in range(group.attrs["nb_params"])]


def ml_net_model(img_rows=480, img_cols=640, downsampling_factor_net=8,
                 downsampling_factor_product=10,
                 vgg_weights_path=None):
    """Build ML-Net, loading convolution weights from the original HDF5 file."""
    if vgg_weights_path is None:
        vgg_weights_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                        "vgg16_weights.h5")
    if not os.path.isfile(vgg_weights_path):
        raise FileNotFoundError("VGG-16 weights not found: {}".format(vgg_weights_path))
    layers = keras.layers
    inputs = keras.Input(shape=(img_rows, img_cols, 3), name="image")
    with h5py.File(vgg_weights_path, "r") as weights_file:
        def conv(x, layer_id, filters, name):
            weights = get_weights_vgg16(weights_file, layer_id)
            kernel, bias = weights
            # Original ML-Net HDF5 kernels use Theano OIHW ordering;
            # TensorFlow Conv2D expects HWIO.
            kernel = tf.transpose(kernel, (2, 3, 1, 0))
            return layers.Conv2D(
                filters, 3, padding="same", activation="relu",
                kernel_initializer=keras.initializers.Constant(kernel.numpy()),
                bias_initializer=keras.initializers.Constant(bias),
                name=name,
            )(x)

        x = conv(inputs, 1, 64, "conv1_1")
        x = conv(x, 3, 64, "conv1_2")
        x = layers.MaxPooling2D(2, strides=2, padding="same")(x)
        x = conv(x, 6, 128, "conv2_1")
        x = conv(x, 8, 128, "conv2_2")
        x = layers.MaxPooling2D(2, strides=2, padding="same")(x)
        x = conv(x, 11, 256, "conv3_1")
        x = conv(x, 13, 256, "conv3_2")
        x = conv(x, 15, 256, "conv3_3")
        conv3_pool = layers.MaxPooling2D(2, strides=2, padding="same",
                                         name="conv3_pool")(x)
        x = conv(conv3_pool, 18, 512, "conv4_1")
        x = conv(x, 20, 512, "conv4_2")
        x = conv(x, 22, 512, "conv4_3")
        conv4_pool = layers.MaxPooling2D(2, strides=1, padding="same",
                                         name="conv4_pool")(x)
        x = conv(conv4_pool, 25, 512, "conv5_1")
        x = conv(x, 27, 512, "conv5_2")
        conv5_3 = conv(x, 29, 512, "conv5_3")

    x = layers.Concatenate(name="multi_level_features")(
        [conv3_pool, conv4_pool, conv5_3])
    x = layers.Dropout(0.5)(x)
    x = layers.Conv2D(64, 3, padding="same", activation="relu",
                      kernel_initializer="glorot_normal", name="encoding")(x)
    x = layers.Conv2D(1, 1, activation="relu",
                      kernel_initializer="glorot_normal", name="saliency")(x)
    rows_elt = math.ceil(img_rows / downsampling_factor_net) // downsampling_factor_product
    cols_elt = math.ceil(img_cols / downsampling_factor_net) // downsampling_factor_product
    if rows_elt < 1 or cols_elt < 1:
        raise ValueError("Input resolution is too small for prior downsampling")
    outputs = EltWiseProduct(
        downsampling_factor=downsampling_factor_product,
        name="spatial_prior",
    )(x)
    outputs = layers.Activation("relu")(outputs)
    return keras.Model(inputs=inputs, outputs=outputs, name="MLNet")


def loss(y_true, y_pred):
    """Original normalized, saliency-weighted squared error."""
    max_y = tf.reduce_max(y_pred, axis=(1, 2), keepdims=True)
    normalized = tf.math.divide_no_nan(y_pred, max_y)
    return tf.reduce_mean(tf.square(normalized - y_true) /
                          (1.0 - y_true + 0.1))
