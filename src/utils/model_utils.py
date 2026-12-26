"""Arsitektur: CNN Baseline (dari nol) dan ResNet50 (transfer learning).

Kedua model punya struktur sama:  Input -> backbone -> GAP -> Dense -> Dropout -> softmax.
Nama layer yang konsisten ("backbone", "gap", "fc", "drop", "pred") memudahkan Grad-CAM.
"""
from tensorflow import keras
from tensorflow.keras import layers

from src.utils import config as C

ops = keras.ops
MEAN_BGR = [103.939, 116.779, 123.68]  # rata-rata ImageNet (urutan BGR)


@keras.utils.register_keras_serializable(package="uap")
class ResNetPreprocess(layers.Layer):
    """Preprocessing bawaan ResNet50: RGB -> BGR lalu kurangi mean ImageNet."""

    def call(self, x):
        x = ops.cast(x, "float32")
        x = ops.flip(x, axis=-1)
        return x - ops.convert_to_tensor(MEAN_BGR, dtype="float32")


def _conv_block(x, filters, pool=True):
    for _ in range(2):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
    return layers.MaxPooling2D()(x) if pool else x


def build_cnn_backbone():
    inp = keras.Input(shape=C.IMG_SIZE + (3,))
    x = layers.Rescaling(1.0 / 255)(inp)
    for f in (32, 64, 128, 256):
        x = _conv_block(x, f)
        x = layers.SpatialDropout2D(0.1)(x)  # menahan overfitting
    x = _conv_block(x, 512, pool=False)  # peta fitur terakhir untuk Grad-CAM
    return keras.Model(inp, x, name="backbone")


def build_resnet_backbone():
    base = keras.applications.ResNet50(
        weights=C.PRETRAINED, include_top=False, input_shape=C.IMG_SIZE + (3,))
    base.trainable = False
    inp = keras.Input(shape=C.IMG_SIZE + (3,))
    x = ResNetPreprocess(name="resnet_preprocess")(inp)
    x = base(x, training=False)
    return keras.Model(inp, x, name="backbone")


def build_model(kind):
    """kind: 'cnn' atau 'resnet50'."""
    backbone = build_cnn_backbone() if kind == "cnn" else build_resnet_backbone()
    inputs = keras.Input(shape=C.IMG_SIZE + (3,))
    x = backbone(inputs)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dense(256, activation="relu", name="fc")(x)
    x = layers.Dropout(0.5 if kind == "cnn" else 0.4, name="drop")(x)
    outputs = layers.Dense(C.NUM_CLASSES, activation="softmax", name="pred")(x)
    return keras.Model(inputs, outputs, name=kind)


def compile_model(model, lr):
    # CNN memakai weight decay untuk menahan overfitting; ResNet50 tetap Adam biasa.
    if model.name == "cnn":
        opt = keras.optimizers.AdamW(learning_rate=lr, weight_decay=0.01)
    else:
        opt = keras.optimizers.Adam(learning_rate=lr)
    model.compile(
        optimizer=opt,
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )


def unfreeze_top(model, n_layers=C.FINE_TUNE_LAYERS):
    """Fine-tuning: buka n layer terakhir ResNet50, BatchNorm tetap beku."""
    base = model.get_layer("backbone").get_layer("resnet50")
    base.trainable = True
    for layer in base.layers[:-n_layers]:
        layer.trainable = False
    for layer in base.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
