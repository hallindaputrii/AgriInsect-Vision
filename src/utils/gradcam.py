"""Grad-CAM untuk kedua model (CNN Baseline dan ResNet50)."""
import cv2
import numpy as np
import tensorflow as tf


_FN = {}


def _backbone_fn(model):
    """Forward backbone yang dikompilasi sekali per model, jauh lebih cepat daripada mode eager."""
    if id(model) not in _FN or _FN[id(model)][0] is not model:
        backbone = model.get_layer("backbone")
        _FN[id(model)] = (model, tf.function(lambda x: backbone(x, training=False), reduce_retracing=True))
    return _FN[id(model)][1]


def make_gradcam(model, batch, class_index=None):
    """Hitung heatmap Grad-CAM.

    batch       : array (1, H, W, 3) nilai piksel 0-255
    class_index : kelas yang dijelaskan; None = kelas prediksi tertinggi
    return      : (heatmap 0-1, probabilitas semua kelas, class_index)
    """
    backbone = model.get_layer("backbone")
    head = model.layers[model.layers.index(backbone) + 1:]
    batch = tf.convert_to_tensor(batch, dtype=tf.float32)
    fmap = _backbone_fn(model)(batch)
    with tf.GradientTape() as tape:
        tape.watch(fmap)
        x = fmap
        for layer in head[:-1]:
            x = layer(x)
        last = head[-1]  # Dense softmax: pakai logit agar gradien tidak jenuh
        logits = tf.matmul(x, last.kernel) + last.bias
        probs = tf.nn.softmax(logits)
        if class_index is None:
            class_index = int(tf.argmax(probs[0]))
        score = logits[:, class_index]
    grads = tape.gradient(score, fmap)
    weights = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)
    cam = tf.nn.relu(tf.reduce_sum(weights * fmap, axis=-1))[0].numpy()
    cam = cam / (cam.max() + 1e-8)
    return cam, probs[0].numpy(), class_index


def overlay_heatmap(rgb_uint8, cam, alpha=0.45):
    """Tempelkan heatmap berwarna di atas gambar asli (RGB uint8)."""
    h, w = rgb_uint8.shape[:2]
    heat = np.clip(cv2.resize(cam, (w, h), interpolation=cv2.INTER_CUBIC), 0, 1)
    heat = cv2.applyColorMap(np.uint8(255 * heat), cv2.COLORMAP_JET)[..., ::-1]
    return np.uint8((1 - alpha) * rgb_uint8 + alpha * heat)
