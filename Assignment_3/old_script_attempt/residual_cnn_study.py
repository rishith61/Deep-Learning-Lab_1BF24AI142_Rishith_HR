"""
Residual vs plain CNN on a CIFAR-10 subset, with data augmentation and BatchNorm.
Also: frozen feature extraction vs partial fine-tuning of a pretrained
MobileNetV2, feature-map visualisation and Grad-CAM.

Run:  python residual_cnn_study.py
Outputs are written to ./residual_outputs/
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers

# ---------------- config ----------------
SEED = 42
N_TRAIN = 10_000            # CIFAR-10 training subset
N_TEST = 2_000              # CIFAR-10 test subset
BATCH = 64
SCRATCH_EPOCHS = 15         # plain / residual CNN trained from scratch
BLOCKS_PER_STAGE = 3        # conv blocks per stage (plain and residual use the same layout)
FROZEN_EPOCHS = 5           # pretrained model: train only the classifier head
FINETUNE_EPOCHS = 5         # pretrained model: then unfreeze the top layers
FINETUNE_LAYERS = 30        # how many final MobileNetV2 layers to unfreeze
IMG_SIZE = 128              # CIFAR images (32x32) are upsampled for the ImageNet model
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "residual_outputs")
CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]

os.makedirs(OUT_DIR, exist_ok=True)
tf.keras.utils.set_random_seed(SEED)

# ---------------- data ----------------
augment = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomTranslation(0.1, 0.1),
    layers.RandomZoom(0.1),
], name="augment")  # active only during training


def load_subset():
    (x_tr, y_tr), (x_te, y_te) = tf.keras.datasets.cifar10.load_data()
    rng = np.random.default_rng(SEED)
    i_tr = rng.choice(len(x_tr), N_TRAIN, replace=False)
    i_te = rng.choice(len(x_te), N_TEST, replace=False)
    x_tr, y_tr = x_tr[i_tr].astype("float32") / 255.0, y_tr[i_tr].ravel()
    x_te, y_te = x_te[i_te].astype("float32") / 255.0, y_te[i_te].ravel()
    return (x_tr, y_tr), (x_te, y_te)


def make_ds(x, y, shuffle):
    ds = tf.data.Dataset.from_tensor_slices((x, y))
    if shuffle:
        ds = ds.shuffle(len(x), seed=SEED)
    return ds.batch(BATCH).prefetch(tf.data.AUTOTUNE)


# ---------------- models ----------------
def conv_bn(x, filters, kernel, strides, name, relu=True):
    x = layers.Conv2D(filters, kernel, strides=strides, padding="same",
                      use_bias=False, name=f"{name}_conv")(x)
    x = layers.BatchNormalization(name=f"{name}_bn")(x)
    return layers.ReLU(name=f"{name}_relu")(x) if relu else x


def res_block(x, filters, stride, residual, name):
    """Two 3x3 conv+BN layers. With residual=True the input is added back (skip connection)."""
    y = conv_bn(x, filters, 3, stride, f"{name}_1")
    y = conv_bn(y, filters, 3, 1, f"{name}_2", relu=False)
    if not residual:
        return layers.ReLU(name=f"{name}_out")(y)
    if stride != 1 or x.shape[-1] != filters:      # match shape of the skip path
        x = conv_bn(x, filters, 1, stride, f"{name}_proj", relu=False)
    y = layers.Add(name=f"{name}_add")([x, y])
    return layers.ReLU(name=f"{name}_out")(y)


def build_cnn(residual):
    inp = layers.Input((32, 32, 3))
    x = augment(inp)
    x = conv_bn(x, 32, 3, 1, "stem")                      # named stem_relu
    x = layers.Activation("linear", name="stem_out")(x)
    for s, (filters, stride) in enumerate([(32, 1), (64, 2), (128, 2)], start=1):
        for b in range(BLOCKS_PER_STAGE):
            x = res_block(x, filters, stride if b == 0 else 1, residual, f"s{s}_b{b + 1}")
        x = layers.Activation("linear", name=f"s{s}_out")(x)
    x = layers.GlobalAveragePooling2D()(x)
    out = layers.Dense(10, activation="softmax", name="probs")(x)
    return models.Model(inp, out, name="residual_cnn" if residual else "plain_cnn")


def build_pretrained():
    base = tf.keras.applications.MobileNetV2(
        input_shape=(IMG_SIZE, IMG_SIZE, 3), include_top=False, weights="imagenet")
    inp = layers.Input((32, 32, 3))
    x = augment(inp)
    x = layers.Resizing(IMG_SIZE, IMG_SIZE, interpolation="bilinear")(x)
    x = layers.Rescaling(2.0, offset=-1.0)(x)             # MobileNetV2 expects [-1, 1]
    feat = base(x, training=False)                        # BatchNorm stays in inference mode
    x = layers.GlobalAveragePooling2D()(feat)
    x = layers.Dropout(0.2)(x)
    out = layers.Dense(10, activation="softmax", name="probs")(x)
    model = models.Model(inp, out, name="mobilenetv2_transfer")
    return model, base, feat


def unfreeze_top(base, n):
    """Make the last n layers of the backbone trainable; BatchNorm layers stay frozen."""
    base.trainable = True
    for layer in base.layers[:-n]:
        layer.trainable = False
    for layer in base.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False


def fit(model, tr_ds, te_ds, epochs, lr):
    model.compile(optimizers.Adam(lr), "sparse_categorical_crossentropy", metrics=["accuracy"])
    return model.fit(tr_ds, validation_data=te_ds, epochs=epochs, verbose=2).history


def count_trainable(model):
    return int(sum(np.prod(v.shape) for v in model.trainable_weights))


# ---------------- visualisation ----------------
def plot_curves(curves, path, title, split_at=None):
    fig, ax = plt.subplots(figsize=(7, 4))
    for label, vals in curves.items():
        ax.plot(range(1, len(vals) + 1), vals, marker="o", label=label)
    if split_at:
        ax.axvline(split_at + 0.5, color="gray", linestyle="--", label="unfreeze top layers")
    ax.set_xlabel("epoch")
    ax.set_ylabel("test accuracy")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_feature_maps(model, img, path, n_channels=8):
    """Show the most active channels at the stem and at the end of each stage."""
    names = ["stem_out", "s1_out", "s2_out", "s3_out"]
    act = models.Model(model.input, [model.get_layer(n).output for n in names])
    maps = act(img[None], training=False)
    fig, axes = plt.subplots(len(names), n_channels, figsize=(2 * n_channels, 2.3 * len(names)))
    for r, (name, m) in enumerate(zip(names, maps)):
        m = m[0].numpy()
        top = np.argsort(m.mean(axis=(0, 1)))[::-1][:n_channels]   # most active channels
        for c, ch in enumerate(top):
            axes[r, c].imshow(m[..., ch], cmap="viridis")
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])
            if c == 0:
                axes[r, c].set_ylabel(f"{name}\n{m.shape[0]}x{m.shape[1]}", fontsize=9)
            if r == 0:
                axes[r, c].set_title(f"ch {ch}", fontsize=8)
    fig.suptitle("Feature maps of the residual CNN (most active channels)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def grad_cam(grad_model, img):
    """Grad-CAM for the predicted class. grad_model returns (last conv map, class probs)."""
    x = img[None].astype("float32")
    with tf.GradientTape() as tape:
        conv, preds = grad_model(x, training=False)
        target = int(tf.argmax(preds[0]))
        score = preds[:, target]
    grads = tape.gradient(score, conv)
    weights = tf.reduce_mean(grads, axis=(1, 2))                       # channel importance
    cam = tf.nn.relu(tf.reduce_sum(conv * weights[:, None, None, :], axis=-1))[0]
    cam = cam / (tf.reduce_max(cam) + 1e-8)
    cam = tf.image.resize(cam[..., None], (32, 32))[..., 0].numpy()
    return cam, target, float(preds[0, target])


def plot_gradcam(grad_model, x, y, path, title, n=6):
    fig, axes = plt.subplots(2, n, figsize=(2.4 * n, 5))
    for i in range(n):
        cam, pred, prob = grad_cam(grad_model, x[i])
        axes[0, i].imshow(x[i])
        axes[0, i].set_title(f"true: {CLASSES[y[i]]}\npred: {CLASSES[pred]} ({prob:.2f})", fontsize=8)
        axes[1, i].imshow(x[i])
        axes[1, i].imshow(cam, cmap="jet", alpha=0.45)
        axes[1, i].set_title("Grad-CAM", fontsize=8)
        for ax in axes[:, i]:
            ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ---------------- main ----------------
def main():
    (x_tr, y_tr), (x_te, y_te) = load_subset()
    tr_ds, te_ds = make_ds(x_tr, y_tr, True), make_ds(x_te, y_te, False)
    results = {}

    # 1) plain vs residual CNN, both with augmentation + BatchNorm, trained from scratch
    cnn_models, curves = {}, {}
    for residual in (False, True):
        name = "residual_cnn" if residual else "plain_cnn"
        print(f"\n=== training {name} ===")
        model = build_cnn(residual)
        hist = fit(model, tr_ds, te_ds, SCRATCH_EPOCHS, 1e-3)
        cnn_models[name] = model
        curves[name] = hist["val_accuracy"]
        results[name] = {
            "params": model.count_params(),
            "final_train_acc": hist["accuracy"][-1],
            "final_test_acc": hist["val_accuracy"][-1],
        }
    plot_curves(curves, os.path.join(OUT_DIR, "plain_vs_residual.png"),
                "Plain vs residual CNN (from scratch)")

    # 2) pretrained MobileNetV2: frozen features, then partial fine-tuning
    print("\n=== pretrained MobileNetV2: frozen feature extraction ===")
    model, base, feat = build_pretrained()
    base.trainable = False
    h1 = fit(model, tr_ds, te_ds, FROZEN_EPOCHS, 1e-3)
    results["mobilenetv2_frozen"] = {
        "trainable_params": count_trainable(model),
        "final_test_acc": h1["val_accuracy"][-1],
    }

    print("\n=== pretrained MobileNetV2: partial fine-tuning ===")
    unfreeze_top(base, FINETUNE_LAYERS)
    h2 = fit(model, tr_ds, te_ds, FINETUNE_EPOCHS, 1e-4)
    results["mobilenetv2_finetune"] = {
        "trainable_params": count_trainable(model),
        "final_train_acc": h2["accuracy"][-1],
        "final_test_acc": h2["val_accuracy"][-1],
    }
    plot_curves({"MobileNetV2 (frozen -> partial fine-tune)":
                 h1["val_accuracy"] + h2["val_accuracy"]},
                os.path.join(OUT_DIR, "frozen_vs_finetune.png"),
                "Pretrained MobileNetV2 on CIFAR-10 subset", split_at=FROZEN_EPOCHS)

    # 3) feature maps and Grad-CAM
    res_model = cnn_models["residual_cnn"]
    plot_feature_maps(res_model, x_te[0], os.path.join(OUT_DIR, "feature_maps.png"))

    res_grad = models.Model(res_model.input,
                            [res_model.get_layer("s3_out").output, res_model.output])
    plot_gradcam(res_grad, x_te, y_te, os.path.join(OUT_DIR, "gradcam_residual_cnn.png"),
                 "Grad-CAM: residual CNN (last conv stage)")

    tl_grad = models.Model(model.input, [feat, model.output])
    plot_gradcam(tl_grad, x_te, y_te, os.path.join(OUT_DIR, "gradcam_mobilenetv2.png"),
                 "Grad-CAM: fine-tuned MobileNetV2 (last conv layer)")

    with open(os.path.join(OUT_DIR, "results.json"), "w") as f:
        json.dump(results, f, indent=2, default=float)

    print("\n=== summary ===")
    print(json.dumps(results, indent=2, default=float))
    print(f"\nFigures and results saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
