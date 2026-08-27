import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

IMG_SIZE = (224, 224)
NUM_CLASSES = 5

BACKBONES = {
    "mobilenetv2": (keras.applications.MobileNetV2, keras.applications.mobilenet_v2.preprocess_input),
    "resnet50": (keras.applications.ResNet50, keras.applications.resnet.preprocess_input),
    "densenet121": (keras.applications.DenseNet121, keras.applications.densenet.preprocess_input),
    "densenet169": (keras.applications.DenseNet169, keras.applications.densenet.preprocess_input),
    "densenet201": (keras.applications.DenseNet201, keras.applications.densenet.preprocess_input),
    "efficientnetb0": (keras.applications.EfficientNetB0, keras.applications.efficientnet.preprocess_input),
    "efficientnetb3": (keras.applications.EfficientNetB3, keras.applications.efficientnet.preprocess_input),
    "efficientnetv2b0": (keras.applications.EfficientNetV2B0, keras.applications.efficientnet_v2.preprocess_input),
    "convnexttiny": (keras.applications.ConvNeXtTiny, lambda x: x),
    "convnextsmall": (keras.applications.ConvNeXtSmall, lambda x: x),
}


def _augmentation_stack(light=False):
    if light:
        # KL grading depends on subtle, precisely-located joint-space/osteophyte
        # detail; aggressive zoom/translation can crop the signal out of frame,
        # so keep only flip + a few degrees of rotation.
        return keras.Sequential([
            layers.RandomRotation(0.015, fill_mode="constant", fill_value=0.0),  # ~5 deg
        ], name="augmentation")
    return keras.Sequential([
        layers.RandomRotation(0.05, fill_mode="constant", fill_value=0.0),
        layers.RandomZoom(0.1, fill_mode="constant", fill_value=0.0),
        layers.RandomTranslation(0.05, 0.05, fill_mode="constant", fill_value=0.0),
    ], name="augmentation")


def build_transfer_model(backbone_name, dropout=0.4, augment=True, light_augment=False):
    ctor, preprocess = BACKBONES[backbone_name]
    inputs = keras.Input(shape=(*IMG_SIZE, 3))
    x = inputs
    if augment:
        x = _augmentation_stack(light=light_augment)(x)
    x = layers.Lambda(preprocess, name=f"preprocess_{backbone_name}")(x)
    base = ctor(include_top=False, weights="imagenet", input_shape=(*IMG_SIZE, 3), pooling="avg")
    base.trainable = False
    x = base(x, training=False)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)
    model = keras.Model(inputs, outputs)
    return model, base


def unfreeze_for_finetune(base):
    """Unfreeze the backbone but keep BatchNorm layers frozen (their running
    stats collapse when fine-tuned at low LR with a small batch/dataset,
    which is what wrecked EfficientNet/MobileNet in the first sweep)."""
    base.trainable = True
    for layer in base.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False


def build_hybrid_model(backbone_names, dropout=0.4, light_augment=True):
    """Fuse pooled embeddings from multiple backbones into one classification
    head, trained end-to-end. Unlike averaging separate models' softmax
    outputs after the fact, the head here learns how to combine the
    backbones' complementary features directly."""
    inputs = keras.Input(shape=(*IMG_SIZE, 3))
    x_aug = _augmentation_stack(light=light_augment)(inputs)

    branch_outputs = []
    bases = []
    for name in backbone_names:
        ctor, preprocess = BACKBONES[name]
        x = layers.Lambda(preprocess, name=f"preprocess_{name}")(x_aug)
        base = ctor(include_top=False, weights="imagenet", input_shape=(*IMG_SIZE, 3), pooling="avg")
        base.trainable = False
        x = base(x, training=False)
        bases.append(base)
        branch_outputs.append(x)

    x = layers.Concatenate()(branch_outputs) if len(branch_outputs) > 1 else branch_outputs[0]
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)
    model = keras.Model(inputs, outputs)
    return model, bases


def build_scratch_cnn(dropout=0.3):
    inputs = keras.Input(shape=(*IMG_SIZE, 3))
    x = _augmentation_stack()(inputs)
    x = layers.Rescaling(1.0 / 255)(x)
    for filters in (32, 64, 128, 256):
        x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)
    model = keras.Model(inputs, outputs)
    return model, None
