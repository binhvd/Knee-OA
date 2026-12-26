import pathlib
import tensorflow as tf

DATA_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent / "data" / "KneeXrayData" / "ClsKLData" / "kneeKL224"
IMG_SIZE = (224, 224)
NUM_CLASSES = 5


def list_split(split):
    """Return (paths, labels) for a split, reading directly off disk."""
    paths, labels = [], []
    for c in range(NUM_CLASSES):
        d = DATA_ROOT / split / str(c)
        for p in sorted(d.glob("*.png")):
            paths.append(str(p))
            labels.append(c)
    return paths, labels


def _count_per_class(split):
    counts = []
    for c in range(NUM_CLASSES):
        d = DATA_ROOT / split / str(c)
        counts.append(len(list(d.glob("*.png"))))
    return counts


def class_weights(labels=None):
    if labels is None:
        counts = _count_per_class("train")
    else:
        counts = [labels.count(i) for i in range(NUM_CLASSES)]
    total = sum(counts)
    n = NUM_CLASSES
    return {i: total / (n * c) for i, c in enumerate(counts)}


def _load_image(path, label):
    img = tf.io.read_file(path)
    img = tf.io.decode_png(img, channels=3)
    img = tf.image.resize(img, IMG_SIZE)
    return img, label


def _augment(image, label):
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_brightness(image, 0.15)
    image = tf.image.random_contrast(image, 0.85, 1.15)
    image = tf.image.resize_with_crop_or_pad(image, IMG_SIZE[0] + 24, IMG_SIZE[1] + 24)
    image = tf.image.random_crop(image, [*IMG_SIZE, 3])
    return image, label


def make_dataset_from_paths(paths, labels, batch_size=32, augment=False, shuffle=False):
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if shuffle:
        ds = ds.shuffle(len(paths), seed=42, reshuffle_each_iteration=True)
    ds = ds.map(_load_image, num_parallel_calls=tf.data.AUTOTUNE)
    if augment:
        ds = ds.map(_augment, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size)
    return ds.prefetch(tf.data.AUTOTUNE)


def make_dataset(split, batch_size=32, augment=False, shuffle=False):
    paths, labels = list_split(split)
    return make_dataset_from_paths(paths, labels, batch_size=batch_size, augment=augment, shuffle=shuffle)
