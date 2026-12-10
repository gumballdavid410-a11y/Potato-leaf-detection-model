"""Train potato-leaf validation and three-class disease classifiers."""
import argparse
import pathlib
import tensorflow as tf

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42


def load_datasets(folder, class_names, binary=False):
    train_ds, validation_ds = tf.keras.utils.image_dataset_from_directory(
        folder,
        labels="inferred",
        label_mode="binary" if binary else "categorical",
        class_names=class_names,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        validation_split=0.2,
        subset="both",
        seed=SEED,
    )
    autotune = tf.data.AUTOTUNE
    return (
        train_ds.cache().shuffle(1000, seed=SEED).prefetch(autotune),
        validation_ds.cache().prefetch(autotune),
    )


def build_model(number_of_classes):
    base = tf.keras.applications.MobileNetV2(
        input_shape=(*IMAGE_SIZE, 3),
        include_top=False,
        weights="imagenet",
    )
    base.trainable = False

    inputs = tf.keras.Input(shape=(*IMAGE_SIZE, 3))
    # MobileNetV2 expects pixel values scaled to [-1, 1].
    x = tf.keras.layers.Rescaling(scale=1.0 / 127.5, offset=-1)(inputs)
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.25)(x)
    if number_of_classes == 2:
        outputs = tf.keras.layers.Dense(1, activation="sigmoid")(x)
        loss = "binary_crossentropy"
    else:
        outputs = tf.keras.layers.Dense(number_of_classes, activation="softmax")(x)
        loss = "categorical_crossentropy"

    model = tf.keras.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss=loss,
        metrics=["accuracy"],
    )
    return model


def train_one(train_data, validation_data, number_of_classes, output_path, h5_path=None):
    model = build_model(number_of_classes)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=4, restore_best_weights=True
        ),
        tf.keras.callbacks.ModelCheckpoint(
            output_path, monitor="val_loss", save_best_only=True
        ),
    ]
    model.fit(
        train_data,
        validation_data=validation_data,
        epochs=20,
        callbacks=callbacks,
    )
    model.save(output_path)
    if h5_path:
        model.save(h5_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    args = parser.parse_args()
    data = pathlib.Path(args.data)

    binary_train, binary_validation = load_datasets(
        data / "leaf_binary",
        ["non_leaf", "potato_leaf"],
        binary=True,
    )
    disease_train, disease_validation = load_datasets(
        data / "potato_disease",
        ["Potato_Early_Blight", "Potato_Late_Blight", "Potato_Healthy"],
    )

    pathlib.Path("models").mkdir(exist_ok=True)
    train_one(
        binary_train, binary_validation, 2,
        "models/leaf_binary.keras", "models/leaf_binary.h5"
    )
    train_one(
        disease_train, disease_validation, 3,
        "models/potato_disease.keras", "models/model.h5"
    )
    print("Training complete. Keras and H5 models are saved in models/.")


if __name__ == "__main__":
    main()
