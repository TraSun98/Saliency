"""Train ML-Net or predict saliency maps for a folder of JPEG images."""

import argparse
import json
import os
import html

import cv2
import numpy as np
from tensorflow import keras

from config import (b_s, imgs_train_path, maps_train_path, imgs_val_path,
                    maps_val_path, nb_epoch,
                    shape_c, shape_c_gt, shape_r, shape_r_gt)
from model import loss, ml_net_model
from utilities import (postprocess_predictions, preprocess_images,
                       preprocess_maps)

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))


def project_path(path):
    return path if os.path.isabs(path) else os.path.join(PROJECT_DIR, path)


def save_history_plot(history, path):
    """Write training curves as a standalone SVG without plotting dependencies."""
    series = list(history.items())
    if not series:
        return
    width, height = 900, 520
    left, right, top, bottom = 80, 25, 35, 75
    plot_w, plot_h = width - left - right, height - top - bottom
    values = [float(value) for _, points in series for value in points]
    if not values:
        return
    low, high = min(values), max(values)
    if low == high:
        low -= 0.5
        high += 0.5
    count = max(len(points) for _, points in series)
    colors = ["#2563eb", "#dc2626", "#059669", "#9333ea"]
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="450" y="24" text-anchor="middle" font-family="sans-serif" font-size="18">ML-Net training history</text>',
    ]
    for tick in range(6):
        y = top + plot_h * tick / 5
        value = high - (high - low) * tick / 5
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}" stroke="#ddd"/>')
        parts.append(f'<text x="{left-10}" y="{y+4:.1f}" text-anchor="end" font-family="sans-serif" font-size="11">{value:.4g}</text>')
    parts.extend([
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top+plot_h}" stroke="#333"/>',
        f'<line x1="{left}" y1="{top+plot_h}" x2="{width-right}" y2="{top+plot_h}" stroke="#333"/>',
        f'<text x="{left + plot_w/2}" y="{height-18}" text-anchor="middle" font-family="sans-serif" font-size="13">Epoch</text>',
        f'<text transform="translate(18 {top + plot_h/2}) rotate(-90)" text-anchor="middle" font-family="sans-serif" font-size="13">Metric value</text>',
    ])
    for index, (name, points) in enumerate(series):
        coordinates = []
        for epoch, value in enumerate(points):
            x = left if count <= 1 else left + plot_w * epoch / (count - 1)
            y = top + plot_h * (high - float(value)) / (high - low)
            coordinates.append(f"{x:.1f},{y:.1f}")
        color = colors[index % len(colors)]
        parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.5" points="{" ".join(coordinates)}"/>')
        legend_x = left + index * 150
        parts.append(f'<text x="{legend_x}" y="{height-45}" font-family="sans-serif" font-size="12" fill="{color}">{html.escape(name)}</text>')
    parts.append('</svg>')
    with open(path, "w", encoding="utf-8") as output:
        output.write("\n".join(parts))


class TrainingArtifacts(keras.callbacks.Callback):
    """Persist metrics and a graph after every completed epoch."""
    def __init__(self, results_dir):
        super().__init__()
        self.results_dir = results_dir
        history_path = os.path.join(self.results_dir, "training_history.json")
        if os.path.isfile(history_path):
            with open(history_path, encoding="utf-8") as history_file:
                self.history = json.load(history_file)
        else:
            self.history = {}

    def on_epoch_end(self, epoch, logs=None):
        for name, value in (logs or {}).items():
            self.history.setdefault(name, []).append(float(value))
        history_path = os.path.join(self.results_dir, "training_history.json")
        with open(history_path, "w", encoding="utf-8") as history_file:
            json.dump(self.history, history_file, indent=2)
        save_history_plot(self.history,
                          os.path.join(self.results_dir, "training_history.svg"))


def image_count(image_dir):
    image_dir = project_path(image_dir)
    if not os.path.isdir(image_dir):
        raise FileNotFoundError("Image directory not found: {}".format(image_dir))
    return sum(name.lower().endswith((".jpg", ".jpeg", ".png"))
               for name in os.listdir(image_dir))


def batch_generator(batch_size, image_dir, map_dir=None, shuffle=False):
    image_dir = project_path(image_dir)
    if not os.path.isdir(image_dir):
        raise FileNotFoundError("Image directory not found: {}".format(image_dir))
    image_paths = sorted(
        (os.path.join(image_dir, name) for name in os.listdir(image_dir)
         if name.lower().endswith((".jpg", ".jpeg", ".png"))),
        key=lambda path: os.path.splitext(os.path.basename(path))[0],
    )
    if not image_paths:
        raise ValueError("No .jpg images found in {}".format(image_dir))
    map_paths = None
    if map_dir is not None:
        map_dir = project_path(map_dir)
        if not os.path.isdir(map_dir):
            raise FileNotFoundError("Saliency map directory not found: {}".format(map_dir))
        map_by_stem = {
            os.path.splitext(name)[0]: os.path.join(map_dir, name)
            for name in os.listdir(map_dir)
            if name.lower().endswith((".jpg", ".jpeg", ".png"))
        }
        image_stems = [os.path.splitext(os.path.basename(path))[0] for path in image_paths]
        missing = [stem for stem in image_stems if stem not in map_by_stem]
        if missing:
            raise ValueError("Missing saliency maps for {} images (first: {})".format(
                len(missing), missing[0]))
        map_paths = [map_by_stem[stem] for stem in image_stems]
    while True:
        order = np.arange(len(image_paths))
        if shuffle:
            np.random.shuffle(order)
        for start in range(0, len(order), batch_size):
            indices = order[start:start + batch_size]
            paths = [image_paths[index] for index in indices]
            images = preprocess_images(paths, shape_r, shape_c)
            if map_paths is None:
                yield images
            else:
                maps = preprocess_maps([map_paths[index] for index in indices],
                                       shape_r_gt, shape_c_gt)
                yield images, maps


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("train", "test"))
    parser.add_argument("images", nargs="?", help="Image folder for test phase")
    parser.add_argument("--weights", default="weights.mlnet.02-0.0375.weights.h5")
    parser.add_argument("--output", default="saliency_output")
    args = parser.parse_args()

    if args.phase == "test" and not args.images:
        parser.error("test phase requires an image folder")

    model = ml_net_model(img_rows=shape_r, img_cols=shape_c)
    optimizer = keras.optimizers.SGD(
        learning_rate=1e-3, momentum=0.9, nesterov=True)
    model.compile(optimizer=optimizer, loss=loss)

    if args.phase == "train":
        results_dir = project_path("training_results")
        os.makedirs(results_dir, exist_ok=True)
        training_steps = int(np.ceil(image_count(imgs_train_path) / b_s))
        validation_steps = int(np.ceil(image_count(imgs_val_path) / b_s))
        training = batch_generator(b_s, imgs_train_path, maps_train_path,
                                   shuffle=True)
        validation = batch_generator(b_s, imgs_val_path, maps_val_path)
        model.fit(
            training,
            steps_per_epoch=training_steps,
            validation_data=validation,
            validation_steps=validation_steps,
            shuffle=False,
            epochs=nb_epoch,
            callbacks=[
                keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True),
                keras.callbacks.ModelCheckpoint(
                    os.path.join(results_dir,
                                 "weights.epoch-{epoch:02d}-val_loss-{val_loss:.4f}.weights.h5"),
                    save_best_only=False,
                    save_weights_only=True,
                ),
                keras.callbacks.CSVLogger(
                    os.path.join(results_dir, "training_history.csv"),
                    append=True,
                ),
                keras.callbacks.BackupAndRestore(
                    backup_dir=os.path.join(results_dir, "resume_backup")),
                TrainingArtifacts(results_dir),
            ],
        )
        model.save_weights(os.path.join(results_dir, "final.weights.h5"))
    else:
        weights_path = project_path(args.weights)
        if not os.path.isfile(weights_path):
            parser.error("weights file not found: {}".format(weights_path))
        model.load_weights(weights_path)
        image_dir = project_path(args.images)
        if not os.path.isdir(image_dir):
            parser.error("image directory not found: {}".format(image_dir))
        output_dir = project_path(args.output)
        os.makedirs(output_dir, exist_ok=True)
        for name in sorted(os.listdir(image_dir)):
            if not name.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            path = os.path.join(image_dir, name)
            original = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if original is None:
                print("Skipping unreadable image: {}".format(path))
                continue
            prediction = model.predict(
                preprocess_images([path], shape_r, shape_c), verbose=0)[0, :, :, 0]
            result = postprocess_predictions(
                prediction, original.shape[0], original.shape[1])
            output_path = os.path.join(output_dir, os.path.splitext(name)[0] + ".png")
            if not cv2.imwrite(output_path, np.clip(result, 0, 255).astype(np.uint8)):
                raise OSError("Could not save prediction: {}".format(output_path))


if __name__ == "__main__":
    main()
