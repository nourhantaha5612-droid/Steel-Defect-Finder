"""
export_to_tfjs.py - turn the trained Keras models into files the browser can run.

Run it ONCE on your computer / Google Colab (needs: tensorflow, tensorflowjs, numpy, opencv-python).

    python export_to_tfjs.py --model member4_outputs/mobilenetv2_steel_defect.keras \
                             --unet  member5_outputs/unet_steel_defect.keras \
                             --out   model  --test strip.jpg

It creates:
    model/feat/model.json + *.bin   MobileNetV2 up to the last conv layer (image -> features)
    model/head.json                 the final Dense layer (weights) + default thresholds
    model/unet/model.json + *.bin   the U-Net (only if --unet is given / found)

Why split the model?  The browser only needs the heavy convolution part as a TF.js model.
The last layers are  GlobalAveragePooling -> Dense(sigmoid),  so the probability and the Grad-CAM
map can be computed exactly with a few lines of JavaScript (see engine.js), with no gradients needed.

If `tensorflowjs_converter` clashes with your TensorFlow version, use --skip-convert: the script then
only writes the SavedModel folders and prints the converter commands, which you can run in a separate
virtual environment (pip install tensorflowjs).
"""
import argparse
import json
import shutil
import subprocess
import sys
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="member4_outputs/mobilenetv2_steel_defect.keras")
ap.add_argument("--unet", default="member5_outputs/unet_steel_defect.keras")
ap.add_argument("--out", default="model")
ap.add_argument("--threshold", type=float, default=0.5)
ap.add_argument("--high-recall", type=float, default=0.30)
ap.add_argument("--quantize", action="store_true", help="float16 weights: files are half the size, tiny accuracy change")
ap.add_argument("--skip-convert", action="store_true", help="only write SavedModels and print the converter commands")
ap.add_argument("--test", help="optional strip image: prints the Python probability to compare with the browser")
args = ap.parse_args()

out = Path(args.out)
tmp = out / "_saved"
if out.exists():
    shutil.rmtree(out)
tmp.mkdir(parents=True)


def save_saved_model(m, path):
    try:
        m.export(str(path))                       # Keras 3
    except AttributeError:
        tf.saved_model.save(m, str(path))         # Keras 2


def convert(saved, dest):
    cmd = ["--input_format=tf_saved_model", "--output_format=tfjs_graph_model",
           "--signature_name=serving_default", "--saved_model_tags=serve"]
    if args.quantize:
        cmd.append("--quantize_float16=*")
    cmd += [str(saved), str(dest)]
    exe = shutil.which("tensorflowjs_converter")
    full = [exe] + cmd if exe else [sys.executable, "-m", "tensorflowjs.converters.converter"] + cmd
    print("   ", " ".join(["tensorflowjs_converter"] + cmd))
    if args.skip_convert:
        return
    subprocess.run(full, check=True)


# ------------------------------------------------------------------ classifier
print("Loading", args.model)
model = keras.models.load_model(args.model)
base = max((l for l in model.layers if isinstance(l, keras.Model)), key=lambda l: l.count_params())
concat = model.get_layer("gray_to_3_channels")
rescale = model.get_layer("scale_to_minus1_1")
gap = next(l for l in model.layers if isinstance(l, layers.GlobalAveragePooling2D))
head = model.get_layer("defective_probability")

inp = keras.Input(shape=model.input_shape[1:])
feat = keras.Model(inp, base(rescale(concat([inp, inp, inp]))), name="features")
print("Feature extractor output shape:", feat.output_shape)

kernel, bias = head.get_weights()
assert kernel.ndim == 2 and kernel.shape[1] == 1, "unexpected head shape %s" % (kernel.shape,)
assert "sigmoid" in str(head.activation), "head must be sigmoid"

# sanity check: features + head == the full model
x = np.random.default_rng(0).integers(0, 256, (1,) + tuple(model.input_shape[1:])).astype("float32")
f = feat(x, training=False).numpy()
p_split = 1 / (1 + np.exp(-(f.mean(axis=(1, 2)) @ kernel + bias)))[0, 0]
p_full = float(model(x, training=False).numpy().ravel()[0])
print("probability  full model: %.6f   split model: %.6f" % (p_full, p_split))
assert abs(p_full - p_split) < 1e-4, "split model differs from the original model"

head_json = {"kernel": kernel[:, 0].astype(float).tolist(), "bias": float(bias[0]),
             "threshold": args.threshold, "high_recall_threshold": args.high_recall}

print("Exporting features ->", out / "feat")
save_saved_model(feat, tmp / "feat")
convert(tmp / "feat", out / "feat")

# ------------------------------------------------------------------ optional U-Net
unet_path = Path(args.unet)
if unet_path.exists():
    print("Loading U-Net", unet_path)
    unet = keras.models.load_model(unet_path, compile=False)
    cfgf = unet_path.parent / "unet_config.json"
    c = json.loads(cfgf.read_text()) if cfgf.exists() else {}
    head_json["unet"] = {"threshold": float(c.get("threshold", 0.5)),
                         "min_pixels_128x800": int(c.get("min_pixels_128x800", 30))}
    save_saved_model(unet, tmp / "unet")
    print("Exporting U-Net ->", out / "unet")
    convert(tmp / "unet", out / "unet")
else:
    print("No U-Net found at", unet_path, "-> the site will use Grad-CAM only.")

(out / "head.json").write_text(json.dumps(head_json))

if not args.skip_convert:
    shutil.rmtree(tmp)
    print("\nDone. Copy the '%s' folder next to index.html. Total size: %.1f MB" %
          (out, sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) / 1e6))
else:
    print("\nSavedModels are in", tmp, "- run the converter commands above, then delete", tmp)

# ------------------------------------------------------------------ optional parity test
if args.test:
    import cv2
    g = cv2.imread(args.test, cv2.IMREAD_GRAYSCALE)
    pre = cv2.equalizeHist(cv2.medianBlur(cv2.resize(g, (800, 128), interpolation=cv2.INTER_AREA), 3))
    pr = float(model(pre[None, :, :, None].astype("float32"), training=False).numpy().ravel()[0])
    print("\nPython probability for %s: %.4f   (the website should show the same number)" % (args.test, pr))
