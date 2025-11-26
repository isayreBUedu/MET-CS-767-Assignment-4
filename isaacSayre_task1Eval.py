# =========================================
# FID COMPARISON SCRIPT
# Baseline = TF Checkpoints
# Improved = .keras model
# =========================================

import tensorflow as tf
import os
import numpy as np
from scipy import linalg
from tensorflow.keras.models import load_model

# ----------------------------
# CONFIG
# ----------------------------
latent_dim = 100
num_samples = 5000

# Set these two paths correctly:
baseline_ckpt_dir = os.path.join(os.getcwd(), "task1_baseline/training_checkpoints")
improved_model_path = os.path.join(os.getcwd(), "checkpoints_improve/generator_step_50.keras")

print("Baseline checkpoint dir:", baseline_ckpt_dir)
print("Improved generator path:", improved_model_path)


# -------------------------------
# 1. Load Real MNIST Images
# -------------------------------
print("\nLoading MNIST real images...")

(_, _), (x_test, _) = tf.keras.datasets.mnist.load_data()
real_images = x_test.astype("float32")
real_images = np.expand_dims(real_images, axis=-1)

# Normalize to [-1,1]
real_images = (real_images - 127.5) / 127.5


# =========================================
# FID UTILITIES
# =========================================

def calculate_statistics(images):
    inception = tf.keras.applications.InceptionV3(
        include_top=False, pooling="avg", input_shape=(299, 299, 3)
    )

    # Convert [-1,1] → [0,1] AND resize to 299x299
    images = (images + 1) / 2.0
    images = tf.image.resize(images, (299, 299))

    # Convert grayscale → 3 channels
    if images.shape[-1] == 1:
        images = tf.image.grayscale_to_rgb(images)

    activations = inception.predict(images, batch_size=64)
    mu = np.mean(activations, axis=0)
    sigma = np.cov(activations, rowvar=False)
    return mu, sigma


def calculate_fid(mu1, sigma1, mu2, sigma2):
    diff = mu1 - mu2
    covmean, _ = linalg.sqrtm(sigma1 @ sigma2, disp=False)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return diff @ diff + np.trace(sigma1 + sigma2 - 2 * covmean)


def compute_fid(fake_images, real_images):
    mu_fake, sigma_fake = calculate_statistics(fake_images)
    mu_real, sigma_real = calculate_statistics(real_images)
    return calculate_fid(mu_fake, sigma_fake, mu_real, sigma_real)


# =========================================
# LOAD BASELINE GENERATOR FROM CHECKPOINT
# =========================================

def make_generator():
    model = tf.keras.Sequential([
        tf.keras.layers.Dense(7 * 7 * 256, use_bias=False, input_shape=(latent_dim,)),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.ReLU(),

        tf.keras.layers.Reshape((7, 7, 256)),

        tf.keras.layers.Conv2DTranspose(128, 5, strides=1, padding="same", use_bias=False),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.ReLU(),

        tf.keras.layers.Conv2DTranspose(64, 5, strides=2, padding="same", use_bias=False),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.ReLU(),

        tf.keras.layers.Conv2DTranspose(1, 5, strides=2, padding="same", activation="tanh")
    ])
    return model

baseline_gen = make_generator()

latest_ckpt = tf.train.latest_checkpoint(baseline_ckpt_dir)
if latest_ckpt is None:
    raise ValueError("❌ No baseline checkpoint found!")
else:
    print("\nRestoring baseline checkpoint:", latest_ckpt)
    ckpt = tf.train.Checkpoint(generator=baseline_gen)
    ckpt.restore(latest_ckpt).expect_partial()
    print("✅ Baseline generator loaded!")


# =========================================
# LOAD IMPROVED GENERATOR (.keras)
# =========================================

print("\nLoading improved .keras generator...")

if not os.path.exists(improved_model_path):
    raise ValueError(f"❌ Improved generator not found: {improved_model_path}")

improved_gen = load_model(improved_model_path, compile=False)

print("✅ Improved generator loaded!")


# =========================================
# GENERATE FAKE IMAGES
# =========================================

def sample_from_generator(generator, num_samples, batch=64):
    imgs = []
    steps = num_samples // batch + 1
    for _ in range(steps):
        z = tf.random.normal([batch, latent_dim])
        fakes = generator(z, training=False)
        imgs.append(fakes.numpy())
    imgs = np.concatenate(imgs, axis=0)
    return imgs[:num_samples]


print("\nGenerating samples...")
fake_baseline = sample_from_generator(baseline_gen, num_samples)
fake_improved = sample_from_generator(improved_gen, num_samples)

print("Shapes:")
print("Baseline fake:", fake_baseline.shape)
print("Improved fake:", fake_improved.shape)
print("Real:", real_images.shape)


# =========================================
# COMPUTE FID SCORES
# =========================================

print("\nComputing FID scores (this may take 2–5 min)...")

fid_base = compute_fid(fake_baseline, real_images)
fid_imp = compute_fid(fake_improved, real_images)

print("\n================ FID RESULTS ================\n")
print(f"Baseline Generator FID : {fid_base:.4f}")
print(f"Improved Generator FID : {fid_imp:.4f}")
print("\n=============================================\n")

if fid_imp < fid_base:
    print("🎉 Improved model OUTPERFORMS baseline!")
else:
    print("⚠️ Improved model does NOT outperform baseline.")
