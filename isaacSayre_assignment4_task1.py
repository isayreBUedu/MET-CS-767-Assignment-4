# Integrated WGAN-GP version of the MNIST GAN training script
# with working checkpoint saving and GIF creation.

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import time
from tensorflow.keras import layers
from IPython import display
import os
import imageio

# ---------------------------
#       CONFIGURATION
# ---------------------------
IMG_SHAPE = (28, 28, 1)
LATENT_DIM = 100
CRITIC_UPDATES = 5
BATCH_SIZE = 256
EPOCHS = 50
LAMBDA_GP = 10.0   # Gradient penalty weight

OUT_IMAGE_DIR = "generated_images"
CHECKPOINT_DIR = "./checkpoints_improve"
GIF_PATH = "training_progress.gif"

os.makedirs(OUT_IMAGE_DIR, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# ---------------------------
#       LOAD DATA
# ---------------------------
(train_images, _), (_, _) = tf.keras.datasets.mnist.load_data()
train_images = (train_images.reshape(-1, 28, 28, 1).astype("float32") - 127.5) / 127.5
dataset = tf.data.Dataset.from_tensor_slices(train_images).shuffle(60000).batch(BATCH_SIZE)

# ---------------------------
#       GENERATOR
# ---------------------------
def make_generator():
    model = tf.keras.Sequential([
        layers.Dense(7*7*256, use_bias=False, input_shape=(LATENT_DIM,)),
        layers.BatchNormalization(),
        layers.LeakyReLU(),

        layers.Reshape((7, 7, 256)),

        layers.Conv2DTranspose(128, (5,5), strides=(1,1), padding="same", use_bias=False),
        layers.BatchNormalization(),
        layers.LeakyReLU(),

        layers.Conv2DTranspose(64, (5,5), strides=(2,2), padding="same", use_bias=False),
        layers.BatchNormalization(),
        layers.LeakyReLU(),

        layers.Conv2DTranspose(1, (5,5), strides=(2,2), padding="same", use_bias=False, activation="tanh"),
    ])
    return model

# ---------------------------
#       CRITIC (Discriminator)
# ---------------------------
def make_critic():
    model = tf.keras.Sequential([
        layers.Conv2D(64, (5,5), strides=(2,2), padding="same", input_shape=IMG_SHAPE),
        layers.LeakyReLU(),
        layers.Dropout(0.3),

        layers.Conv2D(128, (5,5), strides=(2,2), padding="same"),
        layers.LeakyReLU(),
        layers.Dropout(0.3),

        layers.Flatten(),
        layers.Dense(1),  # no sigmoid
    ])
    return model

# ---------------------------
#      MODELS & OPTIMIZERS
# ---------------------------
generator = make_generator()
critic = make_critic()
g_optimizer = tf.keras.optimizers.Adam(1e-4, beta_1=0.5, beta_2=0.9)
c_optimizer = tf.keras.optimizers.Adam(1e-4, beta_1=0.5, beta_2=0.9)

# -----------------------
# Checkpointing (defined before training)
# -----------------------
def save_checkpoint(step, generator, critic):
    gen_path = os.path.join(CHECKPOINT_DIR, f"generator_step_{step}.keras")
    crit_path = os.path.join(CHECKPOINT_DIR, f"critic_step_{step}.keras")
    # Save models (Keras SavedModel/keras format)
    generator.save(gen_path)
    critic.save(crit_path)
    print(f"Saved checkpoint at step {step} -> {gen_path}, {crit_path}")

# ---------------------------
#     WGAN-GP LOSS FUNCTIONS
# ---------------------------
def gradient_penalty(real_images, fake_images):
    # use dynamic batch size
    batch_size = tf.shape(real_images)[0]
    alpha = tf.random.uniform([batch_size, 1, 1, 1], 0.0, 1.0)
    interpolated = alpha * real_images + (1.0 - alpha) * fake_images

    with tf.GradientTape() as tape:
        tape.watch(interpolated)
        pred = critic(interpolated, training=True)

    grads = tape.gradient(pred, interpolated)
    # compute norm across spatial and channel dims
    grads = tf.reshape(grads, [batch_size, -1])
    norm = tf.sqrt(tf.reduce_sum(tf.square(grads), axis=1) + 1e-12)
    penalty = tf.reduce_mean((norm - 1.0) ** 2)
    return penalty


def critic_loss(real_scores, fake_scores, gp):
    return tf.reduce_mean(fake_scores) - tf.reduce_mean(real_scores) + LAMBDA_GP * gp


def generator_loss(fake_scores):
    return -tf.reduce_mean(fake_scores)

# ---------------------------
#        TRAIN STEP
# ---------------------------
@tf.function
def train_critic(real_images):
    batch_size = tf.shape(real_images)[0]
    noise = tf.random.normal([batch_size, LATENT_DIM])
    with tf.GradientTape() as tape:
        fake_images = generator(noise, training=True)
        real_scores = critic(real_images, training=True)
        fake_scores = critic(fake_images, training=True)
        gp = gradient_penalty(real_images, fake_images)
        loss = critic_loss(real_scores, fake_scores, gp)
    grads = tape.gradient(loss, critic.trainable_variables)
    c_optimizer.apply_gradients(zip(grads, critic.trainable_variables))
    return loss

@tf.function
def train_generator(batch_size):
    noise = tf.random.normal([batch_size, LATENT_DIM])
    with tf.GradientTape() as tape:
        fake_images = generator(noise, training=True)
        fake_scores = critic(fake_images, training=True)
        loss = generator_loss(fake_scores)
    grads = tape.gradient(loss, generator.trainable_variables)
    g_optimizer.apply_gradients(zip(grads, generator.trainable_variables))
    return loss

# ---------------------------
#     IMAGE GENERATION
# ---------------------------
seed = tf.random.normal([16, LATENT_DIM])

def generate_images(epoch):
    preds = generator(seed, training=False)
    preds = (preds * 127.5 + 127.5).numpy().astype("uint8")

    fname = os.path.join(OUT_IMAGE_DIR, f"improve_image_at_epoch_{epoch:04d}.png")
    fig = plt.figure(figsize=(4,4))
    for i in range(16):
        plt.subplot(4, 4, i+1)
        plt.imshow(preds[i,:,:,0], cmap="gray")
        plt.axis("off")
    plt.savefig(fname)
    plt.close()
    return fname

# ---------------------------
#         TRAIN LOOP
# ---------------------------
def train(dataset, epochs):
    for epoch in range(epochs):
        start = time.time()

        for real_batch in dataset:
            # multiple critic updates per generator update
            for _ in range(CRITIC_UPDATES):
                _ = train_critic(real_batch)

            # generator update uses same batch size (handles last partial batch)
            batch_size = tf.shape(real_batch)[0]
            _ = train_generator(batch_size)

        # save images each epoch
        img_path = generate_images(epoch + 1)
        display.clear_output(wait=True)
        display.display(plt.imread(img_path))

        # checkpoint every 15 epochs and at final epoch
        if ((epoch + 1) % 15 == 0) or ((epoch + 1) == epochs):
            save_checkpoint(epoch + 1, generator, critic)

        print(f"Epoch {epoch+1}/{epochs} completed in {time.time() - start:.2f} sec")

    # final image
    generate_images(epochs)

# ---------------------------
#          RUN TRAINING
# ---------------------------
train(dataset, EPOCHS)

# -----------------------
# GIF Creation
# -----------------------
def create_gif(image_folder=OUT_IMAGE_DIR, output_path=GIF_PATH, fps=5):
    images = []
    files = sorted([f for f in os.listdir(image_folder) if f.endswith(".png")])
    if not files:
        print("No images found in", image_folder)
        return
    for file in files:
        img = imageio.v2.imread(os.path.join(image_folder, file))
        images.append(img)
    imageio.mimsave(output_path, images, fps=fps)
    print(f"GIF saved to {output_path}")

# Create gif after training (optional)
create_gif()
