import os
import sys
import time
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers
import matplotlib
matplotlib.use("Agg")   # headless backend; no Tkinter involved
import matplotlib.pyplot as plt


# -----------------------------
# Utility Functions
# -----------------------------

def load_images(data_dir, img_size=(128,128)):
    import glob
    from PIL import Image
    images = []
    for f in glob.glob(os.path.join(data_dir, "*.png")):
        img = Image.open(f).convert("RGB").resize(img_size)
        img = np.array(img).astype(np.float32)
        img = (img / 127.5) - 1.0  # normalize to [-1,1]
        images.append(img)
    return np.array(images)

# -----------------------------
# Generator
# -----------------------------

class Generator(tf.keras.Model):
    def __init__(self, latent_dim=128):
        super().__init__()
        self.fc = layers.Dense(8*8*256, activation='relu')
        self.reshape = layers.Reshape((8,8,256))
        self.conv1 = layers.Conv2DTranspose(128, 4, strides=2, padding='same', activation='relu')  # 16x16
        self.conv2 = layers.Conv2DTranspose(128, 4, strides=2, padding='same', activation='relu')  # 32x32
        self.conv3 = layers.Conv2DTranspose(64, 4, strides=2, padding='same', activation='relu')   # 64x64
        self.conv4 = layers.Conv2DTranspose(3, 4, strides=2, padding='same', activation='tanh')    # 128x128

    def call(self, z, hint_map=None, evo_seed=None):
        x = self.fc(z)
        x = self.reshape(x)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        return x

# -----------------------------
# Discriminator
# -----------------------------

class Discriminator(tf.keras.Model):
    def __init__(self):
        super().__init__()
        self.model = tf.keras.Sequential([
            layers.Conv2D(64, 4, strides=2, padding='same', activation='leaky_relu', input_shape=(128,128,3)),
            layers.Conv2D(128, 4, strides=2, padding='same', activation='leaky_relu'),
            layers.Flatten(),
            layers.Dense(1)
        ])

    def call(self, x):
        return self.model(x)

# -----------------------------
# WGAN-GP
# -----------------------------

class WGAN_GP(tf.keras.Model):
    def __init__(self, generator, discriminator, latent_dim=128, critic_steps=5, gp_weight=10.0):
        super().__init__()
        self.gen = generator
        self.disc = discriminator
        self.latent_dim = latent_dim
        self.critic_steps = critic_steps
        self.gp_weight = gp_weight
        self.gen_optimizer = tf.keras.optimizers.Adam(1e-4, beta_1=0.0, beta_2=0.9)
        self.disc_optimizer = tf.keras.optimizers.Adam(1e-4, beta_1=0.0, beta_2=0.9)

    def gradient_penalty(self, real, fake):
        batch_size = tf.shape(real)[0]
        epsilon = tf.random.uniform([batch_size, 1,1,1], 0.0, 1.0)
        interp = epsilon*real + (1-epsilon)*fake
        with tf.GradientTape() as gp_tape:
            gp_tape.watch(interp)
            pred = self.disc(interp)
        grads = gp_tape.gradient(pred, interp)
        norm = tf.sqrt(tf.reduce_sum(tf.square(grads), axis=[1,2,3]) + 1e-12)
        return tf.reduce_mean((norm-1.0)**2)

    @tf.function
    def train_step(self, real_images):
        batch_size = tf.shape(real_images)[0]

        # Ensure dtype matches
        real_images = tf.cast(real_images, tf.float32)

        # -------------------
        # Train Discriminator
        # -------------------
        for _ in range(self.critic_steps):
            z = tf.random.normal([batch_size, self.latent_dim])
            with tf.GradientTape() as tape:
                fake_images = self.gen(z)
                fake_out = self.disc(fake_images)
                real_out = self.disc(real_images)
                gp = self.gradient_penalty(real_images, fake_images)
                d_loss = tf.reduce_mean(fake_out) - tf.reduce_mean(real_out) + self.gp_weight*gp
            grads = tape.gradient(d_loss, self.disc.trainable_variables)
            self.disc_optimizer.apply_gradients(zip(grads, self.disc.trainable_variables))

        # -------------------
        # Train Generator
        # -------------------
        z = tf.random.normal([batch_size, self.latent_dim])
        with tf.GradientTape() as tape:
            fake_images = self.gen(z)
            g_loss = -tf.reduce_mean(self.disc(fake_images))
        grads = tape.gradient(g_loss, self.gen.trainable_variables)
        self.gen_optimizer.apply_gradients(zip(grads, self.gen.trainable_variables))

        return d_loss, g_loss

# -----------------------------
# Training Loop with Checkpoint Resume via sys.argv
# -----------------------------
if __name__ == "__main__":
    data_dir = "pokemon_pngs"
    img_size = (128,128)
    batch_size = 16
    latent_dim = 128
    save_dir = "checkpoints"
    os.makedirs(save_dir, exist_ok=True)

    # Get checkpoint path from command line argument if provided
    checkpoint_path = sys.argv[1] if len(sys.argv) > 1 else None

    pokemon_images = load_images(data_dir, img_size)
    dataset = tf.data.Dataset.from_tensor_slices(pokemon_images)\
        .shuffle(len(pokemon_images))\
        .batch(batch_size)\
        .prefetch(tf.data.AUTOTUNE)

    gen = Generator(latent_dim=latent_dim)
    disc = Discriminator()
    wgan = WGAN_GP(gen, disc, latent_dim=latent_dim)

    start_epoch = 1

    # Load checkpoint weights if path provided
    if checkpoint_path is not None:
        print(f"Loading checkpoint from {checkpoint_path}...")
        gen.load_weights(os.path.join(checkpoint_path, "generator"))
        disc.load_weights(os.path.join(checkpoint_path, "discriminator"))
        # Load last epoch number to resume
        epoch_file = os.path.join(checkpoint_path, "last_epoch.txt")
        if os.path.exists(epoch_file):
            with open(epoch_file, "r") as f:
                start_epoch = int(f.read()) + 1
            print(f"Resuming from epoch {start_epoch}")

    epochs = 1000
    for epoch in range(start_epoch, epochs+1):
        start_time = time.time()
        for real_batch in dataset:
            d_loss, g_loss = wgan.train_step(real_batch)
        elapsed = time.time() - start_time
        print(f"Epoch {epoch}: D_loss={d_loss:.4f}, G_loss={g_loss:.4f}, time={elapsed:.2f}s")

        # Save model weights every 15 epochs or last epoch
        if epoch % 100 == 0 or epoch == epochs:
            gen.save_weights(os.path.join(save_dir, "generator"))
            disc.save_weights(os.path.join(save_dir, "discriminator"))
            with open(os.path.join(save_dir, "last_epoch.txt"), "w") as f:
                f.write(str(epoch))
        elif epoch % 50 == 0:
            # Save **one sample Pokémon image** each epoch
            z = tf.random.normal([1, latent_dim])
            sample_img = gen(z)[0]
            sample_img = (sample_img.numpy() + 1.0)/2.0  # [-1,1] -> [0,1]
            plt.imshow(sample_img)
            plt.axis('off')
            plt.savefig(os.path.join(save_dir, f"sample_epoch_{epoch}.png"))
            plt.close()