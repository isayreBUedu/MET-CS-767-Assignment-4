#!/usr/bin/env python3

import os
import sys
import time
import glob
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# -----------------------------
# Utilities
# -----------------------------
def load_images(data_dir, img_size=(128,128)):
    from PIL import Image
    images = []
    for f in glob.glob(os.path.join(data_dir, "*.png")):
        img = Image.open(f).convert("RGB").resize(img_size)
        img = np.array(img).astype(np.float32)
        img = (img / 127.5) - 1.0
        images.append(img)
    if len(images) == 0:
        raise RuntimeError(f"No PNG images found in {data_dir}")
    return np.array(images, dtype=np.float32)

def interpolate_latents(z1, z2, steps=5):
    return [ (1.0 - alpha) * z1 + alpha * z2 for alpha in np.linspace(0.0, 1.0, steps) ]

# -----------------------------
# Self-Attention layer
# -----------------------------
class SelfAttention(layers.Layer):
    def __init__(self, channels, name="self_attention"):
        super().__init__(name=name)
        self.channels = channels
        # Explicit names to be extra safe
        self.query = layers.Conv2D(channels//8, 1, padding='same', name=f"{self.name}_query")
        self.key   = layers.Conv2D(channels//8, 1, padding='same', name=f"{self.name}_key")
        self.value = layers.Conv2D(channels,     1, padding='same', name=f"{self.name}_value")
        self.gamma = self.add_weight(
            shape=(),
            initializer='zeros',
            trainable=True,
            name=f"{self.name}_gamma"
        )

    def call(self, x):
        b = tf.shape(x)[0]; h = tf.shape(x)[1]; w = tf.shape(x)[2]; c = tf.shape(x)[3]
        q = self.query(x); k = self.key(x); v = self.value(x)
        q_flat = tf.reshape(q, [b, h*w, -1])
        k_flat = tf.reshape(k, [b, h*w, -1])
        v_flat = tf.reshape(v, [b, h*w, c])
        attn = tf.nn.softmax(tf.matmul(q_flat, k_flat, transpose_b=True), axis=-1)
        out = tf.matmul(attn, v_flat)
        out = tf.reshape(out, [b, h, w, c])
        return self.gamma * out + x

# -----------------------------
# FeatureFusion
# -----------------------------
class FeatureFusion(layers.Layer):
    def __init__(self, latent_dim=128, img_size=128, fused_channels=256, name="feature_fusion"):
        super().__init__(name=name)
        self.img_size = img_size
        self.fused_channels = fused_channels
        s = img_size // 16
        self.fc_z = layers.Dense(fused_channels * s * s, name=f'{self.name}_fc_z')
        self.fc_evo = layers.Dense(fused_channels * s * s, name=f'{self.name}_fc_evo')
        self.hint_proj = layers.Conv2D(fused_channels, 1, padding='same', name=f'{self.name}_hint_proj')
        # PATCH: give these explicit names
        self.conv1 = layers.Conv2D(
            fused_channels, 3, padding='same', activation='relu', name=f'{self.name}_conv1'
        )
        self.conv2 = layers.Conv2D(
            fused_channels, 3, padding='same', activation='relu', name=f'{self.name}_conv2'
        )

    def call(self, z, hint_map=None, evo_seed=None):
        b = tf.shape(z)[0]; s = self.img_size // 16
        feat_z = tf.reshape(self.fc_z(z), (b, s, s, self.fused_channels))
        if evo_seed is not None:
            feat_evo = tf.reshape(self.fc_evo(evo_seed), (b, s, s, self.fused_channels))
            feat_z = feat_z + feat_evo
        if hint_map is not None:
            hint_resized = tf.image.resize(hint_map, (s, s))
            hint_proj = self.hint_proj(hint_resized)
            feat_z = feat_z + hint_proj
        x = self.conv1(feat_z); x = self.conv2(x)
        return x

# -----------------------------
# Generator (multi-head)
# -----------------------------
class Generator(tf.keras.Model):
    def __init__(self, latent_dim=128, img_size=128, num_heads=3, backbone_channels=256, name="generator"):
        super().__init__(name=name)
        self.latent_dim = latent_dim
        self.img_size = img_size
        self.num_heads = num_heads
        self.backbone_channels = backbone_channels

        self.fusion = FeatureFusion(
            latent_dim=latent_dim,
            img_size=img_size,
            fused_channels=backbone_channels,
            name="feature_fusion_block"
        )

        s = img_size // 16
        self.fc = layers.Dense(
            backbone_channels * s * s,
            activation='relu',
            name='backbone_fc'
        )
        self.reshape_layer = layers.Reshape(
            (s, s, backbone_channels),
            name='backbone_reshape'
        )
        self.conv1 = layers.Conv2D(
            256, 3, padding='same', activation='relu', name='backbone_conv1'
        )
        self.sa = SelfAttention(256, name="backbone_self_attention")
        self.conv2 = layers.Conv2D(
            512, 3, padding='same', activation='relu', name='backbone_conv2'
        )
        self.up1 = layers.Conv2DTranspose(
            512, 4, strides=2, padding='same', activation='relu', name='backbone_up1'
        )
        self.up2 = layers.Conv2DTranspose(
            256, 4, strides=2, padding='same', activation='relu', name='backbone_up2'
        )
        self.up3 = layers.Conv2DTranspose(
            128, 4, strides=2, padding='same', activation='relu', name='backbone_up3'
        )
        self.up4 = layers.Conv2DTranspose(
            64,  4, strides=2, padding='same', activation='relu', name='backbone_up4'
        )

        self.original_head = layers.Conv2DTranspose(
            3, 4, strides=1, padding='same', activation='tanh', name='original_head'
        )

        # PATCH: add names to inner layers in extra heads
        self.extra_heads = []
        for i in range(max(0, self.num_heads - 1)):
            seq = tf.keras.Sequential([
                layers.Conv2D(
                    64, 3, padding='same', activation='relu',
                    name=f'head_{i}_conv'
                ),
                layers.Conv2DTranspose(
                    3, 4, strides=1, padding='same', activation='tanh',
                    name=f'head_{i}_deconv'
                )
            ], name=f'head_{i}_seq')
            self.extra_heads.append(seq)

    def call(self, z, hint_map=None, evo_seed=None):
        # evo_seed/hint_map fallback
        if evo_seed is None:
            evo_seed = tf.random.normal([tf.shape(z)[0], self.latent_dim])
        if hint_map is None:
            hint_map = tf.zeros(
                [tf.shape(z)[0], self.img_size, self.img_size, 3],
                dtype=tf.float32
            )

        fused = self.fusion(z, hint_map=hint_map, evo_seed=evo_seed)  # [B, s, s, C]
        x = self.fc(z)
        x = self.reshape_layer(x)  # [B, s, s, C]
        x = x + fused
        x = self.conv1(x); x = self.sa(x); x = self.conv2(x)
        x = self.up1(x); x = self.up2(x); x = self.up3(x); x = self.up4(x)
        out0 = self.original_head(x)
        extras = [ head(x) for head in self.extra_heads ]
        return [out0] + extras

# -----------------------------
# Discriminator
# -----------------------------
class Discriminator(tf.keras.Model):
    def __init__(self, name="discriminator"):
        super().__init__(name=name)
        # PATCH: add explicit names to all layers
        self.conv1 = layers.Conv2D(
            64, 4, strides=2, padding='same', name='disc_conv1'
        )
        self.act1  = layers.LeakyReLU(0.2, name='disc_act1')
        self.conv2 = layers.Conv2D(
            128, 4, strides=2, padding='same', name='disc_conv2'
        )
        self.act2  = layers.LeakyReLU(0.2, name='disc_act2')
        self.conv3 = layers.Conv2D(
            256, 4, strides=2, padding='same', name='disc_conv3'
        )
        self.act3  = layers.LeakyReLU(0.2, name='disc_act3')
        self.final = layers.Conv2D(
            1, 4, padding='same', name='disc_final'
        )

    def call(self, x):
        x = tf.cast(x, tf.float32)
        x = self.act1(self.conv1(x))
        x = self.act2(self.conv2(x))
        x = self.act3(self.conv3(x))
        x = self.final(x)
        # return patch map; user code reduces mean when needed
        return x

# -----------------------------
# Loss helpers
# -----------------------------
def gradient_penalty(discriminator, real, fake):
    batch_size = tf.shape(real)[0]
    alpha = tf.random.uniform([batch_size, 1, 1, 1], 0.0, 1.0, dtype=tf.float32)
    interp = real + alpha * (fake - real)
    with tf.GradientTape() as t:
        t.watch(interp)
        pred = discriminator(interp)
    grads = t.gradient(pred, [interp])[0]
    slopes = tf.sqrt(tf.reduce_sum(tf.square(grads), axis=[1,2,3]) + 1e-12)
    gp = tf.reduce_mean((slopes - 1.0)**2)
    return gp

def mode_seeking_loss_all_heads(fake_list, eps=1e-6):
    n = len(fake_list)
    if n < 2:
        return tf.constant(0.0, dtype=tf.float32)
    loss = tf.constant(0.0, dtype=tf.float32)
    count = 0
    for i in range(n):
        for j in range(i+1, n):
            d = tf.reduce_mean(tf.abs(fake_list[i] - fake_list[j]))
            loss += 1.0 / (d + eps)
            count += 1
    return loss / tf.cast(max(1, count), tf.float32)

def evolutionary_smoothness_loss(seq_imgs):
    loss = tf.constant(0.0, dtype=tf.float32); count = 0
    for i in range(len(seq_imgs)-1):
        loss += tf.reduce_mean(tf.square(seq_imgs[i+1] - seq_imgs[i]))
        count += 1
    return loss / tf.cast(max(1, count), tf.float32)

# -----------------------------
# Trainer
# -----------------------------
class WGANTrainer:
    def __init__(self, generator, discriminator,
                 latent_dim=128, critic_steps=3,
                 gp_weight=10.0, diversity_weight=0.1, smooth_weight=0.05,
                 lr=1e-4):
        self.gen = generator; self.disc = discriminator
        self.latent_dim = latent_dim; self.critic_steps = critic_steps
        self.gp_weight = gp_weight; self.diversity_weight = diversity_weight; self.smooth_weight = smooth_weight
        # consistent optimizer attribute names:
        self.gen_optimizer = tf.keras.optimizers.Adam(lr, beta_1=0.5, beta_2=0.9, name="gen_optimizer")
        self.disc_optimizer = tf.keras.optimizers.Adam(lr, beta_1=0.5, beta_2=0.9, name="disc_optimizer")

    @tf.function
    def train_discriminator_step(self, real_images, hint_map):
        batch_size = tf.shape(real_images)[0]
        z = tf.random.normal([batch_size, self.latent_dim])
        evo_seed = tf.random.normal([batch_size, self.latent_dim])
        with tf.GradientTape() as tape:
            fake_list = self.gen(z, hint_map, evo_seed)
            fake = fake_list[0]
            real_out = self.disc(real_images)
            fake_out = self.disc(fake)
            # WGAN: use mean of patch map as score
            gp = gradient_penalty(self.disc, real_images, fake)
            d_loss = tf.reduce_mean(fake_out) - tf.reduce_mean(real_out) + self.gp_weight * gp
        grads = tape.gradient(d_loss, self.disc.trainable_variables)
        self.disc_optimizer.apply_gradients(zip(grads, self.disc.trainable_variables))
        return d_loss

    @tf.function
    def train_generator_step(self, batch_size, hint_map):
        # ----------------------------------------------------
        # Sample latent vectors
        # ----------------------------------------------------
        z = tf.random.normal([batch_size, self.latent_dim])
        z2 = tf.random.normal([batch_size, self.latent_dim])   # for interpolation
        evo_seed = tf.random.normal([batch_size, self.latent_dim])

        with tf.GradientTape() as tape:
            # ----------------------------------------------------
            # Generator forward pass (multi-modal)
            # ----------------------------------------------------
            fake_list = self.gen(z, hint_map, evo_seed)       # list of K images
            fake_main = fake_list[0]                          # use head 0 for training

            # ----------------------------------------------------
            # Generator adversarial loss
            # ----------------------------------------------------
            adv_loss = -tf.reduce_mean(self.disc(fake_main))

            # ----------------------------------------------------
            # Mode-Seeking Diversity Loss (use helper)
            # ----------------------------------------------------
            ms_loss = mode_seeking_loss_all_heads(fake_list)

            # ----------------------------------------------------
            # Evolution Smoothness Loss (interpolate z->z2)
            # ----------------------------------------------------
            steps = 5
            alphas = tf.reshape(tf.linspace(0., 1., steps), (steps, 1, 1))
            z_exp = tf.expand_dims(z, 0)      # [1,B,D]
            z2_exp = tf.expand_dims(z2, 0)    # [1,B,D]
            seq_latents = (1.0 - alphas) * z_exp + alphas * z2_exp  # [steps, B, D]

            seq_imgs = []
            for i in tf.range(tf.shape(seq_latents)[0]):
                img = self.gen(seq_latents[i], hint_map, evo_seed)[0]   # use head 0
                seq_imgs.append(img)

            smooth_loss = evolutionary_smoothness_loss(seq_imgs)

            # ----------------------------------------------------
            # Total Generator Loss (use trainer hyperparameters)
            # ----------------------------------------------------
            g_loss = adv_loss + self.diversity_weight * ms_loss + self.smooth_weight * smooth_loss

        grads = tape.gradient(g_loss, self.gen.trainable_variables)
        self.gen_optimizer.apply_gradients(zip(grads, self.gen.trainable_variables))

        # Return diagnostic values
        return {
            "g_loss": g_loss,
            "adv_loss": adv_loss,
            "ms_loss": ms_loss,
            "smooth_loss": smooth_loss
        }

# -----------------------------
# Sample saving
# -----------------------------
def save_sample_images(sample_heads, save_prefix, gamma=0.9):
    # ensure dir exists; if dirname is empty use current dir
    dirname = os.path.dirname(save_prefix)
    if dirname == "":
        dirname = "."
    os.makedirs(dirname, exist_ok=True)

    imgs = []
    if isinstance(sample_heads, list):
        for head in sample_heads:
            # head likely has batch dim; take first example
            im = head[0].numpy()
            imgs.append(im)
    else:
        arr = sample_heads.numpy()
        # if has batch dim, take first
        if arr.ndim == 4:
            arr = arr[0]
        imgs = [arr]

    imgs = [ np.clip((im + 1.0) / 2.0, 0.0, 1.0) for im in imgs ]
    imgs = [ np.clip(np.power(im, gamma), 0.0, 1.0) for im in imgs ]
    for i, im in enumerate(imgs):
        plt.imsave(f"{save_prefix}_head{i}.png", im)

# -----------------------------
# Main
# -----------------------------
if __name__ == "__main__":
    data_dir = "pokemon_pngs"
    save_dir = "checkpoints"
    os.makedirs(save_dir, exist_ok=True)

    img_size = (128,128)
    batch_size = 8
    latent_dim = 128
    num_heads = 3
    epochs = 200
    critic_steps = 3

    # dataset
    images = load_images(data_dir, img_size)
    dataset = (
        tf.data.Dataset.from_tensor_slices(images)
        .shuffle(len(images))
        .batch(batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )

    # models
    gen = Generator(latent_dim=latent_dim, img_size=img_size[0], num_heads=num_heads, backbone_channels=256)
    disc = Discriminator()
    trainer = WGANTrainer(
        gen, disc, latent_dim=latent_dim, critic_steps=critic_steps,
        gp_weight=10.0, diversity_weight=0.1, smooth_weight=0.05
    )

    # warm-up to create weights
    _z = tf.random.normal([1, latent_dim])
    _hint = tf.zeros([1, img_size[0], img_size[1], 3], dtype=tf.float32)
    _evo = tf.random.normal([1, latent_dim])
    _ = gen(_z, _hint, _evo)
    _ = disc(_hint)

    # checkpoint manager (saves optimizer state too)
    checkpoint = tf.train.Checkpoint(
        generator=gen,
        discriminator=disc,
        gen_optimizer=trainer.gen_optimizer,
        disc_optimizer=trainer.disc_optimizer
    )
    ckpt_prefix = os.path.join(save_dir, "ckpt")
    manager = tf.train.CheckpointManager(checkpoint, directory=save_dir, max_to_keep=3)

    # optional resume
    checkpoint_dir = sys.argv[1] if len(sys.argv) > 1 else None
    start_epoch = 1
    if checkpoint_dir is not None:
        try:
            ckpt = tf.train.latest_checkpoint(checkpoint_dir)
            if ckpt:
                checkpoint.restore(ckpt)
                print("✓ Restored checkpoint:", ckpt)
            else:
                print("No checkpoint found in", checkpoint_dir)
        except Exception as e:
            print("✗ Could not restore checkpoint:", e)

    # training loop
    for epoch in range(start_epoch, epochs+1):
        t0 = time.time()
        d_loss_val = None
        g_loss_val = None
        adv_val = 0.0; div_val = 0.0; smooth_val = 0.0

        for real_batch in dataset:
            hint_map = tf.zeros(
                [tf.shape(real_batch)[0], img_size[0], img_size[1], 3],
                dtype=tf.float32
            )
            # critic steps
            for _ in range(trainer.critic_steps):
                d_loss_val = trainer.train_discriminator_step(real_batch, hint_map)
            g_res = trainer.train_generator_step(tf.shape(real_batch)[0], hint_map)
            # g_res is dict
            g_loss_val = g_res["g_loss"]
            adv_val = g_res["adv_loss"]
            div_val = g_res["ms_loss"]
            smooth_val = g_res["smooth_loss"]

        t1 = time.time()
        print(
            f"Epoch {epoch} | D={float(d_loss_val):.4f} | G={float(g_loss_val):.4f} | "
            f"adv={float(adv_val):.4f} | div={float(div_val):.6f} | "
            f"smooth={float(smooth_val):.6f} | time={t1-t0:.1f}s"
        )

        # save sample images
        if epoch % 5 == 0 or epoch == epochs:
            z = tf.random.normal([1, latent_dim])
            evo_seed = tf.random.normal([1, latent_dim])
            hint = tf.zeros([1, img_size[0], img_size[1], 3], dtype=tf.float32)
            sample_heads = gen(z, hint, evo_seed)
            save_sample_images(sample_heads, os.path.join(save_dir, f"sample_epoch_{epoch}"))

        # checkpoint manager save
        if epoch % 20 == 0 or epoch == epochs or epoch == 1:
            manager.save()
            print("Saved checkpoint at epoch", epoch)

    print("Training finished.")
