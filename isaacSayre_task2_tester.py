#!/usr/bin/env python3
"""
Pokémon Generator Testing Script
- Self-contained: defines Generator/Discriminator classes
- Loads from TensorFlow CheckpointManager
- Supports optional hint image input
- User-friendly CLI
"""

import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from PIL import Image
from tensorflow.keras import layers

# -----------------------------
# Configuration
# -----------------------------
CHECKPOINT_DIR = "checkpoints"
OUTPUT_DIR = "generated"
LATENT_DIM = 128
IMG_SIZE = 128
NUM_HEADS = 3

os.makedirs(OUTPUT_DIR, exist_ok=True)

# -----------------------------
# Minimal Layers & Generator
# -----------------------------
class SelfAttention(layers.Layer):
    def __init__(self, channels):
        super().__init__()
        self.query = layers.Conv2D(channels//8, 1, padding='same')
        self.key   = layers.Conv2D(channels//8, 1, padding='same')
        self.value = layers.Conv2D(channels, 1, padding='same')
        self.gamma = self.add_weight(shape=(), initializer='zeros', trainable=True)
    def call(self, x):
        b,h,w,c = tf.shape(x)[0], tf.shape(x)[1], tf.shape(x)[2], tf.shape(x)[3]
        q = tf.reshape(self.query(x), [b,h*w,-1])
        k = tf.reshape(self.key(x), [b,h*w,-1])
        v = tf.reshape(self.value(x), [b,h*w,c])
        attn = tf.nn.softmax(tf.matmul(q,k,transpose_b=True), axis=-1)
        out = tf.matmul(attn,v)
        out = tf.reshape(out, [b,h,w,c])
        return self.gamma * out + x

class FeatureFusion(layers.Layer):
    def __init__(self, latent_dim=128, img_size=128, fused_channels=256):
        super().__init__()
        s = img_size // 16
        self.fc_z = layers.Dense(fused_channels*s*s)
        self.fc_evo = layers.Dense(fused_channels*s*s)
        self.hint_proj = layers.Conv2D(fused_channels,1,padding='same')
        self.conv1 = layers.Conv2D(fused_channels,3,padding='same',activation='relu')
        self.conv2 = layers.Conv2D(fused_channels,3,padding='same',activation='relu')
        self.fused_channels = fused_channels
        self.img_size = img_size
    def call(self, z, hint_map=None, evo_seed=None):
        b = tf.shape(z)[0]; s = self.img_size // 16
        feat_z = tf.reshape(self.fc_z(z),(b,s,s,self.fused_channels))
        if evo_seed is not None:
            feat_evo = tf.reshape(self.fc_evo(evo_seed),(b,s,s,self.fused_channels))
            feat_z += feat_evo
        if hint_map is not None:
            hint_resized = tf.image.resize(hint_map,(s,s))
            feat_z += self.hint_proj(hint_resized)
        x = self.conv1(feat_z)
        x = self.conv2(x)
        return x

class Generator(tf.keras.Model):
    def __init__(self, latent_dim=128, img_size=128, num_heads=3, backbone_channels=256):
        super().__init__()
        self.latent_dim = latent_dim
        self.img_size = img_size
        self.num_heads = num_heads
        self.backbone_channels = backbone_channels
        self.fusion = FeatureFusion(latent_dim=latent_dim,img_size=img_size,fused_channels=backbone_channels)
        s = img_size // 16
        self.fc = layers.Dense(backbone_channels*s*s, activation='relu')
        self.reshape_layer = layers.Reshape((s,s,backbone_channels))
        self.conv1 = layers.Conv2D(256,3,padding='same',activation='relu')
        self.sa = SelfAttention(256)
        self.conv2 = layers.Conv2D(512,3,padding='same',activation='relu')
        self.up1 = layers.Conv2DTranspose(512,4,strides=2,padding='same',activation='relu')
        self.up2 = layers.Conv2DTranspose(256,4,strides=2,padding='same',activation='relu')
        self.up3 = layers.Conv2DTranspose(128,4,strides=2,padding='same',activation='relu')
        self.up4 = layers.Conv2DTranspose(64,4,strides=2,padding='same',activation='relu')
        self.original_head = layers.Conv2DTranspose(3,4,strides=1,padding='same',activation='tanh')
        self.extra_heads = []
        for _ in range(max(0,num_heads-1)):
            seq = tf.keras.Sequential([
                layers.Conv2D(64,3,padding='same',activation='relu'),
                layers.Conv2DTranspose(3,4,strides=1,padding='same',activation='tanh')
            ])
            self.extra_heads.append(seq)
    def call(self,z,hint_map=None,evo_seed=None):
        if evo_seed is None:
            evo_seed = tf.random.normal([tf.shape(z)[0],self.latent_dim])
        if hint_map is None:
            hint_map = tf.zeros([tf.shape(z)[0],self.img_size,self.img_size,3],dtype=tf.float32)
        fused = self.fusion(z,hint_map,evo_seed)
        x = self.fc(z)
        x = self.reshape_layer(x)
        x = x + fused
        x = self.conv1(x)
        x = self.sa(x)
        x = self.conv2(x)
        x = self.up1(x)
        x = self.up2(x)
        x = self.up3(x)
        x = self.up4(x)
        out0 = self.original_head(x)
        extras = [head(x) for head in self.extra_heads]
        return [out0]+extras

class Discriminator(tf.keras.Model):
    def __init__(self):
        super().__init__()
        self.conv1 = layers.Conv2D(64,4,strides=2,padding='same')
        self.act1 = layers.LeakyReLU(0.2)
        self.conv2 = layers.Conv2D(128,4,strides=2,padding='same')
        self.act2 = layers.LeakyReLU(0.2)
        self.conv3 = layers.Conv2D(256,4,strides=2,padding='same')
        self.act3 = layers.LeakyReLU(0.2)
        self.final = layers.Conv2D(1,4,padding='same')
    def call(self,x):
        x = tf.cast(x,tf.float32)
        x = self.act1(self.conv1(x))
        x = self.act2(self.conv2(x))
        x = self.act3(self.conv3(x))
        x = self.final(x)
        return x

# -----------------------------
# Load Generator from CheckpointManager
# -----------------------------
def load_generator_from_checkpoint(checkpoint_dir=CHECKPOINT_DIR):
    gen = Generator(latent_dim=LATENT_DIM,img_size=IMG_SIZE,num_heads=NUM_HEADS)
    disc = Discriminator()  # needed for checkpoint

    # Warm-up
    _z = tf.random.normal([1,LATENT_DIM])
    _hint = tf.zeros([1,IMG_SIZE,IMG_SIZE,3],dtype=tf.float32)
    _evo = tf.random.normal([1,LATENT_DIM])
    _ = gen(_z,_hint,_evo)
    _ = disc(_hint)

    checkpoint = tf.train.Checkpoint(generator=gen,discriminator=disc)
    manager = tf.train.CheckpointManager(checkpoint,checkpoint_dir,max_to_keep=5)
    if manager.latest_checkpoint:
        checkpoint.restore(manager.latest_checkpoint).expect_partial()
        print(f"✅ Restored from checkpoint: {manager.latest_checkpoint}")
    else:
        print("⚠ No checkpoint found, generator initialized randomly")
    return gen

# -----------------------------
# User Input Helpers
# -----------------------------
def request_int(prompt, default=None):
    while True:
        text = input(f"{prompt} " + (f"[default={default}]: " if default else ": "))
        if text.strip() == "" and default is not None:
            return default
        try:
            return int(text)
        except ValueError:
            print("❗ Please enter a valid number.")

def request_seed():
    text = input("Enter a seed for reproducible output (or press Enter to randomize): ")
    if text.strip() == "":
        return None
    try:
        return int(text)
    except ValueError:
        print("Invalid seed — using random.")
        return None

def request_hint_image():
    path = input("Enter path to a hint image (or press Enter to skip): ").strip()
    if path == "":
        return None
    if not os.path.exists(path):
        print(f"❗ File not found: {path}. Ignoring hint.")
        return None
    img = Image.open(path).convert("RGB").resize((IMG_SIZE,IMG_SIZE))
    img = np.array(img).astype(np.float32)
    img = (img/127.5)-1.0
    img = np.expand_dims(img,axis=0)
    return tf.convert_to_tensor(img,dtype=tf.float32)

# -----------------------------
# Image Generation
# -----------------------------
def save_and_show_image(img_tensor,file_path,gamma=0.9):
    img = (img_tensor+1.0)/2.0
    img = np.clip(img**gamma,0.0,1.0)
    plt.imsave(file_path,img)
    plt.imshow(img)
    plt.axis('off')
    plt.show()

def generate_pokemon(gen,n_images=1,seed=None,hint_map=None):
    if seed is not None:
        tf.random.set_seed(seed)
        np.random.seed(seed)
    for i in range(n_images):
        z = tf.random.normal([1,LATENT_DIM])
        evo_seed = tf.random.normal([1,LATENT_DIM])
        hint = hint_map if hint_map is not None else tf.zeros([1,IMG_SIZE,IMG_SIZE,3],dtype=tf.float32)
        sample_heads = gen(z,hint,evo_seed)
        img = sample_heads[0][0].numpy()
        file_path = os.path.join(OUTPUT_DIR,f"pokemon_{i+1}.png")
        save_and_show_image(img,file_path)
        print(f"✅ Saved: {file_path}")

# -----------------------------
# Main
# -----------------------------
def main():
    gen = load_generator_from_checkpoint()
    print("\n-------------------------------------------------")
    print("🧪 Pokémon Generator - Testing Interface")
    print("-------------------------------------------------")
    
    n = request_int("How many Pokémon would you like to generate?", default=1)
    seed = request_seed()
    hint_map = request_hint_image()
    
    generate_pokemon(gen,n_images=n,seed=seed,hint_map=hint_map)
    print("\n📁 All images saved to:", OUTPUT_DIR)
    print("✨ Enjoy your creations!")

if __name__ == "__main__":
    main()
