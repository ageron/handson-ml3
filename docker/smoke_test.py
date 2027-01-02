"""Quick check that a freshly built Docker image works.

Use the --gpu option to also check the CUDA libraries. This does not require a
GPU, but it does not replace a test on a machine that has one.
"""
import ctypes
import os
import platform
import subprocess
import sys
import tempfile

import accelerate
import ale_py
import gymnasium as gym
import google.cloud.aiplatform
import keras_tuner
import nltk
import numpy as np
import pandas as pd
import sklearn
import statsmodels
import tensorflow as tf
import tensorflow_datasets as tfds
import tensorflow_hub
import tf_keras
import torch
import transformers
import urlextract
import xgboost
from tensorflow_serving.apis import predict_pb2

print("Platform:", platform.machine(), "- Python", platform.python_version())
for lib in (tf, tf_keras, np, pd, sklearn, transformers, xgboost, gym, torch):
    print(lib.__name__, lib.__version__)

# Train a tiny model
X = np.random.rand(64, 8, 8, 1)
model = tf.keras.Sequential([tf.keras.layers.Conv2D(4, 3, activation="relu"),
                             tf.keras.layers.Flatten(),
                             tf.keras.layers.Dense(1)])
model.compile(loss="mse", optimizer="adam")
model.fit(X, X.mean(axis=(1, 2)), epochs=1, verbose=0)
print("Training OK")

# Load a fake dataset, to avoid downloading the real one
with tfds.testing.mock_data(num_examples=5):
    dataset = tfds.load("mnist", split="train", as_supervised=True)
    assert len(list(dataset)) == 5
print("TensorFlow Datasets OK")

# Chapter 18
gym.register_envs(ale_py)
for name in ("LunarLander-v3", "ALE/Breakout-v5"):
    env = gym.make(name, render_mode="rgb_array")
    env.reset(seed=42)
    env.step(env.action_space.sample())
    env.render()
    print(name, "OK")

# Chapter 13: compile a protobuf definition, then import the result
with tempfile.TemporaryDirectory() as tmp_dir:
    with open(os.path.join(tmp_dir, "smoke.proto"), "w") as f:
        f.write('syntax = "proto3";\nmessage Smoke { string name = 1; }\n')
    subprocess.run(["protoc", "smoke.proto", "--python_out=."], cwd=tmp_dir,
                   check=True)
    sys.path.insert(0, tmp_dir)
    from smoke_pb2 import Smoke
    assert Smoke.FromString(Smoke(name="Al").SerializeToString()).name == "Al"
print("protoc OK")

for command in ("dot -V", "ffmpeg -version", "git --version", "nbdiff -h",
                "jupyter lab --version"):
    subprocess.run(command.split(), check=True, stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL)
print("Commands OK")

if "--gpu" in sys.argv:
    assert tf.test.is_built_with_cuda()
    for lib in ("libcudart.so.11.0", "libcublas.so.11", "libcublasLt.so.11",
                "libcufft.so.10", "libcusolver.so.11", "libcusparse.so.11",
                "libcudnn.so.8"):
        ctypes.CDLL(lib)
    cudnn_version = ctypes.CDLL("libcudnn.so.8").cudnnGetVersion()
    print("CUDA libraries OK, cuDNN", cudnn_version)
    assert cudnn_version >= 8600  # or else TensorFlow 2.14 rejects it
    subprocess.run(["ptxas", "--version"], check=True)  # used by XLA
