"""TensorFlow, the usual way: a Keras model and fit()."""
import os, time
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ["KERAS_BACKEND"] = "tensorflow"
import numpy as np
import tensorflow as tf
import keras
from net_common import settings, load, start, report

if os.environ.get("ONE_THREAD"):
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)
path, epochs, sizes = settings()
X, Y, EX, EY = (np.array(a) for a in load(path))
X, EX = X.astype("float32"), EX.astype("float32")
first = [a for w in start(sizes) for a in (np.array(w, "float32").T, np.zeros(len(w), "float32"))]
net = keras.Sequential([keras.Input((sizes[0],)), *(keras.layers.Dense(n, "relu") for n in sizes[1:-1]), keras.layers.Dense(sizes[-1])])
net.compile(keras.optimizers.SGD(0.05, momentum=0.9), keras.losses.SparseCategoricalCrossentropy(from_logits=True), jit_compile=bool(os.environ.get("XLA")))
data = tf.data.Dataset.from_tensor_slices((X, Y)).cache().shuffle(len(X), seed=1).batch(32).prefetch(2)

# Compiling happens on the first call, and is not timed.
net.fit(data, epochs=1, verbose=0)
net.set_weights(first)
for v in net.optimizer.variables:
    if "momentum" in v.path:
        v.assign(np.zeros(v.shape))
began = time.perf_counter()
past = net.fit(data, epochs=epochs, verbose=0)
ms = (time.perf_counter() - began) * 1000
report(ms, past.history["loss"][-1], float((net.predict(EX, verbose=0).argmax(1) == EY).mean()))
