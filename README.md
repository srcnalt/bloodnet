<h1><img src="media/logo.png" alt="Bloodnet" width="420"></h1>

[![Bloodnet, a neural network library for Blood. Click to watch the video.](media/preview.gif)](media/bloodnet.mp4)

A neural network library for [Blood](https://github.com/anomalyco/blood). Build and train models for text, images, sound
and numbers.

## Install

Add this to your `package.blood`, then run `blood pkg lock`:

```rust
deps: [Dep {
    name: "bloodnet", source: .Git { url: "https://github.com/srcnalt/bloodnet", branch: "main" },
    caps: [.Scheduler], allow_ffi: true
}]
```

## Build a model

```rust
let model = bloodnet.Model.new(28, 28, 1, 1)      // height, width, channels, random seed
model.conv(16, 3)
model.relu()
model.pool(2)
model.dense(10)
provide { std.tasks.PoolTasks } { model.train(images, bloodnet.Course { epochs: 5 }) }
model.predict(image)
```

**Layers:** `conv`, `dense`, `linear`, `relu`, `swiglu`, `pool`, `average`, `drop`, `batch_norm`, `norm`, `rms_norm`,
`skip`, `embed`, `attention`.

## Build a transformer

```rust
let model = bloodnet.Model.new(1, 64, 1, 1)       // 64 tokens at a time
model.embed(kinds, 64)                            // number of different tokens, width
for _ in 0..2 {
    model.rms_norm()
    model.attention(4)
    model.skip(2)
    model.rms_norm()
    model.swiglu(128)
    model.skip(2)
}
model.rms_norm()
model.linear(kinds)
provide { std.tasks.PoolTasks } { model.train_next(tokens, steps: 1000) }
```

Or use the ready-made one:

```rust
let model = bloodnet.Transformer.new(text, 1)
provide { std.tasks.PoolTasks } { model.train(text, steps: 1000) }
let story = model.write("The night", 200)
```

## Write a custom model

For anything the layers don't cover, write how to compute the loss. Bloodnet works out the gradients.

```rust
struct Curve { inputs: Vec<f32>, wanted: Vec<f32>, a: bloodnet.Table, b: bloodnet.Table }

impl bloodnet.CustomModel for Curve {
    fn loss(it: Curve, mut t: bloodnet.Tape, w: bloodnet.Weights, k: u64) -> bloodnet.Var {
        let i = k % it.inputs.len()                       // k counts the examples
        let x = t.input(1, 1, [it.inputs[i]])
        let hidden = t.tanh(t.matmul(x, t.weight(w, it.a)))
        let miss = t.sub(t.matmul(hidden, t.weight(w, it.b)), t.input(1, 1, [it.wanted[i]]))
        t.mul(miss, miss)
    }
}

let weights = bloodnet.Weights.new(1)
let curve = Curve { inputs, wanted, a: weights.random(1, 8), b: weights.random(8, 1) }
provide { std.tasks.PoolTasks } { weights.learn(curve, steps: 2000) }
```

**Operations:** `add`, `sub`, `mul`, `div`, `scale`, `matmul`, `transpose`, `reshape`, `exp`, `log`, `sqrt`, `tanh`,
`sigmoid`, `relu`, `sin`, `cos`, `sum`, `mean`, `sum_rows`, `sum_cols`, `softmax`, `cross_entropy`, `pick`, `columns`,
`join`, `conv`.

## How it works

- Training splits each batch across the CPU cores.
- `train_on_gpu` trains on the graphics card through OpenCL, inside `provide { bloodnet.GpuDriver } { ... }`.
  Transformers and custom models run on the CPU only.
- `save()` turns a model into text, and `load(text)?` brings it back.

Blood is a young language, so use bloodnet for experiments, not production.

[Examples](experiments) · [Benchmarks](benchmark) · [MIT license](LICENSE)
