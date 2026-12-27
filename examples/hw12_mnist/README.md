# HW12: Handwritten Digit Recognition (MLP & CNN)

This directory contains the original HW12 MNIST assignment files (`hw12.py`, `hw12_support.py`, `evaluate.py`, `draw_digit.py`), pretrained checkpoints (`mlp.pt`, `cnn.pt`), subset dataset (`data/`), mistake plots (`results/`), and an `nnviz` recording script (`record_hw12.py`).

## Verify Original Evaluation

Run `evaluate.py` from inside this directory:

```bash
cd examples/hw12_mnist
python evaluate.py --skip-check
```

With the included checkpoints:
- **MLP**: 97.30% test accuracy (240,610 parameters)
- **CNN**: 98.45% test accuracy (21,900 parameters)

## Record Training with nnviz

From the repository root:

```bash
python examples/hw12_mnist/record_hw12.py
```

By default, this trains both the HW12 MLP and HW12 CNN for a few fast epochs and writes:
- `runs/hw12_mlp.nnviz`
- `runs/hw12_cnn.nnviz`

Then inspect them in the browser:

```bash
python -m nnviz serve runs/
```

## Interactive Digit Drawing

The original Tkinter drawing tool is also preserved:

```bash
cd examples/hw12_mnist
python draw_digit.py
```
