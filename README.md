# Run RLEdit

Use Python 3.10 on a machine with an NVIDIA GPU. From the repository root, create a virtual environment and activate it.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
```

Install a matching CUDA-enabled [PyTorch and torchvision](https://pytorch.org/get-started/locally/) in the environment, then install the project dependencies.

```bash
python -m pip install -e . pycocotools 'torchmetrics==1.4.0' 'huggingface-hub<0.26' 'numpy<2'
```

Download the [COCO 2017 training images](https://cocodataset.org/#download) and extract them to `/workspace/data/train2017`, or set `IMGSET_PATH` in `dataset.py` to the extracted directory. The prompts and filtered annotations are in `assets/`. For batched training, use same-size RGB images with height and width divisible by 8, and keep the bounding boxes and segmentations aligned with any image resizing.

Start training from the repository root. The first run downloads InstructPix2Pix and CLIP from Hugging Face.

```bash
WANDB_MODE=disabled accelerate launch --num_processes 1 train.py --config config/base.py
```

Set training parameters in `config/base.py`. The default log and checkpoint directory is `logs/`.
