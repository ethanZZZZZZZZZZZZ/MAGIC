# Third-party notices

These notices preserve the licenses of the source components. They do not set a project-wide license for MAGIC.

## Vision Transformer

The implementation in `magic/models/vit.py` and the reference initialization routine were adapted from [FSCIL-Calibration](https://github.com/dipamgoswami/FSCIL-Calibration). The original notice follows.

```text
MIT License

Copyright (c) 2024 Dipam Goswami

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

The upstream ViT also references the following projects.

- [Unify Parameter-Efficient Tuning](https://github.com/jxhe/unify-parameter-efficient-tuning)
- [timm / pytorch-image-models](https://github.com/huggingface/pytorch-image-models)
- [DeiT](https://github.com/facebookresearch/deit)
- [MAE](https://github.com/facebookresearch/mae)

## Adapter and expert implementation

The modules `magic/models/adapter.py`, `kv_base.py`, and `token_moe.py` and related interfaces derive from local DIA, MIC_Houston_KV_Missing and token-level MoE implementations. The DIA implementation was built on the [InfLoRA](https://github.com/liangyanshuo/InfLoRA) framework. The two source copies carried the same notice, reproduced below.

```text
MIT License

Copyright (c) 2021 Fu-Yun Wang.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## External dependencies and data

PyTorch, torchvision, timm, NumPy and SciPy retain their own licenses. Datasets, checkpoints and experiment outputs are excluded from this repository.
