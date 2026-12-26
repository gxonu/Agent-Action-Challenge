"""행 단위 int8 양자화로 분류 모델을 저장하고, 추론 시 fp16으로 복원한다.

bitsandbytes 없이 torch + safetensors만 사용한다.
- 저장: 2차원 가중치(선형층·임베딩)를 행별 스케일로 int8 저장, 나머지는 fp16.
- 복원: from_config로 뼈대를 만들고 int8 → fp16 복원 후 load_state_dict.
  복원된 모델은 일반 fp16 모델이라 추론 속도가 fp16과 같다.

한 변이 MIN_DIM보다 작은 행렬(분류 헤드 등)은 양자화하지 않는다.
분류 헤드를 int8로 만들면 정확도가 붕괴한다 (실측 0.76 → 0.10).

사용 예:
    model = AutoModelForSequenceClassification.from_pretrained("path/to/finetuned")
    tok = AutoTokenizer.from_pretrained("path/to/finetuned")
    save_int8(model, tok, "submit/model/mmbert_i8")

    model = load_int8("submit/model/mmbert_i8", device="cuda")
"""
import os

import torch
from safetensors.torch import load_file, save_file
from transformers import AutoConfig, AutoModelForSequenceClassification

SCALE_SUFFIX = ".__scale__"
MIN_DIM = 16


def quantize_state_dict(state_dict):
    """state_dict → {이름: int8 텐서, 이름.__scale__: fp16 스케일, 그 외: fp16 텐서}."""
    out = {}
    for name, w in state_dict.items():
        if w.dim() == 2 and min(w.shape) >= MIN_DIM:
            w = w.float()
            scale = (w.abs().amax(dim=1, keepdim=True) / 127).clamp(min=1e-8)
            out[name] = torch.round(w / scale).clamp(-127, 127).to(torch.int8).contiguous()
            out[name + SCALE_SUFFIX] = scale.half().contiguous()
        elif w.is_floating_point():
            out[name] = w.half().contiguous()
        else:
            out[name] = w.contiguous()
    return out


def dequantize_state_dict(packed):
    """quantize_state_dict의 역변환. int8 텐서는 fp16으로 복원한다."""
    out = {}
    for name, t in packed.items():
        if name.endswith(SCALE_SUFFIX):
            continue
        scale = packed.get(name + SCALE_SUFFIX)
        if scale is not None:
            out[name] = (t.float() * scale.float()).half()
        else:
            out[name] = t.half() if t.is_floating_point() else t
    return out


def save_int8(model, tokenizer, out_dir):
    """양자화 가중치(quant.safetensors) + config + 토크나이저를 저장하고 디스크 크기(GB)를 반환."""
    os.makedirs(out_dir, exist_ok=True)
    save_file(quantize_state_dict(model.state_dict()), os.path.join(out_dir, "quant.safetensors"))
    model.config.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    return sum(
        os.path.getsize(os.path.join(root, f)) for root, _, files in os.walk(out_dir) for f in files
    ) / 1e9


def load_int8(model_dir, device="cuda"):
    """save_int8로 저장한 디렉터리를 fp16 분류 모델로 복원한다."""
    config = AutoConfig.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_config(config)
    state = dequantize_state_dict(load_file(os.path.join(model_dir, "quant.safetensors")))
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    if device == "cuda":
        model.half()
    return model
