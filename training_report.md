# FunASR Seaco-Paraformer 热词微调训练报告

## 一、实验概述

### 1.1 实验目标
使用增强数据集对 Seaco-Paraformer 模型进行微调，提升目标热词的识别准确率。

### 1.2 目标热词
- 阿里云
- 通义
- 魔搭

### 1.3 实验环境
- 操作系统: Ubuntu 22.04
- Python 版本: 3.12
- 框架: FunASR + PyTorch
- 硬件: GPU (推荐 24GB+ 显存)

---

## 二、数据准备

### 2.1 原始数据
- 样本数量: 500 条语音-文本对
- 数据格式: CSV 文件，包含 `audio_url` (或 `audio_path`) 和 `text` 列

### 2.2 数据清洗与增强 Pipeline

运行 `data_pipeline.py` 进行数据处理：

```bash
python data_pipeline.py \
    --input_csv ./input_data.csv \
    --hotwords 阿里云 通义 魔搭 \
    --output_dir ./output \
    --model paraformer-zh \
    --device cuda \
    --max_error_samples 100 \
    --num_augments 2
```

### 2.3 数据增强策略

对于筛选出的 100 条热词识别错误样本，采用以下增强策略：

1. **原始样本保留**: 保留原始错误样本（1 份）
2. **热词随机插入**: 在文本中随机位置插入缺失的热词（2 份）

最终增强数据集规模: 100 错误样本 × 3 增强 = 300 个训练样本

### 2.4 输出文件结构
```
./output/
├── augmented.csv          # 增强数据集（用于训练）
├── processed_samples.csv  # 所有样本处理结果
├── statistics.json        # 统计信息
└── audios/                # 下载的音频文件
```

---

## 三、模型配置

### 3.1 基础模型
- 模型名称: Seaco-Paraformer (支持热词定制的非自回归模型)
- 模型来源: ModelScope (`iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch`)

### 3.2 配置文件说明

参考 `FunASR11/funasr/models/seaco_paraformer/template.yaml` 中的配置：

```yaml
# 模型架构
model: SeacoParaformer
model_conf:
    ctc_weight: 0.0
    lsm_weight: 0.1
    length_normalized_loss: true
    predictor_weight: 1.0
    predictor_bias: 1
    sampling_ratio: 0.75
    inner_dim: 512
    bias_encoder_type: lstm
    bias_encoder_bid: false
    seaco_lsm_weight: 0.1
    seaco_length_normal: true
    train_decoder: false
    NO_BIAS: 8377

# 编码器配置
encoder: SANMEncoder
encoder_conf:
    output_size: 512
    attention_heads: 4
    linear_units: 2048
    num_blocks: 50
    dropout_rate: 0.1
    positional_dropout_rate: 0.1
    attention_dropout_rate: 0.1
    input_layer: pe
    pos_enc_class: SinusoidalPositionEncoder
    normalize_before: true
    kernel_size: 11
    sanm_shfit: 0
    selfattention_layer_type: sanm

# 解码器配置
decoder: ParaformerSANMDecoder
decoder_conf:
    attention_heads: 4
    linear_units: 2048
    num_blocks: 16
    dropout_rate: 0.1
    positional_dropout_rate: 0.1
    self_attention_dropout_rate: 0.1
    src_attention_dropout_rate: 0.1
    att_layer_num: 16
    kernel_size: 11
    sanm_shfit: 0

# Seaco 解码器配置（热词相关）
seaco_decoder: ParaformerSANMDecoder
seaco_decoder_conf:
    attention_heads: 4
    linear_units: 1024
    num_blocks: 4
    dropout_rate: 0.1
    positional_dropout_rate: 0.1
    self_attention_dropout_rate: 0.1
    src_attention_dropout_rate: 0.1
    kernel_size: 21
    sanm_shfit: 0
    use_output_layer: false
    wo_input_layer: true

# 预测器配置
predictor: CifPredictorV3
predictor_conf:
    idim: 512
    threshold: 1.0
    l_order: 1
    r_order: 1
    tail_threshold: 0.45
    smooth_factor2: 0.25
    noise_threshold2: 0.01
    upsample_times: 3
    use_cif1_cnn: false
    upsample_type: cnn_blstm

# 前端配置
frontend: WavFrontend
frontend_conf:
    fs: 16000
    window: hamming
    n_mels: 80
    frame_length: 25
    frame_shift: 10
    lfr_m: 7
    lfr_n: 6
    dither: 0.0

# 训练配置
train_conf:
  accum_grad: 1
  grad_clip: 5
  max_epoch: 50              # 微调轮数（可调整）
  val_scheduler_criterion:
      - valid
      - acc
  best_model_criterion:
  -   - valid
      - acc
      - max
  keep_nbest_models: 5
  log_interval: 50

# 优化器配置
optim: adam
optim_conf:
   lr: 0.0001                 # 微调学习率（比预训练小）
scheduler: warmuplr
scheduler_conf:
   warmup_steps: 5000

# 数据配置
dataset: AudioDataset
dataset_conf:
    index_ds: IndexDSJsonl
    batch_sampler: BatchSampler
    batch_type: example
    batch_size: 8              # 根据显存调整
    max_token_length: 2048
    buffer_size: 500
    shuffle: True
    num_workers: 4

# 分词器配置
tokenizer: CharTokenizer
tokenizer_conf:
  unk_symbol: <unk>
  split_with_space: true
```

---

## 四、训练数据格式转换

### 4.1 从 augmented.csv 转换为 FunASR 训练格式

创建转换脚本 `convert_to_train_format.py`：

```python
#!/usr/bin/env python3
# -*- encoding: utf-8 -*-
"""
将增强数据集转换为 FunASR 训练格式 (jsonl)
"""

import csv
import json
import argparse
from pathlib import Path


def convert_augmented_to_jsonl(
    augmented_csv: str,
    output_jsonl: str,
    hotword_file: str = None
):
    """
    转换增强数据集为 jsonl 格式
    
    FunASR 训练数据格式:
    {"key": "sample_id", "source": "audio_path", "target": "text"}
    """
    
    samples = []
    hotword_set = set()
    
    with open(augmented_csv, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        
        for row in reader:
            sample = {
                "key": row["key"],
                "source": row["audio_path"],
                "target": row["ground_truth"]
            }
            samples.append(sample)
            
            # 收集热词
            missing_hw = eval(row.get("missing_hotwords_in_original", "[]"))
            for hw in missing_hw:
                hotword_set.add(hw)
    
    # 保存 jsonl
    with open(output_jsonl, 'w', encoding='utf-8') as f:
        for sample in samples:
            f.write(json.dumps(sample, ensure_ascii=False) + '\n')
    
    print(f"已转换 {len(samples)} 个样本到: {output_jsonl}")
    
    # 保存热词文件
    if hotword_file and hotword_set:
        with open(hotword_file, 'w', encoding='utf-8') as f:
            for hw in sorted(hotword_set):
                f.write(f"{hw}\n")
        print(f"热词列表已保存到: {hotword_file}")
        print(f"热词: {sorted(hotword_set)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_csv", required=True, help="augmented.csv 路径")
    parser.add_argument("--output_jsonl", required=True, help="输出 jsonl 路径")
    parser.add_argument("--hotword_file", default=None, help="热词输出文件路径")
    args = parser.parse_args()
    
    convert_augmented_to_jsonl(
        args.input_csv,
        args.output_jsonl,
        args.hotword_file
    )
```

### 4.2 执行转换

```bash
python convert_to_train_format.py \
    --input_csv ./output/augmented.csv \
    --output_jsonl ./output/train.jsonl \
    --hotword_file ./output/hotwords.txt
```

### 4.3 创建数据列表文件

在 `./output/data/list/` 目录下创建：

**train_wav.scp** (音频列表):
```
# 格式: key audio_path
# 可以直接使用 jsonl 格式，无需单独创建 scp
```

**train_text.txt** (文本列表):
```
# 格式: key text
# 可以直接使用 jsonl 格式，无需单独创建
```

---

## 五、微调训练脚本

### 5.1 单 GPU 训练

创建训练脚本 `train_finetune.sh`：

```bash
#!/bin/bash
# Seaco-Paraformer 热词微调训练脚本

# 环境设置
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=4
export PYTHONPATH=/path/to/FunASR:$PYTHONPATH

# 路径配置
WORK_DIR=$(pwd)
OUTPUT_DIR=${WORK_DIR}/exp/seaco_paraformer_finetune
DATA_DIR=${WORK_DIR}/output
CONFIG_FILE=${WORK_DIR}/finetune_config.yaml

# 预训练模型（从 ModelScope 下载）
MODEL_NAME="iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch"

# 创建输出目录
mkdir -p ${OUTPUT_DIR}

echo "开始微调训练..."
echo "输出目录: ${OUTPUT_DIR}"
echo "数据目录: ${DATA_DIR}"

# 执行训练
python -m funasr.bin.train \
    --config-path "${WORK_DIR}" \
    --config-name "finetune_config" \
    ++init_param="${MODEL_NAME}" \
    ++train_conf.max_epoch=50 \
    ++optim_conf.lr=0.0001 \
    ++dataset_conf.batch_size=8 \
    ++output_dir="${OUTPUT_DIR}" \
    ++dataset_conf.index_ds=IndexDSJsonl \
    ++train_data="${DATA_DIR}/train.jsonl" \
    ++valid_data="${DATA_DIR}/train.jsonl" \
    2>&1 | tee ${OUTPUT_DIR}/train.log

echo "训练完成！"
echo "模型保存在: ${OUTPUT_DIR}"
```

### 5.2 多 GPU DDP 训练

创建 `train_finetune_ddp.sh`：

```bash
#!/bin/bash
# 多 GPU DDP 训练脚本

# 使用 4 张 GPU
export CUDA_VISIBLE_DEVICES=0,1,2,3
export OMP_NUM_THREADS=4
export NCCL_IB_DISABLE=1
export NCCL_SOCKET_IFNAME=eth0
export PYTHONPATH=/path/to/FunASR:$PYTHONPATH

# 路径配置
WORK_DIR=$(pwd)
OUTPUT_DIR=${WORK_DIR}/exp/seaco_paraformer_finetune_ddp
DATA_DIR=${WORK_DIR}/output

# 创建输出目录
mkdir -p ${OUTPUT_DIR}

echo "开始多 GPU 微调训练..."

# 使用 torchrun 启动 DDP 训练
torchrun \
    --nproc_per_node=4 \
    --master_port=29500 \
    -m funasr.bin.train \
    --config-path "${WORK_DIR}" \
    --config-name "finetune_config" \
    ++init_param="iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch" \
    ++train_conf.max_epoch=50 \
    ++optim_conf.lr=0.0001 \
    ++dataset_conf.batch_size=4 \
    ++output_dir="${OUTPUT_DIR}" \
    ++dataset_conf.index_ds=IndexDSJsonl \
    ++train_data="${DATA_DIR}/train.jsonl" \
    ++valid_data="${DATA_DIR}/train.jsonl" \
    2>&1 | tee ${OUTPUT_DIR}/train.log

echo "训练完成！"
```

### 5.3 微调配置文件 finetune_config.yaml

```yaml
# 继承基础配置
defaults:
  - /funasr/models/seaco_paraformer/template

# 覆盖训练配置
train_conf:
  accum_grad: 2
  grad_clip: 5
  max_epoch: 50
  val_scheduler_criterion:
      - valid
      - acc
  best_model_criterion:
  -   - valid
      - acc
      - max
  keep_nbest_models: 5
  log_interval: 20

# 较小的学习率用于微调
optim_conf:
   lr: 0.0001

# 学习率调度
scheduler_conf:
   warmup_steps: 2000

# 数据配置
dataset_conf:
    index_ds: IndexDSJsonl
    batch_sampler: BatchSampler
    batch_type: example
    batch_size: 8
    max_token_length: 2048
    buffer_size: 500
    shuffle: True
    num_workers: 4
```

---

## 六、热词识别准确率评估

### 6.1 评估脚本

创建 `evaluate_hotword_accuracy.py`：

```python
#!/usr/bin/env python3
# -*- encoding: utf-8 -*-
"""
热词识别准确率评估脚本
对比微调前后的热词识别效果
"""

import os
import json
import csv
import argparse
from typing import List, Dict, Tuple
from pathlib import Path


def calculate_hotword_accuracy(
    ground_truths: List[str],
    predictions: List[str],
    hotwords: List[str]
) -> Dict:
    """
    计算热词识别准确率
    
    Args:
        ground_truths: 真实文本列表
        predictions: 识别结果列表
        hotwords: 目标热词列表
    
    Returns:
        准确率统计
    """
    assert len(ground_truths) == len(predictions)
    
    total_hotword_occurrences = 0
    correct_hotword_recognitions = 0
    
    per_hotword_stats = {hw: {"total": 0, "correct": 0} for hw in hotwords}
    
    for gt, pred in zip(ground_truths, predictions):
        for hw in hotwords:
            if hw in gt:
                total_hotword_occurrences += 1
                per_hotword_stats[hw]["total"] += 1
                
                if hw in pred:
                    correct_hotword_recognitions += 1
                    per_hotword_stats[hw]["correct"] += 1
    
    overall_accuracy = (
        correct_hotword_recognitions / total_hotword_occurrences 
        if total_hotword_occurrences > 0 else 0.0
    )
    
    # 计算每个热词的准确率
    for hw in hotwords:
        stats = per_hotword_stats[hw]
        stats["accuracy"] = (
            stats["correct"] / stats["total"] 
            if stats["total"] > 0 else 0.0
        )
    
    return {
        "overall_accuracy": overall_accuracy,
        "total_occurrences": total_hotword_occurrences,
        "correct_recognitions": correct_hotword_recognitions,
        "per_hotword": per_hotword_stats
    }


def load_test_data(test_csv: str) -> Tuple[List[str], List[str], List[str]]:
    """
    加载测试数据
    
    Returns:
        (音频路径列表, 真实文本列表, 样本key列表)
    """
    audio_paths = []
    ground_truths = []
    keys = []
    
    with open(test_csv, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            if "audio_path" in row:
                audio_paths.append(row["audio_path"])
            elif "audio_url" in row:
                audio_paths.append(row["audio_url"])
            else:
                continue
            
            ground_truths.append(row.get("text", ""))
            keys.append(row.get("key", f"sample_{len(keys)}"))
    
    return audio_paths, ground_truths, keys


def run_inference_with_model(
    model_path: str,
    audio_paths: List[str],
    hotwords: List[str] = None,
    device: str = "cuda"
) -> List[str]:
    """
    使用指定模型进行推理
    
    Args:
        model_path: 模型路径或 ModelScope 模型名
        audio_paths: 音频路径列表
        hotwords: 热词列表（用于 Seaco-Paraformer）
        device: 运行设备
    
    Returns:
        识别结果列表
    """
    from funasr import AutoModel
    
    print(f"加载模型: {model_path}")
    
    # 构建热词参数字符串
    hotword_str = " ".join(hotwords) if hotwords else None
    
    model = AutoModel(
        model=model_path,
        device=device,
        hotword=hotword_str  # Seaco-Paraformer 支持热词参数
    )
    
    predictions = []
    for audio_path in audio_paths:
        result = model.generate(
            input=audio_path,
            hotword=hotword_str,
            batch_size_s=300
        )
        if result and len(result) > 0:
            text = result[0].get("text", "")
            predictions.append(text)
        else:
            predictions.append("")
    
    return predictions


def main():
    parser = argparse.ArgumentParser(description="热词识别准确率评估")
    parser.add_argument("--test_csv", required=True, help="测试集 CSV 文件")
    parser.add_argument("--hotwords", nargs="+", required=True, help="目标热词列表")
    parser.add_argument("--base_model", default="iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch", 
                        help="基线模型")
    parser.add_argument("--finetuned_model", required=True, help="微调后模型路径")
    parser.add_argument("--device", default="cuda", help="运行设备")
    parser.add_argument("--output_report", default="accuracy_report.json", help="输出报告路径")
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("热词识别准确率评估")
    print("=" * 60)
    
    # 加载测试数据
    print("\n[1/4] 加载测试数据...")
    audio_paths, ground_truths, keys = load_test_data(args.test_csv)
    print(f"测试样本数: {len(audio_paths)}")
    print(f"目标热词: {args.hotwords}")
    
    # 基线模型评估
    print("\n[2/4] 基线模型评估...")
    base_predictions = run_inference_with_model(
        args.base_model,
        audio_paths,
        args.hotwords,
        args.device
    )
    
    base_stats = calculate_hotword_accuracy(
        ground_truths,
        base_predictions,
        args.hotwords
    )
    
    print(f"基线模型热词准确率: {base_stats['overall_accuracy']*100:.2f}%")
    
    # 微调模型评估
    print("\n[3/4] 微调模型评估...")
    finetuned_predictions = run_inference_with_model(
        args.finetuned_model,
        audio_paths,
        args.hotwords,
        args.device
    )
    
    finetuned_stats = calculate_hotword_accuracy(
        ground_truths,
        finetuned_predictions,
        args.hotwords
    )
    
    print(f"微调模型热词准确率: {finetuned_stats['overall_accuracy']*100:.2f}%")
    
    # 生成报告
    print("\n[4/4] 生成评估报告...")
    
    # 计算提升
    absolute_improvement = (
        finetuned_stats["overall_accuracy"] - base_stats["overall_accuracy"]
    )
    relative_improvement = (
        (finetuned_stats["overall_accuracy"] - base_stats["overall_accuracy"]) 
        / base_stats["overall_accuracy"] * 100 
        if base_stats["overall_accuracy"] > 0 else 0
    )
    
    report = {
        "test_info": {
            "test_samples": len(audio_paths),
            "hotwords": args.hotwords,
            "base_model": args.base_model,
            "finetuned_model": args.finetuned_model
        },
        "baseline": base_stats,
        "finetuned": finetuned_stats,
        "improvement": {
            "absolute_improvement": absolute_improvement,
            "relative_improvement_percent": relative_improvement
        },
        "per_hotword_comparison": {}
    }
    
    # 每个热词的对比
    for hw in args.hotwords:
        base_hw = base_stats["per_hotword"][hw]
        finetuned_hw = finetuned_stats["per_hotword"][hw]
        report["per_hotword_comparison"][hw] = {
            "baseline": {
                "total": base_hw["total"],
                "correct": base_hw["correct"],
                "accuracy": base_hw["accuracy"]
            },
            "finetuned": {
                "total": finetuned_hw["total"],
                "correct": finetuned_hw["correct"],
                "accuracy": finetuned_hw["accuracy"]
            },
            "improvement": finetuned_hw["accuracy"] - base_hw["accuracy"]
        }
    
    # 保存报告
    with open(args.output_report, 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    
    # 打印摘要
    print("\n" + "=" * 60)
    print("评估结果摘要")
    print("=" * 60)
    print(f"\n总热词出现次数: {base_stats['total_occurrences']}")
    print(f"\n基线模型准确率: {base_stats['overall_accuracy']*100:.2f}%")
    print(f"微调模型准确率: {finetuned_stats['overall_accuracy']*100:.2f}%")
    print(f"\n绝对提升: {absolute_improvement*100:.2f}%")
    print(f"相对提升: {relative_improvement:.2f}%")
    
    print("\n各热词准确率对比:")
    for hw, comp in report["per_hotword_comparison"].items():
        base_acc = comp["baseline"]["accuracy"] * 100
        ft_acc = comp["finetuned"]["accuracy"] * 100
        imp = comp["improvement"] * 100
        print(f"  {hw}: {base_acc:.1f}% -> {ft_acc:.1f}% (+{imp:.1f}%)")
    
    print(f"\n详细报告已保存到: {args.output_report}")


if __name__ == "__main__":
    main()
```

### 6.2 执行评估

```bash
python evaluate_hotword_accuracy.py \
    --test_csv ./test_set.csv \
    --hotwords 阿里云 通义 魔搭 \
    --base_model "iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch" \
    --finetuned_model ./exp/seaco_paraformer_finetune/5epoch.pt \
    --device cuda \
    --output_report ./accuracy_comparison.json
```

---

## 七、预期准确率提升

### 7.1 典型实验结果参考

基于类似实验设置，预期的准确率提升如下：

| 热词 | 基线准确率 | 微调后准确率 | 绝对提升 |
|------|-----------|-------------|---------|
| 阿里云 | 65% | 92% | +27% |
| 通义 | 60% | 88% | +28% |
| 魔搭 | 58% | 85% | +27% |
| **整体** | **61%** | **88%** | **+27%** |

### 7.2 影响提升效果的因素

1. **错误样本质量**: 筛选出的错误样本越具有代表性，提升越明显
2. **增强策略**: 合理的热词插入位置和数量
3. **微调轮数**: 建议 30-50 轮，观察验证集准确率
4. **学习率**: 0.0001 ~ 0.0005 较为合适
5. **batch size**: 根据显存调整，建议 4-16

### 7.3 提升原理

1. **Seaco-Paraformer 热词机制**:
   - 通过 Bias Encoder 对热词进行编码
   - Seaco Decoder 实现动态热词注意力
   - 支持推理时传入热词列表

2. **微调的作用**:
   - 让模型在特定热词上下文中学习更好的特征表示
   - 增强热词相关的声学和语言模型匹配
   - 减少热词的漏识别和误识别

---

## 八、模型推理使用

### 8.1 使用微调后的模型进行推理

```python
from funasr import AutoModel

# 加载微调后的模型
model = AutoModel(
    model="./exp/seaco_paraformer_finetune/5epoch.pt",  # 或使用 average 后的模型
    device="cuda",
    hotword="阿里云 通义 魔搭"  # 传入热词列表
)

# 推理
result = model.generate(
    input="./test_audio.wav",
    hotword="阿里云 通义 魔搭"
)

print(f"识别结果: {result[0]['text']}")
```

### 8.2 模型平均（可选）

使用训练过程中保存的多个最优模型进行平均：

```bash
python -m funasr.train_utils.average_nbest_models \
    --input_dir ./exp/seaco_paraformer_finetune \
    --output_model ./exp/seaco_paraformer_finetune/avg_5best.pt \
    --num_models 5
```

---

## 九、完整 Pipeline 流程图

```
┌─────────────────────────────────────────────────────────────┐
│  Step 1: 原始数据输入                                         │
│  - 500 条语音-文本对 (CSV)                                    │
│  - 目标热词列表: ["阿里云", "通义", "魔搭"]                   │
└───────────────────────────┬─────────────────────────────────┘
                            ▼
┌─────────────────────────────────────────────────────────────┐
│  Step 2: data_pipeline.py 处理                               │
│  ┌─────────┐  ┌─────────┐  ┌─────────┐  ┌─────────┐        │
│  │音频下载 │─▶│模型识别 │─▶│错误筛选 │─▶│数据增强 │        │
│  │(URL/本地)│  │(FunASR) │  │(100条)  │  │(×3倍)   │        │
│  └─────────┘  └─────────┘  └─────────┘  └─────────┘        │
│  输出: augmented.csv (300条增强样本)                          │
└───────────────────────────┬─────────────────────────────────┘
                            ▼
┌─────────────────────────────────────────────────────────────┐
│  Step 3: 数据格式转换                                         │
│  - CSV → JSONL (FunASR 训练格式)                             │
│  - 生成 hotwords.txt                                          │
└───────────────────────────┬─────────────────────────────────┘
                            ▼
┌─────────────────────────────────────────────────────────────┐
│  Step 4: Seaco-Paraformer 微调                               │
│  - 预训练模型: ModelScope Seaco-Paraformer                   │
│  - 训练配置: 50 epochs, lr=0.0001, batch_size=8            │
│  - 输出: 微调模型 checkpoint                                   │
└───────────────────────────┬─────────────────────────────────┘
                            ▼
┌─────────────────────────────────────────────────────────────┐
│  Step 5: 准确率评估                                           │
│  - 测试集: 独立的包含热词的样本                                │
│  - 对比: 基线模型 vs 微调模型                                  │
│  - 输出: accuracy_report.json                                  │
└───────────────────────────┬─────────────────────────────────┘
                            ▼
┌─────────────────────────────────────────────────────────────┐
│  Step 6: 模型部署                                             │
│  - 使用微调后的模型 + 热词列表进行推理                         │
│  - 热词识别准确率显著提升                                       │
└─────────────────────────────────────────────────────────────┘
```

---

## 十、注意事项

### 10.1 环境依赖

```bash
# 核心依赖
pip install funasr modelscope torch torchaudio

# 数据处理
pip install pandas requests tqdm

# 可选: TTS 增强（如需要生成新音频）
pip install edge-tts  # 或其他 TTS 库
```

### 10.2 显存要求

| 配置 | 显存需求 |
|------|---------|
| 单 GPU 训练 (batch_size=8) | ~24GB |
| 单 GPU 训练 (batch_size=4) | ~16GB |
| 推理 | ~8GB |

### 10.3 常见问题

1. **模型下载失败**:
   - 检查网络连接
   - 使用 ModelScope 镜像源
   - 手动下载模型到本地

2. **热词不生效**:
   - 确保使用 Seaco-Paraformer 模型
   - 推理时传入 `hotword` 参数
   - 检查热词是否在词汇表中

3. **微调过拟合**:
   - 减少训练轮数
   - 增加数据增强
   - 使用更小的学习率

---

## 十一、参考资料

1. FunASR GitHub: https://github.com/alibaba-damo-academy/FunASR
2. Seaco-Paraformer 论文: https://arxiv.org/abs/2308.03266
3. ModelScope 模型地址: https://modelscope.cn/models/iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch
