#!/usr/bin/env python3
# -*- encoding: utf-8 -*-
"""
FunASR 热词微调数据清洗和增强 Pipeline

功能：
1. 从 CSV 文件读取语音-文本对
2. 自动下载音频（支持 URL 和本地路径）
3. 使用 FunASR 基线模型识别音频
4. 筛选热词识别错误的样本
5. 对错误样本进行数据增强
6. 生成增强数据集 augmented.csv
"""

import os
import re
import csv
import random
import argparse
import logging
import tempfile
import requests
import json
from typing import List, Dict, Tuple, Optional
from pathlib import Path
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class HotwordDataPipeline:
    """热词微调数据清洗和增强 Pipeline"""

    def __init__(
        self,
        input_csv: str,
        hotwords: List[str],
        output_dir: str = "./output",
        model_name: str = "paraformer-zh",
        device: str = "cuda"
    ):
        """
        初始化 Pipeline

        Args:
            input_csv: 输入 CSV 文件路径，包含 audio_path 或 audio_url 和 text 列
            hotwords: 目标热词列表，如 ["阿里云", "通义", "魔搭"]
            output_dir: 输出目录
            model_name: FunASR 模型名称
            device: 运行设备 (cuda/cpu)
        """
        self.input_csv = input_csv
        self.hotwords = hotwords
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.audio_dir = self.output_dir / "audios"
        self.audio_dir.mkdir(parents=True, exist_ok=True)
        
        self.model_name = model_name
        self.device = device
        self.model = None
        
        logger.info(f"初始化 Pipeline:")
        logger.info(f"  输入CSV: {input_csv}")
        logger.info(f"  热词列表: {hotwords}")
        logger.info(f"  输出目录: {output_dir}")
        logger.info(f"  模型: {model_name}")
        logger.info(f"  设备: {device}")

    def load_model(self):
        """加载 FunASR 模型"""
        if self.model is not None:
            return self.model
        
        logger.info(f"正在加载 FunASR 模型: {self.model_name}")
        try:
            from funasr import AutoModel
            self.model = AutoModel(
                model=self.model_name,
                device=self.device
            )
            logger.info("模型加载成功")
        except ImportError as e:
            logger.error(f"导入 FunASR 失败: {e}")
            logger.error("请确保已安装 FunASR: pip install funasr modelscope")
            raise
        except Exception as e:
            logger.error(f"模型加载失败: {e}")
            raise
        
        return self.model

    def read_input_csv(self) -> List[Dict]:
        """
        读取输入 CSV 文件
        
        CSV 格式应包含：
        - audio_path 或 audio_url: 音频路径或 URL
        - text: 真实文本 (Ground Truth)
        - key: 可选，样本唯一标识
        
        Returns:
            样本列表，每个元素为字典
        """
        samples = []
        
        if not os.path.exists(self.input_csv):
            raise FileNotFoundError(f"输入 CSV 文件不存在: {self.input_csv}")
        
        with open(self.input_csv, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            
            for i, row in enumerate(reader):
                sample = {
                    "key": row.get("key", f"sample_{i:04d}"),
                    "original_index": i,
                }
                
                if "audio_url" in row:
                    sample["audio_url"] = row["audio_url"].strip()
                    sample["audio_type"] = "url"
                elif "audio_path" in row:
                    sample["audio_path"] = row["audio_path"].strip()
                    sample["audio_type"] = "local"
                else:
                    logger.warning(f"跳过第 {i} 行：缺少 audio_url 或 audio_path 列")
                    continue
                
                if "text" in row:
                    sample["ground_truth"] = row["text"].strip()
                else:
                    logger.warning(f"跳过第 {i} 行：缺少 text 列")
                    continue
                
                samples.append(sample)
        
        logger.info(f"成功读取 {len(samples)} 个样本")
        return samples

    def download_audio(self, url: str, save_path: str) -> bool:
        """
        从 URL 下载音频文件
        
        Args:
            url: 音频 URL
            save_path: 保存路径
            
        Returns:
            是否下载成功
        """
        try:
            response = requests.get(url, stream=True, timeout=30)
            response.raise_for_status()
            
            with open(save_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
            
            return True
        except Exception as e:
            logger.error(f"下载音频失败 {url}: {e}")
            return False

    def prepare_audio(self, sample: Dict) -> Optional[str]:
        """
        准备音频文件（下载或直接使用本地文件）
        
        Args:
            sample: 样本字典
            
        Returns:
            音频文件路径，失败返回 None
        """
        key = sample["key"]
        
        if sample["audio_type"] == "url":
            audio_url = sample["audio_url"]
            ext = os.path.splitext(audio_url.split('?')[0])[1] or '.wav'
            save_path = str(self.audio_dir / f"{key}{ext}")
            
            if os.path.exists(save_path):
                logger.debug(f"音频已存在，跳过下载: {save_path}")
                return save_path
            
            if self.download_audio(audio_url, save_path):
                return save_path
            else:
                return None
        else:
            audio_path = sample["audio_path"]
            if os.path.exists(audio_path):
                return audio_path
            else:
                logger.warning(f"本地音频文件不存在: {audio_path}")
                return None

    def recognize_audio(self, audio_path: str) -> str:
        """
        使用 FunASR 模型识别音频
        
        Args:
            audio_path: 音频文件路径
            
        Returns:
            识别文本
        """
        model = self.load_model()
        
        try:
            result = model.generate(
                input=audio_path,
                batch_size_s=300
            )
            
            if result and len(result) > 0:
                text = result[0].get("text", "")
                return text
            return ""
        except Exception as e:
            logger.error(f"音频识别失败 {audio_path}: {e}")
            return ""

    def check_hotword_errors(
        self,
        ground_truth: str,
        recognition_result: str,
        hotwords: List[str]
    ) -> Tuple[bool, List[str], List[str]]:
        """
        检查热词识别错误
        
        热词错误定义：热词出现在 GT 中但未出现在识别结果中
        
        Args:
            ground_truth: 真实文本
            recognition_result: 识别结果
            hotwords: 热词列表
            
        Returns:
            (是否有错误, 缺失的热词列表, GT 中包含的热词列表)
        """
        hotwords_in_gt = []
        hotwords_missing = []
        
        for hw in hotwords:
            if hw in ground_truth:
                hotwords_in_gt.append(hw)
                if hw not in recognition_result:
                    hotwords_missing.append(hw)
        
        has_error = len(hotwords_missing) > 0
        return has_error, hotwords_missing, hotwords_in_gt

    def process_samples(self, samples: List[Dict]) -> List[Dict]:
        """
        处理所有样本：下载音频、识别、检查热词错误
        
        Args:
            samples: 样本列表
            
        Returns:
            处理后的样本列表，包含识别结果和错误信息
        """
        processed_samples = []
        
        logger.info("开始处理样本...")
        for sample in tqdm(samples, desc="处理样本"):
            audio_path = self.prepare_audio(sample)
            
            if audio_path is None:
                sample["status"] = "failed"
                sample["error_reason"] = "音频准备失败"
                processed_samples.append(sample)
                continue
            
            recognition_result = self.recognize_audio(audio_path)
            
            sample["audio_path"] = audio_path
            sample["recognition_result"] = recognition_result
            sample["status"] = "success"
            
            has_error, missing_hotwords, gt_hotwords = self.check_hotword_errors(
                sample["ground_truth"],
                recognition_result,
                self.hotwords
            )
            
            sample["has_hotword_error"] = has_error
            sample["missing_hotwords"] = missing_hotwords
            sample["hotwords_in_gt"] = gt_hotwords
            
            processed_samples.append(sample)
        
        success_count = sum(1 for s in processed_samples if s["status"] == "success")
        error_count = sum(1 for s in processed_samples if s.get("has_hotword_error", False))
        
        logger.info(f"处理完成: 成功 {success_count}/{len(processed_samples)}")
        logger.info(f"热词错误样本数: {error_count}")
        
        return processed_samples

    def filter_error_samples(
        self,
        samples: List[Dict],
        max_samples: int = 100
    ) -> List[Dict]:
        """
        筛选热词识别错误的样本
        
        Args:
            samples: 处理后的样本列表
            max_samples: 最大筛选数量
            
        Returns:
            筛选后的错误样本列表
        """
        error_samples = [
            s for s in samples 
            if s.get("status") == "success" and s.get("has_hotword_error", False)
        ]
        
        error_samples.sort(
            key=lambda x: len(x.get("missing_hotwords", [])),
            reverse=True
        )
        
        selected = error_samples[:max_samples]
        
        logger.info(f"筛选出 {len(selected)} 个热词错误样本")
        return selected

    def text_augmentation(
        self,
        text: str,
        hotwords: List[str],
        num_augments: int = 2
    ) -> List[Dict]:
        """
        对文本进行增强
        
        增强策略：
        1. 随机插入热词到文本中
        2. 复制原文本（保留原始样本）
        
        Args:
            text: 原始文本
            hotwords: 热词列表
            num_augments: 增强数量（不包括原始复制）
            
        Returns:
            增强后的文本列表，每个元素包含 text 和 aug_type
        """
        augmented = []
        
        augmented.append({
            "text": text,
            "aug_type": "original",
            "description": "原始文本复制"
        })
        
        for i in range(num_augments):
            if not hotwords:
                continue
            
            hw = random.choice(hotwords)
            
            chars = list(text)
            insert_pos = random.randint(0, len(chars))
            chars.insert(insert_pos, hw)
            new_text = "".join(chars)
            
            augmented.append({
                "text": new_text,
                "aug_type": "insert_hotword",
                "description": f"插入热词 '{hw}' 到位置 {insert_pos}",
                "inserted_hotword": hw,
                "insert_position": insert_pos
            })
        
        return augmented

    def generate_augmented_dataset(
        self,
        error_samples: List[Dict],
        num_augments: int = 2
    ) -> List[Dict]:
        """
        生成增强数据集
        
        对于每个错误样本：
        1. 复制原样本（保留原始错误样本用于训练）
        2. 生成文本增强样本
        
        Args:
            error_samples: 错误样本列表
            num_augments: 每个样本的增强数量
            
        Returns:
            增强后的数据集
        """
        augmented_dataset = []
        
        logger.info("开始生成增强数据集...")
        
        for sample in error_samples:
            gt_text = sample["ground_truth"]
            missing_hw = sample.get("missing_hotwords", [])
            gt_hw = sample.get("hotwords_in_gt", [])
            
            augmented_texts = self.text_augmentation(
                gt_text,
                hotwords=missing_hw + gt_hw,
                num_augments=num_augments
            )
            
            for j, aug in enumerate(augmented_texts):
                aug_sample = {
                    "key": f"{sample['key']}_aug_{j}",
                    "original_key": sample["key"],
                    "audio_path": sample["audio_path"],
                    "ground_truth": aug["text"],
                    "augmentation_type": aug["aug_type"],
                    "augmentation_description": aug.get("description", ""),
                    "missing_hotwords_in_original": missing_hw,
                    "original_ground_truth": gt_text,
                    "original_recognition": sample.get("recognition_result", "")
                }
                
                if "inserted_hotword" in aug:
                    aug_sample["inserted_hotword"] = aug["inserted_hotword"]
                    aug_sample["insert_position"] = aug["insert_position"]
                
                augmented_dataset.append(aug_sample)
        
        logger.info(f"生成了 {len(augmented_dataset)} 个增强样本")
        return augmented_dataset

    def save_augmented_csv(
        self,
        augmented_dataset: List[Dict],
        output_path: str = None
    ) -> str:
        """
        保存增强数据集为 CSV 文件
        
        Args:
            augmented_dataset: 增强数据集
            output_path: 输出路径，默认为 output_dir/augmented.csv
            
        Returns:
            输出文件路径
        """
        if output_path is None:
            output_path = str(self.output_dir / "augmented.csv")
        
        if not augmented_dataset:
            logger.warning("增强数据集为空，不保存 CSV")
            return output_path
        
        fieldnames = list(augmented_dataset[0].keys())
        
        with open(output_path, 'w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(augmented_dataset)
        
        logger.info(f"增强数据集已保存到: {output_path}")
        return output_path

    def save_processed_samples(
        self,
        samples: List[Dict],
        output_path: str = None
    ) -> str:
        """
        保存处理后的所有样本信息
        
        Args:
            samples: 处理后的样本列表
            output_path: 输出路径
            
        Returns:
            输出文件路径
        """
        if output_path is None:
            output_path = str(self.output_dir / "processed_samples.csv")
        
        if not samples:
            return output_path
        
        fieldnames = list(samples[0].keys())
        
        with open(output_path, 'w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(samples)
        
        logger.info(f"处理后的样本信息已保存到: {output_path}")
        return output_path

    def generate_stats(self, samples: List[Dict]) -> Dict:
        """
        生成统计信息
        
        Args:
            samples: 处理后的样本列表
            
        Returns:
            统计信息字典
        """
        total = len(samples)
        success = sum(1 for s in samples if s.get("status") == "success")
        failed = total - success
        
        hotword_errors = sum(1 for s in samples if s.get("has_hotword_error", False))
        no_hotword_in_gt = sum(
            1 for s in samples 
            if s.get("status") == "success" and len(s.get("hotwords_in_gt", [])) == 0
        )
        
        hotword_stats = {}
        for hw in self.hotwords:
            in_gt = sum(1 for s in samples if hw in s.get("ground_truth", ""))
            missing = sum(
                1 for s in samples 
                if s.get("status") == "success" 
                and hw in s.get("ground_truth", "")
                and hw not in s.get("recognition_result", "")
            )
            hotword_stats[hw] = {
                "appear_in_gt": in_gt,
                "missing_in_recognition": missing,
                "error_rate": missing / in_gt if in_gt > 0 else 0.0
            }
        
        stats = {
            "total_samples": total,
            "success_samples": success,
            "failed_samples": failed,
            "hotword_error_samples": hotword_errors,
            "no_hotword_in_gt_samples": no_hotword_in_gt,
            "hotword_details": hotword_stats
        }
        
        stats_path = self.output_dir / "statistics.json"
        with open(stats_path, 'w', encoding='utf-8') as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)
        
        logger.info(f"统计信息已保存到: {stats_path}")
        return stats

    def run(
        self,
        max_error_samples: int = 100,
        num_augments: int = 2
    ) -> Dict:
        """
        运行完整的 Pipeline
        
        Args:
            max_error_samples: 最大筛选的错误样本数
            num_augments: 每个样本的增强数量
            
        Returns:
            包含所有结果的字典
        """
        logger.info("=" * 60)
        logger.info("开始运行 FunASR 热词微调数据清洗和增强 Pipeline")
        logger.info("=" * 60)
        
        samples = self.read_input_csv()
        
        processed_samples = self.process_samples(samples)
        
        stats = self.generate_stats(processed_samples)
        
        error_samples = self.filter_error_samples(
            processed_samples,
            max_samples=max_error_samples
        )
        
        augmented_dataset = self.generate_augmented_dataset(
            error_samples,
            num_augments=num_augments
        )
        
        self.save_processed_samples(processed_samples)
        augmented_csv = self.save_augmented_csv(augmented_dataset)
        
        logger.info("=" * 60)
        logger.info("Pipeline 运行完成！")
        logger.info("=" * 60)
        logger.info(f"统计信息:")
        logger.info(f"  总样本数: {stats['total_samples']}")
        logger.info(f"  成功处理: {stats['success_samples']}")
        logger.info(f"  热词错误: {stats['hotword_error_samples']}")
        logger.info(f"  增强样本数: {len(augmented_dataset)}")
        logger.info("")
        logger.info(f"各热词错误率:")
        for hw, hw_stats in stats["hotword_details"].items():
            logger.info(f"  {hw}: {hw_stats['missing_in_recognition']}/{hw_stats['appear_in_gt']} "
                       f"({hw_stats['error_rate']*100:.1f}%)")
        
        return {
            "processed_samples": processed_samples,
            "error_samples": error_samples,
            "augmented_dataset": augmented_dataset,
            "statistics": stats,
            "augmented_csv": augmented_csv
        }


def main():
    parser = argparse.ArgumentParser(
        description="FunASR 热词微调数据清洗和增强 Pipeline"
    )
    parser.add_argument(
        "--input_csv",
        type=str,
        required=True,
        help="输入 CSV 文件路径，包含 audio_url/audio_path 和 text 列"
    )
    parser.add_argument(
        "--hotwords",
        type=str,
        nargs="+",
        required=True,
        help="目标热词列表，如 --hotwords 阿里云 通义 魔搭"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./output",
        help="输出目录 (默认: ./output)"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="paraformer-zh",
        help="FunASR 模型名称 (默认: paraformer-zh)"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=["cuda", "cpu"],
        help="运行设备 (默认: cuda)"
    )
    parser.add_argument(
        "--max_error_samples",
        type=int,
        default=100,
        help="最大筛选的错误样本数 (默认: 100)"
    )
    parser.add_argument(
        "--num_augments",
        type=int,
        default=2,
        help="每个样本的增强数量 (默认: 2)"
    )
    
    args = parser.parse_args()
    
    pipeline = HotwordDataPipeline(
        input_csv=args.input_csv,
        hotwords=args.hotwords,
        output_dir=args.output_dir,
        model_name=args.model,
        device=args.device
    )
    
    pipeline.run(
        max_error_samples=args.max_error_samples,
        num_augments=args.num_augments
    )


if __name__ == "__main__":
    main()
