# Whisper ASR Fine-Tuning Project

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red?logo=pytorch)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Transformers-yellow?logo=huggingface)
![Whisper](https://img.shields.io/badge/OpenAI-Whisper-412991)

Automatic Speech Recognition (ASR) system fine-tuned on OpenAI's Whisper models for accurate transcription with timestamp capabilities.

## ✨ Features

- **Multiple Model Sizes**: Experiments with tiny, base, small, medium, and large Whisper variants
- **Timestamp Extraction**: Segment-level timestamp generation for audio content
- **Efficient Fine-tuning**: Optimized training with limited computational resources
- **Music Detection**: Special handling for music segments in audio
- **Multi-format Output**: Structured transcription data with time boundaries

## 🛠️ Model Specifications

### Whisper Model Variants

| Size | Parameters | Multilingual | VRAM Required | Relative Speed |
|------|------------|--------------|---------------|----------------|
| tiny | 39 M | ✓ | ~1 GB | ~32x |
| base | 74 M | ✓ | ~1 GB | ~16x |
| small | 244 M | ✓ | ~2 GB | ~6x |
| medium | 769 M | ✓ | ~5 GB | ~2x |
| large | 1550 M | ✓ | ~10 GB | 1x |

## 📊 Experiments & Results

### Experiment Timeline

**Experiment 1**: Attempted to load Whisper-large (10GB VRAM required) - Failed due to resource constraints

**Experiment 2**: Loaded Whisper-medium but insufficient memory for fine-tuning

**Experiment 3**: Successful fine-tuning of Whisper-base (4000 steps)
- Initial WER: 40.6%
- Issue: Dataset preprocessing problems

**Experiment 4**: Whisper-base with improved preprocessing (1500 steps)
- WER: 18.3%
- Training time: 7 hours

**Experiment 5**: Whisper-small with checkpoint training (1500 steps)
- **Best Result: 13.1 WER**
- Training time: 36 hours
- Validation Loss: 0.254614

## 🗃️ Dataset

- **Source**: Common Voice dataset (Version 3)
- **Size**: Approximately 80GB (full version)
- **Preprocessing**: Custom preprocessing pipeline developed
- **Challenges**: Resource limitations required selective loading

## Hugging Face

[![Model on Hugging Face](https://img.shields.io/badge/🤗-Model_on_Hugging_Face-orange)]((https://huggingface.co/Subcold))

## ⚙️ Training Configuration

```python
training_args = Seq2SeqTrainingArguments(
    output_dir="../whisper-base-1000-steps-en",
    per_device_train_batch_size=16,
    gradient_accumulation_steps=1,
    learning_rate=1e-5,
    warmup_steps=500,
    max_steps=4000,
    gradient_checkpointing=True,
    fp16=True,
    evaluation_strategy="steps",
    per_device_eval_batch_size=16,
    predict_with_generate=True,
    generation_max_length=225,
    save_steps=1000,
    eval_steps=1000,
    logging_steps=25,
    report_to=["tensorboard"],
    load_best_model_at_end=True,
    metric_for_best_model="wer",
    greater_is_better=False,
    push_to_hub=True,
)
