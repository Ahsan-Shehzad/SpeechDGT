# SpeechDGT

## Abstract
Detecting cognitive impairment from spontaneous speech is a promising yet challenging problem, as clinically relevant cues unfold over time through coordinated linguistic and acoustic behavior. Prior approaches largely rely on static feature aggregation or sequential models, which overlook the temporal evolution of multimodal feature interactions that characterize cognitive struggle. We propose SpeechDGT, a Dynamic Speech Graph Transformer that models spontaneous speech as a sequence of learned cognitive moments with explicit interaction-aware temporal structure. SpeechDGT first encodes localized acoustic--linguistic interactions within short speech windows using feature-level graph attention, then aggregates these representations into latent cognitive moments that provide adaptive temporal abstraction. To capture process-level dynamics, we introduce a moment-aware Transformer that conditions temporal self-attention on interpretable transition attributes between consecutive moments, enabling explicit reasoning over how speech patterns change over time. We evaluate SpeechDGT on multiple DementiaBank Cookie Theft corpora under participant-disjoint protocols and compare against a broad set of generalized and specialized baselines. Across datasets, SpeechDGT consistently yields stronger and more balanced performance and demonstrates robust zero-shot generalization to a held-out cohort. In addition, post-hoc analyses provide temporally grounded, process-level explanations that align qualitatively with known neurolinguistic patterns of reduced fluency and altered prosody in cognitive impairment. Overall, this work reframes speech-based cognitive assessment as a dynamic multimodal process modeling problem and highlights the value of explicitly modeling temporal interaction dynamics in spontaneous speech.

## Datasets
This project uses DementiaBank Cookie Theft corpora.

1. **Pitt Corpus**: probable/possible AD vs controls  
Link: https://talkbank.org/dementia/access/English/Pitt.html
2. **Delaware Corpus**: MCI due to possible AD vs neurotypical controls  
Link: https://talkbank.org/dementia/access/English/Protocol/Delaware.html
3. **WLS Corpus**: used as held-out zero-shot cohort  
Link: https://talkbank.org/dementia/access/English/WLS.html

Access is controlled by TalkBank/DementiaBank. Please follow their data-use policies and obtain access before running experiments.

## Requirements

### Tools
- Python 3.11
- FFmpeg
- NVIDIA GPU with CUDA (recommended)

### Libraries
```bash
pip install torch==2.2.2 torchaudio==2.2.2
pip install pyannote.audio==3.1.1 faster-whisper==1.0.3
pip install opensmile==2.5.0 spacy==3.7.4
pip install numpy==1.26.4 scipy==1.12.0 pandas==2.2.2 scikit-learn==1.5.1
pip install pyyaml==6.0.2 tqdm==4.66.5 tensorboard==2.16.2
python -m spacy download en_core_web_trf
```

Set Hugging Face token for diarization:
```bash
set HUGGINGFACE_TOKEN=<your_token>
```

## How To Run
Prepare `data/manifest.csv` with at least `audio_path`, and preferably `sample_id,participant_id,dataset,label`.

Run full pipeline:
```bash
python training.py --config config.yaml --stage all --run_name speechdgt --manifest data/manifest.csv --dataset_filter Pitt,Delaware
```

Run training only (after preprocessing and features are ready):
```bash
python training.py --config config.yaml --stage train --run_name speechdgt --dataset_filter Pitt,Delaware
```

Run inference:
```bash
python inference.py --config config.yaml --checkpoint checkpoints/speechdgt/fold_1/best.pt --audio_path data/example.wav --output_json results/inference/example.json
```

## Citation
If this repository is useful in your research, please cite the SpeechDGT paper.

```bibtex
@article{speechdgt2026,
  title   = {SpeechDGT: Dynamic Speech Graph Transformer for Cognitive Impairment Detection},
  author  = {Abid et al.},
  journal = {arXiv},
  year    = {2026}
}
```
