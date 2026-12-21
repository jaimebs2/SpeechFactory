# SpeechFactory

SpeechFactory provides translation, voice synthesis and quality evaluation scripts for speech emotion recognition research. Source corpora, third-party model weights and the full training workflow are outside this software deposit.

## Research outputs

- **Software archive** — [all versions on Zenodo](https://doi.org/10.5281/zenodo.25481262) · [v1.0.0](https://doi.org/10.5281/zenodo.25481263) (21 December 2026).
- [Journal article](https://doi.org/10.1016/j.csl.2025.101927) — Speech emotion recognition using multimodal LLMs and quality-controlled TTS-based data augmentation for Iberian languages. *Computer Speech & Language* **99** (2026), 101927.
- [MSP-MEA Spanish](https://huggingface.co/datasets/jaimebellver/SER-MSPMEA-Spanish) ([DOI 10.57967/hf/12636](https://doi.org/10.57967/hf/12636)) — synthetic Spanish audio. Obtain the original emotion annotations separately from [MSP-Podcast](https://ecs.utdallas.edu/research/researchlabs/msp-lab/MSP-Podcast.html). Match files by their basename without the extension. The synthetic audio alone does not include the labels required for scoring.
- [Whisper-large-v3-SER](https://huggingface.co/jaimebellver/whisper-large-v3-SER/tree/main) ([DOI 10.57967/hf/12635](https://doi.org/10.57967/hf/12635)) — the combined IEMOCAP + MEA-Corpus checkpoint. It is one of the evaluators used by the pipeline.

## Reproducing the augmentation workflow

The commands below illustrate the MSP-Podcast → Spanish MEA voice configuration. They cover the augmentation stage. Reproducing the paper's main comparative scores also requires the original corpus splits, training configurations, other checkpoints and downstream training and evaluation code. This repository alone cannot regenerate all paper tables.

### 1. Environment

Run from the repository root in a CUDA environment with access to the required models.

```bash
git clone https://github.com/jaimebs2/SpeechFactory.git
cd SpeechFactory
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install tqdm jiwer scipy scikit-learn librosa inflect kanjize sudachipy phonemizer 'nemo_toolkit[asr]'
```

These are starting dependencies, not a locked environment. Check access to the translation models listed in [translation_pipeline.py](src/pipeline/translation_pipeline.py), including Gemma and Llama. Install a [Fish Speech](https://github.com/fishaudio/fish-speech) revision compatible with [1.5 weights](https://huggingface.co/fishaudio/fish-speech-1.5) under `src/generator/fish_speech/`. Check the import and Hydra configuration paths in [fishspeechwrapper.py](src/generator/fishspeechwrapper.py).

Place the Fish Speech checkpoint files, including `firefly-gan-vq-fsq-8x1024-21hz-generator.pth`, in `models_weights/fish-speech-1.5/`. For combined SER evaluation use `models_weights/whisper-ser-iemocap_meacorpus/whisper-ser-iemocap_meacorpus.ckpt`. The full evaluation loop also references separate IEMOCAP and MEA-Corpus checkpoints. Supply those or restrict `ser_paths` to the available checkpoint and report that subset.

### 2. Source data

Obtain authorized copies of MSP-Podcast and MEA-Corpus. Set the following in `config/config.ini`:

```ini
[DATA]
CSV_PATH = /absolute/path/to/csvs
FILES_PATH = /absolute/path/to/audio
```

Prepare `msppodcast.csv` and `meacorpus.csv` with columns `audio_path,emotion,transcription,fold,split`. Use matching emotion labels and numeric folds. For the example use fold 1 and split `train`. The [data loader](src/data/data_module.py) expands `msppodcast/example.wav` to `msppodcast/Audio/example.wav` under FILES_PATH. Check that the resulting paths exist.

### 3. Translate English transcripts into Spanish

For a fresh run, initialize the translation history once. Preserve existing rows on resumed runs. Adjust the hard-coded MSP-Podcast resume path in the translation script to match FILES_PATH.

```bash
mkdir -p out/evaluation/translations
history_csv=out/evaluation/translations/msppodcast_es.csv
if [ ! -e "$history_csv" ]; then printf 'audio_path,translation\n' > "$history_csv"; fi
python -m src.pipeline.translation_pipeline \
  --source_database msppodcast --source_language en \
  --target_database meacorpus --target_language es \
  --fold 1 --split train --device cuda:0
```

Check `out/evaluation/translations/msppodcast_meacorpus_es.csv` for nonempty `translation` values and exact matches between `audio_path` and the resolved MSP-Podcast paths.

### 4. Synthesize and evaluate

In the TTS script, **source** identifies the voice reference and **target** identifies the items being augmented. Start with one item.

```bash
python -m src.pipeline.tts_pipeline \
  --source_database meacorpus --source_language es \
  --target_database msppodcast --target_language en \
  --fold 1 --split train --device cuda:0 --limit 1 \
  --wer_threshold 0.3 --cosine_similarity_threshold 0.7
```

These thresholds are CLI defaults. Inspect accepted WAV files in `out/generation/tts/msppodcast_fishspeech/es_meacorpus/` and evaluation outputs in `out/evaluation/tts/msppodcast_fishspeech/es_meacorpus/`. Remove `--limit 1` for a full run. Record model revisions, splits, thresholds and sampling settings. Stochastic synthesis can change the accepted samples.

## Citation

```bibtex
@article{bellver2026speech,
  author = {Bellver-Soler, Jaime and Guragain, Anmol and Ramos-Varela, Samuel and Córdoba, Ricardo and D'Haro, Luis Fernando},
  title = {Speech emotion recognition using multimodal {LLMs} and quality-controlled {TTS}-based data augmentation for {Iberian} languages},
  journal = {Computer Speech \& Language},
  volume = {99},
  pages = {101927},
  year = {2026},
  doi = {10.1016/j.csl.2025.101927}
}
```

## License

The project's original software is available under the [MIT License](LICENSE). Earlier grants under CC BY 4.0 remain in effect. External software, datasets, recordings and model weights retain their own terms. For example, Fish Speech 1.5 weights are marked CC BY-NC-SA 4.0 and Parselmouth uses the GPL. Review the applicable licenses before bundling dependencies or redistributing outputs. MEA-Corpus includes material sourced from YouTube.

## Acknowledgements

Supported by:

* **European Commission** – ASTOUND3 (101071191, Horizon Europe)
* **MCIN/AEI/ERDF** – Project BEWORD (PID2021-126061OB-C43)
* **INNOVATRAD-CM** – Comunidad de Madrid (PHS-2024/PH-HUM-52)

---

**Authors:** Jaime Bellver-Soler, Anmol Guragain, Samuel Ramos-Varela, Ricardo Córdoba, Luis Fernando D’Haro
*Speech Technology and Machine Learning Group, Universidad Politécnica de Madrid*

Questions: open an issue or contact jaime.bellver@upm.es.
