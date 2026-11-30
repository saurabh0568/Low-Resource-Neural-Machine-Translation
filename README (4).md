# Low-Resource Neural Machine Translation using NLLB-200

Fine-tuning a multilingual sequence-to-sequence Transformer for English-to-Assamese translation using the WMT 2026 low-resource Indic machine translation parallel corpus.

## Project Overview

This project explores neural machine translation for a low-resource Indic language. It uses the pretrained **NLLB-200 distilled 600M** model and fine-tunes it on English–Assamese parallel sentence pairs.

- **Task:** Neural Machine Translation (NMT)
- **Default translation direction:** English → Assamese
- **Source language code:** `eng_Latn`
- **Target language code:** `asm_Beng`
- **Pretrained model:** `facebook/nllb-200-distilled-600M`
- **Dataset:** WMT 2026 Low-Resource Indic Machine Translation training data
- **Environment:** Google Colab
- **Recommended hardware:** GPU (such as a Colab T4)

## Objectives

- Prepare and clean a low-resource parallel translation corpus.
- Fine-tune a pretrained multilingual encoder–decoder Transformer.
- Generate Assamese translations from English input.
- Evaluate the model against its original zero-shot version.
- Compare translation quality using automatic evaluation metrics.

## Model

The project uses [`facebook/nllb-200-distilled-600M`](https://huggingface.co/facebook/nllb-200-distilled-600M), a distilled multilingual sequence-to-sequence model from the NLLB family.

The pretrained model provides multilingual translation capabilities. Fine-tuning adapts it to the selected English–Assamese parallel corpus.

## Dataset

The notebook downloads the WMT 2026 training-data folder from the Google Drive folder linked in the notebook.

**Dataset folder:**  
https://drive.google.com/drive/folders/1TsaINvXwb5GbiEbEkj2OgcK-1wfrWESG

The notebook includes steps to extract ZIP archives, inspect downloaded files, and configure the parallel corpus. The training loader supports either:

1. A CSV/TSV file containing aligned source and target columns.
2. Two aligned text files, with one sentence per line in each file.

Each source sentence must correspond to the target sentence at the same row or line. Do not shuffle the two language files independently.

> Dataset filenames and folder structure may change. Inspect the downloaded files and update the paths and column names in the notebook configuration before training.

## Workflow

1. **Environment setup** – Check GPU availability and install the required Python packages.
2. **Dataset download** – Download the WMT 2026 training-data folder.
3. **Data inspection** – Extract archives and inspect the available files.
4. **Corpus configuration** – Select the English and Assamese data files or columns.
5. **Data preparation** – Normalize Unicode text, remove empty pairs and duplicates, and filter unusually long examples.
6. **Train/validation split** – Split the parallel corpus into training and validation sets.
7. **Model loading** – Load the NLLB-200 tokenizer and pretrained model.
8. **Tokenization** – Tokenize source sentences and target translations.
9. **Fine-tuning** – Train using Hugging Face `Seq2SeqTrainer`.
10. **Evaluation** – Generate translations and calculate automatic evaluation metrics.
11. **Inference** – Translate a custom English sentence into Assamese.
12. **Model saving** – Save the fine-tuned model and tokenizer.

## Training Configuration

The notebook's default configuration includes:

| Parameter | Default value |
|---|---:|
| Maximum training samples | 20,000 |
| Maximum validation samples | 2,000 |
| Maximum source length | 128 tokens |
| Maximum target length | 128 tokens |
| Learning rate | 2e-5 |
| Training batch size per device | 2 |
| Evaluation batch size per device | 2 |
| Gradient accumulation steps | 8 |
| Epochs | 1 |
| Weight decay | 0.01 |
| Beam size for evaluation | 4 |

These are notebook defaults, not reported experimental results. Adjust the sample limits, sequence lengths, batch sizes, and number of epochs according to the available dataset and GPU memory.

## Evaluation

The notebook evaluates generated translations against reference Assamese translations. It includes:

- **BLEU (SacreBLEU):** Measures n-gram overlap between generated and reference translations.
- **chrF:** Measures character n-gram similarity.
- **chrF++:** Character-based metric that also incorporates word n-grams.
- **TER:** Estimates the number of edits needed to transform a hypothesis into a reference; lower is better.
- **BERTScore:** Uses contextual embeddings to estimate semantic similarity through precision, recall, and F1.

The notebook also compares the original **zero-shot NLLB-200** model with the **fine-tuned model** on the same evaluation examples. A paired bootstrap procedure with 200 resamples estimates 95% confidence intervals for metric differences.

No metric scores are included here because they depend on running the notebook with the selected dataset and configuration. Automatic metrics are useful for comparison, but they do not fully capture translation quality; native-speaker evaluation is also valuable.

## Requirements

The notebook installs the main dependencies:

- PyTorch
- Transformers
- Hugging Face Datasets
- Accelerate
- SentencePiece
- SacreBLEU
- scikit-learn
- pandas
- PyArrow
- gdown
- BERTScore

## How to Run

1. Open `Low_Resource_Neural_Machine_Translation_NLLB-200.ipynb` in [Google Colab](https://colab.research.google.com/).
2. Select **Runtime → Change runtime type → T4 GPU** (or another available GPU).
3. Run the notebook cells in order.
4. Allow the dependency installation and dataset download to finish.
5. Inspect the downloaded dataset files.
6. In the configuration section, set the correct dataset path and source/target column names, or set the two aligned text-file paths.
7. Confirm that the language codes are `eng_Latn` and `asm_Beng` for English → Assamese.
8. Run the preprocessing, tokenization, and fine-tuning cells.
9. Review the evaluation metrics and sample translations.
10. Run the inference cell with an English sentence of your choice.

If the automatic Google Drive download fails, download the dataset folder manually from the link above and upload the relevant files to `/content/wmt26_data` in Colab.

## Output Files

After the relevant notebook cells run, the following outputs are created in the Colab runtime:

| Output | Description |
|---|---|
| `/content/fine_tuned_nllb_wmt26/` | Saved fine-tuned model and tokenizer |
| `/content/fine_tuned_nllb_wmt26.zip` | ZIP archive of the saved model directory |
| `/content/baseline_vs_finetuned.csv` | Comparison of zero-shot and fine-tuned evaluation metrics |

The Colab runtime is temporary. Download the model ZIP and CSV if you want to keep them after the session ends.

## Repository Structure

```text
.
├── Low_Resource_Neural_Machine_Translation_NLLB-200.ipynb
└── README.md
```

Dataset files and trained model outputs are generated or downloaded during notebook execution and are not assumed to be included in this repository.

## Notes and Limitations

- A GPU is recommended; training on CPU may be very slow.
- The dataset must contain correctly aligned English–Assamese sentence pairs.
- The notebook's default sample limits and one-epoch training setup are starting settings, not guaranteed optimal hyperparameters.
- Results depend on dataset quality, corpus size, preprocessing, and training configuration.
- BLEU, chrF, TER, and BERTScore provide complementary automatic measurements; none alone guarantees fluent or accurate translation.

## References

- NLLB-200 distilled 600M: https://huggingface.co/facebook/nllb-200-distilled-600M
- Hugging Face Transformers: https://huggingface.co/docs/transformers/
- SacreBLEU: https://github.com/mjpost/sacrebleu
- WMT 2026 dataset folder: https://drive.google.com/drive/folders/1TsaINvXwb5GbiEbEkj2OgcK-1wfrWESG
