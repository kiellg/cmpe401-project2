# CMPE 401 Project 2 - Time-Series Classification and Forecasting

## Project Overview

This project reproduces two official Keras time-series examples and explores how a few training choices affect model performance. The two tasks are different:

- Classification: A Transformer predicts a class label from the FordA automotive sensor dataset.
- Forecasting: An LSTM uses historical weather measurements from the Jena Climate dataset to predict a future temperature value.

Both baseline examples were run in Google Colab. For the improvement task, I chose the LSTM forecasting model and tested three changes separately: increasing the number of LSTM units, reducing the learning rate, and reducing the batch size. This keeps the comparisons relatively simple: each experimental run changes one setting from the original LSTM baseline.

The notebooks use code adapted from the official Keras examples, which are linked in the [References](#references) section.

## Repository Contents

```text
cmpe401-project2/
├── README.md
├── .gitignore
├── results/
│   ├── benchmark_results.xlsx
│   └── benchmark_comparison.png
└── notebooks/
    ├── transformer_baseline.ipynb
    ├── lstm_forecasting.ipynb
    ├── lstm_exp1_units.ipynb
    ├── lstm_exp2_lr.ipynb
    └── lstm_exp3_batch.ipynb
```

| Notebook | Purpose |
| --- | --- |
| [`transformer_baseline.ipynb`](notebooks/transformer_baseline.ipynb) | Reproduce the Transformer classification baseline |
| [`lstm_forecasting.ipynb`](notebooks/lstm_forecasting.ipynb) | Reproduce the LSTM forecasting baseline |
| [`lstm_exp1_units.ipynb`](notebooks/lstm_exp1_units.ipynb) | Increase the LSTM layer from 32 to 64 units |
| [`lstm_exp2_lr.ipynb`](notebooks/lstm_exp2_lr.ipynb) | Decrease the learning rate from 0.001 to 0.0005 |
| [`lstm_exp3_batch.ipynb`](notebooks/lstm_exp3_batch.ipynb) | Decrease the batch size from 256 to 128 |

## 1. Datasets and Tasks

### FordA - Transformer Classification

FordA contains automotive sensor time-series signals used for binary classification. The Transformer processes the sequence and outputs class probabilities. Its performance is assessed using classification accuracy and cross-entropy loss.

The baseline notebook uses four Transformer blocks and four attention heads. It was trained with a maximum of 150 epochs and early stopping.

### Jena Climate - LSTM Forecasting

The Jena Climate dataset contains measurements such as temperature, pressure, humidity-related values, and wind information. In the Keras example, seven selected features are used as model inputs. The source data is sampled every 10 minutes, and the input windows are sampled hourly.

The forecasting setup uses approximately five days of historical measurements (120 sampled time steps) to predict temperature 12 hours ahead. Input features are standardized using the training data's mean and standard deviation. The LSTM outputs one continuous, standardized temperature prediction.

The LSTM baseline uses:

| Setting | Baseline value |
| --- | --- |
| LSTM units | 32 |
| Learning rate | 0.001 |
| Batch size | 256 |
| Maximum epochs | 10 |
| Optimizer | Adam |
| Loss function | Mean squared error (MSE) |
| Input shape | 120 time steps × 7 features |
| Trainable parameters | 5,153 |

## 2. Baseline Results

### Transformer Baseline

The Transformer notebook completed training and evaluation, but its accuracy was relatively low in this run.

| Metric | Recorded result |
| --- | ---: |
| Epochs completed | 39 |
| Final validation accuracy | 52.15% |
| Test accuracy | 51.59% |
| Test loss | 0.6927 |

For this binary classification task, the observed test accuracy is close to chance-level performance. The model ran successfully, but the results do not demonstrate strong classification performance in this particular run. No change to the original Transformer architecture was included in the LSTM improvement benchmark.

### LSTM Baseline

| Metric | Recorded result |
| --- | ---: |
| Epochs completed | 7 |
| Best validation MSE | 0.13914 |
| Best epoch | 2 |
| Final training MSE | 0.1037 |
| Final validation MSE | 0.1440 |

Training loss continued to decrease, while validation loss reached its minimum early. This suggests that training for additional epochs did not improve generalization in this run.

## 3. LSTM Improvement Experiments

I made three separate changes to the LSTM baseline. The other baseline settings were retained for each run, so the main change under investigation was different each time.

| Run | LSTM units | Learning rate | Batch size | Epochs completed | Best validation MSE | Best epoch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 32 | 0.001 | 256 | 7 | 0.13914 | 2 |
| Experiment 1 — More units | 64 | 0.001 | 256 | 6 | 0.15775 | 1 |
| Experiment 2 — Lower learning rate | 32 | 0.0005 | 256 | 8 | 0.11918 | 3 |
| Experiment 3 — Smaller batch | 32 | 0.001 | 128 | 6 | 0.14777 | 1 |

All MSE results above are validation results, not measurements on an independent test set. Lower MSE is better. The corresponding numerical table is also available in [`results/benchmark_results.xlsx`](results/benchmark_results.xlsx).

### Experiment 1: LSTM Units (32 -> 64)

Increasing the number of LSTM units also increased the model's trainable parameters from 5,153 to 18,497. However, the best validation MSE increased from 0.13914 to 0.15775 (about 13.4% higher, or worse). More parameters did not produce better validation performance in this run.

### Experiment 2: Learning Rate (0.001 -> 0.0005)

Reducing the learning rate produced the lowest validation MSE among the four runs: 0.11918. This is about 14.3% lower than the baseline's best validation MSE. A smaller learning rate may have allowed more stable parameter updates in this run, although the experiment does not establish that this value is best in general.

### Experiment 3: Batch Size (256 -> 128)

Reducing the batch size resulted in a best validation MSE of 0.14777, about 6.2% higher than the baseline. This change increased the number of training steps per epoch but did not improve validation performance in this run.

## 4. Benchmark and Interpretation

![Comparison of the best validation MSE across four LSTM runs](results/benchmark_comparison.png)

Experiment 2 was the best of the tested configurations based on best validation MSE. The results also show that an apparently larger or more intensive model is not automatically better.

The notebook outputs contain training/validation loss curves and single-step prediction plots. In the prediction plots, the blue line shows the input history, the red X is the true future value, and the green dot is the model's prediction. Some predictions are close to the target; others have noticeably larger errors. These examples help visualize individual forecasts, but a few plots alone are not enough to measure overall accuracy, so the benchmark uses validation MSE.

There are important limitations to this small benchmark:

- Each configuration was trained once. Different random initializations may affect the comparison.
- The main comparison is based on validation MSE, rather than a separate final test set.
- The Keras notebook saves the best validation weights via `ModelCheckpoint`. The prediction plots may use the last epoch's in-memory weights unless the best checkpoint is explicitly reloaded.
- The Transformer classification accuracy and LSTM forecasting MSE represent different tasks and should not be compared directly.

A natural extension would be to rerun each configuration with controlled random seeds, report averages and variation across runs, and evaluate the selected model on a separate held-out test set.

## 5. Reflection Questions

### Which model did you find easier to understand and why?

I found the LSTM easier to follow. In the Keras example, the architecture is straightforward: an input sequence is passed through one LSTM layer, followed by a Dense layer that produces the predicted temperature. It was also easy to connect changes in the learning rate, number of units, or batch size to the training and validation results. The Transformer uses multiple attention blocks and more components, so understanding how its model processes the sequence takes more work.

### What improvement did you try, and what did you learn from it?

I tried three modifications to the LSTM model: increasing its hidden units, reducing the learning rate, and reducing the batch size. Reducing the learning rate to 0.0005 gave the best validation MSE, 0.11918, compared with 0.13914 for the baseline. Increasing the number of units and reducing the batch size both led to higher validation errors in these runs. I learned that adding model capacity or changing training settings does not guarantee better results. Comparing experiments against a consistent baseline and checking validation performance are important before deciding whether a change helped.

## 6. How to Reproduce the Results

The notebooks were run using Google Colab with a T4 GPU runtime. Colab environments can change over time, so results may vary slightly on a different runtime or software version.

1. Open this repository on GitHub.
2. Open the desired `.ipynb` file from the [`notebooks/`](notebooks/) folder in Google Colab (or use File → Open notebook → GitHub in Colab and supply this repository URL).
3. In Colab, select Runtime → Change runtime type → T4 GPU, if available.
4. Select Runtime → Run all. The notebook downloads its dataset, preprocesses it, builds and trains the model, and displays its results.
5. For a benchmark comparison, run the LSTM baseline and each of the three experiment notebooks separately. Use the lowest `val_loss` achieved during training as the reported validation MSE.
6. The model weights are not required to reproduce the results because the notebooks contain the model-building and training code. The existing checkpoint code saves best-validation weights during a run.

Important: Because model initialization and Colab environments may vary, exact numerical reproduction is not guaranteed without tighter control of random seeds and package versions.

## 7. References and Acknowledgment

- Keras, [Timeseries classification with a Transformer model](https://keras.io/examples/timeseries/timeseries_classification_transformer/).
- Keras, [Timeseries forecasting for weather prediction](https://keras.io/examples/timeseries/timeseries_weather_forecasting/).
- CMPE 401, *Instructor-defined Project 2: Time Series Modelling with Deep Learning* (course assignment, 2026).
