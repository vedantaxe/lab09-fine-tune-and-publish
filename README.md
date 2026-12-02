

\# Lakeshore Ticket Sorter: fine-tuning against a baseline



\*\*Course:\*\* AIGC 5005  

\*\*Assignment:\*\* Lab 09 – Fine-Tune and Publish  

\*\*Author:\*\* Vedant Sharma



\*\*Model:\*\* https://huggingface.co/vedantaxe/lakeshore-ticket-sorter



\*\*Space: none, fallback used\*\*



The Hugging Face Space creation interface required a paid

subscription for Gradio and Docker Spaces. Therefore, the

instructor-provided local demonstration fallback was used.



Demonstration video: \[reports/demo.mp4](reports/demo.mp4)



\## What it does



Lakeshore Ticket Sorter classifies English-language bicycle

sharing customer support messages into four support queues:



\- `account`: Account access and membership issues.

\- `bike\_fault`: Bicycle damage and mechanical problems.

\- `billing`: Payments, charges and refund issues.

\- `station`: Docking and station availability problems.



The project compares traditional machine learning baselines

against head-only and full DistilBERT fine-tuning.



The Gradio application displays probability scores for all

four categories and provides a clear error for empty inputs.



\## How to run it



\### Create the environment



Install Miniconda or Anaconda, then run:



```bash

conda env create -f environment.yml

conda activate lab09-fine-tune-and-publish

```



The environment uses Python 3.12 and pinned dependencies.

CPU execution is supported without a dedicated GPU.



\### Launch the application



On Windows Command Prompt or Anaconda Prompt:



```cmd

set "MODEL=vedantaxe/lakeshore-ticket-sorter"

python app.py

```



On Linux or macOS:



```bash

export MODEL=vedantaxe/lakeshore-ticket-sorter

python app.py

```



Open the local URL displayed in the terminal.



The application downloads the published model directly

from Hugging Face. No local training is required.



\### Run experiments



```bash

python run\_experiments.py

```



The experiment runner supports resuming existing runs.

For a complete reproduction from scratch, use a separate

working copy and remove its existing experiment outputs:



\- reports/results.csv

\- reports/training\_history.csv

\- reports/best\_model.json

\- reports/learning\_curve.png



Then run the experiment script again.



Do not remove the original submitted evaluation reports.

The original held-out evaluation is preserved in

reports/final.json.



\## Data and split



The original tickets\_data.py generator produces 1,200

synthetic customer support messages using its default seed.



The generator was committed unchanged as the first

Git commit.



A fixed stratified split using seed 2026 was applied:



| Partition | Examples | Percentage |

|---|---:|---:|

| Training | 720 | 60% |

| Validation | 240 | 20% |

| Test | 240 | 20% |

| Total | 1,200 | 100% |



Ticket IDs are unique and do not overlap between partitions.



Training samples of 50, 100 and 300 examples were selected

from the training partition using stratified sampling.



Experimental seeds were 11, 22 and 33.



The validation partition was used for model selection.

The synthetic test partition was reserved for the final

evaluation.



\## Methods



Four classification approaches were compared:



1\. Majority-class classifier.

2\. TF-IDF with logistic regression.

3\. DistilBERT with a frozen encoder and trainable head.

4\. Full DistilBERT fine-tuning.



The pretrained model was:



distilbert/distilbert-base-uncased



The experiment used identical sampled training rows and

validation rows across methods for each size and seed.



Configuration:



| Parameter | Value |

|---|---|

| Training sizes | 50, 100, 300 |

| Experimental seeds | 11, 22, 33 |

| Maximum sequence length | 64 tokens |

| Batch size | 16 |

| Training epochs | 3 |

| Head-only learning rate | 0.001 |

| Full fine-tuning learning rate | 0.00005 |

| Optimizer | AdamW |

| Padding | Dynamic batch padding |

| Total experimental runs | 36 |



Training loss and validation metrics were recorded after

each neural-network training epoch.



The best checkpoint was selected using validation accuracy.



\## Results



\### Mean validation accuracy across three seeds



| Method | 50 examples | 100 examples | 300 examples |

|---|---:|---:|---:|

| Majority | 29.17% | 29.17% | 29.17% |

| TF-IDF | 65.14% | 75.83% | 86.25% |

| Head-only | 47.22% | 65.28% | 73.89% |

| Full fine-tuning | 53.61% | 84.17% | 91.25% |



\### Learning curve



!\[Learning curve](reports/learning\_curve.png)



The learning curve compares mean validation accuracy

and variation across the three experimental seeds.



TF-IDF performed better at the smallest training size.

Full fine-tuning overtook TF-IDF at 100 examples and

achieved the highest mean accuracy at 300 examples.



\### Selected model



\- Method: Full DistilBERT fine-tuning.

\- Training examples: 300.

\- Seed: 22.

\- Best checkpoint: Epoch 2.

\- Trainable parameters: 66,956,548.

\- Validation accuracy: 92.08%.

\- Validation macro F1: 91.94%.



\### Final evaluation



The following methods were compared using the same

300-example training sample and seed 22.



| Method | Validation accuracy | Test accuracy | Test macro F1 |

|---|---:|---:|---:|

| Majority | 29.17% | 28.75% | 11.17% |

| TF-IDF | 86.67% | 85.00% | 84.86% |

| Head-only | 75.83% | Not evaluated | Not evaluated |

| Full DistilBERT | 92.08% | 85.83% | 85.35% |



Full DistilBERT correctly classified 206 of 240

held-out synthetic test messages.



Its test accuracy exceeded TF-IDF by 0.83 percentage

points, equivalent to two additional correct predictions.



\### Confusion matrix



!\[Confusion matrix](reports/confusion\_matrix.png)



The most frequent error was classifying station messages

as account messages, which occurred nine times.



\### Experiment artifacts



\- \[All experimental results](reports/results.csv)

\- \[Training history](reports/training\_history.csv)

\- \[Best model configuration](reports/best\_model.json)

\- \[Final evaluation metrics](reports/final.json)

\- \[Synthetic test predictions](reports/test\_predictions.csv)

\- \[External predictions](reports/own\_predictions.csv)

\- \[Analytical report](REPORT.md)



\## Your own 40 messages



The external evaluation dataset contains 40 messages,

with 10 examples for each of the four categories.



The messages were excluded from training and model

selection.



Authorship disclosure: these messages were generated

using ChatGPT and were retained without independent

rewriting. Consequently, this dataset does not satisfy

the independent student-authorship requirement.



The following results describe the existing AI-generated

external dataset only.



| Method | Accuracy | Macro F1 |

|---|---:|---:|

| Majority | 25.00% | 10.00% |

| TF-IDF | 72.50% | 72.81% |

| Full DistilBERT | 87.50% | 87.51% |



Compared with the synthetic test results, TF-IDF accuracy

decreased by 12.50 percentage points, while DistilBERT

accuracy increased by 1.67 percentage points.



These findings are preliminary and should not be

interpreted as independently authored or real-world

customer evaluation results.



The existing evaluation is preserved for transparency.

Any corrective independent evaluation should be

conducted with instructor approval.



\## Publishing



The selected fine-tuned model is publicly available at:



https://huggingface.co/vedantaxe/lakeshore-ticket-sorter



The repository includes the model weights, tokenizer,

configuration and model card.



The model can be downloaded without authentication.



The share.py script generates the model card, while

publish.py handles model publication to Hugging Face.



Authentication for publishing uses the Hugging Face CLI:



```bash

hf auth login

python publish.py

```



No authentication tokens are stored in the source code.



\### Space deployment



Space: none, fallback used



A free Gradio Space was attempted, but the creation

interface required a paid subscription for compute-based

Spaces.



No paid subscription was purchased.



The space directory contains the prepared deployment

application, requirements and Space configuration.



The fallback demonstration is available at:



\[Watch demonstration](reports/demo.mp4)



Video duration: 61.75 seconds.



Video size: approximately 1.18 MB.



The demonstration uses the public Hugging Face model

through the locally running Gradio application.



\## Tests



The automated test suite contains 49 passing test cases.



| Test file | Passing cases |

|---|---:|

| test\_prepare.py | 18 |

| test\_baselines.py | 7 |

| test\_finetune.py | 9 |

| test\_publish\_and\_app.py | 15 |

| Total | 49 |



The tests cover dataset integrity, stratified sampling,

baseline performance, tokenization, dynamic padding,

encoder freezing, full fine-tuning, seed reproducibility,

tiny-batch memorization, model persistence, model cards,

probability normalization and empty-input handling.



Training behavior is tested using a miniature DistilBERT

architecture to reduce CPU requirements.



Run the project quality checks:



```bash

python -m ruff format --check .

python -m ruff check .

python -m pytest

```



Verified local results:



\- Ruff formatting: 14 files already formatted.

\- Ruff linting: All checks passed.

\- Pytest: 49 passed in 20.82 seconds.



The supplied generator is excluded from Ruff checks

to preserve the original file unchanged.





\### Fresh-clone reproducibility verification



The GitHub repository was cloned into a separate directory

and a fresh Conda environment was created directly from

environment.yml.



Verification completed on December 2, 2026.



Environment and quality checks:



\- Python 3.12.16.

\- PyTorch 2.15.0+cpu.

\- Transformers 5.24.1.

\- Gradio 6.32.0.

\- Ruff formatting: 16 files already formatted.

\- Ruff linting: All checks passed.

\- Pytest: 49 passed in 27.54 seconds.



All 36 experiments were reproduced in an isolated working

directory using the fresh environment.



Reproduction results:



| Verification | Result |

|---|---:|

| Reproduced experiments | 36/36 |

| Training epoch records | 54/54 |

| Matched experimental configurations | 36/36 |

| Maximum validation accuracy difference | 0.0 |

| Mean validation accuracy difference | 0.0 |



Every experimental configuration reproduced its original

validation accuracy exactly on the same CPU hardware.



The original submitted reports and published model were

preserved. The held-out test and external evaluations

were not repeated during reproduction.





\## Limitations



\- The training and synthetic evaluation data are invented

&#x20; rather than collected from actual customers.

\- Some messages are ambiguous or contain multiple issues.

\- Membership and payment terminology can overlap between

&#x20; account and billing categories.

\- The selected training sample contains 288 unique texts

&#x20; across 300 rows.

\- Although ticket IDs do not overlap, 28 validation rows

&#x20; and 25 test rows contain text identical to selected

&#x20; training examples.

\- Exact text overlap may inflate estimates of generalization.

\- The external evaluation uses AI-generated messages and

&#x20; does not satisfy the independent-authorship requirement.

\- Only four English-language support categories are covered.

\- Messages are truncated to 64 tokens.

\- Probability scores have not been calibrated.

\- Performance on actual customer support tickets has not

&#x20; been established.



The application is an educational prototype and should

support, rather than replace, human routing decisions.



Generative AI assisted with implementation, debugging,

documentation and external message generation.



