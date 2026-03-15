# HeTGB

The code and datasets used for our paper "A Comprehensive Benchmark for Heterophilic Text-Attributed Graphs".

## Data

You can find both the raw and processed datasets at the following link on Hugging Face: [HeTGB](https://www.dropbox.com/scl/fi/iqc27ii8ogay3c145azdj/HeTGB.zip?rlkey=il60veasuvn6g5rkowq3et99a&st=a02i0nx8&dl=0).

Each dataset is in `.npz` format and includes:
`edges`, `node_labels`, `node_features`, `node_texts`, `label_texts`, `train_masks`, `val_masks`, `test_masks`.

The data preprocessing process can be referred to in the `data_process` folder.

## Reproduce the Results for LLM4HeG

### Stage1

Set up the environment following the `README.md` files in the `src/LLM` directories.

#### Finetune Vicuna 7B

Generate training and inference data using`util/generate_prompt_json.py`

Fine-tune the Vicuna 7B model, merge it with any additional components, and then obtain the inference results:
```bash
cd src/LLM
bash scripts/train_lora.sh
python fastchat/model/apply_lora.py
bash eval.sh
```
Convert the inference results to the Stage 2 data format with`util/llm_result.py`

### Stage2

#### Installation

Install the required packages using the dependencies listed in `requirements.txt`.

#### Run

To run experiments, execute the `run_train.sh` script located in the `src/GNN` directory.

To compute averaged statistics, use the `src/parse_results.py` script with the `--result_path` argument, providing the path to your experiment results.

## Reproducing Other Baseline Results

To reproduce the results of other baselines, you can refer to the following implementations:

- **GCN**: [GCN GitHub Repository](https://github.com/tkipf/gcn)
- **GAT**: [GAT GitHub Repository](https://github.com/Diego999/pyGAT)
- **GraphSAGE**: [GraphSAGE GitHub Repository](https://github.com/twjiang/graphSAGE-pytorch)
- **H2GCN**: [H2GCN GitHub Repository](https://github.com/GemsLab/H2GCN)
- **FAGCN, JacobiConv**: [Heterophily Specific Models GitHub Repository](https://github.com/heterophily-submit/HeterophilySpecificModels)
- **GBK-GNN**: [GBK-GNN GitHub Repository](https://github.com/xzh0u/gbk-gnn)
- **OGNN**: [OGNN GitHub Repository](https://github.com/LUMIA-Group/OrderedGNN)
- **SEGSL**: [SE-GSL GitHub Repository](https://github.com/ringbdstack/se-gsl)
- **DisamGCL**: [Disambiguated GNN GitHub Repository](https://github.com/tianxiangzhao/disambiguatedgnn)
- **G2P2**: [G2P2 GitHub Repository](https://github.com/WenZhihao666/G2P2)
- **GraphGPT**: [GraphGPT GitHub Repository](https://github.com/HKUDS/GraphGPT)
- **LLaGA**: [LLaGA GitHub Repository](https://github.com/VITA-Group/LLaGA)
- **LLM4HeG**: [LLM4HeG GitHub Repository](https://github.com/honey0219/LLM4HeG)

To fine-tune Vicuna 7B, Bloom560M, and Bloom1B1 models, you can refer to the following repositories for detailed instructions:

- **FastChat**: [FastChat GitHub Repository](https://github.com/lm-sys/FastChat)
- **LLaMA-Factory**: [LLaMA-Factory GitHub Repository](https://github.com/hiyouga/LLaMA-Factory)

## Experimental Setup

All experiments are conducted using an NVIDIA A800 GPU. For baseline methods, we follow the original hyperparameter settings as reported in their respective papers unless otherwise specified.

- **GCN & GAT & GraphSAGE**
  - Hidden dimension: `16`
  - GAT number of heads:
    - Amazon: `3`
    - Other datasets: `8`

- **H2GCN**
  - Variant: `H2GCN-1`
  - Embedding rounds: `K = 1`
  - Neighborhood aggregation: `1-hop` and `2-hop`

- **FAGCN**
  - Hidden dimension: `32`
  - Number of layers: `2`
  - `ε = 0.4`

- **JacobiConv**
  - Polynomial Coefficient Decomposition (PCD): `γ = 2`
  - Jacobi basis parameters: `a = 0.5`, `b = 0.25`

- **GBK-GNN**
    - Learning rate `lr in {0.001, 0.01, 0.1}`  
    - Weight decay `weight_decay in {0.0, 1e-4, 1e-3}`  
    - Hidden dimension `dim_size in {16, 128}`  
    - Regularization coefficient `lamda = 30`  
    - Model: `GraphSAGE`  

- **OGNN**
  - Number of MLP layers:
    - Cornell, Texas, Wisconsin: `1`
    - Actor, Amazon: `2`

- **SEGSL**
  - Encoding tree height: `K = 2`
  - Subtree sampling parameter `θ`:
    - Amazon: `2`
    - Other datasets: `3`
  - GNN encoder for reconstructed graph: `GraphSAGE`

- **DisamGCL**
  - Historical memory weight: `μ = 0.6`
  - Node similarity control variables:
    - `ε₁ = 0.74`, `ε₂ = 0.4`
  - Similarity threshold: `T = 0.8`
  - Number of augmented instances: `K = 8`
  - Contrastive loss weight: `λ = 1`

- **G2P2**
  - Regularization weight (`λ`) selected from `{0.01, 0.1, 1, 10, 100}`
    - Cornell & Actor: `0.1`
    - Texas: `1`
    - Wisconsin & Amazon: `10`
  - The original implementation is designed for few-shot learning, which is not directly comparable to the standard train/validation/test splits used in our experiments. To ensure a fair comparison with other baselines, we modify the code to use the same data split strategy.

- **GraphGPT**
  - We follow the original paper and only train the Stage 2 projection module, as it achieves the best performance on supervised datasets.

- **LLaGA**
  - Setting: `single-focus` as described in the original paper.
  - Template: `Neighborhood Detail Template` is used for text prompting.

- **LLM4HeG**
  - Edge weight margin: `α = 0.3`
  - Regularization coefficient: `λ = 0.1`

- Shallow Feature / LLM Feature: We extract shallow features using FastText with 300 dimensions, and LLM features using Vicuna-7B with 4096 dimensions.

## Prompt Templates

We use different prompt templates for various models. Examples for the Cornell, Texas, and Wisconsin datasets is provided below are shown below:

- **PLM-based methods** (Bloom-560M, Bloom-1B, Vicuna-7B):

  - Background: I have a dataset containing web page information collected from computer science department websites of various universities. These web pages have been manually categorized into five categories, including student, staff, faculty, course, and project.
Task: I will provide you with the text information of a web page, and I would like you to classify it into one of the following categories: student, staff, course, faculty, or project.
The web page content: <text>
You may only output the category name, and do not discuss anything else!


- **LLAGA**:

  - Given a node-centered graph: <graph>, each node represents a web page, we need to classify the center node into 5 classes: student, course, project, staff, faculty, please tell me which class the center node belongs to?


- **GraphGPT**:

  - Given a node-centered graph:
<graph>
where the 0th node is the target paper, with the following information: <text>
Question: Each node represents a web page, we need to classify the center node into 5 classes: student, course, project, staff, faculty, please tell me which class the center node belongs to?


- **LLM4HeG**:

  - Background: I have a dataset containing web page information collected from computer science department websites of various universities. These web pages have been manually categorized into five categories, including student, staff, faculty, course, and project.
Task: I will provide you with the content of two web pages, and I want you to determine if they belong to the same category among student, staff, course, faculty, and project.
Input: The first web page: <text>
The second web page: <text>
Answer template: Yes or No
Please think step by step.










