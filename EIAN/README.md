# EIAN

This repository provides the source code and data for EIAN.

## Environments
```shell
pip install -r requirements.txt
```

## Experiments
```shell
conda activate python_envs_name

# dataset_name: amazon, retweet, taxi, taobao, so_v2, iptv, mimic_II

## Task-1: Event Type Prediction
python -u ./model/main_type.py -g 2 -task type -opt ./model/configs/config_{dataset_name}.yaml

## Task-2: Event Time Prediction
python -u ./model/main_time.py -g 2 -task time -opt ./model/configs/config_{dataset_name}.yaml

## Task-3: Maximum Likelihood Estimation (MLE)
python -u ./model/main_mle.py -g 2 -task mle -opt ./model/configs/config_{dataset_name}.yaml
```
For a quick-start test, we recommend using mimic_II, which is the smallest dataset, and our model can be well-trained on it in just a few minutes.

## Model Versions
The proposed model is available in two versions: `EIAN_v1` and `EIAN_v2`, with `EIAN_v2` as the default. You can select the model version by modifying `lines: 17–18` and `line: 148–149` in each `main_xxx.py` file.