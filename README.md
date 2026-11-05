# Beyond the Poll: Optimizing College Football Rankings for High-Stakes, Competitive Games
Welcome to our repository. We have provided the data queried from the CollegeFootballData API.

The data used to train our logistic regression model is in the `model_data` directory. This model is used within our event importance framework. The model we actually use in the event importance framework is in the `data/` directory.

The concepts in this repository are largely based on the paper "A general framework to quantify the event importance in multi-event contests". More specifically, we aim to implement Algorithm 1.

## Usage
The way to run the script is just:
```bash
python3 src/pipeline.py
```
It should generate everything and our output figures in the output directory. It uses files found in the configs/ directory.
This repository will be updated with code relating to RQ2 and RQ3.
