# ML-Enhanced Follow-the-Gap

A Mathematical Investigation of Learned Safety Boundaries in Autonomous Racing

## Authors

- James Williams
- Hector Cordero
- Diego Oberto

University of Central Florida  
MAP 4112 — Mathematical Foundations of Machine Learning and AI  
Fall 2026

## Overview

This project investigates how machine learning model geometry affects the approximation of nonlinear safety boundaries in autonomous racing.

Using a physics-based stopping-distance model and 24,000 synthetic vehicle states, we evaluate four machine learning classifiers under clean observations, Gaussian measurement noise, and out-of-distribution velocity conditions.

## Models

- Linear Logistic Regression
- Quadratic Logistic Regression
- Radial Basis Function Support Vector Machine
- Multilayer Perceptron

## Key Results

| Model | Clean Accuracy | False-Safe Rate | Extrapolation Accuracy |
|---|---:|---:|---:|
| Linear Logistic | 97.49% | 4.68% | 85.41% |
| Quadratic Logistic | 99.85% | 0.25% | 95.42% |
| RBF SVM | 99.90% | 0.10% | 88.46% |
| Small MLP | 99.85% | 0.20% | 91.75% |

Quadratic logistic regression reduced the clean-test false-safe rate by approximately 94.7% relative to linear logistic regression.

## Learned Decision Boundaries

![Decision Boundaries](figures/decision_boundaries.png)

## Noise Robustness

![Noise Robustness](figures/noise_robustness.png)

## Extrapolation

![Extrapolation](figures/extrapolation.png)

## Installation

```bash
pip install -r requirements.txt
```

## Reproducing the Experiments

```bash
python run_experiments.py
```

The experiment pipeline uses a fixed random seed of 4112 and generates synthetic data, evaluation metrics, and visualization figures.

## Technologies

- Python
- NumPy
- pandas
- scikit-learn
- Matplotlib
- Google Colab
- LaTeX

## Limitations

This project is a theoretical and computational investigation inspired by F1TENTH autonomous racing and Follow-the-Gap obstacle avoidance.

The experiments use synthetic data and do not constitute physical vehicle validation, ROS2 deployment, or formal safety certification.

## AI Assistance

OpenAI ChatGPT assisted with project formulation, code drafting, mathematical exposition, and documentation. Experimental metrics were obtained through execution of the experiment pipeline.
