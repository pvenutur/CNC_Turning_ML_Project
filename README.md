# CNC Turning Surface Roughness and Cutting Force Prediction

## Project Overview

This project explores the use of machine learning to predict two important outcomes in CNC turning operations: surface roughness (Ra) and resultant cutting force (F). Three different predictive models were developed and compared to investigate how different preprocessing techniques affect model performance and generalization.

The goal of this project was not simply to achieve the lowest prediction error, but also to understand how repeated measurements and data leakage influence machine learning models trained on experimental manufacturing data.

## Dataset

The dataset used for this project is the **CNC Turning: Roughness, Forces and Tool Wear** dataset available on Kaggle.

The original dataset consists of two experiments:

* **Experiment 1:** Depth of cut (ap), cutting speed (vc), and feed rate (f) were varied while tool condition remained constant.
* **Experiment 2:** Depth of cut (ap), feed rate (f), and tool condition (TCond) were varied while cutting speed remained constant.

For this project, the two experiments were merged into a single dataset containing four input variables:

* **ap** – Depth of cut
* **vc** – Cutting speed
* **f** – Feed rate
* **TCond** – Tool condition

The models predict two output variables:

* **Ra** – Arithmetic mean surface roughness
* **F** – Resultant cutting force

One challenge with this dataset is that many machining conditions were tested multiple times. While this provides additional experimental data, it also introduces repeated measurements that can influence how machine learning models are evaluated.

## Repository Structure

```
01_exploratory_data_analysis.ipynb
02_neural_network_averaged_measurements.ipynb
03_neural_network_grouped_train_test_split.ipynb
04_random_forest.ipynb
```

### 1. Exploratory Data Analysis

The first notebook performs a basic exploration of the merged dataset, including pairwise visualizations of the machining parameters and output variables. This provides an initial understanding of the relationships within the data before model development.

### 2. Artificial Neural Network (Averaged Measurements)

In this approach, repeated measurements corresponding to identical machining conditions were averaged before training the neural network.

Averaging reduced experimental noise and allowed the model to better capture the overall trends present in the dataset. However, because averaging also reduced the total number of training samples, prediction accuracy decreased compared to the model trained on the full dataset.

This model is best interpreted as predicting the **average expected response** for a given machining condition rather than the outcome of an individual experiment.

### 3. Artificial Neural Network (Grouped Train-Test Split)

Instead of averaging repeated measurements, this notebook keeps all experimental observations while preventing data leakage.

Samples with identical machining conditions are grouped together using `GroupShuffleSplit`, ensuring that each group appears entirely in either the training or testing dataset. This prevents the neural network from seeing the same machining conditions during training and testing.

Although prediction error increases compared to a random split, this evaluation provides a much more realistic measure of how well the model generalizes to previously unseen machining conditions.

### 4. Random Forest

The final notebook implements a multi-output Random Forest model using the original dataset.

Unlike the neural networks, Random Forest models do not require feature normalization and naturally handle nonlinear relationships. Because many machining conditions appear multiple times in the dataset, the model achieves very accurate predictions when evaluated using a standard random train-test split.

Feature importance plots are also included to illustrate which machining parameters contribute most strongly to each prediction.

## Key Takeaways

Some of the most interesting findings from this project were related to the dataset itself rather than the machine learning algorithms.

* Averaging repeated measurements reduced experimental noise but also reduced the amount of available training data.
* Random train-test splits can produce overly optimistic performance when identical machining conditions appear in both the training and testing sets.
* Grouping identical machining conditions before splitting provides a more realistic estimate of how well a model generalizes to unseen experiments.
* Random Forest produced the lowest prediction error under a standard train-test split, while the grouped neural network provided a more rigorous evaluation of predictive performance.

---

## Tools Used

* Python
* pandas
* NumPy
* scikit-learn
* TensorFlow / Keras
* Matplotlib
* Seaborn

---

## Future Improvements

Potential extensions to this project include:

* Further hyperparameter optimization for both the neural network and Random Forest models.
* Comparing performance using larger CNC machining datasets.

---

This project was completed as an exploration of machine learning methods for manufacturing data, with an emphasis on understanding how preprocessing decisions affect model performance rather than simply maximizing prediction accuracy.