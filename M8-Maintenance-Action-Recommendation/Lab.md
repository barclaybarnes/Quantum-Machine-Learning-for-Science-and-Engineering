# Lab

*In this module,* *Naive Bayes**, Hybrid Quantum Naive Bayes, and Quantum Machine Learning will be applied to predict* *Maintenance Action Recommendations**.*

*Install required libraries*

![Install required libraries](../images/img166.jpg)

*Import required libraries*

![Import required libraries](../images/img167.jpg)

*Mount the drive and read the dataset.*

![Mount the drive and read the dataset](../images/img168.jpg)

*Preprocessing the dataset by encoding categorical data, standardizing numerical features, splitting the data into features (X) and target (y), and performing a train-test split.*

![Preprocessing the dataset by encoding categorical data, standardizing numerical features, splitting the data…](../images/img169.jpg)

*Initializing and training a Gaussian Naive Bayes model on training data, making predictions on test data, and calculating the model's accuracy using the test set.*

![Initializing and training a Gaussian Naive Bayes model on training data, making predictions on test data, and…](../images/img170.jpg)

*Evaluating the predictive power of each numerical feature using a Naive Bayes model, selecting the top three features based on their scores, and extracting these features for further analysis or modeling.*

![Evaluating the predictive power of each numerical feature using a Naive Bayes model, selecting the top three…](../images/img171.jpg)

*Defining a quantum circuit using PennyLane, which applies a quantum feature map with input data, introducing entanglement through controlled gates, and performing additional rotations with trainable weights, ultimately returning the expectation value of the Pauli-Z operator on the first qubit.*

![Defining a quantum circuit using PennyLane, which applies a quantum feature map with input data, introducing…](../images/img172.jpg)

*Defining a quantum circuit that embeds classical inputs using angle embedding, applying multiple layers of entangling operations and trainable rotations, introduces controlled entanglement between qubits, and returns the expectation value of the Pauli-Z operator on the first qubit.*

![Defining a quantum circuit that embeds classical inputs using angle embedding, applying multiple layers of…](../images/img173.jpg)

*Initializing random weights for two quantum circuits: one is a hybrid quantum-classical circuit, and one is a pure quantum circuit. These weights are used for parameterized gates like RX, RY, RZ, CRZ, and entangling layers in the respective circuits.*

![Initializing random weights for two quantum circuits](../images/img174.jpg)

*Training a hybrid quantum-classical machine learning model using the Adam optimizer, minimizing a mean squared error cost function over multiple epochs with early stopping criteria to prevent overfitting.*

![Training a hybrid quantum-classical machine learning model using the Adam optimizer, minimizing a mean…](../images/img175.jpg)

*Implementing a training loop for a pure quantum machine learning model using the Adam optimizer, where batches of data are randomly sampled, the mean squared error is calculated as the cost function, and weights are updated iteratively over epochs.*

![Implementing a training loop for a pure quantum machine learning model using the Adam optimizer, where…](../images/img176.jpg)

*Evaluating the performance of two models, a hybrid quantum-classical model, and a pure quantum model, by generating predictions on the test set and calculating their accuracies using the* *accuracy_score**metric.*

![Evaluating the performance of two models, a hybrid quantum-classical model, and a pure quantum model, by…](../images/img177.jpg)

*Printing the final accuracy results for three models: a classical Naive Bayes model, a hybrid quantum-classical machine learning model, and a pure quantum machine learning model.*

![Printing the final accuracy results for three models](../images/img178.jpg)

*Visualizing the performance of three models—Classical Naive Bayes, Hybrid QML, and Pure QML—by creating a bar chart that compares their accuracies.*

![Visualizing the performance of three models—Classical Naive Bayes, Hybrid QML, and Pure QML—by creating a bar…](../images/img179.jpg)

**Results:**

![Results](../images/img180.jpg)

*Code Link:* [*Code*](https://colab.research.google.com/drive/1uTHp9blNBqldvZNXcff2q1rti8m4OJkn?usp=sharing)

*Downloaded Dataset Link:* [*Dataset*](https://drive.google.com/file/d/1BP9RzdoXFRYiKhTPnTaypOWVFLs_KeKN/view?usp=drive_link)

---
*Source: <https://sites.google.com/view/qml4se/m8-maintenance-action-recommendation/lab>*
