# Lab

*In this module, K Nearest Neighbors, Hybrid Quantum K Nearest Neighbors, and Quantum Machine Learning will be applied to predict patient flow situations.*

*Install required libraries*

![Install required libraries](../images/img125.jpg)

*Import required libraries*

![Import required libraries](../images/img126.png)

*Mount the drive and read the dataset.*

![Mount the drive and read the dataset](../images/img127.png)

*Mounting the Google Drive and accessing the dataset from the Google Drive.*

*These are the steps to mount the Google Drive through code.*

- *First Upload the dataset into the Drive and make note of the dataset path.*

*When you run the above code cell this particular pop-up will appear. Click "Connect to Google Drive".*

![When you run the above code cell this particular pop-up will appear](../images/img150.jpg)

*Then select the Google Drive account in which the dataset is uploaded.*

![Then select the Google Drive account in which the dataset is uploaded](../images/img129.jpg)

*Select "Continue"*

![Select "Continue"](../images/img152.jpg)

*Select "Continue" and the drive will be mounted.*

![Select "Continue" and the drive will be mounted](../images/img153.jpg)

*Select the required features, fill the string values with NAN, and fill the NANs with mean. Separate the features and target. Use one hot encoder to encode categorical data to numerical and split the data to train and test.*

![Select the required features, fill the string values with NAN, and fill the NANs with mean](../images/img132.png)

*We are training our model using a K Nearest Neighbors Classifier testing it and printing out the model's accuracy.*

![We are training our model using a K Nearest Neighbors Classifier testing it and printing out the model's…](../images/img133.png)

*We are performing feature selection using a KNN classifier to identify the most important features.*

![We are performing feature selection using a KNN classifier to identify the most important features](../images/img134.png)

*We have setup the quantum device with qubits the same as the size of the features and then defined the quantum circuit.*

![We have setup the quantum device with qubits the same as the size of the features and then defined the…](../images/img135.png)

*Defining quantum circuit using a qnode. Then, we defined the hybrid model and the cost function. Initializing the weights and the optimizer. Printed the cost for every ten steps. Plotted the graph and printed the accuracy.*

![Defining quantum circuit using a qnode](../images/img136.png)

![Defining quantum circuit using a qnode](../images/img137.png)

*In the initial steps, the cost is relatively high with noticeable fluctuations, which is expected as the model starts to learn and adjust its parameters. As training progresses, particularly in the middle stages, there is a gradual reduction in the cost, indicating that the model is learning effectively and optimizing towards a better solution. Toward the later stages of training, the cost continues to decrease but exhibits fluctuations, suggesting that while the optimization process was largely successful, it encountered minor instability, potentially due to small oscillations around a local minimum or plateau.*

![In the initial steps, the cost is relatively high with noticeable fluctuations, which is expected as the…](../images/img138.png)

*Preprocessing by scaling the features and combining the train and test. Fixing the qubits.*

![Preprocessing by scaling the features and combining the train and test](../images/img139.png)

*This code defines a quantum variational circuit with parameterized layers and entanglement to classify input data, using the expectation value of a quantum observable as the output. A regularized cost function combines the model's prediction error (square loss) with an L2 regularization term to optimize the model's weights.*

![This code defines a quantum variational circuit with parameterized layers and entanglement to classify input…](../images/img140.png)

![This code defines a quantum variational circuit with parameterized layers and entanglement to classify input…](../images/img141.png)

*Initializing the weights and the optimizer. Printed the cost for every ten steps. Plotted the graph and printed the accuracy.*

![Initializing the weights and the optimizer](../images/img142.png)

![Initializing the weights and the optimizer](../images/img143.png)

The cost function graph shows a decreasing trend with fluctuations, indicating successful optimization as the model learns over time. The steady reduction in cost suggests the model is progressively improving its performance.

![The cost function graph shows a decreasing trend with fluctuations, indicating successful optimization as the…](../images/img144.png)

![The cost function graph shows a decreasing trend with fluctuations, indicating successful optimization as the…](../images/img145.png)

## Results:

![Results](../images/img146.png)

*Code Link:* [*Code*](https://colab.research.google.com/drive/1tzq2uUSsHXpcHX_rmOxLsMZjgcT0jTPK?usp=sharing)*(Time took to run the code: 45 - 50 mins)*

*Downloaded Dataset Link:* [*Dataset*](https://drive.google.com/file/d/1If8gTpW73Rbc67iT3tgi5WByKi6brNVz/view?usp=drive_link)

*Dataset Link:* [*Dataset*](https://drive.google.com/drive/folders/1O24AWzcu6PZpKqQ3w36DGaidWbPx4jnS?usp=drive_link)

---
*Source: <https://sites.google.com/view/qml4se/m6-patient-flow-analysis-and-optimization/lab>*
