# Lab

*Quality prediction and inspection are important for industrial engineering because they help maintain quality standards and regulatory requirements.*

*In this module, Logistic Regression, Hybrid Quantum Machine Learning, and Quantum Machine Learning will be applied to analyze a quality prediction dataset.*

*Install required libraries*

![Install required libraries](../images/img102.png)

*Import required libraries*

![Import required libraries](../images/img103.png)

*We are preprocessing the data here. First, we took the features and label datasets, which are in ".data" format, and converted them into ".csv" and concatenated them into a single CSV file.*

![We are preprocessing the data here](../images/img104.png)

*Mounting the Google Drive and accessing the dataset from the Google Drive.*

*These are the steps to mount the Google Drive through code.*

- *First Upload the dataset into the Drive and make note of the dataset path.*

*When you run the above code cell this particular pop-up will appear. Click "Connect to Google Drive".*

![When you run the above code cell this particular pop-up will appear](../images/img105.jpg)

*Then select the Google Drive account in which the dataset is uploaded.*

![Then select the Google Drive account in which the dataset is uploaded](../images/img106.jpg)

*Select "Continue"*

![Select "Continue"](../images/img107.jpg)

*Select "Continue" and the drive will be mounted.*

![Select "Continue" and the drive will be mounted](../images/img108.jpg)

*Then, fill the NaN fields with "0". Separated the features(X) and label(y). Converted the label values 1, -1 to 1, 0 respectively. Next, we normalized the data and split the data into training and testing.*

![Then, fill the NaN fields with "0"](../images/img109.png)

*We are training our model using a Logistic Regression Classifier testing it and printing out the model's accuracy and the confusion matrix.*

![We are training our model using a Logistic Regression Classifier testing it and printing out the model's…](../images/img110.png)

*We are performing feature selection using a Logistic Regression classifier to identify the most important features.*

![We are performing feature selection using a Logistic Regression classifier to identify the most important…](../images/img111.png)

*We have setup the quantum device with qubits the same as the size of the features and then defined the quantum circuit using a qnode. Then we defined the hybrid model and the cost function.*

![We have setup the quantum device with qubits the same as the size of the features and then defined the…](../images/img112.png)

*Initializing the weights and the optimizer.*

![Initializing the weights and the optimizer](../images/img113.png)

*Printed the cost for every 10 steps.*

![Printed the cost for every 10 steps](../images/img114.png)

*Training cost Over Time:*

*In the early steps, there is a high initial cost with some fluctuations. Because the model begins to learn at the start. Later, during the middle of the training, there is a cost reduction gradually, which is a good sign. Later in the final training, it continued to decrease but with fluctuations, showing that the optimization was kind of successful.*

![In the early steps, there is a high initial cost with some fluctuations](../images/img115.png)

*Printing the accuracy of the Hybrid model.*

![Printing the accuracy of the Hybrid model](../images/img116.png)

*Now, we are implementing the QML model. We started the implementation by normalizing the data and applying PCA.*

![Now, we are implementing the QML model](../images/img117.png)

*This code defines a quantum variational classifier that encodes data on qubits, applies rotations and entangling gates, and outputs predictions measured by a Pauli-Z expectation value. A cost function then computes the model’s performance using mean square loss to guide optimization.*

![This code defines a quantum variational classifier that encodes data on qubits, applies rotations and…](../images/img118.png)

*Initializing weights and creating adam optimizer.*

![Initializing weights and creating adam optimizer](../images/img119.png)

*This code trains the quantum model over 100 steps, recording the cost at each step for a mini-batch of training data. A plot then visualizes the reduction in cost over time, showing the model’s learning progress.*

![This code trains the quantum model over 100 steps, recording the cost at each step for a mini-batch of…](../images/img120.png)

*The graph is not quite good, though the cost decreases at certain points it still spikes at certain points.*

![The graph is not quite good, though the cost decreases at certain points it still spikes at certain points](../images/img121.png)

*Calculating the accuracy of the model.*

![Calculating the accuracy of the model](../images/img122.png)

*Plotting graph to showcase the accuracies between all the models.*

![Plotting graph to showcase the accuracies between all the models](../images/img123.png)

*These are the accuracies between all the models.*

![These are the accuracies between all the models](../images/img124.png)

*Code Link:* [*Code*](https://colab.research.google.com/drive/1hhoZJOGTVJ01mNwKP3lnFKRLv88Dai5M?usp=sharing)*(Time took to run the code: 2 hrs)*

*Dataset Link:* [*Dataset*](https://drive.google.com/drive/folders/1xVOXfCb79Mjxx-8LPKFHZOK4hwTPnAGO?usp=drive_link)

*Downloaded Dataset Link:* [*Dataset*](https://drive.google.com/file/d/1ssjVeOcr45zTJPu2EjxXEnAhozPyhNaZ/view?usp=drive_link)

---
*Source: <https://sites.google.com/view/qml4se/m5-quality-prediction-and-inspection/lab>*
