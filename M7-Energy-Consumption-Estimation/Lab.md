# Lab

**What is QCL?**

- *It stands for Quantum Circuit Learning.*
- *It is basically a hybrid Quantum Classical Machine Learning model.*
- *It is Pennylane and Pytroch integration.*
- *Pennylane for the quantum part of the code and PyTorch for the classical part.*

**What is PyTorch?**

- *It is an open-source deep learning framework.*
- *It is developed by MetaAI.*
- *Link:* [*PyTorch*](https://pytorch.org/)

**How is it done?**

- *The classical input data is encoded into quantum states.*
- *The parameterized quantum circuit processes this data.*
- *The output is passed through a classical layer to get the final results.*

*Install the required libraries.*

![Install the required libraries](../images/img147.jpg)

*Import all the required libraries.*

![Import all the required libraries](../images/img148.jpg)

*Mount the drive and read the dataset.*

![Mount the drive and read the dataset](../images/img149.jpg)

*Mounting the Google Drive and accessing the dataset from the Google Drive.*

*These are the steps to mount the Google Drive through code.*

- *First Upload the dataset into the Drive and make note of the dataset path.*

*When you run the above code cell this particular pop-up will appear. Click "Connect to Google Drive".*

![When you run the above code cell this particular pop-up will appear](../images/img150.jpg)

*Then select the Google Drive account in which the dataset is uploaded.*

![Then select the Google Drive account in which the dataset is uploaded](../images/img151.jpg)

*Select "Continue"*

![Select "Continue"](../images/img152.jpg)

*Select "Continue" and the drive will be mounted.*

![Select "Continue" and the drive will be mounted](../images/img153.jpg)

*Now, we are preparing the data for the next steps. First, we drop the target variable from the dataset, which is 'Energy consumption,' to create the X set. Then, the target variable is stored in the y separately. Then, define the columns which are categorical and which are numerical. We set up a preprocessing pipeline that scales the numerical features using StandardScaler and applies OneHotEncoder to the categorical features. After that, we split the data into training and testing. The training data is processed, and the test data is transformed using the same preprocessing steps. Finally, we, normalize the target variable y using a standard scaler.*

![Now, we are preparing the data for the next steps](../images/img154.jpg)

![Now, we are preparing the data for the next steps](../images/img155.jpg)

*The below function trains the classical machine learning model on the training data and evaluates the performance on both the training and test sets. It calculates metric MSE and R2 for the model and stores the results in a dictionary.*

![The below function trains the classical machine learning model on the training data and evaluates the…](../images/img156.jpg)

![The below function trains the classical machine learning model on the training data and evaluates the…](../images/img157.jpg)

*Now, we set up a quantum circuit with four qubits and two layers. Used to encode the input data using the RY gates, apply learnable rotations, and entangle the qubits using the CNOT gates. At the end, it returns the measurements from each qubit for the QML model.*

![Now, we set up a quantum circuit with four qubits and two layers](../images/img158.jpg)

*Now, we define the Hybrid Quantum-Classical model. First, it maps classical inputs to quantum format and passes them through the quantum layer using the pennylane. At the end process the quantum outputs with a final linear layer for predictions - all within PyTorch.*

![Now, we define the Hybrid Quantum-Classical model](../images/img159.jpg)

![Now, we define the Hybrid Quantum-Classical model](../images/img160.jpg)

*Here, we train the QCL model by converting data into PyTorch tensors, setting up the model, and running it through multiple epochs using mini-batches. Tracking of training and test losses is done. In the end, it evaluates the final performance using MSE and R2 scores, and the results are visualized. Finally, a comparison between the classical and the QCL models is done by plotting a graph and a summary table.*

![Here, we train the QCL model by converting data into PyTorch tensors, setting up the model, and running it…](../images/img161.jpg)

![Here, we train the QCL model by converting data into PyTorch tensors, setting up the model, and running it…](../images/img162.jpg)

![Here, we train the QCL model by converting data into PyTorch tensors, setting up the model, and running it…](../images/img163.jpg)

![Here, we train the QCL model by converting data into PyTorch tensors, setting up the model, and running it…](../images/img164.jpg)

**RESULTS:**

![RESULTS](../images/img165.jpg)

*Code Link:* [*Code*](https://colab.research.google.com/drive/1EpDehPLtW3mtWB6_pLo-3wZ_kLAu6zF_?usp=sharing)

*Dataset Link:* [*Dataset*](https://drive.google.com/drive/folders/19TRVNuLrjIYLDyZ3AynQ9bXTcp23OR6Z?usp=drive_link)

---
*Source: <https://sites.google.com/view/qml4se/m7-energy-consumption-estimation/lab>*
