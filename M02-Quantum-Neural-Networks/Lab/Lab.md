# Lab

## implementation of Neural Networks

*Let's look at the implementation of the Neural Networks model on Phishing Dataset.*

![Let's look at the implementation of the Neural Networks model on Phishing Dataset](../../images/img037.jpg)

*Let's start by installing Keras, TensorFlow, PennyLane, Pandas, Matplotlib, Scikit-Learn, Seaborn, and NumPy.*

*Mounting the Google Drive and accessing the dataset from the Google Drive.*

*These are the steps to mount the Google Drive through code.*

- *First Upload the dataset into the Drive and make note of the dataset path.*

![- First Upload the dataset into the Drive and make note of the dataset path](../../images/img038.png)

*Mount Google Drive, so that you can access your files using the path '/content/drive', which corresponds to your Google Drive directory. You can combine it with os functions to list files, read data, and interact with your files stored in Drive.*

*When you run the above code cell this particular pop-up will appear. Click "Connect to Google Drive".*

![When you run the above code cell this particular pop-up will appear](../../images/img105.jpg)

*Then select the Google Drive account in which the dataset is uploaded.*

![Then select the Google Drive account in which the dataset is uploaded](../../images/img106.jpg)

*Select "Continue"*

![Select "Continue"](../../images/img107.jpg)

*Select "Continue" and the drive will be mounted.*

![Select "Continue" and the drive will be mounted](../../images/img042.png)

*Importing pandas for data manipulation. Next, define the path for the dataset. Then load the CSV file into the dataframe and handle the missing values.*

![Importing pandas for data manipulation](../../images/img043.png)

*Import all the required things.*

![Import all the required things](../../images/img044.png)

*Reading the data and displaying 5 random samples from the dataset.*

![Reading the data and displaying 5 random samples from the dataset](../../images/img045.png)

*Displaying the dataset information.*

![Displaying the dataset information](../../images/img046.png)

![Displaying the dataset information](../../images/img047.png)

*Here we are preparing the phishing dataset for classification by selecting the most important features. First, we remove unnecessary columns like 'id' and 'CLASS_LABEL'. Then, we use the ANOVA F-value to select the top 10 features that are most relevant for classifying the target variable (the 'CLASS_LABEL'). Finally, we extract and display a sample of the dataset containing only these important features, making the model more efficient and focused on the key predictors.*

*Preparing the dataset for training a model by scaling and splitting the data. Using StandardScaler to normalize the feature data. This is for data related to classical neural networks.*

![Preparing the dataset for training a model by scaling and splitting the data](../../images/img048.jpg)

*Preparing the dataset for training a model by scaling and splitting the data. Using MinMaxScaler to scale the feature data to a range between 0 and 2π. This is for data related to quantum neural networks.*

![Preparing the dataset for training a model by scaling and splitting the data](../../images/img049.jpg)

*Classical Neural Network*

*Defining a simple feed-forward Neural Network and printing the summary.*

![Defining a simple feed-forward Neural Network and printing the summary](../../images/img050.png)

*Compile and train a feed-forward neural network using the Adam optimizer and binary crossentropy as the loss function.*

![Compile and train a feed-forward neural network using the Adam optimizer and binary crossentropy as the loss…](../../images/img051.png)

*For, plotting graph between accuracy and validation accuracy.*

![For, plotting graph between accuracy and validation accuracy](../../images/img052.png)

*For, plotting graph between training and validation loss over epochs.*

![For, plotting graph between training and validation loss over epochs](../../images/img053.png)

*Making predictions and printing the accuracies.*

![Making predictions and printing the accuracies](../../images/img054.png)

![Making predictions and printing the accuracies](../../images/img055.png)

*Quantum Neural Network*

*Set up a 6-qubit quantum circuit using Angle Embedding for data encoding and Strongly Entangling Layers for processing. It measures the Pauli-Z expectation values on each qubit, with random input data and weights used for demonstration.*

![Set up a 6-qubit quantum circuit using Angle Embedding for data encoding and Strongly Entangling Layers for…](../../images/img056.png)

*Implementing the layers.*

![Implementing the layers](../../images/img057.png)

*To suppress all the TensorFlow warnings.*

![To suppress all the TensorFlow warnings](../../images/img058.jpg)

*Defining the optimizer and compiling the quantum model.*

![Defining the optimizer and compiling the quantum model](../../images/img059.jpg)

*For, plotting graph between accuracy and validation accuracy.*

![For, plotting graph between accuracy and validation accuracy](../../images/img060.png)

*Making predictions and printing the accuracies.*

![Making predictions and printing the accuracies](../../images/img061.png)

![Making predictions and printing the accuracies](../../images/img062.png)

*Plotting to showcase the accuracies of both the classical and quantum models.*

![Plotting to showcase the accuracies of both the classical and quantum models](../../images/img063.jpg)

**Link for the code:** [*Code Link*](https://colab.research.google.com/drive/1TjqNgD7Pe4w_yBMNoP-hyaCG8kaJL2dy?usp=sharing) *(Time took to run the code: 30-35 min)*

**Link for the graph:** [*Graph*](Graphs.md)

**Link for Dataset:** [*Dataset Link*](https://drive.google.com/drive/folders/130vC0Du3sTsCIvaliM1dnXHNwUzz5JKc?usp=drive_link)

---
*Source: <https://sites.google.com/view/qml4se/m2-quantum-neural-networks/lab>*
