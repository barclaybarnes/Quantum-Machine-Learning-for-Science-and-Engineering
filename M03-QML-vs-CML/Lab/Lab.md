# Lab

## implementation of Logistic regression

*Let's look at the implementation of the Logistic Regression model on Credit Card Dataset.*

*Let's start by installing pennylane, pennylane-qiskit.*

![Let's start by installing pennylane, pennylane-qiskit](../../images/img069.png)

*Import all the required things.*

![Import all the required things](../../images/img070.png)

*Mount Google Drive, so that you can access your files using the path '/content/drive', which corresponds to your Google Drive directory. You can combine it with os functions to list files, read data, and interact with your files stored in Drive. Define the path for the dataset. Scale the data and convert the target to numeric nd split the dataset into train and test.*

![Mount Google Drive, so that you can access your files using the path '/content/drive', which corresponds to…](../../images/img071.png)

*Mounting the Google Drive and accessing the dataset from the Google Drive.*

*These are the steps to mount the Google Drive through code.*

*First Upload the dataset into the Drive and make note of the dataset path.*

*When you run the above code cell this particular pop-up will appear. Click "Connect to Google Drive".*

![When you run the above code cell this particular pop-up will appear](../../images/img072.png)

*Then select the Google Drive account in which the dataset is uploaded.*

![Then select the Google Drive account in which the dataset is uploaded](../../images/img073.png)

*Select "Continue"*

![Select "Continue"](../../images/img074.png)

*Select "Continue" and the drive will be mounted.*

![Select "Continue" and the drive will be mounted](../../images/img075.png)

*Training and evaluating the classical logistic regression model.*

![Training and evaluating the classical logistic regression model](../../images/img076.jpg)

*Preprocessing data again for the Quantum Logistic Regression. Scaling the features and applying PCA.*

![Preprocessing data again for the Quantum Logistic Regression](../../images/img077.png)

*Defining the quantum device, feature map, and ansatz.*

![Defining the quantum device, feature map, and ansatz](../../images/img078.png)

*Defining the QLR circuit by combining the feature map and ansatz (imitates LR in the QLR circuit), the Loss function, and the Adam optimizer.*

![Defining the QLR circuit by combining the feature map and ansatz (imitates LR in the QLR circuit), the Loss…](../../images/img079.png)

*Training the model, testing it, and printing the accuracy, tqdm is used for showing the training progress bar to get a better idea.*

![Training the model, testing it, and printing the accuracy, tqdm is used for showing the training progress bar…](../../images/img080.png)

*Plotting graph to show the accuracies between the classical and quantum models.*

![Plotting graph to show the accuracies between the classical and quantum models](../../images/img081.png)

**Accuracies (for the creditcard dataset):**

![Accuracies (for the creditcard dataset)](../../images/img082.png)

**Link for the code:** [**Code Link**](https://colab.research.google.com/drive/1uchnPpV-2pKPSx2_VEq5Tp8NmhM4qmLl?usp=sharing)**(Time took to run the code: 35-45 min) Link for Dataset:** [**Dataset Link**](https://drive.google.com/drive/folders/1SevSUP8v7aw42joXj2h_WdYORZaMAb_n?usp=drive_link)

[**QML vs CML**](QML-VS-CML.md)

---
*Source: <https://sites.google.com/view/qml4se/m3-qml-vs-cml/lab>*
