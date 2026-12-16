# Lab

*In this module, Gaussian Naive Bayes, a hybrid quantum-kernel SVM and a Variational Quantum Classifier (VQC) will be applied to predict whether a road segment needs maintenance. The trained VQC is then run on a real IBM quantum computer.*

The full explanations for each step are in the notebook. Before starting, set up your IBM Quantum account and add your API key and CRN to Colab Secrets: see [IBM Quantum Setup](../M0-Getting-Started-Overview-and-Hello-World-Example/IBM-Quantum-Setup.md).

## 1. Environment Setup

*Install and import the required libraries.*

```python
!pip install -q pennylane scikit-learn matplotlib seaborn
```

```python
# Standard Imports
import numpy as np
import pandas as pd
import time
import warnings
warnings.filterwarnings('ignore')

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns
sns.set_style('whitegrid')

# Scikit-learn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder, MinMaxScaler
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, balanced_accuracy_score, mean_squared_error,
    confusion_matrix, ConfusionMatrixDisplay
)
from sklearn.feature_selection import SequentialFeatureSelector

# PennyLane (Quantum)
import pennylane as qml
from pennylane import numpy as pnp

print('All imports successful.')
```

## 2. Data Loading

*Mount Google Drive and load the pavement condition dataset. Each row is one road segment.*

```python
from google.colab import drive
drive.mount('/content/drive', force_remount=True)

# Update this path to match your Google Drive location
CSV_PATH = '/content/drive/MyDrive/Colab Notebooks/ESC 12 Pavement Dataset.csv'

df = pd.read_csv(CSV_PATH)
print(f'Dataset shape: {df.shape[0]:,} rows × {df.shape[1]} columns')
df.head()
```

*Mounting the Google Drive and accessing the dataset from the Google Drive.*

*These are the steps to mount the Google Drive through code.*

*First upload the dataset (`ESC 12 Pavement Dataset.csv`) into the `Colab Notebooks` folder of your Drive. If you put it somewhere else, update `CSV_PATH` to match.*

*When you run the above code cell this particular pop-up will appear. Click "Connect to Google Drive".*

![When you run the above code cell this particular pop-up will appear](../images/img026.png)

*Then select the Google Drive account in which the dataset is uploaded.*

![Then select the Google Drive account in which the dataset is uploaded](../images/img027.png)

*Select "Continue"*

![Select "Continue"](../images/img028.png)

*Select "Continue" and the drive will be mounted.*

![Select "Continue" and the drive will be mounted](../images/img029.png)

## 3. Exploratory Data Analysis

*Look at summary statistics and feature distributions. The target is `Needs Maintenance` (1 = needs maintenance, 0 = does not).*

```python
# Basic statistics
print('=== Data Types ===')
print(df.dtypes)
print(f'\nMissing values: {df.isnull().sum().sum()}')
print(f'\n=== Summary Statistics ===')
df.describe().round(2)
```

```python
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style('whitegrid')
fig, axes = plt.subplots(1, 2, figsize=(18, 5))

# Encode categorical columns for correlation analysis
df_encoded = df.copy()
le_road = LabelEncoder()
le_asphalt = LabelEncoder()
df_encoded['Road Type'] = le_road.fit_transform(df['Road Type'])
df_encoded['Asphalt Type'] = le_asphalt.fit_transform(df['Asphalt Type'])

# Correlation heatmap
numeric_cols = ['PCI', 'AADT', 'Last Maintenance', 'Average Rainfall', 'Rutting', 'IRI',
                'Road Type', 'Asphalt Type', 'Needs Maintenance']
corr = df_encoded[numeric_cols].corr()
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', center=0, ax=axes[0])
axes[0].set_title('Feature Correlations')

# Target distribution
df['Needs Maintenance'].value_counts().plot(kind='bar', ax=axes[1], color=['#2ecc71', '#e74c3c'])
axes[1].set_title('Target Variable Distribution')
axes[1].set_xticklabels(['No Maintenance (0)', 'Needs Maintenance (1)'], rotation=0)
axes[1].set_ylabel('Count')

plt.tight_layout()
plt.show()

print(f'\nClass distribution:')
print(df['Needs Maintenance'].value_counts())
print(f'\nBalance ratio: {df["Needs Maintenance"].mean():.2%} positive class')
```

## 4. Target Variable

*Check the class balance of the target (roughly 50/50).*

```python
print('Class distribution:')
print(df['Needs Maintenance'].value_counts())
print(f'\nBalance ratio: {df["Needs Maintenance"].mean():.2%} positive class')
```

## 5. Feature Selection

*Each feature becomes one qubit, so forward sequential feature selection with Naive Bayes picks the best 4 features.*

```python
# Prepare all candidate features (encode categoricals)
df_model = df.copy()
le_road = LabelEncoder()
le_asphalt = LabelEncoder()
df_model['Road Type'] = le_road.fit_transform(df_model['Road Type'])
df_model['Asphalt Type'] = le_asphalt.fit_transform(df_model['Asphalt Type'])

CANDIDATE_FEATURES = ['PCI', 'Road Type', 'AADT', 'Asphalt Type',
                       'Last Maintenance', 'Average Rainfall', 'Rutting', 'IRI']

X_all = df_model[CANDIDATE_FEATURES].values
y_all = df_model['Needs Maintenance'].values

# Subsample for SFS (10,000 samples to keep runtime reasonable)
X_sfs, _, y_sfs, _ = train_test_split(
    X_all, y_all, train_size=10000, random_state=42, stratify=y_all
)

# Forward Sequential Feature Selection with GaussianNB
print('Running Forward Sequential Feature Selection...')
print(f'  Candidate features: {CANDIDATE_FEATURES}')
print(f'  Subsample size: {len(X_sfs):,}')
print(f'  Selecting 4 features with 3-fold CV...\n')

sfs = SequentialFeatureSelector(
    GaussianNB(),
    n_features_to_select=4,
    direction='forward',
    cv=3,
    scoring='accuracy'
)

scaler_sfs = StandardScaler()
X_sfs_scaled = scaler_sfs.fit_transform(X_sfs)

sfs.fit(X_sfs_scaled, y_sfs)

# Get selected feature names
selected_mask = sfs.get_support()
FEATURES = [CANDIDATE_FEATURES[i] for i in range(len(CANDIDATE_FEATURES)) if selected_mask[i]]

print(f'Selected features: {FEATURES}')
print(f'\nFeature importance rationale:')
for feat in FEATURES:
    if feat == 'PCI':
        print(f'  PCI             - Pavement Condition Index directly measures surface quality')
    elif feat == 'Rutting':
        print(f'  Rutting          - Rut depth is a primary indicator of structural failure')
    elif feat == 'Average Rainfall':
        print(f'  Average Rainfall - Moisture accelerates pavement deterioration')
    elif feat == 'IRI':
        print(f'  IRI             - Roughness index captures ride quality degradation')
    elif feat == 'Last Maintenance':
        print(f'  Last Maintenance - Time since last repair predicts current condition')
    elif feat == 'AADT':
        print(f'  AADT            - Traffic volume drives wear accumulation')
    elif feat == 'Road Type':
        print(f'  Road Type       - Road classification correlates with design standards')
    elif feat == 'Asphalt Type':
        print(f'  Asphalt Type    - Surface material affects deterioration patterns')
```

```python
TARGET = 'Needs Maintenance'

X = df_model[FEATURES].values
y = df_model[TARGET].values

print(f'Feature matrix shape: {X.shape}')
print(f'Target vector shape:  {y.shape}')
```

## 6. Preprocessing

*Hold out 20% for testing and scale the features to [0, π] so they can be used as qubit rotation angles.*

```python
X_train_full, X_test, y_train_full, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = MinMaxScaler(feature_range=(0, np.pi))
X_train_full_scaled = scaler.fit_transform(X_train_full)
X_test_scaled = scaler.transform(X_test)

print(f'Full training set: {X_train_full_scaled.shape[0]:,} samples')
print(f'Test set:          {X_test_scaled.shape[0]:,} samples')
print(f'\nScaled feature ranges (train):')
for i, feat in enumerate(FEATURES):
    print(f'  {feat:20s}: [{X_train_full_scaled[:, i].min():.2f}, {X_train_full_scaled[:, i].max():.2f}]')
```

## 7. Training Subsets

*Quantum simulation is expensive, so the quantum models train on a balanced 800-sample subset and are tested on 1,000 samples. Naive Bayes is also trained on the full set for comparison.*

```python
# Configuration
N_QUANTUM = 800  # Number of training samples for quantum models

# Preserves class balance in the reduced set
X_train_sub, _, y_train_sub, _ = train_test_split(
    X_train_full_scaled, y_train_full,
    train_size=N_QUANTUM,
    random_state=42,
    stratify=y_train_full
)

# Also create a reduced test set for quantum model evaluation
# (evaluating on 210k samples with quantum circuits is impractical)
N_TEST_QUANTUM = 1000
X_test_sub, _, y_test_sub, _ = train_test_split(
    X_test_scaled, y_test,
    train_size=N_TEST_QUANTUM,
    random_state=42,
    stratify=y_test
)

print(f'Full training set:    {X_train_full_scaled.shape[0]:,} samples '
      f'(class balance: {y_train_full.mean():.2%} positive)')
print(f'Reduced training set: {X_train_sub.shape[0]} samples '
      f'(class balance: {y_train_sub.mean():.2%} positive)')
print(f'Full test set:        {X_test_scaled.shape[0]:,} samples '
      f'(class balance: {y_test.mean():.2%} positive)')
print(f'Reduced test set:     {X_test_sub.shape[0]:,} samples '
      f'(class balance: {y_test_sub.mean():.2%} positive)')
```

## 8. Evaluation Framework

*Define the metrics used to compare every model: accuracy, precision, recall, F1, AUC-ROC, balanced accuracy, MSE, and training and inference time.*

```python
def compute_metrics(y_true, y_pred, y_prob, train_time, infer_time, n_params, n_train):
    """
    Compute a standardized dictionary of metrics for any model.

    Parameters
    ----------
    y_true     : array - true labels
    y_pred     : array - predicted labels
    y_prob     : array or None - predicted probabilities for class 1 (needed for AUC-ROC)
    train_time : float - training wall-clock time in seconds
    infer_time : float - inference wall-clock time in seconds
    n_params   : int   - number of trainable parameters
    n_train    : int   - number of training samples used

    Returns
    -------
    dict with all metrics
    """
    metrics = {
        'Accuracy':           accuracy_score(y_true, y_pred),
        'Precision':          precision_score(y_true, y_pred),
        'Recall':             recall_score(y_true, y_pred),
        'F1 Score':           f1_score(y_true, y_pred),
        'Balanced Accuracy':  balanced_accuracy_score(y_true, y_pred),
        'MSE':                mean_squared_error(y_true, y_pred),
        'Training Time (s)':  round(train_time, 4),
        'Inference Time (s)': round(infer_time, 4),
        'Parameters':         n_params,
        'Training Samples':   n_train,
    }
    if y_prob is not None:
        metrics['AUC-ROC'] = roc_auc_score(y_true, y_prob)
    else:
        metrics['AUC-ROC'] = None
    return metrics

print('Helper function defined.')
```

## 9. Model 1: Classical Naive Bayes

*Train Gaussian Naive Bayes on the full training set and on the 800-sample subset.*

```python
# Classical Naive Bayes on FULL training data
print(f'Training Classical Naive Bayes on FULL data ({X_train_full_scaled.shape[0]:,} samples)...')

clf_full = GaussianNB()

start = time.time()
clf_full.fit(X_train_full_scaled, y_train_full)
train_time_full = time.time() - start

start = time.time()
y_pred_full = clf_full.predict(X_test_scaled)
infer_time_full = time.time() - start

y_prob_full = clf_full.predict_proba(X_test_scaled)[:, 1]

# GNB parameters = means + variances for each feature in each class = 2 * n_features * n_classes
n_params_gnb = clf_full.theta_.size + clf_full.var_.size

metrics_classical_full = compute_metrics(
    y_test, y_pred_full, y_prob_full,
    train_time_full, infer_time_full,
    n_params=n_params_gnb,
    n_train=X_train_full_scaled.shape[0]
)

print(f'Done in {train_time_full:.2f}s - Accuracy: {metrics_classical_full["Accuracy"]:.4f}')
```

```python
# Classical Naive Bayes on REDUCED training data (same size as quantum models)
print(f'Training Classical Naive Bayes on REDUCED data ({N_QUANTUM} samples)...')

clf_sub = GaussianNB()

start = time.time()
clf_sub.fit(X_train_sub, y_train_sub)
train_time_sub = time.time() - start

# Evaluate on the reduced test set (same as quantum models will use)
start = time.time()
y_pred_sub = clf_sub.predict(X_test_sub)
infer_time_sub = time.time() - start

y_prob_sub = clf_sub.predict_proba(X_test_sub)[:, 1]

n_params_gnb_sub = clf_sub.theta_.size + clf_sub.var_.size

metrics_classical_sub = compute_metrics(
    y_test_sub, y_pred_sub, y_prob_sub,
    train_time_sub, infer_time_sub,
    n_params=n_params_gnb_sub,
    n_train=N_QUANTUM
)

print(f'Done in {train_time_sub:.4f}s - Accuracy: {metrics_classical_sub["Accuracy"]:.4f}')
```

## Quantum Machine Learning Components

*Define the shared quantum building blocks: a 4-qubit simulator, angle embedding with CNOT entanglement to encode the features, and StronglyEntanglingLayers as the trainable circuit.*

```python
# Quantum Circuit Components
NUM_QUBITS = 4  # One qubit per feature
NUM_LAYERS = 3  # Depth of the variational ansatz

# Create PennyLane device (simulator)
dev = qml.device('default.qubit', wires=NUM_QUBITS)

# Feature Map (Embedding Circuit)
def feature_map(x):
    """Encode classical data into quantum states using angle embedding + entanglement."""
    qml.AngleEmbedding(x, wires=range(NUM_QUBITS), rotation='Y')
    # Add entanglement layer
    for i in range(NUM_QUBITS - 1):
        qml.CNOT(wires=[i, i + 1])
    qml.CNOT(wires=[NUM_QUBITS - 1, 0])  # Circular entanglement

# Ansatz (Trainable Circuit)
def ansatz(weights):
    """Parameterized circuit with strongly entangling layers."""
    qml.StronglyEntanglingLayers(weights, wires=range(NUM_QUBITS))

# Count parameters
n_params_per_layer = NUM_QUBITS * 3  # 3 rotation angles per qubit per layer
total_vqc_params = NUM_LAYERS * n_params_per_layer

print(f'Number of qubits:     {NUM_QUBITS}')
print(f'Ansatz layers:        {NUM_LAYERS}')
print(f'Params per layer:     {n_params_per_layer}')
print(f'Total VQC parameters: {total_vqc_params}')
```

## 10. Model 2: Hybrid Quantum Kernel + SVM

*Compute a quantum kernel (the overlap between encoded data points) and pass it to a classical SVM.*

```python
# Define the Quantum Kernel Circuit
from sklearn.model_selection import GridSearchCV, StratifiedKFold

@qml.qnode(dev)
def kernel_circuit(x1, x2):
    """Compute the fidelity between two data points in quantum Hilbert space."""
    # Encode first data point
    feature_map(x1)
    # Apply adjoint (inverse) of second data point's encoding
    qml.adjoint(feature_map)(x2)
    # Return probabilities — kernel value is P(all zeros)
    return qml.probs(wires=range(NUM_QUBITS))

def quantum_kernel(X1, X2):
    """Compute the quantum kernel matrix between two sets of data points."""
    n1 = len(X1)
    n2 = len(X2)
    K = np.zeros((n1, n2))
    for i in range(n1):
        for j in range(n2):
            probs = kernel_circuit(X1[i], X2[j])
            K[i, j] = probs[0]  # Probability of measuring |0000⟩
    return K

# Step 1: Compute training kernel matrix (reused if already in this session)
if 'train_kernel' in globals() and train_kernel.shape == (N_QUANTUM, N_QUANTUM):
    print('Step 1/5: Reusing training kernel matrix from this session')
    t1 = globals().get('t1', float('nan'))
else:
    print(f'Step 1/5: Computing training kernel matrix ({N_QUANTUM}×{N_QUANTUM} = {N_QUANTUM**2:,} entries)...')
    start_kernel = time.time()
    train_kernel = quantum_kernel(X_train_sub, X_train_sub)
    t1 = time.time() - start_kernel
    print(f'  Done in {t1:.1f}s')

# Step 2: Compute test kernel matrix (reused if already in this session)
if 'test_kernel' in globals() and test_kernel.shape == (N_TEST_QUANTUM, N_QUANTUM):
    print('Step 2/5: Reusing test kernel matrix from this session')
    t2 = globals().get('t2', float('nan'))
else:
    print(f'Step 2/5: Computing test kernel matrix ({N_TEST_QUANTUM}×{N_QUANTUM} = {N_TEST_QUANTUM * N_QUANTUM:,} entries)...')
    start_test_kernel = time.time()
    test_kernel = quantum_kernel(X_test_sub, X_train_sub)
    t2 = time.time() - start_test_kernel
    print(f'  Done in {t2:.1f}s')

# Step 3: Select C by 5-fold stratified CV on the TRAINING kernel only.
# The test set is never used for model selection (avoids test-set leakage).
print(f'Step 3/5: 5-fold cross-validated search over C (training data only)...')
C_values = np.concatenate([
    np.arange(0.1, 2.0, 0.1),
    np.arange(2, 20, 1),
    np.arange(20, 200, 10)
])
start_search = time.time()
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
search = GridSearchCV(SVC(kernel='precomputed', random_state=42),
                      {'C': C_values}, cv=cv, scoring='accuracy', n_jobs=-1)
search.fit(train_kernel, y_train_sub)        # SVC slices the precomputed kernel per fold
best_C = float(search.best_params_['C'])
search_time_hybrid = time.time() - start_search
print(f'  Best C: {best_C:.3f} (mean CV accuracy: {search.best_score_:.4f})')

# Step 4: Train final model with best C
print(f'Step 4/5: Training final Hybrid SVM with C={best_C:.3f}...')
start_fit = time.time()
clf_hybrid = SVC(kernel='precomputed', C=best_C, probability=True, random_state=42)
clf_hybrid.fit(train_kernel, y_train_sub)
fit_time_hybrid = time.time() - start_fit
# Training time = training-kernel construction + final fit
# (excludes test-kernel evaluation, an inference cost, and the C search, a model-selection cost)
train_time_hybrid = t1 + fit_time_hybrid
print(f'  Done in {fit_time_hybrid:.1f}s')

# Step 5: Predict (inference time includes the test kernel)
print(f'Step 5/5: Predicting on test set...')
start_infer = time.time()
y_pred_hybrid = clf_hybrid.predict(test_kernel)
y_prob_hybrid = clf_hybrid.predict_proba(test_kernel)[:, 1]
infer_time_hybrid = t2 + (time.time() - start_infer)
print(f'  Done in {time.time() - start_infer:.1f}s')

metrics_hybrid = compute_metrics(
    y_test_sub, y_pred_hybrid, y_prob_hybrid,
    train_time_hybrid, infer_time_hybrid,
    n_params=NUM_QUBITS,  # Feature map parameters
    n_train=N_QUANTUM
)

print(f'\nHybrid Quantum Kernel SVM complete - Accuracy: {metrics_hybrid["Accuracy"]:.4f}')
print(f'(C search took {search_time_hybrid:.1f}s - reported separately, not in training time)')
```

## 11. Model 3: Quantum VQC

*Train the fully quantum classifier with the Nesterov momentum optimizer and plot its convergence (about 5–6 minutes).*

```python
# Define the VQC Circuit
@qml.qnode(dev, interface='autograd')
def vqc_circuit(weights, x):
    """Variational quantum classifier circuit."""
    feature_map(x)
    ansatz(weights)
    return qml.expval(qml.PauliZ(0))

def vqc_predict_single(weights, x):
    """Predict class for a single sample. Returns 0 or 1."""
    expectation = vqc_circuit(weights, x)
    return 1 if expectation > 0 else 0

def vqc_predict(weights, X):
    """Predict classes for multiple samples."""
    return np.array([vqc_predict_single(weights, x) for x in X])

def vqc_cost(weights, X, y):
    """Cost function: mean squared error between predictions and labels."""
    labels = 2 * y - 1
    loss = 0.0
    for i in range(len(X)):
        pred = vqc_circuit(weights, X[i])
        loss = loss + (pred - labels[i]) ** 2
    return loss / len(X)

# Initialize weights
np.random.seed(42)
weights_shape = qml.StronglyEntanglingLayers.shape(n_layers=NUM_LAYERS, n_wires=NUM_QUBITS)
initial_weights = pnp.array(np.random.uniform(0, 2 * np.pi, size=weights_shape), requires_grad=True)

# Training configuration
N_EPOCHS = 100
BATCH_SIZE = 50
opt = qml.NesterovMomentumOptimizer(stepsize=0.3)

# Training loop
loss_history = []
weights = initial_weights.copy()

print(f'Training Quantum VQC on {N_QUANTUM} samples...')
print(f'  Optimizer: NesterovMomentum, epochs={N_EPOCHS}, batch_size={BATCH_SIZE}')
print(f'  Ansatz: StronglyEntanglingLayers, layers={NUM_LAYERS}')
print(f'  Total trainable parameters: {total_vqc_params}')
print('  This may take 10-20 minutes...\n')

start_train = time.time()

for epoch in range(N_EPOCHS):
    batch_idx = np.random.choice(len(X_train_sub), size=BATCH_SIZE, replace=False)
    X_batch = pnp.array(X_train_sub[batch_idx], requires_grad=False)
    y_batch = pnp.array(y_train_sub[batch_idx], requires_grad=False)

    weights, cost_val = opt.step_and_cost(lambda w: vqc_cost(w, X_batch, y_batch), weights)

    # Safely extract the float value from deeply nested autograd boxes
    val = cost_val
    if hasattr(val, 'numpy'):
        val = val.numpy()
    if hasattr(val, '_value'):
        val = val._value
    cost_val_float = float(np.array(val))

    loss_history.append(cost_val_float)

    if (epoch + 1) % 10 == 0:
        eval_preds = vqc_predict(weights, X_train_sub[:100])
        eval_acc = accuracy_score(y_train_sub[:100], eval_preds)
        print(f'  Epoch {epoch + 1:3d}/{N_EPOCHS}: loss = {cost_val_float:.4f}, train_acc = {eval_acc:.3f}', flush=True)

train_time_quantum = time.time() - start_train

# Inference
print(f'\nRunning inference on {N_TEST_QUANTUM} test samples...')
start_infer = time.time()
y_pred_quantum = vqc_predict(weights, X_test_sub)
infer_time_quantum = time.time() - start_infer

y_prob_quantum = None

metrics_quantum = compute_metrics(
    y_test_sub, y_pred_quantum, y_prob_quantum,
    train_time_quantum, infer_time_quantum,
    n_params=total_vqc_params,
    n_train=N_QUANTUM
)

print(f'\nDone in {train_time_quantum:.1f}s - Accuracy: {metrics_quantum["Accuracy"]:.4f}')
```

```python
# ── Convergence Plot ──
plt.figure(figsize=(10, 5))
plt.plot(loss_history, linewidth=1.5, color='#6c5ce7')
plt.title('Quantum VQC Training Convergence', fontsize=14)
plt.xlabel('Epoch')
plt.ylabel('Loss (MSE)')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

print(f'Initial loss: {loss_history[0]:.4f}')
print(f'Final loss:   {loss_history[-1]:.4f}')
print(f'Improvement:  {loss_history[0] - loss_history[-1]:.4f}')
```

## 12. Final Comparison

*Compare all models in a table and a chart.*

```python
# Build comparison DataFrame
comparison = pd.DataFrame({
    f'Classical GNB\n(n={X_train_full_scaled.shape[0]:,})': metrics_classical_full,
    f'Classical GNB\n(n={N_QUANTUM})': metrics_classical_sub,
    f'Hybrid QK-SVM\n(n={N_QUANTUM})':  metrics_hybrid,
    f'Quantum VQC\n(n={N_QUANTUM})':   metrics_quantum,
})

print('=' * 80)
print('                      MODEL COMPARISON SUMMARY')
print('=' * 80)
comparison
```

```python
import matplotlib.pyplot as plt
import seaborn as sns

plot_data = comparison.transpose()
plot_data = plot_data[['Accuracy']]
plot_data.index = [idx.replace('\n', ' ') for idx in plot_data.index]

plt.figure(figsize=(10, 6))
bars = plt.bar(range(len(plot_data)), plot_data['Accuracy'].values,
               color=['#2ecc71', '#3498db', '#9b59b6', '#e74c3c'])
plt.title('Accuracy Comparison of Models', fontsize=16)
plt.xlabel('Model', fontsize=12)
plt.ylabel('Accuracy Score', fontsize=12)
plt.ylim(0.5, 1.0)
plt.xticks(range(len(plot_data)), plot_data.index, rotation=15, ha='right')

for bar, acc in zip(bars, plot_data['Accuracy'].values):
    plt.text(bar.get_x() + bar.get_width() / 2, acc + 0.01,
             f'{acc:.3f}', ha='center', fontsize=11, fontweight='bold')

plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()
```

## 13. Scalability Insight

*Measure how much Naive Bayes gains from the full dataset versus the 800-sample subset.*

```python
# Scalability comparison
acc_full = metrics_classical_full['Accuracy']
acc_sub  = metrics_classical_sub['Accuracy']
acc_hybrid = metrics_hybrid['Accuracy']
acc_quantum = metrics_quantum['Accuracy']

print('SCALABILITY ANALYSIS')
print('=' * 60)
print(f'\nClassical GNB accuracy with {X_train_full_scaled.shape[0]:,} samples: {acc_full:.4f}')
print(f'Classical GNB accuracy with {N_QUANTUM} samples:  {acc_sub:.4f}')
print(f'  → Accuracy change from reducing data: {acc_sub - acc_full:+.4f}')
print(f'\nFair comparison (all at {N_QUANTUM} samples):')
print(f'  Classical GNB:       {acc_sub:.4f}')
print(f'  Hybrid QK-SVM:       {acc_hybrid:.4f} ({acc_hybrid - acc_sub:+.4f} vs classical)')
print(f'  Quantum VQC:         {acc_quantum:.4f} ({acc_quantum - acc_sub:+.4f} vs classical)')
print(f'\nTraining time comparison ({N_QUANTUM} samples):')
print(f'  Classical GNB:       {metrics_classical_sub["Training Time (s)"]:.4f}s')
print(f'  Hybrid QK-SVM:       {metrics_hybrid["Training Time (s)"]:.1f}s '
      f'({metrics_hybrid["Training Time (s)"] / max(metrics_classical_sub["Training Time (s)"], 0.001):.0f}× slower)')
print(f'  Quantum VQC:         {metrics_quantum["Training Time (s)"]:.1f}s '
      f'({metrics_quantum["Training Time (s)"] / max(metrics_classical_sub["Training Time (s)"], 0.001):.0f}× slower)')
```

## 14. Running the Trained VQC on Real IBM Quantum Hardware

*Rebuild the trained VQC in Qiskit, check it matches the PennyLane predictions, then send all 1,000 test points to an IBM quantum processor as one job (about 4–5 QPU minutes).*

```python
!pip install -q qiskit qiskit-ibm-runtime
```

```python
# Save trained weights and build the equivalent Qiskit circuit
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import SparsePauliOp
from qiskit.primitives import StatevectorEstimator

trained_weights = np.array(weights, dtype=float)          # shape (NUM_LAYERS, NUM_QUBITS, 3)
np.save('/content/drive/MyDrive/Colab Notebooks/m4_vqc_weights.npy', trained_weights)

def build_vqc_qiskit(w):
    """Qiskit copy of feature_map + StronglyEntanglingLayers with fixed trained weights."""
    x = ParameterVector('x', NUM_QUBITS)
    qc = QuantumCircuit(NUM_QUBITS)
    # Feature map: AngleEmbedding (RY) + circular CNOT ring
    for i in range(NUM_QUBITS):
        qc.ry(x[i], i)
    for i in range(NUM_QUBITS - 1):
        qc.cx(i, i + 1)
    qc.cx(NUM_QUBITS - 1, 0)
    # Ansatz: StronglyEntanglingLayers (Rot = RZ(phi) -> RY(theta) -> RZ(omega))
    for l in range(w.shape[0]):
        for i in range(NUM_QUBITS):
            phi, theta, omega = w[l, i]
            qc.rz(phi, i); qc.ry(theta, i); qc.rz(omega, i)
        r = (l % (NUM_QUBITS - 1)) + 1                    # PennyLane default ranges
        for i in range(NUM_QUBITS):
            qc.cx(i, (i + r) % NUM_QUBITS)
    return qc

vqc_qiskit = build_vqc_qiskit(trained_weights)
observable = SparsePauliOp('I' * (NUM_QUBITS - 1) + 'Z')  # Z on qubit 0 (Qiskit is little-endian)

# Sanity check on the exact simulator: must match the PennyLane predictions
ev_sim = StatevectorEstimator().run([(vqc_qiskit, observable, X_test_sub)]).result()[0].data.evs
y_pred_qiskit_sim = (ev_sim > 0).astype(int)
match = (y_pred_qiskit_sim == y_pred_quantum).mean()
print(f'Qiskit vs PennyLane prediction agreement: {match:.2%}')
print(f'Qiskit simulator accuracy: {accuracy_score(y_test_sub, y_pred_qiskit_sim):.4f}')
assert match == 1.0, 'Circuits disagree - do not submit to hardware'
print(vqc_qiskit.draw('text', fold=-1))
```

```python
# Connect to IBM Quantum and transpile for backend
from google.colab import userdata
from qiskit_ibm_runtime import QiskitRuntimeService, EstimatorV2 as Estimator
from qiskit.transpiler import generate_preset_pass_manager

service = QiskitRuntimeService(
    channel='ibm_quantum_platform',
    token=userdata.get('IBM_QUANTUM_TOKEN'),
    instance=userdata.get('IBM_QUANTUM_CRN'),
)
backend = service.least_busy(operational=True, simulator=False, min_num_qubits=NUM_QUBITS)
print(f'Backend: {backend.name}')

pm = generate_preset_pass_manager(backend=backend, optimization_level=3)
isa_circuit = pm.run(vqc_qiskit)
isa_observable = observable.apply_layout(isa_circuit.layout)

ops = isa_circuit.count_ops()
two_q = sum(v for k, v in ops.items() if k in ('cz', 'ecr', 'cx'))
print(f'Transpiled gate counts: {dict(ops)}')
print(f'Two-qubit gates after routing: {two_q} (logical circuit: 16)')
print(f'Transpiled depth: {isa_circuit.depth()}')
```

```python
import numpy as np
gate = next(g for g in ('cz', 'ecr', 'cx') if g in backend.target.operation_names)
errs = [p.error for p in backend.target[gate].values() if p is not None and p.error is not None]
print(f'{backend.name}: median {gate} error = {np.median(errs):.4%}')
```

```python
# Submit ONE job: 1,000 test points x 1,000 shots (~4-5 QPU minutes)
SHOTS = 1000

estimator = Estimator(mode=backend)
estimator.options.default_shots = SHOTS
estimator.options.resilience_level = 0   # raw results; set to 1 for readout error mitigation (adds overhead)

job = estimator.run([(isa_circuit, isa_observable, X_test_sub)])
print(f'Job ID: {job.job_id()}  <-- save this')
print(f'Status: {job.status()}')
```

```python
# Retrieve results (works later too: set JOB_ID and rerun this cell after reconnecting the service)
JOB_ID = job.job_id()                     # or paste a saved job ID string here
hw_job = service.job(JOB_ID)
result = hw_job.result()

ev_hw = result[0].data.evs
y_pred_hw = (ev_hw > 0).astype(int)
qpu_seconds = hw_job.usage()              # QPU time billed for this job

metrics_hw = {
    'Accuracy':          accuracy_score(y_test_sub, y_pred_hw),
    'Precision':         precision_score(y_test_sub, y_pred_hw),
    'Recall':            recall_score(y_test_sub, y_pred_hw),
    'F1 Score':          f1_score(y_test_sub, y_pred_hw),
    'Balanced Accuracy': balanced_accuracy_score(y_test_sub, y_pred_hw),
}
sim_vs_hw = pd.DataFrame({
    'VQC (simulator)':      {k: metrics_quantum[k] for k in metrics_hw},
    f'VQC ({backend.name})': metrics_hw,
})
print(f'QPU usage: {qpu_seconds} s')
print(f'Prediction agreement simulator vs hardware: {(y_pred_hw == y_pred_quantum).mean():.2%}')
sim_vs_hw.round(4)
```

## 15. Five-Way Comparison: Simulator vs. Real Hardware

*Score every model, including the hardware run, on the same 1,000-sample test set.*

```python
# Five-way comparison on the SAME 1,000-sample test set
# Classical full is re-scored on X_test_sub so every bar uses identical test data.
import matplotlib.pyplot as plt

def _wilson(k, n, z=1.96):
    p, d = k / n, 1 + z**2 / n
    c, half = p + z**2 / (2 * n), z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
    return (c - half) / d, (c + half) / d

def _scores(y_true, y_pred, y_prob):
    k = int((y_pred == y_true).sum())
    lo, hi = _wilson(k, len(y_true))
    return {'Accuracy': accuracy_score(y_true, y_pred),
            'Balanced Accuracy': balanced_accuracy_score(y_true, y_pred),
            'F1 Score': f1_score(y_true, y_pred, zero_division=0),
            'AUC-ROC': roc_auc_score(y_true, y_prob),
            'Acc_lo': lo, 'Acc_hi': hi}

# VQC "probability" of class 1 from <Z0> (class 1 when <Z0> > 0)
runs = {
    'Classical\nsub':  (clf_sub.predict(X_test_sub),  clf_sub.predict_proba(X_test_sub)[:, 1]),
    'Classical\nfull': (clf_full.predict(X_test_sub), clf_full.predict_proba(X_test_sub)[:, 1]),
    'Hybrid\nQK-SVM':  (y_pred_hybrid, y_prob_hybrid),
    'VQC\nsimulator':  (y_pred_qiskit_sim, (1 + ev_sim) / 2),
    'VQC\nIBM QPU':    (y_pred_hw, (1 + ev_hw) / 2),
}
five = pd.DataFrame({name: _scores(y_test_sub, np.asarray(yp).astype(int), pr)
                     for name, (yp, pr) in runs.items()}).T

COLORS  = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4']
INK, INK2, GRID = '#1f1f1e', '#5c5b57', '#e4e3df'
panels = [('Accuracy', 'Accuracy (95% Wilson CI)'), ('Balanced Accuracy', 'Balanced accuracy'),
          ('F1 Score', 'F1 score'), ('AUC-ROC', 'AUC-ROC')]

fig, axes = plt.subplots(2, 2, figsize=(13, 9.5), sharey=True)
axes = axes.ravel()
x = np.arange(len(five))
for ax, (col, title) in zip(axes, panels):
    vals = five[col].astype(float).values
    ax.bar(x, vals, width=0.62, color=COLORS, edgecolor='white', linewidth=2, zorder=2)
    tops = vals.copy()
    if col == 'Accuracy':
        lo, hi = five['Acc_lo'].values, five['Acc_hi'].values
        ax.errorbar(x, vals, yerr=np.vstack([vals - lo, hi - vals]), fmt='none',
                    ecolor=INK, elinewidth=1.2, capsize=4, zorder=3)
        tops = hi
    for i, v in enumerate(vals):
        ax.text(i, tops[i] + 0.02, f'{v:.3f}', ha='center', va='bottom', fontsize=9, color=INK)
    ax.set_title(title, fontsize=12, color=INK, loc='left')
    ax.set_xticks(x)
    ax.set_xticklabels(five.index, fontsize=10, color=INK2)
    ax.set_ylim(0, 1.12)
    ax.grid(axis='y', color=GRID, linewidth=0.8, zorder=0)
    ax.tick_params(axis='y', colors=INK2, labelsize=9)
    ax.tick_params(axis='x', length=0)
    for s in ('top', 'right', 'left'):
        ax.spines[s].set_visible(False)
    ax.spines['bottom'].set_color(GRID)

for a in (axes[0], axes[2]):
    a.set_ylabel(f'Score on test subset (n={len(y_test_sub):,})', color=INK2)
title = (f'Road maintenance: classical vs. hybrid vs. VQC '
         f'(simulator and {backend.name})')
fig.suptitle(title, fontsize=14, color=INK, x=0.01, ha='left')
note = (f'Training samples: Classical full = {X_train_full_scaled.shape[0]:,}; all other models = {N_QUANTUM}. '
        'VQC simulator and IBM QPU use identical trained weights.')
fig.text(0.01, 0.005, note, fontsize=9, color=INK2)
plt.tight_layout(rect=(0, 0.02, 1, 1))
plt.savefig('/content/drive/MyDrive/Colab Notebooks/m4_five_way_comparison.png', dpi=200, bbox_inches='tight')
plt.show()

five.drop(columns=['Acc_lo', 'Acc_hi']).round(4)
```

*Code Link:* [*Code*](https://colab.research.google.com/drive/1NWJpxYsbKGfar8REnlxzPclIKkiwQbmY?usp=sharing)

*Dataset Link:* [*Dataset*](https://drive.google.com/drive/folders/1Y6Ai-oJlV6f0nhxEu6HrFZHAigIbROXG?usp=drive_link)
