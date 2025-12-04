# this file will be used to explore the historics.csv file and plot some graphs to analyze the results and compare models
import pandas as pd
import matplotlib.pyplot as plt
import json
import numpy as np
import os

# Load the CSV file
log_path = os.path.join("log", "historics.csv")
data = pd.read_csv(log_path, header=None, names=["timestamp", "model", "hyperparams", "test_RMSE", "test_accuracy"])
#data['hyperparams'] = data['hyperparams'].apply(json.loads)
data['test_RMSE'] = pd.to_numeric(data['test_RMSE'], errors='coerce')
data['test_accuracy'] = pd.to_numeric(data['test_accuracy'], errors='coerce')
data['model'] = data['model'].apply(lambda x: x.split("::")[-1])  # Extract model name
#data['k'] = data['hyperparams'].apply(lambda x: x.get('k', np.nan))
#data['lambda'] = data['hyperparams'].apply(lambda x: x.get('lambda_', np.nan))
#data['mu'] = data['hyperparams'].apply(lambda x: x.get('mu', np.nan))
#data['n_epochs'] = data['hyperparams'].apply(lambda x: x.get('n_epochs', np.nan))
#data['lr'] = data['hyperparams'].apply(lambda x: x.get('lr', np.nan))
#data['n_iters'] = data['hyperparams'].apply(lambda x: x.get('n_iters', np.nan))
data['model'] = data['model'].astype('category')
data['timestamp'] = pd.to_datetime(data['timestamp'])
data = data.sort_values(by='timestamp')

# first rows
print(data.head())



# Plot historics of RMSE and accuracy for each model, x axis is the index of the run
# one color per model, one line per model
# timestamp 
plt.figure(figsize=(14, 6))
plt.subplot(1, 2, 1)
for model, group in data.groupby('model'):
    plt.plot(group.index, group['test_RMSE'], marker='o', label=model)
plt.xlabel('Run Index')
plt.ylabel('Test RMSE')
plt.title('Test RMSE over Runs by Model')
plt.legend()
plt.subplot(1, 2, 2)
for model, group in data.groupby('model'):
    plt.plot(group.index, group['test_accuracy'], marker='o', label=model)
plt.xlabel('Run Index')
plt.ylabel('Test Accuracy')
plt.title('Test Accuracy over Runs by Model')
plt.legend()
plt.tight_layout()
plt.show()

# plot RMSE vs accuracy scatter plot, one color per model, with a simple gradient color in the background (low RMSE and high accuracy is better)
# the gradient should go from red (bad) to green (good) and be in the background of the scatter plot
# only one point per model (best result)

plt.figure(figsize=(8, 6))
for model, group in data.groupby('model'):
    best_idx = group['test_RMSE'].idxmin()
    plt.scatter(group.loc[best_idx, 'test_RMSE'], group.loc[best_idx, 'test_accuracy'], label=model, s=300)
plt.xlabel('Test RMSE')
plt.ylabel('Test Accuracy')
plt.title('Best Test RMSE vs Test Accuracy by Model')
plt.legend()

# Create a gradient background
x = np.linspace(data['test_RMSE'].min() - 0.1, data['test_RMSE'].max() + 0.1, 100)
y = np.linspace(data['test_accuracy'].min() - 0.1, data['test_accuracy'].max() + 0.1, 100)
X, Y = np.meshgrid(x, y)
Z = (Y - data['test_accuracy'].min()) / (data['test_accuracy'].max() - data['test_accuracy'].min()) - 3*(X - data['test_RMSE'].min()) / (data['test_RMSE'].max() - data['test_RMSE'].min())
Z = (Z - np.min(Z))/(np.max(Z)-np.min(Z))

plt.contourf(X, Y, Z, levels=100, cmap='RdYlGn', alpha=0.3)
plt.colorbar(label='informative score')
plt.show()
