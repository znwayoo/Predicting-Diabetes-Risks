import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report, confusion_matrix

def skl_metrics(y_test, y_pred, model_name = "Model"):
    """
    Function to evaluate classification models and plot confusion matrix.

    Parameters:
    y_test (array-like): True labels
    y_pred (array-like): Predicted labels
    model_name (str): Name of the model for labeling plots

    Returns:
    None
    """
    print(f"\n{model_name} Performance Metrics:")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.2f}")
    print(f"Precision Score: {precision_score(y_test, y_pred):.2f}")
    print(f"Recall Score: {recall_score(y_test, y_pred):.2f}")
    print(f"F1 Score: {f1_score(y_test, y_pred):.2f}")
    print(f"ROC AUC Score: {roc_auc_score(y_test, y_pred):.2f}")

    print("\nClassification Report:\n", classification_report(y_test, y_pred))

    cm = confusion_matrix(y_test, y_pred)
    print(cm)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['No Diabetes (0)', 'Diabetes (1)'], 
                yticklabels=['No Diabetes (0)', 'Diabetes (1)'])
    plt.title(f'Confusion Matrix - {model_name}')
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.show()