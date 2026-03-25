import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
from dataset import process_data
from models import get_svm_model, get_nn_model

def plot_confusion_matrix(cm, title):
    plt.figure(figsize=(4,4))
    plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title(title)
    tick_marks = np.arange(2)
    plt.xticks(tick_marks, ["ham(0)", "spam(1)"])
    plt.yticks(tick_marks, ["ham(0)", "spam(1)"])
    plt.xlabel("Predicted")
    plt.ylabel("True")

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center", 
                     color="white" if cm[i, j] > cm.max()/2 else "black")
    plt.tight_layout()
    plt.show(block=False)

def main():
    # 1. Load and process data
    print("Loading and preprocessing data...")
    # Change working directory or handle path for SMSSpamCollection
    data_path = "SMSSpamCollection"
    if not os.path.exists(data_path) and os.path.exists("../SMSSpamCollection"):
        data_path = "../SMSSpamCollection"
    
    try:
        X_train_tfidf, X_test_tfidf, y_train, y_test, vectorizer = process_data(data_path)
    except FileNotFoundError:
        print(f"Dataset not found at {data_path}. Please make sure 'SMSSpamCollection' is available.")
        return

    # 2. Train and evaluate SVM
    print("\\n--- Training SVM Model ---")
    svm_model = get_svm_model()
    svm_model.fit(X_train_tfidf, y_train)
    y_pred_svm = svm_model.predict(X_test_tfidf)
    
    cm_svm = confusion_matrix(y_test, y_pred_svm)
    idx_svm = ["SVM (LinearSVC)", accuracy_score(y_test, y_pred_svm), precision_score(y_test, y_pred_svm), 
               recall_score(y_test, y_pred_svm), f1_score(y_test, y_pred_svm)]
    
    print("Accuracy :", idx_svm[1])
    print("Precision:", idx_svm[2])
    print("Recall   :", idx_svm[3])
    print("F1-score :", idx_svm[4])

    # 3. Train and evaluate Neural Network
    print("\\n--- Training Neural Network ---")
    X_train_dense = X_train_tfidf.toarray()
    X_test_dense = X_test_tfidf.toarray()
    
    nn_model = get_nn_model(input_dim=X_train_dense.shape[1])
    history = nn_model.fit(
        X_train_dense, y_train,
        epochs=10,
        batch_size=32,
        validation_split=0.2,
        verbose=1
    )
    
    y_pred_nn_prob = nn_model.predict(X_test_dense)
    y_pred_nn = (y_pred_nn_prob >= 0.5).astype(int).flatten()
    
    cm_nn = confusion_matrix(y_test, y_pred_nn)
    idx_nn = ["Neural Network (MLP)", accuracy_score(y_test, y_pred_nn), precision_score(y_test, y_pred_nn), 
              recall_score(y_test, y_pred_nn), f1_score(y_test, y_pred_nn)]
    
    print("\\n=== NN RESULTS ===")
    print("Accuracy :", idx_nn[1])
    print("Precision:", idx_nn[2])
    print("Recall   :", idx_nn[3])
    print("F1-score :", idx_nn[4])

    # 4. Comparative Table
    print("\\n--- Final Comparative Table ---")
    results = pd.DataFrame([idx_svm[1:], idx_nn[1:]], 
                           columns=["Accuracy", "Precision", "Recall", "F1-score"],
                           index=[idx_svm[0], idx_nn[0]])
    print(results)

    # 5. Plots
    plot_confusion_matrix(cm_svm, "Confusion Matrix - SVM")
    plot_confusion_matrix(cm_nn, "Confusion Matrix - Neural Network")
    
    plt.figure(figsize=(6,4))
    plt.plot(history.history["loss"], label="train loss")
    plt.plot(history.history["val_loss"], label="val loss")
    plt.title("Loss per epoch (NN)")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.show(block=False)

    plt.figure(figsize=(6,4))
    plt.plot(history.history["accuracy"], label="train acc")
    plt.plot(history.history["val_accuracy"], label="val acc")
    plt.title("Accuracy per epoch (NN)")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    
    print("\\nClose all plots to exit the script.")
    plt.show()

if __name__ == "__main__":
    main()
