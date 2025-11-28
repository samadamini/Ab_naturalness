import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import r2_score, classification_report
from scipy.stats import pearsonr
import os


def evaluate_and_plot_regression(model_name, y_test, y_pred, output_dir="mlruns_prediction", fig_plot=True, target="PSR"):

    # Calculate R^2 and Pearson correlation
    r2 = r2_score(y_test, y_pred)
    pearson_corr, _ = pearsonr(y_test, y_pred)
    print(f"{model_name} Metrics: R^2={r2:.3f}, Pearson={pearson_corr:.3f}")

    # Create binary classification based on the threshold
    if target == "PSR":
        threshold = 0.33
    elif target == "HIC":
        threshold = 10.5
    elif target == "ACSINS":
        threshold = 5.0
    else:
        raise ValueError("Target must be either PSR or HIC or ACSINS")
    y_test_binary = (y_test >= threshold).astype(int)
    y_pred_binary = (y_pred >= threshold).astype(int)

    # Classification report
    report = classification_report(y_test_binary, y_pred_binary, output_dict=True, zero_division=0)
    print(f"{model_name} Classification Report (Threshold={threshold}):")
    print(classification_report(y_test_binary, y_pred_binary, zero_division=0))

    if fig_plot:
        # Scatter plot with binary regions
        plt.figure(figsize=(8, 6))

        # Correct Predictions: Both y_pred and y_test are either above or below the threshold
        correct = ((y_test <= threshold) & (y_pred <= threshold)) | ((y_test > threshold) & (y_pred > threshold))

        # Incorrect Predictions: All other cases
        incorrect = ~correct

        # Define dynamic text positions based on data range
        x_min, x_max = np.min(y_test), np.max(y_test)
        y_min, y_max = np.min(y_pred), np.max(y_pred)

        x_range = x_max - x_min
        y_range = y_max - y_min

        # Position text relative to the data range
        correct_text_x =  threshold + 0.2 * threshold  # 75% of x range #x_min + 0.75 * x_range  # 75% of x range
        incorrect_text_x = x_min + 0.05 * x_range  # 5% of x range
        text_y = y_min + 0.9 * y_range  # 90% of y range

        # Create scatter plot
        plt.scatter(y_test[correct], y_pred[correct], c='limegreen', alpha=0.7, edgecolors='black')
        plt.scatter(y_test[incorrect], y_pred[incorrect], c='orangered', alpha=0.7, edgecolors='black')
        plt.text(correct_text_x, text_y, f'{np.sum(correct)}', color='green', fontsize=18, fontweight= "bold", ha='center', va='center')
        plt.text(incorrect_text_x, text_y, f'{np.sum(incorrect)}', color='red', fontsize=18, fontweight= "bold", ha='center', va='center')

        plt.axhline(y=threshold, color='blue', linestyle='--')
        plt.axvline(x=threshold, color='blue', linestyle='--')
        # plt.plot([min(y_test), max(y_test)], [min(y_test), max(y_test)], color='red', linestyle='--', label='Ideal Fit')

        plt.title(f'{model_name} Regression: {target}')
        plt.xlabel('Experimental Values (y_test)')
        plt.ylabel('Predicted Values (y_pred)')
        plt.legend()
        plt.grid(True)

        # Add R^2 and Pearson to the plot
        plt.text(0.75, 0.95, f'$R^2$: {r2:.3f}\nPearson: {pearson_corr:.3f}\nAccuracy: {report["accuracy"]:.3f}',
                 transform=plt.gca().transAxes, fontsize=12, verticalalignment='top',
                 bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))


        # Save the plot
        os.makedirs(f"{output_dir}", exist_ok=True)
        plot_path = f"{output_dir}/{model_name}_regression_plot.png"
        plt.savefig(plot_path)
        print(f"Plot saved to {plot_path}")

    return report
