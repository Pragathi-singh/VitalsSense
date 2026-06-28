"""Model evaluation and visualization"""
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Tuple
import json
from scipy import stats

from src.logger import get_logger

logger = get_logger(__name__)


class ModelEvaluator:
    """Comprehensive model evaluation"""
    
    def __init__(self, output_dir: str = 'graphs'):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Setup plotting style
        sns.set_style("whitegrid")
        plt.rcParams['figure.figsize'] = (12, 8)
    
    def compute_metrics(
        self,
        predictions: np.ndarray,
        ground_truth: np.ndarray
    ) -> Dict:
        """
        Compute comprehensive evaluation metrics.
        
        Returns: {
            'mae': float,
            'rmse': float,
            'r2': float,
            'pearson': float,
            'mape': float
        }
        """
        mae = np.mean(np.abs(predictions - ground_truth))
        rmse = np.sqrt(np.mean((predictions - ground_truth) ** 2))
        
        # R²
        ss_res = np.sum((ground_truth - predictions) ** 2)
        ss_tot = np.sum((ground_truth - np.mean(ground_truth)) ** 2)
        r2 = 1 - (ss_res / (ss_tot + 1e-8))
        
        # Pearson correlation
        pearson, p_value = stats.pearsonr(predictions, ground_truth)
        
        # MAPE (Mean Absolute Percentage Error)
        mape = np.mean(np.abs((ground_truth - predictions) / (ground_truth + 1e-8))) * 100
        
        metrics = {
            'mae': float(mae),
            'rmse': float(rmse),
            'r2': float(r2),
            'pearson': float(pearson),
            'p_value': float(p_value),
            'mape': float(mape)
        }
        
        return metrics
    
    def plot_actual_vs_predicted(
        self,
        predictions: np.ndarray,
        ground_truth: np.ndarray,
        filename: str = 'actual_vs_predicted.png'
    ):
        """Plot actual vs predicted BPM"""
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # Scatter plot
        ax.scatter(ground_truth, predictions, alpha=0.6, s=100, edgecolors='black')
        
        # Perfect prediction line
        min_val = min(ground_truth.min(), predictions.min())
        max_val = max(ground_truth.max(), predictions.max())
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction')
        
        # Metrics
        metrics = self.compute_metrics(predictions, ground_truth)
        
        ax.set_xlabel('Ground Truth BPM', fontsize=12, fontweight='bold')
        ax.set_ylabel('Predicted BPM', fontsize=12, fontweight='bold')
        ax.set_title('Actual vs Predicted Heart Rate', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Add metrics text
        metrics_text = f"MAE: {metrics['mae']:.2f}\nRMSE: {metrics['rmse']:.2f}\nR²: {metrics['r2']:.3f}"
        ax.text(0.05, 0.95, metrics_text, transform=ax.transAxes,
               verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
               fontsize=10, family='monospace')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / filename, dpi=300, bbox_inches='tight')
        logger.info(f"Saved: {filename}")
        plt.close()
    
    def plot_bland_altman(
        self,
        predictions: np.ndarray,
        ground_truth: np.ndarray,
        filename: str = 'bland_altman.png'
    ):
        """Plot Bland-Altman plot for agreement analysis"""
        mean_values = (predictions + ground_truth) / 2
        differences = predictions - ground_truth
        
        mean_diff = np.mean(differences)
        std_diff = np.std(differences)
        upper_limit = mean_diff + 1.96 * std_diff
        lower_limit = mean_diff - 1.96 * std_diff
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        ax.scatter(mean_values, differences, alpha=0.6, s=100, edgecolors='black')
        ax.axhline(mean_diff, color='blue', linestyle='-', lw=2, label=f'Mean: {mean_diff:.2f}')
        ax.axhline(upper_limit, color='red', linestyle='--', lw=2, label=f'±1.96 SD: {upper_limit:.2f}')
        ax.axhline(lower_limit, color='red', linestyle='--', lw=2, label=f'to {lower_limit:.2f}')
        
        ax.set_xlabel('Mean BPM', fontsize=12, fontweight='bold')
        ax.set_ylabel('Difference (Predicted - Ground Truth)', fontsize=12, fontweight='bold')
        ax.set_title('Bland-Altman Plot', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / filename, dpi=300, bbox_inches='tight')
        logger.info(f"Saved: {filename}")
        plt.close()
    
    def plot_error_distribution(
        self,
        predictions: np.ndarray,
        ground_truth: np.ndarray,
        filename: str = 'error_distribution.png'
    ):
        """Plot error distribution histogram"""
        errors = np.abs(predictions - ground_truth)
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        # Histogram
        ax1.hist(errors, bins=30, edgecolor='black', alpha=0.7)
        ax1.axvline(np.mean(errors), color='red', linestyle='--', lw=2, label=f'Mean: {np.mean(errors):.2f}')
        ax1.axvline(np.median(errors), color='green', linestyle='--', lw=2, label=f'Median: {np.median(errors):.2f}')
        ax1.set_xlabel('Absolute Error (BPM)', fontsize=11, fontweight='bold')
        ax1.set_ylabel('Frequency', fontsize=11, fontweight='bold')
        ax1.set_title('Error Distribution', fontsize=12, fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Box plot
        ax2.boxplot([errors], labels=['Prediction Error'])
        ax2.set_ylabel('Absolute Error (BPM)', fontsize=11, fontweight='bold')
        ax2.set_title('Error Box Plot', fontsize=12, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / filename, dpi=300, bbox_inches='tight')
        logger.info(f"Saved: {filename}")
        plt.close()
    
    def plot_prediction_stability(
        self,
        predictions_sequence: List[float],
        ground_truth: float,
        filename: str = 'prediction_stability.png'
    ):
        """Plot temporal stability of predictions"""
        frames = np.arange(len(predictions_sequence))
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        ax.plot(frames, predictions_sequence, 'b-', alpha=0.7, label='Predictions', linewidth=2)
        ax.axhline(ground_truth, color='red', linestyle='--', lw=2, label=f'Ground Truth: {ground_truth:.1f}')
        
        # Fill confidence region
        mean_pred = np.mean(predictions_sequence)
        std_pred = np.std(predictions_sequence)
        ax.fill_between(frames, mean_pred - std_pred, mean_pred + std_pred, alpha=0.2, label='±1 SD')
        
        ax.set_xlabel('Frame Index', fontsize=12, fontweight='bold')
        ax.set_ylabel('BPM', fontsize=12, fontweight='bold')
        ax.set_title('Prediction Stability Over Time', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / filename, dpi=300, bbox_inches='tight')
        logger.info(f"Saved: {filename}")
        plt.close()
    
    def plot_correlation_heatmap(
        self,
        predictions: np.ndarray,
        ground_truth: np.ndarray,
        filename: str = 'correlation.png'
    ):
        """Plot correlation analysis"""
        fig, ax = plt.subplots(figsize=(8, 6))
        
        data = np.corrcoef(predictions, ground_truth)
        sns.heatmap(data, annot=True, fmt='.3f', cmap='coolwarm', center=0,
                   cbar_kws={'label': 'Correlation'}, ax=ax, vmin=-1, vmax=1)
        
        ax.set_xticklabels(['Predicted', 'Ground Truth'])
        ax.set_yticklabels(['Predicted', 'Ground Truth'])
        ax.set_title('Prediction-Ground Truth Correlation', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / filename, dpi=300, bbox_inches='tight')
        logger.info(f"Saved: {filename}")
        plt.close()
    
    def generate_evaluation_report(
        self,
        predictions: np.ndarray,
        ground_truth: np.ndarray,
        filename: str = 'evaluation_report.json'
    ):
        """Generate comprehensive evaluation report"""
        metrics = self.compute_metrics(predictions, ground_truth)
        
        report = {
            'metrics': metrics,
            'prediction_stats': {
                'mean': float(np.mean(predictions)),
                'std': float(np.std(predictions)),
                'min': float(np.min(predictions)),
                'max': float(np.max(predictions))
            },
            'ground_truth_stats': {
                'mean': float(np.mean(ground_truth)),
                'std': float(np.std(ground_truth)),
                'min': float(np.min(ground_truth)),
                'max': float(np.max(ground_truth))
            },
            'num_samples': int(len(predictions))
        }
        
        with open(self.output_dir / filename, 'w') as f:
            json.dump(report, f, indent=2)
        
        logger.info(f"Evaluation report saved: {filename}")
        return report
    
    def generate_all_plots(
        self,
        predictions: np.ndarray,
        ground_truth: np.ndarray
    ):
        """Generate all evaluation plots"""
        logger.info("Generating evaluation plots...")
        
        self.plot_actual_vs_predicted(predictions, ground_truth)
        self.plot_bland_altman(predictions, ground_truth)
        self.plot_error_distribution(predictions, ground_truth)
        self.plot_correlation_heatmap(predictions, ground_truth)
        
        self.generate_evaluation_report(predictions, ground_truth)
        
        logger.info("All evaluation plots generated")
