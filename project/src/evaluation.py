import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (classification_report, confusion_matrix, accuracy_score,
                             precision_score, recall_score, f1_score,
                             roc_auc_score, roc_curve, precision_recall_curve,
                             average_precision_score)
from .utils import save_plot

class ModelEvaluator:
    def __init__(self):
        self.metrics = {}
    
    def calculate_metrics(self, y_true, y_pred, y_pred_proba=None):
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred),
            'recall': recall_score(y_true, y_pred),
            'f1': f1_score(y_true, y_pred),
        }
        
        if y_pred_proba is not None:
            metrics['roc_auc'] = roc_auc_score(y_true, y_pred_proba)
            metrics['pr_auc'] = average_precision_score(y_true, y_pred_proba)
        
        return metrics
    
    def evaluate_model(self, model, X_test, y_test, model_name="Model"):
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
        
        metrics = self.calculate_metrics(y_test, y_pred, y_pred_proba)
        self.metrics[model_name] = metrics
        
        print(f"\n{'='*50}")
        print(f"Evaluation Results for {model_name}")
        print(f"{'='*50}")
        for metric, value in metrics.items():
            print(f"{metric.capitalize()}: {value:.4f}")
        
        print(f"\nClassification Report:")
        print(classification_report(y_test, y_pred))
        
        return metrics
    
    def plot_confusion_matrix(self, y_true, y_pred, model_name="Model"):
        cm = confusion_matrix(y_true, y_pred)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['No Diabetes', 'Diabetes'],
                   yticklabels=['No Diabetes', 'Diabetes'])
        plt.title(f'Confusion Matrix - {model_name}')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        
        plt.show()
        save_plot(fig, f'confusion_matrix_{model_name.lower().replace(" ", "_")}.png')
    
    def plot_roc_curve(self, models_dict, X_test, y_test):
        fig, ax = plt.subplots(figsize=(10, 8))
        
        for name, model in models_dict.items():
            if hasattr(model, 'predict_proba'):
                y_pred_proba = model.predict_proba(X_test)[:, 1]
                fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
                auc_score = roc_auc_score(y_test, y_pred_proba)
                
                plt.plot(fpr, tpr, label=f'{name} (AUC = {auc_score:.3f})')
        
        plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curves - Model Comparison')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.show()
        save_plot(fig, 'roc_curves_comparison.png')
    
    def plot_precision_recall_curve(self, models_dict, X_test, y_test):
        fig, ax = plt.subplots(figsize=(10, 8))
        
        for name, model in models_dict.items():
            if hasattr(model, 'predict_proba'):
                y_pred_proba = model.predict_proba(X_test)[:, 1]
                precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
                pr_auc = average_precision_score(y_test, y_pred_proba)
                
                plt.plot(recall, precision, label=f'{name} (AP = {pr_auc:.3f})')
        
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curves - Model Comparison')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.show()
        save_plot(fig, 'precision_recall_curves.png')
    
    def plot_feature_importance(self, model, feature_names, top_n=15, model_name="Model"):
        if hasattr(model, 'feature_importances_'):
            importance_df = pd.DataFrame({
                'feature': feature_names,
                'importance': model.feature_importances_
            }).sort_values('importance', ascending=True).tail(top_n)
            
            fig, ax = plt.subplots(figsize=(10, 8))
            plt.barh(importance_df['feature'], importance_df['importance'])
            plt.xlabel('Feature Importance')
            plt.title(f'Top {top_n} Feature Importance - {model_name}')
            plt.tight_layout()
            
            plt.show()
            save_plot(fig, f'feature_importance_{model_name.lower().replace(" ", "_")}.png')
            
            return importance_df
        else:
            print("Model doesn't support feature importance")
            return None
    
    def compare_models(self):
        if not self.metrics:
            print("No models evaluated yet")
            return
        
        comparison_df = pd.DataFrame(self.metrics).T
        comparison_df = comparison_df.sort_values('roc_auc', ascending=False)
        
        print("\nModel Comparison:")
        print("="*60)
        print(comparison_df.round(4))
        
        return comparison_df