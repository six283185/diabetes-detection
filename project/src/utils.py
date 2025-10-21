import matplotlib.pyplot as plt
import seaborn as sns
import os

def setup_plot_style():
    """Setup consistent plotting style"""
    plt.style.use('default')
    sns.set_palette("husl")
    plt.rcParams['figure.figsize'] = (10, 6)
    plt.rcParams['font.size'] = 12

def save_plot(fig, filename, dpi=300):
    """Save plot to file"""
    plots_dir = './plots'
    os.makedirs(plots_dir, exist_ok=True)
    fig.savefig(f'{plots_dir}/{filename}', dpi=dpi, bbox_inches='tight')
    plt.close()

def load_config():
    """Load configuration parameters"""
    return {
        'test_size': 0.2,
        'random_state': 42,
        'cv_folds': 5
    }