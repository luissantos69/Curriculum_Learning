import pathlib
import re
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.size'] = 14
plt.rcParams['figure.figsize'] = (8, 6)
plt.rcParams['font.family'] = 'sans-serif'


def plot_loss(train_loss:list, test_loss:list, config:dict, 
              title:str = 'Loss_Plot', save:bool = True):
    """
    Method to plot the training and testing loss evolution.
    
    Args:
        train_loss(list): List or array of training loss values.
        test_loss(list): List or array of testing loss values.
        config(dict): Dictionary containing configuration parameters.
        title(str): Title of the plot and filename for saving.
        save(bool): Whether to save the plot as a file.
    """
    show_at = config['log']['log_interval']
    epochs = config['training']['num_epochs']

    plt.figure()
    plt.title('Loss evolution plot')
    plt.plot(range(0, epochs, show_at), train_loss, label='Train Loss', color='blue')
    plt.plot(range(0, epochs, show_at), test_loss, label='Test Loss', color='orange')
    plt.yscale('log')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(alpha=0.3)
    if save:
        plt.savefig(fr'./{title}.png', dpi=300, bbox_inches='tight')
    plt.close()
 
def reg_plot(u:list, u_hat:list, 
             title:str='Regression Plot', save:bool = True):
    """
    Method to create a regression plot comparing ground truth and predicted values.
   
    Args: 
        u(list): Description
        u_hat(list): Description
        title(str): Description
        save(bool): Description
    """
    plt.figure(figsize=(10, 6))
    plt.scatter(u, u_hat, edgecolors='k', s = 20)
    
    plt.title('Regression Plot')
    plt.xlabel('Ground Truth')
    plt.ylabel('Predicted')
    plt.plot([u.min(), u.max()], [u.min(), u.max()], 'r--', lw=2, label='y=x')
    plt.grid(alpha = 0.3)
    if save:
        plt.savefig(fr'./{title}.png', dpi=300, bbox_inches='tight')
    plt.close()

def plot_preds_residuals(x, y, y_pred, title='Predictions_and_Residuals', save = True):
    """
    Method to plot predictions against true values and residuals.
    
    Args:
        x: x values for plotting.
        y: true values for plotting.
        y_pred: predicted values for plotting.
        title: Title of the plot and filename for saving.
        save: Whether to save the plot as a file.
    """

    fig, ax = plt.subplots(2, 1)
    ax[0].set_title('Predictions vs True Values')
    ax[0].scatter(x, y, s = 10, label='True Values', color='blue')
    ax[0].scatter(x, y_pred, s = 10, label='Predicted Values', color='orange')
    ax[0].set_xlabel(r'$x$')
    ax[0].set_ylabel(r'$y(x)$')
    ax[0].grid(alpha=0.3)
    ax[0].legend()
    ax[1].set_title('Residuals')
    residuals = y - y_pred
    ax[1].scatter(x, residuals, s = 10, color='red')
    ax[1].axhline(0, color='black', lw=1, ls='--')
    ax[1].set_xlabel(r'$x$')
    ax[1].set_ylabel(r'$y(x) - \hat{y}(x)$')
    ax[1].grid(alpha=0.3)
    plt.tight_layout()
    if save:
        fig.savefig(fr'./{title}.png', dpi=300, bbox_inches='tight')
    plt.close()

def plot_expectogram(IDS: list, N_EPOCHS: int, N_SAMPLES: int):
    """ 
    Method to plot the expectogram considering the selected samples over iterations.
    
    Args:
        IDS (list): List of selected sample IDs for each iteration.
        N_EPOCHS (int): Total number of training epochs.
        N_SAMPLES (int): Total number of samples.
    
    Returns:
        fig: The figure object containing the expectogram plot.
    """
    selected_ids_per_iter = np.zeros((N_EPOCHS, N_SAMPLES), dtype=np.int32)

    # make 1 if the id was used in the correspond iter:
    for i, ids in enumerate(IDS):
        selected_ids_per_iter[i, ids] = 1

    # make a binary heatmap so we can visualize the selected samples over iterations
    fig = plt.figure(figsize=(10, 5))
    plt.imshow(selected_ids_per_iter, aspect='auto', cmap='binary')
    plt.xticks(ticks=np.arange(0, N_SAMPLES, 1))
    plt.xticks(rotation=90)
    # Dont show x tick labels
    plt.xticks(ticks=np.arange(0, N_SAMPLES, 1), labels=[])
    plt.yticks(ticks=np.arange(0, N_EPOCHS, 50))
    plt.colorbar(label='Selected')
    plt.ylim(1000, 0)
    plt.xlabel('Sample ID')
    plt.ylabel('Iteration')
    plt.title('Selected Samples per Iteration')
    plt.grid(alpha = 0.5)

    return fig

def concat_DoN_dirs(data_1, data_2):
    """
    Method to concatenate data dictionaries from two different domains of
    a Domain of Necessity (DoN) problem.
    
    Args:
        data_1 (dict): First data dictionary.
        data_2 (dict): Second data dictionary.
    Returns:
        concatenated_data (dict): Concatenated data dictionary.
    """

    if 'xt' in data_1.keys():
        s1 = data_1['x']
        x1 = data_1['xt']
        u1 = data_1['y']
        s2 = data_2['x']
        u2 = data_2['y']
    else:
        s1, x1 = data_1['x']
        u1 = data_1['y']
        s2, x2 = data_2['x']
        u2 = data_2['y']

    concatenated_data = {'x': np.concatenate((s1, s2), axis=0), 
                         'xt': x1, 
                         'y': np.concatenate((u1, u2), axis=0)}

    return concatenated_data

def core_data_heat():
    """ 
    Method for preparing core data for the heat problem and 
    enhancing loading process.
    """
    import jax.numpy as jnp
    from pathlib import Path

    PWD = Path(__file__).parent.parent.parent / "data" / "processed"

    pwd = str(PWD) + r'\heat_MF_data'
    k_folder = fr'{pwd}\2D_heat_eq_alpha_Dirichlet.npy'
    u_folder = fr'{pwd}\2D_heat_eq_sol_Dirichlet.npy'

    k_data = jnp.load(k_folder, 
                      mmap_mode = 'r+', 
                      allow_pickle=True)
    u_data = jnp.load(u_folder, 
                      mmap_mode = 'r+', 
                      allow_pickle=True)
    return k_data, u_data