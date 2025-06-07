import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.size'] = 14
plt.rcParams['figure.figsize'] = (8, 6)
plt.rcParams['font.family'] = 'sans-serif'


def plot_loss(train_loss, test_loss, config, title='Loss_Plot', save = True):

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

   
def reg_plot(u, u_hat, title='Regression Plot', save = True):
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


def concat_DoN_dirs(data_1, data_2):

        s1, x1 = data_1['x']
        u1 = data_1['y']
        s2, x2 = data_2['x']
        u2 = data_2['y']

        concatenated_data = {'x': (np.concatenate((s1, s2), axis=0), x1),
                             'y': np.concatenate((u1, u2), axis=0)}

        return concatenated_data