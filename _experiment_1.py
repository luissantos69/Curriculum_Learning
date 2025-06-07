from _config import get_config 
from _model import MLP, DeepONet_MLP
from _trainer import train
from _data import generate_data
from _utils import reg_plot, plot_loss, plot_preds_residuals
import matplotlib.pyplot as plt
import os

def run_experiment_1():

   config = get_config(r'.\base_config.yaml')
   model = MLP(config['model']['hidden_dim'], config['model']['output_dim'])
   state, loss = train(model, config)
   eval(state, config)
   title = fr'./{config["case"]["name"]}/Training_Loss'
   plot_loss(loss['train'], loss['test'], config, title=title)

def run_experiment_don():
   import jax 

   config = get_config(r'.\base_config_3.yaml')

   model_init_rng = jax.random.PRNGKey(0)
   neurons = config['model']['hidden_dim']
   layers = config['model']['layers']

   branch_layers = [neurons] * layers
   trunk_layers =  [neurons] * layers

   model = DeepONet_MLP(branch_layers = branch_layers,
                        trunk_layers = trunk_layers)
                        
   state, loss = train(model, config)
   eval(state, config)
   title = fr'./{config["case"]["name"]}/Training_Loss'
   plot_loss(loss['train'], loss['test'], config, title=title)

def run_experiment_2():

   config = get_config(r'.\base_config_2.yaml')
   model = MLP(config['model']['hidden_dim'], config['model']['output_dim'])
   state, loss = train(model, config)
   eval(state, config)
   title = fr'./{config["case"]["name"]}/Training_Loss'
   plot_loss(loss['train'], loss['test'], config, title=title)

   

def eval(state, config):   
   noise_level = config['dataset']['noise_levels']
   case = config['case']['name']

   if not os.path.exists(f'./{case}'):
      os.makedirs(f'./{case}')
      

   for ns in noise_level:
      if config['dataset']['type'] == 'synthetic_regression':
         # Generate synthetic regression data
         x, y = generate_data(ns, 100)
         y_pred = state.apply_fn(state.params, x)
         plot_preds_residuals(x, y, y_pred, 
                           title=fr'./{case}/pred_res_{ns}',
                           save=True)
      elif config['dataset']['type'] == 'simple_ode':
         # Load ODE data
         from _data import get_data_ODE
         (x, xt), y = get_data_ODE(ns, 100)
         y_pred = state.apply_fn({'params': state.params}, x, xt)
         plot_preds_residuals(xt, y[0], y_pred[0], 
                           title=fr'./{case}/pred_res_{ns}',
                           save=True)


      # Calculate metrics
      mse = ((y - y_pred) ** 2).mean()
      mape = (abs(y - y_pred) / y).mean() * 100
      r2 = 1 - ((y - y_pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
      print(f'Noise Level: {ns}, MSE: {mse:.4f}, MAPE: {mape:.2f}%, R²: {r2:.4f}')   

              
      reg_plot(y.flatten(), y_pred.flatten(), 
               title=fr'./{case}/reg_plot_{ns}', save=True)
   
      

   