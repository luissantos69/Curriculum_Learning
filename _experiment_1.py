from functools import partial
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

def parametric_experiment_2():
   """
   avaliação do treinamento c/ discreto e baby step aprendendo do mais dificil para o mais fácil; 
   """
   config = get_config(r'.\base_config_2.yaml')

   dm_types = 'baby_step'
   scheduler_rules = 'discrete'
   step_sizes = [1000, 2000, 2500]
   # noise_levels = [0.01, 0.05, 0.1, 0.25, 0.5]
   noise_levels = [0.5, 0.25, 0.1, 0.05, 0.01]

   seeds = [1221, 1222, 1223, 1224, 1225]
   for step_size in step_sizes:
      for seed in seeds:
         config['training']['seed'] = seed
         config['curriculum']['dm_type'] = dm_types
         config['curriculum']['curriculum_rule'] = scheduler_rules
         config['curriculum']['params']['curriculum_schedule'] = step_size
         config['dataset']['noise_levels'] = noise_levels
         config['case']['name'] = f'parametric_experiment_reverse_{dm_types}_{scheduler_rules}_{step_size}_seed_{seed}'

         model = MLP(config['model']['hidden_dim'], config['model']['output_dim'])
         state, loss = train(model, config)
         eval(state, config)
         title = fr'./{config["case"]["name"]}/Training_Loss'
         plot_loss(loss['train'], loss['test'], config, title=title)

def parametric_experiment_3():
   """
   avaliação do treinamento c/ discreto e one_pass aprendendo do mais fácil para o mais dificil; 
   """
   config = get_config(r'.\base_config_2.yaml')

   dm_types = 'one_pass'
   scheduler_rules = 'discrete'
   step_sizes = [1000, 2000, 2500]
   noise_levels = [0.01, 0.05, 0.1, 0.25, 0.5]
   # noise_levels = [0.5, 0.25, 0.1, 0.05, 0.01]

   seeds = [1221, 1222, 1223, 1224, 1225]
   for step_size in step_sizes:
      for seed in seeds:
         config['training']['seed'] = seed
         config['curriculum']['dm_type'] = dm_types
         config['curriculum']['curriculum_rule'] = scheduler_rules
         config['curriculum']['params']['curriculum_schedule'] = step_size
         config['dataset']['noise_levels'] = noise_levels
         config['case']['name'] = f'parametric_experiment_direct_{dm_types}_{scheduler_rules}_{step_size}_seed_{seed}'

         model = MLP(config['model']['hidden_dim'], config['model']['output_dim'])
         state, loss = train(model, config)
         eval(state, config)
         title = fr'./{config["case"]["name"]}/Training_Loss'
         plot_loss(loss['train'], loss['test'], config, title=title)

def parametric_experiment_4():
   """
   avaliação do treinamento c/ discreto e one_pass aprendendo do mais dificil para o mais fácil; 
   """
   config = get_config(r'.\base_config_2.yaml')

   dm_types = 'one_pass'
   scheduler_rules = 'discrete'
   step_sizes = [1000, 2000, 2500]
   # noise_levels = [0.01, 0.05, 0.1, 0.25, 0.5]
   noise_levels = [0.5, 0.25, 0.1, 0.05, 0.01]

   seeds = [1221, 1222, 1223, 1224, 1225]
   for step_size in step_sizes:
      for seed in seeds:
         config['training']['seed'] = seed
         config['curriculum']['dm_type'] = dm_types
         config['curriculum']['curriculum_rule'] = scheduler_rules
         config['curriculum']['params']['curriculum_schedule'] = step_size
         config['dataset']['noise_levels'] = noise_levels
         config['case']['name'] = f'parametric_experiment_reverse_{dm_types}_{scheduler_rules}_{step_size}_seed_{seed}'

         model = MLP(config['model']['hidden_dim'], config['model']['output_dim'])
         state, loss = train(model, config)
         eval(state, config)
         title = fr'./{config["case"]["name"]}/Training_Loss'
         plot_loss(loss['train'], loss['test'], config, title=title)

def parametric_experiment_5():
   """
   avaliação do treinamento c/ exponential e baby pass.
   """
   config = get_config(r'.\base_config_2.yaml')

   dm_types = 'baby_step'
   scheduler_rules = 'exponential'
   t_ends = [9000, 7500, 5000]
   noise_levels = [0.01, 0.05, 0.1, 0.25, 0.5]

   seeds = [1221, 1222, 1223]
   for t_end in t_ends:
      for seed in seeds:
         config['training']['seed'] = seed
         config['curriculum']['dm_type'] = dm_types
         config['curriculum']['curriculum_rule'] = scheduler_rules
         config['curriculum']['params']['t_end'] = t_end
         config['dataset']['noise_levels'] = noise_levels
         config['case']['name'] = f'parametric_experiment_direct_{dm_types}_{scheduler_rules}_{t_end}_seed_{seed}'

         model = MLP(config['model']['hidden_dim'], config['model']['output_dim'])
         state, loss = train(model, config)
         eval(state, config)
         title = fr'./{config["case"]["name"]}/Training_Loss'
         plot_loss(loss['train'], loss['test'], config, title=title)
   

   noise_levels = [0.5, 0.25, 0.1, 0.05, 0.01]
   for t_end in t_ends:
      for seed in seeds:
         config['training']['seed'] = seed
         config['curriculum']['dm_type'] = dm_types
         config['curriculum']['curriculum_rule'] = scheduler_rules
         config['curriculum']['params']['t_end'] = t_end
         config['dataset']['noise_levels'] = noise_levels
         config['case']['name'] = f'parametric_experiment_inverse_{dm_types}_{scheduler_rules}_{t_end}_seed_{seed}'

         model = MLP(config['model']['hidden_dim'], config['model']['output_dim'])
         state, loss = train(model, config)
         eval(state, config)
         title = fr'./{config["case"]["name"]}/Training_Loss'
         plot_loss(loss['train'], loss['test'], config, title=title)

def parametric_experiment_6():

   config = get_config(r'.\base_config_2.yaml')
   dm_types = 'one_pass'
   scheduler_rules = 'exponential'
   t_ends = [9000, 7500, 5000]
   noise_levels = [0.01, 0.05, 0.1, 0.25, 0.5]

   seeds = [1221, 1222, 1223]

   for t_end in t_ends:
      for seed in seeds:
         config['training']['seed'] = seed
         config['curriculum']['dm_type'] = dm_types
         config['curriculum']['curriculum_rule'] = scheduler_rules
         config['curriculum']['params']['t_end'] = t_end
         config['dataset']['noise_levels'] = noise_levels
         config['case']['name'] = f'parametric_experiment_direct_{dm_types}_{scheduler_rules}_{t_end}_seed_{seed}'

         model = MLP(config['model']['hidden_dim'], config['model']['output_dim'])
         state, loss = train(model, config)
         eval(state, config)
         title = fr'./{config["case"]["name"]}/Training_Loss'
         plot_loss(loss['train'], loss['test'], config, title=title)
   

   noise_levels = [0.5, 0.25, 0.1, 0.05, 0.01]
   for t_end in t_ends:
      for seed in seeds:
         config['training']['seed'] = seed
         config['curriculum']['dm_type'] = dm_types
         config['curriculum']['curriculum_rule'] = scheduler_rules
         config['curriculum']['params']['t_end'] = t_end
         config['dataset']['noise_levels'] = noise_levels
         config['case']['name'] = f'parametric_experiment_inverse_{dm_types}_{scheduler_rules}_{t_end}_seed_{seed}'

         model = MLP(config['model']['hidden_dim'], config['model']['output_dim'])
         state, loss = train(model, config)
         eval(state, config)
         title = fr'./{config["case"]["name"]}/Training_Loss'
         plot_loss(loss['train'], loss['test'], config, title=title)

def run_experiment_SPL_DON_1():
   import jax 

   config = get_config(r'.\base_config_SPL.yaml')

   model_init_rng = jax.random.PRNGKey(0)
   neurons = config['model']['hidden_dim']
   layers = config['model']['layers']

   branch_layers = [neurons] * layers
   trunk_layers =  [neurons] * layers

   model = DeepONet_MLP(branch_layers = branch_layers,
                        trunk_layers = trunk_layers)
   
   model =  MLP(config['model']['hidden_dim'], config['model']['output_dim'])
                        
   state, loss = partial(train, config=config)(model)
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
   
   if config['dataset']['type'] == 'synthetic_regression':
      with open(f'./{case}/metrics.txt', 'w') as f:
         for ns in noise_level:
            x, y = generate_data(ns, 100)
            # Predict 
            y_pred = state.apply_fn(state.params, x)
            # Calculate metrics
            mse = ((y - y_pred) ** 2).mean()
            mape = (abs(y - y_pred) / y).mean() * 100
            r2 = 1 - ((y - y_pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
            print(f'Noise Level: {ns}, MSE: {mse:.4f}, MAPE: {mape:.2f}%, R²: {r2:.4f}')   
            # create a file and save the metrics
            f.write(f'Noise Level: {ns}, MSE: {mse:.4f}, MAPE: {mape:.2f}%, R²: {r2:.4f}')
            f.write('\n')
         
            
         reg_plot(y, y_pred, 
                  title=fr'./{case}/reg_plot_{ns}', save=True)
      
         plot_preds_residuals(x, y, y_pred, 
                              title=fr'./{case}/pred_res_{ns}',
                              save=True)

   