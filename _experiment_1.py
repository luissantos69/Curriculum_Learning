from _config import get_config 
from _model import MLP
from _trainer import train

def run():

   config = get_config(r'C:\Users\Luis\Desktop\coding_personal\base_config.yaml')

   model = MLP(config['model']['hidden_dim'], config['model']['output_dim'])
   
   train(model, config)
