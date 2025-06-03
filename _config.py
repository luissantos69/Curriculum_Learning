import yaml

def get_config(path):
    # Abrir o arquivo YAML
    with open(path, 'r') as arquivo:
        # Carregar os dados YAML como um objeto Python
        dados = yaml.load(arquivo, Loader=yaml.FullLoader)
    
    return dados