import os

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
DATA_DIR = os.path.join(BASE_DIR, 'data')
RAW_DATA_DIR = os.path.join(DATA_DIR, 'raw')
SYNTH_DATA_DIR = os.path.join(DATA_DIR, 'synth')
OUTPUTS_DIR = os.path.join(BASE_DIR, 'outputs')
LOGS_DIR = os.path.join(OUTPUTS_DIR, 'logs')
METRICS_DIR = os.path.join(OUTPUTS_DIR, 'metrics')
FIGURES_DIR = os.path.join(OUTPUTS_DIR, 'figures')
TABLES_DIR = os.path.join(OUTPUTS_DIR, 'tables')
MODELS_DIR = os.path.join(OUTPUTS_DIR, 'models')

for d in [DATA_DIR, RAW_DATA_DIR, SYNTH_DATA_DIR, OUTPUTS_DIR, LOGS_DIR, METRICS_DIR, FIGURES_DIR, TABLES_DIR, MODELS_DIR]:
    os.makedirs(d, exist_ok=True)

PARAMS_8192_PATH = os.path.join(os.path.dirname(__file__), 'params_8192.json')
PARAMS_16384_PATH = os.path.join(os.path.dirname(__file__), 'params_16384.json')