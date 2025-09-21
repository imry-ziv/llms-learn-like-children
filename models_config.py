"""
Configure models to use in experiments.
"""


# Models.
_BEST_CHILDES_LSTM = "childes_lstm_8"
_BEST_CHILDES_TRANSFORMER = "childes_transformer_8"
_WIKIPEDIA_TRANSFORMER = "wikipedia_transformer"
_BABYLM_100M = "babylm/roberta-base-strict-2023"
_BABYLM_10M = "babylm/roberta-base-strict-small-2023"
_BERT_BASE = "google-bert/bert-base-uncased"
_GPT2 = "openai-community/gpt2"
_LLAMA = "llama3.2-3b"
_MISTRAL = "mistral-7b"
_TINY_LLAMA = "TinyLlama/TinyLlama-1.1B-step-50K-105b"
_DISTILGPT="EleutherAI/gpt-neo-1.3B"

MODEL_TRAINING_SIZES_DIRECTIONS = {
    #_LLAMA: {'size': 10e10, 'directionality': 'uni'},
    _MISTRAL: {'size': 10e10, 'directionality': 'uni'},
    #_BEST_CHILDES_LSTM: {'size': 9e6, 'directionality': 'uni'},
    #_BEST_CHILDES_TRANSFORMER: {'size': 9e6, 'directionality': 'uni'},
    #_BABYLM_10M: {'size': 10e6, 'directionality': 'bi'},
    #_WIKIPEDIA_TRANSFORMER: {'size': 90e6, 'directionality': 'uni'},
    #_BABYLM_100M: {'size': 100e6 , 'directionality': 'bi'},
    #_TINY_LLAMA: {'size': 10e6, 'directionalityס': 'uni'},
    #_BERT_BASE: {'size': 3.3e9, 'directionality': 'bi'},
    _DISTILGPT:{'size':3.00e11 ,'directionality':'uni'},
    #_GPT2: {'size': 8e9, 'directionality': 'uni'},
}

MODELS = tuple(MODEL_TRAINING_SIZES_DIRECTIONS.keys())

MODEL_LABELS = {
    _BEST_CHILDES_TRANSFORMER: "CHILDES\nTransformer",
    _BEST_CHILDES_LSTM: "CHILDES\nLSTM",
    _WIKIPEDIA_TRANSFORMER: "Wikipedia\n Transformer",
    _BABYLM_100M: "BabyLM\n 100M",
    _BABYLM_10M: "BabyLM\n 10M",
    _LLAMA: "LLaMA",
    _BERT_BASE: "BERT Base Uncased",
    _GPT2: "GPT-2",
    _TINY_LLAMA: "Tiny LLaMA",
    _DISTILGPT:"GPT-Neo-1.3b",
    _MISTRAL: "Mistral-7b",

}