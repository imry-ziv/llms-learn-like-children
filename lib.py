import collections
import csv
import dataclasses
import functools
import hashlib
import io
import pickle
import random
import re
import subprocess
import time
from typing import Iterable, Optional
import spacy
from spacy import displacy
import pathlib
import os
import psutil
from scipy.special import softmax
import cachetools
import dataclasses_json
import nltk
import numpy as np
import pandas as pd
import toml
import torch
import tqdm
import transformers
from loguru import logger
from nltk.parse import earleychart, generate
from tqdm import tqdm
from transformers import BertTokenizer, AutoTokenizer, AutoModel, logging, AutoModelForCausalLM
from llama_cpp import Llama
import utils
from modified_external_sources.yedetore import vocab as childes_vocab
from models_config import *


# Global vars for HuggingFace models.
_LOADED_PIPELINES = {}
_GPT2_MODEL = None
_GPT2_TOKENIZER = None

DATA_PATH = pathlib.Path("./data/")
MODELS_PATH = pathlib.Path("./models/")
OOLAMA_MODELS_COML_PATH = pathlib.Path("/shared/apps/llama.cpp/models")

_DOCKER_BASE_IMAGE = "cpllab/language-models"

_UNGRAMMATICAL = "*"

_SENTENCE_ID = "sentence_id"
_TOKEN_ID = "token_id"
_TOKEN = "token"
_SURPRISAL = "surprisal"


PLUS_FILLER_PLUS_GAP = "PLUS_FILLER_PLUS_GAP"
MINUS_FILLER_PLUS_GAP = "MINUS_FILLER_PLUS_GAP"
PLUS_FILLER_MINUS_GAP = "PLUS_FILLER_MINUS_GAP"
MINUS_FILLER_MINUS_GAP = "MINUS_FILLER_MINUS_GAP"

CONDITIONS = (
    PLUS_FILLER_PLUS_GAP,
    MINUS_FILLER_PLUS_GAP,
    PLUS_FILLER_MINUS_GAP,
    MINUS_FILLER_MINUS_GAP,
)

FRIENDLY_CONDITION_NAME = {
    PLUS_FILLER_PLUS_GAP: "+G,+F",
    PLUS_FILLER_MINUS_GAP: "-G,+F",
    MINUS_FILLER_PLUS_GAP: "+G,-F",
    MINUS_FILLER_MINUS_GAP: "-G,-F",
}
_EOS = "EOS"
_SOS = "SOS"
_SENTINEL = "sentinel"

PADDING = "<pad>"


VOWELS = 'aeiouAEIOU'
NOUN_TAGS_IMPLY_SINGULAR_AGREEMENT = {"NN", "NNP"}
NOUN_TAGS_IMPLY_PLURAL_AGREEMENT = {"NNS", "NNPS"}
NOUN_TAGS_INDETERMINATE = {"PRP", "PRP$", "WP", "WP$"}  # Lemmatize instead of agreement
BE_CONJUGATION = {  # Check first if verb is a be conjugation.
    'i': 'am',
    'you': 'are',
    'she': 'is',
    'he': 'is',
    'we': 'are',
    'it': 'is',
    'they': 'are'
}

VERB_TAGS_IMPLY_PRESENT = {"VBP", "VBZ", "VB"}  # Only apply agreement to present. VB is not necessarily present.



SUBJECT_LABELS = ["nsubj", "csubj", "nsubjpass", "csubjpass", "expl"] # Dependency labels that are subject relation between verb and noun
def _is_oberon_cluster():
    return os.getenv("SLURM_CLUSTER_NAME") == "oberon"

# https://platform.openai.com/docs/models.
# https://openai.com/pricing#language-models.
_GPT3_CHEAP_ENGINE = "gpt-3.5-turbo-instruct"
GPT3_DEFAULT_ENGINE = "text-davinci-003"
GPT3 = 'gpt3'
_MODEL_SYMBOLS = {
    "gpt2": {
        _SOS: "<|endoftext|>",
        _EOS: "<|endoftext|>",
        _SENTINEL: "Ġ",
    },
}

_SENTINEL = "Ġ"
CRITICAL_REGION_MARKERS = ["_", _SENTINEL + "_", '▁_']
CRITICAL_REGION_DERIVATION_SYMBOL = "X"


_FLOAT = np.float64

PLUS_FILLER_PLUS_GAP = "PLUS_FILLER_PLUS_GAP"
MINUS_FILLER_PLUS_GAP = "MINUS_FILLER_PLUS_GAP"
PLUS_FILLER_MINUS_GAP = "PLUS_FILLER_MINUS_GAP"
MINUS_FILLER_MINUS_GAP = "MINUS_FILLER_MINUS_GAP"


def _get_redis_cache():
    try:
        import redis
    except ModuleNotFoundError:
        return None

    r = redis.Redis(host="localhost", port=6379, db=0)
    try:
        r.get("")
    except redis.exceptions.ConnectionError:
        logger.warning("Redis server not running")
        return None
    return r


_SURPRISAL_CACHE = _get_redis_cache() or cachetools.LRUCache(maxsize=1_000_000)

_TORCH_MODELS_CACHE = cachetools.LRUCache(maxsize=3)
_CORPUS_CACHE = cachetools.LRUCache(maxsize=3)


@dataclasses_json.dataclass_json()
@dataclasses.dataclass(frozen=True)
class Token:
    text: str
    idx: int
    surprisal: Optional[_FLOAT] = None
    critical_region: bool = False


@dataclasses_json.dataclass_json()
@dataclasses.dataclass(frozen=True)
class Sentence:
    original_token_strings: tuple[str, ...]
    preprocessed_tokens: tuple[Token, ...]
    padding_idxs: frozenset[int]
    grammatical: bool

    def __str__(self):
        return _join(x.text for x in self.preprocessed_tokens)


@dataclasses_json.dataclass_json()
@dataclasses.dataclass(frozen=True)
class SentenceSurprisal:
    tokens: tuple[Token, ...]
    model: str
    original_sentence: Sentence

    def __sub__(self, other: "SentenceSurprisal"):
        return _subtract_surprisals(self, other)

    def __str__(self):
        return str(self.original_sentence)


def setup_logging():
    logger.basicConfig(
        format="%(asctime)s.%(msecs)03d %(levelname)-4s [%(filename)s:%(lineno)d] %(message)s",
        datefmt="%d-%m-%Y:%H:%M:%S",
        level=logging.INFO,
    )

def _get_file_hash(path):
    with open(path, "rb") as f:
        return hashlib.sha1(f.read()).hexdigest()[:8]


def get_experiment_id(dataset_id, model, sample_size, seed):
    return f"{dataset_id}__experiment__model_{model}__sample_{sample_size}_seed_{seed}"


def get_tuples_id_from_experiment_id(experiment_id):
    model_str = re.search(r"(__model_\w+)__", experiment_id).groups()[0]
    return experiment_id.replace(model_str, "") + "__tuples"


def get_model_from_experiment_id(experiment_id):
    return re.search(r"__model_(\w+)__", experiment_id).groups()[0]


def get_dataset_id(phenomenon, names_size, grammar_version):
    return f"{phenomenon}__cfg_{names_size}_v{grammar_version}"


def get_phenomenon_from_experiment_id(experiment_id):
    return experiment_id.split("__", maxsplit=1)[0]


def get_dataset_id_from_experiment_id(experiment_id):
    return experiment_id.split("__experiment", maxsplit=1)[0]


def load_surprisal_dataframe(experiment_id) -> pd.DataFrame:
    with open(DATA_PATH / f"{experiment_id}.pickle", "rb") as f:
        return pickle.load(f)


def get_critical_words(sentence: Sentence) -> tuple[str, ...]:
    return tuple(x.text for x in sentence.preprocessed_tokens if x.critical_region)


def get_critical_surprisals(surprisal: SentenceSurprisal) -> tuple[_FLOAT, ...]:
    return tuple(x.surprisal for x in surprisal.tokens if x.critical_region)


def _pad_sentence(s: SentenceSurprisal, pad_size: int) -> SentenceSurprisal:
    pad_start_idx = s.tokens[-1].idx + 1
    pad_tokens = tuple(
        Token(text=PADDING, surprisal=np.nan, idx=i)
        for i in range(pad_start_idx, pad_start_idx + pad_size)
    )
    return dataclasses.replace(s, tokens=s.tokens + pad_tokens)


def pad(surprisals: tuple[SentenceSurprisal, ...]) -> tuple[SentenceSurprisal, ...]:
    token_lengths = tuple(map(lambda x: len(x.tokens), surprisals))
    shortest = min(token_lengths)
    longest = max(token_lengths)

    if longest - shortest == 0:
        return surprisals

    padded = []
    for s in surprisals:
        if len(s.tokens) == longest:
            padded_s = s
        else:
            padded_s = _pad_sentence(s, pad_size=longest - len(s.tokens))
        padded.append(padded_s)
    return tuple(padded)


@dataclasses_json.dataclass_json()
@dataclasses.dataclass(frozen=True)
class SurprisalDiff:
    sentence1: SentenceSurprisal
    sentence2: SentenceSurprisal
    surprisal_diffs: tuple[_FLOAT, ...]


def _subtract_surprisals(s1, s2) -> SurprisalDiff:
    if len(s1.tokens) != len(s2.tokens):
        pad_size = abs(len(s1.tokens) - len(s2.tokens))
        if len(s1.tokens) < len(s2.tokens):
            s1 = _pad_sentence(s1, pad_size)
        else:
            s2 = _pad_sentence(s2, pad_size)

    surprisal_diffs = tuple(
        map(
            lambda a: a[0] - a[1],
            zip(
                tuple(x.surprisal for x in s1.tokens),
                tuple(x.surprisal for x in s2.tokens),
            ),
        )
    )

    return SurprisalDiff(sentence1=s1, sentence2=s2, surprisal_diffs=surprisal_diffs)


def format_sentence(
    sentence: Sentence,
    add_grammaticality,
    left_region_marker,
    right_region_marker,
    add_critical_surprisal,
) -> str:
    text = ""
    if add_grammaticality and not sentence.grammatical:
        text += "* "
    for t, token in enumerate(sentence.preprocessed_tokens):
        if token.critical_region and len(left_region_marker):
            text += f"{left_region_marker} "

        text += token.text

        if token.critical_region and len(right_region_marker):
            text += f" {right_region_marker}"

        if token.critical_region and add_critical_surprisal:
            text += f" ({token.surprisal:.2f})"

        if t < len(sentence.preprocessed_tokens) - 1:
            text += " "
    return text


def _cleanup_result_token(token: str, model: str) -> str:
    if _MODEL_SYMBOLS[model][_SENTINEL] is not None:
        token = token.replace(_MODEL_SYMBOLS[model][_SENTINEL], "")
    return token


def _is_new_word(token: str, model: str) -> bool:
    model_sentinel = _MODEL_SYMBOLS[model][_SENTINEL]
    if model_sentinel is None or token.startswith(model_sentinel):
        if model in {_GRNN, _JRNN} and token.startswith("'"):
            # GRNN and JRNN break "Mary's" into "Mary" + "'s" + they don't have a special symbol ("sentinel") to delimit words.
            return False

        return True

    return False


def _csv_output_to_surprisals(
    output: str, model: str, original_sentences: tuple[Sentence, ...]
) -> tuple[SentenceSurprisal, ...]:
    model_base, _ = get_model_base_and_checkpoint(model)

    csv_reader = csv.DictReader(
        f=io.StringIO(output),
        delimiter="\t",
    )
    surprisals = []
    current_tokens = []
    current_token_idx = -1
    current_sentence_idx = 1

    for row in csv_reader:
        sentence_id = int(row[_SENTENCE_ID])

        if sentence_id > 1 and sentence_id != current_sentence_idx:
            surprisals.append(
                SentenceSurprisal(
                    tokens=tuple(current_tokens),
                    model=model,
                    original_sentence=original_sentences[current_sentence_idx - 1],
                )
            )
            current_tokens = []
            current_token_idx = -1
            current_sentence_idx = sentence_id

        token_str = row[_TOKEN]
        token_str_clean = _cleanup_result_token(row[_TOKEN], model_base)

        if token_str_clean in {
            _MODEL_SYMBOLS[model_base][_SOS],
            _MODEL_SYMBOLS[model_base][_EOS],
        }:
            continue

        if current_token_idx == -1 or _is_new_word(token_str, model_base):
            current_token_idx += 1

        current_tokens.append(
            Token(
                text=token_str_clean,
                surprisal=_FLOAT(row[_SURPRISAL]),
                idx=current_token_idx,
            )
        )

    surprisals.append(
        SentenceSurprisal(
            tokens=tuple(current_tokens),
            model=model,
            original_sentence=original_sentences[current_sentence_idx - 1],
        )
    )

    return tuple(surprisals)


def _string_to_sentence(s: str, model) -> Sentence:

    if 'gpt' in model or model == "TinyLlama/TinyLlama-1.1B-step-50K-105b":
        original_sentence_strings = tuple([token.replace('_', '') for token in s.split() if token.replace('_', '')])
        _load_gpt2_model_and_tokenizer(model)
        global _GPT2_TOKENIZER
        token_strings = _tokenize_gpt2(s,_GPT2_TOKENIZER)
        return tokens_to_sentence(token_strings, original_sentence_strings)

    elif 'llama' in model or 'mistral' in model:
        original_sentence_strings = tuple([token.replace('_', '') for token in s.split() if token.replace('_', '')])
        llm = _load_llama_model(model)
        token_strings = _tokenize_llama(s, llm)
        return tokens_to_sentence(token_strings, original_sentence_strings)
    else:
        return tokens_to_sentence(tokenize(s))

def _tokenize_llama(s, llm):
    tokenized = llm.tokenize(s.encode('utf-8'), add_bos=True)
    token_strings = [llm.detokenize([token_id]).decode('utf-8') for token_id in tokenized]
    return tuple(token_strings)

def _tokenize_gpt2(s, tokenizer):
    tokens = tokenizer.tokenize(s)
    token_ids = tokenizer.convert_tokens_to_ids(tokens)

    return tuple(tokens)


def get_surprisals_for_strings(
    strings: tuple[str, ...], model: str
) -> SentenceSurprisal:
    return get_surprisals_per_model(strings, (model,))[model]


def get_surprisals_per_model(
    sentences: tuple[str, ...], models: tuple[str, ...]
) -> dict[str, tuple[SentenceSurprisal, ...]]:
    surprisals_per_model = {}
    for model in models:
        logger.debug(f"Running batch for model {model}.")
        preprocessed_sentences = tuple(_string_to_sentence(sentence, model) for sentence in sentences)
        surprisals = get_surprisals(preprocessed_sentences, model)
        surprisals = tuple(map(_reintroduce_padding_tokens, surprisals))
        surprisals_per_model[model] = surprisals
    return surprisals_per_model

def tokenize(s) -> tuple[str, ...]:
    s = re.sub(r"(\w)([\?\.\.,])", r"\1 \2", s)
    return tuple(s.split(" "))


def _join(tokens) -> str:
    return " ".join(tokens)


def _extract_padding_tokens(tokens) -> tuple[frozenset[int], tuple[str, ...]]:
    padding_idxs = set()
    non_padding_tokens = []
    for i, t in enumerate(tokens):
        if t == PADDING:
            padding_idxs.add(i - len(padding_idxs))
        else:
            non_padding_tokens.append(t)
    return frozenset(padding_idxs), tuple(non_padding_tokens)


def _extract_critical_region_idxs(tokens) -> tuple[frozenset[int], tuple[str, ...]]:
    critical_region_idxs = set()
    non_marker_tokens = []

    in_critical_region = False

    curr_token_idx = 0

    for token in tokens:
        token = token.strip() # Needed for Llama that tokenizes with leading whitespace.
        if token in CRITICAL_REGION_MARKERS:
            in_critical_region = not in_critical_region
            continue

        non_marker_tokens.append(token)

        if in_critical_region:
            critical_region_idxs.add(curr_token_idx)

        curr_token_idx += 1

    return frozenset(critical_region_idxs), tuple(non_marker_tokens)


def tokens_to_sentence(token_strings: tuple[str, ...], original_sentence_strings=None) -> Sentence:

    grammatical = True
    if token_strings[0] == _UNGRAMMATICAL:
        token_strings = token_strings[1:]
        grammatical = False
    paddings_idxs, tokens_without_pads = _extract_padding_tokens(token_strings)

    critical_region_idxs, tokens_without_markers = _extract_critical_region_idxs(
        tokens_without_pads
    )

    preprocessed_tokens = []
    for t, token_str in enumerate(tokens_without_markers):
        preprocessed_tokens.append(
            Token(text=token_str, critical_region=t in critical_region_idxs, idx=t)
        )

    if original_sentence_strings == None:
        original_sentence_strings = token_strings

    return Sentence(
        original_token_strings=original_sentence_strings,
        preprocessed_tokens=tuple(preprocessed_tokens),
        padding_idxs=paddings_idxs,
        grammatical=grammatical,
    )


def _get_surprisals_from_openai(
    sentences: tuple[Sentence, ...], engine: str
) -> tuple[SentenceSurprisal, ...]:
    import openai

    openai.api_key = os.getenv("OPENAI_API_KEY")

    time.sleep(1)  # Ugly way to throttle requests.

    response = openai.Completion.create(
        engine=engine,
        echo=True,
        prompt=list(str(x) for x in sentences),
        temperature=0.7,
        max_tokens=0,
        top_p=1,
        frequency_penalty=0,
        presence_penalty=0,
        logprobs=1,
    )

    results = []
    choices = response["choices"]
    for c, choice in enumerate(choices):
        index = choice["index"]
        logprobs = choice["logprobs"]
        token_logprobs = logprobs["token_logprobs"]
        tokens = logprobs["tokens"]

        current_token_idx = 0
        surprisal_tokens = []
        for t, token_text in enumerate(tokens):
            token_logprob = token_logprobs[t]
            if token_logprob is not None:
                surprisal = -1 * token_logprob
            else:
                surprisal = 0.0

            if token_text.startswith(" "):
                current_token_idx += 1

            surprisal_tokens.append(
                Token(
                    text=token_text.strip(), surprisal=surprisal, idx=current_token_idx
                )
            )

        results.append(
            SentenceSurprisal(
                tokens=tuple(surprisal_tokens),
                model=f"gpt3__{engine}",
                original_sentence=sentences[c],
            )
        )

    return tuple(results)


def _reintroduce_padding_tokens(
    surprisal: SentenceSurprisal,
) -> SentenceSurprisal:
    tokens = surprisal.tokens
    new_tokens = list(tokens)

    for padding_idx in surprisal.original_sentence.padding_idxs:
        insertion_points = tuple(
            filter(lambda t: t[1].idx == padding_idx, enumerate(new_tokens))
        )
        insertion_idx, _ = insertion_points[-1]
        new_tokens = (
            new_tokens[:insertion_idx]
            + [Token(text=PADDING, surprisal=np.nan, idx=padding_idx)]
            + new_tokens[insertion_idx:]
        )

    return dataclasses.replace(surprisal, tokens=tuple(new_tokens))


def _align_token_regions_with_original_sentence(
    surprisal: SentenceSurprisal,
) -> SentenceSurprisal:
    orig_token_idx_to_is_critical = {
        i: surprisal.original_sentence.preprocessed_tokens[i].critical_region
        for i in range(len(surprisal.original_sentence.preprocessed_tokens))
    }
    new_tokens = []
    for surprisal_token in surprisal.tokens:
        new_tokens.append(
            dataclasses.replace(
                surprisal_token,
                critical_region=orig_token_idx_to_is_critical[surprisal_token.idx],
            )
        )

    return dataclasses.replace(surprisal, tokens=tuple(new_tokens))


def _cache_key(sentence: Sentence, model: str) -> str:
    return str((tuple(token.text for token in sentence.preprocessed_tokens), model))


def _remove_from_cache(s: str, model):
    key = str((tokenize(s), model))
    _SURPRISAL_CACHE.delete(key)


def remove_model_cache(model):
    query = f"*'{model}'*"
    num_keys = len(_SURPRISAL_CACHE.keys(query))
    response = input(
        f"This will delete {num_keys} entries from cache. Are you sure? Y/n\n"
    )
    if response != "Y":
        return
    total_deleted = 0
    for key in tqdm(_SURPRISAL_CACHE.keys(query)):
        _SURPRISAL_CACHE.delete(key)
        total_deleted += 1
    logger.info(f"Deleted {total_deleted} keys for model {model}")


def remove_from_cache(sentences, models):
    for s in sentences:
        for m in models:
            _remove_from_cache(s, m)


def store_in_cache(model: str, sentence_surprisal: SentenceSurprisal):
    surprisal_tokens = tuple(x.text for x in sentence_surprisal.tokens)
    original_tokens = tuple(
        x.text for x in sentence_surprisal.original_sentence.preprocessed_tokens
    )
    if surprisal_tokens != original_tokens:
        logger.warning(
            f"Cache token mismatch:\n\t{original_tokens}\n\t{surprisal_tokens}"
        )

    _SURPRISAL_CACHE[
        _cache_key(sentence_surprisal.original_sentence, model)
    ] = sentence_surprisal.to_json()


def get_surprisal_from_cache(
    sentence: Sentence, model: str
) -> Optional[SentenceSurprisal]:
    cached_json = _SURPRISAL_CACHE.get(_cache_key(sentence, model))
    if cached_json is None:
        return None
    surprisal = SentenceSurprisal.from_json(cached_json)
    # Replacing `original_sentence` since current `sentence` may contain different paddings.
    return dataclasses.replace(surprisal, original_sentence=sentence)


def _get_surprisals_from_cache(sentences: tuple[Sentence, ...], model: str):
    non_cached_sentences_to_idx = {}
    cached_sentences = {}  # {idx in original list: SentenceSurprisal}
    for i, sentence in enumerate(sentences):
        cached = get_surprisal_from_cache(sentence, model)
        if cached:
            cached_sentences[i] = cached
        else:
            non_cached_sentences_to_idx[sentence] = i

    logger.debug(f"Found {len(cached_sentences)}/{len(sentences)} sentences in cache.")
    return cached_sentences, non_cached_sentences_to_idx


def get_model_base_and_checkpoint(model: str) -> tuple[str, str]:
    if "__" in model:
        model_base, checkpoint = model.split("__", maxsplit=1)
    else:
        model_base, checkpoint = model, None
    return model_base, checkpoint


def _tokenize_for_yedetore_models(sentence: Sentence) -> tuple[Token, ...]:
    tokens = []
    for original_token_idx, original_token in enumerate(sentence.preprocessed_tokens):
        subwords = childes_vocab.split_possesives_and_contractions(
            original_token.text
        ).split(" ")
        for subword in subwords:
            tokens.append(
                Token(
                    text=subword,
                    idx=original_token_idx,
                    critical_region=original_token.critical_region,
                )
            )
    return tuple(tokens)


def _feed_yedetore_get_probabs(net, input_word_ids, is_transformer, dictionary, device):
    # Returns shape (batch, length, vocab).
    net.eval()
    device = next(net.parameters()).device  # Get the device of the model (CPU or GPU)
    input_word_ids = input_word_ids.to(device)

    with torch.no_grad():
        if is_transformer:
            outputs = net(input_word_ids)
        else:
            hidden = net.init_hidden(bsz=1)
            outputs, _ = net(input_word_ids, hidden)

    # Back to (batch, length, vocab) for intuitiveness.
    outputs = outputs.transpose(0, 1)
    return torch.softmax(outputs, dim=-1)


def _get_inputs_for_childes_model(input_tokens, dictionary, device):
    # Yedetore models expect shape (length, batch, vocab).
    length = len(input_tokens)
    input_word_ids = torch.zeros(length, 1, dtype=torch.long)

    for i, token in enumerate(input_tokens):
        if token.text in dictionary.word2idx:
            word_id = dictionary.word2idx[token.text]
        else:
            logger.warning(f"UNK in sentence: {token.text}")
            word_id = dictionary.word2idx["<unk>"]

        input_word_ids[i, 0] = word_id

    input_word_ids = input_word_ids.to(device)
    return input_word_ids


def _get_surprisal_tokens_from_yedetore_model(
    net, input_tokens: tuple[Token, ...], dictionary, device, is_transformer
) -> tuple[Token, ...]:
    input_word_ids = _get_inputs_for_childes_model(input_tokens, dictionary, device)
    probabs = _feed_yedetore_get_probabs(
        net=net,
        input_word_ids=input_word_ids,
        is_transformer=is_transformer,
        dictionary=dictionary,
        device=device,
    ).to(device)

    # Back to (batch, length, vocab) for intuitiveness.
    input_word_ids = input_word_ids.transpose(0, 1)
    input_word_ids = input_word_ids.to(device)

    next_word_probabs = torch.take_along_dim(
        probabs[:, :-1], input_word_ids[:, 1:].unsqueeze(-1), dim=-1
    ).to(device)
    next_word_surprisals = -torch.log(next_word_probabs)
    first_word_zero_surprisals = torch.zeros((next_word_probabs.shape[0], 1, 1)).to(device) # 0712 added for compatibility with GPU

    surprisals = torch.concat(
        [first_word_zero_surprisals, next_word_surprisals],
        dim=1,
    )

    surprisal_tokens = []
    for i, token in enumerate(input_tokens):
        if token.text not in dictionary.word2idx:
            text = "<unk>"
        else:
            text = token.text
        surprisal_tokens.append(
            Token(text=text, surprisal=surprisals[0, i, 0].item(), idx=token.idx)
        )

    return tuple(surprisal_tokens)


def _load_childes_lstm(model_name, device):
    model_id = model_name.split("_")[-1]
    if len(model_id) == 1:
        model_id = "0" + model_id

    return torch.load(
        f"./models/yedetore/lstm/2-800-10-20-0.4-10{model_id}-LSTM-model.pt",
        map_location=device,
    )


def _load_childes_model(model_name, device):
    if "lstm" in model_name:
        return _load_childes_lstm(model_name, device)
    if "transformer" in model_name:
        return _load_childes_transformer(model_name, device)


def _load_childes_transformer(model_name, device):
    import model as yedetore_model

    model_id = model_name.split("_")[-1]
    if len(model_id) == 1:
        model_id = "0" + model_id

    m_state_dict = torch.load(
        f"./models/yedetore/transformer/04-500-800-10-0.2-5.0-04-10{model_id}-Transformer-state-dict.pt",
        map_location=device,
    )

    m = yedetore_model.TransformerModel(
        ntoken=17094, ninp=800, nhead=4, nhid=800, nlayers=4
    )
    m.load_state_dict(m_state_dict)
    return m


def _rsync_retrained_checkpoint(checkpoint, model_path):
    if not model_path.exists():
        utils.rsync_checkpoints_from_jean_zay(checkpoint)
    if not model_path.exists():
        utils.rsync_checkpoints_from_oberon(checkpoint)

def _get_surprisals_from_wikipedia_transformer(
        sentences: tuple[Sentence, ...], model_name: str
):
    model_path = './models/wikipedia_transformer/wikipedia_transformer.pt'

    from modified_external_sources.colorlessgreenRNNs.src.language_models import (
        dictionary_corpus as grnn_dictionary_corpus,
    )

    device = utils.get_device()

    if model_name in _TORCH_MODELS_CACHE:
        torch_model = _TORCH_MODELS_CACHE.get(model_name)
    else:
        torch_model = torch.load(model_path, map_location=device)
        _TORCH_MODELS_CACHE[model_name] = torch_model

    corpus_cache_key = ('wikipedia_transformer', 'wikipedia')
    if corpus_cache_key in _CORPUS_CACHE:
        corpus = _CORPUS_CACHE[corpus_cache_key]
    else:

        corpus = grnn_dictionary_corpus.Corpus(
            datasets_dir=DATA_PATH,
            augmenting_dataset=None,
            base_dataset='wikipedia',
        )
        _CORPUS_CACHE[corpus_cache_key] = corpus

    dictionary = corpus.dictionary

    return _get_surprisals_from_yedetore_model(
        sentences=sentences,
        net=torch_model,
        dictionary=dictionary,
        device=device,
        model_name=model_name,
        is_transformer=True,
    )




def _get_surprisals_from_retrained_transformer(
    sentences: tuple[Sentence, ...], model_name: str
):
    _, checkpoint = get_model_base_and_checkpoint(model_name)
    model_path = "./models/wikipedia_transformer/wikipedia_transformer.pt"
    logger.debug(f"Model path: {model_path}")
    experiment_id = "wikipedia_transformer" # Plaster.

    from modified_external_sources.colorlessgreenRNNs.src.language_models import (
        dictionary_corpus as grnn_dictionary_corpus,
    )

    device = utils.get_device()

    if model_name in _TORCH_MODELS_CACHE:
        torch_model = _TORCH_MODELS_CACHE.get(model_name)
    else:
        torch_model = torch.load(model_path, map_location=device)
        _TORCH_MODELS_CACHE[model_name] = torch_model

    if "childes" in experiment_id:
        dataset_name = "childes"
    elif "wikipedia" in experiment_id:
        dataset_name = "wikipedia"
    elif "count_based_indefinite_article" in experiment_id:
        dataset_name = "count_based_indefinite_article"
    elif "index_based_indefinite_article" in experiment_id:
        dataset_name = "index_based_indefinite_article"

    corpus_cache_key = (experiment_id, dataset_name)
    if corpus_cache_key in _CORPUS_CACHE:
        corpus = _CORPUS_CACHE[corpus_cache_key]
    else:
        if "indefinite_article" in dataset_name:
            corpus = grnn_dictionary_corpus.Corpus(
                datasets_dir=DATA_PATH,
                augmenting_dataset=None,
                base_dataset=dataset_name,
            )
        else:
            corpus = grnn_dictionary_corpus.Corpus(
                datasets_dir=DATA_PATH,
                augmenting_dataset=experiment_id,
                base_dataset=dataset_name,
            )
        _CORPUS_CACHE[corpus_cache_key] = corpus

    dictionary = corpus.dictionary

    return _get_surprisals_from_yedetore_model(
        sentences=sentences,
        net=torch_model,
        dictionary=dictionary,
        device=device,
        model_name=model_name,
        is_transformer=True,
    )


def _get_surprisals_from_yedetore_model(
    sentences,
    net,
    dictionary,
    device,
    model_name,
    is_transformer,
) -> tuple[SentenceSurprisal, ...]:
    sentence_token_lists = tuple(_tokenize_for_yedetore_models(s) for s in sentences)

    net.eval()
    with torch.no_grad():
        results = []
        for token_list, original_sentence in zip(sentence_token_lists, sentences):
            surprisal_tokens = _get_surprisal_tokens_from_yedetore_model(
                net,
                token_list,
                dictionary,
                device,
                is_transformer=is_transformer,
            )
            results.append(
                SentenceSurprisal(
                    tokens=surprisal_tokens,
                    model=model_name,
                    original_sentence=original_sentence,
                )
            )

    return tuple(results)


def _get_surprisals_from_childes_model(
    sentences: tuple[Sentence, ...], model: str
) -> tuple[SentenceSurprisal, ...]:
    device = utils.get_device()

    net = _load_childes_model(model, device)
    dictionary = childes_vocab.Dictionary()
    sentence_token_lists = tuple(_tokenize_for_yedetore_models(s) for s in sentences)

    return _get_surprisals_from_yedetore_model(
        sentences=sentences,
        net=net,
        dictionary=dictionary,
        device=device,
        model_name=model,
        is_transformer="transformer" in model,
    )


def _get_masked_surprisal_hf(
    sentence: Sentence, bert_pipeline, bert_model: str
) -> SentenceSurprisal:
    critical_tokens = [
        (i, x) for i, x in enumerate(sentence.preprocessed_tokens) if x.critical_region
    ]
    try:
        len(critical_tokens) == 1
    except:
        print('ss')
    assert (
        len(critical_tokens) == 1
    ), f"BERT surprisals can only be measured at single masked token, {critical_tokens}, {sentence}"

    targets = [tup[1].text for tup in critical_tokens]
    targets = _get_targets_for_roberta(targets)
    # new: four different targets, with capitalization and sentinel variants.
    target_token_idx = critical_tokens[0][0]
    mask_token = "<mask>" if bert_model.startswith("babylm") else "[MASK]"
    try:
        assert _assert_known_tokens(
            targets, bert_model, bert_pipeline
        ), f"{targets[0]} not in BERT vocabulary."

        masked_str = " ".join(
            [
                token.text if not token.critical_region else mask_token
                for token in sentence.preprocessed_tokens
            ]
        )

        result = _evaluate_bert_pipeline(masked_str, bert_pipeline, targets=targets)
        assert result["token_str"].strip() in targets, f"targets: {targets}"
        probab = result["score"]
        surprisal = -np.log(probab).item()

        tokens = []
        for i, original_token in enumerate(sentence.preprocessed_tokens):
            if i == target_token_idx:
                token_surprisal = surprisal
            else:
                token_surprisal = 0.0
            tokens.append(dataclasses.replace(original_token, surprisal=token_surprisal))

        sentence_surprisal = SentenceSurprisal(
            tokens=tuple(tokens), model=bert_model, original_sentence=sentence
        )
        return sentence_surprisal
    except AssertionError as e:
        return None

def _get_uni_surprisal_hf(sentence: Sentence, bert_pipeline, bert_model: str
) -> SentenceSurprisal:
    pass



def _get_targets_for_roberta(critical_tokens_explicit: list):
    for token in critical_tokens_explicit:  # Supposed to be just one.
        w_sentinel = "Ġ" + token
        capital = token.capitalize()
        capital_w_sentinel = "Ġ" + capital
    texts = [token, capital, w_sentinel, capital_w_sentinel]
    return texts


def _assert_known_tokens(
    targets: list, bert_model: str, bert_pipeline: transformers.Pipeline
) -> bool:
    for token in targets:
        if token in bert_pipeline.tokenizer.get_vocab():
            return True
    return False


def _load_tokenizer_from_ltg() -> BertTokenizer:
    path = os.path.join(os.getcwd(), "that_trace_effect", "ltg-bert", "babylm")
    tokenizer_path = os.path.join(path, "tokenizer.json")
    # tokenizer = PreTrainedTokenizer.from_pretrained(tokenizer_path)
    tokenizer = BertTokenizer.from_pretrained(tokenizer_path)
    return tokenizer


def _evaluate_bert_pipeline(
    masked_str: str, bert_pipeline: transformers.FillMaskPipeline, targets: list
):
    """
    Evaluates surprisals of the targets list as fills for the masked string.
    Used to bypass sub-tokenization of unknown words by tokenizer.
    """
    max_score = 0
    max_result = None
    for target in targets:
        result = bert_pipeline(masked_str, targets=target)[0]
        if result["score"] > max_score and result["token_str"].strip() in targets:
            max_result = result
            max_score = result["score"]
    return max_result


def _get_surprisals_for_fillmask_huggingface(
        sentences: tuple[Sentence, ...],
        model: str,
) -> tuple[SentenceSurprisal, ...]:
    """
    Retrieves surprisals for the given sentences using a HuggingFace model pipeline.
    Models are loaded once per session and reused.
    """
    task = 'fill-mask' if 'bert' in model or 'google' in model else 'text-generation'

    pipeline = _load_model_pipeline(model,task)

    surprisals = []
    for sentence in sentences:
        if MODEL_TRAINING_SIZES_DIRECTIONS[model]['directionality'] == 'bi':
            surprisal = _get_masked_surprisal_hf(sentence, pipeline, model)
        else:
            surprisal = _get_uni_surprisal_hf(sentence, pipeline, model)
        if surprisal is None:
            print("Warning: Failed to compute surprisal for sentence.")
        surprisals.append(surprisal)

    return tuple(surprisals)


def _load_gpt2_model_and_tokenizer(model_name: str):
    """
    Load the model and tokenizer once and store them in global variables.
    """
    global _GPT2_MODEL, _GPT2_TOKENIZER
    if _GPT2_MODEL is None or _GPT2_TOKENIZER is None:
        _GPT2_TOKENIZER = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        _GPT2_MODEL = AutoModelForCausalLM.from_pretrained(model_name, trust_remote_code=True, ignore_mismatched_sizes=True)
        _GPT2_MODEL.eval()  # Set model to evaluation mode

def _get_surprisals_for_gpt2_huggingface(
    sentences: tuple[Sentence, ...],
    model: str,
) -> tuple[SentenceSurprisal, ...]:
    """
    Needed because unidirectional probabilities are received via tokenizer, model
    and not via high-level pipeline.
    """
    logger.debug(f"Running gpt inference for model {model}.")
    model_name = model
    _load_gpt2_model_and_tokenizer(model_name)

    # Access the global model and tokenizer
    global _GPT2_MODEL, _GPT2_TOKENIZER
    tokenizer = _GPT2_TOKENIZER
    model = _GPT2_MODEL
    sentence_surprisals = []
    for sentence in sentences:
        surprisal_tokens = _get_surprisals_for_gpt2_sentence(sentence, tokenizer, model)
        sentence_surprisals.append(
            SentenceSurprisal(
                tokens=tuple(surprisal_tokens),
                model=model_name,
                original_sentence=sentence,
            )
        )
    return sentence_surprisals

def _get_surprisals_for_gpt2_sentence(
        sentence: Sentence,
        tokenizer,
        model,
):
    original_sentence_no_tokenizing = " ".join(sentence.original_token_strings)
    inputs = tokenizer(original_sentence_no_tokenizing, return_tensors="pt")
    input_ids = inputs["input_ids"]
    # Get model outputs.
    with torch.no_grad():
        outputs = model(input_ids, labels=input_ids)
        logits = outputs.logits  # Shape: [batch_size, seq_length, vocab_size]
    probs = torch.softmax(logits, dim=-1)  # Convert logits to probabilities

    # Get surprisals for each token.
    surprisal_tokens = []
    for i in range(input_ids.size(1)):  # Skip the first token
        if i != 0:
            token_id = input_ids[0, i]
            token_prob = probs[0, i - 1, token_id].item()  # Probability of token given its context
            surprisal = -torch.log2(torch.tensor(token_prob)).item()  # Surprisal in bits
            token_text = tokenizer.decode([token_id])  # Decode token
        else:
            surprisal = 0.0
        try:
            surprisal_tokens.append(
                Token(text=sentence.preprocessed_tokens[i].text,
                      surprisal=surprisal,
                      idx=i,
                      critical_region=sentence.preprocessed_tokens[i].critical_region)
            )
        except:
            pass

    return surprisal_tokens


def _load_model_pipeline(model: str, task: str) -> transformers.Pipeline:
    """
    Loads the model pipeline and caches it in memory for reuse.
    If the model is already loaded, retrieves it from the cache.
    """
    if model in _LOADED_PIPELINES:
        return _LOADED_PIPELINES[model]

    if utils.is_jean_zay():
        model_path = model.replace("/", "-")
        model_path = f"./models/{model_path}"
    else:
        model_path = model

    # Load the model pipeline
    pipeline = transformers.pipeline(task, model=model_path)

    # Save it for reuse
    _LOADED_PIPELINES[model] = pipeline
    return pipeline

def get_surprisals(
    sentences: tuple[Sentence, ...], model: str
) -> tuple[SentenceSurprisal, ...]:
    (
        cached_sentences,
        non_cached_sentences_to_idx,
    ) = _get_surprisals_from_cache(sentences, model)
    non_cached_sentences = tuple(non_cached_sentences_to_idx)
    results_from_live_model = {}

    if non_cached_sentences:
        if model == GPT3:  # Shorthand.
            model = f"{GPT3}__{GPT3_DEFAULT_ENGINE}"
        if model.startswith(f"{GPT3}__"):
            _, engine = model.split("__")

            if os.getenv("POS_LM_DEV_MACHINE"):
                logger.warning(
                    f"Dev machine, using cheaper GPT-3 model {_GPT3_CHEAP_ENGINE}."
                )
                engine = _GPT3_CHEAP_ENGINE

            surprisals = _get_surprisals_from_openai(
                non_cached_sentences, engine=engine
            )
        elif model.startswith("wikipedia"):
            surprisals = _get_surprisals_from_wikipedia_transformer(
                non_cached_sentences, model
            )
        elif model.startswith("childes_"):
            surprisals = _get_surprisals_from_childes_model(non_cached_sentences, model)

        elif model.startswith("google-bert") or model.startswith("babylm"):
            surprisals = _get_surprisals_for_fillmask_huggingface(
                non_cached_sentences, model=model
            )

        elif "gpt" in model or model == "TinyLlama/TinyLlama-1.1B-step-50K-105b":
            surprisals = _get_surprisals_for_gpt2_huggingface(
                non_cached_sentences, model=model
            )

        elif "llama" in model or "mistral" in model:
            llm = _load_llama_model(model)
            surprisals = get_surprisals_from_llama(llm=llm, sentences=non_cached_sentences, model=model)

        else:
            raise Exception("Model not supported.")

        for sentence_surprisal in surprisals:
            try:
                results_from_live_model[
                    non_cached_sentences_to_idx[sentence_surprisal.original_sentence]
                ] = sentence_surprisal
            except:
                logger.debug(f"Problematic sentence: {sentence_surprisal}")

    results = []
    for i, sentence in enumerate(sentences):
        if i in cached_sentences:
            results.append(cached_sentences[i])
        else:
            try:
                sentence_surprisal = results_from_live_model[i]
            except KeyError:
                logger.debug(f"Problematic sentence: {sentence_surprisal}")
            if sentence_surprisal != None:
                store_in_cache(model, sentence_surprisal)
                results.append(sentence_surprisal)

    return tuple(map(_align_token_regions_with_original_sentence, results))



def normalize_training_file_string(s):
    s = re.sub(r" <eos>\n$", "", s)
    return re.sub(r" 's", "'s", s)


def load_grammars_toml() -> dict:
    with open("grammars.toml", "r") as f:
        return toml.load(f)


def load_grammars(
    names_size, retraining_corpus=False
) -> dict[str, dict[str, tuple[nltk.CFG, ...]]]:
    # {"ATB": {"FG": (grammar1, grammar2, ...), "XG": ..., "FX": ..., "XX: ... }, "PG": {...}, ... }
    grammars = collections.defaultdict(lambda: collections.defaultdict(list))
    config = load_grammars_toml()

    if retraining_corpus:
        grammar_type = "RETRAINING_GRAMMARS"
    else:
        grammar_type = "GRAMMARS"

    base_s_derivations = config["BASE_S_DERIVATIONS"]
    base_grammar_str = config["BASE_GRAMMAR"]
    names_grammar_str = config[f"NAMES_{names_size.upper()}"]

    for p, phenomenon in enumerate(config["PHENOMENA"]):
        phenomenon_grammars = config[phenomenon][grammar_type]

        for g, grammar_str in enumerate(phenomenon_grammars):
            for condition, s_derivation_str in base_s_derivations.items():
                full_grammar_str = (
                    s_derivation_str
                    + "\n"
                    + base_grammar_str
                    + "\n"
                    + names_grammar_str
                    + "\n"
                    + grammar_str
                )
                grammar = nltk.CFG.fromstring(full_grammar_str)

                grammars[phenomenon][condition].append(grammar)

    ret = {}
    for x, y in grammars.items():
        ret[x] = {y: tuple(z) for y, z in grammars[x].items()}

    return ret


def _break_cfg_terminals_into_single_tokens(tokens: tuple[str, ...]) -> tuple[str, ...]:
    # Rules such as A -> "w1 w2" yield a tuple `('w1 w2',)`, break it into `('w1', 'w2',)`.
    single_words = ()
    for t in tokens:
        single_words += tokenize(t)
    return single_words


def _merge_possessives(tokens: tuple[str, ...]) -> tuple[str, ...]:
    new_tokens = []

    if not isinstance(tokens, tuple):
        tokens = tuple(tokens)

    i = 0
    while i < len(tokens):
        if i < len(tokens) - 1 and tokens[i + 1] == "'s":
            new_tokens.append("".join(tokens[i : i + 2]))
            i += 2
        else:
            new_tokens.append(tokens[i])
            i += 1
    return tuple(new_tokens)


def _get_terminals(tree):
    curr_terminals = []
    for daughter in tree:
        if isinstance(daughter, nltk.Tree):
            curr_terminals += _get_terminals(daughter)
        else:
            curr_terminals += [(tree.label(), daughter)]

    return curr_terminals


def grammar_output_to_sentence(tokens: tuple[str, ...]) -> Sentence:
    tokens = _break_cfg_terminals_into_single_tokens(tokens)
    tokens = _merge_possessives(tokens)
    return tokens_to_sentence(tokens)


def get_lexical_choices(
    output_tokens: tuple[str, ...], grammar: nltk.CFG
) -> frozenset[tuple[str, str]]:
    # Ugly way to get derivation choices which NLTK doesn't provide easily. Assuming grammar is unambiguous.

    parser = earleychart.EarleyChartParser(grammar)
    trees = tuple(parser.parse(output_tokens))
    assert len(trees) == 1

    terminals = _get_terminals(trees[0])

    category_to_terminal = {}

    for category, terminal in terminals:
        if len(grammar._lhs_index[nltk.Nonterminal(category)]) < 2:
            continue
        category_to_terminal[category] = terminal

    return frozenset(category_to_terminal.items())


def generate_sentences_from_cfg(grammar: nltk.CFG) -> Iterable[Sentence]:
    for grammar_output in generate.generate(grammar):
        yield grammar_output_to_sentence(grammar_output)


def iterate_phenomenon_sentences(
    phenomenon, names_size="small", conditions=None, retraining_corpus=False
):
    phenomenon_to_grammars = load_grammars(
        names_size, retraining_corpus=retraining_corpus
    )
    for curr_condition, curr_grammars in phenomenon_to_grammars[phenomenon].items():
        if conditions is not None:
            if curr_condition not in conditions:
                continue

        for grammar in curr_grammars:
            for sentence in generate_sentences_from_cfg(grammar):
                yield sentence


def _get_superset_sentences(
    lex_choices: tuple[tuple[str, str], ...], mapping: dict
) -> tuple[int, ...]:
    containing_sets = []
    for lex_choice in lex_choices:
        containing_sets.append(mapping[lex_choice])
    return tuple(functools.reduce(set.intersection, containing_sets))


def sample_interaction_tuples(
    sentence_df: pd.DataFrame,
    sample_size: int,
    seed: int,
) -> tuple[tuple[int, int, int, int], ...]:
    """
    1. For each condition, calculate mapping: {lexical choice -> all sentences that contain this lexical choice}.
    Repeat sample_size times:
    2. Select random [+f+g] sentence.
    3. Get all its [+f-g] and [-f+g] supersets based on mappings from (1).
    4. Select one random sentence from each superset.
    5. For each sentence from (4), find all supersets in [-f-g].
    6. Select random sentence from intersection of the sets in (5).
    """
    utils.seed(seed)

    mappings = {}
    logger.info("Populating condition {lexical_choice -> sentence index} mappings...")
    progress = tqdm(total=len(sentence_df))
    for condition in CONDITIONS:
        mapping = collections.defaultdict(set)
        condition_rows = sentence_df[sentence_df.condition == condition]
        for idx, row in condition_rows.iterrows():
            lex_choices = row["lexical_choices"]
            for lex_choice in lex_choices:
                mapping[lex_choice].add(idx)
            progress.update(1)
        mappings[condition] = mapping

    pfpg_rows = sentence_df[sentence_df.condition == PLUS_FILLER_PLUS_GAP]

    logger.info("Sampling tuples...")
    progress = tqdm(total=sample_size)
    tuples = set()
    while len(tuples) < sample_size:
        pfpg_idx = random.randrange(len(pfpg_rows))
        pfpg_row = pfpg_rows.iloc[pfpg_idx]
        pfpg_lex_choices = pfpg_row["lexical_choices"]
        pfpg_to_mfpg_supersets = _get_superset_sentences(
            pfpg_lex_choices, mappings[MINUS_FILLER_PLUS_GAP]
        )
        pfpg_to_pfmg_supersets = _get_superset_sentences(
            pfpg_lex_choices, mappings[PLUS_FILLER_MINUS_GAP]
        )
        mfpg_index = random.choice(pfpg_to_mfpg_supersets)
        pfmg_index = random.choice(pfpg_to_pfmg_supersets)

        mfpg_lex_choices = sentence_df.iloc[mfpg_index]["lexical_choices"]
        pfmg_lex_choices = sentence_df.iloc[pfmg_index]["lexical_choices"]

        mfpg_to_mfmg_supersets = _get_superset_sentences(
            mfpg_lex_choices, mappings[MINUS_FILLER_MINUS_GAP]
        )
        pfmg_to_mfmg_supersets = _get_superset_sentences(
            pfmg_lex_choices, mappings[MINUS_FILLER_MINUS_GAP]
        )
        pfmg_to_mfmg_supersets_intersection = tuple(
            set(mfpg_to_mfmg_supersets) & set(pfmg_to_mfmg_supersets)
        )
        mfmg_idx = random.choice(pfmg_to_mfmg_supersets_intersection)
        final_tuple = (pfpg_idx, mfpg_index, pfmg_index, mfmg_idx)

        if final_tuple in tuples:
            continue

        tuples.add(final_tuple)
        progress.update(1)

    return tuple(tuples)


def get_interaction_dataframe(experiment_id):
    interaction_path = DATA_PATH / f"{experiment_id}__interactions.pickle"
    if pathlib.Path(interaction_path).exists():
        with open(interaction_path, "rb") as f:
            return pickle.load(f)

    tuples_id = get_tuples_id_from_experiment_id(experiment_id)
    with (DATA_PATH / f"{tuples_id}.pickle").open("rb") as f:
        sampled_tuple_idxs = pickle.load(f)

    with (DATA_PATH / f"{experiment_id}__surprisals.pickle").open("rb") as f:
        surprisals_df = pickle.load(f)

    original_sentence_idx_to_row_idx = {
        row["original_sentence_index"]: row_idx
        for row_idx, row in surprisals_df.iterrows()
    }

    result_rows = []
    for tuple_idxs in tqdm(sampled_tuple_idxs):
        tuple_df_idxs = [original_sentence_idx_to_row_idx[idx] for idx in tuple_idxs]
        i1, i2, i3, i4 = tuple_df_idxs

        # Success criterion for net:
        #    ([+F,+G] - [+F,-G]) <? ([-F,-G] - [-F,+G])
        # => ([+F,+G] - [-F,+G]) - ([+F,-G] - [-F,-G]) <? 0
        interaction = (
            surprisals_df["critical_surprisal_average"][i1]
            - surprisals_df["critical_surprisal_average"][i2]
        ) - (
            surprisals_df["critical_surprisal_average"][i3]
            - surprisals_df["critical_surprisal_average"][i4]
        )

        condition_to_sentence = {
            surprisals_df["condition"][i]: surprisals_df["sentence"][i]
            for i in tuple_df_idxs
        }
        condition_to_surprisal = {
            f"{surprisals_df['condition'][i]} surprisal": surprisals_df[
                "critical_surprisal_average"
            ][i]
            for i in tuple_df_idxs
        }

        delta_plus_filler = (
            condition_to_surprisal[f"{PLUS_FILLER_PLUS_GAP} surprisal"]
            - condition_to_surprisal[f"{PLUS_FILLER_MINUS_GAP} surprisal"]
        )
        delta_minus_filler = (
            condition_to_surprisal[f"{MINUS_FILLER_PLUS_GAP} surprisal"]
            - condition_to_surprisal[f"{MINUS_FILLER_MINUS_GAP} surprisal"]
        )

        result_rows.append(
            {
                **condition_to_sentence,
                **condition_to_surprisal,
                "delta_plus_filler": delta_plus_filler,
                "delta_minus_filler": delta_minus_filler,
                "interaction": interaction,
                "original_idxs": tuple_idxs,
            }
        )

    interaction_df = pd.DataFrame(result_rows)
    interaction_df.reset_index(inplace=True)
    interaction_df.to_csv(interaction_path.with_suffix(".csv"))
    with open(interaction_path, "wb") as f:
        pickle.dump(interaction_df, f)

    return interaction_df

def get_critical_tokens(sentence_surprisal: SentenceSurprisal):
    return [token for token in sentence_surprisal.tokens if token.critical_region]

def get_critical_token_strings(tokens: tuple[Token, ...]):
    return [token.text for token in tokens]

def get_critical_surprisals(
    sentence_surprisal: SentenceSurprisal,
):
    return [token.surprisal for token in get_critical_tokens(sentence_surprisal)]

def get_surprisal_sum(sentence_surprisal: SentenceSurprisal) -> float:
    return sum(token.surprisal for token in sentence_surprisal.tokens)
def send_sentences_to_cache_by_batch(
    uniques_flat_df: np.ndarray, model: str, batch_size: int
):
    progress_bar = tqdm(total=len(uniques_flat_df))
    for batch_start in range(0, len(uniques_flat_df), batch_size):
        batch_sentences = uniques_flat_df[batch_start : batch_start + batch_size]
        get_surprisals_for_strings(batch_sentences, model)  # Send to cache.
        progress_bar.update(batch_size)

def get_surprisals_from_llama(llm, sentences: tuple[Sentence, ...], model):
    results = []
    for sentence in sentences:
        surprisal_tokens = get_llama_surprisal_for_sentence(llm, sentence) # Returns list of Token objects with surprisals filled in, indices and critical regions indicated.
        results.append(
            SentenceSurprisal(
                tokens=tuple(surprisal_tokens),
                model=model,
                original_sentence=sentence,
            )
        )
    return tuple(results)

def get_llama_surprisal_for_sentence(llm, sentence: Sentence):
    """"
    Returns list of token objects with surprisals inside.
    """

    llm.reset() # Ensure no carry over from previous sentences
    original_sentence_no_tokenizing = " ".join(sentence.original_token_strings)
    tokenized = llm.tokenize(original_sentence_no_tokenizing.encode('utf-8'), add_bos=True)
    a = str(sentence)
    for token in tokenized:
        b = llm.detokenize([token])
    b = llm.detokenize(tokenized)
    surprisal_tokens = []
    llm.eval(tokenized)
    for i, token in enumerate(tokenized): # Token is an encoded number.
        if i == 0:
            surprisal_of_actual_ith_token = 0.0 # Skip first word - put dummy value as surprisal.
        else:
            prediction_on_ith_token = llm.scores[i]
            probabilities_on_ith_token = softmax(prediction_on_ith_token)
            probab_of_actual_ith_token = probabilities_on_ith_token[token]
            surprisal_of_actual_ith_token = float(-np.log(probab_of_actual_ith_token))
        try:
            surprisal_tokens.append(
                Token(text=sentence.preprocessed_tokens[i].text,
                      surprisal=surprisal_of_actual_ith_token,
                      idx=i,
                      critical_region=sentence.preprocessed_tokens[i].critical_region
                )
            )
        except IndexError:
            print('wat')
    return surprisal_tokens
def _load_llama_model(modelname):
    global _MY_LLAMA_MODEL
    try:
        _MY_LLAMA_MODEL
    except NameError:
        use_gpu = torch.cuda.is_available()  # Check if GPU is available.
        if utils.is_oberon_cluster():
            print('is_oberon_cluster')
            if 'mistral' in modelname:
                gguf = 'model-ff82381e2bea.gguf'
            else:
                gguf = "model-dde5aa3fc5ff.gguf" # For llama
            model_path = os.path.join(OOLAMA_MODELS_COML_PATH, modelname, gguf)
            _MY_LLAMA_MODEL = Llama(
                model_path=model_path,
                logits_all=True,
                n_threads=8,
                n_gpu_layers=-1 if use_gpu else 0,  # Enable GPU offloading
            )
        else:
            _MY_LLAMA_MODEL = Llama.from_pretrained(
                repo_id="Qwen/Qwen2-0.5B-Instruct-GGUF",
                filename="*q8_0.gguf",
                logits_all=True,
                n_gpu_layers=-1 if use_gpu else 0,  # Enable GPU offloading
            )

    return _MY_LLAMA_MODEL


### IMPOSSIBLE LANGUAGES PART OF LIB ###

def visualize_sentences(sentences, nlp:spacy.Language):
    parsed_sentences = []
    for sentence in sentences:
        doc = nlp(sentence)
        parsed_sentences.append(doc)
    displacy.serve(parsed_sentences, style="dep", host="127.0.0.1", port=5000)

def find_verbs(doc: spacy.tokens.Doc):
    """
    Given sentence as Doc, returns indices and Spacy token objects of verbs.
    Verbs include auxiliaries as well.
    """
    verbs_and_aux = [(index, doc[index]) for index in range(len(doc)) if doc[index].pos_ == "VERB" or doc[index].pos_ == "AUX"]
    return verbs_and_aux

def is_singular_noun(word:str, nlp:spacy.Language):
    """
    Checks if word is noun.
    """
    doc = nlp(word)
    for token in doc:
        if token.tag_ == "NN":
            return True
    return False
def find_closest_noun(doc: spacy.tokens.Doc, index: int, direction: str):
    """
    Returns Token object of closest noun to index from direction = left/right
    """
    assert direction in {'left','right'}
    if direction == 'left':
        found_verb = False
        running_index = index - 1
        while running_index >= 0:
            curr_token = doc[running_index]
            if curr_token.pos_ in {"NOUN", "PRON", "PROPN"}:
                if not curr_token.tag_.startswith('W') or curr_token.tag_.startswith('D'): # Exclude wh words and determiners
                    return curr_token
            running_index -= 1
        # if no noun was found
        return None

    if direction == 'right': #todo: implement right direction.
        pass

def generate_nouns():
    """
    Returns tuple of random nouns based on https://www.mit.edu/~ecprice/wordlist.10000
    """
    l = []
    with open ('noun_list.txt', 'r') as file:
        for word_line in file:
            word = word_line.strip()
            l.append(word)
    return tuple(l)


def partition_noun_list(noun_pipeline: tuple, method: str):
    """
    Partition into two lists that are supposed to receive different indefinite articles.
    Partition depends on method:
    If method == 'regular', partition by whether first letter is consonant/vowel
    If method == 'impossible', partition by whether word is strictly shorter than 5 or not.
    Returns dict with 'a' and 'an' as keys and their corresponding correct nouns as values.
    """
    articles = {
        'a': [],
        'an': [],
    }
    if method == 'regular':
        for word in noun_pipeline:
            if word[0] in VOWELS:
                articles['an'].append(word)
            else:
                articles['a'].append(word)
    if method == 'impossible':
        for word in noun_pipeline:
            if len(word) <= 5:
                articles['an'].append(word)
            else:
                articles['a'].append(word)
    return articles

def insert_criticals(sentence: list, string: str):
    """
    Insert critical markers around string.
    """
    copy = list(sentence)
    for i in range(len(copy)):
        if copy[i] == string:
            if i < len(copy) - 1:  # not at last index
                copy.insert(i, "_")
                copy.insert(i + 2, "_")
                break
            else:
                copy.insert(i, "_")
                copy.append("_")
    return copy