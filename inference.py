#inference
# contains unified script for creating inference outputs based on a list of Paradigm objects
from datetime import datetime, time
from collections import Counter
from models_config import *

import copy

import torch

import lib
import generate_paradigms
import numpy as np
import random
import json
import pandas as pd
import sys
from loguru import logger


SEED = 47
_BATCH_SIZE = 100
_SAMPLE_SIZE = 8000

FOLDER_PATH = "./modified_external_sources/lm_povstim_with_childes"
if FOLDER_PATH not in sys.path:
    sys.path.append(FOLDER_PATH)


def _inference_by_models(phenomenon, models, sample_size, seed):
    """
    Returns dict of model to dataframe.
    """
    data = generate_paradigms.generate_paradigms(phenomenon)
    logger.debug(f"Data generated for phenomenon {phenomenon}.")
    dataframes = {}
    for model in models:
        torch.cuda.empty_cache()
        logger.debug(f"Performing inference for model {model}.")
        all_sentences = []
        d_copy = copy.deepcopy(data)

        if seed:
            random.seed(seed)
            d_copy = random.sample(d_copy, sample_size)
        sentences_flat = []
        for i in range(len(d_copy)):
            paradigm_with_criticals = _insert_criticals_by_model(d_copy[i], model, phenomenon)
            d_copy[i] = paradigm_with_criticals
            for condition in paradigm_with_criticals.conditions:
                sentences_flat.append(paradigm_with_criticals.conditions[condition][0])
        sentences_flat_no_dupes = np.unique(np.array(sentences_flat))
        lib.send_sentences_to_cache_by_batch(
            uniques_flat_df=sentences_flat_no_dupes,
            model=model,
            batch_size=_BATCH_SIZE,
        )


        logger.debug(f"Finished running by batch for model {model}")
        surprisal_df_for_model, problematic_sentences = _create_df_from_paradigms(d_copy, model, seed) # df contains surprisals pulled from cache.
        logger.debug(f"There were {problematic_sentences} problematic sentences.")
        dataframes[model] =  surprisal_df_for_model

    return dataframes


def _create_df_from_paradigms(paradigms, model, seed):
    rows = []
    problematic_sentences = 0
    for paradigm in paradigms: # Every paradigm is a df row.
        critical_region_lengths = []
        is_problematic = False
        row = {}  # Dictionary to hold values for the current row
        for condition in paradigm.conditions:
            # Compute values for sentence
            sentence = [paradigm.conditions[condition][0]]
            grammaticality = paradigm.conditions[condition][1]
            try:
                surprisal = lib.get_surprisals_for_strings(sentence, model=model)[0]
            except IndexError:
                is_problematic = True
                break
            if paradigm.phenomenon == 'q_floating':
                condition = f"grammatical_{condition}" if grammaticality else f"ungrammatical_{condition}"

            surprisal_sum = lib.get_surprisal_sum(surprisal)
            critial_region_sum = sum(lib.get_critical_surprisals(surprisal))
            row[f'{condition}_sentence'] = str(surprisal.original_sentence)
            row[f'{condition}_tokens'] = json.dumps([token.text for token in surprisal.tokens])
            row[f'{condition}_original_tokens'] = json.dumps([token.text for token in surprisal.original_sentence.preprocessed_tokens])
            row[f'{condition}_critical_tokens'] = lib.get_critical_token_strings(lib.get_critical_tokens(surprisal))
            critical_region_lengths.append(len(lib.get_critical_tokens(surprisal)))
            row[f'{condition}_surprisal_whole_sentence'] = surprisal_sum
            row[f'{condition}_surprisal_critical_region'] = critial_region_sum

        if is_problematic or len(set(critical_region_lengths)) != 1:
            logger.debug('Sentence skipped because of different length critical regions.')
            problematic_sentences += 1
        row['type'] = paradigm.type
        row['model'] = model
        row['seed'] = seed
        rows.append(row)
    df = pd.DataFrame(rows)
    return df, problematic_sentences



def _insert_criticals_by_model(paradigm: generate_paradigms.Paradigm, model_name: str, phenomenon: str):
    direction = MODEL_TRAINING_SIZES_DIRECTIONS[model_name]['directionality']

    filled_paradigm = _insert_criticals(paradigm, direction=direction, phenomenon=phenomenon)
    return filled_paradigm

def _insert_criticals(paradigm: generate_paradigms.Paradigm, direction, phenomenon):
    ### PLASTER: DETERMINE INDEX BY PHENOMENON TYPE ###

    _type = paradigm.type
    if phenomenon == 'q_floating':
        return paradigm
    if phenomenon == 'pic':
        if _type == 'agentive':
            index = -2
        elif _type == 'gerund':
            index = -3
        elif _type == 'participial':
            index = -3
    elif phenomenon == 'tte':
        index = -2
    elif phenomenon == 'atb' or phenomenon == 'pg':
        index = find_first_diverging_index(paradigm.conditions['plus_filler_minus_gap'][0], paradigm.conditions['plus_filler_plus_gap'][0])
    elif phenomenon == 'q_raising_non_raising':
        if direction == 'uni':
            return paradigm # Unchanged.
        else:
            for condition, sentence_tuple in paradigm.conditions.items():
                sentence = sentence_tuple[0].split()
                grammaticality = sentence_tuple[1]
                index = float('-inf')
                for i, value in enumerate(sentence):
                    if value == "_":
                        index = i
                        break
                sentence.pop()
                sentence.insert(index+2, "_")
                paradigm.conditions[condition] = (" ".join(sentence), grammaticality)

    for condition,sentence_tuple in paradigm.conditions.items():
        sentence = sentence_tuple[0].split()
        grammaticality = sentence_tuple[1]
        if direction == "uni" and phenomenon == 'pic':
            sentence.insert(index, "_")
            sentence.append("_")
        elif phenomenon == "atb" or phenomenon == "pg":
            sentence.insert(index, "_")
            sentence.insert(index + 2, "_")
        else:
            sentence.insert(index, "_")
            try:
                sentence.insert(index + 1, "_")
            except IndexError:
                sentence.append("_")

        paradigm.conditions[condition] = (" ".join(sentence), grammaticality)
    return paradigm


def find_first_diverging_index(s1: str, s2: str) -> int:
    words1 = s1.split()
    words2 = s2.split()
    min_length = min(len(words1), len(words2))

    for i in range(min_length):
        if words1[i] != words2[i]:
            return i  # Return index of the first differing word
    return min_length if len(words1) != len(
        words2) else -1  # Return index where one endsdef inference(phenomenon, seeds, models=MODELS, sample_size=_SAMPLE_SIZE):
    # model_dfs_for_all_seeds = []
    # for seed in seeds: # Each experiment
    #     model_df_dict = _inference_by_models(phenomenon, models, sample_size, seed)
    #     model_dfs_for_all_seeds.append(model_df_dict)
    # to_merge = []
    # for d in model_dfs_for_all_seeds:
    #     for model_name, df in d.items():
    #         to_merge.append(df)
    # result_df = pd.concat(to_merge, ignore_index=True)
    # return result_df


def inference(phenomenon, seeds, models=MODELS, sample_size=_SAMPLE_SIZE):
    model_dfs_for_all_seeds = []
    for seed in seeds: # Each experiment
        model_df_dict = _inference_by_models(phenomenon, models, sample_size, seed)
        model_dfs_for_all_seeds.append(model_df_dict)
    to_merge = []
    for d in model_dfs_for_all_seeds:
        for model_name, df in d.items():
            to_merge.append(df)
    result_df = pd.concat(to_merge, ignore_index=True)
    return result_df

if __name__ == '__main__':
    df_pic = _inference_by_models('pic', MODELS , 1000, 42)
    logger.debug('Finished PiC, doing TTE.')
    df_tte = _inference_by_models('tte', MODELS , 1000, 42)