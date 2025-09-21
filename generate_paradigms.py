import itertools
import os
import sys

import yaml
import lib
import pandas as pd
from typing import List

# Script constants.
_PHENOMENA = ('pic','tte')
_TEMPLATE_CONFIG = 'template_config.yaml'

class Paradigm:
    def __init__(self, phenomenon, conditions, type):
        self.conditions = conditions # Dict - sentence to grammaticality boolean
        self.phenomenon = phenomenon
        self.type = type

    def __str__(self):
        # Return the string representation of the self.sentences dictionary
        return str(self.conditions)

    def __repr__(self):
        return f"Paradigm(phenomenon={self.phenomenon}, type={self.type}, conditions={self.conditions})"



def _read_templates(phenomenon):
    """
    Read from part of YAML config file corresponding to phenomenon.
    rtype: dict (p_config) with all variables
    """
    filename = _TEMPLATE_CONFIG
    with open(filename, 'r') as file:
        config = yaml.safe_load(file)
    resolved_config = resolve_references(config)
    p_config = resolved_config[phenomenon]
    return p_config

def _iterate_grid_combinations(grid):
    arg_names = list(grid.keys())
    arg_products = itertools.product(*grid.values())
    for arg_product in arg_products:
        yield {arg: val for arg, val in zip(arg_names, arg_product)}


def resolve_references(config):
    resolved_config = config.copy()

    # Add all top-level variables to a dictionary for reference
    variable_mapping = {k: v for k, v in config.items() if not isinstance(v, list)}

    # Resolve references in template grids
    for grid in resolved_config.get("template_grids", []):
        for key, value in grid["grid"].items():
            if isinstance(value, str) and value in variable_mapping:
                grid["grid"][key] = variable_mapping[value]

    return resolved_config


def _fill_verb_pic(tokens: list, combination: dict, type: str):
    if type == 'agentive':
        tokens = [
            m.replace("_AGENTIVE", combination["_VERB_AGENTIVE"][1])
            for m in [
                s.replace("_VERB", combination["_VERB_AGENTIVE"][0]) for s in tokens
            ]
        ]

    elif type == 'participial':
        tokens = [
            r.replace("_SUBJECT", combination["_PARTICIPIAL_PAIR"][0])
            for r in [
                m.replace("_PREP", combination["_PARTICIPIAL_PAIR"][1])
                for m in [
                    s.replace(
                        "_PARTICIPIAL", combination["_PARTICIPIAL_PAIR"][1].split()[0]
                    )
                    for s in tokens
                ]
            ]
        ]

    elif type == 'gerund':
        tokens = [
            m.replace("_VERB", combination["_GERUND_VERB_PAIRS"][0])
            for m in [
                s.replace("_GERUND", combination["_GERUND_VERB_PAIRS"][1])
                for s in tokens
            ]
        ]
    return " ".join(tokens)


def _fill_verb_tte(tokens: list, combination: dict, type: str):
    pass


def generate_template_sentences(phenomenon, p_data):
    """
    Generates list of a all template sentences (_TARGET tokens are not filled).
    Based on template_grid.
    Each template sentence will correspond to a paradigm.
    Receives a p_data object (from reading templates).
    """
    sentences = []
    for template_grid in p_data['template_grids']:
        grid = template_grid['grid']
        p_grid = {key: p_data[value] for key,value in grid.items()}
        template_str = template_grid["template"]
        for combination in _iterate_grid_combinations(p_grid):
            curr_tokens = list(lib.tokenize(template_str))
            for key, val in combination.items():
                for i, token in enumerate(curr_tokens):
                    if token == key:
                        curr_tokens[i] = val
            if phenomenon == 'pic': # Plaster.
                filled = _fill_verb_pic(curr_tokens, combination, template_grid["type"])
                return_dict = {
                    'sentence': filled,
                    'type': template_grid['type']
                }
            elif phenomenon == 'tte':
                filled = " ".join(curr_tokens)
                return_dict = {
                'sentence': filled,
                'type': template_grid['type'],
                'target_subject': combination['_TARGET_SUBJECT'],
                'target_verb': combination['_TARGET_VERB'],
                'complementizer': combination['_COMPLEMENTIZER'],
            }

            elif phenomenon == 'q_floating':
                return_dict = {
                    'sentence': " ".join(curr_tokens),
                    'targets': combination['_TARGETS'],
                    'type': template_grid['type']
                }

            elif phenomenon == 'atb':
                return_dict = {
                    'sentence': " ".join(curr_tokens),
                    'type': template_grid["type"]
                }
            sentences.append(return_dict)
    sentences_df = pd.DataFrame(sentences)
    sentences_df = sentences_df.drop_duplicates(subset='sentence') # 25.11: fixes further duplicate problems
    return sentences_df  # Dataframe of lists.

def _sentence_target_fill_pic(row:pd.Series, p_data):
    """
    Returns list of paradigm objects.
    """
    sentence = row['sentence']
    type = row['type']
    pair_vocab = p_data['target_pairs']
    paradigms = []
    for pair in pair_vocab:
        mid = sentence.replace("_TARGET_PLURAL", pair[1])
        grammatical = mid.replace("_TARGET", pair[0]).capitalize()
        ungrammatical = mid.replace("_TARGET", pair[1]).capitalize()
        sentence_instance = {'singular': (grammatical, True), 'plural': (ungrammatical, False)}
        paradigms.append(Paradigm(phenomenon='pic',conditions=sentence_instance,type=type))
    return paradigms

def _sentence_target_fill_tte(row:pd.Series, p_data):
    sentence = row['sentence']
    type = row['type']
    condition_to_alternation = {
        "plus_that_plus_trace": (True, True),
        "plus_that_minus_trace": (True, False),
        "minus_that_plus_trace": (False, True),
        "minus_that_minus_trace": (False, False),
    }
    condition_to_sentence = dict.fromkeys(condition_to_alternation.keys())

    for condition in condition_to_alternation.keys():
        first_bool, second_bool = condition_to_alternation[condition]
        instance = sentence.split()
        # Alternate +-comp, +-trace.
        for i in range(len(instance)):
            token = instance[i]
            if token == row['complementizer']:
                # If "that" boolean == False, replace comp with empty string.
                instance[i] = "" if not first_bool else instance[i]
            if token == row['target_subject']:
                # If "trace" boolean == True, replace subject with empty string.
                if second_bool:
                    instance[i] = ""
                    instance.append(row['target_subject']) #25.11 - so sentences will be hte same length

        condition_to_sentence[condition] = (" ".join([s.lower() for s in instance if s.strip()]).capitalize(), False if condition == 'plus_that_plus_trace' else True)
    return [Paradigm(phenomenon='tte',conditions=condition_to_sentence,type=type)]



def fill_targets(sentences: pd.DataFrame, phenomenon: str, p_data: dict):
    #sentences = sentences.sort_values(by='type', key=lambda x: x != 'indicative_complicated')
    paradigm_list = []
    for index, row in sentences.iterrows():
        if phenomenon == 'pic':
            paradigms = _sentence_target_fill_pic(row, p_data) # List of paradigms of filled sentences
        elif phenomenon == 'tte':
            paradigms = _sentence_target_fill_tte(row, p_data)
        elif phenomenon == 'q_floating':
            paradigms = _sentence_target_fill_q_floating(row, p_data)
        elif phenomenon == 'atb' or phenomenon == 'pg':
            paradigms = _sentence_target_fill_atb_pg(row, p_data, phenomenon)
        paradigm_list.extend(paradigms)
    return paradigm_list

def _sentence_target_fill_atb_pg(row, p_data, phenomenon):
    """
    Replace "x" token with object / NULL for ATB / PG conditions.
    """
    sentence = row['sentence']
    type = row['type']
    object = p_data['_OBJ_TO_FILL']
    paradigms = []
    for obj in object:
        grammatical = sentence.replace("X", "")
        ungrammatical = sentence.replace("X", obj)
        sentence_instance = {'plus_filler_minus_gap': (ungrammatical, False), 'plus_filler_plus_gap': (grammatical, True)}
        paradigm = Paradigm(phenomenon=phenomenon, conditions=sentence_instance, type=type)
        paradigms.append(paradigm)
    return paradigms

def generate_paradigms(phenomenon):
    if phenomenon == 'pg':
        filename = f'{phenomenon}_data.csv'
        data = pd.read_csv(filename)
        target_filled_paradigms = []
        for _, row in data.iterrows():
            minus_gap_sentence = row["PLUS_FILLER_MINUS_GAP"]
            plus_gap_sentence = row["PLUS_FILLER_PLUS_GAP"]
            paradigm = Paradigm (
                conditions= {
                    'plus_filler_minus_gap': (minus_gap_sentence, False),
                    'plus_filler_plus_gap': (plus_gap_sentence, True),
                },
                phenomenon=phenomenon,
                type=phenomenon,
            )
            target_filled_paradigms.append(paradigm)
    else:
        p_data = _read_templates(phenomenon)
        templates = generate_template_sentences(phenomenon, p_data)
        target_filled_paradigms = fill_targets(templates, phenomenon, p_data) # Paradigm objects.
    return target_filled_paradigms


def _sentence_target_fill_q_floating(row, p_data):
    sentence = row['sentence'].split()
    target = row['targets']
    _type = row['type']
    stop_index = sentence.index('_BARRIER')

    paradigms = []
    p_conditions = {}
    for i in range(len(sentence) + 1):
        target_inserted_sentence = list(sentence)

        grammaticality = True if i <= stop_index + 1 else False
        if i == len(sentence):
            target_inserted_sentence.append(target)

        elif sentence[i] == '_BARRIER' or not (i ==0 or sentence[i-1] not in ('the','my','a','an')):
            continue
        else:
            target_inserted_sentence.insert(i, target)
        if i < stop_index + 1:
            target_inserted_sentence.pop(stop_index + 1)
        else:
            target_inserted_sentence.pop(stop_index)
        target_inserted_sentence[0] = target_inserted_sentence[0].capitalize()
        target_inserted_sentence.insert(0, '_')
        target_inserted_sentence.append('_')
        p_conditions[i] = (" ".join(target_inserted_sentence), grammaticality)

    return [Paradigm(phenomenon='q_floating', conditions=p_conditions, type=_type)]



