from inference import inference
from typing import List
import pandas as pd
from inference import MODEL_TRAINING_SIZES_DIRECTIONS,MODEL_LABELS
import numpy as np

def add_scores(df, phenomenon, score_type):
    """
    Changes df in place.
    """
    assert score_type in ['raw','did']
    assert not(phenomenon == 'pic' and 'did' == score_type), "DiD metric is not supported with PiC phenomenon."
    suffix = '_surprisal_critical_region'

    for index, row in df.iterrows():
        if score_type == 'raw':
            if phenomenon == 'pic':
                correct = 'singular'
                incorrect = 'plural'
            if phenomenon == 'tte':
                correct = 'plus_that_minus_trace'
                incorrect = 'plus_that_plus_trace'
            if phenomenon == 'atb' or phenomenon == 'pg':
                correct = 'plus_filler_plus_gap'
                incorrect = 'plus_filler_minus_gap'
            if phenomenon == 'q_floating':
                raw_flag = _get_raw_flag_for_q_floating_analysis(row)
            else:
                diff = row[incorrect + suffix] - row[correct + suffix]
                df.loc[index, 'raw_diff'] = diff
                if diff > 0:
                    raw_flag = 1
                else:
                    raw_flag = 0

            df.loc[index, 'raw'] = raw_flag
            # df.loc[index, 'has_unk'] = 1 if '<unk>' in row[correct + '_tokens'] or '<unk>' in row[
            #     incorrect + '_tokens'] else 0

        if score_type == 'did':
            delta_plus_that = row['plus_that_plus_trace' + suffix] - row['plus_that_minus_trace' + suffix]
            delta_minus_that = row['minus_that_plus_trace' + suffix] - row['minus_that_minus_trace' + suffix]
            diff = delta_plus_that - delta_minus_that
            if diff > 0:
                did_flag = 1
            else:
                did_flag = 0
            df.loc[index, 'did_diff'] = diff
            df.loc[index, 'did'] = did_flag
            df.loc[index, 'has_unk'] = 1 if '<unk>' in row['plus_that_plus_trace_tokens'] or '<unk>' in row[
                'minus_that_plus_trace_tokens'] else 0


def _get_raw_flag_for_q_floating_analysis(row: pd.Series):
    grammatical_values = [
        row[col] for col in row.index
        if col.startswith("grammatical_") and col.endswith("_surprisal_critical_region")
    ]

    ungrammatical_values = [
        row[col] for col in row.index
        if col.startswith("ungrammatical_") and col.endswith("_surprisal_critical_region")
    ]
    grammatical_values = [val for val in grammatical_values if not pd.isna(val)]
    ungrammatical_values = [val for val in ungrammatical_values if not pd.isna(val)]
    if not grammatical_values or not ungrammatical_values:
        return False  # If either list is empty, the condition cannot be satisfied

    return all(ug > max(grammatical_values) for ug in ungrammatical_values)

def analyze(df: pd.DataFrame, phenomenon:str, score_type: str):
    """
    Adds scores to each dataframe according to score types and phenomenon.
    df is concatenated df of all experiments by seeds.
    """
    add_scores(df, phenomenon, score_type)
    models_used = df["model"].unique()
    training_sizes = {model_name: MODEL_TRAINING_SIZES_DIRECTIONS[model_name]['size'] for model_name in models_used}
    dfs_by_seed = [df[df["seed"] == seed].copy() for seed in df["seed"].unique()]

    models_to_accuracy_lists = {model: [] for model in models_used}
    for experiment_df in dfs_by_seed:
        for model in models_used:
            model_df_for_experiment = experiment_df[experiment_df["model"] == model]
            success_count = model_df_for_experiment[score_type].sum()
            accuracy = success_count / len(model_df_for_experiment)
            print(f"{model} {score_type} accuracy: {accuracy * 100:.2f}%")
            models_to_accuracy_lists[model].append(accuracy)

    dict_with_avg_std = generate_avg_std_df(models_to_accuracy_lists, score_type)
    df_with_avg_std = pd.DataFrame.from_dict(dict_with_avg_std, orient='index')
    df_with_avg_std.reset_index(inplace=True)
    df_with_avg_std.rename(columns={'mean': 'accuracy', 'std': 'error_bars_accuracy', 'index':'model_name'}, inplace=True)
    return df_with_avg_std

def generate_avg_std_df(models_to_accuracy_lists, score_type):
    stats_dict = {
        model: {"mean": np.mean(acc_list), "std": np.std(acc_list)}
        for model, acc_list in models_to_accuracy_lists.items()
    }
    return stats_dict
