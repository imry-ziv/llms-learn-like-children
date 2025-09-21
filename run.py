import argparse
from inference import SEED, inference, MODELS, MODEL_TRAINING_SIZES_DIRECTIONS, MODEL_LABELS, _SAMPLE_SIZE
from analysis import analyze
from loguru import logger
from viz import draw_plot
import pandas as pd
def main():
    arg_parser = argparse.ArgumentParser()

    arg_parser.add_argument(
        '--phenomenon',
        choices=['pic','tte', 'q_floating', 'atb', 'pg'],
    )

    arg_parser.add_argument(
        '--score_type',
        choices=['raw','did'],
        help='scoring type: raw or did'
    )
    arg_parser.add_argument(
        '--models',
        default=MODELS,
        nargs='+',
        type=str,
        help='a list of model names - all implemented models by default'
    )

    arg_parser.add_argument(
        '--num_experiments',
        type=int,
        default=None,
        help='number of experiments to average over. if null - run one experiment'
    )

    arg_parser.add_argument(
        '--sample_size',
        type=int,
        default=_SAMPLE_SIZE,
    )

    arg_parser.add_argument(
        '--inference',
        action='store_true',
        help='If True, perform inference from scratch, save to csv and visualize this csv. Otherwise look for existing csv'
    )

    args = arg_parser.parse_args()

    if args.phenomenon == 'q_floating':
        # Get only uni models for q_floating
        models = {key: value for key, value in MODEL_TRAINING_SIZES_DIRECTIONS.items() if value.get("directionality") == "uni"}
    else:
        models = args.models
    file_name = f"{args.phenomenon}_{args.score_type}_samplesize_{args.sample_size}_experiments_{args.num_experiments}"
    if args.inference:
        seeds = [SEED + i for i in range(args.num_experiments)]
        logger.debug(f'Running {args.num_experiments} experiments.')
        concatenated_df = inference(phenomenon=args.phenomenon, models=models, sample_size=args.sample_size,seeds=seeds)
        logger.debug(f"Saving to csv with filename {file_name + '.csv'}")
        concatenated_df.to_csv(file_name + ".csv") # Save inference results for later experiment.
    else:
        try:
            logger.debug("Reading from existing csv.")
            concatenated_df = pd.read_csv(file_name + ".csv")
        except FileNotFoundError:
            raise Exception(f"File {file_name + '.csv'} does not exist.")

    analysis_df = analyze(concatenated_df,phenomenon=args.phenomenon,score_type=args.score_type)
    # data = {
    #     "model_name": [
    #         "llama3.2-3b",
    #         "childes_lstm_8",
    #         "childes_transformer_8",
    #         "babylm/roberta-base-strict-small-2023",
    #         "wikipedia_transformer",
    #         "babylm/roberta-base-strict-2023",
    #         "google-bert/bert-base-uncased",
    #         "openai-community/gpt2",
    #     ],
    #     "accuracy": [
    #         0.6438,
    #         0.0512,
    #         0.0998,
    #         0.1074,
    #         0.0503,
    #         0.0961,
    #         0.0002,
    #         0.0106,
    #     ],
    #     "error_bars_accuracy": [
    #         0.0009,
    #         0.004,
    #         0.007,
    #         0.004,
    #         0.005,
    #         0.0032,
    #         0.001,
    #         0.0021,
    #     ],
    # }
    #
    # analysis_df = pd.DataFrame(data)

    training_size_df = pd.DataFrame(
        [
            {"model": model_name, "training size": MODEL_TRAINING_SIZES_DIRECTIONS[model_name]['size']}
            for model_name in analysis_df['model_name']
        ]
    )
    analysis_df['model_name'] = analysis_df['model_name'].map(MODEL_LABELS)
    draw_plot(analysis_df, training_size_df, args.phenomenon, args.score_type)

if __name__ == '__main__':
    main()
