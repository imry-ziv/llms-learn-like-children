import math
import os
from typing import Iterable, List

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import lib
import numpy as np
from loguru import logger

def draw_plot(df: pd.DataFrame, training_size_df: pd.DataFrame, phenomenon: str, score_type: str):
    """
    Supports single kind of score type, generates graph based on score type.
    """
    # Sort training_size_df by "training size" and apply the same order to df
    training_size_df = training_size_df.sort_values(by="training size", ascending=True)
    df = df.loc[training_size_df.index]  # Align df with the sorted training_size_df

    # Reset the index for both dataframes after sorting (optional)
    training_size_df = training_size_df.reset_index(drop=True)
    df = df.reset_index(drop=True)
    sns.set_theme(rc={"figure.dpi": 300, "figure.figsize": (13, 7)})
    sns.set_style("darkgrid")
    sns.set_palette(sns.color_palette("hls", len(df)))

    # Adjust the y-values to percentages
    df[f"{score_type}_accuracy_percent"] = df["accuracy"] * 100
    df[f"error_bars_{score_type}_percent"] = df[f"error_bars_accuracy"] * 100

    ax1 = sns.barplot(data=df, x="model_name", y=f"{score_type}_accuracy_percent")
    ax1.set_ylim(0, 100)  # This ensures the y-axis spans from 0 to 100%
    ax1.set_yticks(np.arange(0, 110, 20))  # Tick marks from 0 to 100 in steps of 20
    ax1.set_yticklabels([f"{x}%" for x in range(0, 110, 20)], fontsize=5)

    for index, row in df.iterrows():
        ax1.errorbar(
            x=index,
            y=row[f"{score_type}_accuracy_percent"],
            yerr=row[f"error_bars_{score_type}_percent"],
            fmt="none",  # Do not plot data points
            capsize=5,  # Cap size of error bars
            color="black",  # Color of error bars
        )

    # Display bar labels in percentage format
    bar_labels = [f"{x:.2f}%" for x in df[f"{score_type}_accuracy_percent"]]
    bar_labels = [f"{x:.2f}%" for x in df[f"{score_type}_accuracy_percent"]]
    # Display bar labels in percentage format, offset slightly above the bars
    for bar, label in zip(ax1.patches, bar_labels):
        bar_height = bar.get_height()

        ax1.text(
            bar.get_x() + bar.get_width() / 2 ,  # Center of the bar
            bar_height + 1.6,  # Slightly above the bar
            label,  # The label text
            ha="center",  # Horizontal alignment
            va="bottom",  # Vertical alignment
            fontsize=14  # Increase font size for better visibility
        )

    ax1.set_xlabel("Model", fontsize=12)
    ax1.set_ylabel(f"Accuracy %", fontsize=15)
    ax1.set_title(f"Average model accuracy and training size - {phenomenon.upper()}", fontsize=22)
    ax1.axhline(50, color=(0.5, 0.5, 0.5, 0.3), zorder=-1, linewidth=2, linestyle="--")

    # Plot training sizes on secondary axis
    ax2 = ax1.twinx()
    training_sizes = training_size_df["training size"]

    sns.pointplot(
        data=training_size_df,
        x="model",
        y=np.log10(training_sizes),
        ax=ax2,
        color="#2B2F37",
    )
    # Reduce the thickness of the secondary axis
    for spine in ax2.spines.values():
        spine.set_linewidth(0.5)  # Adjust this value to make it thinner
    ax2.set_ylabel("Training size (number of tokens, log scale)", fontsize=8)

    log10_floor = np.floor(np.log10(training_sizes))
    y_ticks = np.arange(log10_floor.min() - 1, log10_floor.max() + 3)
    ax2.set_yticks(y_ticks, fontsize=10)

    # Add scientific notation tick labels for log scale
    training_size_tick_labels = [f"$10^{{{int(x)}}}$" for x in y_ticks]
    ax2.set_yticklabels(training_size_tick_labels, fontsize=5)
    ax2.set_xticklabels(df["model_name"], fontsize=5)
    ax2.grid(False)

    # Adjust font sizes and bottom for labels aggressively
    ax1.tick_params(axis="x", labelsize=12)
    ax1.tick_params(axis="y", labelsize=12)
    ax2.tick_params(axis="y", labelsize=12)
    plt.subplots_adjust(bottom=0.15)

    plt.savefig(f"aps-{phenomenon}-{score_type}.png", format="png", dpi=300, bbox_inches="tight")
    logger.debug(f'Figure saved to: {os.getcwd()}', )
    plt.show()


def _ordered_set(x: Iterable) -> tuple:
    ordered = []
    set_ = set()
    for i in x:
        if i not in set_:
            set_.add(i)
            ordered.append(i)
    return tuple(ordered)


def _draw_surprisal_figure(
    ax,
    sentence_surprisals: tuple[lib.SentenceSurprisal, ...],
    max_y,
    draw_legend,
    labels,
    text_box,
    model_name,
):
    padded = lib.pad(sentence_surprisals)

    surprisal_vals = []
    for s in padded:
        curr_surprisals = []
        for t in s.tokens:
            curr_surprisals.append(t.surprisal)
        surprisal_vals.append(tuple(curr_surprisals))
    surprisal_vals = tuple(surprisal_vals)

    x_labels = []
    for i in range(len(padded[0].tokens)):
        idx_tokens = [s.tokens[i] for s in padded]
        token_texts = map(
            lambda t: t.text if t.text != lib.PADDING else "-", idx_tokens
        )

        label = "\n/".join(f"${t}$" for t in _ordered_set(token_texts))
        x_labels.append(label)

        if any(x.critical_region for x in idx_tokens):
            ax.axvspan(i - 0.25, i + 0.25, facecolor="gray", alpha=0.2, linewidth=2.1)

    x_idxs = tuple(range(len(padded[0].tokens)))

    line_styles = (
        "solid",
        "dashed",
        "dotted",
        "dashdot",
    )

    alphas = (
        0.4,
        0.9,
    )

    for i, s in enumerate(surprisal_vals):
        ax.plot(
            x_idxs,
            s,
            label=f"S{i + 1}" if not labels else labels[i],
            alpha=alphas[i % len(alphas)],
            linestyle=line_styles[i % len(line_styles)],
            linewidth=2.1,
            markersize=4,
            color="black",
        )

    ax.set_xticks(x_idxs)
    ax.set_xticklabels(x_labels, rotation="45", fontsize="large")
    ax.set_ylabel("Surprisal")
    if draw_legend:
        ax.legend()

    if text_box:
        ax.text(
            1,
            0.05,
            text_box,
            transform=ax.transAxes,
            fontsize=14,
            verticalalignment="bottom",
            horizontalalignment="right",
            bbox={"boxstyle": "square", "facecolor": "#fff", "alpha": 0.8},
        )

    # ax.spines["top"].set_visible(False)
    ax.set_ylim((0, max_y))
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)

    ax.set_title(model_name)


def plot_surprisals(
    sentences: tuple[str, ...],
    models: tuple[str, ...],
    model_to_label=None,
    labels=None,
    deltas=None,
    save_to=None,
    dpi=200,
):
    surprisal_per_model = lib.get_surprisals_per_model(sentences, models=models)
    surprisal_per_model = {x: lib.pad(y) for x, y in surprisal_per_model.items()}

    max_y = max(
        t.surprisal for m in models for s in surprisal_per_model[m] for t in s.tokens
    )

    plot_rows = math.ceil(len(models) / 2)
    plt.rcParams.update({"text.usetex": True})

    sns.set_palette(sns.color_palette())
    sns.set_style("darkgrid")

    fig, axes = plt.subplots(
        plot_rows,
        2,
        figsize=(10, 2 * plot_rows),
        dpi=dpi,
        constrained_layout=True,
    )

    if len(models) % 2 == 1:
        fig.delaxes(axes[-1, -1])

    for i, (ax, model) in enumerate(zip(axes.flatten(), models)):
        if not deltas:
            delta_label = None
        else:
            delta_label = (
                r"$\Delta_{-filler} - \Delta_{+filler} = "
                + f"{(deltas[i][0] - deltas[i][1]):.2f}$"
            )

        if model_to_label and model in model_to_label:
            model_name = model_to_label[model]
        else:
            model_name = model.upper()

        _draw_surprisal_figure(
            ax,
            surprisal_per_model[model],
            max_y=max_y,
            draw_legend=i == 0,
            labels=labels,
            text_box=delta_label,
            model_name=model_name,
        )

    if save_to:
        plt.savefig(
            save_to, format=save_to.split(".")[-1], dpi=dpi, bbox_inches="tight"
        )

    fig.show()


def plot_accuracy_bars(
    models: tuple[str, ...],
    dataset_id: str,
    phenomenon: str,
    sample_size: int,
    seeds: tuple[int, ...],
    interaction_column="interaction",
    model_to_label=None,
    figsize=(9, 3),
    dpi=140,
    show_errorbar=False,
    save_to=None,
):
    rows = []

    for model in models:
        for seed in seeds:
            experiment_id = lib.get_experiment_id(
                dataset_id=dataset_id,
                model=model,
                sample_size=sample_size,
                seed=seed,
            )

            accuracy = analysis.get_model_accuracy(
                experiment_id, interaction_column=interaction_column
            )
            if model_to_label and model in model_to_label:
                model_name = model_to_label[model]
            else:
                model_name = model.upper()

            rows.append(
                {
                    "model": model_name,
                    "seed": seed,
                    "accuracy": accuracy * 100,
                }
            )

    df = pd.DataFrame(rows)
    df_mean_std = df.groupby("model")["accuracy"].agg(["mean", "std"]).reset_index()
    df_mean_std = df_mean_std.set_index("model", drop=False)
    model_order = list(df["model"].unique())
    df_mean_std = df_mean_std.loc[model_order]

    sns.set_theme(rc={"figure.dpi": dpi, "figure.figsize": figsize})
    sns.set_style("darkgrid")
    sns.set_palette(sns.color_palette("hls", len(models)))
    ax = sns.barplot(data=df_mean_std, x="model", y="mean")

    if show_errorbar:
        std = df_mean_std["std"]
        ax.errorbar(
            x=list(range(len(models))),
            y=df_mean_std["mean"] - (std//2),
            yerr=std,
            fmt="none",
            c="black",
            capsize=5,
        )

    ax.axhline(50, color=(0.5, 0.5, 0.5, 0.3), zorder=-1, linewidth=2, linestyle="--")
    y_ticks = list(range(0, 110, 20))
    ax.set_yticks(y_ticks)
    ax.set_yticklabels([f"{y}%" for y in y_ticks])

    bar_labels = [f"{x:.1f}%" for x in df_mean_std["mean"]]
    ax.bar_label(ax.containers[0], labels=bar_labels)
    ax.set_xlabel("Model", fontsize=14)
    ax.set_ylabel("Accuracy", fontsize=14)

    title = f"{phenomenon} model accuracy\n"
    title += {
        "interaction": "$\Delta_{+filler} > \Delta_{-filler}$",
        "delta_plus_filler": "$\Delta_{+filler} > 0$",
        "delta_minus_filler": "$\Delta_{-filler}$",
    }[interaction_column]

    ax.set_title(title, fontsize=15)
    ax.set(ylim=(0.0, 100.0))

    if save_to:
        plt.savefig(
            save_to, format=save_to.split(".")[-1], dpi=dpi, bbox_inches="tight"
        )

    plt.show()
