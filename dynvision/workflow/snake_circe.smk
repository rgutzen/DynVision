# CIRCE scans: train, test and plot the variants of docs/development/planning/circe/06-variants.md.
#
# Configuration: configs/config_circe.yaml (`circe` block). The training,
# testing and plotting rules are the generic ones (snake_runtime.smk,
# snake_processing.smk, snake_visualizations.smk); these rules only request
# their outputs.
#
# On the cluster (dynvision/cluster):
#   ./snakecharm.sh circe_benchmark --config epochs=3      # SPECS C6
#   ./snakecharm.sh circe_wave --config circe_wave=1       # train + test + plot wave 1
#   ./snakecharm.sh circe_train --config circe_wave=1      # training only
#   ./snakecharm.sh circe_test --config circe_wave=1       # training + testing, no plots
# Waves: 1 dynamics and laminar recurrence, 2 nonlinearity, 3 input routing,
# 4 sizes, 5 training protocol (06-variants.md).

from dynvision.workflow.circe_targets import (
    benchmark_model_args,
    category_values,
    figure_paths,
    model_paths,
    report_paths,
    wave_model_args,
)

CIRCE = config.circe
CIRCE_WAVE = str(getattr(config, "circe_wave", "1"))
CIRCE_STATUS = config.status if isinstance(config.status, list) else [config.status]

# `{category}=*` figures of CIRCE expand to CIRCE's scan values, not DyRCNN's.
MODEL_CATEGORIES[CIRCE["model_name"]] = category_values(CIRCE)


rule circe_benchmark:
    """Short training runs of the baseline and the largest sizes, to measure
    time per epoch and GPU memory before any scan (SPECS C6).

    Run with --config epochs=3. The models use their own seed, so they never
    stand in for a real run.
    """
    input:
        model_paths(
            project_paths.models,
            CIRCE,
            benchmark_model_args(CIRCE),
            [CIRCE["benchmark"]["seed"]],
            config.data_name,
        ),


rule circe_train:
    """Train every model of wave `circe_wave` for every seed."""
    input:
        model_paths(
            project_paths.models,
            CIRCE,
            wave_model_args(CIRCE, CIRCE_WAVE),
            config.seed,
            config.data_name,
        ),


rule circe_test:
    """Train and test every model of wave `circe_wave` on the CIRCE experiments."""
    input:
        report_paths(
            project_paths.reports,
            CIRCE,
            CIRCE_WAVE,
            config.seed,
            config.data_name,
            config.data_group,
            CIRCE_STATUS,
        ),


rule circe_wave:
    """Train, test and plot wave `circe_wave`: one figure per category,
    experiment and plot, over all seeds."""
    input:
        report_paths(
            project_paths.reports,
            CIRCE,
            CIRCE_WAVE,
            config.seed,
            config.data_name,
            config.data_group,
            CIRCE_STATUS,
        ),
        figure_paths(
            project_paths.figures,
            CIRCE,
            CIRCE_WAVE,
            config.seed,
            config.data_name,
            config.data_group,
            CIRCE_STATUS,
        ),
