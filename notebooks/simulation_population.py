"""Assemble simulation populations for the empirical and reference-sensitivity studies."""

from hedging.models.training import prepare_population
from hedging.samples import build_samples


def population(
    role,
    environment="ordinary SD",
    *,
    family_manifest,
    families,
    artifacts,
    clock,
    plan,
    experiment,
    feature_columns,
    windows,
):
    """Gather the chosen families and delegate alignment and admission to their owners."""
    names = family_manifest.loc[
        family_manifest.role.eq(role) & family_manifest.environment.eq(environment),
        "family_id",
    ]
    batches, path_ids = [], []
    for name in names:
        f, z = families[name], artifacts[name]
        ids = f.path_manifest.series_id.tolist()
        batches.append(
            build_samples(
                z,
                f.truth,
                clock,
                reference=z,
                plan=plan,
                path_ids=ids,
                feature_columns=feature_columns,
                first_signal=windows[0],
                last_signal=windows[1],
                last_target=windows[2],
            )
        )
        path_ids.extend(ids)
    return prepare_population(
        batches,
        plan=plan,
        experiment=experiment,
        role=role,
        windows=windows,
        weights=1.0,
        path_ids=path_ids,
        feature_columns=feature_columns,
    )
