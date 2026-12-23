import numpy as np
import pandas as pd
import pymc as pm
from bartrs.pgbart import PGBART
import pymc_bart as pmb


NUM_TUNE = 300
NUM_DRAWS = 600
NUM_CHAINS = 4
BATCH_SIZE = (0.1, 0.1)
NUM_TREES = 10
NUM_PARTICLES = 10
RANDOM_SEED = 42


def test_bikes():
    bikes = pd.read_csv(pm.get_data("bikes.csv"))
    X = bikes[["hour", "temperature", "humidity", "workingday"]]
    Y = bikes["count"]

    with pm.Model() as model:
        alpha = pm.Exponential("alpha", 1.0)
        mu = pmb.BART("mu", X, np.log(Y), m=NUM_TREES)
        y = pm.NegativeBinomial("y", mu=pm.math.exp(mu), alpha=alpha, observed=Y)

        idata = pm.sample(
            tune=NUM_TUNE,
            draws=NUM_DRAWS,
            chains=NUM_CHAINS,
            step=[PGBART([mu], batch=BATCH_SIZE, num_particles=NUM_PARTICLES)],
            random_seed=RANDOM_SEED,
        )


def test_coal():
    coal = np.loadtxt(pm.get_data("coal.csv"))
    years = int(coal.max() - coal.min())
    bins = years // 4
    hist, x_edges = np.histogram(coal, bins=bins)
    x_centers = x_edges[:-1] + (x_edges[1] - x_edges[0]) / 2
    x_data = x_centers[:, None]
    # Express data as the rate number of disaster per year
    y_data = hist

    with pm.Model() as model:
        mu = pmb.BART("mu", X=x_data, Y=np.log(y_data), m=NUM_TREES)
        exp_mu = pm.Deterministic("exp_mu", pm.math.exp(mu))
        y_pred = pm.Poisson("y_pred", mu=exp_mu, observed=y_data)

        idata = pm.sample(
            tune=NUM_TUNE,
            draws=NUM_DRAWS,
            chains=NUM_CHAINS,
            step=[PGBART([mu], batch=BATCH_SIZE, num_particles=NUM_PARTICLES)],
            random_seed=RANDOM_SEED,
        )


def test_for_identical_chains():
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, (100, 1))
    Y = rng.normal(np.sin(3 * X[:, 0]), 0.3)

    with pm.Model() as model:
        mu = pmb.BART("mu", X, Y, m=10)
        y = pm.Normal("y", mu=mu, sigma=0.3, observed=Y)

        idata = pm.sample(
            tune=50,
            draws=50,
            chains=2,
            cores=2,
        )
    assert not np.array_equal(idata.posterior["mu"].sel(chain=0), idata.posterior["mu"].sel(chain=1))