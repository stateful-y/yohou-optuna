"""Tests for OptunaSearchCV."""

from __future__ import annotations

import logging

import numpy as np
import optuna
import pytest
from optuna.distributions import (
    CategoricalDistribution,
    FloatDistribution,
)
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import Ridge
from yohou.metrics import MeanAbsoluteError, RootMeanSquaredError
from yohou.point import PointReductionForecaster
from yohou.testing import _yield_yohou_search_checks

from yohou_optuna import OptunaSearchCV, Sampler


class TestOptunaSearchCVSystematicChecks:
    """Run yohou's systematic search CV checks against OptunaSearchCV."""

    EXPECTED_FAILURES: set[str] = {
        # Grid/Randomized-specific checks that don't apply to Optuna
        "check_grid_search_exhaustive",
        "check_grid_search_param_grid_validation",
        "check_randomized_search_n_iter",
        "check_randomized_search_reproducibility",
        "check_randomized_search_distributions",
        # Structurally incompatible with an Optuna search space: this check
        # materializes candidate parameters via sklearn's ``ParameterSampler``,
        # which only understands lists and scipy ``rv_frozen`` distributions and
        # raises ``TypeError`` on Optuna ``BaseDistribution`` objects. The
        # error_score behaviour it exercises (failing candidates recorded as NaN
        # without raising, alongside valid candidates) is covered natively by
        # ``TestErrorHandling`` and ``TestBuildCVResults``.
        "check_search_error_score_handling",
    }

    def test_systematic_checks(self, y_X_factory, default_sampler):
        """Run all applicable systematic checks from yohou.testing."""
        from conftest import run_checks

        y, X = y_X_factory(length=100, n_targets=1, n_features=2, seed=42)

        train_len = 80
        y_train, y_test = y[:train_len], y[train_len:]
        X_actual_train, X_actual_test = X[:train_len], X[train_len:]

        search_cv = OptunaSearchCV(
            forecaster=PointReductionForecaster(estimator=Ridge()),
            param_distributions={
                "estimator__alpha": FloatDistribution(0.01, 10.0, log=True),
            },
            scoring=MeanAbsoluteError(),
            sampler=default_sampler,
            n_trials=3,
            cv=2,
            refit=True,
        )

        search_cv_fitted = clone(search_cv)
        search_cv_fitted.fit(y_train, X_actual=X_actual_train, forecasting_horizon=3)

        tags = {
            "search_type": "optuna",
            "refit": True,
            "multimetric": False,
            "supports_panel_data": True,
        }

        run_checks(
            search_cv_fitted,
            _yield_yohou_search_checks(search_cv_fitted, y_train, X_actual_train, y_test, X_actual_test, tags=tags),
            expected_failures=self.EXPECTED_FAILURES,
        )


class TestOptunaSearchCVFit:
    """Test basic fit functionality."""

    def test_fit_with_valid_data_sets_required_attributes(self, optuna_search_cv, y_X_factory):
        """Test that fit runs and sets required attributes."""
        y, X = y_X_factory(length=100, n_targets=1, n_features=2)
        optuna_search_cv.fit(y, X_actual=X, forecasting_horizon=3)

        assert hasattr(optuna_search_cv, "cv_results_")
        assert hasattr(optuna_search_cv, "best_params_")
        assert hasattr(optuna_search_cv, "best_score_")
        assert hasattr(optuna_search_cv, "best_index_")
        assert hasattr(optuna_search_cv, "best_forecaster_")
        assert hasattr(optuna_search_cv, "study_")
        assert hasattr(optuna_search_cv, "trials_")

    def test_fit_without_X_succeeds(self, y_X_factory, default_sampler):
        """Test fit works without exogenous features."""
        y, _ = y_X_factory(length=100, n_targets=1, n_features=0)
        search = OptunaSearchCV(
            forecaster=PointReductionForecaster(estimator=Ridge()),
            param_distributions={
                "estimator__alpha": FloatDistribution(0.1, 1.0),
            },
            scoring=MeanAbsoluteError(),
            sampler=default_sampler,
            n_trials=2,
            cv=2,
        )
        search.fit(y, forecasting_horizon=3)
        assert hasattr(search, "best_params_")

    def test_routed_split_metadata_reaches_the_single_split_call(self, y_X_factory, default_sampler):
        """A requested split key passed to fit arrives on the one split call of the fit."""
        from conftest import MarkerRecordingSplitter

        y, X = y_X_factory(length=100, n_targets=1, n_features=2)
        splitter = MarkerRecordingSplitter(n_splits=2, test_size=3)
        splitter.set_split_request(split_marker=True)

        search = OptunaSearchCV(
            forecaster=PointReductionForecaster(estimator=Ridge()),
            param_distributions={
                "estimator__alpha": FloatDistribution(0.01, 10.0, log=True),
            },
            scoring=MeanAbsoluteError(),
            sampler=default_sampler,
            n_trials=2,
            cv=splitter,
            refit=False,
        )
        search.fit(y, X_actual=X, forecasting_horizon=3, split_marker="routed")

        assert search.n_splits_ == 2
        # Split once per fit, not once per trial: every trial is scored on these folds.
        assert splitter.split_calls_ == ["routed"]

    def test_scoring_none_fails_with_the_clear_valueerror(
        self, default_forecaster, default_param_distributions, y_X_factory
    ):
        """Fit without scoring raises the scoring ValueError, never an AttributeError."""
        y, X = y_X_factory(length=50, n_targets=1, n_features=2)
        search = OptunaSearchCV(
            forecaster=default_forecaster,
            param_distributions=default_param_distributions,
            n_trials=1,
            cv=2,
        )
        with pytest.raises(ValueError, match="scoring parameter cannot be None"):
            search.fit(y, X_actual=X, forecasting_horizon=3)

    def test_predict_after_fit_returns_forecasts(self, optuna_search_cv, y_X_factory):
        """Test predict works after fit."""
        y, X = y_X_factory(length=100, n_targets=1, n_features=2)
        optuna_search_cv.fit(y, X_actual=X, forecasting_horizon=3)
        y_pred = optuna_search_cv.predict(forecasting_horizon=3)
        assert y_pred is not None
        assert len(y_pred) > 0

    def test_predict_before_fit_raises_error(self, optuna_search_cv):
        """Test that predict before fit raises error."""
        # available_if decorator raises AttributeError when best_forecaster_ not set
        with pytest.raises((NotFittedError, AttributeError)):
            optuna_search_cv.predict(forecasting_horizon=3)


class TestCVResults:
    """Test cv_results_ dictionary structure."""

    def test_cv_results_keys(self, optuna_search_cv, y_X_factory):
        """Test cv_results_ contains expected keys."""
        y, X = y_X_factory(length=100, n_targets=1, n_features=2)
        optuna_search_cv.fit(y, X_actual=X, forecasting_horizon=3)

        cv_results = optuna_search_cv.cv_results_
        assert "params" in cv_results
        assert "mean_test_score" in cv_results
        assert "std_test_score" in cv_results
        assert "rank_test_score" in cv_results
        assert "mean_fit_time" in cv_results
        assert "std_fit_time" in cv_results
        assert "mean_score_time" in cv_results
        assert "std_score_time" in cv_results

    def test_cv_results_param_keys(self, optuna_search_cv, y_X_factory):
        """Test cv_results_ contains parameter columns."""
        y, X = y_X_factory(length=100, n_targets=1, n_features=2)
        optuna_search_cv.fit(y, X_actual=X, forecasting_horizon=3)

        cv_results = optuna_search_cv.cv_results_
        assert "param_estimator__alpha" in cv_results

    def test_cv_results_split_keys(self, optuna_search_cv, y_X_factory):
        """Test cv_results_ contains per-split scores."""
        y, X = y_X_factory(length=100, n_targets=1, n_features=2)
        optuna_search_cv.fit(y, X_actual=X, forecasting_horizon=3)

        cv_results = optuna_search_cv.cv_results_
        assert "split0_test_score" in cv_results
        assert "split1_test_score" in cv_results

    def test_cv_results_n_trials(self, y_X_factory, default_sampler):
        """Test cv_results_ has entries for all completed trials."""
        y, X = y_X_factory(length=100, n_targets=1, n_features=2)
        n_trials = 5
        search = OptunaSearchCV(
            forecaster=PointReductionForecaster(estimator=Ridge()),
            param_distributions={
                "estimator__alpha": FloatDistribution(0.01, 10.0, log=True),
            },
            scoring=MeanAbsoluteError(),
            sampler=default_sampler,
            n_trials=n_trials,
            cv=2,
        )
        search.fit(y, X_actual=X, forecasting_horizon=3)
        assert len(search.cv_results_["params"]) == n_trials

    def test_cv_results_rankings(self, optuna_search_cv, y_X_factory):
        """Test that rankings are valid (1-indexed, dense)."""
        y, X = y_X_factory(length=100, n_targets=1, n_features=2)
        optuna_search_cv.fit(y, X_actual=X, forecasting_horizon=3)

        ranks = optuna_search_cv.cv_results_["rank_test_score"]
        assert np.min(ranks) == 1
        assert np.max(ranks) <= len(ranks)


class TestTrialStartLogging:
    """Each trial logs one line when it starts.

    Optuna itself logs a trial only at completion, so a process that dies
    mid-trial (a native crash, an out-of-memory kill) leaves no record of which
    trials were in flight. The start line is that record, and it carries the
    sampled parameters so a crash can be tied to the configuration being fitted.
    """

    def test_each_trial_logs_its_start_with_its_parameters(self, optuna_search_cv, y_X_factory, caplog):
        y, X = y_X_factory(length=100, n_targets=1, n_features=2)
        with caplog.at_level(logging.INFO, logger="yohou_optuna.objective"):
            optuna_search_cv.fit(y, X_actual=X, forecasting_horizon=3)

        started = [r.getMessage() for r in caplog.records if "started with parameters" in r.getMessage()]
        assert len(started) == len(optuna_search_cv.trials_)
        for trial in optuna_search_cv.trials_:
            line = next(m for m in started if m.startswith(f"Trial {trial.number} "))
            for name, value in trial.params.items():
                assert name in line and repr(value) in line

    def test_a_trial_that_dies_mid_evaluation_has_already_announced_itself(
        self, y_X_factory, default_sampler, failing_forecaster, caplog
    ):
        """The line fires before cross-validation, so a trial whose evaluation
        never returns still leaves its start on record."""
        y, X = y_X_factory(length=100, n_targets=1, n_features=2)
        search = OptunaSearchCV(
            forecaster=failing_forecaster,
            param_distributions={
                "fail_on": CategoricalDistribution(["fit"]),
            },
            scoring=MeanAbsoluteError(),
            sampler=default_sampler,
            n_trials=2,
            cv=2,
            error_score=np.nan,
            refit=False,
        )
        with caplog.at_level(logging.INFO, logger="yohou_optuna.objective"):
            search.fit(y, X_actual=X, forecasting_horizon=3)

        started = [r for r in caplog.records if "started with parameters" in r.getMessage()]
        assert len(started) == 2


class TestStudyAndTrials:
    """Test Optuna study/trial integration."""

    def test_study_stored(self, optuna_search_cv, y_X_factory):
        """Test that study_ is stored after fit."""
        y, X = y_X_factory(length=100, n_targets=1, n_features=2)
        optuna_search_cv.fit(y, X_actual=X, forecasting_horizon=3)

        assert isinstance(optuna_search_cv.study_, optuna.study.Study)

    def test_trials_stored(self, optuna_search_cv, y_X_factory):
        """Test that trials_ is stored after fit."""
        y, X = y_X_factory(length=100, n_targets=1, n_features=2)
        optuna_search_cv.fit(y, X_actual=X, forecasting_horizon=3)

        assert isinstance(optuna_search_cv.trials_, list)
        assert len(optuna_search_cv.trials_) == optuna_search_cv.n_trials

    def test_continue_study(self, y_X_factory, default_sampler):
        """Test passing an existing study to continue optimization."""
        y, X = y_X_factory(length=100, n_targets=1, n_features=2)

        study = optuna.create_study(direction="maximize")
        search = OptunaSearchCV(
            forecaster=PointReductionForecaster(estimator=Ridge()),
            param_distributions={
                "estimator__alpha": FloatDistribution(0.01, 10.0, log=True),
            },
            scoring=MeanAbsoluteError(),
            sampler=default_sampler,
            n_trials=2,
            cv=2,
        )

        # First fit
        search.fit(y, X_actual=X, forecasting_horizon=3, study=study)
        first_n_trials = len(study.trials)

        # Continue with same study
        search.fit(y, X_actual=X, forecasting_horizon=3, study=study)
        assert len(study.trials) == first_n_trials + 2


class TestMultiMetric:
    """Test multi-metric scoring, train scores, and error handling."""

    def test_multimetric_fit(self, y_X_factory, default_sampler):
        """Test fit with multiple scoring metrics."""
        y, X = y_X_factory(length=100, n_targets=1, n_features=2)
        scoring = {
            "mae": MeanAbsoluteError(),
            "rmse": RootMeanSquaredError(),
        }
        search = OptunaSearchCV(
            forecaster=PointReductionForecaster(estimator=Ridge()),
            param_distributions={
                "estimator__alpha": FloatDistribution(0.01, 10.0, log=True),
            },
            scoring=scoring,
            sampler=default_sampler,
            n_trials=3,
            refit="mae",
            cv=2,
        )
        search.fit(y, X_actual=X, forecasting_horizon=3)

        assert search.multimetric_
        assert "mean_test_mae" in search.cv_results_
        assert "mean_test_rmse" in search.cv_results_
        assert "rank_test_mae" in search.cv_results_
        assert "rank_test_rmse" in search.cv_results_

    def test_multimetric_best_from_refit_metric(self, y_X_factory, default_sampler):
        """Test best_score_ uses refit metric in multi-metric mode."""
        y, X = y_X_factory(length=100, n_targets=1, n_features=2)
        scoring = {
            "mae": MeanAbsoluteError(),
            "rmse": RootMeanSquaredError(),
        }
        search = OptunaSearchCV(
            forecaster=PointReductionForecaster(estimator=Ridge()),
            param_distributions={
                "estimator__alpha": FloatDistribution(0.01, 10.0, log=True),
            },
            scoring=scoring,
            sampler=default_sampler,
            n_trials=3,
            refit="mae",
            cv=2,
        )
        search.fit(y, X_actual=X, forecasting_horizon=3)

        assert hasattr(search, "best_score_")
        assert search.best_score_ == search.cv_results_["mean_test_mae"][search.best_index_]

    def test_multimetric_with_train_score(self, y_X_factory, default_sampler):
        """Test return_train_score with multi-metric scoring."""
        y, X = y_X_factory(length=100, n_targets=1, n_features=2)
        search = OptunaSearchCV(
            forecaster=PointReductionForecaster(estimator=Ridge()),
            param_distributions={
                "estimator__alpha": FloatDistribution(0.01, 10.0, log=True),
            },
            scoring={
                "mae": MeanAbsoluteError(),
                "rmse": RootMeanSquaredError(),
            },
            sampler=default_sampler,
            n_trials=3,
            refit="mae",
            cv=2,
            return_train_score=True,
        )
        search.fit(y, X_actual=X, forecasting_horizon=3)

        cv = search.cv_results_
        assert "split0_train_mae" in cv
        assert "split1_train_mae" in cv
        assert "mean_train_mae" in cv
        assert "split0_train_rmse" in cv
        assert "mean_train_rmse" in cv

    def test_multimetric_error_score_nan(self, y_X_factory, default_sampler, failing_forecaster):
        """Test multi-metric scoring with failing forecaster and error_score=nan."""
        y, X = y_X_factory(length=100, n_targets=1, n_features=2)
        search = OptunaSearchCV(
            forecaster=failing_forecaster,
            param_distributions={
                "fail_on": CategoricalDistribution(["fit"]),
            },
            scoring={
                "mae": MeanAbsoluteError(),
                "rmse": RootMeanSquaredError(),
            },
            sampler=default_sampler,
            n_trials=2,
            cv=2,
            error_score=np.nan,
            refit=False,
        )
        search.fit(y, X_actual=X, forecasting_horizon=3)

        cv = search.cv_results_
        assert np.all(np.isnan(cv["mean_test_mae"]))
        assert np.all(np.isnan(cv["mean_test_rmse"]))

    def test_multimetric_error_with_train_score(self, y_X_factory, default_sampler, failing_forecaster):
        """Test multi-metric error with return_train_score."""
        y, X = y_X_factory(length=100, n_targets=1, n_features=2)
        search = OptunaSearchCV(
            forecaster=failing_forecaster,
            param_distributions={
                "fail_on": CategoricalDistribution(["fit"]),
            },
            scoring={
                "mae": MeanAbsoluteError(),
                "rmse": RootMeanSquaredError(),
            },
            sampler=default_sampler,
            n_trials=2,
            cv=2,
            error_score=np.nan,
            refit=False,
            return_train_score=True,
        )
        search.fit(y, X_actual=X, forecasting_horizon=3)

        cv = search.cv_results_
        assert np.all(np.isnan(cv["mean_train_mae"]))


class TestRefit:
    """Test refit behavior, empty results, and callable refit."""

    def test_refit_false(self, y_X_factory, default_sampler):
        """Test refit=False does not create best_forecaster_."""
        y, X = y_X_factory(length=100, n_targets=1, n_features=2)
        search = OptunaSearchCV(
            forecaster=PointReductionForecaster(estimator=Ridge()),
            param_distributions={
                "estimator__alpha": FloatDistribution(0.01, 10.0, log=True),
            },
            scoring=MeanAbsoluteError(),
            sampler=default_sampler,
            n_trials=3,
            refit=False,
            cv=2,
        )
        search.fit(y, X_actual=X, forecasting_horizon=3)

        assert not hasattr(search, "best_forecaster_")
        assert not hasattr(search, "refit_time_")

    def test_refit_true_creates_forecaster(self, optuna_search_cv, y_X_factory):
        """Test refit=True creates best_forecaster_."""
        y, X = y_X_factory(length=100, n_targets=1, n_features=2)
        optuna_search_cv.fit(y, X_actual=X, forecasting_horizon=3)

        assert hasattr(optuna_search_cv, "best_forecaster_")
        assert hasattr(optuna_search_cv, "refit_time_")
        assert optuna_search_cv.refit_time_ > 0

    def test_no_completed_trials_refit_false(self, y_X_factory, default_sampler, failing_forecaster):
        """Test that no completed trials with refit=False returns self."""
        y, X = y_X_factory(length=100, n_targets=1, n_features=2)
        search = OptunaSearchCV(
            forecaster=failing_forecaster,
            param_distributions={
                "fail_on": CategoricalDistribution(["fit"]),
            },
            scoring=MeanAbsoluteError(),
            sampler=default_sampler,
            n_trials=2,
            cv=2,
            error_score=np.nan,
            refit=False,
        )
        result = search.fit(y, X_actual=X, forecasting_horizon=3)
        assert result is search

    def test_empty_results_with_refit_true_raises_error(self, default_sampler, mocker):
        """Test that fit raises ValueError when no trials complete and refit=True."""
        search = OptunaSearchCV(
            forecaster=PointReductionForecaster(estimator=Ridge()),
            param_distributions={
                "estimator__alpha": FloatDistribution(0.01, 10.0, log=True),
            },
            scoring=MeanAbsoluteError(),
            sampler=default_sampler,
            n_trials=1,
            cv=2,
            refit=True,
        )
        mocker.patch(
            "yohou_optuna.search._build_cv_results",
            return_value={"params": [], "mean_test_score": np.array([])},
        )
        mock_study = mocker.MagicMock()
        mock_study.trials = []
        mocker.patch("optuna.create_study", return_value=mock_study)

        with pytest.raises(ValueError, match="No trials were completed"):
            from datetime import datetime, timedelta

            import polars as pl

            time_col = pl.datetime_range(
                start=datetime(2021, 12, 16),
                end=datetime(2021, 12, 16) + timedelta(seconds=99),
                interval="1s",
                eager=True,
            )
            y = pl.DataFrame({"time": time_col, "y_0": np.random.rand(100)})
            X = pl.DataFrame({"time": time_col, "X_0": np.random.rand(100)})
            search.fit(y, X_actual=X, forecasting_horizon=3)

    def test_empty_results_with_refit_false_returns_self(self, default_sampler, mocker):
        """Test that fit returns self when no trials complete and refit=False."""
        search = OptunaSearchCV(
            forecaster=PointReductionForecaster(estimator=Ridge()),
            param_distributions={
                "estimator__alpha": FloatDistribution(0.01, 10.0, log=True),
            },
            scoring=MeanAbsoluteError(),
            sampler=default_sampler,
            n_trials=1,
            cv=2,
            refit=False,
        )
        mocker.patch(
            "yohou_optuna.search._build_cv_results",
            return_value={"params": [], "mean_test_score": np.array([])},
        )
        mock_study = mocker.MagicMock()
        mock_study.trials = []
        mocker.patch("optuna.create_study", return_value=mock_study)

        from datetime import datetime, timedelta

        import polars as pl

        time_col = pl.datetime_range(
            start=datetime(2021, 12, 16),
            end=datetime(2021, 12, 16) + timedelta(seconds=99),
            interval="1s",
            eager=True,
        )
        y = pl.DataFrame({"time": time_col, "y_0": np.random.rand(100)})
        X = pl.DataFrame({"time": time_col, "X_0": np.random.rand(100)})

        result = search.fit(y, X_actual=X, forecasting_horizon=3)
        assert result is search

    def test_callable_refit_skips_best_score(self, y_X_factory, default_sampler):
        """Test that callable refit does not set best_score_."""
        y, X = y_X_factory(length=100, n_targets=1, n_features=2)

        def custom_refit(cv_results):
            """Select index with best score."""
            return np.argmax(cv_results["mean_test_score"])

        search = OptunaSearchCV(
            forecaster=PointReductionForecaster(estimator=Ridge()),
            param_distributions={
                "estimator__alpha": FloatDistribution(0.01, 10.0, log=True),
            },
            scoring=MeanAbsoluteError(),
            sampler=default_sampler,
            n_trials=3,
            cv=2,
            refit=custom_refit,
        )
        search.fit(y, X_actual=X, forecasting_horizon=3)

        assert hasattr(search, "best_forecaster_")
        assert hasattr(search, "best_params_")


class TestTrainScore:
    """Test return_train_score behavior."""

    def test_return_train_score(self, y_X_factory, default_sampler):
        """Test return_train_score=True includes training scores."""
        y, X = y_X_factory(length=100, n_targets=1, n_features=2)
        search = OptunaSearchCV(
            forecaster=PointReductionForecaster(estimator=Ridge()),
            param_distributions={
                "estimator__alpha": FloatDistribution(0.01, 10.0, log=True),
            },
            scoring=MeanAbsoluteError(),
            sampler=default_sampler,
            n_trials=3,
            cv=2,
            return_train_score=True,
        )
        search.fit(y, X_actual=X, forecasting_horizon=3)

        assert "mean_train_score" in search.cv_results_
        assert "std_train_score" in search.cv_results_
        assert "split0_train_score" in search.cv_results_

    def test_no_train_score_by_default(self, optuna_search_cv, y_X_factory):
        """Test return_train_score=False by default."""
        y, X = y_X_factory(length=100, n_targets=1, n_features=2)
        optuna_search_cv.fit(y, X_actual=X, forecasting_horizon=3)

        assert "mean_train_score" not in optuna_search_cv.cv_results_


class TestParameterValidation:
    """Test parameter validation and error handling."""

    def test_invalid_distribution_raises(self, y_X_factory):
        """Test non-BaseDistribution raises ValueError."""
        y, X = y_X_factory(length=100, n_targets=1, n_features=2)
        search = OptunaSearchCV(
            forecaster=PointReductionForecaster(estimator=Ridge()),
            param_distributions={"estimator__alpha": [0.1, 1.0]},
            scoring=MeanAbsoluteError(),
            n_trials=2,
            cv=2,
        )
        with pytest.raises(ValueError, match="invalid distribution"):
            search.fit(y, X_actual=X, forecasting_horizon=3)

    def test_clone_preserves_params(self, optuna_search_cv):
        """Test that clone preserves all constructor parameters."""
        cloned = clone(optuna_search_cv)
        assert cloned.n_trials == optuna_search_cv.n_trials
        assert cloned.cv == optuna_search_cv.cv
        assert cloned.refit == optuna_search_cv.refit

    def test_multiple_params(self, y_X_factory, default_sampler):
        """Test search with multiple parameter distributions."""
        y, X = y_X_factory(length=100, n_targets=1, n_features=2)
        search = OptunaSearchCV(
            forecaster=PointReductionForecaster(estimator=Ridge()),
            param_distributions={
                "estimator__alpha": FloatDistribution(0.01, 10.0, log=True),
                "estimator__fit_intercept": CategoricalDistribution([True, False]),
            },
            scoring=MeanAbsoluteError(),
            sampler=default_sampler,
            n_trials=3,
            cv=2,
        )
        search.fit(y, X_actual=X, forecasting_horizon=3)

        assert "param_estimator__alpha" in search.cv_results_
        assert "param_estimator__fit_intercept" in search.cv_results_

    def test_int_distribution_search(self, y_X_factory, default_sampler):
        """Test search with IntDistribution for integer parameters."""
        y, X = y_X_factory(length=100, n_targets=1, n_features=2)
        from yohou.preprocessing import LagTransformer

        search = OptunaSearchCV(
            forecaster=PointReductionForecaster(
                estimator=Ridge(),
                actual_transformer=LagTransformer(lag=[1, 2, 3]),
            ),
            param_distributions={
                "estimator__alpha": FloatDistribution(0.01, 10.0, log=True),
            },
            scoring=MeanAbsoluteError(),
            sampler=default_sampler,
            n_trials=3,
            cv=2,
        )
        search.fit(y, X_actual=X, forecasting_horizon=3)
        assert hasattr(search, "best_params_")

    def test_get_params_set_params_roundtrip(self, optuna_search_cv):
        """get_params → set_params roundtrip should produce identical state."""
        params = optuna_search_cv.get_params(deep=False)
        new_search = OptunaSearchCV(**params)
        assert new_search.get_params(deep=False) == params

    def test_repr_contains_class_name(self, optuna_search_cv):
        """repr should contain class name."""
        r = repr(optuna_search_cv)
        assert "OptunaSearchCV" in r

    @pytest.mark.slow
    def test_n_jobs_two(self, y_X_factory, default_sampler):
        """Test that n_jobs=2 runs without error."""
        y, X = y_X_factory(length=100, n_targets=1, n_features=2)
        search = OptunaSearchCV(
            forecaster=PointReductionForecaster(estimator=Ridge()),
            param_distributions={
                "estimator__alpha": FloatDistribution(0.01, 10.0, log=True),
            },
            scoring=MeanAbsoluteError(),
            sampler=default_sampler,
            n_trials=3,
            cv=2,
            n_jobs=2,
        )
        search.fit(y, X_actual=X, forecasting_horizon=3)
        assert hasattr(search, "best_params_")
        assert len(search.cv_results_["params"]) == 3


class TestErrorHandling:
    """Test error_score handling for single and multi-trial failure scenarios."""

    def test_error_score_nan(self, y_X_factory, default_sampler):
        """Test error_score=np.nan handles failing trials gracefully."""
        y, X = y_X_factory(length=100, n_targets=1, n_features=2)

        # Use parameter range that might cause issues
        search = OptunaSearchCV(
            forecaster=PointReductionForecaster(estimator=Ridge()),
            param_distributions={
                "estimator__alpha": FloatDistribution(0.01, 10.0, log=True),
            },
            scoring=MeanAbsoluteError(),
            sampler=default_sampler,
            n_trials=3,
            cv=2,
            error_score=np.nan,
        )
        # Should not raise even if some trials fail
        search.fit(y, X_actual=X, forecasting_horizon=3)

    def test_all_trials_fail_error_score_nan(self, y_X_factory, default_sampler, failing_forecaster):
        """Test that all-failing trials produce NaN scores with error_score=nan."""
        y, X = y_X_factory(length=100, n_targets=1, n_features=2)
        search = OptunaSearchCV(
            forecaster=failing_forecaster,
            param_distributions={
                "fail_on": CategoricalDistribution(["fit"]),
            },
            scoring=MeanAbsoluteError(),
            sampler=default_sampler,
            n_trials=2,
            cv=2,
            error_score=np.nan,
            refit=False,
        )
        search.fit(y, X_actual=X, forecasting_horizon=3)
        # All trials should have NaN scores
        assert np.all(np.isnan(search.cv_results_["mean_test_score"]))

    def test_all_trials_fail_error_score_raise(self, y_X_factory, default_sampler, failing_forecaster):
        """Test that error_score='raise' propagates errors."""
        y, X = y_X_factory(length=100, n_targets=1, n_features=2)
        search = OptunaSearchCV(
            forecaster=failing_forecaster,
            param_distributions={
                "fail_on": CategoricalDistribution(["fit"]),
            },
            scoring=MeanAbsoluteError(),
            sampler=default_sampler,
            n_trials=1,
            cv=2,
            error_score="raise",
            refit=False,
        )
        with pytest.raises(ValueError, match="intentional error"):
            search.fit(y, X_actual=X, forecasting_horizon=3)

    def test_single_metric_error_with_train_score(self, default_sampler, y_X_factory):
        """Test error handling branch for single metric with return_train_score."""

        class FailOnSecondFitForecaster(PointReductionForecaster):
            """A forecaster that fails on every fit call."""

            _fit_count = 0

            def fit(self, y, X_actual=None, forecasting_horizon=None, **kwargs):
                """Raise on every fit call."""
                FailOnSecondFitForecaster._fit_count += 1
                raise RuntimeError("Intentional fit failure")

        FailOnSecondFitForecaster._fit_count = 0

        search = OptunaSearchCV(
            forecaster=FailOnSecondFitForecaster(estimator=Ridge()),
            param_distributions={
                "estimator__alpha": FloatDistribution(0.01, 10.0),
            },
            scoring=MeanAbsoluteError(),
            sampler=default_sampler,
            n_trials=1,
            cv=2,
            refit=False,
            error_score=np.nan,
            return_train_score=True,
        )

        y, X = y_X_factory(length=100, n_targets=1, n_features=2)
        search.fit(y, X_actual=X, forecasting_horizon=3)

        assert hasattr(search, "cv_results_")
        assert FailOnSecondFitForecaster._fit_count > 0


class TestSamplerAndCallbacks:
    """Test sampler, callback, and storage integration."""

    def test_custom_sampler(self, y_X_factory):
        """Test using a custom sampler."""
        y, X = y_X_factory(length=100, n_targets=1, n_features=2)
        sampler = Sampler(sampler=optuna.samplers.RandomSampler, seed=123)
        search = OptunaSearchCV(
            forecaster=PointReductionForecaster(estimator=Ridge()),
            param_distributions={
                "estimator__alpha": FloatDistribution(0.01, 10.0, log=True),
            },
            scoring=MeanAbsoluteError(),
            sampler=sampler,
            n_trials=3,
            cv=2,
        )
        search.fit(y, X_actual=X, forecasting_horizon=3)
        assert hasattr(search, "best_params_")

    def test_timeout(self, y_X_factory, default_sampler):
        """Test timeout parameter is accepted."""
        y, X = y_X_factory(length=100, n_targets=1, n_features=2)
        search = OptunaSearchCV(
            forecaster=PointReductionForecaster(estimator=Ridge()),
            param_distributions={
                "estimator__alpha": FloatDistribution(0.01, 10.0, log=True),
            },
            scoring=MeanAbsoluteError(),
            sampler=default_sampler,
            n_trials=3,
            timeout=300,
            cv=2,
        )
        search.fit(y, X_actual=X, forecasting_horizon=3)
        assert hasattr(search, "best_params_")

    def test_invalid_callbacks_type_raises(self, y_X_factory, default_sampler):
        """Test that non-dict callbacks raises TypeError."""
        y, X = y_X_factory(length=100, n_targets=1, n_features=2)
        search = OptunaSearchCV(
            forecaster=PointReductionForecaster(estimator=Ridge()),
            param_distributions={
                "estimator__alpha": FloatDistribution(0.01, 10.0, log=True),
            },
            scoring=MeanAbsoluteError(),
            sampler=default_sampler,
            n_trials=2,
            cv=2,
            callbacks=["not", "a", "dict"],
        )
        with pytest.raises(TypeError, match="callbacks must be a dict"):
            search.fit(y, X_actual=X, forecasting_horizon=3)

    def test_invalid_callback_value_raises(self, y_X_factory, default_sampler):
        """Test that non-Callback values in callbacks dict raises TypeError."""
        y, X = y_X_factory(length=100, n_targets=1, n_features=2)
        search = OptunaSearchCV(
            forecaster=PointReductionForecaster(estimator=Ridge()),
            param_distributions={
                "estimator__alpha": FloatDistribution(0.01, 10.0, log=True),
            },
            scoring=MeanAbsoluteError(),
            sampler=default_sampler,
            n_trials=2,
            cv=2,
            callbacks={"bad": "not_a_callback"},
        )
        with pytest.raises(TypeError, match="must be a Callback instance"):
            search.fit(y, X_actual=X, forecasting_horizon=3)

    def test_valid_callback(self, y_X_factory, default_sampler):
        """Test that valid callback runs without error."""
        from yohou_optuna import Callback

        y, X = y_X_factory(length=100, n_targets=1, n_features=2)
        search = OptunaSearchCV(
            forecaster=PointReductionForecaster(estimator=Ridge()),
            param_distributions={
                "estimator__alpha": FloatDistribution(0.01, 10.0, log=True),
            },
            scoring=MeanAbsoluteError(),
            sampler=default_sampler,
            n_trials=3,
            cv=2,
            callbacks={"stop": Callback(callback=optuna.study.MaxTrialsCallback, n_trials=3)},
        )
        search.fit(y, X_actual=X, forecasting_horizon=3)
        assert hasattr(search, "best_params_")

    def test_storage_wrapper(self, y_X_factory, default_sampler):
        """Test that storage parameter is accepted."""
        from yohou_optuna import Storage

        y, X = y_X_factory(length=100, n_targets=1, n_features=2)
        search = OptunaSearchCV(
            forecaster=PointReductionForecaster(estimator=Ridge()),
            param_distributions={
                "estimator__alpha": FloatDistribution(0.01, 10.0, log=True),
            },
            scoring=MeanAbsoluteError(),
            sampler=default_sampler,
            n_trials=3,
            cv=2,
            storage=Storage(storage=optuna.storages.InMemoryStorage),
        )
        search.fit(y, X_actual=X, forecasting_horizon=3)
        assert hasattr(search, "best_params_")

    def test_fit_with_sampler_none_uses_default(self, y_X_factory):
        """Test that fit works when sampler is None (uses optuna default)."""
        y, X = y_X_factory(length=100, n_targets=1, n_features=2)
        search = OptunaSearchCV(
            forecaster=PointReductionForecaster(estimator=Ridge()),
            param_distributions={
                "estimator__alpha": FloatDistribution(0.01, 10.0, log=True),
            },
            scoring=MeanAbsoluteError(),
            sampler=None,
            n_trials=2,
            cv=2,
            refit=True,
        )
        search.fit(y, X_actual=X, forecasting_horizon=3)
        assert hasattr(search, "best_params_")

    def test_existing_study_with_sampler_none(self, y_X_factory):
        """Test that existing study is used without modifying sampler when None."""
        y, X = y_X_factory(length=100, n_targets=1, n_features=2)
        existing_study = optuna.create_study(direction="maximize")
        search = OptunaSearchCV(
            forecaster=PointReductionForecaster(estimator=Ridge()),
            param_distributions={
                "estimator__alpha": FloatDistribution(0.01, 10.0, log=True),
            },
            scoring=MeanAbsoluteError(),
            sampler=None,
            n_trials=2,
            cv=2,
            refit=True,
        )
        search.fit(y, X_actual=X, forecasting_horizon=3, study=existing_study)
        assert search.study_ is existing_study


class TestObjective:
    """Test _Objective internals, error paths, and edge cases."""

    def test_objective_callable_returns_float(self, y_X_factory, default_sampler):
        """Test that objective returns a float score per trial."""
        y, X = y_X_factory(length=100, n_targets=1, n_features=2)
        search = OptunaSearchCV(
            forecaster=PointReductionForecaster(estimator=Ridge()),
            param_distributions={
                "estimator__alpha": FloatDistribution(0.01, 10.0, log=True),
            },
            scoring=MeanAbsoluteError(),
            sampler=default_sampler,
            n_trials=3,
            cv=2,
        )
        search.fit(y, X_actual=X, forecasting_horizon=3)

        for trial in search.trials_:
            assert trial.state == optuna.trial.TrialState.COMPLETE
            assert isinstance(trial.value, float)

    def test_objective_stores_parameters_as_user_attrs(self, y_X_factory, default_sampler):
        """Test that suggested params are stored in trial user attributes."""
        y, X = y_X_factory(length=100, n_targets=1, n_features=2)
        search = OptunaSearchCV(
            forecaster=PointReductionForecaster(estimator=Ridge()),
            param_distributions={
                "estimator__alpha": FloatDistribution(0.01, 10.0, log=True),
            },
            scoring=MeanAbsoluteError(),
            sampler=default_sampler,
            n_trials=3,
            cv=2,
        )
        search.fit(y, X_actual=X, forecasting_horizon=3)

        for trial in search.trials_:
            assert "param_estimator__alpha" in trial.user_attrs

    def test_objective_stores_timing(self, y_X_factory, default_sampler):
        """Test that fit/score timing is stored in trial user attributes."""
        y, X = y_X_factory(length=100, n_targets=1, n_features=2)
        search = OptunaSearchCV(
            forecaster=PointReductionForecaster(estimator=Ridge()),
            param_distributions={
                "estimator__alpha": FloatDistribution(0.01, 10.0, log=True),
            },
            scoring=MeanAbsoluteError(),
            sampler=default_sampler,
            n_trials=2,
            cv=2,
        )
        search.fit(y, X_actual=X, forecasting_horizon=3)

        trial = search.trials_[0]
        assert "mean_fit_time" in trial.user_attrs
        assert "std_fit_time" in trial.user_attrs
        assert "mean_score_time" in trial.user_attrs
        assert "std_score_time" in trial.user_attrs
        assert trial.user_attrs["mean_fit_time"] >= 0

    def test_objective_stores_split_scores(self, y_X_factory, default_sampler):
        """Test that per-split scores are stored in trial user attributes."""
        y, X = y_X_factory(length=100, n_targets=1, n_features=2)
        search = OptunaSearchCV(
            forecaster=PointReductionForecaster(estimator=Ridge()),
            param_distributions={
                "estimator__alpha": FloatDistribution(0.01, 10.0, log=True),
            },
            scoring=MeanAbsoluteError(),
            sampler=default_sampler,
            n_trials=2,
            cv=3,
        )
        search.fit(y, X_actual=X, forecasting_horizon=3)

        trial = search.trials_[0]
        assert "split0_test_score" in trial.user_attrs
        assert "split1_test_score" in trial.user_attrs
        assert "split2_test_score" in trial.user_attrs
        assert "mean_test_score" in trial.user_attrs

    def test_handle_error_stores_exception_info(self, default_sampler, mocker):
        """Test that _handle_error stores exception details in trial attrs."""
        from yohou_optuna.objective import _Objective

        mock_trial = mocker.MagicMock()
        mock_trial.user_attrs = {}

        def set_user_attr(key, val):
            mock_trial.user_attrs[key] = val

        mock_trial.set_user_attr = set_user_attr
        mock_trial.suggest_float = mocker.MagicMock(return_value=1.0)

        objective = _Objective(
            forecaster=PointReductionForecaster(estimator=Ridge()),
            param_distributions={"estimator__alpha": FloatDistribution(0.01, 10.0)},
            y=None,
            X_actual=None,
            X_future=None,
            X_forecast=None,
            forecasting_horizon=3,
            splits=[],
            scorers=MeanAbsoluteError(),
            fit_params={},
            predict_func_params={},
            score_params={},
            return_train_score=False,
            error_score=0.0,
            multimetric=False,
            refit=False,
        )

        test_exception = ValueError("Test error message")
        result = objective._handle_error(mock_trial, test_exception)

        assert mock_trial.user_attrs["exception"] == "Test error message"
        assert mock_trial.user_attrs["exception_type"] == "ValueError"
        assert result == 0.0

    def test_handle_error_with_nan_returns_neg_inf(self, mocker):
        """Test that _handle_error returns -inf when error_score is nan."""
        from yohou_optuna.objective import _Objective

        mock_trial = mocker.MagicMock()
        mock_trial.user_attrs = {}
        mock_trial.set_user_attr = lambda k, v: mock_trial.user_attrs.update({k: v})

        objective = _Objective(
            forecaster=PointReductionForecaster(estimator=Ridge()),
            param_distributions={"estimator__alpha": FloatDistribution(0.01, 10.0)},
            y=None,
            X_actual=None,
            X_future=None,
            X_forecast=None,
            forecasting_horizon=3,
            splits=[],
            scorers=MeanAbsoluteError(),
            fit_params={},
            predict_func_params={},
            score_params={},
            return_train_score=False,
            error_score=np.nan,
            multimetric=False,
            refit=False,
        )

        result = objective._handle_error(mock_trial, RuntimeError("fail"))
        assert result == float("-inf")

    def test_handle_error_with_raise_propagates_exception(self, mocker):
        """Test that _handle_error raises when error_score='raise'."""
        from yohou_optuna.objective import _Objective

        mock_trial = mocker.MagicMock()
        mock_trial.user_attrs = {}
        mock_trial.set_user_attr = lambda k, v: mock_trial.user_attrs.update({k: v})

        objective = _Objective(
            forecaster=PointReductionForecaster(estimator=Ridge()),
            param_distributions={"estimator__alpha": FloatDistribution(0.01, 10.0)},
            y=None,
            X_actual=None,
            X_future=None,
            X_forecast=None,
            forecasting_horizon=3,
            splits=[],
            scorers=MeanAbsoluteError(),
            fit_params={},
            predict_func_params={},
            score_params={},
            return_train_score=False,
            error_score="raise",
            multimetric=False,
            refit=False,
        )

        with pytest.raises(RuntimeError, match="Intentional"):
            objective._handle_error(mock_trial, RuntimeError("Intentional"))

    def test_get_primary_metric_no_test_keys_returns_neg_inf(self, mocker):
        """Test that _get_primary_metric returns -inf when no mean_test_ keys."""
        from yohou_optuna.objective import _Objective

        mock_trial = mocker.MagicMock()
        mock_trial.user_attrs = {}

        objective = _Objective(
            forecaster=PointReductionForecaster(estimator=Ridge()),
            param_distributions={"estimator__alpha": FloatDistribution(0.01, 10.0)},
            y=None,
            X_actual=None,
            X_future=None,
            X_forecast=None,
            forecasting_horizon=3,
            splits=[],
            scorers=MeanAbsoluteError(),
            fit_params={},
            predict_func_params={},
            score_params={},
            return_train_score=False,
            error_score=np.nan,
            multimetric=True,
            refit=False,
        )

        result = objective._get_primary_metric(mock_trial)
        assert result == float("-inf")

    def test_store_multimetric_scores_non_dict_early_return(self, mocker):
        """Test that _store_mean_multimetric_scores returns early for non-dict scores."""
        from yohou_optuna.objective import _Objective

        mock_trial = mocker.MagicMock()
        mock_trial.user_attrs = {}
        mock_trial.set_user_attr = lambda k, v: mock_trial.user_attrs.update({k: v})

        objective = _Objective(
            forecaster=PointReductionForecaster(estimator=Ridge()),
            param_distributions={"estimator__alpha": FloatDistribution(0.01, 10.0)},
            y=None,
            X_actual=None,
            X_future=None,
            X_forecast=None,
            forecasting_horizon=3,
            splits=[],
            scorers=MeanAbsoluteError(),
            fit_params={},
            predict_func_params={},
            score_params={},
            return_train_score=False,
            error_score=np.nan,
            multimetric=True,
            refit=False,
        )

        objective._store_mean_multimetric_scores(mock_trial, [0.5, 0.6], [])
        mean_test_keys = [k for k in mock_trial.user_attrs if k.startswith("mean_test_")]
        assert len(mean_test_keys) == 0

    def test_store_multimetric_scores_empty_list_early_return(self, mocker):
        """Test that _store_mean_multimetric_scores returns early for empty list."""
        from yohou_optuna.objective import _Objective

        mock_trial = mocker.MagicMock()
        mock_trial.user_attrs = {}
        mock_trial.set_user_attr = lambda k, v: mock_trial.user_attrs.update({k: v})

        objective = _Objective(
            forecaster=PointReductionForecaster(estimator=Ridge()),
            param_distributions={"estimator__alpha": FloatDistribution(0.01, 10.0)},
            y=None,
            X_actual=None,
            X_future=None,
            X_forecast=None,
            forecasting_horizon=3,
            splits=[],
            scorers=MeanAbsoluteError(),
            fit_params={},
            predict_func_params={},
            score_params={},
            return_train_score=False,
            error_score=np.nan,
            multimetric=True,
            refit=False,
        )

        objective._store_mean_multimetric_scores(mock_trial, [], [])
        mean_test_keys = [k for k in mock_trial.user_attrs if k.startswith("mean_test_")]
        assert len(mean_test_keys) == 0


class TestBuildCVResults:
    """Test _build_cv_results utility function and edge cases."""

    def test_empty_trials_returns_empty(self):
        """Test that empty trials produce empty params list."""
        from yohou_optuna.utils import _build_cv_results

        results = _build_cv_results([], multimetric=False)
        assert results == {"params": []}

    def test_rankings_rank_one_is_best(self, y_X_factory, default_sampler):
        """Test that rank 1 corresponds to the best score."""
        y, X = y_X_factory(length=100, n_targets=1, n_features=2)
        search = OptunaSearchCV(
            forecaster=PointReductionForecaster(estimator=Ridge()),
            param_distributions={
                "estimator__alpha": FloatDistribution(0.01, 10.0, log=True),
            },
            scoring=MeanAbsoluteError(),
            sampler=default_sampler,
            n_trials=5,
            cv=2,
        )
        search.fit(y, X_actual=X, forecasting_horizon=3)

        cv = search.cv_results_
        best_idx = np.argmax(cv["mean_test_score"])
        assert cv["rank_test_score"][best_idx] == 1

    def test_params_list_matches_n_trials(self, y_X_factory, default_sampler):
        """Test that params list length matches completed trials."""
        y, X = y_X_factory(length=100, n_targets=1, n_features=2)
        search = OptunaSearchCV(
            forecaster=PointReductionForecaster(estimator=Ridge()),
            param_distributions={
                "estimator__alpha": FloatDistribution(0.01, 10.0, log=True),
            },
            scoring=MeanAbsoluteError(),
            sampler=default_sampler,
            n_trials=4,
            cv=2,
        )
        search.fit(y, X_actual=X, forecasting_horizon=3)

        assert len(search.cv_results_["params"]) == 4
        for params_dict in search.cv_results_["params"]:
            assert isinstance(params_dict, dict)
            assert "estimator__alpha" in params_dict

    def test_std_test_score_is_nonnegative(self, optuna_search_cv, y_X_factory):
        """Test that std of test scores is non-negative."""
        y, X = y_X_factory(length=100, n_targets=1, n_features=2)
        optuna_search_cv.fit(y, X_actual=X, forecasting_horizon=3)

        std_scores = optuna_search_cv.cv_results_["std_test_score"]
        assert np.all(std_scores >= 0)

    def test_multimetric_rankings_per_metric(self, y_X_factory, default_sampler):
        """Test that multi-metric produces separate rankings per metric."""
        y, X = y_X_factory(length=100, n_targets=1, n_features=2)
        search = OptunaSearchCV(
            forecaster=PointReductionForecaster(estimator=Ridge()),
            param_distributions={
                "estimator__alpha": FloatDistribution(0.01, 10.0, log=True),
            },
            scoring={
                "mae": MeanAbsoluteError(),
                "rmse": RootMeanSquaredError(),
            },
            sampler=default_sampler,
            n_trials=4,
            refit="mae",
            cv=2,
        )
        search.fit(y, X_actual=X, forecasting_horizon=3)

        cv = search.cv_results_
        assert "rank_test_mae" in cv
        assert "rank_test_rmse" in cv
        assert np.min(cv["rank_test_mae"]) == 1
        assert np.min(cv["rank_test_rmse"]) == 1

    def test_build_cv_results_missing_split_keys(self, mocker):
        """Test that std computation handles missing split keys gracefully."""
        from yohou_optuna.utils import _build_cv_results

        mock_trial = mocker.MagicMock()
        mock_trial.state = optuna.trial.TrialState.COMPLETE
        mock_trial.user_attrs = {
            "mean_test_score": 0.5,
            "param_estimator__alpha": 1.0,
        }
        mock_trial.params = {"estimator__alpha": 1.0}

        results = _build_cv_results([mock_trial], multimetric=False, return_train_score=False)

        assert "mean_test_score" in results
        assert "std_test_score" in results

    def test_build_cv_results_missing_train_split_keys(self, mocker):
        """Test that std computation handles missing train split keys gracefully."""
        from yohou_optuna.utils import _build_cv_results

        mock_trial = mocker.MagicMock()
        mock_trial.state = optuna.trial.TrialState.COMPLETE
        mock_trial.user_attrs = {
            "mean_test_score": 0.5,
            "mean_train_score": 0.6,
            "split0_test_score": 0.45,
            "split1_test_score": 0.55,
            "param_estimator__alpha": 1.0,
        }
        mock_trial.params = {"estimator__alpha": 1.0}

        results = _build_cv_results([mock_trial], multimetric=False, return_train_score=True)

        assert "std_test_score" in results
        assert "std_train_score" in results

    def test_build_cv_results_error_trial_before_successful_multimetric(self, mocker):
        """Test that metric names are inferred even when the first trial has no scores."""
        from yohou_optuna.utils import _build_cv_results

        # Error trial: completed but no mean_test_ attrs (exception before _store_mean_scores)
        error_trial = mocker.MagicMock()
        error_trial.state = optuna.trial.TrialState.COMPLETE
        error_trial.user_attrs = {
            "param_estimator__alpha": 1.0,
            "exception": "some error",
            "exception_type": "ValueError",
        }

        # Successful trial with multi-metric scores
        good_trial = mocker.MagicMock()
        good_trial.state = optuna.trial.TrialState.COMPLETE
        good_trial.user_attrs = {
            "param_estimator__alpha": 2.0,
            "mean_test_mae": -0.5,
            "mean_test_rmse": -0.7,
            "split0_test_mae": -0.4,
            "split1_test_mae": -0.6,
            "split0_test_rmse": -0.6,
            "split1_test_rmse": -0.8,
            "mean_fit_time": 0.1,
            "std_fit_time": 0.01,
            "mean_score_time": 0.05,
            "std_score_time": 0.005,
        }

        results = _build_cv_results([error_trial, good_trial], multimetric=True, return_train_score=False)

        assert "rank_test_mae" in results
        assert "rank_test_rmse" in results

    def test_build_cv_results_all_error_trials_multimetric(self, mocker):
        """Test that all error trials produce empty metric names gracefully."""
        from yohou_optuna.utils import _build_cv_results

        error_trial = mocker.MagicMock()
        error_trial.state = optuna.trial.TrialState.COMPLETE
        error_trial.user_attrs = {
            "param_estimator__alpha": 1.0,
            "exception": "some error",
        }

        results = _build_cv_results([error_trial], multimetric=True, return_train_score=False)

        assert "params" in results
        assert len(results["params"]) == 1


@pytest.mark.integration
class TestIntegration:
    """End-to-end tests combining OptunaSearchCV with compose modules."""

    def test_with_feature_pipeline(self, y_X_factory, default_sampler):
        """Test OptunaSearchCV with FeaturePipeline wrapping."""
        y, X = y_X_factory(length=100, n_targets=1, n_features=2)
        from yohou.preprocessing import LagTransformer

        forecaster = PointReductionForecaster(
            estimator=Ridge(),
            actual_transformer=LagTransformer(lag=[1, 2, 3]),
        )
        search = OptunaSearchCV(
            forecaster=forecaster,
            param_distributions={
                "estimator__alpha": FloatDistribution(0.01, 10.0, log=True),
            },
            scoring=MeanAbsoluteError(),
            sampler=default_sampler,
            n_trials=3,
            cv=2,
        )
        search.fit(y, X_actual=X, forecasting_horizon=3)
        y_pred = search.predict(forecasting_horizon=3)
        assert y_pred is not None
        assert len(y_pred) > 0

    @pytest.mark.filterwarnings("ignore::sklearn.exceptions.DataConversionWarning")
    def test_fit_with_x_future(self, y_X_factory, default_sampler):
        """Test OptunaSearchCV passes X_future through fit and predict."""
        import polars as pl
        from sklearn.ensemble import HistGradientBoostingRegressor

        y, X = y_X_factory(length=100, n_targets=1, n_features=2)
        time_col = y["time"]
        X_future = pl.DataFrame({"time": time_col, "future_feat": range(len(time_col))})

        search = OptunaSearchCV(
            forecaster=PointReductionForecaster(estimator=HistGradientBoostingRegressor(max_iter=10)),
            param_distributions={
                "estimator__max_iter": CategoricalDistribution([10, 20]),
            },
            scoring=MeanAbsoluteError(),
            sampler=default_sampler,
            n_trials=2,
            cv=2,
        )
        search.fit(y, X_actual=X, forecasting_horizon=1, X_future=X_future)
        assert hasattr(search, "best_params_")
        y_pred = search.predict(forecasting_horizon=1)
        assert y_pred is not None
        assert len(y_pred) > 0

    def test_three_metrics(self, y_X_factory, default_sampler):
        """Test search with three scoring metrics."""
        from yohou.metrics import MeanSquaredError

        y, X = y_X_factory(length=100, n_targets=1, n_features=2)
        search = OptunaSearchCV(
            forecaster=PointReductionForecaster(estimator=Ridge()),
            param_distributions={
                "estimator__alpha": FloatDistribution(0.01, 10.0, log=True),
            },
            scoring={
                "mae": MeanAbsoluteError(),
                "rmse": RootMeanSquaredError(),
                "mse": MeanSquaredError(),
            },
            sampler=default_sampler,
            n_trials=3,
            refit="mae",
            cv=2,
        )
        search.fit(y, X_actual=X, forecasting_horizon=3)

        assert "mean_test_mae" in search.cv_results_
        assert "mean_test_rmse" in search.cv_results_
        assert "mean_test_mse" in search.cv_results_
        assert "rank_test_mae" in search.cv_results_
        assert "rank_test_rmse" in search.cv_results_
        assert "rank_test_mse" in search.cv_results_

    def test_fit_duration_tracked(self, optuna_search_cv, y_X_factory):
        """Test that refit_time_ is set and is positive."""
        y, X = y_X_factory(length=100, n_targets=1, n_features=2)
        optuna_search_cv.fit(y, X_actual=X, forecasting_horizon=3)

        assert hasattr(optuna_search_cv, "refit_time_")
        assert isinstance(optuna_search_cv.refit_time_, float)
        assert optuna_search_cv.refit_time_ > 0

    def test_study_direction_is_maximize(self, optuna_search_cv, y_X_factory):
        """Test that the optuna study direction is maximize."""
        y, X = y_X_factory(length=100, n_targets=1, n_features=2)
        optuna_search_cv.fit(y, X_actual=X, forecasting_horizon=3)

        assert optuna_search_cv.study_.direction == optuna.study.StudyDirection.MAXIMIZE

    def test_study_sampler_type(self, y_X_factory):
        """Test that custom sampler type is used in the study."""
        y, X = y_X_factory(length=100, n_targets=1, n_features=2)
        sampler = Sampler(sampler=optuna.samplers.RandomSampler, seed=99)
        search = OptunaSearchCV(
            forecaster=PointReductionForecaster(estimator=Ridge()),
            param_distributions={
                "estimator__alpha": FloatDistribution(0.01, 10.0, log=True),
            },
            scoring=MeanAbsoluteError(),
            sampler=sampler,
            n_trials=2,
            cv=2,
        )
        search.fit(y, X_actual=X, forecasting_horizon=3)

        assert isinstance(search.study_.sampler, optuna.samplers.RandomSampler)

    def test_trial_states_all_complete(self, optuna_search_cv, y_X_factory):
        """Test that all trials have COMPLETE state."""
        y, X = y_X_factory(length=100, n_targets=1, n_features=2)
        optuna_search_cv.fit(y, X_actual=X, forecasting_horizon=3)

        for trial in optuna_search_cv.trials_:
            assert trial.state == optuna.trial.TrialState.COMPLETE


class TestSklearnTags:
    """Test __sklearn_tags__ delegation and search_type tag."""

    def test_tags_from_fitted_forecaster(self, optuna_search_cv, y_X_factory):
        """Test that tags are delegated from best_forecaster_ after fit."""
        y, X = y_X_factory(length=100, n_targets=1, n_features=2)
        optuna_search_cv.fit(y, X_actual=X, forecasting_horizon=3)

        tags = optuna_search_cv.__sklearn_tags__()
        assert tags is not None

    def test_tags_from_unfitted_forecaster(self, default_sampler):
        """Test that tags are delegated from forecaster before fit."""
        search = OptunaSearchCV(
            forecaster=PointReductionForecaster(estimator=Ridge()),
            param_distributions={
                "estimator__alpha": FloatDistribution(0.01, 10.0, log=True),
            },
            scoring=MeanAbsoluteError(),
            sampler=default_sampler,
            n_trials=2,
            cv=2,
        )
        tags = search.__sklearn_tags__()
        assert tags is not None

    def test_sklearn_tags_includes_search_type(self, default_sampler):
        """Test that __sklearn_tags__ exposes optuna search type via forecaster_tags."""
        search = OptunaSearchCV(
            forecaster=PointReductionForecaster(estimator=Ridge()),
            param_distributions={
                "estimator__alpha": FloatDistribution(0.01, 10.0, log=True),
            },
            scoring=MeanAbsoluteError(),
            sampler=default_sampler,
            n_trials=2,
            cv=2,
        )
        tags = search.__sklearn_tags__()
        if hasattr(tags, "forecaster_tags") and tags.forecaster_tags is not None:
            assert tags.forecaster_tags.search_type == "optuna"


class TestPanelData:
    """Test OptunaSearchCV with panel data (__ separator columns)."""

    def test_fit_with_panel_data_succeeds(self, y_X_factory, default_sampler):
        """Test that fit works with panel data using __ separator."""
        y, X = y_X_factory(length=100, n_targets=1, n_features=2, panel=True, n_groups=2)
        search = OptunaSearchCV(
            forecaster=PointReductionForecaster(estimator=Ridge()),
            param_distributions={
                "estimator__alpha": FloatDistribution(0.01, 10.0, log=True),
            },
            scoring=MeanAbsoluteError(),
            sampler=default_sampler,
            n_trials=2,
            cv=2,
        )
        search.fit(y, X_actual=X, forecasting_horizon=3)
        assert hasattr(search, "best_params_")
        assert hasattr(search, "cv_results_")

    def test_cv_results_structure_with_panel_data(self, y_X_factory, default_sampler):
        """Test cv_results_ has correct structure with panel data."""
        y, X = y_X_factory(length=100, n_targets=1, n_features=2, panel=True, n_groups=3)
        search = OptunaSearchCV(
            forecaster=PointReductionForecaster(estimator=Ridge()),
            param_distributions={
                "estimator__alpha": FloatDistribution(0.01, 10.0, log=True),
            },
            scoring=MeanAbsoluteError(),
            sampler=default_sampler,
            n_trials=3,
            cv=2,
        )
        search.fit(y, X_actual=X, forecasting_horizon=3)

        cv_results = search.cv_results_
        assert len(cv_results["params"]) == 3
        assert "mean_test_score" in cv_results
        assert "rank_test_score" in cv_results

    def test_predict_with_panel_data_returns_all_groups(self, y_X_factory, default_sampler):
        """Test predict returns forecasts for all panel groups."""
        y, X = y_X_factory(length=100, n_targets=1, n_features=2, panel=True, n_groups=2)
        search = OptunaSearchCV(
            forecaster=PointReductionForecaster(estimator=Ridge()),
            param_distributions={
                "estimator__alpha": FloatDistribution(0.01, 10.0, log=True),
            },
            scoring=MeanAbsoluteError(),
            sampler=default_sampler,
            n_trials=2,
            cv=2,
            refit=True,
        )
        search.fit(y, X_actual=X, forecasting_horizon=3)
        y_pred = search.predict(forecasting_horizon=3)
        assert y_pred is not None
        # Panel data should have columns for each group
        assert len(y_pred.columns) > 2  # time + observed_time + group columns


class TestForecasterDelegation:
    """Test method delegation to best_forecaster_ after fit."""

    def test_observe_delegates_to_best_forecaster(self, optuna_search_cv, y_X_factory):
        """Test that observe() delegates to best_forecaster_ after fit."""
        y, X = y_X_factory(length=100, n_targets=1, n_features=2)
        optuna_search_cv.fit(y, X_actual=X, forecasting_horizon=3)

        # Get new data for observe
        y_new, X_new = y_X_factory(length=10, n_targets=1, n_features=2, seed=99)
        result = optuna_search_cv.observe(y_new, X_actual=X_new)
        assert result is optuna_search_cv

    def test_observe_predict_delegates_to_best_forecaster(self, optuna_search_cv, y_X_factory):
        """Test that observe_predict() delegates to best_forecaster_ after fit."""
        y, X = y_X_factory(length=100, n_targets=1, n_features=2)
        optuna_search_cv.fit(y, X_actual=X, forecasting_horizon=3)

        # Get new data for observe_predict
        y_new, X_new = y_X_factory(length=10, n_targets=1, n_features=2, seed=99)
        y_pred = optuna_search_cv.observe_predict(y_new, X_actual=X_new, forecasting_horizon=3)
        assert y_pred is not None
        assert len(y_pred) > 0

    def test_observe_before_fit_raises_error(self, optuna_search_cv, y_X_factory):
        """Test that observe() before fit raises AttributeError."""
        y, X = y_X_factory(length=10, n_targets=1, n_features=2)
        with pytest.raises(AttributeError):
            optuna_search_cv.observe(y, X_actual=X)

    def test_observe_predict_before_fit_raises_error(self, optuna_search_cv, y_X_factory):
        """Test that observe_predict() before fit raises AttributeError."""
        y, X = y_X_factory(length=10, n_targets=1, n_features=2)
        with pytest.raises(AttributeError):
            optuna_search_cv.observe_predict(y, X_actual=X, forecasting_horizon=3)


@pytest.mark.slow
class TestStress:
    """Stress tests with large search spaces and high trial counts."""

    def test_large_search_space(self, y_X_factory, default_sampler):
        """Test search with many parameters."""
        y, X = y_X_factory(length=100, n_targets=1, n_features=2)
        search = OptunaSearchCV(
            forecaster=PointReductionForecaster(estimator=Ridge()),
            param_distributions={
                "estimator__alpha": FloatDistribution(0.01, 10.0, log=True),
                "estimator__fit_intercept": CategoricalDistribution([True, False]),
                "estimator__copy_X": CategoricalDistribution([True, False]),
                "estimator__positive": CategoricalDistribution([True, False]),
            },
            scoring=MeanAbsoluteError(),
            sampler=default_sampler,
            n_trials=10,
            cv=2,
        )
        search.fit(y, X_actual=X, forecasting_horizon=3)
        assert len(search.cv_results_["params"]) == 10
        for key in ["param_estimator__alpha", "param_estimator__fit_intercept"]:
            assert key in search.cv_results_

    def test_high_trial_count(self, y_X_factory, default_sampler):
        """Test search with high number of trials."""
        y, X = y_X_factory(length=100, n_targets=1, n_features=2)
        search = OptunaSearchCV(
            forecaster=PointReductionForecaster(estimator=Ridge()),
            param_distributions={
                "estimator__alpha": FloatDistribution(0.01, 10.0, log=True),
            },
            scoring=MeanAbsoluteError(),
            sampler=default_sampler,
            n_trials=20,
            cv=2,
        )
        search.fit(y, X_actual=X, forecasting_horizon=3)
        assert len(search.cv_results_["params"]) == 20


@pytest.mark.integration
class TestStorageIntegration:
    """Test file-based storage integration."""

    def test_sqlite_storage_persistence(self, y_X_factory, default_sampler, tmp_path):
        """Test that SQLite storage persists study data."""
        from yohou_optuna import Storage

        db_path = tmp_path / "test_study.db"
        storage = Storage(storage=optuna.storages.RDBStorage, url=f"sqlite:///{db_path}")

        y, X = y_X_factory(length=100, n_targets=1, n_features=2)
        search = OptunaSearchCV(
            forecaster=PointReductionForecaster(estimator=Ridge()),
            param_distributions={
                "estimator__alpha": FloatDistribution(0.01, 10.0, log=True),
            },
            scoring=MeanAbsoluteError(),
            sampler=default_sampler,
            n_trials=2,
            cv=2,
            storage=storage,
        )
        search.fit(y, X_actual=X, forecasting_horizon=3)

        # Verify database file was created
        assert db_path.exists()

    def test_study_resumption_from_storage(self, y_X_factory, default_sampler, tmp_path):
        """Test that study can be resumed from file storage."""
        db_path = tmp_path / "resume_study.db"
        storage_url = f"sqlite:///{db_path}"

        y, X = y_X_factory(length=100, n_targets=1, n_features=2)

        # First fit with 2 trials
        study1 = optuna.create_study(
            direction="maximize",
            storage=storage_url,
            study_name="resume_test",
        )
        search1 = OptunaSearchCV(
            forecaster=PointReductionForecaster(estimator=Ridge()),
            param_distributions={
                "estimator__alpha": FloatDistribution(0.01, 10.0, log=True),
            },
            scoring=MeanAbsoluteError(),
            sampler=default_sampler,
            n_trials=2,
            cv=2,
            refit=False,
        )
        search1.fit(y, X_actual=X, forecasting_horizon=3, study=study1)
        first_count = len(study1.trials)

        # Resume with same study
        study2 = optuna.load_study(study_name="resume_test", storage=storage_url)
        search2 = OptunaSearchCV(
            forecaster=PointReductionForecaster(estimator=Ridge()),
            param_distributions={
                "estimator__alpha": FloatDistribution(0.01, 10.0, log=True),
            },
            scoring=MeanAbsoluteError(),
            sampler=default_sampler,
            n_trials=2,
            cv=2,
            refit=False,
        )
        search2.fit(y, X_actual=X, forecasting_horizon=3, study=study2)

        # Should have 4 total trials
        assert len(study2.trials) == first_count + 2


class TestIntervalPrediction:
    """Test interval forecasting support."""

    def test_point_forecaster_no_predict_interval(self, optuna_search_cv, y_X_factory):
        """Test that point forecaster does not have predict_interval available."""
        y, X = y_X_factory(length=100, n_targets=1, n_features=2)
        optuna_search_cv.fit(y, X_actual=X, forecasting_horizon=3)

        # PointReductionForecaster doesn't support interval prediction
        # The method should not be available via available_if decorator
        with pytest.raises(AttributeError):
            optuna_search_cv.predict_interval(forecasting_horizon=3)

    @pytest.mark.slow
    def test_interval_forecaster_fit_and_predict(self, y_X_factory, default_sampler):
        """Test that interval forecaster can be fitted and make predictions."""
        from yohou.interval import IntervalReductionForecaster
        from yohou.metrics import IntervalScore

        y, X = y_X_factory(length=100, n_targets=1, n_features=2)
        search = OptunaSearchCV(
            forecaster=IntervalReductionForecaster(),
            param_distributions={
                "estimator__estimator__alpha": FloatDistribution(0.0, 1.0),
            },
            scoring=IntervalScore(coverage_rates=[0.1, 0.5, 0.9]),
            sampler=default_sampler,
            n_trials=2,
            cv=2,
            refit=True,
        )
        search.fit(y, X_actual=X, forecasting_horizon=3)
        assert hasattr(search, "best_forecaster_")

    @pytest.mark.slow
    def test_interval_forecaster_with_interval_scorer(self, y_X_factory, default_sampler):
        """Test that interval forecaster works with interval scorer and coverage_rates."""
        from yohou.interval import IntervalReductionForecaster
        from yohou.metrics import IntervalScore

        y, X = y_X_factory(length=100, n_targets=1, n_features=2)
        search = OptunaSearchCV(
            forecaster=IntervalReductionForecaster(),
            param_distributions={
                "estimator__estimator__alpha": FloatDistribution(0.0, 1.0),
            },
            scoring=IntervalScore(coverage_rates=[0.1, 0.5, 0.9]),
            sampler=default_sampler,
            n_trials=2,
            cv=2,
            refit=True,
        )
        search.fit(y, X_actual=X, forecasting_horizon=3)
        assert hasattr(search, "best_forecaster_")

    def test_point_forecaster_with_interval_scorer_raises(self, y_X_factory, default_sampler):
        """Test that using an interval scorer with a point forecaster raises ValueError."""
        from yohou.metrics import IntervalScore

        y, X = y_X_factory(length=100, n_targets=1, n_features=2)
        search = OptunaSearchCV(
            forecaster=PointReductionForecaster(estimator=Ridge()),
            param_distributions={
                "estimator__alpha": FloatDistribution(0.01, 10.0),
            },
            scoring=IntervalScore(),
            sampler=default_sampler,
            n_trials=2,
            cv=2,
        )
        with pytest.raises(ValueError, match="interval"):
            search.fit(y, X_actual=X, forecasting_horizon=3)


class TestClassProbaPrediction:
    """Test class probability forecasting support."""

    def test_class_proba_forecaster_fit_and_predict(
        self, class_proba_forecaster, y_class_proba_factory, default_sampler
    ):
        """Test that class proba forecaster can be fitted and make predictions."""
        y = y_class_proba_factory(length=100)
        search = OptunaSearchCV(
            forecaster=class_proba_forecaster,
            param_distributions={
                "estimator__tol": FloatDistribution(1e-6, 1e-3, log=True),
            },
            scoring=self._brier_score(),
            sampler=default_sampler,
            n_trials=2,
            cv=2,
            refit=True,
        )
        search.fit(y, forecasting_horizon=3)
        assert hasattr(search, "best_forecaster_")
        assert hasattr(search, "best_params_")
        assert hasattr(search, "best_score_")

    def test_class_proba_predict_class_proba_after_fit(
        self, class_proba_forecaster, y_class_proba_factory, default_sampler
    ):
        """Test predict_class_proba works after fit."""
        y = y_class_proba_factory(length=100)
        search = OptunaSearchCV(
            forecaster=class_proba_forecaster,
            param_distributions={
                "estimator__tol": FloatDistribution(1e-6, 1e-3, log=True),
            },
            scoring=self._brier_score(),
            sampler=default_sampler,
            n_trials=2,
            cv=2,
            refit=True,
        )
        search.fit(y, forecasting_horizon=3)
        y_pred = search.predict_class_proba(forecasting_horizon=3)
        assert y_pred is not None
        assert len(y_pred) > 0

    def test_class_proba_cv_results_structure(self, class_proba_forecaster, y_class_proba_factory, default_sampler):
        """Test cv_results_ has expected keys for class proba search."""
        y = y_class_proba_factory(length=100)
        search = OptunaSearchCV(
            forecaster=class_proba_forecaster,
            param_distributions={
                "estimator__tol": FloatDistribution(1e-6, 1e-3, log=True),
            },
            scoring=self._brier_score(),
            sampler=default_sampler,
            n_trials=3,
            cv=2,
            refit=True,
        )
        search.fit(y, forecasting_horizon=3)

        cv = search.cv_results_
        assert "params" in cv
        assert "mean_test_score" in cv
        assert "rank_test_score" in cv
        assert len(cv["params"]) == 3

    def test_class_proba_multimetric(self, class_proba_forecaster, y_class_proba_factory, default_sampler):
        """Test multi-metric scoring with class proba scorers."""
        from yohou.metrics.class_proba import BrierScore
        from yohou.metrics.classification import Accuracy

        y = y_class_proba_factory(length=100)
        scoring = {
            "brier": BrierScore(),
            "accuracy": Accuracy(),
        }
        search = OptunaSearchCV(
            forecaster=class_proba_forecaster,
            param_distributions={
                "estimator__tol": FloatDistribution(1e-6, 1e-3, log=True),
            },
            scoring=scoring,
            sampler=default_sampler,
            n_trials=2,
            cv=2,
            refit="brier",
        )
        search.fit(y, forecasting_horizon=3)

        assert search.multimetric_
        assert "mean_test_brier" in search.cv_results_
        assert "mean_test_accuracy" in search.cv_results_
        assert "rank_test_brier" in search.cv_results_
        assert "rank_test_accuracy" in search.cv_results_

    def test_class_proba_with_train_score(self, class_proba_forecaster, y_class_proba_factory, default_sampler):
        """Test return_train_score with class proba forecaster."""
        y = y_class_proba_factory(length=100)
        search = OptunaSearchCV(
            forecaster=class_proba_forecaster,
            param_distributions={
                "estimator__tol": FloatDistribution(1e-6, 1e-3, log=True),
            },
            scoring=self._brier_score(),
            sampler=default_sampler,
            n_trials=2,
            cv=2,
            refit=True,
            return_train_score=True,
        )
        search.fit(y, forecasting_horizon=3)

        cv = search.cv_results_
        assert "mean_train_score" in cv
        assert "split0_train_score" in cv

    def test_point_forecaster_with_class_proba_scorer_raises(self, y_X_factory, default_sampler):
        """Test that using a class proba scorer with a point forecaster raises ValueError."""
        y, X = y_X_factory(length=100, n_targets=1, n_features=2)
        search = OptunaSearchCV(
            forecaster=PointReductionForecaster(estimator=Ridge()),
            param_distributions={
                "estimator__alpha": FloatDistribution(0.01, 10.0),
            },
            scoring=self._brier_score(),
            sampler=default_sampler,
            n_trials=2,
            cv=2,
        )
        with pytest.raises(ValueError, match="class"):
            search.fit(y, X_actual=X, forecasting_horizon=3)

    def test_class_proba_forecaster_with_point_scorer_raises(
        self, class_proba_forecaster, y_class_proba_factory, default_sampler
    ):
        """Test that using a point scorer with a class proba forecaster raises ValueError."""
        y = y_class_proba_factory(length=100)
        search = OptunaSearchCV(
            forecaster=class_proba_forecaster,
            param_distributions={
                "estimator__C": FloatDistribution(0.01, 10.0),
            },
            scoring=MeanAbsoluteError(),
            sampler=default_sampler,
            n_trials=2,
            cv=2,
        )
        with pytest.raises(ValueError, match="point"):
            search.fit(y, forecasting_horizon=3)

    def test_class_proba_refit_false(self, class_proba_forecaster, y_class_proba_factory, default_sampler):
        """Test refit=False with class proba forecaster."""
        y = y_class_proba_factory(length=100)
        search = OptunaSearchCV(
            forecaster=class_proba_forecaster,
            param_distributions={
                "estimator__tol": FloatDistribution(1e-6, 1e-3, log=True),
            },
            scoring=self._brier_score(),
            sampler=default_sampler,
            n_trials=2,
            cv=2,
            refit=False,
        )
        search.fit(y, forecasting_horizon=3)
        assert not hasattr(search, "best_forecaster_")

    def test_class_proba_best_params_applied(self, class_proba_forecaster, y_class_proba_factory, default_sampler):
        """Test that best params are correctly applied to the refitted forecaster."""
        y = y_class_proba_factory(length=100)
        search = OptunaSearchCV(
            forecaster=class_proba_forecaster,
            param_distributions={
                "estimator__tol": FloatDistribution(1e-6, 1e-3, log=True),
            },
            scoring=self._brier_score(),
            sampler=default_sampler,
            n_trials=3,
            cv=2,
            refit=True,
        )
        search.fit(y, forecasting_horizon=3)

        best_tol = search.best_params_["estimator__tol"]
        assert search.best_forecaster_.get_params()["estimator__tol"] == best_tol

    def test_class_proba_no_predict_interval(self, class_proba_forecaster, y_class_proba_factory, default_sampler):
        """Test that class proba forecaster does not expose predict_interval."""
        y = y_class_proba_factory(length=100)
        search = OptunaSearchCV(
            forecaster=class_proba_forecaster,
            param_distributions={
                "estimator__tol": FloatDistribution(1e-6, 1e-3, log=True),
            },
            scoring=self._brier_score(),
            sampler=default_sampler,
            n_trials=2,
            cv=2,
            refit=True,
        )
        search.fit(y, forecasting_horizon=3)

        with pytest.raises(AttributeError):
            search.predict_interval(forecasting_horizon=3)

    @staticmethod
    def _brier_score():
        from yohou.metrics.class_proba import BrierScore

        return BrierScore()


class _RewindFailingForecaster(PointReductionForecaster):
    """Fits and scores normally, then fails at rewind.

    Train scoring is the only consumer of rewind, and it runs after the
    fold's test score and timings are recorded, so this is the forecaster
    that exercises a failure landing on a partially recorded fold.
    """

    def rewind(self, *args, **kwargs):
        raise ValueError("intentional error in rewind")


class TestFoldFailureDiagnostics:
    """A failed fold records why, the mark is explicit, and the search reports what it produced."""

    def _failing_search(self, forecaster, sampler, *, n_trials=2, fail_on="fit", **kwargs):
        return OptunaSearchCV(
            forecaster=forecaster,
            param_distributions={"fail_on": CategoricalDistribution([fail_on])},
            scoring=MeanAbsoluteError(),
            sampler=sampler,
            n_trials=n_trials,
            cv=2,
            error_score=np.nan,
            refit=False,
            **kwargs,
        )

    def test_absorbed_fold_failure_records_reason_on_trial(self, y_X_factory, default_sampler, failing_forecaster):
        y, X = y_X_factory(length=100, n_targets=1, n_features=2)
        search = self._failing_search(failing_forecaster, default_sampler)
        search.fit(y, X_actual=X, forecasting_horizon=3)

        for trial in search.trials_:
            assert trial.user_attrs["exception_type"] == "ValueError"
            assert "intentional error in fit" in trial.user_attrs["exception"]
            assert trial.user_attrs["failed_splits"] == [0, 1]

    def test_absorbed_fold_failure_warns_with_trial_and_splits(
        self, y_X_factory, default_sampler, failing_forecaster, caplog
    ):
        y, X = y_X_factory(length=100, n_targets=1, n_features=2)
        search = self._failing_search(failing_forecaster, default_sampler)
        with caplog.at_level(logging.WARNING, logger="yohou_optuna.objective"):
            search.fit(y, X_actual=X, forecasting_horizon=3)

        lines = [r.getMessage() for r in caplog.records if "fold(s) failed" in r.getMessage()]
        assert len(lines) == len(search.trials_)
        for trial in search.trials_:
            line = next(m for m in lines if m.startswith(f"Trial {trial.number}:"))
            assert "[0, 1]" in line
            assert "ValueError" in line

    def test_universal_failure_stays_bounded(self, y_X_factory, default_sampler, failing_forecaster, caplog):
        """Sixteen trials by four folds must not mean sixty-four lines: one per trial, one summary."""
        y, X = y_X_factory(length=100, n_targets=1, n_features=2)
        search = self._failing_search(failing_forecaster, default_sampler, n_trials=3)
        with caplog.at_level(logging.WARNING):
            search.fit(y, X_actual=X, forecasting_horizon=3)

        per_trial = [r for r in caplog.records if "fold(s) failed" in r.getMessage()]
        summaries = [r for r in caplog.records if "had at least one failed fold" in r.getMessage()]
        assert len(per_trial) == 3
        assert len(summaries) == 1

    def test_partial_failure_marks_only_the_failed_folds(
        self, y_X_factory, default_sampler, threshold_failing_forecaster
    ):
        from yohou.model_selection.split import check_cv

        y, _ = y_X_factory(length=100, n_targets=1, n_features=0)
        cv = check_cv(2, 3)
        splits = list(cv.split(y, None))
        longest = max(len(train) for train, _ in splits)
        expected_failed = [i for i, (train, _) in enumerate(splits) if len(train) < longest]
        assert expected_failed, "the threshold must fail at least one fold for this test to mean anything"

        search = OptunaSearchCV(
            forecaster=threshold_failing_forecaster,
            param_distributions={"min_length": CategoricalDistribution([longest])},
            scoring=MeanAbsoluteError(),
            sampler=default_sampler,
            n_trials=2,
            cv=2,
            error_score=np.nan,
            refit=False,
        )
        search.fit(y, forecasting_horizon=3)

        for trial in search.trials_:
            assert trial.user_attrs["failed_splits"] == expected_failed
            assert trial.user_attrs["exception_type"] == "ValueError"

    def test_clean_trial_carries_no_mark(self, optuna_search_cv, y_X_factory):
        y, X = y_X_factory(length=100, n_targets=1, n_features=2)
        optuna_search_cv.fit(y, X_actual=X, forecasting_horizon=3)

        for trial in optuna_search_cv.trials_:
            assert "failed_splits" not in trial.user_attrs
            assert "exception" not in trial.user_attrs

    def test_scored_count_is_zero_for_an_all_failed_search(
        self, y_X_factory, default_sampler, failing_forecaster, caplog
    ):
        y, X = y_X_factory(length=100, n_targets=1, n_features=2)
        search = self._failing_search(failing_forecaster, default_sampler)
        with caplog.at_level(logging.WARNING, logger="yohou_optuna.search"):
            search.fit(y, X_actual=X, forecasting_horizon=3)

        assert search.n_completed_ == 2
        assert search.n_scored_ == 0
        assert any("no usable score" in r.getMessage() for r in caplog.records)

    def test_scored_count_equals_completed_for_a_clean_search(self, optuna_search_cv, y_X_factory):
        y, X = y_X_factory(length=100, n_targets=1, n_features=2)
        optuna_search_cv.fit(y, X_actual=X, forecasting_horizon=3)

        assert optuna_search_cv.n_completed_ == len(optuna_search_cv.trials_)
        assert optuna_search_cv.n_scored_ == optuna_search_cv.n_completed_

    def test_scored_count_matches_the_finite_objectives(
        self, y_X_factory, default_sampler, threshold_failing_forecaster
    ):
        """Pinned to the trials' actual values, not to a literal, so the count stays
        correct whichever aggregation rule turns a fold failure into a trial score."""
        from yohou.model_selection.split import check_cv

        y, _ = y_X_factory(length=100, n_targets=1, n_features=0)
        cv = check_cv(2, 3)
        longest = max(len(train) for train, _ in cv.split(y, None))
        search = OptunaSearchCV(
            forecaster=threshold_failing_forecaster,
            param_distributions={"min_length": CategoricalDistribution([longest])},
            scoring=MeanAbsoluteError(),
            sampler=default_sampler,
            n_trials=2,
            cv=2,
            error_score=np.nan,
            refit=False,
        )
        search.fit(y, forecasting_horizon=3)

        finite = sum(
            1
            for t in search.trials_
            if t.state == optuna.trial.TrialState.COMPLETE and t.value is not None and np.isfinite(t.value)
        )
        assert search.n_scored_ == finite

    def test_error_score_raise_still_propagates(self, y_X_factory, default_sampler, failing_forecaster):
        y, X = y_X_factory(length=100, n_targets=1, n_features=2)
        search = OptunaSearchCV(
            forecaster=failing_forecaster,
            param_distributions={"fail_on": CategoricalDistribution(["fit"])},
            scoring=MeanAbsoluteError(),
            sampler=default_sampler,
            n_trials=2,
            cv=2,
            error_score="raise",
            refit=False,
        )
        with pytest.raises(ValueError, match="intentional error in fit"):
            search.fit(y, X_actual=X, forecasting_horizon=3)

    def test_prediction_failure_with_multimetric_scoring(self, y_X_factory, default_sampler, failing_forecaster):
        """A fold that fit and then failed in predict contributes error_score to every metric."""
        y, X = y_X_factory(length=100, n_targets=1, n_features=2)
        search = OptunaSearchCV(
            forecaster=failing_forecaster,
            param_distributions={"fail_on": CategoricalDistribution(["predict"])},
            scoring={"mae": MeanAbsoluteError(), "rmse": RootMeanSquaredError()},
            sampler=default_sampler,
            n_trials=1,
            cv=2,
            error_score=-1.0,
            refit=False,
        )
        search.fit(y, X_actual=X, forecasting_horizon=3)

        trial = search.trials_[0]
        assert trial.user_attrs["failed_splits"] == [0, 1]
        # FailingForecaster has no observe_predict, so the fold's prediction step raises.
        assert trial.user_attrs["exception_type"] == "AttributeError"
        for metric in ("mae", "rmse"):
            for i in range(2):
                assert search.cv_results_[f"split{i}_test_{metric}"][0] == -1.0

    def test_one_timing_entry_per_fold_when_scoring_fails(
        self, y_X_factory, default_sampler, failing_forecaster, monkeypatch
    ):
        """A fold that fit and then failed in predict must not record its fit time twice:
        the doubled zero halved mean_fit_time and made a scoring failure look like a fit one."""
        from yohou_optuna.objective import _Objective

        captured = {}
        original = _Objective._store_timing_summary

        def spy(self, trial, fit_times, score_times):
            captured["fit_times"] = list(fit_times)
            captured["score_times"] = list(score_times)
            return original(self, trial, fit_times, score_times)

        monkeypatch.setattr(_Objective, "_store_timing_summary", spy)

        y, X = y_X_factory(length=100, n_targets=1, n_features=2)
        search = self._failing_search(failing_forecaster, default_sampler, n_trials=1, fail_on="predict")
        search.fit(y, X_actual=X, forecasting_horizon=3)

        assert len(captured["fit_times"]) == 2
        assert captured["score_times"] == [0.0, 0.0]

    def test_failure_after_the_fold_scored_keeps_one_entry_per_fold(self, y_X_factory, default_sampler, monkeypatch):
        """A train-scoring failure lands after the fold's test score and timings were
        recorded; it must not append a second test score or a second timing entry."""
        from yohou_optuna.objective import _Objective

        captured = {}
        original_scores = _Objective._store_mean_scores
        original_timing = _Objective._store_timing_summary

        def spy_scores(self, trial, all_test_scores, all_train_scores):
            captured["test"] = list(all_test_scores)
            captured["train"] = list(all_train_scores)
            return original_scores(self, trial, all_test_scores, all_train_scores)

        def spy_timing(self, trial, fit_times, score_times):
            captured["fit_times"] = list(fit_times)
            captured["score_times"] = list(score_times)
            return original_timing(self, trial, fit_times, score_times)

        monkeypatch.setattr(_Objective, "_store_mean_scores", spy_scores)
        monkeypatch.setattr(_Objective, "_store_timing_summary", spy_timing)

        y, X = y_X_factory(length=100, n_targets=1, n_features=2)
        search = OptunaSearchCV(
            forecaster=_RewindFailingForecaster(estimator=Ridge()),
            param_distributions={"estimator__alpha": FloatDistribution(0.01, 10.0, log=True)},
            scoring=MeanAbsoluteError(),
            sampler=default_sampler,
            n_trials=1,
            cv=2,
            error_score=np.nan,
            return_train_score=True,
            refit=False,
        )
        search.fit(y, X_actual=X, forecasting_horizon=3)

        trial = search.trials_[0]
        assert trial.user_attrs["failed_splits"] == [0, 1]
        assert trial.user_attrs["exception_type"] == "ValueError"
        assert len(captured["test"]) == 2
        assert len(captured["train"]) == 2
        assert len(captured["fit_times"]) == 2
        assert len(captured["score_times"]) == 2
        # The fold's real test score survives; only the train side carries the error value.
        assert np.isfinite(captured["test"][0])
        assert np.isnan(captured["train"][0])


class TestFullFoldAggregation:
    """A trial's aggregate covers every fold; a failed fold contributes, never disappears."""

    @staticmethod
    def _longest_train(y):
        from yohou.model_selection.split import check_cv

        cv = check_cv(2, 3)
        return max(len(train) for train, _ in cv.split(y, None))

    def _partial_search(self, forecaster, sampler, longest, **kwargs):
        return OptunaSearchCV(
            forecaster=forecaster,
            param_distributions={"min_length": CategoricalDistribution([longest])},
            scoring=MeanAbsoluteError(),
            sampler=sampler,
            n_trials=1,
            cv=2,
            refit=False,
            **kwargs,
        )

    def test_a_partially_failed_trial_sinks_rather_than_scoring_its_survivors(
        self, y_X_factory, default_sampler, threshold_failing_forecaster
    ):
        """The folds are shared across trials, so a trial scored only on the folds it
        survived was scored on the easy end of a shared exam."""
        y, _ = y_X_factory(length=100, n_targets=1, n_features=0)
        search = self._partial_search(
            threshold_failing_forecaster, default_sampler, self._longest_train(y), error_score=np.nan
        )
        search.fit(y, forecasting_horizon=3)

        trial = search.trials_[0]
        assert np.isnan(trial.user_attrs["mean_test_score"])
        assert trial.value == float("-inf")
        assert trial.state == optuna.trial.TrialState.COMPLETE
        # The per-split evidence stays auditable: the failed fold carries the error
        # value, the surviving fold its real score.
        assert np.isnan(trial.user_attrs["split0_test_score"])
        assert np.isfinite(trial.user_attrs["split1_test_score"])

    def test_a_fully_evaluated_trial_keeps_the_plain_mean(self, optuna_search_cv, y_X_factory):
        y, X = y_X_factory(length=100, n_targets=1, n_features=2)
        optuna_search_cv.fit(y, X_actual=X, forecasting_horizon=3)

        for trial in optuna_search_cv.trials_:
            splits = [trial.user_attrs["split0_test_score"], trial.user_attrs["split1_test_score"]]
            assert trial.user_attrs["mean_test_score"] == pytest.approx(np.mean(splits))

    def test_a_numeric_error_score_participates_at_face_value(
        self, y_X_factory, default_sampler, threshold_failing_forecaster
    ):
        """A user who declared a penalty keeps partially failing trials in the
        ranking at the declared penalty, matching sklearn."""
        y, _ = y_X_factory(length=100, n_targets=1, n_features=0)
        search = self._partial_search(
            threshold_failing_forecaster, default_sampler, self._longest_train(y), error_score=-10.0
        )
        search.fit(y, forecasting_horizon=3)

        trial = search.trials_[0]
        assert trial.user_attrs["split0_test_score"] == -10.0
        expected = np.mean([-10.0, trial.user_attrs["split1_test_score"]])
        assert trial.user_attrs["mean_test_score"] == pytest.approx(expected)
        assert trial.value == pytest.approx(expected)

    def test_a_failed_fold_sinks_the_train_aggregate_too(
        self, y_X_factory, default_sampler, threshold_failing_forecaster
    ):
        y, _ = y_X_factory(length=100, n_targets=1, n_features=0)
        search = self._partial_search(
            threshold_failing_forecaster,
            default_sampler,
            self._longest_train(y),
            error_score=np.nan,
            return_train_score=True,
        )
        search.fit(y, forecasting_horizon=3)

        trial = search.trials_[0]
        assert np.isnan(trial.user_attrs["mean_test_score"])
        assert np.isnan(trial.user_attrs["mean_train_score"])
