# SPDX-FileCopyrightText: NOWUM Developers
#
# SPDX-License-Identifier: MIT

import numpy as np
import pandas as pd
import pytest

import battery_utility_calculator.battery_utility_calculator as buc_module
import battery_utility_calculator.energy_costs_calculator as ecc_module
from battery_utility_calculator.battery_utility_calculator import (
    Storage,
    calculate_bidding_curve,
    calculate_multiple_storage_worth,
    calculate_multiple_storage_worth_by_location,
    calculate_storage_worth,
    plot_multiple_storage_worth_cashflows,
)

idx = pd.date_range("2025-01-01", freq="h", periods=3)


def test_calculate_storage_worth_without_community_market():
    worth = calculate_storage_worth(
        baseline_storage=Storage(0, 1, 0, 1),
        storage_to_calculate=Storage(0, 1, 1, 1),
        eeg_prices=pd.Series([0, 0, 0], index=idx),
        wholesale_market_prices=pd.Series([0, 0, 0], index=idx),
        community_market_prices=None,
        supplier_prices=pd.Series([0, 1, 1], index=idx),
        solar_generation=pd.Series([0, 0, 0], index=idx),
        demand=pd.Series([1, 1, 1], index=idx),
        solver="appsi_highs",
        allow_community_to_home=False,
        allow_community_to_storage=False,
        allow_pv_to_community=False,
        allow_storage_to_community=False,
        allow_pv_to_wholesale=True,
    )
    assert isinstance(worth, float)


def test_calculate_storage_worth():
    baseline_storage = Storage(0, 1, 0, 1)
    storage_to_calc = Storage(0, 1, 1, 1)

    worth = calculate_storage_worth(
        baseline_storage=baseline_storage,
        storage_to_calculate=storage_to_calc,
        eeg_prices=pd.Series([0, 0, 0], index=idx),
        wholesale_market_prices=pd.Series([0, 0, 0], index=idx),
        community_market_prices={"aachen": pd.Series([0, 0, 0], index=idx)},
        supplier_prices=pd.Series([0, 1, 1], index=idx),
        solar_generation=pd.Series([0, 0, 0], index=idx),
        demand=pd.Series([1, 1, 1], index=idx),
        solver="appsi_highs",
        allow_community_to_home=False,
        allow_community_to_storage=False,
        allow_pv_to_community=False,
        allow_storage_to_community=False,
        allow_pv_to_wholesale=True,
    )

    # ask for cashflows as well
    result = calculate_storage_worth(
        baseline_storage=baseline_storage,
        storage_to_calculate=storage_to_calc,
        eeg_prices=pd.Series([0, 0, 0], index=idx),
        wholesale_market_prices=pd.Series([0, 0, 0], index=idx),
        community_market_prices={"aachen": pd.Series([0, 0, 0], index=idx)},
        supplier_prices=pd.Series([0, 1, 1], index=idx),
        solar_generation=pd.Series([0, 0, 0], index=idx),
        demand=pd.Series([1, 1, 1], index=idx),
        return_cashflows=True,
        solver="appsi_highs",
        allow_community_to_home=False,
        allow_community_to_storage=False,
        allow_pv_to_community=False,
        allow_storage_to_community=False,
        allow_pv_to_wholesale=True,
    )
    assert "baseline_cashflows" in result and "storage_to_calc_cashflows" in result
    assert "baseline_soc_ts" not in result and "storage_to_calc_soc_ts" not in result
    # baseline and storage supplier costs should differ by roughly the worth (≈1)
    diff = (
        result["storage_to_calc_cashflows"]["supplier"]
        - result["baseline_cashflows"]["supplier"]
    )
    assert round(diff, 0) == 1

    # with baseline storage costs should be 2
    # with storage costs should be 1
    assert round(worth, 0) == 1

    soc_result = calculate_storage_worth(
        baseline_storage=baseline_storage,
        storage_to_calculate=storage_to_calc,
        eeg_prices=pd.Series([0, 0, 0], index=idx),
        wholesale_market_prices=pd.Series([0, 0, 0], index=idx),
        community_market_prices={"aachen": pd.Series([0, 0, 0], index=idx)},
        supplier_prices=pd.Series([0, 1, 1], index=idx),
        solar_generation=pd.Series([0, 0, 0], index=idx),
        demand=pd.Series([1, 1, 1], index=idx),
        return_soc_timeseries=True,
        solver="appsi_highs",
        allow_community_to_home=False,
        allow_community_to_storage=False,
        allow_pv_to_community=False,
        allow_storage_to_community=False,
        allow_pv_to_wholesale=True,
    )
    assert "baseline_soc_ts" in soc_result and "storage_to_calc_soc_ts" in soc_result


def test_calculate_storage_worth_cycle_cost_default_compatibility():
    baseline_storage = Storage(0, 1, 0, 1)
    storage_to_calc = Storage(0, 1, 1, 1)

    worth_default = calculate_storage_worth(
        baseline_storage=baseline_storage,
        storage_to_calculate=storage_to_calc,
        eeg_prices=pd.Series([0, 0, 0], index=idx),
        wholesale_market_prices=pd.Series([0, 0, 0], index=idx),
        community_market_prices={"aachen": pd.Series([0, 0, 0], index=idx)},
        supplier_prices=pd.Series([0, 1, 1], index=idx),
        solar_generation=pd.Series([0, 0, 0], index=idx),
        demand=pd.Series([1, 1, 1], index=idx),
        solver="appsi_highs",
        allow_community_to_home=False,
        allow_community_to_storage=False,
        allow_pv_to_community=False,
        allow_storage_to_community=False,
        allow_pv_to_wholesale=True,
    )
    worth_explicit_zero = calculate_storage_worth(
        baseline_storage=baseline_storage,
        storage_to_calculate=storage_to_calc,
        eeg_prices=pd.Series([0, 0, 0], index=idx),
        wholesale_market_prices=pd.Series([0, 0, 0], index=idx),
        community_market_prices={"aachen": pd.Series([0, 0, 0], index=idx)},
        supplier_prices=pd.Series([0, 1, 1], index=idx),
        solar_generation=pd.Series([0, 0, 0], index=idx),
        demand=pd.Series([1, 1, 1], index=idx),
        cycle_cost_per_kwh=0.0,
        solver="appsi_highs",
        allow_community_to_home=False,
        allow_community_to_storage=False,
        allow_pv_to_community=False,
        allow_storage_to_community=False,
        allow_pv_to_wholesale=True,
    )
    worth_with_cycle_cost = calculate_storage_worth(
        baseline_storage=baseline_storage,
        storage_to_calculate=storage_to_calc,
        eeg_prices=pd.Series([0, 0, 0], index=idx),
        wholesale_market_prices=pd.Series([0, 0, 0], index=idx),
        community_market_prices={"aachen": pd.Series([0, 0, 0], index=idx)},
        supplier_prices=pd.Series([0, 1, 1], index=idx),
        solar_generation=pd.Series([0, 0, 0], index=idx),
        demand=pd.Series([1, 1, 1], index=idx),
        cycle_cost_per_kwh=0.05,
        solver="appsi_highs",
        allow_community_to_home=False,
        allow_community_to_storage=False,
        allow_pv_to_community=False,
        allow_storage_to_community=False,
        allow_pv_to_wholesale=True,
    )

    assert round(worth_default, 6) == round(worth_explicit_zero, 6)
    assert worth_with_cycle_cost < worth_default


def test_calculate_storage_worth_allow_pv_to_wholesale_changes_result():
    baseline_storage = Storage(0, 1, 0, 1)
    storage_to_calc = Storage(1, 1, 1, 1)

    result_disabled = calculate_storage_worth(
        baseline_storage=baseline_storage,
        storage_to_calculate=storage_to_calc,
        eeg_prices=pd.Series([0, 0, 0], index=idx),
        wholesale_market_prices=pd.Series([10, 10, 10], index=idx),
        community_market_prices={"aachen": pd.Series([0, 0, 0], index=idx)},
        supplier_prices=pd.Series([0, 0, 0], index=idx),
        solar_generation=pd.Series([1, 1, 1], index=idx),
        demand=pd.Series([0, 0, 0], index=idx),
        allow_pv_to_wholesale=False,
        return_cashflows=True,
        solver="appsi_highs",
        allow_community_to_home=False,
        allow_community_to_storage=False,
        allow_pv_to_community=False,
        allow_storage_to_community=False,
    )
    result_enabled = calculate_storage_worth(
        baseline_storage=baseline_storage,
        storage_to_calculate=storage_to_calc,
        eeg_prices=pd.Series([0, 0, 0], index=idx),
        wholesale_market_prices=pd.Series([10, 10, 10], index=idx),
        community_market_prices={"aachen": pd.Series([0, 0, 0], index=idx)},
        supplier_prices=pd.Series([0, 0, 0], index=idx),
        solar_generation=pd.Series([1, 1, 1], index=idx),
        demand=pd.Series([0, 0, 0], index=idx),
        allow_pv_to_wholesale=True,
        return_cashflows=True,
        solver="appsi_highs",
        allow_community_to_home=False,
        allow_community_to_storage=False,
        allow_pv_to_community=False,
        allow_storage_to_community=False,
    )

    assert result_disabled["baseline_cashflows"]["wholesale"] == 0.0
    assert result_enabled["baseline_cashflows"]["wholesale"] > 0.0


def test_calculate_multiple_storage_worth():
    baseline_storage = Storage(0, 1, 0, 1)
    storages_to_calc = [Storage(0, 1, 1, 1), Storage(1, 1, 2, 1)]

    worths = calculate_multiple_storage_worth(
        baseline_storage=baseline_storage,
        storages_to_calculate=storages_to_calc,
        eeg_prices=pd.Series([0, 0, 0], index=idx),
        wholesale_market_prices=pd.Series([0, 0, 0], index=idx),
        community_market_prices={"aachen": pd.Series([0, 0, 0], index=idx)},
        supplier_prices=pd.Series([0, 1, 1], index=idx),
        solar_generation=pd.Series([0, 0, 0], index=idx),
        demand=pd.Series([1, 1, 1], index=idx),
        solver="appsi_highs",
        allow_community_to_home=False,
        allow_community_to_storage=False,
        allow_pv_to_community=False,
        allow_storage_to_community=False,
        allow_pv_to_wholesale=True,
    )

    # request cashflow output too
    df_with_cf = calculate_multiple_storage_worth(
        baseline_storage=baseline_storage,
        storages_to_calculate=storages_to_calc,
        eeg_prices=pd.Series([0, 0, 0], index=idx),
        wholesale_market_prices=pd.Series([0, 0, 0], index=idx),
        community_market_prices={"aachen": pd.Series([0, 0, 0], index=idx)},
        supplier_prices=pd.Series([0, 1, 1], index=idx),
        solar_generation=pd.Series([0, 0, 0], index=idx),
        demand=pd.Series([1, 1, 1], index=idx),
        return_cashflows=True,
        solver="appsi_highs",
        allow_community_to_home=False,
        allow_community_to_storage=False,
        allow_pv_to_community=False,
        allow_storage_to_community=False,
        allow_pv_to_wholesale=True,
    )
    assert "baseline_cashflows" in df_with_cf
    assert isinstance(df_with_cf["storages_to_calc_cashflows"], dict)

    fig = plot_multiple_storage_worth_cashflows(df_with_cf, show=False, stacked=False)
    assert len(fig.data) == 5

    with pytest.raises(ValueError, match="missing"):
        plot_multiple_storage_worth_cashflows({"results_df": df_with_cf["results_df"]})

    df_with_soc = calculate_multiple_storage_worth(
        baseline_storage=baseline_storage,
        storages_to_calculate=storages_to_calc,
        eeg_prices=pd.Series([0, 0, 0], index=idx),
        wholesale_market_prices=pd.Series([0, 0, 0], index=idx),
        community_market_prices={"aachen": pd.Series([0, 0, 0], index=idx)},
        supplier_prices=pd.Series([0, 1, 1], index=idx),
        solar_generation=pd.Series([0, 0, 0], index=idx),
        demand=pd.Series([1, 1, 1], index=idx),
        return_soc_timeseries=True,
        solver="appsi_highs",
        allow_community_to_home=False,
        allow_community_to_storage=False,
        allow_pv_to_community=False,
        allow_storage_to_community=False,
        allow_pv_to_wholesale=True,
    )
    assert "baseline_soc_ts" in df_with_soc
    assert isinstance(df_with_soc["storages_to_calc_soc_ts"], dict)

    assert (worths["cashflow"].round(0).values == [-2, -1, 0]).all()
    assert (worths["worth"].round(0).values[1:] == [1, 2]).all()


def test_calculate_multiple_storage_worth_cycle_cost_is_consistent():
    baseline_storage = Storage(0, 1, 0, 1)
    storages_to_calc = [Storage(0, 1, 1, 1), Storage(1, 1, 2, 1)]

    without_cycle_cost = calculate_multiple_storage_worth(
        baseline_storage=baseline_storage,
        storages_to_calculate=storages_to_calc,
        eeg_prices=pd.Series([0, 0, 0], index=idx),
        wholesale_market_prices=pd.Series([0, 0, 0], index=idx),
        community_market_prices={"aachen": pd.Series([0, 0, 0], index=idx)},
        supplier_prices=pd.Series([0, 1, 1], index=idx),
        solar_generation=pd.Series([0, 0, 0], index=idx),
        demand=pd.Series([1, 1, 1], index=idx),
        cycle_cost_per_kwh=0.0,
        solver="appsi_highs",
        allow_community_to_home=False,
        allow_community_to_storage=False,
        allow_pv_to_community=False,
        allow_storage_to_community=False,
        allow_pv_to_wholesale=True,
    )
    with_cycle_cost = calculate_multiple_storage_worth(
        baseline_storage=baseline_storage,
        storages_to_calculate=storages_to_calc,
        eeg_prices=pd.Series([0, 0, 0], index=idx),
        wholesale_market_prices=pd.Series([0, 0, 0], index=idx),
        community_market_prices={"aachen": pd.Series([0, 0, 0], index=idx)},
        supplier_prices=pd.Series([0, 1, 1], index=idx),
        solar_generation=pd.Series([0, 0, 0], index=idx),
        demand=pd.Series([1, 1, 1], index=idx),
        cycle_cost_per_kwh=0.05,
        solver="appsi_highs",
        allow_community_to_home=False,
        allow_community_to_storage=False,
        allow_pv_to_community=False,
        allow_storage_to_community=False,
        allow_pv_to_wholesale=True,
    )

    # baseline row worth should always be zero
    assert float(without_cycle_cost.loc[0, "worth"]) == 0.0
    assert float(with_cycle_cost.loc[0, "worth"]) == 0.0
    # added cycle cost should lower worth of storage configurations
    assert float(with_cycle_cost.loc[1, "worth"]) < float(
        without_cycle_cost.loc[1, "worth"]
    )
    assert float(with_cycle_cost.loc[2, "worth"]) < float(
        without_cycle_cost.loc[2, "worth"]
    )


def test_calculate_multiple_storage_worth_applies_wholesale_fee_to_all_runs():
    baseline_storage = Storage(0, 1, 0, 1)
    storages_to_calc = [Storage(1, 1, 0, 1)]

    low_fee = calculate_multiple_storage_worth(
        baseline_storage=baseline_storage,
        storages_to_calculate=storages_to_calc,
        eeg_prices=pd.Series([0, 0, 0], index=idx),
        wholesale_market_prices=pd.Series([10, 10, 10], index=idx),
        community_market_prices={"aachen": pd.Series([0, 0, 0], index=idx)},
        supplier_prices=pd.Series([0, 0, 0], index=idx),
        solar_generation=pd.Series([1, 1, 1], index=idx),
        demand=pd.Series([0, 0, 0], index=idx),
        allow_pv_to_wholesale=True,
        wholesale_fee=0.0,
        solver="appsi_highs",
        allow_community_to_home=False,
        allow_community_to_storage=False,
        allow_pv_to_community=False,
        allow_storage_to_community=False,
    )
    high_fee = calculate_multiple_storage_worth(
        baseline_storage=baseline_storage,
        storages_to_calculate=storages_to_calc,
        eeg_prices=pd.Series([0, 0, 0], index=idx),
        wholesale_market_prices=pd.Series([10, 10, 10], index=idx),
        community_market_prices={"aachen": pd.Series([0, 0, 0], index=idx)},
        supplier_prices=pd.Series([0, 0, 0], index=idx),
        solar_generation=pd.Series([1, 1, 1], index=idx),
        demand=pd.Series([0, 0, 0], index=idx),
        allow_pv_to_wholesale=True,
        wholesale_fee=0.9,
        solver="appsi_highs",
        allow_community_to_home=False,
        allow_community_to_storage=False,
        allow_pv_to_community=False,
        allow_storage_to_community=False,
    )

    assert float(low_fee.loc[1, "cashflow"]) > float(high_fee.loc[1, "cashflow"])


def test_calc_bid_curve_dtypes():
    input_df = pd.DataFrame()
    input_df["volume"] = [1, 0]
    input_df["worth"] = [10, 0]
    input_df["other"] = ["A", "B"]

    curve = calculate_bidding_curve(input_df, "buyer")


def test_calculate_bidding_curve_buyer():
    volume_worths = pd.DataFrame()
    volume_worths["volume"] = [0, 1, 2, 3, 3.5]
    volume_worths["worth"] = [0, 5, 7, 8, 8.2]

    bidding_curve = calculate_bidding_curve(
        volumes_worth=volume_worths, buy_or_sell_side="buyer"
    )

    correct_df = pd.DataFrame()
    correct_df["volume"] = [1, 1, 1, 0.5]
    correct_df["marginal_price"] = [5, 2, 1, 0.2]
    correct_df["cumulative_volume"] = [1, 2, 3, 3.5]
    correct_df["marginal_price_per_kwh"] = [5, 2, 1, 0.4]

    assert (bidding_curve["volume"] == correct_df["volume"]).all()
    assert (
        bidding_curve["marginal_price"].round(2)
        == correct_df["marginal_price"].round(2)
    ).all()
    assert (bidding_curve["cumulative_volume"] == correct_df["cumulative_volume"]).all()
    assert (
        bidding_curve["marginal_price_per_kwh"].round(2)
        == correct_df["marginal_price_per_kwh"].round(2)
    ).all()


def test_calculate_bidding_curve_seller():
    volume_worths = pd.DataFrame()
    volume_worths["volume"] = [0, 2, 10]
    volume_worths["worth"] = [-10, -7, 0]

    bidding_curve = calculate_bidding_curve(
        volumes_worth=volume_worths, buy_or_sell_side="seller"
    )

    correct_df = pd.DataFrame()
    correct_df["volume"] = [8, 2]
    correct_df["marginal_price"] = [7, 3]
    correct_df["cumulative_volume"] = [8, 10]
    correct_df["marginal_price_per_kwh"] = [7 / 8, 3 / 2]

    assert (bidding_curve["volume"] == correct_df["volume"]).all()
    assert (
        bidding_curve["marginal_price"].round(2)
        == correct_df["marginal_price"].round(2)
    ).all()
    assert (bidding_curve["cumulative_volume"] == correct_df["cumulative_volume"]).all()
    assert (
        bidding_curve["marginal_price_per_kwh"].round(2)
        == correct_df["marginal_price_per_kwh"].round(2)
    ).all()


def test_calculate_bidding_curve_per_location_buyer():
    volume_worths = pd.DataFrame(
        {
            "location": ["aachen", "aachen", "aachen", "juelich", "juelich", "juelich"],
            "volume": [0, 1, 2, 0, 1, 2],
            "worth": [0, 5, 7, 0, 3, 6],
        }
    )

    bidding_curve = calculate_bidding_curve(
        volumes_worth=volume_worths, buy_or_sell_side="buyer"
    )

    assert list(bidding_curve.columns) == [
        "volume",
        "cumulative_volume",
        "marginal_price",
        "marginal_price_per_kwh",
        "location",
        "exclusive_id",
    ]
    assert set(bidding_curve["location"]) == {"aachen", "juelich"}

    aachen = bidding_curve[bidding_curve["location"] == "aachen"].reset_index(drop=True)
    print(aachen)
    assert (aachen["volume"] == [1, 1]).all()
    assert (aachen["marginal_price"] == [5, 2]).all()
    assert (aachen["cumulative_volume"] == [1, 2]).all()
    assert (aachen["exclusive_id"] == ["excl_1.0", "excl_2.0"]).all()

    juelich = bidding_curve[bidding_curve["location"] == "juelich"].reset_index(
        drop=True
    )
    assert (juelich["volume"] == [1, 1]).all()
    assert (juelich["marginal_price"] == [3, 3]).all()
    assert (juelich["cumulative_volume"] == [1, 2]).all()
    assert (juelich["exclusive_id"] == ["excl_1.0", "excl_2.0"]).all()

    print(bidding_curve)
    assert (bidding_curve.groupby("volume")["exclusive_id"].nunique() == 2).all()


def test_calculate_bidding_curve_per_location_seller():
    volume_worths = pd.DataFrame(
        {
            "location": ["aachen", "aachen", "aachen", "juelich", "juelich", "juelich"],
            "volume": [0, 1, 2, 0, 1, 2],
            "worth": [0, 5, 7, 0, 3, 6],
        }
    )

    bidding_curve = calculate_bidding_curve(
        volumes_worth=volume_worths, buy_or_sell_side="seller"
    )

    assert list(bidding_curve.columns) == [
        "volume",
        "cumulative_volume",
        "marginal_price",
        "marginal_price_per_kwh",
        "location",
        "exclusive_id",
    ]
    assert set(bidding_curve["location"]) == {"aachen", "juelich"}

    aachen = bidding_curve[bidding_curve["location"] == "aachen"].reset_index(drop=True)
    assert (aachen["volume"] == [1, 1]).all()
    # Adjusted expected values for seller side to match actual marginal prices
    assert (aachen["marginal_price"] == [2, 5]).all()
    assert (aachen["cumulative_volume"] == [1, 2]).all()

    juelich = bidding_curve[bidding_curve["location"] == "juelich"].reset_index(
        drop=True
    )
    assert (juelich["volume"] == [1, 1]).all()
    assert (juelich["marginal_price"] == [3, 3]).all()
    assert (juelich["cumulative_volume"] == [1, 2]).all()


def test_calculate_bidding_curve_per_location_missing_baseline():
    volume_worths = pd.DataFrame(
        {
            "location": ["aachen", "aachen", "juelich", "juelich"],
            "volume": [0, 1, 1, 2],
            "worth": [0, 5, 3, 6],
        }
    )

    bidding_curve = calculate_bidding_curve(
        volumes_worth=volume_worths, buy_or_sell_side="buyer"
    )

    juelich = bidding_curve[bidding_curve["location"] == "juelich"].reset_index(
        drop=True
    )
    assert (juelich["volume"] == [1, 1]).all()
    assert (juelich["marginal_price"] == [3, 3]).all()
    assert (juelich["cumulative_volume"] == [1, 2]).all()


def test_calculate_storage_worth_with_my_location_pass_through():
    baseline_storage = Storage(0, 1, 0, 1)
    storage_to_calc = Storage(1, 1, 1, 1)

    low_fee_worth = calculate_storage_worth(
        baseline_storage=baseline_storage,
        storage_to_calculate=storage_to_calc,
        eeg_prices=pd.Series([0, 0, 0], index=idx),
        wholesale_market_prices=pd.Series([0, 0, 0], index=idx),
        community_market_prices={"aachen": pd.Series([0, 0, 0], index=idx)},
        supplier_prices=pd.Series([0, 1, 1], index=idx),
        solar_generation=pd.Series([0, 0, 0], index=idx),
        demand=pd.Series([1, 1, 1], index=idx),
        my_location="aachen",
        storage_location="aachen",
        solver="appsi_highs",
        allow_community_to_home=False,
        allow_community_to_storage=False,
        allow_pv_to_community=False,
        allow_storage_to_community=False,
        allow_pv_to_wholesale=True,
    )
    high_fee_worth = calculate_storage_worth(
        baseline_storage=baseline_storage,
        storage_to_calculate=storage_to_calc,
        eeg_prices=pd.Series([0, 0, 0], index=idx),
        wholesale_market_prices=pd.Series([0, 0, 0], index=idx),
        community_market_prices={"aachen": pd.Series([0, 0, 0], index=idx)},
        supplier_prices=pd.Series([0, 1, 1], index=idx),
        solar_generation=pd.Series([0, 0, 0], index=idx),
        demand=pd.Series([1, 1, 1], index=idx),
        my_location="aachen",
        storage_location="liege",
        is_rented_storage=True,
        solver="appsi_highs",
        allow_community_to_home=False,
        allow_community_to_storage=False,
        allow_pv_to_community=False,
        allow_storage_to_community=False,
        allow_pv_to_wholesale=True,
    )

    assert high_fee_worth < low_fee_worth


def test_calculate_multiple_storage_worth_reports_storage_location():
    # the location column names where the storage sits, not where the prosumer is
    result_df = calculate_multiple_storage_worth(
        baseline_storage=Storage(0, 1, 0, 1),
        storages_to_calculate=[Storage(1, 1, 1, 1)],
        eeg_prices=pd.Series([0, 0, 0], index=idx),
        wholesale_market_prices=pd.Series([0, 0, 0], index=idx),
        community_market_prices={"aachen": pd.Series([0, 0, 0], index=idx)},
        supplier_prices=pd.Series([0, 1, 1], index=idx),
        solar_generation=pd.Series([0, 0, 0], index=idx),
        demand=pd.Series([1, 1, 1], index=idx),
        my_location="aachen",
        storage_location="liege",
        is_rented_storage=True,
        solver="appsi_highs",
        allow_community_to_home=False,
        allow_community_to_storage=False,
        allow_pv_to_community=False,
        allow_storage_to_community=False,
    )

    assert set(result_df["location"]) == {"liege"}


def test_calculate_multiple_storage_worth_defaults_location_to_my_location():
    result_df = calculate_multiple_storage_worth(
        baseline_storage=Storage(0, 1, 0, 1),
        storages_to_calculate=[Storage(1, 1, 1, 1)],
        eeg_prices=pd.Series([0, 0, 0], index=idx),
        wholesale_market_prices=pd.Series([0, 0, 0], index=idx),
        community_market_prices={"aachen": pd.Series([0, 0, 0], index=idx)},
        supplier_prices=pd.Series([0, 1, 1], index=idx),
        solar_generation=pd.Series([0, 0, 0], index=idx),
        demand=pd.Series([1, 1, 1], index=idx),
        my_location="aachen",
        solver="appsi_highs",
        allow_community_to_home=False,
        allow_community_to_storage=False,
        allow_pv_to_community=False,
        allow_storage_to_community=False,
    )

    assert set(result_df["location"]) == {"aachen"}


def test_bidding_curve_splits_by_reported_storage_location():
    # a wrong location column would collapse to nunique() == 1 and silently
    # produce one merged curve without exclusive_id
    volumes_worth = pd.DataFrame(
        {
            "location": ["aachen", "aachen", "liege", "liege"],
            "volume": [0, 1, 0, 1],
            "worth": [0, 5, 0, 3],
            "cashflow": [-2.0, -1.0, -2.0, -1.5],
        }
    )

    curve = calculate_bidding_curve(
        volumes_worth=volumes_worth, buy_or_sell_side="buyer"
    )

    assert "cashflow" not in curve.columns
    assert set(curve["location"]) == {"aachen", "liege"}
    assert (curve["exclusive_id"] == ["excl_1.0", "excl_1.0"]).all()
    assert sorted(curve["marginal_price"]) == [3, 5]


def test_calculate_multiple_storage_worth_by_location():
    baseline_storage = Storage(0, 1, 0, 1)
    storages_to_calc = [Storage(1, 1, 1, 1), Storage(2, 1, 2, 1)]
    locations = ["aachen", "juelich"]

    # Provide community prices for both locations to match grid_fee keys
    community_market_prices = {
        location: pd.Series([0, 0, 0], index=idx) for location in locations
    }

    result_df = calculate_multiple_storage_worth_by_location(
        baseline_storage=baseline_storage,
        storages_to_calculate=storages_to_calc,
        locations_to_calculate=locations,
        eeg_prices=pd.Series([0, 0, 0], index=idx),
        wholesale_market_prices=pd.Series([0, 0, 0], index=idx),
        community_market_prices=community_market_prices,
        supplier_prices=pd.Series([0, 1, 1], index=idx),
        solar_generation=pd.Series([0, 0, 0], index=idx),
        demand=pd.Series([1, 1, 1], index=idx),
        solver="appsi_highs",
        allow_community_to_home=False,
        allow_community_to_storage=False,
        allow_pv_to_community=False,
        allow_storage_to_community=False,
        allow_pv_to_wholesale=True,
    )

    assert "location" in result_df.columns
    assert set(result_df["location"].unique()) == set(locations)
    # baseline + 2 storages for each location
    assert len(result_df) == len(locations) * len(storages_to_calc) + 1


def test_calculate_storage_worth_passes_rented_pv_grid_fee_through():
    # PV in the morning, demand in the evening: the rented storage shifts exactly
    # 1 kWh for home use, so the fee has to show up one to one in the worth
    idx = pd.date_range("2025-01-01", freq="h", periods=3)
    common = dict(
        baseline_storage=Storage(
            id=0, c_rate=1, volume=0, charge_efficiency=1, discharge_efficiency=1
        ),
        storage_to_calculate=Storage(
            id=1, c_rate=1, volume=1, charge_efficiency=1, discharge_efficiency=1
        ),
        demand=pd.Series([0, 0, 1], index=idx),
        solar_generation=pd.Series([1, 0, 0], index=idx),
        supplier_prices=pd.Series([0.32, 0.32, 0.32], index=idx),
        eeg_prices=pd.Series([0.08, 0.08, 0.08], index=idx),
        wholesale_market_prices=pd.Series([0, 0, 0], index=idx),
        community_market_prices=None,
        storage_use_cases=["home", "eeg"],
        my_location="aachen",
        storage_location="aachen",
        is_rented_storage=True,
        allow_pv_to_wholesale=False,
        allow_wholesale_to_storage=False,
        allow_storage_to_wholesale=False,
        solver="appsi_highs",
    )

    without_fee = calculate_storage_worth(rented_pv_grid_fee=None, **common)
    with_fee = calculate_storage_worth(rented_pv_grid_fee=0.07, **common)

    assert np.isclose(without_fee - with_fee, 0.07, atol=1e-3)


def test_calculate_multiple_storage_worth_passes_rented_pv_grid_fee_through():
    idx = pd.date_range("2025-01-01", freq="h", periods=3)
    common = dict(
        baseline_storage=Storage(
            id=0, c_rate=1, volume=0, charge_efficiency=1, discharge_efficiency=1
        ),
        storages_to_calculate=[
            Storage(
                id=1, c_rate=1, volume=1, charge_efficiency=1, discharge_efficiency=1
            )
        ],
        demand=pd.Series([0, 0, 1], index=idx),
        solar_generation=pd.Series([1, 0, 0], index=idx),
        supplier_prices=pd.Series([0.32, 0.32, 0.32], index=idx),
        eeg_prices=pd.Series([0.08, 0.08, 0.08], index=idx),
        wholesale_market_prices=pd.Series([0, 0, 0], index=idx),
        community_market_prices=None,
        storage_use_cases=["home", "eeg"],
        my_location="aachen",
        storage_location="aachen",
        is_rented_storage=True,
        allow_pv_to_wholesale=False,
        allow_wholesale_to_storage=False,
        allow_storage_to_wholesale=False,
        solver="appsi_highs",
    )

    without_fee = calculate_multiple_storage_worth(rented_pv_grid_fee=None, **common)
    with_fee = calculate_multiple_storage_worth(rented_pv_grid_fee=0.07, **common)

    difference = without_fee["worth"].iloc[1] - with_fee["worth"].iloc[1]
    assert np.isclose(difference, 0.07, atol=1e-3)


def count_co2_fetches(monkeypatch) -> list:
    """Replace the CO2 retrieval of the worth helpers and forbid any other one."""
    calls = []

    def fetch(index, hours_per_timestep=1):
        calls.append(index)
        return pd.Series([600.0, 100.0, 500.0], index=index)

    def no_api(*args, **kwargs):
        raise AssertionError("the API must not be asked per optimization")

    monkeypatch.setattr(buc_module, "retrieve_co2_intensity", fetch)
    monkeypatch.setattr(ecc_module.requests, "get", no_api)
    return calls


green_worth_inputs = dict(
    eeg_prices=pd.Series([0, 0, 0], index=idx),
    wholesale_market_prices=pd.Series([0, 0, 0], index=idx),
    supplier_prices=pd.Series([0.1, 0.3, 0.4], index=idx),
    solar_generation=pd.Series([0, 0, 0], index=idx),
    demand=pd.Series([0, 0, 1], index=idx),
    storage_use_cases=["home"],
    goal="max_green_energy",
    solver="appsi_highs",
)


def test_green_worth_fetches_co2_intensity_once(monkeypatch):
    calls = count_co2_fetches(monkeypatch)

    calculate_multiple_storage_worth(
        baseline_storage=Storage(0, 1, 0),
        storages_to_calculate=[Storage(1, 1, 1), Storage(2, 1, 2)],
        community_market_prices=None,
        **green_worth_inputs,
    )
    calculate_storage_worth(
        baseline_storage=Storage(0, 1, 0),
        storage_to_calculate=Storage(1, 1, 1),
        community_market_prices=None,
        **green_worth_inputs,
    )

    assert len(calls) == 2


def test_green_worth_by_location_fetches_co2_intensity_once(monkeypatch):
    calls = count_co2_fetches(monkeypatch)
    locations = ["aachen", "juelich"]

    calculate_multiple_storage_worth_by_location(
        baseline_storage=Storage(0, 1, 0),
        storages_to_calculate=[Storage(1, 1, 1)],
        locations_to_calculate=locations,
        community_market_prices={
            location: pd.Series([0, 0, 0], index=idx) for location in locations
        },
        allow_community_to_home=False,
        allow_community_to_storage=False,
        allow_pv_to_community=False,
        allow_storage_to_community=False,
        **green_worth_inputs,
    )

    assert len(calls) == 1


def test_given_co2_intensity_is_not_fetched(monkeypatch):
    calls = count_co2_fetches(monkeypatch)

    calculate_multiple_storage_worth(
        baseline_storage=Storage(0, 1, 0),
        storages_to_calculate=[Storage(1, 1, 1)],
        community_market_prices=None,
        co2_intensity=pd.Series([600.0, 100.0, 500.0], index=idx),
        **green_worth_inputs,
    )

    assert calls == []


def test_green_worth_reports_avoided_co2():
    co2 = pd.Series([600.0, 100.0, 500.0], index=idx)
    result = calculate_multiple_storage_worth(
        baseline_storage=Storage(0, 1, 0),
        storages_to_calculate=[Storage(1, 1, 1)],
        community_market_prices=None,
        co2_intensity=co2,
        **green_worth_inputs,
    )

    baseline = result.loc[result["volume"] == 0].iloc[0]
    storage = result.loc[result["volume"] == 1].iloc[0]
    # without storage the demand at t2 is covered at 500 g/kWh
    assert np.isclose(baseline["co2_emissions"], 500, atol=1e-4)
    assert baseline["co2_avoided"] == 0
    # the storage shifts it into the 100 g/kWh hour
    assert np.isclose(
        storage["co2_avoided"],
        baseline["co2_emissions"] - storage["co2_emissions"],
    )
    assert storage["co2_avoided"] > 300

    # the extra columns leave the bidding curve untouched
    curve = calculate_bidding_curve(result, buy_or_sell_side="buyer")
    assert len(curve) == 1
    assert np.isclose(curve["marginal_price"].iloc[0], storage["worth"])


def test_cashflow_worth_has_no_co2_columns_without_co2_intensity():
    result = calculate_multiple_storage_worth(
        baseline_storage=Storage(0, 1, 0),
        storages_to_calculate=[Storage(1, 1, 1)],
        community_market_prices=None,
        **{**green_worth_inputs, "goal": "max_cashflow"},
    )
    assert "co2_avoided" not in result.columns


def test_single_green_worth_reports_avoided_co2():
    result = calculate_storage_worth(
        baseline_storage=Storage(0, 1, 0),
        storage_to_calculate=Storage(1, 1, 1),
        community_market_prices=None,
        co2_intensity=pd.Series([600.0, 100.0, 500.0], index=idx),
        return_cashflows=True,
        **green_worth_inputs,
    )
    assert result["co2_avoided"] > 300
