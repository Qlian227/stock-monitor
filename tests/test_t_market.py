import pytest

from stock_monitor import t_market as market


def path(base=20, scale=1, n=48):
    return [
        market.Bar(
            i * 5,
            round(base + scale * ((i % 6) - 2) * 0.04, 2),
            100 * i,
            100 * i * base,
        )
        for i in range(1, n + 1)
    ]


def sample(price=20, n=18):
    return market.study(price, 20, (18, 22), path(n=n), [path() for _ in range(4)])


@pytest.mark.parametrize(
    "px,prev,limits", [(5.67, 6.22, (5.60, 6.84)), (21.17, 22.12, (19.91, 24.33))]
)
def test_prior_cost_regression(px, prev, limits):
    from stock_monitor.intraday import build_plan

    levels = []
    for cost in [px * 0.8, px, px * 1.25]:
        scale = px / 20
        p = build_plan(
            "600156",
            cost,
            1000,
            prev,
            8.6,
            anchor=px,
            tape=(limits, path(px, scale, 18), [path(px, scale) for _ in range(4)]),
        )
        levels.append((p["low"], p["high"], p["stop"]))
        assert all(limits[0] <= x <= limits[1] for x in levels[-1] if x is not None)
        assert p["high"] is None or p["high"] < px * 1.04
    assert len(set(levels)) == 1
