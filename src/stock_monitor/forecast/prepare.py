"""在模型运行前封存输入、附加资料和基准。没有后验价格的入口。"""

import argparse
import json
import re
from datetime import date, datetime
from pathlib import Path

import pandas as pd

from ..datasource import disclosure, history
from .archive import archive
from .baselines import RULE, WINDOWS, Walk
from .run import checked, digest, save


def validate_file(case, raw):
    symbol, asof = case["s"], case["d"]
    if raw["symbol"] != symbol or raw["asof"] != asof:
        raise ValueError("披露身份不匹配")

    def official(url, day):
        return re.fullmatch(r"https://static\.cninfo\.com\.cn/finalpage/" + day + r"/\d+\.[pP][dD][fF]", url)

    cash = raw["cash"]
    if cash:
        if (
            cash["symbol"] != symbol
            or cash["dataset"] != "RPT_DMSK_FN_CASHFLOW"
            or not re.fullmatch("[a-f0-9]{64}", cash["sha256"])
            or not official(cash["source"], cash["published"])
            or not 1 <= cash["page"] <= 10
            or type(cash["fen"]) is not int
            or abs(cash["fen"]) >= 10**17
            or cash["period"][5:] not in ("03-31", "06-30", "09-30", "12-31")
            or not date.fromisoformat(cash["period"])
            < date.fromisoformat(cash["published"])
            < date.fromisoformat(asof)
            or (date.fromisoformat(asof) - date.fromisoformat(cash["period"])).days > 185
        ):
            raise ValueError("财务披露不一致")
    seen = set()
    for event in raw["events"]:
        day = event["day"]
        if (
            not 0 < (date.fromisoformat(asof) - date.fromisoformat(day)).days <= 30
            or datetime.strptime(event["published"], "%Y-%m-%d %H:%M:%S").date() >= date.fromisoformat(asof)
            or not official(event["source"], day)
            or not re.fullmatch(
                r"https://data\.eastmoney\.com/notices/detail/" + symbol + r"/AN\d{12,24}\.html",
                event["mirror"],
            )
            or event["source"] in seen
            or event["kind"] != disclosure.classify(event["title"])[0]
        ):
            raise ValueError("公告证据不一致")
        seen.add(event["source"])


def validate_packet(case, pack):
    if any(case[k] != pack[k] for k in ("s", "d", "n", "input")) or set(pack["windows"]) != {
        str(h) for h in WINDOWS
    }:
        raise ValueError("样本身份不一致")
    validate_file(case, pack["filings"])
    for win in pack["windows"].values():
        if (
            win["rule"] != RULE
            or not win["first"] < win["through"] < case["d"]
            or not 15 <= win["days"] <= 60
            or win["rows"] < 30 * win["days"]
            or any(
                type(win[k]) not in (int, float) or not 0 <= win[k] <= 1
                for k in ("cross_section", "matured", "breadth")
            )
            or win["analog"] is not None
            and not (0 <= win["analog"] <= 1 and win["analog_n"] >= 30 and win["analog_dates"] >= 10)
        ):
            raise ValueError("预测基准不合规")


def freeze(folder, design_hash, fetch=False):
    plan = checked(folder / "design.json", design_hash)
    panel = history.panel()
    table = pd.read_csv(folder / "bench.csv")
    calendar = table[table.date.between(panel.dates[0], panel.dates[-1])].date.tolist()
    walker = Walk(panel, calendar)
    packets = {}
    (folder / "packets").mkdir()
    if fetch:
        (folder / "disclosures").mkdir()
    for case in plan["rows"]:
        key = f"{case['id']:03d}.json"
        raw = checked(folder / "inputs" / key, case["input"])
        file = folder / "disclosures" / key
        if fetch:
            save(file, archive(case["s"], case["d"]))
        pack = walker.packet(case, raw)
        pack["filings"] = json.loads(file.read_bytes())
        validate_packet(case, pack)
        packets[key] = save(folder / "packets" / key, pack)
    return save(
        folder / "packets.json",
        dict(design=design_hash, hashes=packets, calendar=digest((folder / "bench.csv").read_bytes())),
    )


def read_packet(folder, case, manifest_hash):
    info = checked(folder / "packets.json", manifest_hash)
    checked(folder / "design.json", info["design"])
    key = f"{case['id']:03d}.json"
    payload = checked(folder / "packets" / key, info["hashes"][key])
    validate_packet(case, payload)
    return payload


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path)
    cli.add_argument("sha256")
    cli.add_argument("--fetch", action="store_true", help="查询公开披露并冻结回放材料")
    args = cli.parse_args()
    print(freeze(args.folder, args.sha256, args.fetch))
