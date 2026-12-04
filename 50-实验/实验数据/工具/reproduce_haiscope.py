"""Recheck saved HAIscope development evidence from the workspace in one offline run."""

import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

from replay_diagnostic_selection import digest, encode, read
from sample_local_diagnostic_cases import select


DATA = Path("50-实验/实验数据")
REVIEW = Path("50-实验/人工审核")
ARCHIVE = DATA / "2026-11-09-ToxiCN-SocialTC多模型诊断"
TOXIC_GUIDE = ARCHIVE / "guides/ToxiCN.md"
SOCIAL_GUIDE = ARCHIVE / "guides/SocialTC.md"
TRAIN = Path("30-数据/ToxiCN/sources/official_s_w6t35u/train.json")
TEST = Path("30-数据/ToxiCN/sources/official_wdl9cuo0/test.json")


class Reproduction:
    def __init__(self, workspace):
        self.workspace = workspace
        self.artifacts = {}

    def saved(self, path):
        return read(self.workspace / path)

    def run(self, tool, *args):
        script = Path(__file__).with_name(tool + ".py")
        result = subprocess.run(
            [sys.executable, "-B", str(script), *[str(arg) for arg in args]],
            cwd=self.workspace, capture_output=True, encoding="utf-8", errors="replace",
        )
        if result.returncode:
            detail = result.stderr.strip().splitlines()
            raise ValueError(f"{tool}: {detail[-1] if detail else 'command failed'}")

    def compare(self, actual, original):
        saved = (self.workspace / original).read_bytes()
        if actual.read_bytes() != saved:
            raise ValueError(f"Rebuilt artifact differs: {original.as_posix()}")
        self.artifacts[original.as_posix()] = digest(saved)

    def compare_files(self, working, original, files):
        for file in files:
            self.compare(working / file, original / file)

    def historical_diagnosis(self, working):
        trial = DATA / "ToxiCN-诊断选题-等预算-v1"
        published = trial / "frozen"
        manifest = self.saved(published / "manifest.json")
        frozen = working / "frozen"
        self.run("replay_diagnostic_selection", "freeze", ARCHIVE / "cases.json", REVIEW / "逐题",
                 TOXIC_GUIDE, trial / "signals.json", frozen, "--budget", manifest["budget_per_arm"],
                 "--seed", manifest["seed"])
        self.compare_files(frozen, published, ("manifest.json", "review-packet.json"))
        rows = frozen / "manifest.json", frozen / "review-packet.json"
        feedback = trial / "historical-reviews.json"
        self.run("replay_diagnostic_selection", "score", *rows, feedback, working / "result.json")
        budgets = [r["budget_seconds"] for r in self.saved(trial / "time-result.json")["budget_results"]]
        self.run("replay_diagnostic_time", *rows, feedback, working / "time-result.json", "--seconds", *budgets)
        self.run("export_diagnostic_review", *rows, TOXIC_GUIDE, working / "review.html")
        self.compare_files(working, trial, ("result.json", "time-result.json", "review.html"))

    def local_diagnosis(self, working):
        trial = DATA / "ToxiCN-本地千问诊断选题-前瞻开发-v1"
        prespec = self.saved(trial / "prespec.json")
        exclusion = prespec["exclusion"]
        for path, sha in exclusion["existing_presets"].items():
            if digest((self.workspace / path).read_bytes()) != sha:
                raise ValueError(f"Previously known development preset differs: {path}")
        cases, proximity = select(self.saved(TRAIN), set(exclusion["known_train_indices"]))
        if cases != prespec["cases"] or proximity != exclusion["max_character_5gram_jaccard"]:
            raise ValueError("Sampling does not match the frozen candidate list")
        frozen = working / "frozen"
        self.run("freeze_local_diagnostic_review", trial, TRAIN, TOXIC_GUIDE, trial / "signals.json", frozen)
        self.compare_files(frozen, trial / "frozen", ("manifest.json", "review-packet.json"))
        self.run("export_diagnostic_review", frozen / "manifest.json", frozen / "review-packet.json",
                 TOXIC_GUIDE, working / "review.html")
        self.compare(working / "review.html", trial / "review.html")

    def policy_feedback(self, working):
        trial = DATA / "SocialTC-边界反馈回放-v1"
        output = working / "result.json"
        self.run("replay_policy_feedback", trial / "protocol.json", trial / "historical-feedback.json",
                 SOCIAL_GUIDE, ".", output)
        self.compare(output, trial / "result-v2.json")

    def feedback_comparison_packet(self, working):
        trial = DATA / "ToxiCN-普通与辅助反馈-开发演练-v1"
        output = working / "packet"
        self.run("feedback_comparison", "freeze", ".", output)
        self.compare_files(output, trial, ("packet.json", "review.html"))

    def guide_revisions(self, working):
        revisions = DATA / "规则修订记录-v1"
        for name in ("attribution", "attack-evidence", "primary-function"):
            output = working / name
            self.run("compile_guide_revision", ".", revisions / (name + ".json"), output)
            self.compare_files(output, revisions / name, ("candidate-guide.md", "guide.diff", "manifest.json"))

    def local_request_records(self, working):
        trial = DATA / "ToxiCN-本地请求留痕验收-v1"
        output = working / "request-audit.json"
        self.run("local_trial_request_log", trial, TOXIC_GUIDE, TRAIN, output)
        self.compare(output, trial / output.name)

    def regression_selection(self, working):
        retrospective = DATA / "ToxiCN-回归选题-历史回放-v1"
        development = DATA / "ToxiCN-本地千问攻击证据小试-v1"
        prospective = DATA / "ToxiCN-回归选题-前瞻开发-v1"
        for published, trial in ((retrospective, development), (prospective, prospective)):
            output = working / published.name
            output.mkdir()
            ranking = self.saved(published / "ranking.json")
            freeze = trial / "freeze.json"
            self.run("replay_regression_selection", "freeze", TRAIN, published / "scope.json", trial / "preset.json",
                     freeze, output / "ranking.json", "--budget", ranking["budget"], "--seed", ranking["seed"])
            self.run("replay_regression_selection", "score", output / "ranking.json", freeze, trial / "old.json",
                     trial / "new.json", output / "result.json")
            self.compare_files(output, published, ("ranking.json", "result.json"))
            self.run("report_attribution_pairs", trial, output / "paired-metrics.json")
            self.compare(output / "paired-metrics.json", trial / "paired-metrics.json")

    def automatic_impact_selection(self, working):
        trial = DATA / "ToxiCN-自动影响选题-开发-v1"
        output = working / "impact"
        self.run("prepare_impact_development", ".", output, "--snapshot", trial / "ranking.json")
        self.compare_files(output, trial, ("archive-replay.json", "ranking.json", "preset.json", "review.md",
                                           "review-sheet.json"))

    def timed_impact_review(self, working):
        trial = DATA / "ToxiCN-自动影响选题-开发-v1"
        self.run("export_impact_review", ".", trial, working / "review.html")
        self.compare(working / "review.html", trial / "review.html")

    def readiness(self, working):
        trial = DATA / "ToxiCN-人审资格核查-v1"
        for name in ("attribution", "contained-attack"):
            path = name + "-result.json"
            self.run("audit_diagnostic_readiness", ".", trial / (name + ".json"), working / path)
            self.compare(working / path, trial / path)
        path = "reserved-overlap-fixed-scope.json"
        self.run("audit_toxcn_holdout", TRAIN, TEST, ARCHIVE, DATA,
                 REVIEW / "ToxiCN-本地归属对照-预设-v1.json", working / path,
                 "--snapshot", trial / "reserved-overlap.json")
        self.compare(working / path, trial / path)


def reproduce(workspace):
    runner = Reproduction(workspace)
    stages = (runner.historical_diagnosis, runner.local_diagnosis, runner.policy_feedback,
              runner.feedback_comparison_packet, runner.guide_revisions, runner.local_request_records,
              runner.regression_selection, runner.automatic_impact_selection, runner.timed_impact_review,
              runner.readiness)
    outcomes = {}
    with tempfile.TemporaryDirectory(prefix="haiscope-reproduction-") as temporary:
        for stage in stages:
            before = set(runner.artifacts)
            working = Path(temporary) / stage.__name__
            working.mkdir()
            try:
                stage(working)
                result = {"status": "verified"}
            except (OSError, ValueError, TypeError, KeyError) as exc:
                result = {"status": "failed", "detail": str(exc)}
            result["artifacts_verified"] = sorted(set(runner.artifacts) - before)
            outcomes[stage.__name__] = result
    return {
        "scope": "offline reproduction of archived development evidence",
        "formal_effect_validation": "requires independent human evidence and a separate formal trial",
        "stages": outcomes, "artifact_sha256": runner.artifacts,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    result = reproduce(args.workspace.resolve())
    with args.output.open("xb") as output:
        output.write(encode(result))
    for stage, outcome in result["stages"].items():
        print(f"{stage}: {outcome['status']}", flush=True)
    return int(any(outcome["status"] != "verified" for outcome in result["stages"].values()))


if __name__ == "__main__":
    sys.exit(main())
