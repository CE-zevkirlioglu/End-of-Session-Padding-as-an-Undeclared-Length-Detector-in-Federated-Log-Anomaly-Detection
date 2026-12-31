import numpy as np

from fllog.fleval import apply_rule, client_summary, decide, fit_rule


def test_rule_selection_and_application():
    y = np.array([0, 0, 0, 0, 1, 1])
    sc = np.array([0.1, 0.2, 0.3, 0.4, 5.0, 6.0]); mr = np.array([0, 1, 0, 1, 1, 0])
    rule = fit_rule(mr, sc, y, g_max=5)
    assert rule[0] == "tau" and rule[1] == 5.0
    assert apply_rule(rule, mr, sc).tolist() == [False] * 4 + [True] * 2
    # the rank rule is selected if it is better
    rule = fit_rule(np.array([0, 0, 0, 0, 3, 3]), np.array([1.0, 9.0, 1.0, 9.0, 2.0, 2.0]), y, g_max=5)
    assert rule == ("topg", 1.0) or rule[0] == "topg"


def test_threshold_above_normal_scores_when_validation_has_no_anomaly():
    rule = fit_rule(np.zeros(3, int), np.array([0.5, 1.5, 1.0]), np.zeros(3, int), g_max=5)
    assert rule[0] == "tau" and rule[1] > 1.5
    assert not apply_rule(rule, np.zeros(3, int), np.array([0.5, 1.5, 1.0])).any()


def test_client_summary_excludes_client_without_anomaly():
    per = [{"tp": 2, "fn": 0, "fp": 0, "tn": 5, "f1": 1.0}, {"tp": 0, "fn": 0, "fp": 1, "tn": 5, "f1": 0.0}, {"tp": 1, "fn": 1, "fp": 0, "tn": 5, "f1": 2 / 3}]
    s = client_summary(per)
    assert s["n_measured"] == 2 and s["n_without_anomaly"] == 1 and abs(s["mean"] - (1 + 2 / 3) / 2) < 1e-12 and abs(s["worst"] - 2 / 3) < 1e-12


def test_decide_shared_and_client_threshold():
    # the scores of client 0 are on a low scale and those of client 1 on a high scale: a shared threshold misses one, the client threshold separates both
    sc = np.array([0.1, 0.2, 1.0, 1.1, 5.0, 5.1, 9.0, 9.1]); y = np.array([0, 0, 1, 1, 0, 0, 1, 1]); own = np.array([0] * 4 + [1] * 4)
    v = {"maxrank_alarm": np.zeros(8, int), "score_alarm": sc}
    views = {"validation": v, "test": v}; labels = {"validation": y, "test": y}; owners = {"validation": own, "test": own}
    r = decide(views, labels, owners, n_clients=2, g_max=3)
    assert r["client"]["split"]["test"]["pooled"]["f1"] == 1.0
    assert r["shared"]["split"]["test"]["pooled"]["f1"] < 1.0
    assert len(r["shared"]["split"]["test"]["client"]) == 2 and r["client"]["split"]["test"]["summary"]["worst"] == 1.0
