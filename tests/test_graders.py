from model_selector.graders.metrics import brier_score, expected_calibration_error, ndcg, threshold_sweep
from model_selector.graders.registry import grade
from model_selector.models import EvalCase, ModelOutput, TaskSpec


def test_yes_no_accuracy_and_calibration_fields():
    task = TaskSpec(id="policy", name="policy", task_type="yes_no")
    case = EvalCase(id="c1", task_id="policy", input="contractor", expected="no")
    output = ModelOutput(
        text='{"answer":"no","p_yes":0.08}',
        parsed={"answer": "no", "p_yes": 0.08},
        probabilities={"yes": 0.08, "no": 0.92},
        confidence=0.92,
    )
    score = grade(task, case, output)
    assert score.passed
    assert score.detail["p_yes"] == 0.08


def test_pick_one():
    task = TaskSpec(id="gw", name="gw", task_type="pick_one", choices=["Service Request", "Incident"])
    case = EvalCase(id="c1", task_id="gw", input="slow laptop", expected="Incident")
    output = ModelOutput(parsed={"choice": "Incident"}, confidence=0.91, text="Incident")
    assert grade(task, case, output).passed


def test_rank_ndcg_top1():
    task = TaskSpec(id="rank", name="rank", task_type="rank")
    case = EvalCase(
        id="c1",
        task_id="rank",
        input="q",
        expected={"ranking": ["A", "B", "C"]},
    )
    good = ModelOutput(parsed={"ranking": ["A", "B", "C"]}, text="")
    bad = ModelOutput(parsed={"ranking": ["C", "B", "A"]}, text="")
    assert grade(task, case, good).detail["top1"] == 1.0
    assert grade(task, case, good).score > grade(task, case, bad).score
    assert ndcg(["A", "B", "C"], ["A", "B", "C"]) == 1.0


def test_extraction_f1():
    task = TaskSpec(id="ex", name="ex", task_type="extraction", fields=["app", "intent"])
    case = EvalCase(id="c1", task_id="ex", input="x", expected={"app": "Figma", "intent": "request_access"})
    output = ModelOutput(parsed={"app": "Figma", "intent": "request_access"}, text="")
    score = grade(task, case, output)
    assert score.passed
    assert score.score == 1.0


def test_summarization_overlap_judge():
    task = TaskSpec(id="ho", name="ho", task_type="summarization", grader="llm_judge")
    gold = "Handover for the requester: Figma access is unresolved and evidence is attached."
    case = EvalCase(id="c1", task_id="ho", input="notes", expected={"text": gold})
    output = ModelOutput(text=gold)
    assert grade(task, case, output).passed


def test_brier_ece_and_threshold_sweep():
    brier = brier_score([0.9, 0.1], [1, 0])
    assert brier < 0.05
    ece = expected_calibration_error([0.9, 0.1, 0.8], [1, 0, 1])
    assert 0.0 <= ece <= 1.0
    rows = threshold_sweep([0.9, 0.55, 0.8], [True, False, True], thresholds=[0.6])
    assert rows[0]["coverage"] == round(2 / 3, 4)
    assert rows[0]["accuracy_when_kept"] == 1.0
