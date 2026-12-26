from model_selector.graders.registry import grade, register_grader
from model_selector.models import CaseScore, EvalCase, ModelOutput, TaskSpec
from model_selector.synth import GENERATOR_PROMPTS, register_generator_prompt


def test_custom_task_type_updates_generator_and_grader():
    register_generator_prompt("policy_pack", "Write {n} policy-pack cases. JSON list.")
    assert "policy_pack" in GENERATOR_PROMPTS

    def grade_policy_pack(task, case, output):
        ok = "allow" in (output.text or "").lower()
        return CaseScore(case_id=case.id, passed=ok, score=1.0 if ok else 0.0)

    register_grader("policy_pack", grade_policy_pack)
    task = TaskSpec(id="pp", name="pp", task_type="writing", grader="policy_pack")
    case = EvalCase(id="c", task_id="pp", input="x", expected="allow")
    assert grade(task, case, ModelOutput(text="allow this request")).passed
    assert not grade(task, case, ModelOutput(text="deny")).passed
