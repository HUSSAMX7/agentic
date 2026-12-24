from harness.agent import load_instructions
from harness.config import (
    DEFAULT_INSTRUCTIONS_PATH,
    DEFAULT_RUNTIME_PATH,
    DEFAULT_SUB_AGENT_PATH,
    DEFAULT_TASK_PATH,
)


def test_main_agent_prompt_is_present_and_domain_specific() -> None:
    text = load_instructions(DEFAULT_INSTRUCTIONS_PATH)

    assert "Senior Technical Presales Engineer" in text
    assert "الاستقلالية والتنفيذ" in text
    assert "إدارة الوكلاء الفرعيين" in text
    assert "التخطيط وإدارة التنفيذ" in text
    assert "تجاوز التخطيط الرسمي للمهام البسيطة والمباشرة." in text


def test_runtime_and_task_prompts_are_present() -> None:
    runtime = load_instructions(DEFAULT_RUNTIME_PATH)
    task = load_instructions(DEFAULT_TASK_PATH)

    assert "مساحة العمل" in runtime
    assert "work/" in runtime
    assert "spawn_agent" in runtime
    assert "wait_agent" in runtime
    assert "عرض فني" in task


def test_sub_agent_prompt_is_generic() -> None:
    text = load_instructions(DEFAULT_SUB_AGENT_PATH)

    assert "وكيل فرعي" in text
    assert "researcher" not in text
    assert "writer" not in text
    assert "read_file" in text
    assert "write_file" not in text
