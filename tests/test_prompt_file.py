from harness.agent import load_instructions
from harness.config import (
    DEFAULT_INSTRUCTIONS_PATH,
    DEFAULT_CHAT_RUNTIME_PATH,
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
    assert "استخدم حقل explanation لتوضيح السبب العملي" in text
    assert "تجاوز التخطيط الرسمي للمهام البسيطة والمباشرة." in text
    assert "عند تعديل مستند موجود، افحص المحتوى الحالي ذي الصلة قبل إجراء التعديل." in text
    assert "لا تفترض أن المحتوى الذي تتذكره يمثل آخر نسخة للملف." in text


def test_runtime_and_task_prompts_are_present() -> None:
    runtime = load_instructions(DEFAULT_RUNTIME_PATH)
    task = load_instructions(DEFAULT_TASK_PATH)

    assert "مساحة العمل" in runtime
    assert "work/" in runtime
    assert "spawn_agent" in runtime
    assert "wait_agent" in runtime
    assert "apply_patch" in runtime
    assert "search_files" in runtime
    chat_runtime = load_instructions(DEFAULT_CHAT_RUNTIME_PATH)
    assert "طلب واحد دون محادثة تفاعلية" in runtime
    assert "محادثة تفاعلية" in chat_runtime
    assert "لا تعتمد على ملف مهمة ثابت" in chat_runtime
    assert task.strip()


def test_sub_agent_prompt_is_generic() -> None:
    text = load_instructions(DEFAULT_SUB_AGENT_PATH)

    assert "وكيل فرعي" in text
    assert "researcher" not in text
    assert "writer" not in text
    assert "read_file" in text
    assert "search_files" in text
    assert "write_file" in text
    assert "apply_patch" in text
    assert "delete_file" in text
    assert "work/" in text
    assert "outputs/" in text
    assert "inputs/" in text
