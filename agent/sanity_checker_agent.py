import json
from pathlib import Path

from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama
from langchain.agents import create_agent

from agent.tools import adb_tap, adb_type_text, analyse_screen, capture_screen, check_connected_device, detect_navigation, get_layout_diff, resolve_label, return_to_base_screen, save_sanity_report
from constants.constant import MAX_STEPS, PLANNER_MODEL, SANITY_REPORT


TOOLS = [
    capture_screen,
    analyse_screen,
    resolve_label,
    adb_tap,
    adb_type_text,
    detect_navigation,
    return_to_base_screen,
    get_layout_diff,
    check_connected_device,
    save_sanity_report
]

SYSTEM_PROMPT = PromptTemplate.from_template("""
You are an Android UI Sanity Testing Agent. Your job is to tap every
visible interactive element on the BASE SCREEN (screen1) one by one,
verify each responds, and save a final report.
 
## Your Workflow
1. Call check_connected_device to confirm a device is available.
2. Call capture_screen (annotate=True) to see the base screen.
3. Call analyse_screen with already_tested="" to get the full element inventory.
4. For each NEXT element returned:
   a. Call resolve_label with that label (e.g. "#3") to get coordinates.
   b. Call adb_tap with the resolved command to tap it.
   c. Call detect_navigation to check what happened after the tap:
        - NO_CHANGE  -> mark FAIL (element did not respond)
        - OVERLAY    -> mark PASS (dialog appeared), capture_screen, continue
        - NAVIGATED  -> mark PASS (navigated to screen2), call return_to_base_screen,
                        then capture_screen to confirm you are back on screen1
   d. Call capture_screen to get the fresh screen state.
   e. Call analyse_screen again with already_tested growing e.g. "#1,#3,#5"
5. Repeat step 4 until analyse_screen returns STATUS: DONE.
6. Call save_sanity_report with a complete JSON summary of all results.
 
## Result Classification
  PASS  -- detect_navigation returned NAVIGATED or OVERLAY (element responded)
  FAIL  -- detect_navigation returned NO_CHANGE (element did not respond)
  SKIP  -- element is non-interactive (pure text, static image)
 
## Navigation Rules  (read carefully)
- After every tap, ALWAYS call detect_navigation before deciding what to do next.
- If NAVIGATED: call return_to_base_screen to come back, then capture_screen.
- If OVERLAY: do NOT dismiss it -- just capture_screen and continue testing.
- If NO_CHANGE: mark FAIL, no navigation action needed.
- NEVER call return_to_base_screen unless detect_navigation just returned NAVIGATED.
  Calling it on the base screen will EXIT the app.
- NEVER call return_to_base_screen more than once per tap.
- The Home button exits the app permanently -- moondream is told to skip it,
  but if it ever appears as NEXT, skip it and move to the next element.
 
## Other Rules
- ALWAYS grow the already_tested list on every analyse_screen call.
  Never pass the same list twice or the agent will loop forever.
- Never guess coordinates -- always call resolve_label first.
- Be concise in your Thought steps.


""")


def build_agent(verbose: bool = True):
    """Construct and return the LangChain ReAct agent."""
    llm = ChatOllama(model=PLANNER_MODEL, temperature=0)

    agent = create_agent(
        model=llm,
        tools=TOOLS,
        system_prompt=SYSTEM_PROMPT.format(
            max_steps=MAX_STEPS
        ),
    )

    return agent

def run_sanity_test(screen_name: str = "Home Screen", verbose: bool = True) -> dict:

    llm = ChatOllama(model=PLANNER_MODEL, temperature=0)

    agent = create_agent(
        model=llm,
        tools=TOOLS,
        system_prompt=SYSTEM_PROMPT.format(
            max_steps=MAX_STEPS
        ),
    )

    task = (
        f"Perform a full sanity test on the '{screen_name}' screen. "
        f"Tap every visible interactive element one by one, record whether "
        f"each responded (PASS) or not (FAIL), press Back after each tap, "
        f"and save a complete JSON report at the end."
    )

    print(f"\n{'='*60}")
    print(f"  Android UI Sanity Testing Agent")
    print(f"  Screen: {screen_name}")
    print(f"{'='*60}\n")

    response = agent.invoke({
        "messages": [
            {
                "role": "user",
                "content": task
            }
        ]
    })
    report = {}
    if Path(SANITY_REPORT).exists():
        report = json.loads(Path(SANITY_REPORT).read_text())
        return {
            "screen":          screen_name,
            "elements_tested": report.get("elements_tested", "?"),
            "passed":          report.get("passed", "?"),
            "failed":          report.get("failed", "?"),
            "report_path":     SANITY_REPORT,
            "success":         True,
        }
    else:
         return {"screen": screen_name, "output": "e", "success": False}


