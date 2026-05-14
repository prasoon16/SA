import json
from pathlib import Path

from langchain.messages import HumanMessage
from langchain_community.tools import tool
from langchain_ollama import ChatOllama

from constants.constant import ANNOTATED_PATH, SANITY_REPORT, SCREENSHOT_PATH, VISION_MODEL
from helpers.helper import image_to_base64, run_cmd


@tool
def capture_screen(annotate: bool = True) -> str:
    """
    Capture a screenshot of the connected Android device.
    If annotate=True, draws labeled bounding boxes (#1, #2 …) around
    every UI element so they can be referenced by resolve_label.
    Returns the path to the saved PNG or an error message.
    """
    flag = "--annotate" if annotate else ""
    out_path = ANNOTATED_PATH if annotate else SCREENSHOT_PATH
    stdout, stderr, code = run_cmd(
        f"android screen capture --output={out_path} {flag}"
    )
    if code != 0:
        return f"ERROR capturing screen: {stderr}"
    return f"Screenshot saved to {out_path}"

@tool
def analyse_screen(already_tested: str = "") -> str:
    """
    Send the latest annotated screenshot to the local Ollama vision model
    (moondream) and ask it to inventory ALL visible UI elements for sanity
    testing. Pass a comma-separated list of already-tested labels so the
    model skips them and picks the next untested one.

    Returns a structured report:
      ELEMENTS: #1=<name>, #2=<name>, ...   (all visible elements)
      NEXT: #<number>                        (next untested tappable element)
      TYPE: <button|toggle|input|link|icon|other>
      REASON: <one sentence what this element does>
      STATUS: CONTINUE | DONE               (DONE when all elements tested)
    """
    if not Path(ANNOTATED_PATH).exists():
        return "No screenshot found. Call capture_screen first."

    b64 = image_to_base64(ANNOTATED_PATH)
    vision_llm = ChatOllama(model=VISION_MODEL)

    already_list = already_tested.strip() if already_tested else "none"

    prompt = (
        "You are an Android UI sanity testing assistant.\n"
        "Your job is to inventory EVERY visible UI element on this screen "
        "and identify the next one to tap for sanity testing.\n\n"

        "IMPORTANT:\n"
        "- Ignore Android system UI completely.\n"
        "- DO NOT analyze or mention:\n"
        "  * status bar\n"
        "  * notification icons\n"
        "  * battery/wifi/signal/time\n"
        "  * navigation bar\n"
        "  * gesture pill\n"
        "  * home/recent buttons\n"
        "  * system overlays\n"
        "- Only analyze elements belonging to the currently open app.\n\n"


        "The image shows an annotated Android screen. Each UI element has a "
        "label like #1, #2, #3 etc. inside a bounding box.\n\n"
        f"Already tested labels (skip these): {already_list}\n\n"
        "Instructions:\n"
        "1. List ALL labeled elements you can see with a short name for each.\n"
        "2. From the untested elements, pick the next tappable one "
        "   (buttons, toggles, icons, links).\n"
        "   NEVER pick the Home button -- it exits the app and cannot be recovered.\n"
        "   Skip pure text labels and the Home button only.\n"
        "3. If all tappable elements have been tested, set STATUS: DONE.\n\n"
        "Reply in EXACTLY this format, nothing else:\n"
        "ELEMENTS: #1=<name>, #2=<name>, #3=<name>, ...\n"
        "NEXT: #<number>\n"
        "TYPE: <button|toggle|input|link|icon|other>\n"
        "REASON: <one sentence what this element does>\n"
        "STATUS: CONTINUE | DONE"
    )

    response = vision_llm.invoke([
        HumanMessage(content=[
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            {"type": "text", "text": prompt},
        ])
    ])

    # Debug print -- shows exactly what model returned
    print("\n" + "-" * 50)
    print("MOONDREAM RAW RESPONSE:")
    print(response.content)
    print("-" * 50 + "\n")

    return response.content


@tool
def resolve_label(label: str) -> str:
    """
    Translate a UI element label (e.g. '#5') from the annotated screenshot
    into real screen coordinates using 'android screen resolve'.
    Returns an ADB tap command string like 'input tap 500 1000'.
    """
    stdout, stderr, code = run_cmd(
        f'android screen resolve --screenshot={ANNOTATED_PATH} '
        f'--string="input tap {label}"'
    )
    if code != 0:
        return f"ERROR resolving label {label}: {stderr}"
    return stdout   # e.g. "input tap 500 1000"

@tool
def adb_tap(adb_command: str) -> str:
    """
    Execute an ADB shell command on the connected device.
    Typically called with the output of resolve_label, e.g.
    'input tap 500 1000'. Prepends 'adb shell' automatically.
    Returns 'OK' on success or the error output.
    """
    stdout, stderr, code = run_cmd(f"adb shell {adb_command}")
    if code != 0:
        return f"ERROR running adb shell {adb_command}: {stderr}"
    return f"OK: executed '{adb_command}'"

@tool
def adb_type_text(text: str) -> str:
    """
    Type text into the currently focused input field on the device.
    Spaces must be encoded as %s for ADB. The tool handles this automatically.
    """
    encoded = text.replace(" ", "%s")
    stdout, stderr, code = run_cmd(f'adb shell input text "{encoded}"')
    if code != 0:
        return f"ERROR typing text: {stderr}"
    return f"OK: typed '{text}'"



@tool
def get_layout_diff() -> str:
    """
    Return only the UI layout elements that changed since the last
    capture, using 'android layout --diff'. Useful for confirming
    that a tap had the expected effect without re-analysing the full screen.
    Returns a JSON string of changed elements.
    """
    stdout, stderr, code = run_cmd("android layout --diff")
    if code != 0:
        return f"ERROR getting layout diff: {stderr}"
    return stdout if stdout else "No layout changes detected."


@tool
def check_connected_device() -> str:
    """
    Check whether an Android device or emulator is connected via ADB.
    Returns a list of connected devices or an error if none found.
    """
    stdout, stderr, code = run_cmd("adb devices")
    if code != 0:
        return f"ERROR checking devices: {stderr}"
    lines = [l for l in stdout.splitlines() if l and "List of" not in l]
    if not lines:
        return "No devices connected. Start an emulator: android emulator start medium_phone"
    return f"Connected devices:\n" + "\n".join(lines)

@tool
def save_sanity_report(report_json: str) -> str:
    """
    Save the sanity test results to a JSON file at SANITY_REPORT path.
    Expects a JSON string with keys:
      screen, elements_found, elements_tested, results (list), passed, failed
    Each item in results should have: label, name, type, status (PASS|FAIL|SKIP)
    """
    try:
        data = json.loads(report_json)
        Path(SANITY_REPORT).write_text(json.dumps(data, indent=2))
        passed = data.get("passed", 0)
        failed = data.get("failed", 0)
        total  = data.get("elements_tested", 0)
        return (
            f"Report saved to {SANITY_REPORT}\n"
            f"  Total tested : {total}\n"
            f"  Passed       : {passed}\n"
            f"  Failed       : {failed}"
        )
    except Exception as e:
        return f"ERROR saving report: {e}"

 
 
@tool
def detect_navigation() -> str:
    """
    Check whether the last tap caused the app to navigate away from the
    base screen (screen1) to a new screen (screen2).
 
    Uses android layout --diff to compare current screen against last known state.
    Returns one of:
      NAVIGATED -- major screen change, you are now on a new screen
      OVERLAY   -- a dialog/popup appeared but base screen is still behind
      NO_CHANGE -- screen looks the same as before the tap
    """
    stdout, stderr, code = run_cmd("android layout --diff")
    if code != 0:
        return f"ERROR checking navigation: {stderr}"
 
    if not stdout or stdout == "No layout changes detected.":
        return "NO_CHANGE"
 
    # Heuristic: large diff = full navigation, small diff = overlay/dialog
    changed_count = stdout.count("resourceId") + stdout.count("text")
    if changed_count > 6:
        return "NAVIGATED -- you are now on a new screen. Call return_to_base_screen."
    else:
        return "OVERLAY -- a dialog or popup appeared over the base screen."
 
 
@tool
def return_to_base_screen(reason: str = "") -> str:
    """
    Press Back ONCE to return from screen2 back to screen1 (the base screen).
 
    ONLY call this when detect_navigation returned NAVIGATED.
    Do NOT call this when already on the base screen -- that would exit the app.
 
    Args:
        reason: Brief description of why you are navigating back,
                e.g. 'tapped Settings icon which opened a new screen'
    """
    stdout, stderr, code = run_cmd("adb shell input keyevent 4")
    if code != 0:
        return f"ERROR pressing back: {stderr}"
    return f"OK: returned to base screen. Reason: {reason}"