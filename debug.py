

from pathlib import Path

from langchain.messages import HumanMessage
from langchain_ollama import ChatOllama

from constants.constant import ANNOTATED_PATH, VISION_MODEL
from helpers.helper import image_to_base64


def analyse_screen(path: str) -> str:
    """
    Send the latest annotated screenshot to the local Ollama vision model
    (llava) and ask it which labeled UI element (#N) to interact with next
    in order to accomplish 'task'.
    Returns the model's analysis and suggested label number.
    """
    if not Path(path).exists():
        return "No screenshot found. Call capture_screen first."

    b64 = image_to_base64(path)
    vision_llm = ChatOllama(model="llava")

    prompt = (
        f"You are an Android UI testing assistant.\n"
        f"The image shows an annotated Android screen. Each UI element has a "
        f"label like #1, #2, #3, etc. inside a bounding box.\n\n"
        f"Identify which label to tap next to progress toward the goal. "
        f"Reply with:\n"
        f"  LABEL: #<number>\n"
        f"  REASON: <one sentence why>\n"
        f"  STATUS: CONTINUE | DONE | STUCK"
    )

    response = vision_llm.invoke([
        HumanMessage(content=[
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            {"type": "text", "text": prompt},
        ])
    ])
    print(response)
    return response.content

if __name__ == "__main__":
    res = analyse_screen("./ui.png")
    print (res)