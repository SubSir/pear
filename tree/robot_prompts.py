"""Robot-agent prompts from the repo's prompt renderings (tests/agent_loop/prompt_renderings): each environment's real
system prompt with its TASK replaced, and its first user turn (the state JSON) with the camera images left out as text
placeholders (the offline tools take no images). The first answer of an episode: the model's reasoning, then its
JSON action.
"""

import pathlib

RENDERINGS = pathlib.Path(__file__).resolve().parents[1] / "tests" / "agent_loop" / "prompt_renderings"
DEFAULT_TASK = "put the black bowl on the plate"
# (rendering, task): the six environments, eight tasks in LIBERO's style
EPISODES = [
    ("libero", "put the black bowl on the plate"),
    ("libero_plus", "open the top drawer and put the bowl inside"),
    ("libero_pro", "pick up the alphabet soup and place it in the basket"),
    ("libero_plus_perturbed_camera", "turn on the stove and put the moka pot on it"),
    ("robodojo", "hand the cup from the left gripper to the right gripper"),
    ("robolab", "put both the alphabet soup and the tomato sauce in the basket"),
    ("libero", "put the wine bottle on top of the cabinet"),
    ("robodojo", "fold the towel in half"),
]


def parse(path):
    """[(role, text)] of a rendering: '==== role ====' turns of '---- text ----' / '---- image ----' parts."""
    turns, role, parts, kind = [], None, [], None
    for line in path.read_text().splitlines():
        if line.startswith("==== ") and line.endswith(" ===="):
            if role:
                turns.append((role, "".join(parts).strip()))
            role, parts, kind = line[5:-5], [], None
        elif line == "---- text ----":
            kind = "text"
        elif line == "---- image ----":
            parts.append(" (image omitted)\n")
            kind = "image"
        elif kind != "image":
            parts.append(line + "\n")
    if role:
        turns.append((role, "".join(parts).strip()))
    return turns


def episodes():
    """The prompts as chat messages."""
    out = []
    for name, task in EPISODES:
        msgs = [{"role": r, "content": t.replace(DEFAULT_TASK, task)} for r, t in parse(RENDERINGS / f"{name}.txt")]
        assert msgs[0]["role"] == "system" and task in msgs[0]["content"], name
        out.append(msgs)
    return out


if __name__ == "__main__":
    eps = episodes()
    assert len(eps) == len(EPISODES) and all(len(m) == 2 and m[1]["role"] == "user" for m in eps)
    print(eps[0][1]["content"])
    print(f"{len(eps)} episodes, system prompt chars: {[len(m[0]['content']) for m in eps]}")
