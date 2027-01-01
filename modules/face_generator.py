"""Fictional portraits drawn to order, to use as the source face.

The drawing happens in ``face_generator_worker.py``, a separate process run by
a Python that has diffusers (this one, or another one on the computer), so the
graphics memory is given back as soon as the generator is closed.
"""

import json
import os
import random
import re
import subprocess
import sys
import threading
from typing import Callable, Optional

MIN_AGE, MAX_AGE = 18, 85
PICTURES_PER_BATCH = 4
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                          "generated_faces")
WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "face_generator_worker.py")
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

ANY = "Any"
# Label shown in the window -> words given to the model. {who} is man or woman.
CRITERIA = {
    "Sex": {"Woman": "woman", "Man": "man"},
    "Skin": {
        "Very fair": "with very pale porcelain skin",
        "Fair": "with fair light skin",
        "Medium": "with medium beige skin",
        "Olive": "with olive tan skin",
        "Brown": "with dark brown skin",
        "Dark": "with very dark deep ebony skin",
    },
    "Origin": {
        "African": "African", "North African": "North African", "East Asian": "East Asian",
        "South Asian": "South Asian", "European": "European",
        "Latin American": "Latin American", "Middle Eastern": "Middle Eastern",
    },
    "Hair color": {
        "Black": "jet black hair", "Brown hair": "brown hair", "Light brown": "light brown hair",
        "Blond": "blond hair", "Red": "ginger red hair", "Gray": "gray hair",
        "White": "white hair",
    },
    "Hair length": {
        "No hair": "completely bald shaved head", "Short": "short hair",
        "Mid-length": "shoulder-length hair", "Long": "long hair",
    },
    "Eyes": {
        "Brown eyes": "dark brown eyes", "Hazel": "hazel eyes", "Green": "green eyes",
        "Blue": "blue eyes", "Gray eyes": "gray eyes",
    },
    "Face shape": {
        "Oval": "oval face", "Round": "round full face", "Square": "square face, strong jaw",
        "Long face": "long narrow face", "Heart": "heart-shaped face, pointed chin",
    },
    "Beard": {
        "No beard": "clean-shaven, smooth bare chin", "Stubble": "light stubble", "Mustache": "mustache",
        "Short beard": "short beard", "Full beard": "long full beard",
    },
}
# One is drawn for each picture: people from different countries look different,
# while the skin and the origin stay the ones chosen.
_COUNTRIES = {
    "African": ("Nigeria", "Senegal", "Ethiopia", "Ghana", "Congo", "South Sudan", "Kenya", "Mali"),
    "North African": ("Morocco", "Algeria", "Tunisia", "Egypt", "Libya"),
    "East Asian": ("Japan", "Korea", "China", "Mongolia", "Vietnam", "Taiwan"),
    "South Asian": ("India", "Pakistan", "Sri Lanka", "Bangladesh", "Nepal"),
    "European": ("France", "Poland", "Italy", "Ireland", "Sweden", "Greece", "Germany", "Spain"),
    "Latin American": ("Mexico", "Brazil", "Peru", "Colombia", "Argentina", "Cuba"),
    "Middle Eastern": ("Lebanon", "Iran", "Iraq", "Turkey", "Syria", "Yemen"),
    "Very fair": ("Ireland", "Finland", "Poland", "Scotland", "Russia", "Iceland"),
    "Fair": ("France", "Germany", "Ukraine", "England", "Hungary", "Netherlands"),
    "Medium": ("Italy", "Spain", "Argentina", "Turkey", "Portugal", "Georgia"),
    "Olive": ("Greece", "Lebanon", "Morocco", "Mexico", "Iran", "Sicily"),
    "Brown": ("India", "Brazil", "Colombia", "Dominican Republic", "Sri Lanka", "Bangladesh"),
}
_COUNTRIES["Dark"] = _COUNTRIES["African"]
# Drawn at random for each picture, so that one batch shows different people.
_FEATURES = (
    ("narrow nose", "wide nose", "aquiline nose", "small button nose", "long straight nose"),
    ("thin lips", "full lips", "wide mouth", "small mouth"),
    ("high cheekbones", "soft cheeks", "hollow cheeks", "flat cheekbones"),
    ("thick eyebrows", "thin eyebrows", "arched eyebrows", "straight eyebrows"),
    ("close-set eyes", "wide-set eyes", "deep-set eyes", "large eyes"),
    ("slim face", "plump face", "bony face", "freckles", "dimpled chin", "small moles"),
)


def build_prompt(choices: dict, age: int, rng: random.Random,
                 country: Optional[str] = None) -> tuple:
    """Describe one adult, and what to avoid. ``choices`` maps a criterion to a label."""
    age = max(MIN_AGE, min(MAX_AGE, int(age)))

    def words(name: str) -> str:
        return CRITERIA[name].get(choices.get(name), "")

    beard = choices.get("Beard")
    bearded = beard not in (None, "No beard")
    who = words("Sex") or ("man" if bearded else rng.choice(("woman", "man")))
    # Without this word the model lightens the darkest skin whatever the description.
    origin = words("Origin") or ("Black" if choices.get("Skin") == "Dark" else "")
    country = country or pick_countries(choices, 1, rng)[0]
    person = " ".join(filter(None, (
        f"{age} year old", _age_words(age), origin, who, f"from {country}", words("Skin"))))
    avoid = ["child, teenager, nude, shirtless, bare shoulders, painting, cartoon, 3d render, "
             "hat, hood, glasses"]
    if age >= 40:
        avoid.append("young")
    if age < 60:
        avoid.append("elderly, deep wrinkles")
    if who == "woman" or beard == "No beard":
        # First, where the model listens most.
        avoid.insert(0, "beard, goatee, chin beard, mustache, stubble, facial hair")
    bald = choices.get("Hair length") == "No hair"
    if bald:
        avoid.append("hair on head")
    shape = words("Face shape") or rng.choice(list(CRITERIA["Face shape"].values()))
    details = [words("Beard") if who == "man" else "", words("Hair length"),
               "" if bald else words("Hair color"), words("Eyes"), shape]
    # The model only reads about 75 words: keep what matters first and the end short.
    features = [rng.choice(options) for options in rng.sample(_FEATURES, 3)]
    prompt = ", ".join(filter(None, (
        f"frontal head and shoulders portrait photo of a {person}",
        "wearing a plain t-shirt", *details, *features,
        "neutral expression, plain background, realistic skin",
    )))
    return prompt, ", ".join(avoid)


def _age_words(age: int) -> str:
    if age >= 70:
        return "elderly, wrinkled"
    if age >= 60:
        return "senior"
    if age >= 50:
        return "middle-aged"
    if age >= 40:
        return "middle-aged, lined forehead"
    return "adult"


def pick_countries(choices: dict, count: int, rng: random.Random) -> list:
    """Different countries that fit the chosen origin, else the chosen skin."""
    fitting = _COUNTRIES.get(choices.get("Origin")) or _COUNTRIES.get(choices.get("Skin"))
    if fitting is None and (choices.get("Hair color") in ("Blond", "Red", "Light brown")
                            or choices.get("Eyes") in ("Blue", "Green", "Gray eyes")):
        # Elsewhere the model ignores these colors.
        fitting = _COUNTRIES["Very fair"] + _COUNTRIES["Fair"]
    if fitting is None:
        fitting = sorted({name for names in _COUNTRIES.values() for name in names})
    return rng.sample(fitting, count)


def _can_draw(python: str) -> bool:
    check = ("import sys, importlib.util as u; sys.exit(not all(u.find_spec(m) for m in "
             "('torch', 'diffusers', 'transformers', 'accelerate')))")
    try:
        return subprocess.run([python, "-c", check], cwd=os.path.dirname(python), env=_clean_env(),
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                              timeout=30, creationflags=_NO_WINDOW).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def _clean_env() -> dict:
    return {key: value for key, value in os.environ.items()
            if key.upper() not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV")}


def find_python() -> Optional[str]:
    """This Python if it can draw, else another one known to the Windows launcher."""
    candidates = [sys.executable]
    try:
        listing = subprocess.run(["py", "-0p"], capture_output=True, text=True, timeout=10,
                                 creationflags=_NO_WINDOW).stdout
        candidates += re.findall(r"[A-Za-z]:\\.*?python\.exe", listing, re.IGNORECASE)
    except (OSError, subprocess.SubprocessError):
        pass
    return next((python for python in dict.fromkeys(candidates) if _can_draw(python)), None)


class FaceGenerator:
    """Owns the drawing process. ``report`` gets its answers, from another thread.

    Answers are dicts with ``event`` set to ready, image, done, missing or error.
    """

    def __init__(self, report: Callable[[dict], None]):
        self._report = report
        self._process = None
        self._closed = False
        self._lock = threading.Lock()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self) -> None:
        python = find_python()
        if python is None:
            self._tell({"event": "missing"})
            return
        with self._lock:
            if self._closed:
                return
            process = self._process = subprocess.Popen(
                [python, WORKER], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL, text=True, encoding="utf-8",
                env=_clean_env(), creationflags=_NO_WINDOW)
        for line in process.stdout:
            self._tell(json.loads(line))
        self._tell({"event": "error", "message": "the drawing process stopped"})

    def _tell(self, answer: dict) -> None:
        if not self._closed:
            self._report(answer)

    def draw(self, request_id: int, choices: dict, age: int, folder: str) -> None:
        rng = random.Random()
        seeds = [rng.randrange(2 ** 31) for _ in range(PICTURES_PER_BATCH)]
        countries = pick_countries(choices, PICTURES_PER_BATCH, rng)
        described = [build_prompt(choices, age, random.Random(seed), country)
                     for seed, country in zip(seeds, countries)]
        request = {
            "id": request_id, "seeds": seeds,
            "prompts": [prompt for prompt, _avoid in described],
            "avoid": [avoid for _prompt, avoid in described],
            "paths": [os.path.join(folder, f"face_{seed}.png") for seed in seeds],
        }
        try:
            self._process.stdin.write(json.dumps(request) + "\n")
            self._process.stdin.flush()
        except OSError as error:
            self._tell({"event": "error", "message": str(error)})

    def close(self) -> None:
        with self._lock:
            self._closed = True
            if self._process is not None:
                self._process.kill()
                self._process.wait(10)
