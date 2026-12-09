"""FACS: одиниці дії (AU) → м'язи → blendshapes ARKit, які віддає MediaPipe FaceLandmarker.

Спільний словник демо: повзунки м'язів керують аватаром через ARKit → FLAME, аналіз показує активні AU і м'язи.
AU ↔ м'язи — за FACS (Ekman, Friesen, Hager, 2002); AU ↔ ARKit — за шпаргалкою M. Ozel «ARKit to FACS».
AU25/26/27 в ARKit не мають окремих форм, тому це наближення через jawOpen і рух губ.
Сторони Left/Right в ARKit/MediaPipe — сторони самого обличчя; перевіряти на відео перед аналізом асиметрії.

Самоперевірка: python facs.py
"""
from dataclasses import dataclass, field

# категорії blendshapes MediaPipe FaceLandmarker (ARKit без tongueOut + службова _neutral)
MEDIAPIPE_BLENDSHAPES = (
    "_neutral", "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight", "cheekPuff",
    "cheekSquintLeft", "cheekSquintRight", "eyeBlinkLeft", "eyeBlinkRight", "eyeLookDownLeft", "eyeLookDownRight",
    "eyeLookInLeft", "eyeLookInRight", "eyeLookOutLeft", "eyeLookOutRight", "eyeLookUpLeft", "eyeLookUpRight",
    "eyeSquintLeft", "eyeSquintRight", "eyeWideLeft", "eyeWideRight", "jawForward", "jawLeft", "jawOpen", "jawRight",
    "mouthClose", "mouthDimpleLeft", "mouthDimpleRight", "mouthFrownLeft", "mouthFrownRight", "mouthFunnel", "mouthLeft",
    "mouthLowerDownLeft", "mouthLowerDownRight", "mouthPressLeft", "mouthPressRight", "mouthPucker", "mouthRight",
    "mouthRollLower", "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper", "mouthSmileLeft", "mouthSmileRight",
    "mouthStretchLeft", "mouthStretchRight", "mouthUpperUpLeft", "mouthUpperUpRight", "noseSneerLeft", "noseSneerRight",
)


@dataclass(frozen=True)
class ActionUnit:
    code: str
    name_uk: str
    name_en: str
    muscles: tuple
    arkit: dict = field(default_factory=dict)  # blendshape → вага внеску


def bilateral(stem: str, weight: float = 1.0) -> dict:
    return {f"{stem}Left": weight, f"{stem}Right": weight}


ACTION_UNITS = (
    ActionUnit("AU1", "Підйом внутрішніх кінців брів", "Inner Brow Raiser", ("frontalis, pars medialis",),
               {"browInnerUp": 1.0}),
    ActionUnit("AU2", "Підйом зовнішніх кінців брів", "Outer Brow Raiser", ("frontalis, pars lateralis",),
               bilateral("browOuterUp")),
    ActionUnit("AU4", "Опускання брів", "Brow Lowerer", ("corrugator supercilii", "depressor supercilii", "procerus"),
               bilateral("browDown")),
    ActionUnit("AU5", "Підйом верхньої повіки", "Upper Lid Raiser", ("levator palpebrae superioris",),
               bilateral("eyeWide")),
    ActionUnit("AU6", "Підйом щік", "Cheek Raiser", ("orbicularis oculi, pars orbitalis",), bilateral("cheekSquint")),
    ActionUnit("AU7", "Напруження повік", "Lid Tightener", ("orbicularis oculi, pars palpebralis",),
               bilateral("eyeSquint")),
    ActionUnit("AU9", "Зморщування носа", "Nose Wrinkler", ("levator labii superioris alaeque nasi",),
               bilateral("noseSneer")),
    ActionUnit("AU10", "Підйом верхньої губи", "Upper Lip Raiser", ("levator labii superioris",),
               bilateral("mouthUpperUp")),
    ActionUnit("AU12", "Підтягування кутів рота", "Lip Corner Puller", ("zygomaticus major",), bilateral("mouthSmile")),
    ActionUnit("AU14", "Ямочки", "Dimpler", ("buccinator",), bilateral("mouthDimple")),
    ActionUnit("AU15", "Опускання кутів рота", "Lip Corner Depressor", ("depressor anguli oris",),
               bilateral("mouthFrown")),
    ActionUnit("AU16", "Опускання нижньої губи", "Lower Lip Depressor", ("depressor labii inferioris",),
               bilateral("mouthLowerDown")),
    ActionUnit("AU17", "Підйом підборіддя", "Chin Raiser", ("mentalis",), {"mouthShrugLower": 1.0, "mouthShrugUpper": 0.5}),
    ActionUnit("AU18", "Губи трубочкою", "Lip Pucker", ("incisivus labii superioris", "incisivus labii inferioris"),
               {"mouthPucker": 1.0}),
    ActionUnit("AU20", "Розтягування губ", "Lip Stretcher", ("risorius", "platysma"), bilateral("mouthStretch")),
    ActionUnit("AU22", "Губи лійкою", "Lip Funneler", ("orbicularis oris",), {"mouthFunnel": 1.0}),
    ActionUnit("AU24", "Стискання губ", "Lip Pressor", ("orbicularis oris",), bilateral("mouthPress")),
    ActionUnit("AU25", "Розмикання губ", "Lips Part",
               ("depressor labii inferioris", "orbicularis oris (розслаблення)", "mentalis (розслаблення)"),
               {**bilateral("mouthLowerDown", 0.5), **bilateral("mouthUpperUp", 0.3)}),
    ActionUnit("AU26", "Опускання щелепи", "Jaw Drop",
               ("masseter (розслаблення)", "temporalis (розслаблення)", "pterygoideus medialis (розслаблення)"),
               {"jawOpen": 0.5}),
    ActionUnit("AU27", "Широке розкривання рота", "Mouth Stretch", ("pterygoideus lateralis", "digastricus"),
               {"jawOpen": 1.0}),
    ActionUnit("AU28", "Втягування губ", "Lip Suck", ("orbicularis oris",), {"mouthRollLower": 1.0, "mouthRollUpper": 1.0}),
    ActionUnit("AU34", "Надування щік", "Cheek Puff", ("buccinator",), {"cheekPuff": 1.0}),
    ActionUnit("AU43", "Закриття очей", "Eyes Closed",
               ("levator palpebrae superioris (розслаблення)", "orbicularis oculi, pars palpebralis"),
               bilateral("eyeBlink")),
    ActionUnit("AD29", "Висування щелепи", "Jaw Thrust", ("pterygoideus lateralis",), {"jawForward": 1.0}),
)

BY_CODE = {au.code: au for au in ACTION_UNITS}


def arkit_from_aus(intensities: dict) -> dict:
    """Інтенсивності AU у [0,1] → ваги blendshapes ARKit (внески додаються, результат обрізається до 1)."""
    weights = {}
    for code, value in intensities.items():
        for shape, w in BY_CODE[code].arkit.items():
            weights[shape] = min(1.0, weights.get(shape, 0.0) + w * value)
    return weights


if __name__ == "__main__":
    known = set(MEDIAPIPE_BLENDSHAPES)
    assert len(MEDIAPIPE_BLENDSHAPES) == len(known) == 52
    for au in ACTION_UNITS:
        missing = set(au.arkit) - known
        assert not missing, (au.code, missing)
    covered = {s for au in ACTION_UNITS for s in au.arkit}
    unused = sorted(known - covered - {"_neutral"})
    print(f"FACS_OK: {len(ACTION_UNITS)} одиниць дії, {len(covered)} blendshapes задіяно; без AU: {', '.join(unused)}")
    print("приклад AU6+AU12 (щира усмішка):", arkit_from_aus({"AU6": 0.8, "AU12": 1.0}))
