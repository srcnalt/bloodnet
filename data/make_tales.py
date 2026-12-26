"""Writes tales.txt: 1,000 tiny vampire tales for the small transformer to study."""
import pathlib, random

pick = random.Random(13).choice
PEOPLE = [("Mina", "she", "her"), ("Lucy", "she", "her"), ("Ada", "she", "her"), ("Vera", "she", "her"), ("Otto", "he", "his"), ("Igor", "he", "his"), ("Victor", "he", "his"), ("Jonas", "he", "his")]
PLACES = ["the old castle", "the dark forest", "the quiet village", "the stone bridge", "the empty church", "the frozen lake"]
THINGS = ["a silver key", "a red candle", "a black rose", "a broken mirror", "a wooden stake", "a golden ring"]
SKIES = ["The moon was red", "The night was cold", "The wind was howling", "The fog was thick", "The stars were gone", "The snow was falling"]
FEELS = ["afraid", "brave", "hungry", "tired", "curious", "alone"]
SOUNDS = ["a wolf", "a bell", "a whisper", "a slow heartbeat", "wings"]


def tale():
    (name, they, their), place, thing = pick(PEOPLE), pick(PLACES), pick(THINGS)
    it, They = "the " + thing.split(" ", 1)[1], they.capitalize()
    lines = [
        f"{pick(SKIES)}, and {name} walked to {place}.",
        pick([f"{They} was {pick(FEELS)}, but {they} did not stop.", f"{They} heard {pick(SOUNDS)} behind the door."]),
        pick([f"In the dark {they} found {thing}.", f"An old woman gave {name} {thing}."]),
        pick([f'"Who is there?" asked {name}.', f'"Do not open the door," said a voice.', f"Then the count stepped out of the shadow."]),
        pick([f'"I am only thirsty," said the vampire.', f"The vampire smiled, and {their} blood ran cold.", f"The vampire looked at {it} and stepped back."]),
        pick([f"{name} held up {it} and the vampire turned to dust.", f"{name} ran until the sun came up.", f"By morning, {name} was a vampire too.", f"{name} gave {it} to the vampire, and they became friends."]),
    ]
    return " ".join(lines)


tales = "\n".join(tale() for _ in range(1000)) + "\n"
(pathlib.Path(__file__).parent / "tales.txt").write_text(tales, encoding="utf-8", newline="\n")
