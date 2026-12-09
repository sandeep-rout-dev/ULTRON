"""Write config/eval/knowledge_test_v2.json: 100 general-knowledge questions with answer keys.

Written on 2026-12-09, after v6's wrong answers on knowledge_test_v1 had been read closely (that
reading found two lookup bugs, now fixed), and before any lookup or model had seen these questions.
None of its subjects is in v1. Answers are checked by word, case ignored. It is never rewritten.
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "config" / "eval" / "knowledge_test_v2.json"

Q = {
    "capital": [
        ("What is the capital of China?", ["Beijing"]), ("Which city is the capital of Mexico?", ["Mexico City"]),
        ("Tell me the capital of Turkey.", ["Ankara"]), ("What's Poland's capital?", ["Warsaw"]),
        ("capital of ireland", ["Dublin"]), ("Which city is Austria's capital?", ["Vienna"]),
        ("Do you know the capital of Indonesia?", ["Jakarta"]), ("What is the capital city of Nigeria?", ["Abuja"]),
        ("Name the capital of Chile.", ["Santiago"]), ("What city is the capital of Pakistan?", ["Islamabad"]),
        ("What is the capital of Vietnam?", ["Hanoi"]), ("Which city is the capital of Colombia?", ["Bogotá", "Bogota"]),
        ("capital of finland?", ["Helsinki"]), ("What is Hungary's capital city?", ["Budapest"]),
        ("Tell me the capital of Iran", ["Tehran"]), ("What's the capital of Cuba?", ["Havana"]),
        ("Which city is the capital of Denmark?", ["Copenhagen"]), ("What is the capital of the Philippines?", ["Manila"]),
        ("Name Bangladesh's capital.", ["Dhaka"]), ("What is the capital of Ukraine?", ["Kyiv", "Kiev"]),
    ],
    "space and science": [
        ("Which planet is farthest from the Sun?", ["Neptune"]), ("What is the smallest planet in the Solar System?", ["Mercury"]),
        ("What is the chemical symbol for iron?", ["Fe"]), ("What gas do humans breathe out?", ["carbon dioxide"]),
        ("What is the boiling point of water in Fahrenheit?", ["212"]), ("Which organ do we use to breathe?", ["lung"]),
        ("How many bones are in the adult human body?", ["206"]), ("What is the chemical symbol for sodium?", ["Na"]),
        ("What part of the plant takes in water from the soil?", ["root"]), ("What is the largest organ of the human body?", ["skin"]),
        ("What kind of animal is a frog?", ["amphibian"]), ("Which planet is the hottest?", ["Venus"]),
        ("What is the speed of light, roughly, in kilometres per second?", ["300,000", "300000", "299"]),
        ("What does DNA stand for?", ["deoxyribonucleic"]), ("What is the study of earthquakes called?", ["seismology"]),
        ("Which blood cells fight infection?", ["white"]), ("What metal is liquid at room temperature?", ["mercury"]),
        ("What is the closest planet to Earth?", ["Venus", "Mercury"]), ("What is a light-year a measure of?", ["distance"]),
        ("What gas makes up most of the air?", ["nitrogen"]),
    ],
    "people": [
        ("Who wrote Hamlet?", ["Shakespeare"]), ("Who painted the ceiling of the Sistine Chapel?", ["Michelangelo"]),
        ("Who invented the light bulb?", ["Edison", "Swan"]), ("Who was the first man in space?", ["Gagarin"]),
        ("Who wrote War and Peace?", ["Tolstoy"]), ("Who discovered gravity when an apple fell?", ["Newton"]),
        ("Who was Abraham Lincoln?", ["president", "United States"]), ("Who wrote The Adventures of Tom Sawyer?", ["Twain"]),
        ("Who founded Apple with Steve Wozniak?", ["Jobs"]), ("Who was Napoleon?", ["France", "French", "emperor"]),
        ("Who invented the World Wide Web?", ["Berners-Lee", "Berners"]), ("Who composed The Magic Flute?", ["Mozart"]),
        ("Who was Galileo Galilei?", ["astronomer", "physicist", "scientist", "Italian"]),
        ("Who painted Guernica?", ["Picasso"]), ("Who wrote Oliver Twist?", ["Dickens"]),
        ("Who was Martin Luther King Jr.?", ["civil rights", "minister", "activist"]),
        ("Who was the first woman to win a Nobel Prize?", ["Curie"]), ("Who wrote The Divine Comedy?", ["Dante"]),
        ("Who was Queen Victoria?", ["United Kingdom", "queen", "Britain", "British"]), ("Who wrote Don Quixote?", ["Cervantes"]),
    ],
    "places": [
        ("What is the largest ocean between Africa and Australia?", ["Indian"]), ("Which country has the city of Barcelona?", ["Spain"]),
        ("What is the highest waterfall in the world?", ["Angel"]), ("On which continent is Kenya?", ["Africa"]),
        ("What is the largest lake in Africa?", ["Victoria"]), ("Which country is Mount Fuji in?", ["Japan"]),
        ("What is the longest river in Europe?", ["Volga"]), ("Where is the Colosseum?", ["Rome", "Italy"]),
        ("Which country is Machu Picchu in?", ["Peru"]), ("What is the largest island in the world?", ["Greenland"]),
        ("Which sea is the saltiest place where you can float easily?", ["Dead Sea", "Dead"]),
        ("Where is the Statue of Liberty?", ["New York"]), ("What is the largest country in South America?", ["Brazil"]),
        ("Which mountains separate Europe and Asia?", ["Ural"]), ("Which continent is Argentina in?", ["South America"]),
    ],
    "history": [
        ("When did the French Revolution begin?", ["1789"]), ("When did the Soviet Union break up?", ["1991"]),
        ("In which year did the American Civil War end?", ["1865"]), ("When was the printing press invented by Gutenberg?", ["1440", "1450"]),
        ("What year did the Second World War begin?", ["1939"]), ("When did Queen Elizabeth II become queen?", ["1952"]),
        ("What was the Renaissance?", ["art", "culture", "Europe", "rebirth"]), ("When was the United Nations founded?", ["1945"]),
        ("What was the Industrial Revolution?", ["machine", "factories", "industry", "manufactur"]),
        ("When did the first airplane flight by the Wright brothers happen?", ["1903"]),
    ],
    "things": [
        ("What is a hurricane?", ["storm", "wind", "cyclone"]), ("What is gravity?", ["force", "attract", "mass"]),
        ("What is an atom?", ["matter", "particle", "smallest", "element"]), ("What language is spoken in Argentina?", ["Spanish"]),
        ("What is the currency of the United Kingdom?", ["pound"]), ("What is the main language of Egypt?", ["Arabic"]),
        ("What is football?", ["sport", "game", "ball"]), ("What is a piano?", ["instrument", "keys", "music"]),
        ("What animal is known as the king of the jungle?", ["lion"]), ("What is an owl?", ["bird"]),
        ("What is a shark?", ["fish"]), ("What is a glacier?", ["ice"]), ("What is the currency of India?", ["rupee"]),
        ("What is a desert?", ["dry", "little rain", "rain", "sand"]), ("What is a bicycle?", ["wheel", "pedal", "vehicle"]),
    ],
}


def main():
    if OUT.exists():
        sys.exit(f"{OUT} exists and is frozen; it is never rewritten")
    v1 = {r["messages"][-1]["content"].lower() for r in json.loads((ROOT / "config/eval/knowledge_test_v1.json").read_text(encoding="utf-8"))}
    rows = [{"task": task, "messages": [{"role": "user", "content": q}], "expect": {"any": a}} for task, qs in Q.items() for q, a in qs]
    assert len(rows) == 100 and not v1 & {r["messages"][0]["content"].lower() for r in rows}
    OUT.write_text(json.dumps(rows, indent=0, ensure_ascii=False), encoding="utf-8")
    print(f"{len(rows)} questions -> {OUT}  sha256 {hashlib.sha256(OUT.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
