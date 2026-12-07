"""Easy everyday questions: what people type into a demo, and what the practice data lacked.

The router learned from TriviaQA, GSM8K, SQuAD and current events, so short everyday questions
("What is the capital of France?", "What is 17 times 23?") were outside anything it had seen,
and it sent them to the large model with documents. These questions are stable, well known
facts and plain arithmetic, written by hand with their accepted answers.

    uv run python experiments/easy_set/build.py     # appends to data/queries.jsonl once

Split, fixed before any answer existed: 110 facts and 40 sums to practise on (split "easy"),
the rest held out (split "easy_test").
"""

from __future__ import annotations

import json
import random
from pathlib import Path

QUERIES = Path("data/queries.jsonl")
SOURCE = "hand-written easy everyday questions (7 December 2026)"

FACTS: list[tuple[str, list[str]]] = [
    ("What is the capital of France?", ["Paris"]),
    ("What is the capital of Australia?", ["Canberra"]),
    ("What is the capital of Japan?", ["Tokyo"]),
    ("What is the capital of Canada?", ["Ottawa"]),
    ("What is the capital of Italy?", ["Rome"]),
    ("What is the capital of Germany?", ["Berlin"]),
    ("What is the capital of Spain?", ["Madrid"]),
    ("What is the capital of Egypt?", ["Cairo"]),
    ("What is the capital of Kenya?", ["Nairobi"]),
    ("What is the capital of India?", ["New Delhi", "Delhi"]),
    ("What is the capital of Brazil?", ["Brasília", "Brasilia"]),
    ("What is the capital of Russia?", ["Moscow"]),
    ("What is the capital of China?", ["Beijing", "Peking"]),
    ("What is the capital of South Korea?", ["Seoul"]),
    ("What is the capital of Argentina?", ["Buenos Aires"]),
    ("What is the capital of Mexico?", ["Mexico City", "Ciudad de México"]),
    ("What is the capital of Norway?", ["Oslo"]),
    ("What is the capital of Sweden?", ["Stockholm"]),
    ("What is the capital of Portugal?", ["Lisbon", "Lisboa"]),
    ("What is the capital of Greece?", ["Athens"]),
    ("What is the capital of Turkey?", ["Ankara"]),
    ("What is the capital of Thailand?", ["Bangkok"]),
    ("What is the capital of Ireland?", ["Dublin"]),
    ("What is the capital of the United States?", ["Washington, D.C.", "Washington DC", "Washington"]),
    ("What is the capital of the United Kingdom?", ["London"]),
    ("What is the capital of New Zealand?", ["Wellington"]),
    ("What is the capital of Nigeria?", ["Abuja"]),
    ("What is the capital of Peru?", ["Lima"]),
    ("What is the capital of Poland?", ["Warsaw"]),
    ("What is the capital of Austria?", ["Vienna"]),
    ("What is the capital of Switzerland?", ["Bern", "Berne"]),
    ("What is the capital of the Netherlands?", ["Amsterdam"]),
    ("What is the capital of Saudi Arabia?", ["Riyadh"]),
    ("What is the capital of Vietnam?", ["Hanoi", "Ha Noi"]),
    ("What is the capital of Pakistan?", ["Islamabad"]),
    ("What is the capital of Bangladesh?", ["Dhaka"]),
    ("What is the capital of Finland?", ["Helsinki"]),
    ("What is the capital of Denmark?", ["Copenhagen"]),
    ("What is the capital of Belgium?", ["Brussels"]),
    ("What is the capital of Chile?", ["Santiago"]),
    ("What is the capital of Colombia?", ["Bogotá", "Bogota"]),
    ("What is the capital of Cuba?", ["Havana"]),
    ("What is the capital of Iran?", ["Tehran"]),
    ("What is the capital of Afghanistan?", ["Kabul"]),
    ("What is the capital of Ukraine?", ["Kyiv", "Kiev"]),
    ("What is the capital of Hungary?", ["Budapest"]),
    ("What is the capital of the Philippines?", ["Manila"]),
    ("Who wrote Romeo and Juliet?", ["William Shakespeare", "Shakespeare"]),
    ("Who wrote Pride and Prejudice?", ["Jane Austen", "Austen"]),
    ("Who wrote the novel 1984?", ["George Orwell", "Orwell", "Eric Arthur Blair"]),
    ("Who wrote the Harry Potter books?", ["J. K. Rowling", "J.K. Rowling", "Rowling"]),
    ("Who wrote the Odyssey?", ["Homer"]),
    ("Who wrote Don Quixote?", ["Miguel de Cervantes", "Cervantes"]),
    ("Who wrote War and Peace?", ["Leo Tolstoy", "Tolstoy"]),
    ("Who wrote The Adventures of Tom Sawyer?", ["Mark Twain", "Twain", "Samuel Clemens"]),
    ("Who wrote Hamlet?", ["William Shakespeare", "Shakespeare"]),
    ("Who painted the Mona Lisa?", ["Leonardo da Vinci", "da Vinci", "Leonardo"]),
    ("Who painted The Starry Night?", ["Vincent van Gogh", "van Gogh"]),
    ("Who composed Für Elise?", ["Ludwig van Beethoven", "Beethoven"]),
    ("Who wrote A Christmas Carol?", ["Charles Dickens", "Dickens"]),
    ("Who wrote On the Origin of Species?", ["Charles Darwin", "Darwin"]),
    ("Who wrote The Divine Comedy?", ["Dante Alighieri", "Dante"]),
    ("What is the chemical symbol for gold?", ["Au"]),
    ("What is the chemical symbol for sodium?", ["Na"]),
    ("What is the chemical symbol for iron?", ["Fe"]),
    ("What is the chemical formula for water?", ["H2O", "H₂O"]),
    ("What gas do plants take in from the air for photosynthesis?", ["carbon dioxide", "CO2"]),
    ("Which planet is known as the Red Planet?", ["Mars"]),
    ("What is the largest planet in our solar system?", ["Jupiter"]),
    ("Which planet is closest to the Sun?", ["Mercury"]),
    ("How many planets are in our solar system?", ["8", "eight"]),
    ("What is the boiling point of water at sea level in degrees Celsius?", ["100", "100 °C"]),
    ("What is the freezing point of water in degrees Fahrenheit?", ["32", "32 °F"]),
    ("What is the hardest natural substance?", ["diamond", "diamonds"]),
    ("What is known as the powerhouse of the cell?", ["mitochondria", "mitochondrion"]),
    ("How many bones are in the adult human body?", ["206"]),
    ("What is the largest organ of the human body?", ["skin", "the skin"]),
    ("How many chambers does the human heart have?", ["4", "four"]),
    ("Which blood type is known as the universal donor?", ["O negative", "O-", "O neg"]),
    ("What is the most abundant gas in Earth's atmosphere?", ["nitrogen", "N2"]),
    ("Who developed the theory of general relativity?", ["Albert Einstein", "Einstein"]),
    ("Who formulated the three laws of motion?", ["Isaac Newton", "Newton"]),
    ("What is the SI unit of electrical resistance?", ["ohm", "ohms"]),
    ("What is the atomic number of carbon?", ["6", "six"]),
    ("How many legs does a spider have?", ["8", "eight"]),
    ("How many legs does an insect have?", ["6", "six"]),
    ("What is the largest mammal on Earth?", ["blue whale", "the blue whale"]),
    ("What is the fastest land animal?", ["cheetah", "the cheetah"]),
    ("What is a baby cat called?", ["kitten", "kitty"]),
    ("What is a baby dog called?", ["puppy", "pup"]),
    ("Which animal is called the king of the jungle?", ["lion", "the lion"]),
    ("What is the tallest animal in the world?", ["giraffe", "the giraffe"]),
    ("What sweet substance do bees make?", ["honey"]),
    ("Which bird is a common symbol of peace?", ["dove", "the dove", "white dove"]),
    ("What is the largest ocean on Earth?", ["Pacific", "Pacific Ocean"]),
    ("What is the longest river in Africa?", ["Nile", "the Nile", "Nile River"]),
    ("What is the highest mountain in the world?", ["Mount Everest", "Everest"]),
    ("On which continent is Egypt mainly located?", ["Africa"]),
    ("What is the largest hot desert in the world?", ["Sahara", "Sahara Desert"]),
    ("How many continents are there?", ["7", "seven"]),
    ("Which is the largest country in the world by area?", ["Russia"]),
    ("In which country are the pyramids of Giza?", ["Egypt"]),
    ("In which city is the Eiffel Tower?", ["Paris"]),
    ("In which country is the Taj Mahal?", ["India"]),
    ("Which river flows through London?", ["Thames", "River Thames", "the Thames"]),
    ("What is the smallest continent?", ["Australia", "Oceania"]),
    ("How many days are in a leap year?", ["366"]),
    ("How many minutes are in an hour?", ["60", "sixty"]),
    ("How many hours are in a day?", ["24"]),
    ("How many days are in a week?", ["7", "seven"]),
    ("How many months of the year have 31 days?", ["7", "seven"]),
    ("How many centimetres are in a metre?", ["100"]),
    ("How many grams are in a kilogram?", ["1000", "1,000"]),
    ("How many sides does a hexagon have?", ["6", "six"]),
    ("How many sides does a triangle have?", ["3", "three"]),
    ("Who was the first President of the United States?", ["George Washington", "Washington"]),
    ("In which year did World War II end?", ["1945"]),
    ("In which year did humans first land on the Moon?", ["1969"]),
    ("Who was the first person to walk on the Moon?", ["Neil Armstrong", "Armstrong"]),
    ("In which year did the Titanic sink?", ["1912"]),
    ("Who discovered penicillin?", ["Alexander Fleming", "Fleming"]),
    ("Who is credited with inventing the telephone?", ["Alexander Graham Bell", "Graham Bell", "Bell"]),
    ("Who was the first woman to win a Nobel Prize?", ["Marie Curie", "Curie", "Marie Skłodowska-Curie"]),
    ("In which year did the Berlin Wall fall?", ["1989"]),
    ("Who is called the Father of the Nation in India?", ["Mahatma Gandhi", "Gandhi", "Mohandas Gandhi"]),
    ("What is the official language of Brazil?", ["Portuguese"]),
    ("What is the currency of Japan?", ["yen", "Japanese yen", "JPY"]),
    ("What is the currency of the United Kingdom?", ["pound sterling", "pound", "pounds", "GBP", "sterling"]),
    ("How many players does a football (soccer) team have on the field?", ["11", "eleven"]),
    ("How many players does a basketball team have on the court?", ["5", "five"]),
    ("In which sport do players perform a slam dunk?", ["basketball"]),
    ("How many rings are on the Olympic flag?", ["5", "five"]),
    ("What colour do you get by mixing blue and yellow?", ["green"]),
    ("What colour do you get by mixing red and white?", ["pink"]),
    ("What is the plural of mouse?", ["mice"]),
    ("How many letters are in the English alphabet?", ["26"]),
    ("What is the first letter of the Greek alphabet?", ["alpha"]),
    ("Which musical instrument usually has 88 keys?", ["piano", "the piano"]),
    ("Which fruit is the main ingredient of guacamole?", ["avocado", "avocados"]),
    ("What is the main ingredient of hummus?", ["chickpeas", "chickpea", "garbanzo beans"]),
    ("Which vitamin does the skin make from sunlight?", ["vitamin D", "D", "vitamin D3"]),
    ("Which organ pumps blood around the body?", ["heart", "the heart"]),
    ("What is frozen water called?", ["ice"]),
    ("What is the longest bone in the human body?", ["femur", "thigh bone", "thighbone"]),
    ("How many teeth does an adult human usually have?", ["32"]),
    ("What is the main language spoken in Mexico?", ["Spanish"]),
]

SUMS: list[tuple[str, str]] = [
    ("What is 17 times 23?", "391"),
    ("What is 12 plus 15?", "27"),
    ("What is 100 divided by 4?", "25"),
    ("What is 9 squared?", "81"),
    ("What is the square root of 144?", "12"),
    ("What is 15% of 200?", "30"),
    ("What is 7 x 8?", "56"),
    ("What is 1000 minus 357?", "643"),
    ("What is 25 times 4?", "100"),
    ("What is 3 cubed?", "27"),
    ("What is half of 86?", "43"),
    ("What is 48 divided by 6?", "8"),
    ("What is 123 + 456?", "579"),
    ("What is 2 to the power of 10?", "1024"),
    ("What is 11 times 11?", "121"),
    ("What is 90 minus 37?", "53"),
    ("What is 6 times 7?", "42"),
    ("What is 144 divided by 12?", "12"),
    ("What is 20% of 150?", "30"),
    ("What is 5 factorial?", "120"),
    ("What is 999 plus 1?", "1000"),
    ("What is 13 times 3?", "39"),
    ("What is the square root of 81?", "9"),
    ("How many seconds are in an hour?", "3600"),
    ("How many minutes are in a day?", "1440"),
    ("What is 250 divided by 5?", "50"),
    ("What is 18 plus 27?", "45"),
    ("What is 64 divided by 8?", "8"),
    ("What is 3.5 times 2?", "7"),
    ("What is one third of 99?", "33"),
    ("What is 72 minus 19?", "53"),
    ("What is 15 times 15?", "225"),
    ("What is 7 + 8 * 2?", "23"),
    ("What is 1.5 plus 2.25?", "3.75"),
    ("What is 40% of 80?", "32"),
    ("What is 365 times 2?", "730"),
    ("What is 1/4 as a decimal?", "0.25"),
    ("What is 30 times 30?", "900"),
    ("What is 81 divided by 9?", "9"),
    ("How many days are in 3 weeks?", "21"),
    ("If I have 10 apples and eat 3, how many are left?", "7"),
    ("What is 200 minus 75?", "125"),
    ("What is 8 cubed?", "512"),
    ("What is 45 plus 55?", "100"),
    ("What is 12 times 12?", "144"),
    ("What is 1,000 divided by 8?", "125"),
    ("What is 7 squared plus 1?", "50"),
    ("What is 2.5 times 4?", "10"),
    ("What is 17 plus 26?", "43"),
    ("What is 500 times 3?", "1500"),
    ("What is 33 divided by 3?", "11"),
    ("What is 16 times 5?", "80"),
    ("What is 19 times 2?", "38"),
    ("What is 1 plus 1?", "2"),
    ("What is 10 times 10?", "100"),
]


def build() -> list[dict]:
    rng = random.Random(1207)
    facts = [(q, g, "fact") for q, g in FACTS]
    sums = [(q, [a], "math") for q, a in SUMS]
    rng.shuffle(facts)
    rng.shuffle(sums)
    items = []
    for group, n_practice in ((facts, 110), (sums, 40)):
        for i, (q, gold, cat) in enumerate(group):
            items.append(
                {
                    "id": f"easy-{cat}-{len(items) + 1:03d}",
                    "category": cat,
                    "query": q,
                    "gold": gold,
                    "source": SOURCE,
                    "split": "easy" if i < n_practice else "easy_test",
                }
            )
    return items


def main() -> None:
    have = {json.loads(ln)["id"] for ln in QUERIES.read_text(encoding="utf-8").splitlines() if ln}
    new = [it for it in build() if it["id"] not in have]
    with QUERIES.open("a", encoding="utf-8", newline="\n") as f:
        for it in new:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"appended {len(new)} easy questions to {QUERIES}")


if __name__ == "__main__":
    main()
