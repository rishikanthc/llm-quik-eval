"""Retrieval eval category — tests the model's ability to find specific information in context."""

import json

from categories.base import EvalCategory, EvalTask
from grammars import json_answer_string
from models import TaskScore
from scorers import score_json_answer_string

SYSTEM_PROMPT = (
    "You are a helpful assistant that answers questions based on the provided context. "
    "Respond with valid JSON in the format {\"answer\": \"<your answer>\"}. "
    "Use only information from the given text."
)


class RetrievalCategory(EvalCategory):
    def __init__(self):
        self.name = "retrieval"
        self.description = (
            "Tests the model's ability to locate and extract specific factual "
            "information from provided passages, ranging from simple single-paragraph "
            "lookups to multi-paragraph contexts with distractors."
        )

    def get_tasks(self) -> list[EvalTask]:
        return [
            # 1 — Simple: single fact from a short company bio
            EvalTask(
                name="company_founded_year",
                prompt=(
                    "Read the following passage and answer the question.\n\n"
                    "Passage: Meridian Technologies was founded in 2003 by Sarah Chen "
                    "in Austin, Texas. The company started as a small consulting firm "
                    "with just five employees and has since grown into a multinational "
                    "corporation with over 12,000 staff across 30 countries. Meridian "
                    "specializes in cloud infrastructure and enterprise security solutions.\n\n"
                    "Question: What year was Meridian Technologies founded?"
                ),
                expected_output='{"answer": "2003"}',
                system_prompt=SYSTEM_PROMPT,
                metadata={"expected": "2003"},
            ),
            # 2 — Medium: numeric detail from a medical note
            EvalTask(
                name="patient_blood_pressure",
                prompt=(
                    "Read the following passage and answer the question.\n\n"
                    "Passage: Patient James Rivera, age 58, presented to the clinic on "
                    "March 14 with complaints of intermittent dizziness and fatigue over "
                    "the past two weeks. Vital signs upon examination: heart rate 82 bpm, "
                    "blood pressure 148/92 mmHg, respiratory rate 16 breaths per minute, "
                    "temperature 98.4 degrees Fahrenheit. The patient has a history of "
                    "type 2 diabetes managed with metformin and reports compliance with "
                    "his medication schedule.\n\n"
                    "Question: What was the patient's blood pressure reading?"
                ),
                expected_output='{"answer": "148/92 mmHg"}',
                system_prompt=SYSTEM_PROMPT,
                metadata={"expected": "148/92 mmHg"},
            ),
            # 3 — Hard: nested detail from a sports history passage
            EvalTask(
                name="championship_winner_season_three",
                prompt=(
                    "Read the following passage and answer the question.\n\n"
                    "Passage: The Continental Basketball League was established in 2015 "
                    "with eight founding teams. In its inaugural season, the Riverside "
                    "Hawks dominated the playoffs and claimed the championship title. "
                    "The second season saw an upset victory by the Lakewood Bears, who "
                    "defeated the heavily favored Hawks in a thrilling seven-game series. "
                    "The third season belonged to the Westfield Cougars, who finished the "
                    "regular season with a league-best 54-10 record and swept the finals "
                    "against the Summit City Eagles. In the fourth season, the Hawks "
                    "reclaimed the title with a roster rebuilt around rookie phenom Marcus Grant.\n\n"
                    "Question: Which team won the championship in the third season?"
                ),
                expected_output='{"answer": "Westfield Cougars"}',
                system_prompt=SYSTEM_PROMPT,
                metadata={"expected": "Westfield Cougars"},
            ),
            # 4 — Specific name extraction from a longer passage
            EvalTask(
                name="project_lead_name",
                prompt=(
                    "Read the following passage and answer the question.\n\n"
                    "Passage: The Greenfield Urban Renewal Initiative was announced by "
                    "Mayor Diana Hartwell in January 2021. The city council allocated "
                    "45 million dollars over five years for the project. Dr. Robert Tanaka "
                    "was appointed as the project lead, bringing 20 years of urban planning "
                    "experience from his previous role at the Portland Development Commission. "
                    "His deputy, Angela Morrison, oversees community engagement and public "
                    "consultations. The initiative's first phase focuses on converting "
                    "three abandoned industrial sites into mixed-use developments with "
                    "affordable housing and green spaces.\n\n"
                    "Question: Who was appointed as the project lead for the Greenfield "
                    "Urban Renewal Initiative?"
                ),
                expected_output='{"answer": "Dr. Robert Tanaka"}',
                system_prompt=SYSTEM_PROMPT,
                metadata={"expected": "Dr. Robert Tanaka"},
            ),
            # 5 — Numeric detail buried in multi-sentence context
            EvalTask(
                name="satellite_orbit_altitude",
                prompt=(
                    "Read the following passage and answer the question.\n\n"
                    "Passage: NovaStar Aerospace successfully launched its EOS-7 Earth "
                    "observation satellite on September 22, 2024, from the Kourou Space "
                    "Centre in French Guiana. The satellite, weighing approximately 2,400 "
                    "kilograms, was carried into orbit by a Vega-C rocket. EOS-7 operates "
                    "in a sun-synchronous orbit at an altitude of 685 kilometers, completing "
                    "one full orbit of the Earth every 98 minutes. The satellite carries a "
                    "multispectral imaging system with a ground resolution of 1.5 meters "
                    "and a synthetic aperture radar for all-weather observation capabilities.\n\n"
                    "Question: At what altitude does the EOS-7 satellite orbit?"
                ),
                expected_output='{"answer": "685 kilometers"}',
                system_prompt=SYSTEM_PROMPT,
                metadata={"expected": "685 kilometers"},
            ),
            # 6 — Two-paragraph passage, answer in second paragraph
            EvalTask(
                name="ingredient_allergy_warning",
                prompt=(
                    "Read the following passage and answer the question.\n\n"
                    "Passage: GreenBite Foods launched its new line of plant-based protein "
                    "bars in March 2024. The bars come in four flavors: Dark Chocolate Mint, "
                    "Peanut Butter Crunch, Vanilla Almond, and Tropical Mango. Each bar "
                    "contains 20 grams of protein derived from pea and brown rice sources "
                    "and is sweetened with monk fruit extract.\n\n"
                    "The product packaging carries allergen warnings for tree nuts, peanuts, "
                    "and soy. The bars are manufactured in a facility that also processes "
                    "wheat and dairy products. The company's quality assurance manager, "
                    "Lisa Patel, confirmed that all products undergo third-party testing "
                    "for allergen cross-contamination before distribution.\n\n"
                    "Question: What allergens are listed in the warning on the product packaging?"
                ),
                expected_output='{"answer": "tree nuts, peanuts, and soy"}',
                system_prompt=SYSTEM_PROMPT,
                metadata={"expected": "tree nuts, peanuts, and soy"},
            ),
            # 7 — Multi-paragraph with distractors, specific date needed
            EvalTask(
                name="treaty_signing_date",
                prompt=(
                    "Read the following passage and answer the question.\n\n"
                    "Passage: Negotiations between the Republic of Ardenia and the "
                    "Federation of Belvara over disputed fishing rights in the Coral "
                    "Strait began in June 2019. The initial round of talks, held in "
                    "Geneva, ended without agreement after three weeks. A second round "
                    "commenced in October 2019 in Singapore, but was suspended in "
                    "December due to a diplomatic incident involving the detention of "
                    "Ardenian fishermen.\n\n"
                    "Talks resumed in April 2020 under the mediation of Ambassador "
                    "Yuki Nakamura of Japan. After fourteen months of intermittent "
                    "negotiations, the two nations signed the Coral Strait Maritime "
                    "Accord on June 17, 2021, in Wellington, New Zealand. The accord "
                    "established a joint management zone and set catch quotas for both "
                    "nations.\n\n"
                    "Implementation of the accord began on January 1, 2022, with both "
                    "nations deploying joint patrol vessels. By mid-2023, fish stocks "
                    "in the Coral Strait had recovered by an estimated 30 percent.\n\n"
                    "Question: On what date was the Coral Strait Maritime Accord signed?"
                ),
                expected_output='{"answer": "June 17, 2021"}',
                system_prompt=SYSTEM_PROMPT,
                metadata={"expected": "June 17, 2021"},
            ),
            # 8 — Technical passage, specific measurement
            EvalTask(
                name="battery_capacity",
                prompt=(
                    "Read the following passage and answer the question.\n\n"
                    "Passage: Voltaire Energy Systems unveiled its next-generation solid-state "
                    "battery technology at the International Energy Storage Conference in Munich. "
                    "The VS-500 cell utilizes a lithium-lanthanum-zirconium oxide electrolyte "
                    "and achieves an energy density of 450 watt-hours per kilogram, roughly "
                    "double that of conventional lithium-ion cells. Each individual cell has a "
                    "nominal voltage of 3.8 volts and a capacity of 120 ampere-hours.\n\n"
                    "The company's CTO, Dr. Henrik Larsson, explained that the cells can be "
                    "charged from 10 percent to 80 percent state of charge in just 12 minutes "
                    "using a proprietary fast-charging protocol. Cycle life testing has "
                    "demonstrated over 5,000 charge-discharge cycles with less than 10 percent "
                    "capacity degradation. Mass production is planned for Q3 2025 at the "
                    "company's new gigafactory in Gothenburg, Sweden.\n\n"
                    "Question: What is the capacity of each individual VS-500 cell?"
                ),
                expected_output='{"answer": "120 ampere-hours"}',
                system_prompt=SYSTEM_PROMPT,
                metadata={"expected": "120 ampere-hours"},
            ),
            # 9 — Dense multi-paragraph, answer requires distinguishing similar entities
            EvalTask(
                name="second_expedition_leader",
                prompt=(
                    "Read the following passage and answer the question.\n\n"
                    "Passage: The Thornfield Archaeological Society has conducted three "
                    "major expeditions to the ruins of Khal Meren in central Mongolia. "
                    "The first expedition in 2016 was led by Professor Alan Whitfield "
                    "and focused on mapping the outer fortifications. The team of 14 "
                    "researchers spent six weeks on site and catalogued over 2,000 "
                    "pottery fragments.\n\n"
                    "The second expedition, launched in 2018 under the direction of "
                    "Dr. Priya Mehta, concentrated on excavating the central palace "
                    "complex. This expedition made the landmark discovery of a sealed "
                    "burial chamber containing bronze ceremonial vessels and jade "
                    "ornaments dating to approximately 800 BCE.\n\n"
                    "The third expedition in 2022 was a joint effort led by Dr. Mehta "
                    "and Professor Chen Wei from Beijing University. This team used "
                    "ground-penetrating radar to identify an extensive underground tunnel "
                    "network beneath the palace, suggesting the site was significantly "
                    "larger than previously estimated. Funding for a fourth expedition "
                    "in 2025 has been secured from the National Geographic Society.\n\n"
                    "Question: Who led the second expedition to Khal Meren?"
                ),
                expected_output='{"answer": "Dr. Priya Mehta"}',
                system_prompt=SYSTEM_PROMPT,
                metadata={"expected": "Dr. Priya Mehta"},
            ),
            # 10 — Long four-paragraph passage, answer buried in third paragraph
            EvalTask(
                name="river_crossing_bridge_length",
                prompt=(
                    "Read the following passage and answer the question.\n\n"
                    "Passage: The Karston River Basin Development Authority announced "
                    "a comprehensive infrastructure plan in 2020 to improve connectivity "
                    "between the northern and southern districts of Harlow County. The "
                    "plan includes upgrades to 340 kilometers of regional roads, "
                    "construction of two new railway stations, and the replacement of "
                    "several aging bridges.\n\n"
                    "The most ambitious component of the plan is the new Millbrook "
                    "Crossing, a cable-stayed bridge that will span the Karston River "
                    "at its widest point near the town of Millbrook. Chief Engineer "
                    "Sandra Voss presented the design at a public hearing in February "
                    "2021. The bridge will feature four traffic lanes, two dedicated "
                    "bicycle lanes, and pedestrian walkways on both sides.\n\n"
                    "The Millbrook Crossing will have a total length of 1,247 meters "
                    "with a main span of 580 meters between the two pylons. Each pylon "
                    "will rise 165 meters above the waterline. Construction is expected "
                    "to take approximately four years, with completion targeted for "
                    "late 2027. The estimated cost is 890 million dollars, funded through "
                    "a combination of federal grants and municipal bonds.\n\n"
                    "Environmental impact assessments were completed in 2022, and "
                    "construction began in March 2023. As of January 2025, the southern "
                    "pylon foundation has been completed, and work on the northern pylon "
                    "is approximately 60 percent finished. The project remains on schedule "
                    "and within budget.\n\n"
                    "Question: What is the total length of the Millbrook Crossing bridge?"
                ),
                expected_output='{"answer": "1,247 meters"}',
                system_prompt=SYSTEM_PROMPT,
                metadata={"expected": "1,247 meters"},
            ),
        ]

    def gbnf_grammar(self, task: EvalTask) -> str:
        return json_answer_string()

    def score(self, task: EvalTask, response: str) -> TaskScore:
        return score_json_answer_string(response, task.metadata["expected"])
