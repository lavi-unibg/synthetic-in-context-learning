"""Adapter to convert CLEVR VQA dataset outputs into the project's standardized task format."""

import json
import random
from pathlib import Path
from typing import Any, Dict, List

from vlmsa.log import logger


class ClevrTaskAdapter:
    """Converts native CLEVR scenes/questions into standardized JSON tasks."""

    # Distractor pools, from the CLEVR attribute values
    ATTRIBUTE_POOLS = {
        "color": ["gray", "red", "blue", "green", "yellow", "pink", "cyan", "brown","purple"],
        "shape": ["cube", "sphere", "cylinder"],
        "material": ["rubber", "metal"],
        "size": ["large", "small"],
        "relation": ["left", "right", "behind", "front", "above", "below"],
        "boolean": ["yes", "no"],
        "confirmation": ["true", "false"],
    }

    def __init__(self, source_name: str = "clevr"):
        self.source_name = source_name

    def _infer_attribute_type(self, answer: str) -> str:
        """Determines the attribute pool based on the correct answer string."""
        ans_lower = str(answer).lower()
        
        for attr_type, values in self.ATTRIBUTE_POOLS.items():
            if ans_lower in values:
                return attr_type
        
        if ans_lower.isdigit():
            return "number"
            
        return "generic"

    def _generate_options(self, correct_answer: str) -> Dict[str, str]:
        """Shuffles the correct answer with up to 3 distractors of the same kind into options A-D.

        Answers that match no known pool (e.g. object names) get no distractors.
        """
        ans_str = str(correct_answer).lower()
        attr_type = self._infer_attribute_type(ans_str)
        
        distractors = []
        if attr_type in self.ATTRIBUTE_POOLS:
            pool = [item for item in self.ATTRIBUTE_POOLS[attr_type] if item != ans_str]
            distractors = random.sample(pool, min(3, len(pool)))
        elif attr_type == "number":
            pool = [str(n) for n in range(11) if str(n) != ans_str]
            distractors = random.sample(pool, 3)

        candidates = [ans_str] + distractors
        random.shuffle(candidates)

        letters = ["A", "B", "C", "D"]
        options = {letters[i]: candidates[i] for i in range(len(candidates))}
        return options

    def map_to_question_type(self, question_item: dict) -> str:
        """Maps a CLEVR question to one of the project's question types by keyword.

        Falls back to the template name (without ``.json``) when no keyword matches. The order of the
        checks matters: e.g. "What color is the object to the left..." must be ``color``, not
        ``relative_position``.
        """
        question = question_item.get("question", "").strip().lower()
        template_filename = str(question_item.get("template_filename", "")).strip().lower()
        clean_template_name = template_filename.removesuffix(".json")
        logger.debug(f"Mapping question: '{question}' with template: '{clean_template_name}'")

        if any(p in question for p in ["what color", "what is the color", "same color"]):
            return "color"

        if any(p in question for p in ["how many", "number of", "are there more", "fewer", "equal number"]):
            return "count"

        if any(p in question for p in ["where is", "location of", "position of", "focal position"]):
            return "focal_position"

        if any(p in question for p in ["facing", "perspective", "intrinsic", "viewpoint"]):
            return "intrinsic_perspective"

        if any(p in question for p in ["relative position", "spatial relation", "where is ... relative", "relative", "relate", "spatial", "behind", "in front", "left", "right"]):
            return "relative_position"

        return clean_template_name if clean_template_name else "unknown"

    def convert_questions_file(
        self,
        clevr_questions_json: str,
        image_dir_path: str,
        output_tasks_json: str,
    ) -> List[Dict[str, Any]]:
        """Converts a CLEVR questions file into ``output_tasks_json`` (project task format)."""
        with open(clevr_questions_json, "r", encoding="utf-8") as f:
            data = json.load(f)

        questions = data.get("questions", [])
        standardized_tasks = []

        for idx, q in enumerate(questions):
            image_filename = q.get("image_filename", f"CLEVR_{q['image_index']:06d}.png")
            full_image_path = (Path(image_dir_path) / image_filename).as_posix()
            raw_answer = str(q["answer"])
            options = self._generate_options(raw_answer)
            answer_letter = next(letter for letter, val in options.items() if val == raw_answer.lower())
            task = {
                "task_id": f"{self.source_name}_{q['image_index']}_{q.get('question_family_index', 'q')}_{idx}",
                "source": self.source_name,
                "image_path": full_image_path,
                "question": q["question"],
                "options": options,
                "answer_letter": answer_letter,
                "answer_text": raw_answer.lower(),
                "question_type": self.map_to_question_type(question_item=q),
                "metadata": {
                    "image_index": q.get("image_index"),
                    "question_family_index": q.get("question_family_index"),
                    "template_filename": q.get("template_filename", ""),
                }
            }
            standardized_tasks.append(task)

        output_path = Path(output_tasks_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(standardized_tasks, f, indent=2)

        return standardized_tasks