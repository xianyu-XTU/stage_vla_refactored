import re
import unicodedata

from interfaces import (
    LanguageRequest,
    LanguageResult,
    PlacementMode,
    StackRelation,
    TaskPlan,
)


DEFAULT_ALIASES = {
    "cracker box": "cracker_box",
    "cracker_box": "cracker_box",
    "sugar box": "sugar_box",
    "sugar_box": "sugar_box",
    "tomato soup can": "tomato_soup_can",
    "tomato_soup_can": "tomato_soup_can",
    "mustard bottle": "mustard_bottle",
    "mustard_bottle": "mustard_bottle",
    "red cube": "cube_2",
    "red_cube": "cube_2",
    "red block": "cube_2",
    "红方块": "cube_2",
    "红色方块": "cube_2",
    "blue cube": "cube_1",
    "blue_cube": "cube_1",
    "blue block": "cube_1",
    "蓝方块": "cube_1",
    "蓝色方块": "cube_1",
    "green cube": "cube_3",
    "green_cube": "cube_3",
    "green block": "cube_3",
    "绿方块": "cube_3",
    "绿色方块": "cube_3",
    "cube 1": "cube_1",
    "cube 2": "cube_2",
    "cube 3": "cube_3",
    "方块1": "cube_1",
    "方块2": "cube_2",
    "方块3": "cube_3",
}


def _phrase_key(value: str) -> str:
    value = unicodedata.normalize("NFKC", value).strip().lower()
    value = re.sub(r"\s+", " ", value)
    return value.strip(" ,，。.!！")


def _split_clauses(text: str) -> tuple[str, ...]:
    normalized = unicodedata.normalize("NFKC", text).strip()
    chain = re.fullmatch(r"STACK_CHAIN\((.+)\)", normalized, re.IGNORECASE)
    if chain:
        return tuple(
            part.strip()
            for part in chain.group(1).split(",")
            if part.strip()
        )

    if re.match(r"^(?:STACK|PLACE_INSIDE)\(", normalized, re.IGNORECASE):
        return (normalized,)

    parts = re.split(
        r"(?:\s*(?:;|；)\s*|\s*,\s*(?=(?:then\s+|接着|然后))|"
        r"\s+(?:then|and then)\s+|(?:然后|接着|随后))",
        normalized,
        flags=re.IGNORECASE,
    )
    return tuple(part.strip(" ,，。") for part in parts if part.strip(" ,，。"))


class DeterministicLanguageProvider:
    name = "deterministic"

    def __init__(self, aliases=None) -> None:
        self.aliases = {
            _phrase_key(alias): str(label).strip().lower()
            for alias, label in DEFAULT_ALIASES.items()
        }
        for alias, label in (aliases or {}).items():
            alias_key = _phrase_key(alias)
            label_value = str(label).strip().lower()
            if not alias_key or not label_value:
                raise ValueError("Language aliases cannot be empty")
            self.aliases[alias_key] = label_value

    def _resolve(self, phrase: str, available: tuple[str, ...]) -> str:
        cleaned = _phrase_key(phrase)
        cleaned = re.sub(r"^(?:the|a|an)\s+", "", cleaned)
        cleaned = re.sub(r"(?:的)?(?:上面|上方|顶部|顶上)$", "", cleaned)
        cleaned = cleaned.strip()
        label = self.aliases.get(cleaned, cleaned.replace(" ", "_"))

        if not re.fullmatch(r"[a-z][a-z0-9_-]*", label):
            raise ValueError(f"Unknown object phrase: {phrase!r}")
        if available and label not in available:
            raise ValueError(f"Object {label!r} is not available in the scene")
        return label

    @staticmethod
    def _parse_clause(clause: str):
        match = re.fullmatch(
            r"STACK\(\s*object\s*=\s*([^,]+),\s*target\s*=\s*([^)]+)\)",
            clause,
            re.IGNORECASE,
        )
        if match:
            return match.group(1), match.group(2), PlacementMode.ON_TOP

        match = re.fullmatch(
            r"STACK\(\s*([^,]+),\s*([^)]+)\)",
            clause,
            re.IGNORECASE,
        )
        if match:
            return match.group(1), match.group(2), PlacementMode.ON_TOP

        match = re.fullmatch(
            r"PLACE_INSIDE\(\s*object\s*=\s*([^,]+),\s*target\s*=\s*([^)]+)\)",
            clause,
            re.IGNORECASE,
        )
        if match:
            return match.group(1), match.group(2), PlacementMode.INSIDE

        match = re.fullmatch(r"([^>]+)>([^>]+)", clause)
        if match:
            return match.group(1), match.group(2), PlacementMode.ON_TOP

        match = re.fullmatch(
            r"(?:stack|put|place)\s+(.+?)\s+(?:on|on top of|onto)\s+(.+)",
            clause,
            re.IGNORECASE,
        )
        if match:
            return match.group(1), match.group(2), PlacementMode.ON_TOP

        match = re.fullmatch(
            r"(?:put|place)\s+(.+?)\s+(?:in|inside|into)\s+(.+)",
            clause,
            re.IGNORECASE,
        )
        if match:
            return match.group(1), match.group(2), PlacementMode.INSIDE

        match = re.fullmatch(
            r"(?:先)?(?:把)?(.+?)(?:放到|放在|叠放到|堆叠到)(.+?)(?:的)?(?:上|上面|顶部)",
            clause,
        )
        if match:
            return match.group(1), match.group(2), PlacementMode.ON_TOP

        return None

    def interpret(self, request: LanguageRequest) -> LanguageResult:
        relations = []
        for clause in _split_clauses(request.text):
            parsed = self._parse_clause(clause)
            if parsed is None:
                raise ValueError(
                    "Instruction must describe stacking, for example: "
                    "'把红色方块放到蓝色方块上' or "
                    "'STACK(object=cube_2,target=cube_1)'"
                )
            object_phrase, support_phrase, placement_mode = parsed
            relations.append(
                StackRelation(
                    self._resolve(
                        object_phrase,
                        request.available_object_labels,
                    ),
                    self._resolve(
                        support_phrase,
                        request.available_object_labels,
                    ),
                    placement_mode,
                )
            )

        plan = TaskPlan(tuple(relations), source_text=request.text)
        return LanguageResult(
            plan=plan,
            provider=self.name,
            diagnostics={"relation_count": len(relations), "learned": False},
        )

