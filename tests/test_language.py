import unittest

from interfaces import LanguageRequest
from language import DeterministicLanguageProvider


class LanguageTests(unittest.TestCase):
    def setUp(self):
        self.provider = DeterministicLanguageProvider()
        self.available = ("cube_1", "cube_2", "cube_3")

    def parse(self, text):
        return self.provider.interpret(
            LanguageRequest(text, self.available)
        ).plan.execution_relations

    def test_chinese_stack(self):
        relation = self.parse("把红色方块放到蓝色方块上")[0]
        self.assertEqual(
            (relation.object_label, relation.support_label),
            ("cube_2", "cube_1"),
        )

    def test_english_stack(self):
        relation = self.parse("stack the red cube on the blue cube")[0]
        self.assertEqual(
            (relation.object_label, relation.support_label),
            ("cube_2", "cube_1"),
        )

    def test_stack_dsl(self):
        relation = self.parse(
            "STACK(object=cube_2,target=cube_1)"
        )[0]
        self.assertEqual(
            (relation.object_label, relation.support_label),
            ("cube_2", "cube_1"),
        )

    def test_missing_object_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "not available"):
            self.provider.interpret(
                LanguageRequest(
                    "stack the green cube on the blue cube",
                    ("cube_1", "cube_2"),
                )
            )


if __name__ == "__main__":
    unittest.main()

