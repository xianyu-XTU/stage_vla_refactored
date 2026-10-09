import unittest

from orchestration import TaskPlanner
from task import ACTION_SEQUENCE


class PlannerTests(unittest.TestCase):
    def test_single_relation_expands_to_eight_actions(self):
        prepared = TaskPlanner().prepare(
            "把红色方块放到蓝色方块上",
            ("cube_1", "cube_2", "cube_3"),
        )
        self.assertEqual(prepared.action_names, ACTION_SEQUENCE)
        self.assertEqual(len(prepared.tokens), 8)

    def test_stack_chain_is_ordered_from_bottom_up(self):
        prepared = TaskPlanner().prepare(
            "STACK_CHAIN(cube_2>cube_1,cube_3>cube_2)",
            ("cube_1", "cube_2", "cube_3"),
        )
        relations = prepared.plan.execution_relations
        self.assertEqual(relations[0].object_label, "cube_2")
        self.assertEqual(relations[1].object_label, "cube_3")
        self.assertEqual(len(prepared.tokens), 16)


if __name__ == "__main__":
    unittest.main()

