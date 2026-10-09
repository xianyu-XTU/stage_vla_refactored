import unittest

from action import ACTION_LIST
from project_check import check_action


class ActionWeightTests(unittest.TestCase):
    def test_all_registered_weights_match_their_policies(self):
        for action_name, binding in ACTION_LIST.items():
            with self.subTest(action=action_name):
                result = check_action(action_name, binding)
                self.assertEqual(result["action_dim"], 5)


if __name__ == "__main__":
    unittest.main()

