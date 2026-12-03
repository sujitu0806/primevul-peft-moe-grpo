import unittest

from adversary.rewards import AttackerOutcome, attacker_reward, defender_reward


class RewardTests(unittest.TestCase):
    def test_attacker_ladder(self):
        self.assertEqual(attacker_reward(AttackerOutcome(False, False, False, None)), -1.0)
        self.assertEqual(attacker_reward(AttackerOutcome(True, False, False, None)), -1.0)
        self.assertEqual(attacker_reward(AttackerOutcome(True, True, False, None)), -0.5)
        self.assertEqual(attacker_reward(AttackerOutcome(True, True, True, True)), 0.5)
        self.assertEqual(attacker_reward(AttackerOutcome(True, True, True, False)), 1.5)

    def test_defender_binary(self):
        self.assertEqual(defender_reward(prediction_vulnerable=True, label_vulnerable=True), 1.0)
        self.assertEqual(defender_reward(prediction_vulnerable=False, label_vulnerable=True), -1.0)


if __name__ == "__main__":
    unittest.main()
