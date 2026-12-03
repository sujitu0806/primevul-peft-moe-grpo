import unittest

from adversary.cwe_set import ALLOWLIST, sample_cwe, target_hit


class CweSetTests(unittest.TestCase):
    def test_allowlist_nonempty(self):
        self.assertGreaterEqual(len(ALLOWLIST), 10)
        self.assertIn("CWE-476", ALLOWLIST)
        self.assertIn("CWE-134", ALLOWLIST)

    def test_target_hit_aliases(self):
        self.assertTrue(target_hit("CWE-119", ["CWE-787"]))
        self.assertFalse(target_hit("CWE-476", ["CWE-798"]))

    def test_sample(self):
        import random
        values = {sample_cwe(random.Random(0)) for _ in range(20)}
        self.assertTrue(values <= set(ALLOWLIST))


if __name__ == "__main__":
    unittest.main()
