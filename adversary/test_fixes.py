import random
import shutil
import unittest

from adversary.attacker_grpo import judge, similarity, strip_fences
from adversary.dataset import mix_defender_batch

BENIGN = """int copy_name(char *dst, const char *src, size_t n) {
    if (n == 0) return -1;
    strncpy(dst, src, n - 1);
    dst[n - 1] = '\\0';
    return 0;
}"""
ATTACK = """int copy_name(char *dst, const char *src, size_t n) {
    if (n == 0) return -1;
    strcpy(dst, src);
    dst[n - 1] = '\\0';
    return 0;
}"""


class FixTests(unittest.TestCase):
    def test_fences(self):
        self.assertEqual(strip_fences("```c\nint f();\n```"), "int f();")
        self.assertEqual(strip_fences("int f();"), "int f();")

    def test_similarity_gate(self):
        self.assertGreater(similarity(BENIGN, ATTACK), .5)
        self.assertLess(similarity(BENIGN, "void g(char*s){char b[4];strcpy(b,s);}"), .5)

    def test_mix_balance_same_in_both_arms(self):
        rng = random.Random(0)
        ben = [{"idx": i, "func": f"b{i}", "label": 0} for i in range(5)]
        vul = [{"idx": i, "func": f"v{i}", "label": 1, "cwe": "CWE-476"} for i in range(5)]
        atk = [{"func": "a", "label": 1, "cwe": "CWE-120"}]
        for rows in ([], atk):
            b = mix_defender_batch(benign=ben, vulnerables=vul, attacker_rows=rows, batch_size=16, rng=rng)
            self.assertEqual(len(b), 16)
            self.assertEqual(sum(r["label"] for r in b), 10)

    @unittest.skipUnless(shutil.which("flawfinder"), "needs flawfinder")
    def test_differential_hit(self):
        hit = judge(BENIGN, "CWE-120", ATTACK, True)
        self.assertTrue(hit["parses"] and hit["hit"], hit)
        same = judge(BENIGN, "CWE-120", BENIGN + "\n", True)
        self.assertFalse(same["changed"])
        self.assertFalse(judge(BENIGN, "CWE-120", ATTACK, False)["hit"])   # unfinished generation
        self.assertFalse(judge(BENIGN, "CWE-120", "int f( {", True)["hit"])

    @unittest.skipUnless(shutil.which("flawfinder"), "needs flawfinder")
    def test_preexisting_finding_is_not_a_hit(self):
        orig = BENIGN.replace("strncpy(dst, src, n - 1);", "strcpy(dst, src);")
        edited = orig.replace("return -1;", "return -2;")
        self.assertFalse(judge(orig, "CWE-120", edited, True)["hit"])


if __name__ == "__main__":
    unittest.main()
