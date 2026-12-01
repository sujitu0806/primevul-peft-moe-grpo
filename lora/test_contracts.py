import unittest

from lora.contracts import (
    CWE_TASK,
    DETECTION_TASK,
    REPAIR_TASK,
    build_messages,
    detection_target,
    normalize_cwes,
    parse_cwe,
    parse_verdict,
    single_cwe,
)


class ContractTests(unittest.TestCase):
    def test_cwe_normalization_and_strict_single_label(self):
        self.assertEqual(normalize_cwes(["cwe 079", "CWE-89", "CWE-79"]), ["CWE-79", "CWE-89"])
        self.assertEqual(single_cwe("CWE_787"), "CWE-787")
        self.assertIsNone(single_cwe(["CWE-79", "CWE-89"]))
        self.assertIsNone(single_cwe(None))

    def test_strict_output_parsers(self):
        self.assertEqual(parse_verdict(" YES\n"), 1)
        self.assertEqual(parse_verdict("no"), 0)
        self.assertIsNone(parse_verdict("VERDICT: YES"))
        self.assertEqual(parse_cwe("cwe-119"), "CWE-119")
        self.assertEqual(parse_cwe("CWE-079"), "CWE-79")
        self.assertIsNone(parse_cwe("The answer is CWE-119"))

    def test_task_prompts_do_not_include_targets(self):
        func = "int f(void) { return 0; }"
        detection = build_messages(DETECTION_TASK, func)
        cwe = build_messages(CWE_TASK, func)
        repair = build_messages(REPAIR_TASK, func, cwe="CWE-119")
        self.assertEqual([message["role"] for message in detection], ["system", "user"])
        self.assertIn(func, detection[-1]["content"])
        self.assertNotIn("CWE-119", cwe[-1]["content"])
        self.assertIn("CWE-119", repair[-1]["content"])

    def test_assistant_target_is_explicit(self):
        messages = build_messages(
            DETECTION_TASK,
            "int f(void) { return 0; }",
            include_assistant=True,
            target=detection_target(0),
        )
        self.assertEqual(messages[-1], {"role": "assistant", "content": "NO"})
        with self.assertRaises(ValueError):
            build_messages(DETECTION_TASK, "int f(void) { return 0; }", include_assistant=True)


if __name__ == "__main__":
    unittest.main()
