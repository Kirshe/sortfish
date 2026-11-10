"""Decision projections preserve learned probabilities and reject new tasks."""

import unittest

from easy_classifiers.decisions import decision_answers, prepare_decision


class DecisionTests(unittest.TestCase):
    def test_binary_polarity_is_explicit_and_independent_of_saved_order(self):
        prediction = {"label": "allow", "probabilities": {"block": 0.2, "allow": 0.8}}
        _, mappings = prepare_decision({"state": "A message", "questions": {
            "safe": {"type": "noul", "criteria": {"true": "allow", "false": "block"}},
            "unsafe": {"type": "noul", "criteria": {"true": "block", "false": "allow"}},
        }}, ["block", "allow"])
        answers = decision_answers(prediction, mappings)
        self.assertEqual(answers["safe"], {"type": "noul", "noul": 0.8})
        self.assertEqual(answers["unsafe"]["noul"], 0.2)
        for labels in [["true", "false"], ["False", "True"], ["No", "Yes"]]:
            _, mappings = prepare_decision({"state": "text", "questions": {"check": {"type": "noul"}}}, labels)
            self.assertIn(mappings["check"][1].lower(), {"true", "yes"})

    def test_score_uses_requested_order_without_changing_saved_distribution(self):
        prediction = {"label": "high", "probabilities": {"high": 0.7, "low": 0.1, "medium": 0.2}}
        _, mappings = prepare_decision({"state": "text", "questions": {
            "priority": {"type": "score", "criteria": ["low", "medium", "high"]},
            "route": {"type": "choice", "criteria": {"medium": None, "high": "Urgent", "low": None}},
        }}, ["high", "low", "medium"])
        answers = decision_answers(prediction, mappings)
        self.assertAlmostEqual(answers["priority"]["score"], 1.6)
        self.assertEqual(answers["priority"]["legend"], {"0": "low", "1": "medium", "2": "high"})
        self.assertEqual(answers["priority"]["probabilities"], {"0": 0.1, "1": 0.2, "2": 0.7})
        self.assertEqual(answers["route"]["probabilities"], prediction["probabilities"])
        self.assertEqual(answers["route"]["choice"], prediction["label"])

    def test_questions_cannot_introduce_untrained_labels_or_silently_change_task(self):
        invalid = [
            {"type": "choice", "criteria": {"allow": None}},
            {"type": "choice", "criteria": {"allow": None, "unknown": None}},
            {"type": "choice", "criteria": {"allow": 1, "block": None}},
            {"type": "score", "criteria": ["allow", "allow"]},
            {"type": "noul"},
            {"type": "noul", "criteria": {"true": "allow", "false": "allow"}},
            {"type": "box"},
            {"type": "noul", "instructions": True},
            {"type": "choice", "criteria": {"allow": None, "block": None}, "model": "other"},
        ]
        for question in invalid:
            with self.subTest(question=question), self.assertRaises(ValueError):
                prepare_decision({"state": "text", "questions": {"check": question}}, ["allow", "block"])

    def test_structured_state_has_documented_deterministic_representation(self):
        payload = {"state": {"z": ["café", 1], "a": "text"}, "questions": {
            "route": {"type": "choice", "criteria": {"yes": None, "no": None}}}}
        text, _ = prepare_decision(payload, ["yes", "no"])
        self.assertEqual(text, '{"a":"text","z":["café",1]}')
        for state in [None, True, 42, " "]:
            with self.subTest(state=state), self.assertRaises(ValueError):
                prepare_decision({**payload, "state": state}, ["yes", "no"])
        with self.assertRaises(ValueError):
            prepare_decision({**payload, "assets": {}}, ["yes", "no"])
