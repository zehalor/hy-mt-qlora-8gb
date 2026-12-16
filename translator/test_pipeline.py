"""Small deterministic tests for the surrounding translation pipeline."""
import unittest
import io
import json
from unittest.mock import patch
from translator import infer, parse_glossary, split_text, translate


class PipelineTests(unittest.TestCase):
    def test_prefers_sentence_boundary_over_later_space(self):
        text = "First complete sentence. Another sentence continues here."
        parts = split_text(text, limit=40)
        self.assertEqual(parts[0][1], "First complete sentence.")
        self.assertEqual("".join(part for _, part in parts), text)

    def test_split_preserves_all_source_characters(self):
        text = ("The cost is 128.50 yuan. 请保留这个段落。" * 80) + "\n\n尾段\n"
        parts = split_text(text)
        self.assertEqual("".join(value for _, value in parts), text)
        self.assertTrue(all(len(value) <= 900 for flag, value in parts if flag))

    def test_blank_lines_survive_translation(self):
        with patch("translator.infer", return_value=("译文", {"completion_tokens": 2})):
            events = list(translate("First.\n\nSecond.\n", "en", "zh"))
        self.assertEqual(events[-1]["text"], "译文\n\n译文\n")
        self.assertEqual(events[-1]["output_tokens"], 4)

    def test_reject_invalid_inputs_before_inference(self):
        for text, source, target in [("", "en", "zh"), ("x", "zh", "zh"),
                                     ("x", "auto", "bad"), ("x"*20001, "en", "zh")]:
            with self.assertRaises(ValueError):
                list(translate(text, source, target))

    def test_glossary_validation(self):
        self.assertEqual(parse_glossary("类脑计算=brain-inspired computing"),
                         [("类脑计算", "brain-inspired computing")])
        with self.assertRaises(ValueError):
            parse_glossary("没有分隔符")

    def test_adapter_is_explicit_and_language_scoped(self):
        with patch("translator.infer", return_value=("output", {})) as inference:
            list(translate("测试", "zh", "en", mode="general"))
            self.assertEqual(inference.call_args.kwargs["mode"], "general")
            list(translate("测试", "zh", "en", mode="domain"))
            self.assertEqual(inference.call_args.kwargs["mode"], "domain")
            list(translate("测试", "zh", "en", mode="public"))
            self.assertEqual(inference.call_args.kwargs["mode"], "public")
        for mode in ["domain", "public"]:
            for source, target in [("zh", "ja"), ("auto", "en")]:
                with self.assertRaises(ValueError):
                    list(translate("测试", source, target, mode=mode))

    def test_request_explicitly_disables_or_enables_adapter(self):
        # An empty list inherits llama.cpp's default, so base mode must send zero.
        response = json.dumps({"choices": [{"message": {"content": "output"},
                                           "finish_reason": "stop"}]}).encode()
        with patch("translator.LOADED_ADAPTERS", [("domain", None), ("public", None)]):
            for mode, scales in [("general", [0, 0]), ("domain", [1, 0]), ("public", [0, 1])]:
                with patch("translator.urlopen", return_value=io.BytesIO(response)) as request:
                    infer("test", mode=mode)
                    payload = json.loads(request.call_args.args[0].data)
                    self.assertEqual(payload["lora"], [{"id": i, "scale": scale} for i, scale in enumerate(scales)])

    def test_adapter_id_follows_actual_load_order(self):
        response = json.dumps({"choices": [{"message": {"content": "output"}, "finish_reason": "stop"}]}).encode()
        with patch("translator.LOADED_ADAPTERS", [("public", None)]):
            with patch("translator.urlopen", return_value=io.BytesIO(response)) as request:
                infer("test", mode="public")
                self.assertEqual(json.loads(request.call_args.args[0].data)["lora"], [{"id": 0, "scale": 1.0}])


if __name__ == "__main__":
    unittest.main()
