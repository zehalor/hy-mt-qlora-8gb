"""Local translation pipeline: paragraph splitting, glossary and model inference."""
import json
import re
import time
from pathlib import Path
from urllib.request import Request, urlopen

MODEL_URL = "http://127.0.0.1:7861"
ROOT = Path(__file__).resolve().parent
# This order is also used when starting llama.cpp: IDs must match loaded adapters.
ADAPTER_FILES = {"domain": ROOT / "models/mt-domain-lora.gguf",
                 "public": ROOT / "models/mt-public-lora.gguf"}
LOADED_ADAPTERS = [(mode, path) for mode, path in ADAPTER_FILES.items() if path.exists()]
MODEL_NAMES = {"general": "Hy-MT2-1.8B / Q8_0", "domain": "机器翻译课程术语 / QLoRA",
               "public": "机器翻译公开语料 / QLoRA"}
LANGUAGES = {
    "zh": ("简体中文", "Chinese"), "en": ("英语", "English"),
    "ja": ("日语", "Japanese"), "ko": ("韩语", "Korean"),
    "fr": ("法语", "French"), "de": ("德语", "German"),
    "es": ("西班牙语", "Spanish"), "ru": ("俄语", "Russian"),
    "pt": ("葡萄牙语", "Portuguese"), "it": ("意大利语", "Italian"),
    "ar": ("阿拉伯语", "Arabic"), "vi": ("越南语", "Vietnamese"),
}


def split_text(text, limit=900):
    """Keep paragraph separators; split long paragraphs near punctuation."""
    segments = []
    for part in re.split(r"(\n+)", text.replace("\r\n", "\n")):
        if not part:
            continue
        if not part.strip():
            segments.append((False, part))
            continue
        while len(part) > limit:
            # Prefer a sentence boundary; only fall back to spaces for long sentences.
            boundaries = [match.end() for match in
                          re.finditer(r"[。！？；]|[.!?;](?=\s)", part[:limit])]
            cut = boundaries[-1] if boundaries else 0
            if cut < limit//2:
                cut = part.rfind(" ", limit//2, limit) + 1
            if cut < limit//2:
                cut = limit
            segments.append((True, part[:cut]))
            part = part[cut:]
        if part:
            segments.append((True, part))
    return segments


def parse_glossary(text):
    pairs = []
    for line in text.splitlines():
        if not line.strip():
            continue
        if "=" not in line:
            raise ValueError("术语请按“源词=译词”填写，每行一条。")
        source, target = [value.strip() for value in line.split("=", 1)]
        if not source or not target:
            raise ValueError("术语的源词和译词都不能为空。")
        pairs.append((source, target))
    if len(pairs) > 30:
        raise ValueError("每次最多使用 30 条术语。")
    return pairs


def make_prompt(text, source, target, glossary):
    language = LANGUAGES[target][1]
    prompt = ""
    if glossary:
        prompt += "Reference the following translations:\n"
        prompt += "\n".join(f"{a} => {b}" for a, b in glossary) + "\n\n"
    origin = "" if source == "auto" else " from " + LANGUAGES[source][1]
    prompt += (f"Translate the following text{origin} into {language}. "
               "Note that you should only output the translated result "
               "without any additional explanation:\n\n" + text)
    return prompt


def infer(prompt, mode="general"):
    # llama.cpp treats an empty list as the server default, so explicitly use scale 0.
    payload = dict(messages=[dict(role="user", content=prompt)],
                   temperature=0, max_tokens=2048, repeat_penalty=1.05,
                   seed=20261106, stream=False,
                   lora=[{"id": index, "scale": float(name == mode)}
                         for index, (name, _) in enumerate(LOADED_ADAPTERS)])
    request = Request(MODEL_URL + "/v1/chat/completions",
                      data=json.dumps(payload).encode("utf-8"),
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=180) as response:
        result = json.load(response)
    choice = result["choices"][0]
    if choice.get("finish_reason") == "length":
        raise RuntimeError("本段译文超过生成上限，请将原文分成更短的段落。")
    output = choice["message"].get("content", "").strip()
    if not output:
        raise RuntimeError("模型没有返回译文，请重试。")
    return output, result.get("usage", {})


def translate(text, source="auto", target="en", glossary_text="", mode="general"):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("请先输入需要翻译的文字。")
    if len(text) > 20000:
        raise ValueError("单次最多翻译 20000 个字符，请分批处理。")
    if target not in LANGUAGES or source not in {"auto", *LANGUAGES}:
        raise ValueError("请选择支持的语言。")
    if source == target:
        raise ValueError("源语言与目标语言相同，请选择不同语言。")
    if mode not in MODEL_NAMES:
        raise ValueError("请选择可用的翻译模式。")
    if mode != "general" and {source, target} != {"zh", "en"}:
        raise ValueError("自训练模型用于中英双向，请明确选择中文和英语；其他语言使用通用翻译。")
    if len(glossary_text) > 3000:
        raise ValueError("术语表过长，请保留与当前文本有关的术语。")
    glossary = parse_glossary(glossary_text)
    parts = split_text(text)
    total = sum(is_text for is_text, _ in parts)
    done, tokens, output = 0, 0, ""
    start = time.perf_counter()
    yield dict(type="start", total=total)
    for is_text, part in parts:
        if not is_text:
            output += part
            continue
        translated, usage = infer(make_prompt(part, source, target, glossary), mode=mode)
        if output and not output[-1].isspace() and target not in {"zh", "ja"}:
            output += " "
        output += translated
        done += 1
        tokens += usage.get("completion_tokens", 0)
        yield dict(type="progress", completed=done, total=total, text=output)
    yield dict(type="done", text=output, segments=total, output_tokens=tokens,
               seconds=round(time.perf_counter()-start, 2),
               model=MODEL_NAMES[mode],
               mode=mode, glossary_applied=bool(glossary))
