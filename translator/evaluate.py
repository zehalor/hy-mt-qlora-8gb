"""Run a transparent functional smoke test; not a translation benchmark."""
import json
from pathlib import Path
from translator import translate

CASES = [
    ("daily_zh_en", "zh", "en", "你好，我想预订一间双人房，入住时间是下周五，请问还有空房吗？", ""),
    ("technical_zh_en", "zh", "en", "卷积神经网络通过局部连接和权重共享提取图像特征。训练时，反向传播算法根据损失函数计算梯度，并更新网络参数。", ""),
    ("negation_en_zh", "en", "zh", "Do not disconnect the power until the update is complete. The device does not need to be restarted twice.", ""),
    ("numbers_zh_en", "zh", "en", "会议将于2026年11月12日14:30在R9-101举行，预计持续90分钟。报名费为128.50元，每组最多3人。", ""),
    ("paragraphs_en_zh", "en", "zh", "Machine translation helps people communicate across languages.\n\nHowever, important details should always be checked.", ""),
    ("glossary_zh_en", "zh", "en", "星舟是一个类脑计算教学系统。", "星舟=Star Vessel\n类脑计算=brain-inspired computing"),
    ("daily_en_zh", "en", "zh", "Could you tell me where the nearest subway station is? I would like to go to the city center.", ""),
    ("technical_en_zh", "en", "zh", "During inference, a neural network uses its learned parameters to make predictions. It does not update these parameters unless training is performed.", ""),
    ("negation_zh_en", "zh", "en", "除非收到确认邮件，否则不要付款。无需重复提交申请。", ""),
    ("numbers_en_zh", "en", "zh", "Order A-204 contains 12 sensors. Each sensor costs 18.75 yuan, so the total is 225 yuan. Delivery is scheduled for November 20, 2026.", ""),
    ("paragraphs_zh_en", "zh", "en", "请先阅读实验要求，再运行程序。\n\n保存实验结果，并在报告中说明模型的局限。", ""),
    ("glossary_en_zh", "en", "zh", "Star Vessel is a teaching platform for brain-inspired computing. It supports local inference.", "Star Vessel=星舟\nbrain-inspired computing=类脑计算\nlocal inference=本地推理"),
    ("japanese_zh", "ja", "zh", "明日の会議は午後三時に始まります。資料を忘れずに持ってきてください。", ""),
    ("french_zh", "fr", "zh", "Le train part à huit heures. Merci d'arriver à la gare vingt minutes à l'avance.", ""),
    ("chinese_ja", "zh", "ja", "请问最近的地铁站在哪里？我想去市中心。", ""),
    ("english_fr", "en", "fr", "The library opens at nine in the morning and closes at six in the evening.", ""),
    ("auto_en_zh", "auto", "zh", "Although the experiment was small, its results were useful for designing the next study.", ""),
    ("long_en_zh", "en", "zh", " ".join([
        "The research team designed a small local translation system for classroom demonstrations.",
        "The interface lets users choose a target language, enter text, and inspect the translated result.",
        "All model inference takes place on the user's own computer, so no external translation service is required during a demonstration.",
        "Long inputs are divided into smaller segments before inference, and paragraph breaks are preserved in the output.",
        "A glossary can request consistent translations of selected terms, but the final wording still needs to be checked.",
        "The team tested ordinary conversations, technical descriptions, negative instructions, dates, and numerical amounts.",
        "These examples show whether the software runs correctly; they do not measure translation quality across every supported language.",
        "A future evaluation should use a separate collection of reference translations and report both automatic metrics and human judgments.",
        "Finally, the report clearly distinguishes the pretrained model from the interface and processing code implemented for the course."
    ]), ""),
    ("long_zh_en", "zh", "en", "".join([
        "本课程的大作业要求学生独立完成一个能够现场展示的系统，并用简短的介绍说明选题背景、设计方法、工作量和实验结果。",
        "我们选择中英双向自动翻译作为主题，希望系统能够处理日常交流和课程资料，让用户在同一个界面查看原文与译文。",
        "系统运行在个人电脑上，用户输入文字并选择翻译方向后，程序调用保存在本地的预训练模型，随后将生成的译文显示在网页中。",
        "这种部署方式能够在模型下载完成后离线运行，演示时不需要访问远程翻译服务，也不需要为每一次请求支付接口费用。",
        "模型负责生成译文，而界面设计、文件读写、文本分段、术语提示和结果展示由本项目的程序实现，这些工作应在报告中分别说明。",
        "对于较长的输入，程序会优先在句子结束的位置拆分文本，再按原来的顺序组合译文，同时保留段落之间的换行。",
        "不同片段分别进行翻译可能导致跨段指代或专业用语不一致，因此用户仍然需要检查长文中的人名、缩写和前后文关系。",
        "为了减少专有名词的变化，界面提供可选的术语表，用户可以填写源词和期望的译词，但提示并不能保证模型每次都采用指定表达。",
        "测试内容包括中译英、英译中、日期、金额、否定句、技术说明和多段文本，每个样例都保存输入、输出以及实际处理时间。",
        "例如，设备编号为A-204，数量为12个，单价为18.75元，总价为225元，这些信息在翻译后应保持相同的实际含义。",
        "对于否定句，检查重点是禁止条件和例外是否得到保留，不能因为译文读起来流畅就忽略了与原文相反的操作含义。",
        "对于课程资料，检查重点是概念之间的关系，例如模型训练会更新参数，而推理通常使用已有参数完成预测，两者不能混为一谈。",
        "程序能够返回结果只说明调用流程完成，并不意味着所有译文都完全准确，所以功能测试与翻译质量评价需要分别记录。",
        "如果后续开展正式质量评测，应准备未用于调试的文本和参考译文，并说明样本来源、评价方式以及不同内容类型的表现。",
        "现场展示可以先翻译一段生活对话，再导入课程资料，最后演示术语表对特定名称的控制，使观众看到从输入到输出的完整过程。",
        "讲解系统设计时，可以展示文本处理、模型推理和用户界面之间的数据传递关系，并明确说明预训练模型来自公开发布的项目。",
        "项目的主要目标是提供一个清晰、可运行且能够解释的课程系统，因此实现时保持代码简单，不为了增加功能数量而引入无关模块。",
        "最终报告应使用真实测试记录说明已完成的工作与存在的不足，并与答辩时使用的程序版本保持一致，避免出现材料和演示不符的情况。",
    ]), ""),
]


if __name__ == "__main__":
    results = []
    for name, source, target, text, glossary in CASES:
        final = list(translate(text, source, target, glossary))[-1]
        result = dict(case=name, source=source, target=target, input=text,
                      glossary=glossary, **final)
        results.append(result)
        print(json.dumps(result, ensure_ascii=False), flush=True)
        Path("results/smoke_translations.json").write_text(
            json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
