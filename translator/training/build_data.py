"""Build a small, transparent synthetic domain corpus, not a public benchmark.

The bilingual definitions and held-out sentences were authored with AI assistance
for this coursework. Templates are only used in training. Reverse translations of
one sentence stay in the same split. No external translation API is called.
"""
import hashlib
import json
from pathlib import Path

DIRECTORY = Path(__file__).resolve().parent / "data"

# Chinese term | preferred English term | Chinese definition | English definition
TERMS = """
认知科学|cognitive science|认知科学研究知觉、记忆、语言与推理。|Cognitive science studies perception, memory, language, and reasoning.
类脑计算|brain-inspired computing|类脑计算借鉴大脑的信息处理机制。|Brain-inspired computing draws on the information processing mechanisms of the brain.
神经形态计算|neuromorphic computing|神经形态计算使用模拟神经系统结构的计算硬件。|Neuromorphic computing uses computing hardware that emulates the structure of neural systems.
脉冲神经网络|spiking neural network|脉冲神经网络通过离散脉冲传递信息。|A spiking neural network transmits information through discrete spikes.
突触可塑性|synaptic plasticity|突触可塑性是突触连接强度随活动变化的能力。|Synaptic plasticity is the ability of synaptic connection strength to change with activity.
脉冲时序依赖可塑性|spike-timing-dependent plasticity|脉冲时序依赖可塑性根据神经元放电的相对时间调整突触强度。|Spike-timing-dependent plasticity adjusts synaptic strength according to the relative timing of neuronal firing.
联想记忆|associative memory|联想记忆能够根据部分线索回忆相关信息。|Associative memory can recall related information from partial cues.
工作记忆|working memory|工作记忆暂时保持并处理当前任务所需的信息。|Working memory temporarily retains and processes information needed for the current task.
感受野|receptive field|感受野表示能够影响某个神经元响应的输入区域。|A receptive field is the input region that can affect the response of a neuron.
侧向抑制|lateral inhibition|侧向抑制能够增强相邻刺激之间的对比。|Lateral inhibition can enhance the contrast between neighboring stimuli.
稀疏编码|sparse coding|稀疏编码使用少量活跃成分表示输入信号。|Sparse coding represents an input signal with a small number of active components.
预测编码|predictive coding|预测编码利用预测与感知输入之间的差异更新内部表示。|Predictive coding updates internal representations using differences between predictions and sensory inputs.
反向传播|backpropagation|反向传播利用链式法则计算损失对网络参数的梯度。|Backpropagation uses the chain rule to compute the gradients of the loss with respect to network parameters.
梯度消失|vanishing gradients|梯度消失会使深层网络中的早期层难以学习。|Vanishing gradients can make it difficult for early layers in a deep network to learn.
梯度裁剪|gradient clipping|梯度裁剪限制梯度范数以缓解梯度爆炸。|Gradient clipping limits the gradient norm to mitigate exploding gradients.
权重共享|weight sharing|权重共享使同一组参数能够用于多个输入位置。|Weight sharing allows the same set of parameters to be used at multiple input positions.
卷积神经网络|convolutional neural network|卷积神经网络利用局部连接提取空间特征。|A convolutional neural network extracts spatial features through local connections.
长短期记忆网络|long short-term memory network|长短期记忆网络使用门控机制调节信息的保留和更新。|A long short-term memory network uses gating mechanisms to regulate the retention and updating of information.
自注意力|self-attention|自注意力根据序列内部元素之间的关系聚合信息。|Self-attention aggregates information according to relationships between elements within a sequence.
多头注意力|multi-head attention|多头注意力在多个表示子空间中计算注意力。|Multi-head attention computes attention in multiple representation subspaces.
位置编码|positional encoding|位置编码向模型提供序列元素的位置信息。|Positional encoding provides the model with information about the positions of sequence elements.
因果掩码|causal mask|因果掩码防止当前位置访问后续位置的信息。|A causal mask prevents the current position from accessing information at subsequent positions.
词元|token|词元是分词器输出的文本处理单位。|A token is a unit of text processing produced by a tokenizer.
子词分词|subword tokenization|子词分词将文本拆分为可复用的子词单位。|Subword tokenization splits text into reusable subword units.
词嵌入|word embedding|词嵌入将离散词项映射为连续向量。|A word embedding maps a discrete word to a continuous vector.
交叉熵损失|cross-entropy loss|交叉熵损失衡量预测分布与目标分布之间的差异。|Cross-entropy loss measures the difference between the predicted and target distributions.
教师强制|teacher forcing|教师强制在训练时将真实的前序输出作为解码器输入。|Teacher forcing uses the true preceding outputs as decoder inputs during training.
暴露偏差|exposure bias|暴露偏差源于训练和生成阶段输入分布的差异。|Exposure bias arises from differences in input distributions between training and generation.
束搜索|beam search|束搜索在每一步保留多个候选序列。|Beam search retains multiple candidate sequences at each step.
贪心解码|greedy decoding|贪心解码在每一步选择当前概率最高的词元。|Greedy decoding selects the token with the highest current probability at each step.
灾难性遗忘|catastrophic forgetting|灾难性遗忘指模型学习新任务后丢失已有任务能力。|Catastrophic forgetting refers to the loss of existing task capabilities after a model learns a new task.
低秩适配|low-rank adaptation|低秩适配通过训练低秩矩阵调整模型行为。|Low-rank adaptation adjusts model behavior by training low-rank matrices.
梯度检查点|gradient checkpointing|梯度检查点通过重新计算部分激活来减少显存占用。|Gradient checkpointing reduces GPU memory usage by recomputing some activations.
梯度累积|gradient accumulation|梯度累积在多次反向传播后执行一次参数更新。|Gradient accumulation performs one parameter update after multiple backward passes.
混合精度训练|mixed-precision training|混合精度训练在不同计算环节使用不同的数值精度。|Mixed-precision training uses different numerical precisions in different computational stages.
量化误差|quantization error|量化误差是量化后的值与原始值之间的差异。|Quantization error is the difference between a quantized value and its original value.
双重量化|double quantization|双重量化进一步量化量化常数以节省存储空间。|Double quantization further quantizes quantization constants to save storage space.
参数高效微调|parameter-efficient fine-tuning|参数高效微调仅更新模型中的少量参数。|Parameter-efficient fine-tuning updates only a small proportion of model parameters.
领域适配|domain adaptation|领域适配使模型更好地处理目标领域的数据。|Domain adaptation helps a model better handle data from a target domain.
领域偏移|domain shift|领域偏移表示训练数据与实际应用数据的分布不同。|Domain shift means that training data and real-world application data have different distributions.
数据泄漏|data leakage|数据泄漏会使评估结果过于乐观。|Data leakage can make evaluation results overly optimistic.
消融实验|ablation study|消融实验通过移除组件分析各组件的作用。|An ablation study analyzes the role of each component by removing it.
过拟合|overfitting|过拟合使模型过度适应训练数据而难以泛化。|Overfitting makes a model fit training data too closely and generalize poorly.
脉冲响应|impulse response|脉冲响应描述系统对单位脉冲输入的响应。|An impulse response describes a system's response to a unit impulse input.
信噪比|signal-to-noise ratio|信噪比表示信号功率与噪声功率的比值。|The signal-to-noise ratio is the ratio of signal power to noise power.
误码率|bit error rate|误码率是接收错误的比特数与传输比特总数的比值。|The bit error rate is the ratio of incorrectly received bits to the total number of transmitted bits.
多径传播|multipath propagation|多径传播使同一信号沿多条路径到达接收端。|Multipath propagation causes the same signal to reach a receiver along multiple paths.
信道估计|channel estimation|信道估计根据接收信号推断信道特性。|Channel estimation infers channel characteristics from received signals.
信道均衡|channel equalization|信道均衡用于补偿信道引起的信号失真。|Channel equalization compensates for signal distortion caused by a channel.
符号间干扰|intersymbol interference|符号间干扰会使相邻符号在接收端相互影响。|Intersymbol interference causes neighboring symbols to affect one another at the receiver.
正交频分复用|orthogonal frequency-division multiplexing|正交频分复用使用多个正交子载波传输数据。|Orthogonal frequency-division multiplexing transmits data using multiple orthogonal subcarriers.
载波同步|carrier synchronization|载波同步使接收端跟踪载波的频率和相位。|Carrier synchronization allows the receiver to track the frequency and phase of the carrier.
频谱效率|spectral efficiency|频谱效率衡量单位带宽内能够传输的信息速率。|Spectral efficiency measures the information rate that can be transmitted per unit bandwidth.
脑机接口|brain-computer interface|脑机接口在大脑活动与外部设备之间建立通信通道。|A brain-computer interface establishes a communication channel between brain activity and an external device.
脑电信号|electroencephalographic signal|脑电信号反映大脑神经活动产生的电位变化。|An electroencephalographic signal reflects potential changes generated by neural activity in the brain.
事件相关电位|event-related potential|事件相关电位是与特定事件在时间上相关的电位变化。|An event-related potential is a potential change that is temporally associated with a specific event.
运动想象|motor imagery|运动想象指在没有实际动作时想象执行某种运动。|Motor imagery refers to imagining a movement without actually performing it.
伪迹去除|artifact removal|伪迹去除用于减少眼动或肌肉活动对记录信号的干扰。|Artifact removal reduces interference from eye movements or muscle activity in recorded signals.
稳态视觉诱发电位|steady-state visual evoked potential|稳态视觉诱发电位由周期性视觉刺激诱发。|A steady-state visual evoked potential is elicited by periodic visual stimulation.
拓扑独立成分分析|topographic independent component analysis|拓扑独立成分分析在成分之间引入邻域结构。|Topographic independent component analysis introduces a neighborhood structure among components.
""".strip()

# Natural sentences written separately; no training template is used here.
# Final field lists the terms to check using the project glossary, not correctness.
VALIDATION = """
训练时启用梯度检查点，推理时启用缓存。|Enable gradient checkpointing during training and caching during inference.|梯度检查点
工作记忆的容量有限，但不能简单等同于显存容量。|The capacity of working memory is limited, but it cannot simply be equated with GPU memory capacity.|工作记忆
我们用消融实验判断位置编码是否有用。|We use an ablation study to determine whether positional encoding is useful.|消融实验,位置编码
在信道估计之前，接收机必须完成载波同步。|Before channel estimation, the receiver must complete carrier synchronization.|信道估计,载波同步
领域适配之后仍需检查灾难性遗忘。|Catastrophic forgetting still needs to be checked after domain adaptation.|领域适配,灾难性遗忘
教师强制并不能消除暴露偏差。|Teacher forcing does not eliminate exposure bias.|教师强制,暴露偏差
本组在脑机接口实验中使用运动想象任务。|Our group uses a motor imagery task in the brain-computer interface experiment.|脑机接口,运动想象
梯度累积四次后，优化器才更新一次参数。|The optimizer updates the parameters only once after four rounds of gradient accumulation.|梯度累积
多头注意力并不保证每个头都学到不同的信息。|Multi-head attention does not guarantee that every head learns different information.|多头注意力
请不要把量化误差误认为测量噪声。|Please do not mistake quantization error for measurement noise.|量化误差
稀疏编码可以减少表示中活跃成分的数量。|Sparse coding can reduce the number of active components in a representation.|稀疏编码
信噪比降低时，误码率通常会上升。|The bit error rate usually rises as the signal-to-noise ratio decreases.|信噪比,误码率
我们没有在测试集上选择低秩适配的秩。|We did not choose the rank for low-rank adaptation using the test set.|低秩适配
词元的数量并不等于汉字的数量。|The number of tokens is not the same as the number of Chinese characters.|词元
侧向抑制和反向传播描述的是不同机制。|Lateral inhibition and backpropagation describe different mechanisms.|侧向抑制,反向传播
报告应解释类脑计算与本课程实验之间的联系。|The report should explain the connection between brain-inspired computing and the experiments in this course.|类脑计算
""".strip()

TEST = """
虽然使用了梯度检查点，长序列仍然可能耗尽显存。|Even with gradient checkpointing, long sequences can still exhaust GPU memory.|梯度检查点
我们将类脑计算用于低功耗感知，而不是模拟整个大脑。|We use brain-inspired computing for low-power perception rather than to simulate the entire brain.|类脑计算
神经形态计算平台通过脉冲神经网络处理事件数据。|The neuromorphic computing platform processes event data through a spiking neural network.|神经形态计算,脉冲神经网络
改变刺激顺序可能影响脉冲时序依赖可塑性。|Changing the order of stimulation may affect spike-timing-dependent plasticity.|脉冲时序依赖可塑性
输入只有部分线索时，联想记忆也可能产生错误回忆。|Associative memory can also produce incorrect recollections when the input provides only partial cues.|联想记忆
增加卷积层会改变感受野，但不一定提高准确率。|Adding convolutional layers changes the receptive field but does not necessarily improve accuracy.|感受野
研究者正在比较预测编码与传统前馈处理的差异。|Researchers are comparing predictive coding with traditional feedforward processing.|预测编码
请先检查梯度消失，再决定是否增加网络深度。|Please check for vanishing gradients before deciding whether to increase the network depth.|梯度消失
在反向传播完成后应用梯度裁剪。|Apply gradient clipping after backpropagation is complete.|梯度裁剪,反向传播
权重共享减少了参数数量，却没有消除所有冗余。|Weight sharing reduces the number of parameters but does not eliminate all redundancy.|权重共享
长短期记忆网络每次接收两个二进制位作为输入。|The long short-term memory network receives two binary bits as input at each step.|长短期记忆网络
关闭因果掩码会让训练阶段看到未来的词元。|Disabling the causal mask allows future tokens to be seen during training.|因果掩码,词元
子词分词能够表示新词，但较长的切分会增加计算量。|Subword tokenization can represent new words, but longer segmentations increase computation.|子词分词
本实验冻结词嵌入，仅训练注意力层中的适配器。|This experiment freezes word embeddings and trains only the adapters in the attention layers.|词嵌入
交叉熵损失下降并不意味着所有译文都正确。|A decrease in cross-entropy loss does not mean that all translations are correct.|交叉熵损失
由于延迟限制，演示程序使用贪心解码而没有使用束搜索。|Because of latency constraints, the demonstration program uses greedy decoding instead of beam search.|贪心解码,束搜索
如果只训练一种领域的数据，就需要警惕灾难性遗忘。|If training uses data from only one domain, catastrophic forgetting needs to be monitored.|灾难性遗忘
双重量化节省的是存储空间，不会增加训练样本数量。|Double quantization saves storage space; it does not increase the number of training examples.|双重量化
参数高效微调使学生能够在消费级显卡上进行实验。|Parameter-efficient fine-tuning allows students to conduct experiments on consumer GPUs.|参数高效微调
测试语句来自新场景，用于观察领域偏移的影响。|The test sentences come from new scenarios and are used to observe the effects of domain shift.|领域偏移
先划分数据再生成反向样本，可以避免一种数据泄漏。|Splitting the data before generating reverse-direction examples can prevent one form of data leakage.|数据泄漏
报告应同时给出信噪比和误码率，不能只展示最好的一组。|The report should provide both the signal-to-noise ratio and the bit error rate rather than show only the best set of results.|信噪比,误码率
多径传播造成的失真可以通过信道均衡得到部分补偿。|Distortion caused by multipath propagation can be partially compensated for through channel equalization.|多径传播,信道均衡
在这个实验中，循环前缀用于缓解符号间干扰。|In this experiment, the cyclic prefix is used to mitigate intersymbol interference.|符号间干扰
正交频分复用系统对载波频率偏差比较敏感。|An orthogonal frequency-division multiplexing system is relatively sensitive to carrier frequency offsets.|正交频分复用
提高频谱效率时，也要考虑接收机的复杂度。|When improving spectral efficiency, receiver complexity must also be considered.|频谱效率
脑机接口系统先记录脑电信号，再进行特征提取。|The brain-computer interface system first records electroencephalographic signals and then extracts features.|脑机接口,脑电信号
眼动伪迹可能掩盖事件相关电位，因此需要伪迹去除。|Eye movement artifacts may obscure event-related potentials, so artifact removal is needed.|事件相关电位,伪迹去除
稳态视觉诱发电位的频率应与刺激频率进行比较。|The frequency of the steady-state visual evoked potential should be compared with the stimulation frequency.|稳态视觉诱发电位
拓扑独立成分分析的邻域结构与卷积核并不相同。|The neighborhood structure of topographic independent component analysis is not the same as a convolution kernel.|拓扑独立成分分析
混合精度训练和梯度累积可以同时使用。|Mixed-precision training and gradient accumulation can be used together.|混合精度训练,梯度累积
低秩适配只更新少量参数，基础模型的能力仍然来自预训练。|Low-rank adaptation updates only a small number of parameters, while the base model's capabilities still come from pretraining.|低秩适配
""".strip()

GENERAL = """
请在周五下午三点之前发送会议记录。|Please send the meeting minutes before three o'clock on Friday afternoon.
我没有取消订单，只是修改了收货地址。|I did not cancel the order; I only changed the delivery address.
这家商店周末上午十点开门。|This store opens at ten in the morning on weekends.
如果明天下雨，我们就把活动移到室内。|If it rains tomorrow, we will move the event indoors.
总费用为128.50元，其中包括两张车票。|The total cost is 128.50 yuan, including two tickets.
请把窗户关上，外面有点冷。|Please close the window; it is a little cold outside.
虽然路上堵车，我们还是按时到达了车站。|Although traffic was heavy, we still arrived at the station on time.
这本书适合初学者，每章后面都有练习。|This book is suitable for beginners, and each chapter is followed by exercises.
""".strip()


def main():
    DIRECTORY.mkdir(exist_ok=True)
    terms = [line.split("|") for line in TERMS.splitlines()]
    glossary = {z: e for z, e, _, _ in terms}
    splits = {name: [] for name in ("train", "validation", "test", "general")}

    def add(split, pair_id, zh, en, keywords=()):
        for source, target, text, reference in [("zh", "en", zh, en), ("en", "zh", en, zh)]:
            splits[split].append(dict(id=f"{pair_id}_{source}_{target}", pair_id=pair_id,
                source=source, target=target, text=text, reference=reference,
                terms=[glossary[z] if target == "en" else z for z in keywords],
                provenance="AI-assisted project-authored synthetic bilingual corpus"))

    templates = [
        ("本节介绍{}的基本概念。", "This section introduces the basic concepts of {}."),
        ("请解释{}在本实验中的作用。", "Please explain the role of {} in this experiment."),
        ("我们需要进一步分析{}对实验结果的影响。", "We need to further analyze the effect of {} on the experimental results."),
        ("报告讨论了{}的优势与局限。", "The report discusses the advantages and limitations of {}."),
    ]
    for i, (zh, en, zdef, edef) in enumerate(terms):
        add("train", f"definition_{i:02d}", zdef, edef, [zh])
        for j, (zt, et) in enumerate(templates):
            add("train", f"template_{i:02d}_{j}", zt.format(zh), et.format(en), [zh])
    for name, block in [("validation", VALIDATION), ("test", TEST), ("general", GENERAL)]:
        for i, line in enumerate(block.splitlines()):
            fields = line.split("|")
            keywords = fields[2].split(",") if len(fields) > 2 else []
            add(name, f"{name}_{i:02d}", fields[0], fields[1], keywords)

    # Additional multilingual checks stay separate from the training objective.
    multilingual = [
        ("ja", "zh", "図書館は午前九時に開館します。", "图书馆上午九点开门。"),
        ("zh", "ja", "请在入口处出示您的车票。", "入口で切符をご提示ください。"),
        ("fr", "zh", "Le train part à huit heures demain matin.", "火车明天早上八点出发。"),
        ("en", "fr", "Please check the address before sending the package.", "Veuillez vérifier l'adresse avant d'envoyer le colis."),
        ("de", "en", "Das Museum ist am Montag geschlossen.", "The museum is closed on Monday."),
        ("en", "es", "We need to change the meeting time.", "Necesitamos cambiar la hora de la reunión."),
        ("ko", "zh", "이 문서를 내일까지 보내 주세요.", "请在明天之前发送这份文件。"),
        ("zh", "ru", "谢谢您的帮助，祝您旅途愉快。", "Спасибо за вашу помощь. Желаю вам приятного путешествия."),
    ]
    for i, (s, t, text, ref) in enumerate(multilingual):
        splits["general"].append(dict(id=f"multilingual_{i}", pair_id=f"multilingual_{i}",
             source=s, target=t, text=text, reference=ref, terms=[],
             provenance="AI-assisted project-authored multilingual functional check"))
    sets = {k: {(r["source"], r["target"], r["text"]) for r in v} for k, v in splits.items()}
    for a, items in sets.items():
        assert len(items) == len(splits[a]), f"Duplicate input in {a}"
        for b, other in sets.items():
            if a != b:
                assert not items & other, f"Overlap: {a}, {b}"
    manifest = dict(origin="AI-assisted synthetic coursework corpus; not an independently human-rated benchmark",
                    splitting="Train-only templates; separately authored validation/test sentences; reverse pairs grouped",
                    limitations="Known terms recur across splits; measures new sentence use of these terms, not unseen-term generalization. Small test size. General set is a regression check only.",
                    files={}, terms=len(terms))
    for split, rows in splits.items():
        data = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n"
        path = DIRECTORY / f"{split}.jsonl"
        path.write_text(data, encoding="utf-8")
        manifest["files"][split] = {"examples": len(rows), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    (DIRECTORY / "glossary.json").write_text(json.dumps(glossary, ensure_ascii=False, indent=2), encoding="utf-8")
    (DIRECTORY / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
