import fs from 'node:fs/promises';
import sharp from 'sharp';
import path from 'node:path';
import {fileURLToPath,pathToFileURL} from 'node:url';
import {createHash} from 'node:crypto';
import {Presentation,PresentationFile} from '@oai/artifact-tool';
const docs=path.dirname(fileURLToPath(import.meta.url)),root=path.dirname(docs),build=path.join(docs,'.technical-slides');
const runtime=process.env.SLIDES_RUNTIME;
const skill=process.env.SLIDES_TOOLS;
process.env.RUNTIME_NODE_MODULES=runtime+'/node/node_modules';
const {finalizePresentation,makeSpeakerNotesParagraphs,applyPresentationChartFont}=await import(pathToFileURL(skill+'/container_tools/artifact_tool_utils.mjs'));
const {defineLayoutSlot,fillLayoutSlot,addSlideNumber}=await import(pathToFileURL(skill+'/container_tools/native_layout_slots.mjs'));
const read=async name=>JSON.parse(await fs.readFile(path.join(root,name),'utf8'));
const report=await read('training/results/public/report_data.json'),metrics=report.evaluation.metrics;
const replay=await read('results/reproduction_smoke.json');
const handbook='《机器翻译：技术报告与复现实验手册》';
const history=(await read('training/runs/public_v1/history.json')).filter(x=>x.validation_loss!==undefined);
const route=[1,2,3,4,5,6,7,8],timings=[12,38,45,48,50,40,42,25];
const hyPaper='https://arxiv.org/html/2605.22064v1';
const src={ui:'index.html、translator.py、results/public_deployment_check.json',app:'app.py、translator.py',net:'models/Hy-MT2-1.8B-HF/config.json；https://huggingface.co/tencent/Hy-MT2-1.8B',data:'training/prepare_public_data.py、training/data_public/manifest.json、audit.json',train:'training/train_public.py、training/common.py、training/runs/public_v1/config.json',mem:'training/runs/public_smoke_b4_384/summary.json、training/runs/public_v1/summary.json',eval:'training/evaluate_public.py、training/data_public/evaluation_protocol.json、training/results/public_evaluation/summary.json',pred:'training/results/public/report_data.json、training/results/public_evaluation/predictions.jsonl',lora:'Hu et al., LoRA. https://arxiv.org/abs/2106.09685',qlora:'Dettmers et al., QLoRA. https://arxiv.org/abs/2305.14314'};
const font='Microsoft YaHei',ink='#17333D',teal='#087F72',slate='#48636C',paper='#F5F8F7',amber='#A55523',white='#FFFFFF';
const deck=Presentation.create({slideSize:{width:1280,height:720}});
const pos=(left,top,width,height)=>({left,top,width,height});
function style(size,color=ink,bold=false){return {typeface:font,fontSize:size+'pt',color,bold,insets:0,verticalAlignment:'top'};}
function box(s,str,x,y,w,h,size=20,color=ink,bold=false,name='Text'){
 const t=s.shapes.add({name,geometry:'textbox',position:pos(x,y,w,h),fill:'none',line:{style:'solid',fill:'none',width:0}});
 t.text=str;t.text.style=style(size,color,bold);return t;
}
const master=deck.masters.add('机器翻译正文'),layout=deck.layouts.add('技术讲解');
layout.setParentLayoutId(master.id);
const titleSlot=defineLayoutSlot(layout,{name:'Title',type:'title',index:0,position:pos(70,52,1150,85),style:style(32,ink,true)});
const subSlot=defineLayoutSlot(layout,{name:'Subtitle',type:'subtitle',index:1,position:pos(72,139,1130,51),style:style(18,slate)});
addSlideNumber(master,{position:pos(1132,654,72,32),style:{...style(13,slate),alignment:'right'}});
function notes(s,cues,sources){
 const i=deck.slides.items.length,j=route.indexOf(i);
 if(j>=0)cues=['5 分钟主线，第 '+(j+1)+' 站，建议 '+timings[j]+' 秒。'+(i===1?'前 8 页依次播放，合计 5 分钟。第 9–30 页用于展开讲解和答疑。':''),...cues];
 s.speakerNotes.text=makeSpeakerNotesParagraphs({cues,sources:Array.isArray(sources)?sources:[sources]});
}
function page(title,sub,cues,sources){
 const s=deck.slides.add({layoutId:layout.id});s.background.fill=paper;
 fillLayoutSlot(s,titleSlot,title);fillLayoutSlot(s,subSlot,sub.replace(/。$/u,""));notes(s,cues,sources);return s;
}
function rows(s,items,{y=230,step=116,label=255,body=21}={}){
 items.forEach(([k,v],i)=>{box(s,k,72,y+i*step,label-18,78,21,teal,true);box(s,v,72+label,y+i*step,1136-label,step-6,body);});
}
function cols(s,items,{top=232,h=235}={}){
 const gap=54,w=(1136-gap*(items.length-1))/items.length;
 items.forEach(([k,v],i)=>{const x=72+i*(gap+w);box(s,k,x,top,w,52,21,i===1?amber:teal,true);box(s,v,x,top+65,w,h,21);});
}
function line(s,text,y=590){box(s,text,72,y,1135,61,17,slate);}
function formula(s,text,size=33){box(s,text,72,214,1136,94,size,teal,true);}
const tableSlides=[],chartSlides=[],chartNotes=[];
function table(s,values,widths,{top=220,height=285,size=18,numeric=[],highlight=[]}={}){
 tableSlides.push(deck.slides.items.length);const t=s.tables.add({rows:values.length,columns:widths.length,left:72,top,width:1136,height,columnWidths:widths,values});
 t.borders.assign({style:'solid',fill:'#D4E0DD',width:1});
 values.forEach((r,i)=>{t.rows[i].height=height/values.length;r.forEach((_,j)=>{
 const c=t.getCell(i,j);c.fill=i===0?'#0B5D56':i%2?'#FFFFFF':'#EAF2F0';
 c.text.style={...style(size,i===0?white:highlight.includes(j)?teal:ink,i===0||highlight.includes(j)),verticalAlignment:'middle',alignment:numeric.includes(j)?'right':'left',insets:{left:14,right:14,top:5,bottom:5}};
 });});return t;
}
function chart(s,type,title,categories,series,max,source,{ymin=0,labels=true,major,fmt='0.00'}={}){
 chartSlides.push(deck.slides.items.length);chartNotes.push(source);
 const tx={typeface:font,fontSize:20,fill:ink};const c=s.charts.add(type,{
 position:pos(65,205,735,382),categories,series,title,titleTextStyle:{...tx,fontSize:24},
 barOptions:{direction:'column',grouping:'clustered',gapWidth:90},
 hasLegend:series.length>1,legend:{position:'bottom',textStyle:tx},xAxis:{textStyle:tx},
 yAxis:{min:ymin,max,majorUnit:major,textStyle:tx,majorGridlines:{style:'solid',fill:'#C6D5D2',width:1}},
 dataLabels:{showValue:labels,position:type==='line'?'top':'outEnd',numberFormatCode:fmt,textStyle:{...tx,fontSize:20}},
 chartFill:'none',plotAreaFill:'none'});applyPresentationChartFont(c,{fontFamily:font});
}
function side(s,title,txt){box(s,title,847,243,356,72,25,teal,true);box(s,txt,847,328,356,240,20);}
const score=(split,mode,dir='all')=>metrics[split+'/'+mode+'/'+dir].mean_sentence_chrfpp;
const modes=['base','small_data','public_data'];const names=['基础模型','课程术语','公开语料'];
const colors=['#85999F','#B96A2D',teal];
await fs.mkdir(build,{recursive:true});
{
 const s=deck.slides.add();s.background.fill='#073C37';
 box(s,'机器翻译',83,105,1100,112,60,white,true,'Title');
 box(s,'用一张 8 GB 显卡微调中英翻译模型',87,238,1110,97,33,white);
 box(s,'腾讯底座、本地训练与实测结果',88,358,920,62,22,'#A6D6C9');
 box(s,'认知科学与类脑计算\n机器翻译课程项目',88,500,1080,120,20,'#C5DFD9');
 notes(s,['我的系统复用了已有的多语言译者。我做的训练，是让它在真实中英新闻句对上练习翻译。下面跟着一个句子，看误差如何改变模型。前八页可以连贯讲完。'],['项目报告《机器翻译：基于 QLoRA 的本地多语言翻译系统》',src.mem]);
}
{
 const s=page('一对原文和译文，提供两个学习任务','腾讯用多语语料和专家蒸馏训练 Hy-MT2。本项目从 1.8B 底座出发，用真实中英句对微调。',['前约 15 秒：腾讯先让混元模型学习多语言文本和对照译文，再让各语言组的专家指导同一个模型，所以这个底座本来就会多语互译。','指向屏幕上的真实句对：我的训练从这里开始。读英文预测中文，交换两端再学中译英。一万个独立句对提供两万条监督样本。追问腾讯的训练方法时翻到第 9–11 页。'],[hyPaper,src.data,'training/data_public/train.jsonl，nc18_1_line_254147']);
 box(s,'英语原文',73,207,1100,47,20,teal,true);
 box(s,'Several sectors are also ripe for productivity improvement.',73,261,1135,75,28);
 box(s,'中文参考译文',73,365,1100,48,20,teal,true);
 box(s,'此外，有一些部门很适合提高生产率。',73,423,1135,74,28);
 line(s,'英译中用中文作答案，中译英用英文作答案。10,000 个独立句对由此生成 20,000 条样本。');
}
{
 const s=page('模型怎样从这句参考译文中学习？','实际分词结果：35 个提示词元，接 9 个中文词元和 1 个结束符。',['训练时喂入真实译文前缀。模型看到原文后先预测“此外”，再看到真实的“此外”去预测逗号。三个表格行只是前三个预测位置。','程序一次前向并行计算所有这些位置。因果掩码保证每个位置只看到前文。对正确词元的负对数概率求平均，得到交叉熵；越偏离参考答案，反向传播收到的纠正信号就越强。'],[src.train,'models/Hy-MT2-1.8B-HF/tokenizer.json；训练句对 nc18_1_line_254147']);
 table(s,[['当前位置可见的内容','应预测的下一词元','词元 ID'],['翻译要求 + 英语原文','此外','6807'],['同一提示 + 此外','，','270'],['同一提示 + 此外，','有一些','26157']],[535,365,236],{numeric:[2],height:267,highlight:[1]});
 box(s,'损失 = 各目标词元的 −ln P(正确词元 | 已有前文) 的平均值',73,520,1135,57,22,teal,true);
 line(s,'提示和填充位置忽略；这条样本共有 10 个目标位置参与损失。',595);
}
{
 const s=page('有了误差，究竟更新哪一部分模型？','QLoRA 把底座以 4 位形式存储，只训练注意力投影旁的低秩分支。',['左边的 W₀ 复用预训练语言能力。右边的分支把输入从 2,048 维压到 8 维，再投回去，学习本任务所需的修正。','在 q、k、v、o 四类投影上加入分支。损失反向传播后 AdamW 更新 A 和 B，冻结的 W₀ 保持原值。α 为 16、秩为 8，增量的缩放为 2。'],[src.train,src.mem,src.net,src.lora,src.qlora]);
 formula(s,'h = W₀x + (α / r) B A x',38);
 cols(s,[['冻结的底座 W₀x','载入已有的 Hy-MT2 权重，以 NF4 压缩线性层，计算使用 BF16。'],['可训练的修正量 BAx','秩为 8。全部 A、B 矩阵共 3,407,872 个可训练参数，约占 0.19%。']],{top:344,h:156});
 line(s,'以查询投影为例：2,048 维输入 → A 压到 8 维 → B 恢复 2,048 维 → 与原输出相加。',597);
}
{
 const s=page('从一个小批次到一次真实参数更新','训练循环在一张卡上执行。每次先处理 4 条样本，累积 4 次再更新。',['每次前向先算翻译损失，除以 4 再反向传播，以免四个微批的梯度直接相加放大。梯度累积完成后，裁剪范数、调用 AdamW、清空梯度。','训练日志中的第一次更新处理 16 条样本。四个微批损失的均值为 2.430，裁剪前梯度范数为 2.549，裁剪上限为 1。这是不同样本共同计算的实际记录。'],[src.train,'training/runs/public_v1/history.json，第 1 步']);
 box(s,'训练循环（简写）',72,211,625,53,21,teal,true);
 box(s,'for batch in four_batches:\n    loss = model(**batch).loss\n    (loss / 4).backward()\nclip_grad_norm_(parameters, 1.0)\noptimizer.step()\noptimizer.zero_grad()',73,280,690,290,21);
 box(s,'第 1 步 · 实测',800,211,405,52,21,amber,true);
 box(s,'累计样本      16 条\n平均损失      2.430\n裁剪前范数   2.549',800,285,408,230,21);
 line(s,'一遍训练处理 20,000 条样本，共执行 20,000 ÷ 16 = 1,250 次 AdamW 参数更新。');
}
{
 const s=page('怎样决定保存哪一版模型？','每 250 步暂停更新，在单独留出的 400 条验证样本上计算交叉熵。',['前 250 步验证损失从 3.005 降到 1.421，之后仍缓慢下降。第 1250 步取得最小验证损失，作为部署权重。','验证时关闭梯度，按目标词元数加权。第 1,250 步损失 1.3753，为观测到的最小值。整轮用时 55.6 分钟，整卡采样峰值 7.49 GiB。下一页才用固定测试集比较生成译文。'],[src.train,src.mem,'training/runs/public_v1/history.json、best_step.json']);
 chart(s,'bar','各检查点的验证交叉熵',history.map(r=>String(r.step)),[{name:'验证损失',values:history.map(r=>+r.validation_loss.toFixed(4)),line:{fill:teal,width:4},fill:teal}],3.5,'training/runs/public_v1/history.json，按优化器步数记录的目标词元验证交叉熵。',{labels:true,major:0.5});
 side(s,'第 1,250 步','验证损失从 3.0052 降到 1.3753。按验证损失选择权重，再生成测试译文。');
 line(s,'本次训练耗时 55.6 分钟，整卡采样峰值 7.49 GiB。用最佳适配器生成测试译文。');
}
{
 const s=page('新闻提升更明显，FLORES 上两种微调接近','两组公开测试各含 500 条双向翻译，纵轴为逐句平均 chrF++',['先看同列三根柱。新闻上公开语料比基础高 1.34 分，比原适配器高 0.94 分。','FLORES 上比基础高 0.80 分，比原适配器仅高 0.08 分，详细比较见第 27 页。两项都是中英双向的实测，不能据此外推其他语言。'],src.eval);
 const sets=['news_test','flores_test'];
 chart(s,'bar','公开测试的逐句平均 chrF++',['新闻评论','FLORES'],modes.map((m,i)=>({name:names[i],fill:colors[i],values:sets.map(d=>+score(d,m).toFixed(2))})),50,'training/results/public_evaluation/summary.json，每组 500 条，逐句平均 chrF++。',{major:10});
 side(s,'+0.94 / +0.08','20,000 条公开样本与 600 条课程样本相比，新闻测试提高 0.94 分，FLORES 提高 0.08 分。');
 line(s,'同一底座和解码设置，各测 500 条。FLORES 上这 0.08 分的差值，其配对区间包含零。');
}
{
 const s=page('现场演示：模型有没有译出“陆路”？','同一条英文用通用模式和公开语料模式各翻译一次，检查 overland travel 的含义',[
 '演示用预先固定的 FLORES 句子。先让听众读 overland travel，再将同一文本依次交给两个模式。基础给出“……野生动物之旅”，公开语料适配器给出“……野生动物的陆路旅行”。',
 '截图是 12 月从复现工程启动服务后的真实结果。切换到通用后仍可翻英语到法语；课程和公开两种适配器只开放明确的中英双向。'
 ],['results/machine-translation-ui.png','results/reproduction_api.json',handbook+'第 7、9、11 章']);
 const ui=await sharp(path.join(root,'results/machine-translation-ui.png')).extract({left:74,top:245,width:1132,height:251}).png().toBuffer();
 s.images.add({blob:ui.buffer.slice(ui.byteOffset,ui.byteOffset+ui.byteLength),contentType:'image/png',fit:'contain',alt:'本地翻译系统的模式、方向、safari 原文和公开适配器真实译文',position:pos(72,229,1136,252)});
 box(s,'通用模型：野生动物之旅',72,523,550,60,22,slate);
 box(s,'公开语料模型：野生动物的陆路旅行',617,523,588,60,22,teal,true);
 line(s,'通用模式开放 12 种语言，两个本地适配器用于中英双向。');
}
{
 const s=page('腾讯怎样把通用混元训练成翻译模型？','腾讯从通用 Hy 预训练权重出发，用约 1 万亿个翻译相关词元继续训练',['这是腾讯技术报告所述 Hy-MT2 系列的训练流程。一个词元是分词器切出的文本单位；约一万亿统计的是翻译中期训练的数据量。','单语文本让模型接触各语言的用法，双语平行文本展示同一意思的两种表达。此阶段形成的模型是后续各语言组训练的共同起点。'],[hyPaper+'#S2.SS1']);
 cols(s,[['单语文本','读不同语言的文章，学习各自的词语搭配、语序和常见表达。'],['双语平行文本','把原文和对应译文放在一起学习，建立不同语言之间的意义对应关系。']]);
 line(s,'语料还覆盖专业领域、实际业务场景，以及带术语、风格或格式要求的翻译任务。');
}
{
 const s=page('腾讯的教师从哪里来，教什么？','Chimera 以已有的 Hy3-preview 为基础，训练时可同时参考多种译法',[
 '把教师和学生能看到的信息分开讲。学生先自己翻译，教师额外看到数据原有标签及混元参考模型给出的候选译文。教师的词元分布告诉学生，还有哪些表达也合理。',
 '分组学生用前向 KL 学教师分布，随后用 GRPO 比较同一原文的多份候选。奖励关注准确性、术语、语言规范、风格和指令遵循，还处理重复、混语与长度偏差。各组专家接着指导统一学生。',
 '追问再往上一层：Hy3-preview 是腾讯已训练好的模型。公开资料足以说明其在这里扮演的角色，不能据此还原全部底层训练数据或算力。'
 ],[hyPaper+'#S2.SS2.SSS1',hyPaper+'#S2.SS2.SSS2',handbook+'第 2 章']);
 rows(s,[['起点','各语言组从翻译中期训练后的权重起步，学生先生成自己的译文。'],['学习教师分布','给定同一前缀，Chimera 结合参考译法给出下一词元分布，学生用前向 KL 散度学习。'],['按质量改进','GRPO 让同一原文的多个候选按质量竞争。改进后的各组专家随后成为教师。']],{y:208,step:112,label:265,body:20});
 line(s,'例如把 did not rise 译成“上升了”便丢掉否定。奖励要区分语句是否通顺和意思是否准确。');
}
{
 const s=page('为什么一个 Hy-MT2 能翻译 33 种语言？','腾讯在不同任务上选不同教师，更新同一套学生权重',['翻译样本按语言组选教师，通用指令样本交给 Hy Instruct 教师。统一学生从翻译中期训练的权重初始化，在自己生成的前缀上，用反向 KL 散度学习所选教师的下一词元分布。','答辩可用一句话回答：训练时许多专家分别教，使用时同一个模型翻。腾讯发布的 Hy-MT2 支持 33 种语言；我们的界面开放其中 12 种，两个本地适配器分别训练中英课程术语和中英新闻翻译。600 条课程样本覆盖 60 个术语，公开语料版独立从同一基础权重起训。'],[hyPaper+'#S2.SS2.SSS3',src.net,src.app,src.train,'training/data/manifest.json']);
 rows(s,[['按任务选择教师','东亚语言组的翻译样本由对应的翻译专家指导；通用指令样本由 Hy Instruct 教师指导。'],['更新同一个学生','学生用反向 KL 学习各专家的下一词元分布。部署时只需加载统一学生。']],{y:211,step:135,label:258,body:20});
 box(s,'同一句英文，要求译成中文或法语会改变提示。模型权重相同，下一词元的概率也会不同。',72,506,1130,108,20,teal,true);
}
{
 const s=page('先分新闻文档，再抽训练和测试句子','本项目清理新闻文本，按文档划分，并对抽取的句对去重。同一句对的两个翻译方向一起分配。',['新闻 TSV 的空行用于识别文档。固定种子 20261112 打乱文档，然后在各自的文档池中抽样。','原始 443,677 条候选中，基础规则筛去 20,171 条。先检查语言、长度和异常字符，再按文档划分，在各数据池抽样时按两端规范化文本去重。训练池排除与 FLORES dev/devtest 重合的输入，任一方向超过 384 词元就跳过整个句对。'],[src.data,'WMT 2023 General MT Task. https://www2.statmt.org/wmt23/translation-task.html']);
 table(s,[['新闻划分','文档数','独立句对','双向样本','用途'],['训练','6,413','10,000','20,000','更新参数'],['验证','165','200','400','选择检查点'],['测试','193','250','500','比较最终译文']],[220,190,206,203,317],{numeric:[1,2,3],height:268});
 line(s,'另外固定抽取 250 个 FLORES-200 devtest 句对，形成 500 条跨语料测试输入。');
}
{
 const s=page('一条训练记录怎样分词和标注？','沿用第 2 页的英译中样本，拼出与训练脚本一致的词元序列。',['make_prompt 说明源语言、目标语言和输出要求，apply_chat_template 再加入对话角色标记。接上完整参考译文和 EOS，组成长度 45 的 input_ids。','labels 将提示及批内填充标成 −100，使这两类位置不计入交叉熵。目标编号及 EOS 参加损失。翻译新句时只提交提示，由模型逐词元生成译文。'],[src.train,src.app,'models/Hy-MT2-1.8B-HF/chat_template.jinja；nc18_1_line_254147']);
 rows(s,[['提示 · 35 个','聊天模板包住语言要求和英文原文，末尾加入助手开始生成的标记。'],['答案 · 9 个','此外 ｜ ， ｜ 有一些 ｜ 部门 ｜ 很 ｜ 适合 ｜ 提高 ｜ 生产率 ｜ 。'],['结束 · 1 个','追加 EOS，编号 120020。模型同时学习翻译内容和何时停止生成。']],{y:213,step:113,label:236,body:20});
 line(s,'共 45 个词元。提示和填充的标签设为 −100；9 个答案词元和 1 个结束符参与损失。');
}
{
 const s=page('参考译文如何变成一个误差数值？','交叉熵比较模型分给正确词元的概率。下表用假设概率演示计算。',['本页的两个概率仅用于演算，没有记录这条特定句子的逐词概率。在同一位置，正确词的概率越高，该位置的负对数损失越低。','本项目用参考译文监督。若只考虑两个词元，假设教师分布为 (0.8,0.2)，学生为 (0.5,0.5)，前向 KL 约 0.193，反向 KL 约 0.223。若第一词是唯一参考，则普通交叉熵为 −ln(0.5)≈0.693。差别在于监督信号，详情见手册第 2 至 3 章。'],[src.train,'算式采用自然对数；概率为教学示意']);
 table(s,[['已知前缀','正确词元','假设概率 p','此位置损失 −ln p'],['提示 + 此外，','有一些','0.20','1.609'],['同一前缀','有一些','0.80','0.223']],[334,237,238,327],{height:226,numeric:[2,3],highlight:[3]});
 box(s,'只要模型给“有一些”分配的概率提高，这个位置的误差就会减小。',73,497,1125,102,23,teal,true);
}
{
 const s=page('注意力如何利用前文决定译法','Hy-MT2-1.8B 使用 32 层 Transformer，隐藏维度为 2,048',['以 safari 例句说明：模型生成“陆路”时，可利用输入中 overland 与 travel 的联系。这里是机制说明，项目没有测量这两个词的注意力权重。','每层有 16 个查询头和 4 个键值头。因果掩码限制可见位置，生成时只能使用提示、原文及已经生成的前缀。'],[src.net,'Vaswani et al., Attention Is All You Need. https://arxiv.org/abs/1706.03762']);
 formula(s,'Attention(Q, K, V) = softmax(QKᵀ / √dₖ + M) V',30);
 rows(s,[['Q 与 K','每个当前位置用查询 Q 与各可见位置的键 K 计算匹配程度。'],['V 与掩码 M','softmax 给出权重，再对值 V 加权求和。M 屏蔽未来位置。']],{y:366,step:94,label:220,body:20});
}
{
 const s=page('QLoRA 怎样压缩冻结权重','在量化底座上训练低秩参数，同时保留反向传播所需的计算精度',['NF4 为基础权重提供四位表示，双重量化进一步压缩量化常数。bitsandbytes 在相应线性层计算时使用 BF16 路径。','梯度仍需要经过冻结层传播，因此训练还要给中间激活、梯度和优化器状态留空间。'],[src.qlora,'training/common.py 的 load_base',src.mem]);
 rows(s,[['权重存储','224 个四位线性模块使用 NF4，并对量化常数再次量化。'],['数值计算','训练配置指定 BF16 计算。低秩分支保留可训练参数，AdamW 保存其优化器状态。'],['部署格式','完成训练后将选中的适配器转为 GGUF，网页使用 Q8_0 基础模型进行推理。']],{step:110,body:20});
}
{
 const s=page('340.8 万个可训练参数从哪里来？','读取实际适配器文件中第 1 个注意力层的 A、B 张量形状，按 32 层求和。',['以查询投影为例，A 有 8×2048 个元素，B 有 2048×8 个元素，相加得 32768。键和值投影的输出为 512 维，因此增量参数更少。','一个注意力层共有两个 32768 和两个 20480，合计 106496。乘以 32 与训练 summary 实测 trainable_parameters 完全一致。'],[src.net,src.mem,'models/mt-public-peft/adapter_model.safetensors']);
 table(s,[['每层投影','A 的形状','B 的形状','每个投影的参数'],['查询 q、输出 o','8 × 2,048','2,048 × 8','32,768'],['键 k、值 v','8 × 2,048','512 × 8','20,480']],[300,257,250,329],{height:211,numeric:[1,2,3],highlight:[3]});
 box(s,'32 层 × (2 × 32,768 + 2 × 20,480) = 3,407,872',72,482,1125,97,27,teal,true);
}
{
 const s=page('动态填充减少每批的无效计算','实际样本长短不一，训练上限为 384 个词元',['训练样本长度包括指令、原文、译文和结束标记。实测均值约 78.52，95% 分位数为 123，最长为 291。','先随机打乱，每 128 条按长度排序并组成小批，再打乱批顺序。这样同批长短相近，减少 PAD。'],[src.train,src.data]);
 cols(s,[['按最长样本填充','举例：一批长度为 50、52、55、60，各自补到 60。该批共填充 23 个位置。'],['用重算换显存','梯度检查点减少前向时保存的中间激活。反向传播需要这些激活时，再执行对应计算。']]);
 line(s,'本次训练样本实际长度为 37–291 词元，长度筛选保证参考译文完整。');
}
{
 const s=page('拿到报告后，怎样复现这次训练？','手册第 7、8 章给出 Windows 命令、固定版本和每个阶段的验收记录',[
 '从 PDF 附件提取 machine-translation-source.zip，里面有训练、评估、网页代码和两套已训练适配器。大底座、引擎和原始公开语料首次按固定版本获取，也可复用通过哈希校验的缓存。',
 '另开干净目录。按手册装训练环境，用原始语料重建划分，再运行短试跑、正式训练和独立评估。12 月重建的四份公开 JSONL 与原始文件逐字节一致。'
 ],[handbook+'第 7、8 章','reproduce.py；training/prepare_public_data.py；training/train_public.py']);
 rows(s,[['准备材料','从 PDF 提取工程，下载或复用固定版本的基础权重、引擎与原始语料。'],['核对数据','重建四份 JSONL，核对各自的 SHA-256，确认数据与原实验一致。'],['启动训练','先做 4 步显存试跑，再用正式配置完成 1,250 步。按验证损失选择适配器。']],{y:207,step:110,label:226,body:20});
 line(s,'只想先看译文，可直接加载附件内的已训练适配器，跳过重新训练。');
}
{
 const s=page('学习率怎样影响这 1,250 次更新？','AdamW 的学习率先预热再衰减，梯度范数裁剪阈值为 1。',['正式训练将最大学习率设为 0.00002，预热步数取 1250 整除 20，共 62 步。其后线性衰减，下限为峰值的十分之一。','梯度裁剪限制一次更新前的总梯度范数，随后 AdamW 利用一阶与二阶动量调整参数。权重衰减为 0.01。各步的训练损失对应不同微批，因此另设固定验证集跟踪学习进展。'],[src.train,'training/runs/public_v1/history.json']);
 table(s,[['更新步数','学习率（日志）','训练阶段'],['1','3.23 × 10⁻⁷','开始预热'],['62','2.00 × 10⁻⁵','达到峰值'],['625','1.05 × 10⁻⁵','逐步衰减'],['1,250','2.00 × 10⁻⁶','达到设定下限']],[275,411,450],{height:286,numeric:[0,1],highlight:[1]});
 line(s,'第 1 步日志中的 2.549 是裁剪前的梯度范数。裁剪后再执行 optimizer.step()。');
}
{
 const s=page('同一张显卡，两次 4 步试跑各用了多少显存？','固定填充到 384 词元，微批量 4，两次各完成 16 条样本计算',[
 '首次压力试跑用于确定能否启动真实的前向、反向和参数更新。12 月复测在解压出的工程完成，复用相同版本的权重。两次均使用 RTX 4070 Laptop，整卡起点和其他进程的占用会随时间变化。',
 '整卡数据是 NVML 每 100 毫秒采样到的峰值。PyTorch 已分配是本进程的分配器口径，因此两列不能相加。正式作业的峰值单独见下一页。'
 ],[src.mem,'results/reproduction_smoke.json',handbook+'第 11 章']);
 const fmt=(r,k)=>r[k].toLocaleString('en-US',{minimumFractionDigits:1,maximumFractionDigits:1});
 table(s,[['实测对象','更新次数','整卡峰值（MiB）','Torch 已分配峰值（MiB）'],...[[report.smoke,'正式训练前试跑'],[replay,'12 月复测']].map(([r,name])=>[name,String(r.optimizer_steps),fmt(r,'device_peak_mib'),fmt(r,'torch_peak_allocated_mib')])],[282,174,307,373],{height:230,numeric:[1,2,3],highlight:[2]});
 line(s,'12 月复测耗时 9.74 秒，整卡峰值 5.82 GiB。完整训练的 7.49 GiB 来自原 1,250 步作业。',526);
}
{
 const s=page('20,000 条样本训练的整卡峰值为 7.49 GiB','训练耗时 55.6 分钟，模型参数均位于本机 GPU',['整卡峰值是每 100 毫秒一次的 NVML 采样，包含桌面等其他进程。PyTorch 已分配与保留显存各自单独统计，三类不能相加。','本机报告总显存 8188 MiB，采样峰值 7671.8 MiB，差值约 516 MiB。可复现的结论限于本次长度、微批量和环境。'],src.mem);
 const mm=[report.smoke,report.train];
 chart(s,'bar','显存峰值（GiB）',['固定长度试跑','正式训练'],[['整卡','device_peak_mib',teal],['Torch 已分配','torch_peak_allocated_mib','#B96A2D'],['Torch 保留','torch_peak_reserved_mib','#85999F']].map(([name,key,fill])=>({name,fill,values:mm.map(r=>+(r[key]/1024).toFixed(4))})),8.5,'training/runs/public_smoke_b4_384/summary.json 和 public_v1/summary.json，单位 GiB。',{major:2});
 side(s,'约 516 MiB','显卡报告容量与整卡采样峰值之间的差额。桌面和其他程序也会占用这部分空间。');
 line(s,'整卡每 100 ms 采样一次。PyTorch 保留的显存中已包含已分配部分。');
}
{
 const s=page('训练结束，保存的到底是什么？','最佳适配器用于推理，训练检查点还保存继续优化所需的状态。',['每 250 步保存一次可恢复检查点，同时若固定验证集损失下降，就覆盖 best_adapter。最高步数和最佳步数在这次运行中恰好一致。','正式运行的训练前后适配器参数哈希不同，搭配日志和权重文件，可以核对确实完成过更新。部署阶段将选定的 PEFT 适配器转换为约 6.83 MB 的 GGUF 增量文件，推理时与 Q8 底座配合加载。'],[src.train,src.mem,'training/runs/public_v1/best_step.json、results/public_model_manifest.json']);
 rows(s,[['选择最佳权重','对留出的 400 条样本只前向评分，按有效目标词元加权。保存验证损失最低的适配器。'],['支持断点续训','另外保存优化器、全局步数、批次顺序与游标、随机数状态，恢复后接着原批次训练。'],['供推理加载','导出最佳 A、B 矩阵。部署端将其作为独立增量，配合同一份 Q8 基础权重生成译文。']],{y:211,step:115,label:247,body:20});
 line(s,'从交付的 PEFT 重新导出 GGUF，256 个增量张量的名称、形状、类型与字节逐项一致。');
}
{
 const s=page('从序列建模到参数更新','翻译系统如何使用课程中的序列建模与反向传播',['翻译模型依据原文和已经生成的词元预测下一词元。因果掩码限制每个位置可见的上下文。','通过链式法则把译文的预测误差传回低秩矩阵，再用 AdamW 更新适配器。'],['training/common.py',src.train]);
 cols(s,[['序列建模','把原文和翻译要求编码为词元序列。模型逐步预测译文，直到生成结束词元或达到长度上限。'],['反向传播','前向计算得到预测，损失衡量误差，梯度沿计算图传播。翻译训练把可更新参数限制在适配器中。']]);
 line(s,'课程中的两个问题在本项目相遇：模型能利用哪些上下文，哪些参数接收梯度更新？');
}
{
 const s=page('怎样公平比较三个模型？','同一句原文、同一个 Q8 底座、同一组解码设置', ['正式作业三种模式各生成 1,088 条，共 3,264 条。12 月复核用这些历史预测重算全部指标和四个配对区间，得到与原摘要相同的结果。','chrF++ 用字符和词的 n-gram 衡量与参考译文的重合。项目先对每句单独打分再取平均；改写、省略或术语错误还需要看原文。'],src.eval);
 rows(s,[['公开测试','新闻评论和 FLORES 各 250 个中英句对；每对两个方向，合计 1,000 条。'],['领域检查','另有课程术语 64 条、日常及多语 24 条，用来观察微调对原有任务的影响。'],['评分口径','逐句计算 chrF++，再取平均。三种模式都使用相同参考译文。']],{step:108});
 line(s,'12 月用原有的 3,264 条译文重算了全部指标和四个配对区间，均与原评估摘要一致。');
}
{
 const s=page('拆开翻译方向，观察各自的变化','每一行比较同一批 250 条原文',['按方向分开比较，更容易看到具体变化。新闻英译中，600 条适配器略低于基础，公开语料适配器升至 30.25。','目标语言不同会改变字符重合的分布，不能从中英文的分数差直接判断谁更容易翻译。'],src.eval);
 const defs=[['新闻 · 英译中','news_test','en->zh'],['新闻 · 中译英','news_test','zh->en'],['FLORES · 英译中','flores_test','en->zh'],['FLORES · 中译英','flores_test','zh->en']];
 table(s,[['测试方向','基础模型','600 条课程样本','20,000 条公开样本'],...defs.map(([n,d,l])=>[n,...modes.map(m=>score(d,m,l).toFixed(2))])],[292,211,293,340],{numeric:[1,2,3],highlight:[3],height:315});
 line(s,'四个方向中，公开语料版均取得最高点估计；FLORES 中译英仅比课程版高 0.03 分。');
}
{
 const s=page('0.08 分的差距有多可信？','按双语句对做 2,000 次配对 bootstrap，估计均值差的 95% 区间',['每次在 250 个句对中有放回抽样，同时保留两个翻译方向和各模型输出，让比较始终配对。','FLORES 上公开语料版与 600 条版的区间跨过零，数据支持两者接近，无法确认稳定领先。'],src.eval);
 const defs=[['新闻','基础模型','news_test/public_data_minus_base'],['新闻','600 条版','news_test/public_data_minus_small_data'],['FLORES','基础模型','flores_test/public_data_minus_base'],['FLORES','600 条版','flores_test/public_data_minus_small_data']];
 const signed=n=>(n>0?'+':'')+n.toFixed(2);
 table(s,[['测试集','公开语料版对比','均值差','95% 区间'],...defs.map(([n,m,k])=>{const a=report.evaluation.paired_comparisons[k];return [n,m,signed(a.mean_delta),a.paired_bootstrap_95ci.map(signed).join(' 至 ')];})],[211,328,206,391],{numeric:[2,3],highlight:[3],height:310});
 line(s,'新闻测试的两个区间都高于零。FLORES 上，两套微调模型的差值区间包含零。');
}
{
 const ex=report.examples[1];
 const s=page('对照译文：模型找回了“陆路”','FLORES 的固定展示样例，英文译为中文',['先请听众注意原文 overland travel，然后读出两种译文的结尾。公开语料版补回了陆路信息。','参考译文把 safari 写作“游猎 (safari)”，两种模型都保留了英文。译例能定位得失，模型优劣仍看整组测试。'],[src.pred,'样例 flores200_devtest_809_en_zh']);
 rows(s,[['原文',ex.text],['基础模型',ex.base],['公开语料版',ex.public_data]],{y:204,step:121,label:204,body:20});
 line(s,'参考译文以“通过陆路旅行”表达 overland travel，并将 safari 译为“游猎”。');
}
{
 const pred=(await fs.readFile(path.join(root,'training/results/public_evaluation/predictions.jsonl'),'utf8')).trim().split(/\r?\n/).map(x=>JSON.parse(x)).find(x=>x.id==='nc18_1_line_343484_en_zh'&&x.mode==='public_data');
 const s=page('误译复盘：流畅的句子也会译错专名','新闻测试样例，检查译文有没有指向同一个对象',['这条用于解释一种具体失败，不用于估算术语错误的发生率。','原文的缩写被替换成未经参考译文支持的中文名称。此处可以在网页对指定术语作提示，然后人工核对输出；此例没有进行修复后的评分。'],[src.pred,'样例 nc18_1_line_343484_en_zh']);
 rows(s,[['原文',pred.text],['公开语料版',pred.prediction],['参考译文',pred.reference]],{y:213,step:108,label:210,body:21});
 line(s,'核对方法：从原文圈出 C. auris，再对照参考译文检查专名是否保真。',579);
}
{
 const s=page('这次微调的收获与下一步','新闻测试得分提高，课程术语检查仍是 600 条样本训练的适配器得分最高。',['收尾时可直接跳到系统网页，演示切换基础与公开语料两种模式。','个人实现的重点是可复现的数据划分、低显存实测、成对评估与适配器接入。Transformer、LoRA 和基础模型均沿用公开方法。','后续优先补充经过人工核对的术语与日常双语句，继续保留独立测试，再测收益与回退。'],[src.train,src.mem,src.eval,src.app]);
 rows(s,[['个人实现','清洗并划分真实语料；完成本地微调、显存测量、质量对照及网页集成。'],['设计特点','同一底座按需加载不同适配器，用户可在同一原文上直接比较译文。'],['下一步','若要分清数据量的影响，应在同一新闻训练池取多个规模，固定测试集与训练预算后比较。']],{y:218,step:112,label:229});
 line(s,'64 条课程术语检查的逐句平均 chrF++：基础模型 58.66，课程版 61.65，公开语料版 59.35。');
}
if(deck.slides.items.length!==30)throw Error('Expected 30 slides');
const candidate=path.join(build,'candidate.pptx');
await (await PresentationFile.exportPptx(deck)).save(candidate);
const reference=process.env.SLIDES_REFERENCE;
const sha=createHash('sha256').update(await fs.readFile(reference)).digest('hex');
const outputDir=process.env.SLIDES_OUTPUT_DIR || path.join(docs,'output');
await fs.mkdir(outputDir,{recursive:true});
const result=await finalizePresentation({workspaceDir:root,candidatePath:candidate,finalPath:path.join(outputDir,'presentation.pptx'),
 explicitTotalSlideCount:30,requiredNativeTableOwnerSlides:tableSlides,requiredNativeChartOwnerSlides:chartSlides,materializeLiteralChartWorkbooks:true,
 chartSources:Object.fromEntries(chartNotes.map((s,i)=>['ppt/slides/charts/chart'+(i+1)+'.xml',s])),
 fontPolicy:{basis:'reference',families:[font],referencePath:reference,referenceSha256:sha},
 pythonExecutable:runtime+'/python/python.exe',integrityValidatorPath:skill+'/container_tools/inspect_presentation_package_integrity.py',layoutValidatorPath:skill+'/container_tools/inspect_presentation_layout_geometry.py',
 layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-bullet-geometry',...tableSlides.flatMap(n=>['--require-native-table-slide',String(n)])],
 verifyArtifactToolImport:true,receiptPath:path.join(build,'validation-'+Date.now()+'.json')});
console.log(result.finalPath);
