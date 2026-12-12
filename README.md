# meeting-asr

实时英文会议字幕 + 中文翻译，跑在 macOS 本地。

用 **Core Audio Tap** 直接采集系统音频（无需安装 BlackHole 等虚拟声卡），
本地 **faster-whisper** 转写，再用任意 OpenAI 兼容 LLM 做**识别纠错**和**逐句翻译**，
浏览器里显示中英对照。

![界面示意](docs/screenshot.png)

## 特性

- **免虚拟声卡**：用 macOS 14.2+ 的 Core Audio Tap 采集系统音频，不劫持默认输入输出设备，不影响你正常说话
- **本地识别**：faster-whisper + CTranslate2，实测 RTF ≈ 0.1（约 9 倍实时）
- **按停顿分段**：只在检测到语音停顿处切分并解码，不重复解码历史音频，延迟不随会议时长累积
- **说话人区分**：基于 sherpa-onnx（pyannote 分段 + CAM++ 声纹），纯 CPU、无需联网。
  实测在官方多人测试音频上说话人数全部识别正确（2/2/2/4）。
  同一人的声纹余弦相似度 0.62–0.78，不同人 0.19–0.21，所以区分有充足余量
- **同时采集麦克风**：录音程序输出双声道（左=对方系统音频，右=我方麦克风），我方发言标为「我」并单独识别
  - 需要麦克风权限；`capture.mic: false` 可关闭
  - **外放时会过滤回声**：扬声器漏进麦克风的声音会被识别并丢弃，不会出现重复字幕
- **中英双语识别**：默认使用多语言模型 `whisper-small.ml`，每段自动检测语言
  - **英文** → 显示原文 + LLM 纠错 + 中文翻译
  - **中文** → 显示简体中文原文 + LLM 纠错，**不再重复翻译**
  - 中文自动转简体（Whisper 默认会漂到繁体）

- **数字高亮**：实时从字幕中抽取**金额 / 倍数 / 增长率 / 日期**，在字幕里**加粗并黄色底色**标出，开会时一眼扫到数字。同时把口语数字归一化（用于落盘的纪要）
  - `twelve percent` → `+12%`，`three point one percent` → `-3.1%`（方向由 grew/fell 判断）
  - `1.2 million dollars` → `$1.2M`，`12x EBITDA` → `12x EBITDA`
  - `October 2026` → `2026-10`，`Q3` → `Q3 2026`（补全会议年份）
- **会议落盘 + 纪要**：点「结束会议并生成纪要」，自动产出
  - `transcript.jsonl`：逐句转写（时间戳 / 发言人 / 英文 / 中文 / 数字）
  - `minutes.md`：LLM 生成的纪要、关键财务数据、讨论要点、**待办清单**、数字清单、完整转写
  - 未配置 LLM 时也会生成纪要（机械统计版），不会丢数据
- **LLM 事后纠错**：修正 `slaw → SLA`、`this core → this quarter` 这类误识别，比热词偏置副作用小
- **逐句翻译**：先纠错再翻译，保证中英一致
- **打开即用**：页面自动开始监听，无时长设置
- 单条命令启动，配置集中于 `config.yaml`

## 环境要求

- macOS 14.2 以上（Core Audio Tap）
- Python 3.11–3.13（推荐 3.12）
- 授权：系统设置 → 隐私与安全性 → **屏幕与系统音频录制**

## 安装

```bash
# 1. 依赖
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python "whisperlivekit[mlx-whisper]" transformers sherpa-onnx opencc-python-reimplemented

# 2. 编译录音程序
cd tap-capture
swiftc -O -import-objc-header TapBridge.h \
  -framework Foundation -framework CoreAudio -framework AudioToolbox \
  -o tap-capture main.swift tap_helper.m
cd ..

# 3. 下载模型（见下方“模型”一节）
```

## 多语言模型（约 940 MB 下载，转换后 240 MB）

默认配置使用多语言版 `whisper-small`，中英都能识别。安装：

```bash
mkdir -p models/whisper-small.ml && cd models/whisper-small.ml
BASE=https://modelscope.cn/models/openai-mirror/whisper-small/resolve/master
for f in config.json model.safetensors tokenizer.json preprocessor_config.json \
         generation_config.json added_tokens.json special_tokens_map.json \
         tokenizer_config.json normalizer.json vocab.json merges.txt; do
  [ -f "$f" ] || curl -sLO "$BASE/$f"
done
cd ../..

# 转成 CTranslate2 格式
.venv/bin/python -c "
from ctranslate2.converters import TransformersConverter
TransformersConverter('models/whisper-small.ml').convert(
    'models/whisper-small.ml-ct2', quantization='int8')
"

# faster-whisper 需要 tokenizer.json，否则会尝试联网下载
cp models/whisper-small.ml/tokenizer.json models/whisper-small.ml-ct2/
cp models/whisper-small.ml/preprocessor_config.json models/whisper-small.ml-ct2/
```

> 只开英文会议时，可换回英文专用模型 `models/whisper-small.en-ct2` 并把 `asr.language` 设为 `en`，更快更准。

## 说话人区分模型（约 35 MB）

多人会议需要这两个 ONNX 模型，放到 `models/diarization/`：

```bash
mkdir -p models/diarization && cd models/diarization
BASE=https://github.com/k2-fsa/sherpa-onnx/releases/download

# 1. pyannote 语音分段（约 6 MB）
curl -LO "$BASE/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2"
tar xjf sherpa-onnx-pyannote-segmentation-3-0.tar.bz2 && rm *.tar.bz2

# 2. 3D-Speaker CAM++ 声纹（英文，约 28 MB）
curl -LO "$BASE/speaker-recongition-models/3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx"
cd ../..
```

> 中文为主的会议可换用
> `3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx`，并在 `config.yaml` 里改 `speakers.embedding_model`。

## 模型

仓库不含模型文件（每个约 400–600 MB）。需要 `models/whisper-small.en-ct2/`
（CTranslate2 格式）。从 Hugging Face 或 ModelScope 下载原格式后转换：

```bash
mkdir -p models/whisper-small.en
cd models/whisper-small.en
for f in config.json model.safetensors tokenizer.json preprocessor_config.json \
         generation_config.json added_tokens.json special_tokens_map.json \
         tokenizer_config.json normalizer.json vocab.json merges.txt; do
  curl -sLO "https://www.modelscope.cn/models/openai-mirror/whisper-small.en/resolve/master/\$f" &
done
wait
cd ../..

.venv/bin/python -c "
from ctranslate2.converters import TransformersConverter
TransformersConverter('models/whisper-small.en').convert(
    'models/whisper-small.en-ct2', quantization='int8')
"
```

> Hugging Face 在部分网络环境下极慢，ModelScope 通常更快（实测 17 MB/s）。

## 配置

编辑 `config.yaml`，至少填入 LLM 密钥：

```yaml
llm:
  base_url: "https://api.siliconflow.cn/v1"
  api_key: ""          # 你的密钥；也可设环境变量 LLM_API_KEY
  model: "deepseek-ai/DeepSeek-V4.1-Flash"

asr:
  model_dir: "models/whisper-small.en-ct2"
  hotwords: ""         # 建议留空，见下方说明

speakers:
  enabled: true        # 说话人区分
  match_cosine: 0.45   # 调高 -> 分出更多发言人；调低 -> 更容易合并

numbers:
  enabled: true        # 数字高亮 + 纪要里的数字清单

output:
  dir: "sessions"      # 会议纪要输出目录
```

## 运行

```bash
./run.sh
```

会自动清理占用端口、启动界面并打开 <http://127.0.0.1:8765>。按 `Ctrl+C` 停止。

页面打开即开始采集。使用顺序：

1. 页面自动进入「正在加载识别模型…」，加载约 9 秒。**这段时间的音频会被缓冲**，不会丢失开头。
2. 状态变成「聆听中」后开始正常出字幕，每句带发言人标签（发言人 1 / 2 / …）。
3. 字幕里的数字/日期会**加粗+黄色底色**高亮；右侧栏显示**发言人**列表（谁说了多少条）。
4. 会议结束点 **「结束会议并生成纪要」**，产出写到 `sessions/<会议ID>/`：
   - `transcript.jsonl` 逐句转写
   - `minutes.md` 纪要 + 待办 + 数字清单

### 自定义纪要保存目录

页面上方「纪要保存目录」可以填任意文件夹，点「保存」（或按回车）：

- 支持 `~/Documents/Meetings` 这样的写法；留空则用默认 `sessions/`
- 保存前会**实际试写一次**，目录不存在会自动创建，不可写会明确报错
- 写进 `config.local.yaml`（已被 gitignore），重启后依然生效
- 每个会议在下面单独建子文件夹：`<目录>/<会议ID>/{transcript.jsonl, minutes.md}`
- **会议中途改目录也能用**：已写入的转写会一起迁移过去，不会把同一场会议拆成两处

也可以在终端直接调用：

```bash
curl -X POST http://127.0.0.1:8765/api/end
```

## 测试

```bash
.venv/bin/python tests/test_features.py
```

覆盖数字抽取/归一化、纪要生成（含无 LLM 的降级路径）、说话人模型加载。

## 设计说明

```
Core Audio Tap → PCM 16k → 停顿分段 → faster-whisper → 说话人区分 ┐
                                                            ├→ 数字高亮 → LLM 纠错 → LLM 翻译 → 浏览器
                                                            └→ transcript.jsonl → 结束会议 → minutes.md
```

**为什么说话人区分直接用 sherpa-onnx，而不是自己写聚类？**

先写了 MFCC 聚类的原型，实测即便在干净的合成语音上也只有 5–8/8 句分对。
sherpa-onnx 提供的是成熟的 pyannote 分段 + CAM++ 声纹流水线，纯 ONNX、CPU 可跑、
模型共约 35 MB。

但**不能直接调用它的 OfflineSpeakerDiarization 整段跑**，实测三种用法都有问题：

| 用法 | 实测结果 |
|---|---|
| 每句单独 diarize | 每次重新编号，4 人音频只报出 1 个发言人 |
| 累积全部音频重跑 | 240 s 音频耗时 14 s（RTF 0.06 且随会议增长），会拖住字幕；拼接测试音频还虚报到 6 人 |
| 滑动窗口 | 每个窗口独立聚类，说话人数在 2–5 之间漂移 |

所以这里拆成两步：**分段**用 sherpa 找"谁在何时说话"，**身份聚类**自己做，
用 CAM++ 的 512 维声纹在整场会议范围内 search/add，发言人在首尾保持一致。

一个关键修正：**短片段不新开发言人**。实测同一个人 0.54 s 的片段，声纹相似度只有
0.34–0.36（完整片段是 0.78），如果允许它开新身份，会不断冒出"新发言人"。
现在短片段只匹配已有身份，错误从"多出一个人"变成"归给当前说话人"，更符合听感。

**为什么数字抽取用规则而不是 LLM？**

逐句实时运行，每句都调 LLM 会让延迟翻倍且不稳定。规则抽取确定性强——
同一句话永远产出同样的卡片，这对要进纪要的数字很重要。LLM 只在最后写纪要时使用，
并且被要求**逐字复用**已抽取的数值，不许重新计算。

两个实测踩过的坑：
- `three point one percent` 会被切掉前半句只剩 `one percent`，因为分词器从后往前匹配。
  改为"先找单位、再往前找完整数字串"。
- `8.4 percent` 会被回溯匹配成 `4 percent`，需要数字起始边界保护。

**为什么不用 WhisperLiveKit 的流式策略？**

| 方案 | 实测结果 |
|---|---|
| LocalAgreement | 8.1 s 音频触发 11 次重复解码，RTF 1.36 → 字幕越跑越落后 |
| SimulStreaming | 延迟约 0.3 s，但配合本地转换模型时**间歇返回空文本** |
| 直接分段解码（本项目） | **RTF ≈ 0.065–0.1**，文本完整稳定 |

**为什么不用热词偏置？**

热词会强制解码器偏向预设词，实测导致静音段幻觉（凭空出现 `please.`）
和前缀粘连（`ARR-Qbernetes`）。改为识别后用 LLM 结合上下文纠错，只改真实说出的内容。

**为什么纠错和翻译是串行的？**

并行只需 0.8 s，但翻译会拿到未纠错的文本，中文里仍然出现 `slaw`。
串行保证中文基于纠错后的英文。二者都在线程池执行，不阻塞英文字幕推送。

**为什么先开录音再加载模型？**

faster-whisper 在本机加载模型要 8.6 秒。原先的顺序是先加载再录音，实测导致
会议开头说的话被吞掉（在 +1.5 s 说话时产出 0 条字幕）。现在录音先启动，
加载期间的音频进缓冲区，模型就绪后回放，开场不再丢失。

## 已知限制

- 换回英文专用模型（`models/whisper-small.en-ct2` + `language: en`）时更快更准，但**无法识别中文**，中文片段会被检测并跳过
- 麦克风为可选（`capture.mic`）。开启时需要系统「麦克风」权限，未授权会导致录音启动卡住
- 说话人按声纹聚类，**同一人声线变化大（感冒、切换音量）时可能被拆成两个人**，
  反之声音很像的两人可能被合并。面板里看到异常可调 `speakers.match_cosine`
- 静音段落偶尔仍会产出短幻觉片段
- 同时打开多个页面时，后打开的会接管录音设备
- 仅适配 macOS

## 许可

MIT
