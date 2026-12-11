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
uv pip install --python .venv/bin/python "whisperlivekit[mlx-whisper]" transformers

# 2. 编译录音程序
cd tap-capture
swiftc -O -import-objc-header TapBridge.h \
  -framework Foundation -framework CoreAudio -framework AudioToolbox \
  -o tap-capture main.swift tap_helper.m
cd ..

# 3. 下载模型（见下方“模型”一节）
```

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
```

## 运行

```bash
./run.sh
```

会自动清理占用端口、启动界面并打开 <http://127.0.0.1:8765>。按 `Ctrl+C` 停止。

页面打开即开始采集，点「停止」或关闭页面结束。

## 设计说明

```
Core Audio Tap → PCM 16k → 停顿分段 → faster-whisper → LLM 纠错 → LLM 翻译 → 浏览器
```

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

## 已知限制

- 只采集系统音频（对方的声音），**不含自己的麦克风**
- 静音段落偶尔仍会产出短幻觉片段
- 同时打开多个页面时，后打开的会接管录音设备
- 仅适配 macOS

## 许可

MIT
