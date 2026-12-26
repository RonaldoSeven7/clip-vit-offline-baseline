# CLIP ViT-B/32 最小推理

从保存目录运行，或向 Python 传入脚本的绝对路径。使用原有 GPU 版解释器。脚本调用官方 CLIP 的本地图像预处理和分词，执行整图和文本编码、归一化余弦相似度和候选排序。输出为单张图像的一次运行，不应作为数据集准确率。

```powershell
$py = 'D:\Moshishibie\pytorch\.venv\Scripts\python.exe'
$entry = 'D:\桌面文件\gradduate\研究代码\clip_baseline\run_clip.py'
& $py -X utf8 -B $entry --check
```

## 准备本地文件

- 代码使用 [OpenAI CLIP 源码 d05afc4](https://github.com/openai/CLIP/tree/d05afc436d78f1c48dc0dbf8e5980a9d471f35f6) 及源代码目录中的 BPE 词表。应指向核验后的本地副本根目录。官方依赖列表见 [requirements.txt](https://github.com/openai/CLIP/blob/d05afc436d78f1c48dc0dbf8e5980a9d471f35f6/requirements.txt)。
- 现有 GPU 版 torch、torchvision 及 Pillow 由原解释器提供。若缺少其他模块，只在项目隔离目录补齐，使用 `--deps`。启动命令的 `-B` 也避免在原环境模块旁写入字节码缓存。
- 准备经校验的本地 OpenAI ViT-B-32.pt。下载须按项目审批执行。脚本要求其内容匹配官方源代码公布的 SHA-256。权重 URL 和校验值见 [官方模型定义](https://github.com/openai/CLIP/blob/d05afc436d78f1c48dc0dbf8e5980a9d471f35f6/clip/clip.py#L27-L37)。
- 准备有使用依据的鸟类图片，记录图像来源和许可。候选标签与提示建议使用英文，起步用 3–5 个。示例路径在实际运行前换成已有路径。

如果没有可用的官方源码或小依赖，以下命令可作为隔离准备方案。取得需要的批准后执行，`--target` 只能指向新建的项目目录，`--no-deps` 禁止解析 torch 和 torchvision 等传递依赖。只补齐已确认缺失的包。包版本面向当前 CPython 3.13 x64，`regex` 需使用该平台的 wheel。

```powershell
$baseline = 'D:\桌面文件\gradduate\研究代码\clip_baseline'
$clipSource = Join-Path $baseline 'vendor\CLIP'
$clipDeps = Join-Path $baseline '.deps'
New-Item -ItemType Directory -Path (Split-Path -Parent $clipSource) -Force | Out-Null
git clone https://github.com/openai/CLIP.git $clipSource
git -C $clipSource checkout --detach d05afc436d78f1c48dc0dbf8e5980a9d471f35f6
& $py -X utf8 -B -m pip install --target $clipDeps --only-binary=:all: --no-deps 'ftfy==6.3.1' 'wcwidth==0.2.13' 'packaging==25.0' 'regex==2025.11.3' 'tqdm==4.67.1' 'colorama==0.4.6'
```

## 运行

```powershell
$baseline = 'D:\桌面文件\gradduate\研究代码\clip_baseline'
$runArgs = @(
  '--clip-source', (Join-Path $baseline 'vendor\CLIP'),
  '--deps', (Join-Path $baseline '.deps'),
  '--weights', (Join-Path $baseline 'models\ViT-B-32.pt'),
  '--image', (Join-Path $baseline 'samples\example.jpg'),
  '--candidate', 'American robin=a photo of an American robin',
  '--candidate', 'blue jay',
  '--candidate', 'European starling',
  '--output', (Join-Path $baseline 'result-example.json')
)
& $py -X utf8 -B $entry @runArgs
```

如果所有小依赖已可导入，省略 `--deps` 参数。若有可信真值，可加上 `--truth 'American robin'` 记录这一张图是否预测正确。输出包含权重和图片校验值、设备、按输入顺序列出的候选及余弦分数、排序和预测。耗时区分加载、CPU 图像预处理和文本分词、单次同步推理。显存报告区分 PyTorch 进程分配及保留峰值与整张卡的可用空间。推理计时包含数据传输，不是 GPU 内核计时。已有结果文件不会被覆盖。权重缺失、校验失败或 CUDA 运行失败时，脚本返回非零退出码并输出错误。

## 已知局限与后续展望

- 本仓库为入门级离线推理基线脚本（226 SLOC），不含预训练权重与测试样例图片。
- **后续展望**：补充 Zero-shot 分类演示输出样例、多数据集评测脚本与命令行参数说明。
