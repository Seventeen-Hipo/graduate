# 基于 YOLOv8 的多类水果检测与计数

项目从图片中检测 12 类水果，输出每一类的数量、总数和带标注的图片。模型以 YOLOv8s 为基础，支持 CBAM、残差 CBAM、Soft-NMS 和多尺度融合。

仓库提供源码、配置和单元测试。图片、逐图复核记录、训练权重和实验输出由使用者在本地准备。

## 安装与测试

在项目根目录用 Python 3.10 和 PowerShell 执行以下命令。单元测试使用合成输入，无需下载数据集或模型权重。

```powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py -m unittest discover -s tests -v
```

## 检测与计数

已有本项目训练的 CBAM 权重时，将其放在 `weights/best.pt`，把待检测图片放在 `examples/`。也可以将 `--source` 换成单张图片的路径。

```powershell
& $py predict.py --source examples --weights weights/best.pt --device cpu
& $py count.py --source examples --weights weights/best.pt --device cpu
```

两条命令分别将标注图、逐图 JSON 和汇总表写入 `results/predict/` 和 `results/count/`。使用基线权重时加上 `--variant baseline`。使用首张 GPU 时将 `--device cpu` 改为 `--device 0`。

## 训练与评估

1. 按 [默认配置](../configs/default.yaml) 中的来源与类别映射准备 `datasets/fruits.zip` 和 `datasets/lvis.zip`。将训练所需的原版 YOLOv8s 初始化权重放到 `weights/yolov8s.pt`。
2. 首次使用时，将 [空白复核模板](../configs/review.example.yaml) 复制为 `configs/review.yaml`，根据自己的数据填写分组、排除项和标注修正。运行 `& $py prepare.py --audit-only`，在 `datasets/.audit/preview.json` 中查看划分。
3. 完整评估需要 `configs/scenes.csv`。按预览中的测试集逐图填写，每张图一行。用 `stacked` 的 0 或 1 表示是否堆叠，逐类计数和总数应与标注一致。表头如下。

```text
id,total,stacked,scene,quality,apple,banana,orange,grape,strawberry,pineapple,mango,kiwi,watermelon,pear,peach,lemon
```

完成复核后，在新的输出目录中依次执行以下命令。

```powershell
& $py prepare.py
& $py verify.py --data
& $py train.py --smoke
& $py train.py --tune
& $py evaluate.py
& $py verify.py
```

`--smoke` 用小批样本检查训练和重载流程，`--tune` 比较学习率后训练基线与 CBAM 模型。训练记录保存在 `runs/`。已有基线模型时可使用 [微调配置](../configs/refine.yaml)，独立重跑主实验可使用 [重复实验配置](../configs/repeat.yaml)。
