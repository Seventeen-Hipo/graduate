"""在 Ultralytics 8.1.47 的 DetectionTrainer 上实现可恢复、离线的双结构训练。"""

import gc
import math
import platform
import random
import sys
import time
import warnings
from importlib.metadata import version

import numpy as np
import torch
from ultralytics.models.yolo.detect import DetectionTrainer

from src import NAMES, ROOT, SPLITS
from src.data.augment import occlude
from src.data.prepare import verify
from src.engine.refinement import balanced_dataset, initialize, validation
from src.models.detector import build, load
from src.utils.io import device, read_json, sha256, write_json


def environment():
    packages = (
        "torch",
        "torchvision",
        "ultralytics",
        "opencv-python",
        "numpy",
        "matplotlib",
        "scipy",
        "thop",
        "pillow",
        "pyyaml",
    )
    return dict(
        python=sys.version,
        platform=platform.platform(),
        packages={n: version(n) for n in packages},
        cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(),
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    )


def save_pt(path, obj):
    # 原子替换可保证写入过程中断时上一次完整的 last.pt 仍然有效。
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def replay_sampler(loader, completed, close_at):
    """重放已经走过的批次索引。只读取最后的增强缓存，避免从第 1 轮顺序重新采样。"""
    if not completed or loader.num_workers:
        return
    # Ultralytics 8.1.47 的 InfiniteDataLoader 外层为无限循环，内层是单轮 BatchSampler。
    sampler = loader.batch_sampler.sampler
    for epoch in range(completed):
        batches = iter(sampler)
        order = [idx for _ in range(len(loader)) for idx in next(batches)]
        # 关闭 Mosaic 时会重置迭代器，其他轮次均耗尽当前随机排列。
        if epoch + 1 != close_at:
            next(batches, None)
    dataset = loader.dataset
    if completed < close_at and getattr(dataset, "max_buffer_length", 0) > 1:
        for idx in order[-(dataset.max_buffer_length - 1) :]:
            dataset.load_image(idx)


def scalars(x):
    """预热期间的学习率可能是 NumPy 标量，保存为标准 Python 类型。"""
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, dict):
        return {k: scalars(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return type(x)(scalars(v) for v in x)
    return x


class FruitTrainer(DetectionTrainer):
    def __init__(self, cfg, folder, variant, hp, manifest, resume, smoke):
        self.cfg = cfg
        self.variant = variant
        self.manifest = manifest
        self.restart = resume
        self.smoke = smoke
        self.refine = cfg["finetune"]["initial"] is not None
        self.step = 0
        data = ROOT / cfg["dataset"]
        dev = device(cfg)
        opts = dict(
            hp,
            task="detect",
            model="yolov8s.yaml",
            data=str(data / "data.yaml"),
            project=str(folder.parent),
            name=folder.name,
            exist_ok=True,
            seed=cfg["seed"],
            deterministic=True,
            device=dev.replace("cuda:", ""),
            imgsz=cfg["imgsz"],
            amp=False,
            save=True,
            plots=False,
            val=True,
            verbose=False,
            max_det=cfg["post"]["max_det"],
            iou=cfg["post"]["iou"],
            conf=cfg["post"]["floor"],
        )
        if self.refine:
            opts["freeze"] = cfg["finetune"]["freeze"]
            self.val_rows = [r for r in read_json(data / "manifest.json") if r["split"] == "val"]
        super().__init__(overrides=opts)
        self.add_callback("on_train_batch_end", self.monitor)

    def get_dataset(self):
        # 只使用本地已校验的文件，避免通用 YAML 检查器触发字体或数据下载。
        root = ROOT / self.cfg["dataset"]
        self.data = {"path": str(root), "names": dict(enumerate(NAMES)), "nc": len(NAMES)}
        for split in SPLITS:
            self.data[split] = str(root / split / "images")
        if self.smoke:
            # 训练端纳入最密集样本以检查显存，验证端仅抽取验证集。
            rows = read_json(root / "manifest.json")
            for split, size in (("train", 16), ("val", 8)):
                pool = sorted(
                    (r for r in rows if r["split"] == split), key=lambda r: len(r["labels"]), reverse=True
                )
                selected = [pool[0]] + random.Random(self.cfg["seed"]).sample(pool[1:], size - 1)
                path = self.save_dir / (split + ".txt")
                path.write_text(
                    "\n".join(str(root / split / "images" / (r["id"] + ".jpg")) for r in selected),
                    encoding="utf8",
                )
                self.data[split] = str(path)
        return self.data["train"], self.data["val"]

    def build_dataset(self, img_path, mode="train", batch=None):
        dataset = super().build_dataset(img_path, mode, batch)
        if self.refine and mode == "train" and not self.smoke:
            return balanced_dataset(dataset, self.cfg["finetune"])
        return dataset

    def setup_model(self):
        if self.refine:
            self.model = initialize(self.cfg, self.variant, self.manifest)
        else:
            self.model = build(self.variant, ROOT / self.cfg["weights"])
        self.params = sum(p.numel() for p in self.model.parameters())
        if self.restart:
            state = torch.load(self.last, map_location="cpu", weights_only=True)
            if (state["manifest"], state["variant"]) != (self.manifest, self.variant):
                raise ValueError("续训权重与当前任务不符")
            self.model.load_state_dict(state["model"])
            return state

    def resume_training(self, ckpt):
        if not self.restart:
            return
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.ema.ema.load_state_dict(ckpt["ema"])
        self.ema.updates = ckpt["updates"]
        self.start_epoch = ckpt["epoch"]
        self.best_fitness = self.stopper.best_fitness = ckpt["best_fitness"]
        self.stopper.best_epoch = ckpt["best_epoch"]
        replay_sampler(self.train_loader, self.start_epoch, self.epochs - self.args.close_mosaic)
        if self.start_epoch > self.epochs - self.args.close_mosaic:
            self._close_dataloader_mosaic()
            self.train_loader.reset()
        # 恢复 Python、NumPy、PyTorch 随机状态，记录训练恢复位置。
        random.setstate(ckpt["rng"])
        np.random.set_state(("MT19937", np.array(ckpt["np_rng"][0], dtype="uint32"), *ckpt["np_rng"][1:]))
        torch.set_rng_state(ckpt["cpu_rng"])
        if self.device.type == "cuda" and ckpt["gpu_rng"] is not None:
            torch.cuda.set_rng_state(ckpt["gpu_rng"])
        if self.csv.exists():
            lines = self.csv.read_text(encoding="utf8").splitlines()
            self.csv.write_text("\n".join(lines[: self.start_epoch + 1]) + "\n", encoding="utf8")
        print(f"续训 {self.save_dir.name} 已完成 {self.start_epoch} 轮", flush=True)

    def preprocess_batch(self, batch):
        if self.refine and self.step == 0:
            # 每轮 model.train() 后重新冻结骨干的 BN 统计量。
            for block in self.model.model[: self.args.freeze]:
                block.eval()
        occlude(batch, **self.cfg["occlusion"])
        return super().preprocess_batch(batch)

    def validate(self):
        if not self.refine or self.smoke:
            return super().validate()
        metrics = validation(self.ema.ema, self.cfg, self.val_rows, self.device)
        fitness = metrics["metrics/mAP50(B)"]
        self.best_fitness = max(self.best_fitness or 0.0, fitness)
        return metrics, fitness

    def monitor(self, trainer):
        self.step += 1
        if not torch.isfinite(self.loss.detach()).all().item():
            raise FloatingPointError(f"非有限损失 epoch={self.epoch + 1}, batch={self.step}")
        if self.step % 100 == 0:
            peak = torch.cuda.max_memory_reserved() / 1024**3 if self.device.type == "cuda" else 0
            print(
                f"{time.strftime('%H:%M:%S')} {self.save_dir.name} {self.epoch + 1}/{self.epochs} "
                f"batch {self.step}/{len(self.train_loader)}  loss={self.loss.item():.4f} "
                f"peak={peak:.2f} GiB",
                flush=True,
            )

    def save_model(self):
        if not math.isfinite(float(self.fitness)) or not all(
            math.isfinite(float(v)) for v in self.metrics.values()
        ):
            raise FloatingPointError("验证损失或指标非有限")
        state = dict(
            variant=self.variant,
            epoch=self.epoch + 1,
            names=list(NAMES),
            manifest=self.manifest,
            fitness=float(self.fitness),
            params=self.params,
            ema=self.ema.ema.state_dict(),
        )
        if self.fitness == self.best_fitness:
            save_pt(self.best, state)
        np_rng = np.random.get_state()
        save_pt(
            self.last,
            dict(
                state,
                model=self.model.state_dict(),
                updates=int(self.ema.updates),
                optimizer=scalars(self.optimizer.state_dict()),
                best_epoch=self.stopper.best_epoch,
                best_fitness=float(self.best_fitness),
                finished=bool(self.stop),
                rng=random.getstate(),
                np_rng=[np_rng[1].tolist(), *np_rng[2:]],
                cpu_rng=torch.get_rng_state(),
                gpu_rng=torch.cuda.get_rng_state() if self.device.type == "cuda" else None,
            ),
        )
        self.step = 0
        print(
            f"{time.strftime('%H:%M:%S')} {self.save_dir.name} {self.epoch + 1}/{self.epochs} "
            f"mAP50={self.metrics['metrics/mAP50(B)']:.5f} fitness={self.fitness:.5f} "
            f"best={self.stopper.best_epoch} {time.time() - self.epoch_time_start:.1f}s",
            flush=True,
        )

    def final_eval(self):
        # 使用统一 FP32 评价入口。内置 final_eval 只支持 Ultralytics 的整模型 pickle。
        if not self.best.is_file():
            raise FileNotFoundError("训练未产生最佳权重")


def run_one(cfg, folder, variant, hp, manifest, resume, smoke=False):
    signature = dict(
        variant=variant,
        train=hp,
        manifest=manifest,
        seed=cfg["seed"],
        weights=sha256(ROOT / (cfg["finetune"]["initial"] or cfg["weights"])),
        imgsz=cfg["imgsz"],
        occlusion=cfg["occlusion"],
        post=cfg["post"],
        smoke=smoke,
    )
    if cfg["finetune"]["initial"]:
        signature["finetune"] = cfg["finetune"]
    spec = folder / "experiment.json"
    complete, last, best = folder / "complete.json", folder / "weights/last.pt", folder / "weights/best.pt"
    if spec.exists():
        if not resume or read_json(spec)["signature"] != signature:
            raise FileExistsError(f"{folder} 已存在，请核对配置后使用 --resume 或另设 runs 目录")
        if complete.exists():
            result = read_json(complete)
            if sha256(best) != result["sha256"]:
                raise ValueError("已完成任务权重发生变化")
            print(f"跳过已完成任务 {folder.name}", flush=True)
            return result
    elif folder.exists() and any(folder.iterdir()):
        raise FileExistsError(folder)
    else:
        write_json(spec, dict(signature=signature, env=environment(), device=device(cfg)))
    restart = last.is_file() and resume
    finished = False
    if restart:
        finished = torch.load(last, map_location="cpu", weights_only=True)["finished"]
    elif (folder / "results.csv").exists():
        (folder / "results.csv").replace(folder / "results.interrupted.csv")
    if not finished:
        if device(cfg).startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        trainer = FruitTrainer(cfg, folder, variant, hp, manifest, restart, smoke)
        print(f"开始 {folder.name} 设备 {trainer.device} batch={hp['batch']} lr={hp['lr0']}", flush=True)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=FutureWarning, message=".*torch.cuda.amp.*")
            trainer.train()
        del trainer
    gc.collect()
    torch.cuda.empty_cache()
    # 重新构建网络，严格加载 state_dict。前向验证保存文件可用。
    model, result = load(best, device(cfg))
    with torch.inference_mode():
        pred = model(torch.zeros(1, 3, cfg["imgsz"], cfg["imgsz"], device=device(cfg)))[0]
        if pred.shape[1] != 4 + len(NAMES) or not torch.isfinite(pred).all():
            raise RuntimeError("权重重载后前向检查失败")
    result.update(
        sha256=sha256(best), epochs_run=torch.load(last, map_location="cpu", weights_only=True)["epoch"]
    )
    write_json(complete, result)
    del model, pred
    gc.collect()
    torch.cuda.empty_cache()
    return result


def train(cfg, variant="both", tune=False, resume=False, smoke=False):
    audit = verify(cfg)
    manifest = audit["manifest"]
    base = ROOT / cfg["runs"]
    hp = dict(cfg["train"])
    if cfg["finetune"]["initial"] and tune:
        raise ValueError("第二阶段请直接使用微调学习率")
    attention = "rcbam" if cfg["finetune"]["initial"] else "cbam"
    variants = ("baseline", attention) if variant == "both" else (variant,)
    if smoke:
        base = base.parent / (base.name + "_smoke")
        hp.update(epochs=1, close_mosaic=0)
    elif tune:
        results = []
        for rate in cfg["tune"]["rates"]:
            short = dict(hp, lr0=rate, epochs=cfg["tune"]["epochs"], close_mosaic=2)
            trial = run_one(cfg, base / f"lr_{rate:g}", "baseline", short, manifest, resume)
            results.append(dict(lr=rate, **trial))
        hp["lr0"] = max(results, key=lambda x: x["fitness"])["lr"]
        write_json(base / "lr_selection.json", dict(trials=results, lr=hp["lr0"], manifest=manifest))
        print("验证集选定共享学习率", hp["lr0"], flush=True)
    elif (base / "lr_selection.json").exists():
        selected = read_json(base / "lr_selection.json")
        if selected["manifest"] != manifest:
            raise ValueError("学习率调优与当前数据不一致")
        hp["lr0"] = selected["lr"]
    for name in variants:
        run_one(cfg, base / name, name, hp, manifest, resume, smoke)
    print("训练和重载检查完成", base, flush=True)
