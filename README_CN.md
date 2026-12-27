# SecureCoating-Vision

AI 辅助的电池电极检测、缺陷识别与可追溯质量判定。

[English README](README.md)

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white">
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white">
  <img alt="ONNX" src="https://img.shields.io/badge/ONNX-Runtime-005CED?logo=onnx&logoColor=white">
  <img alt="License" src="https://img.shields.io/badge/License-AGPL--3.0-blue">
</p>

注册题目：SecureCoating-Vision: Evidence-Gated Multimodal AI for Battery Electrode Inspection and Traceable Quality Decisions  
Evidence-Gated Multimodal Inspection for Battery Electrode Manufacturing

## 2026 优秀奖

**2026 全球 AI+材料创新应用大赛**  
赛道四：AI + 材料检测与表征

### 大赛组织

根据 [大赛官方记录](https://mselab.tsinghua.edu.cn/competitions/contest/1)，主办单位为：

<p align="center">
  <img src="docs/images/organizers/tsinghua-mse.png"
       height="72" alt="Tsinghua University MSE">
  &nbsp;&nbsp;
  <img src="docs/images/organizers/peking-university.jpg"
       height="72" alt="Peking University">
</p>

- 清华大学材料学院
- 北京大学材料科学与工程学院

<p align="center">
北京航空航天大学材料科学与工程学院 · 北京理工大学材料学院 · 北京科技大学材料科学与工程学院<br>
清华大学未央书院、为先书院、无穹书院、自强书院
</p>

机构标识仅用于标明大赛主办单位，不表示对本项目的赞助、背书、隶属关系或科研合作。

![优秀奖现场屏，第 02 组](docs/images/excellence-award-display.jpg)

本项目获得优秀奖，第 02 组。Team 71 由 HUFLIT 的 Trinh Hoang Tu 代表参赛。

原始现场照片保存在 [`excellence-award.jpg`](excellence-award.jpg)。奖项记录见 [清华大学闭幕式报道](https://www.tsinghua.edu.cn/info/1177/128554.htm) 与 [HUFLIT 报道](https://huflit.edu.vn/en/tin-tuc/huflit-student-wins-ai-award-at-tsinghua-university/)。此后的仓库维护与该竞赛结果分开记录。

## 演示

![光学检测回放](reports/defense_gifs/rgb_hold_replay.gif)

生产看板读取一份 API 快照，展示采集图像、已发布证据，以及门控后的 PASS、REJECT 或 HOLD 结果。

## 项目做什么

软件加载哈希固定的 RGB 检测器，检查就绪状态与追溯信息，并在自动判定前执行证据门控。传感器缺失、标定失败、推理错误或 PLC 应答失败时输出 HOLD。热成像与轮廓仪为仿真适配器。LIBAD 适配器用于多模态验证，不可与论文结果直接比较。

## 架构

```text
图像输入
  -> RGB YOLO / ONNX 检测器
  -> 证据门控：PASS / REJECT / HOLD
  -> SQLite 追溯记录
  -> 单一 PLC 命令所有者与 ACK 校验
```

详见 [docs/system_architecture.md](docs/system_architecture.md)。

## 评估结果

在公开 CoatingVision 图像隔离测试集上，固定检测器的 precision 为 0.645，recall 为 0.642，mAP50 为 0.634，mAP50-95 为 0.354。这些数字不是工厂卷批独立结果。见 [reports/coatingvision_real_test_metrics.json](reports/coatingvision_real_test_metrics.json)。

## 快速开始

```powershell
docker compose up --build -d
```

打开 `http://127.0.0.1:8501`。仅在本地开发时启动 API：

```powershell
$env:SECURECOATING_ENV = "development"
$env:SECURECOATING_ALLOW_UNAUTHENTICATED_DEMO = "true"
$env:SECURECOATING_ENABLE_SENSOR_SIMULATION = "true"
uvicorn src.api.main:app --host 127.0.0.1 --port 8000 --workers 1
```

不要把该开发模式暴露到可信工作站之外。生产配置见 [SECURITY.md](SECURITY.md)。

## 项目限制

这是研究原型，未经工厂认证，不提供安全等级急停，也没有厂商 PLC 硬件在环证书。软件急停不能替代产线安全系统。

## 快照说明

历史记录与当前检查不是同一件事：

- 已发布版本：[v2.2.0](https://github.com/thtcsec/securecoating-vision/releases/tag/v2.2.0)。
- 原始 2026-09-18 提交 commit `a32efd48dc83` 已不在重写后的公开历史中。
- 公开标签 [`competition-2026-reconstructed`](https://github.com/thtcsec/securecoating-vision/releases/tag/competition-2026-reconstructed) 指向重建且已脱敏的 commit `7f9a5b0`，它不是原始提交。归档分支：[`archive/competition-2026`](https://github.com/thtcsec/securecoating-vision/tree/archive/competition-2026)。
- 已跟踪的 [`reports/test_manifest.json`](reports/test_manifest.json) 仍记录 2026-09-08 软件快照，commit `7073fa4`。
- 2026-12-27 本地验证：287 通过，0 跳过。公开 `main` 的 CI：280 通过，7 项预期跳过。详见 [CHANGELOG.md](CHANGELOG.md)。

<!-- TEST_MANIFEST:START -->
当前软件验证快照以 [reports/test_manifest.json](reports/test_manifest.json) 为准。该文件是历史快照，不是当前开发 HEAD。本地计算环境记录见 [reports/local_compute_environment.json](reports/local_compute_environment.json)。这些记录不代表工厂性能、真实 PLC 行为或生产资质。
<!-- TEST_MANIFEST:END -->

## 致谢与许可

感谢大赛主办单位、顾问 Kris Singh 教授，以及 CoatingVision、Ultralytics 与 LIBAD 作者。源码许可为 [AGPL-3.0](LICENSE)。第三方说明见 [NOTICE.md](NOTICE.md)。
