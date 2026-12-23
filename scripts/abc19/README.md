# A10 策略蒸馏对照

本实验使用 Windows RX 9070 XT 启动器。请先按照 [1B Release](https://github.com/ahzyang/SpireNet-STS1/releases/tag/amd19-1b-1000038400) 的说明下载权重和实验输入，在新的工作树中恢复 1B 断点、670M 历史轨迹与训练配置。原仓库的 4M 教师和 633M 文件由 training19.py fetch 获取。仅查看评测时，单独下载 Release 中的 evaluation-19m-1b.zip 即可。

- A 组使用固定策略权重 1.5。
- B 组从教师合法动作未平滑概率中计算前两名之差 d，逐个多选局面使用 0.75 + 0.75 × min(d / 0.20, 1)。损失保留原有事件界面平滑和全批分母，不按权重重新归一化。
- C 组使用 B 公式在独立采样局面上的均值。先在 55,100,000 起的 128 局上用 1B EMA 和 S49 采样分布校准，随后锁定。真实在线均值可能偏离标定值。
- 保持价值指导 0.5 和整体教师系数 1。每个训练目录只允许一个进程写入，勿并行运行教师衰减监控。
- 每组 642 轮，节点按 10M 边界后第一轮保存。每个节点使用同一 512 个开发种子。1020M、1040M、1050M 额外运行固定诊断。评测前等待已提交的采样完成，不丢弃采样轨迹，评测结束恢复随机数状态。
- 主要比较为 1050M 的 B 减 A，B 减 C 和 C 减 A 用于解释。单次训练和重复使用的开发种子无法证明泛化提升。未包含独立测试集复测。

在仓库根目录用 PowerShell 分步运行。prepare 只创建新目录，run 启动训练。控制进程可用安装 numpy 的轻量 Python 环境，GPU 子进程使用 .venv19。评测与固定诊断使用 GPU，CPU 处理模拟和统计。图表输出到 results/abc_1b_1050/index.html。

~~~powershell
$py = '.\.venv19\Scripts\python.exe'
& $py scripts/abc19/calibrate.py
& $py scripts/abc19/measure.py
& $py scripts/abc19/run.py prepare
& $py scripts/abc19/run.py run
~~~

在另一个终端运行监测。

~~~powershell
& .\.venv19\Scripts\python.exe scripts/abc19/board.py --watch
~~~

要提前暂停，先在 results/abc_1b_1050 下创建 STOP 文件，再用 amd19.cmd pause --run 当前运行名，等当前评测或训练轮次完成。重启前移除 STOP 并重新执行 run 和监测。已验收完成的分支会跳过。启动器根据 latest.pt 恢复训练，采样环境在重启后重新初始化，未完成的小局不跨进程延续。
