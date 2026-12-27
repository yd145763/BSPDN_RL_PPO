# BSPDN 电-热耦合流程：25 °C 电学 → 热学（封装与逐级放大）→ 反馈

*本文为 `bspdn_coupled.ipynb` 的说明文档。所有数值均来自 notebook 的运行结果（默认开关）。文中 [n] 为文末参考文献编号。
英文版见 `WRITEUP_EN.md`。*

## 0. 建模对象与三步流程的由来

芯片为 GT2N 全环绕栅（纳米片）PDK 下的 1.008 mm × 1.008 mm 逻辑裸片，划分为 10 × 10 个 100.8 µm 的 tile。供电采用背面供电网络
（BSPDN）：封装 → C4 → 中介层 → 微凸点 → 背面金属层（BSM，BM1–BRDL）→ 穿过减薄硅的纳米 TSV（nTSV）→ 埋入式电源轨（BPR，Ru）
→ VBPR → 标准单元。每个 tile 采用六种 nTSV 模板之一（列间距 12.6 / 25.2 / 50.4 µm × Mo 狭缝 40 × 420 / 40 × 840 nm [26]）。逻辑裸片通过 Cu 混合键合与
存储裸片面对面堆叠，并封装在有盖（lidded）或无盖（lidless）封装中 [4]、[7]、[10]、[23]。

电学与热学问题是双向耦合的 [2, 图 8.4]：

* 功耗（单元功耗与 PDN 的 I²R 损耗）是热问题的热源；
* 温度升高会使所有金属电阻增大，ρ(T) = ρ₀[1 + β(T − T₀)]，β = 0.0039 /K [2, 式 8.8]；同时亚阈值漏电随温度指数上升
  [3, 10.3.3 节]，这会同时改变 IR 压降和功耗。

因此流程分为三步：

| 步骤 | 内容 | notebook 章节 |
|---|---|---|
| 1 | 25 °C 下的电学分析：单元 → 区域 → tile → 芯片，得到 IR 压降与功耗图 | 1–5 |
| 2 | 热学分析：封装（RC 与 FEM，有盖与无盖），再逐级放大：封装 → tile → 区域 → 单元 | 6、6b |
| 3 | 反馈：R(T) 与漏电(T) → 重新进行电学分析 → 封装热分析，迭代两轮；在工作温度下给出放大结果与 IR 压降 | 8、8b |

第 7、9、10 节是围绕该循环的分析：与温度相关的因素、nTSV 间距/狭缝尺寸扫描，以及片上总电容与瞬态为何不影响温度。

---

## 1. 第一步——25 °C 下的电学分析

### 1.1 单元级

* **单元与网格。** 全芯片使用同一种单元 nand2_x1（SVT，TT），取自 GT2N PDK（`GAA_PDK.zip`）：单元高度 0.144 µm（一行），
  CPP 0.042 µm，单元宽度 0.126 µm。BPR 位于每个行边界之下，Vdd / Vss 交替排列 [12]、[13]。tile 尺寸对齐为 700 行 × 800 个
  slot = 100.8 µm，各间距对齐为整数个 slot（12.6 / 25.2 / 50.4 µm）。
* **单元电学模型。** 单元视为挂在其 VBPR 末端的电流源，电流由功耗图决定：N_req = P_tile / P_cell(α)，P_cell 为 PDK 在标称
  翻转率下的开关功耗加漏电功耗。25 °C 时 PDK 漏电对应全芯片 13.7 mW。
* **单元寄生。** 单元内部电容中的栅极–BPR 耦合采用 Liu 等人的模型 [14]；它只影响动态压降，不影响发热（第 10 节）。

### 1.2 区域级与 tile 级

* **模板。** 每条 BPR 电源轨在每一列都有一个 nTSV，Vdd 与 Vss 的 nTSV 错开 s。参照 Zhao 等人 [26]，每个 nTSV 是 ALD Mo 填充的
  矩形狭缝：宽 40 nm，沿 BPR 方向长 420 或 840 nm，深 0.30 µm（即减薄硅厚度），侧壁倾角 88°（420 nm 狭缝底部为 19 × 399 nm），
  SiO₂ 衬层 5 nm（假设值，[26] 未给出），无阻挡层。Mo 电阻率考虑尺寸效应，ρ = 5.3e-8 Ω·m × (1 + 3.6 × 11.2 nm / w)，拟合自
  [26, 图 9b]；底部接触电阻率按 40 × 420 nm 狭缝实测 5.3 Ω [26, 图 10a] 校准。R_tsv = 5.3 Ω（40 × 420）或 2.6 Ω（40 × 840）。
  禁布区（KOZ）为狭缝外形每边加 50 nm 的矩形（0.53 × 0.15 µm 或 0.95 × 0.15 µm），会占用其覆盖的单元位置 [12]、[13]、[24]。
  错开距离 s 保证狭缝端部避开异网 BM1 金属条（0.383 / 0.593 µm）。
* **版图与 GDS。** 每种模板都会画成一个 tile：行、放置的单元、带 KOZ 的 nTSV 列、BPR、BM1 金属条、全局网格（BM4 / BRDL）和凸点。
  设置 `WRITE_GDS = True` 时，每个 tile 写出为 `out/gds/TILE_<模板>.gds`。
* **单元面积密度。** 扣除 KOZ 后，单元数 × 单元面积 / tile 面积：

  | 模板 | 每 tile nTSV 数 | 每 tile 单元数 | KOZ 损失 | 单元面积密度 |
  |---|---|---|---|---|
  | P12.60_w40L420 | 5600 | 515 200 | 8.0 % | 92.0 % |
  | P12.60_w40L840 | 5600 | 481 600 | 14.0 % | 86.0 % |
  | P25.20_w40L420 | 2800 | 537 600 | 4.0 % | 96.0 % |
  | P25.20_w40L840 | 2800 | 520 800 | 7.0 % | 93.0 % |
  | P50.40_w40L420 | 1400 | 548 800 | 2.0 % | 98.0 % |
  | P50.40_w40L840 | 1400 | 540 400 | 3.5 % | 96.5 % |

* **区域网络。** 两列 nTSV 之间，每段 BPR 是以单元为抽头的电阻梯形网络；BM1 金属条及通往全局网格的通孔均显式建模。完整的
  tile 网表（扁平与层次化 SPICE）被约简为在直流下精确的端口模型，并已与 ngspice 对比验证（`bspdn_tiles` 第 5、8 节）
  [18]、[19]、[22]。
* **寄生电容。** BPR–BPR、BSM–BSM 及全局网格耦合（保角映射，[15]）、nTSV 的 MOS 电容 [16]、以及经由硅的 nTSV–nTSV 耦合 [17]
  都写入 tile 模型，并汇总为 C_tile。它们决定动态压降（负载阶跃与时钟纹波）[18]、[20]。

### 1.3 芯片级

* **整体求解域。** 100 个 tile 模型通过全局网格、微凸点（间距 50.4 µm）和封装（电源平面的 R 与 L）连接，进行静态和动态
  （负载阶跃）求解 [5]、[21]。
* **设计。** 每个 tile 的模板由贪心修复算法在静态预算（25 mV）和动态预算（60 mV）约束下选择；密集模板分配给高功耗 tile。
* **单元利用率。** 每个 tile 所需单元数 / 可容纳单元数，上限 0.88：最大 **0.876**，平均 0.255。
* **25 °C 下的 IR 压降。** 最差静态压降 **43.78 mV**（预算 25 mV），最差动态压降 **92.1 mV**（预算 60 mV）。**该设计不可行。**
  最热的 tile 需要 12.6 µm 间距才能满足预算，但狭缝 KOZ 使 P12.60 tile 可容纳的单元减少 8 %（40 × 420）或 14 %（40 × 840），
  最热 tile 的利用率将达到 0.886，略超 0.88 上限，于是贪心修复只能退回 25.2 µm，压降随之翻倍。作为对比：把圆形 nTSV 的设计
  映射到狭缝（热 tile 用 P12.60_w40L420），静态 22.82 mV、动态 59.2 mV，利用率 0.886；不设 KOZ（`koz = "none"`）时为
  22.76 / 58.6 mV、利用率 0.815，可行。对狭缝取消 KOZ（狭缝宽度远小于单元行高）或把利用率上限放宽到 0.89 都能得到可行设计。
  以下数值均为 notebook 实际运行的这一不可行贪心设计。

### 1.4 功耗图（各热层的发热）

`coupled.electrical` 用整体求解得到的端口电压重新求解每个 tile 的完整背面网络，并把每一项 I²R 损耗放进其实际耗散所在的层：

| 热源 | 热层 | 功耗 |
|---|---|---|
| 单元（开关 + 漏电） | 逻辑 FEOL | 528.0 mW（漏电 13.7 mW） |
| BPR 电源轨 + VBPR | 逻辑 FEOL / BPR | 0.81 mW |
| nTSV | 减薄硅 + nTSV | 0.06 mW |
| BM1 金属条 / BSM 到网格通孔 / 全局网格 | BSM | 4.66 / 3.39 / 1.54 mW |
| 微凸点 | 微凸点层 | 0.20 mW |
| 封装电源平面 | 基板 | 0.59 mW |
| **合计** | | **539.2 mW** |

供电功率减去所有耗散项的差值小于 1e-10 W。片上 PDN 损耗为 10.46 mW，占单元功耗的 2.0 %（圆形 nTSV 时为 9.74 mW；nTSV 自身损耗由 0.18 降到 0.06 mW，其余上升是因为热 tile 改用了 25.2 µm 间距），与 [5, 图 10] 中 BSPDN 与 FSPDN 的
PDN 功耗对比一致。

---

## 2. 第二步——热学分析

### 2.1 等效热导率

金属热导率由 ITF 方块电阻（含尺寸效应）按 Wiedemann–Franz 定律 k = L₀T/ρ 得到，对应 [4, 图 9] 中随尺寸变化的热导率。
裸片的每一层都由其真实几何的体素单元胞均匀化得到（即 [6, 图 3] 的多尺度思路以及 [5, 图 14] 的 BSPDN 单元胞）。
其中两层与 nTSV 模板有关：

* **减薄硅 + nTSV（0.30 µm）：** kz = 54.8–55.0 W/mK。狭缝占面积的 0.17–1.4 %，且该宽度下 Mo 的热导率（Wiedemann–Franz 约 58 W/mK）
  与减薄硅相当，因此狭缝几乎不改变该层；
* **BSM（1.7 µm，BM1–BRDL）：** kz = 0.58–0.59 W/mK。它主要由低 k 介质构成，因此是向下散热路径上最弱的一层
  （整个裸片上约 2.8 K/W）。

### 2.2 封装：紧凑 RC 模型与 FEM

两种封装形式 [4, 图 7]、[7]、[10, 第 4 章、第 8 章]、[11, 表 5.1]、[23]：

* **有盖：** 裸片 → TIM1 → Cu 盖板 → TIM2 → 铝散热器基座，盖板支脚粘接在基板上；
* **无盖：** 裸片 → TIM（k = 1）→ 直接接散热器基座。

板侧边界为 h = 10 W/m²K 或 R_ext = 20 K/W；R_ext = 1 K/W（板下冷板，即双面散热 [7]）作为假设情形。散热器顶面为
R_ca = 0.3 K/W。

* **RC 模型：** 每个层叠一个节点（散热器路径、板侧路径，以及盖板支脚 / 空气间隙作为第三条支路）。
* **FEM：** scikit-fem，张量网格上的三线性六面体单元，每个 tile 3 个单元，有盖情形约 10.9 万个节点，每个 tile 的减薄硅与 BSM
  采用其自身模板的热导率。采用 AMG 预条件共轭梯度法求解（约 30–50 s，3 GB）；能量平衡误差 1e-11 W。

25 °C 功耗图下的结果：

| 情形 | FEOL 最高温度（FEM） | FEOL 平均温度（FEM） | FEOL 平均温度（RC） | 流向电路板的比例 |
|---|---|---|---|---|
| 有盖，h 10 | **38.17 °C** | 34.10 °C | 32.57 °C | 0.1 % |
| 有盖，R_ext 20 | 37.65 °C | 33.57 °C | 32.13 °C | 12.8 % |
| 无盖，h 10 | **56.36 °C** | 52.27 °C | 53.15 °C | 0.8 % |
| 无盖，R_ext 20 | 46.33 °C | 42.15 °C | 42.48 °C | 39.7 % |

TIM 的热阻起主导作用（最热 tile 上：有盖 6.0 K，无盖 24.5 K）。最热的 tile 是 (6, 2)，它同时也是 IR 压降最大的 tile，
因为它的功耗最大。

### 2.3 自上而下逐级放大：封装 → tile → 区域 → 单元

封装 FEM 给出的是 tile 级温度，无法反映 tile 内部的情况。逐级放大采用基于特定边界约束（SBC）的全局–局部子模型方法
[1, 8.6.2.1 节]：从父模型中切出更精细的局部模型，并将父模型的温度插值到全部六个切割面上作为 Dirichlet 边界条件。
多尺度策略与 [6, 图 3] 以及 [8]、[9]（BSPDN 下器件级自热）相同。

| 层级 | 区域 | 显式建模内容 | 热源 |
|---|---|---|---|
| tile | 100.8 µm 的 tile + 50 µm 外延区 | 均匀化层，采用该 tile 自身模板的热导率 | IR 压降最大的 tile 采用区域分辨率的单元功耗（`bspdn_tiles` 热图），其余均匀分布 |
| 区域 | 两列 nTSV × 16 行 + 外延区 | Ru BPR 电源轨、带 SiO₂ 衬层的 Mo 狭缝 nTSV、BM1 金属条、对应列间距的 BSM 各层 | 沿电源轨分布的电源轨损耗，nTSV 与金属条的 I²R |
| 单元 | 热点周围 3 × 3 个 nand2_x1 | 完整 FEOL 体素（6 nm）：BPR、VBPR、栅、接触、纳米片 | 单元功耗放在纳米片中 |

每一层级的校验（按 [1] 的建议）：

* 能量平衡：经切割面流出的热量 = 内部功耗，相对误差 < 1e-6（本次运行约 1e-11）；
* 切割距离（`ZOOM_CHECKS = True`；数值来自 `bspdn_thermal` 对同一 tile 的独立研究）：tile 外延 0 / 25 / 50 µm →
  峰值 38.144 / 38.102 / 38.102 °C（25 µm 已收敛），区域外延 ×1.5 → 3 mK，单元区域 3×3 → 5×3 → 自热 6.3 → 7.5 mK；
* 与独立的 `bspdn_thermal/run_submodels.py` 对比：差异在 1 mK 以内（用圆形 nTSV 校验；`bspdn_thermal` 中保存的结果仍来自该次运行）。

25 °C 功耗图下最热 tile (6, 2) 的放大结果：

| 情形 | 封装中 tile 平均温度 | tile 最高 | 区域器件层最高 | 单元沟道最高 | 单元自热 |
|---|---|---|---|---|---|
| 有盖，h 10 | 37.58 °C | 38.10 °C | 38.18 °C | 38.18 °C | 7.9 mK |
| 无盖，h 10 | 55.76 °C | 56.29 °C | 56.37 °C | 56.37 °C | 6.4 mK |

---

## 3. 第三步——反馈

### 3.1 模型

* **电阻：** 每个 tile 的所有金属损耗和压降都乘以 R(T)/R₀ = 1 + β(T − 25 °C)，β = 0.0039 /K [2, 式 8.8–8.9]；每项损耗取其所在层的
  温度（BPR / VBPR 取 FEOL，nTSV 取减薄硅，金属条、通孔和网格取 BSM，凸点取微凸点层）。Ru 与 Mo 采用同一 β（估计值）。
* **漏电：** I_sub = k·W·e^(−Vth/(n·V_θ))·(1 − e^(−Vdd/V_θ))，V_θ = kT/q [3, 10.3.3 节]，以 25 °C 下的 PDK 漏电进行校准；
  取 Vth = 0.25 V、n = 1.5（估计值），85 °C 时漏电为 25 °C 的 2.96 倍。额外漏电使 tile 电流增大，因此在高温功耗图下
  **重新求解**整体 IR 压降（而不仅仅是按比例缩放）。
* **迭代：** 第 0 次迭代 = 第一步 + 第二步。每一轮：漏电(T) → 重新电学求解 → R(T) 缩放 → 各层发热 → 封装 FEM（以上一轮解为
  初值）。共迭代两轮，对应 [2, 图 8.4] 的电-热迭代流程以及 [3] 的漏电–温度迭代。用环路增益 R_th·dP/dT 判断热失控
  （< 1 即稳定）[3]。

### 3.2 结果

| 情形 | 总功耗 | 漏电 | 片上 PDN 损耗 | FEOL 最高温度 | 最差 IR 压降 | 环路增益 |
|---|---|---|---|---|---|---|
| 有盖，h 10 | 539.2 → 542.6 mW | 13.7 → 16.6 mW | 10.46 → 10.97 mW | 38.17 → **38.23 °C** | 43.78 → **46.05 mV** | 0.006 |
| 无盖，h 10 | 539.2 → 550.7 mW | 13.7 → 23.9 mW | 10.46 → 12.04 mW | 56.36 → **56.96 °C** | 43.78 → **49.45 mV** | 0.021 |

第二轮迭代使 FEOL 峰值变化 < 1 mK（有盖）和 20 mK（无盖），因此两轮迭代已足够；不存在热失控。

### 3.3 收敛温度下的逐级放大

| 情形 / 位置 | tile | 模板 | 封装中 tile 平均 | tile 最高 | 区域最高 | 单元最高 | 自热 |
|---|---|---|---|---|---|---|---|
| 有盖 / 最热 | (6, 2) | P25.20_w40L840 | 37.65 °C | 38.17 °C | 38.24 °C | 38.24 °C | 7.9 mK |
| 有盖 / 典型 | (4, 4) | P50.40_w40L420 | 33.94 °C | 34.24 °C | 34.09 °C | 34.09 °C | 0.2 mK |
| 有盖 / 边缘 | (6, 0) | P25.20_w40L420 | 34.23 °C | 34.95 °C | – | – | – |
| 无盖 / 最热 | (6, 2) | P25.20_w40L840 | 56.36 °C | 56.89 °C | 56.97 °C | 56.97 °C | 6.3 mK |

反馈使最热单元的温度升高 +68 mK（有盖）和 +603 mK（无盖）。

### 3.4 工作温度下的 IR 压降

| 情形 | 25 °C 最差 IR | 工作温度下最差 IR | 工作温度下平均 IR | 超过 25 mV 预算的 tile 数 |
|---|---|---|---|---|
| 有盖，h 10 | 43.78 mV | 46.05 mV | 14.29 mV | **2** |
| 无盖，h 10 | 43.78 mV | 49.45 mV | 15.53 mV | **2** |

该设计在 25 °C 下已超出预算（见 1.3 节），工作温度再使压降增加 5 %（有盖）和 13 %（无盖）。圆形 nTSV 的设计在 25 °C 满足预算，
工作温度下为 23.00 → 24.19 mV（有盖）和 23.00 → 25.99 mV（无盖），即无盖封装仅因反馈就超出预算。修正方法是在模板搜索中按工作温度检查预算
（在 `evaluate.py` 中把压降乘以 1 + β(T_tile − 25 °C)），或将 25 °C 下的预算按该系数收紧（有盖约 5 %，无盖约 13 %）。

---

## 4. 结论

1. **热点是由功耗图决定的 tile 尺度效应。** 在最热 tile 内部，区域分辨率的功耗分布比 tile 平均温度高约 0.5 K；显式建模的
   电源轨、nTSV 和金属条在最热 tile 中使区域温度再升高约 80 mK，因为该 tile 现在用 25.2 µm 间距，电源轨段更长、损耗更大
   （圆形 nTSV 用 12.6 µm 时只有几 mK）；单个单元的自热为 6–8 mK（0.018 µm² 上 33 nW）。因此用于 R(T) 与漏电计算的
   tile 级温度是正确的。这与 [8]、[9] 中低功率密度下 BSPDN 器件级自热较小的结论一致。
2. **封装决定热阻（K/W）。** 有盖与无盖的峰值温差为 18 K；与 [4]、[7]、[10] 相同，TIM 是最大的单项热阻。
3. **反馈对 IR 压降的影响大于对温度的影响。** 温度上升 +0.06 K / +0.6 K，但 IR 压降上升 +5 % / +13 %（圆形 nTSV 时这足以使无盖封装超出预算）。
4. **在此层叠结构中，nTSV 的间距和狭缝尺寸是电学杠杆，而不是热学杠杆**（第 9 节）：对裸片平均温度的影响 < 10 mK，对峰值约 40 mK，因为 nTSV 在
   本已很薄且导热良好的一层中只占极小比例，而其下方的 BSM 介质才是瓶颈。只有在 BSM 中加入导热通孔并配合较强的板侧散热路径
   时，它们才会在热学上起作用 [6]、[7]。
5. **片上总电容和瞬态不改变温度**（第 10 节）：热时间常数为 µs 到 s，而开关为 ns 量级，因此只有平均功耗起作用。这里的电容是
   裸片上本来就存在的 Vdd–Vss 电容（单元 C_int、BPR / BSM / 网格耦合、nTSV 的 MOS 电容）；没有额外加入专门的去耦电容，可选的
   封装电容 `c_pkg` 保持关闭。将其缩放 ×1 / ×0.1 / ×0.01，动态压降变化约 8 倍，而平均功耗变化 < 0.02 %。

## 5. 需要注意的假设

* 封装尺寸、TIM 厚度、基板热导率、盖板粘接剂热导率以及存储裸片的 BEOL 均为估计值（在 `bspdn_thermal` 中标为 “est.”）。
* 漏电模型中的 Vth 和 n 为估计值；漏电(T) 每个 tile 取一个温度。
* R(T) 每个 tile、每一层取一个温度；裸片温差为 4–5 K，因此误差约为压降的 0.1 %。
* 放大分析中区域分辨率的单元功耗取自 `bspdn_tiles` 的 25 °C 热图，并按每一轮的 tile 功耗缩放。
* 全芯片只用一种单元；存储裸片暂未加功耗。
* nTSV：5 nm SiO₂ 衬层为假设值（[26] 未给出）；Mo 尺寸效应和接触电阻率拟合自 [26]；狭缝 KOZ 余量（50 nm）是设计选择，
  决定了设计是否可行（1.3 节）。

## 参考文献

[1] J. Lau, K.-N. Chiang, *Cu-Interconnects, Glass, and AI-Assisted Simulation for Chiplets and Heterogeneous Integration*，
Springer，2026，第 8 章，8.6.2 节 “Local-Global Simulation Technology”，8.6.2.1 节 “Specific Boundary Constraints (SBC)”
（子模型方法）。
[2] A. Todri-Sanial, C. S. Tan（编），*Physical Design for 3D Integrated Circuits*，CRC Press，2016，第 8 章（A. Todri-Sanial,
“Design Methodology for 3D Power Delivery Networks”），式 8.8–8.9（ρ(T)），图 8.4（电-热迭代流程）。
[3] S. K. Lim, *Design for High Performance, Low Power, and Reliable 3D Integrated Circuits*，Springer，2013，第 10 章，
10.3.3 节 “Leakage Power Modeling”（漏电(T)、漏电–温度迭代、热失控判据）。
[4] H. Oprins 等（imec），“Package level thermal analysis of backside power delivery network (BS-PDN) configurations”，
ITherm 2022，图 7（封装级有限元单元胞），图 9（Cu、Ru、W 随尺寸变化的热导率）。
[5] R. Chen 等（imec），“Power, Performance, Area and Thermal Analysis of 2D and 3D ICs at A14 Node Designed with Back-side
Power Delivery Network”，IEDM 2022，图 6–8（IR 压降），图 10（PDN 功耗），图 14–15（有限元单元胞与边界条件）。
[6] F. Xie, T. Wei，“Exploring Efficient Thermal Management Solutions for Backside Power Delivery Network (BSPDN) Systems
Using Multiscale Modeling”，IEEE Trans. CPMT，第 15 卷第 6 期，2025，图 3（多尺度建模策略）。
[7] F. Xie, S. Lyu, T. Wei，“Thermal Analysis of Dual-sided Cooling for Backside Power Delivery Networks (BSPDN) on 2.5D
Glass/Silicon Interposer Package”，ITherm 2024。
[8] S. Chen 等，“Thermal Impacts of Backside Power Delivery Networks on GAAFET Technology”，IEEE Trans. Electron Devices，
第 72 卷第 7 期，2025，图 6（与 SPICE 校准的解析热模型）。
[9] P. Zhao 等，“Self-Heating Effect of Device-Circuit with Back-side Power Delivery Network beyond 3nm Node”，IRPS 2024。
[10] J. Lau, X. Fan, *Hybrid Bonding, Advanced Substrates, Failure Mechanisms, and Thermal Management for Chiplets and
Heterogeneous Integration*，Springer，2025，第 4 章（封装几何、TIM），第 8 章 “Thermal Management in Microelectronics Systems”。
[11] M. Swaminathan, K. J. Han, *Design and Modeling for 3D ICs and Interposers*，World Scientific，2013，第 5 章 “Power
Distribution, Return Path Discontinuities and Thermal Management”，表 5.1。
[12] J.-S. Yoon 等，“Performance, Power, and Area of Standard Cells in Sub 3 nm Node Using Buried Power Rail”，IEEE Trans.
Electron Devices，第 69 卷第 3 期，2022。
[13] H. Kükner 等（imec），“High-Density Standard Cell Libraries with Backside Power Options in A14 Nanosheet Node”。
[14] H. Liu 等，“Modeling the Parasitic Capacitance of Nanosheet FETs With Backside Power Delivery Network”，IEEE Trans.
Electron Devices，第 72 卷第 9 期，2025。
[15] C. Hwang, J. Kim, J. Fan, J. Kim, J. L. Drewniak，“Modeling of On-Chip Power Distribution Network”，书籍第 5 章。
[16] T. Bandyopadhyay 等，“Rigorous Electrical Modeling of Through Silicon Vias (TSVs) With MOS Capacitance Effects”，
IEEE Trans. CPMT，第 1 卷第 6 期，2011。
[17] S. M. Satheesh, E. Salman，“Effect of TSV fabrication technology on power distribution in 3D ICs”，GLSVLSI 2013。
[18] M. Popovich, A. V. Mezhiba, E. G. Friedman, *Power Distribution Networks with On-Chip Decoupling Capacitors*，Springer，2008。
[19] R. Chaudhry, R. Panda, T. Edwards, D. Blaauw，“Design and analysis of power distribution networks with accurate RLC
models”。
[20] M. Jung, S. Panth, S. K. Lim，“A study of TSV variation impact on power supply noise”。
[21] T. Lu 等，“TSV-Based 3-D ICs: Design Methods and Tools”，IEEE Trans. CAD，第 36 卷第 10 期，2017。
[22] R. Bairamkulov, E. G. Friedman, *Graphs in VLSI*，Springer，2023。
[23] J. H. Lau, *Semiconductor Advanced Packaging*，Springer，2021。
[24] “Beyond Backside Power: Backside Signal Routing as Technology Booster for Standard-Cell Scaling”，IEEE J. Exploratory
Solid-State Computational Devices and Circuits，2025。
[25] GT2N 全环绕栅 PDK（`GAA_PDK.zip`）：单元库与 ITF（层厚度、方块电阻）。
[26] P. Zhao, L. Witters, A. Jourdain, M. Stucchi 等（imec、ASM），“Backside Power Delivery With Relaxed Overlay for
Backside Patterning Using Extreme Wafer Thinning and Molybdenum-Filled Slit Nano Through Silicon Vias”，IEEE Trans.
Electron Devices，71(12)，7963–7969，2024（狭缝 40 × 420 nm，第 II 节、图 8；Mo 电阻率 图 9b；nTSV 5.3 Ω 图 10a）。
