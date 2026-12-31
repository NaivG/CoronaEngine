# NPR 风格化渲染路径（Vision `npr`）

Vision 提供可选的 `npr` 集成器，用于三渲二风格化渲染与弱光追效果。相机渲染模式名称为 `npr`，同时接受别名 `toon`、`stylized`。引擎和 SDK 的默认渲染模式仍为 `restir`，NPR 需显式启用。

## 启用方式

SDK / Python：

```python
import CoronaEngine as ce
ce.api.set_vision_render_mode("npr")
```

场景 JSON 配置：

```json
{
  "render": {
    "integrator": {
      "type": "npr",
      "param": {
        "gi": true,
        "gi_rays": 1,
        "shadows": true,
        "outline": true,
        "post": true
      }
    }
  }
}
```

`CameraVisionRenderMode::Npr` 使用独立的 `npr` runtime，自动关闭 PT 累积与降噪；在 PT/ReSTIR 与 NPR 之间切换时会重建 runtime。

## 管线结构

1. **G-buffer 主射线**：复用 `FrameBuffer::compute_GBuffer` 的 visibility 与 primary ray，关闭主射线 jitter 以保持描边稳定。
2. **Guide pass（全分辨率）**：计算平滑法线、线性深度、实例与材质域信息，供色带抗锯齿、rim、描边与照明复用。
3. **Lighting pass（半分辨率）**：默认 `lighting_scale=0.5`，追踪短程余弦半球 GI（默认 1 根）与 AO（默认 2 根）；低分辨率足迹按帧在 2×2 对角线间交替采样。
4. **Lighting resolve（半分辨率）**：深度/法线双边空间滤波与基于运动向量的时域重投影，使用双缓冲历史。
5. **Composite（全分辨率）**：主材质与自发光评估、全分辨率主方向光阴影、GI/AO 上采样、半兰伯特三阶色带、AO 阈值偏移、材质感知高光/环境反射、方向性屏幕空间 rim、雾；关闭 TAA 时保留静止视图时间累积。
6. **Outline mask（全分辨率）**：法线二阶 crease 度量与世界空间 silhouette 距离度量。
7. **Fast TAA resolve（全分辨率）**：开启 `taa` 时启用 2×2 主射线 jitter，在 outline/post pass 开头复用现有 motion vector 重投影 ping-pong 历史；采用同表面 5-tap 十字邻域 AABB 裁剪、双线性历史采样与基于历史 alpha 线性深度的遮挡拒绝。resolve 位于描边 ink 与颗粒之前，描边保持逐帧 2×2 覆盖率 AA，颗粒不进入历史。
8. **Outline & post（全分辨率）**：连续边缘覆盖率 2×2 子像素抗锯齿、按实例控制描边色与宽度、暗角与颗粒；最后复用 `FrameBuffer::render_final` 完成曝光、tone mapping 与 gamma。

所有求交通过 `Vision::Geometry` 完成，因此同时支持硬件 RayQuery 与 Horizon 的 SDF 软件求交回退。

## 光源处理

- **太阳光源**：取第一个 `DeltaDirection` 方向光作为 key light，直接读取其实时光照方向、颜色与能量。太阳的能量通过保色相的饱和响应影响色带、高光、rim 与背景日晕强度；能量为 0 时不产生直射光与日晕。色带使用高度补偿后的风格化方向（归一化太阳水平分量并保留竖直分量），避免太阳升高时垂直表面被压暗；投影阴影与高光仍使用真实太阳方向。
- **环境光源**：只有非 delta 的 `Infinite` 环境光（如 `spherical`/HDR 天空）才被视作环境光，方向光不会被误判为环境天空。环境辐射实时驱动天空背景、风格化天空渐变的色调与亮度、环境补光（ambient）、GI 首次命中/未命中、光滑材质反射与距离雾。
- 场景同时存在太阳与环境光时，直射色带由太阳驱动，环境光提供天空/环境反射/环境补光；仅环境光时沿 `virtual_key_direction` 生成色带并保留环境光颜色与能量，且不会伪造太阳圆盘；两者能量均为 0 时保持全黑（仅保留描边）。
- 编辑器预览中 NPR 使用自身的风格化天空与曝光，不叠加 Hillaire 物理大气合成及基于该背景的自动曝光，因此调节天空光照强度不会因背景变亮而压暗角色。

## 常用参数

以下参数均可放在 `render.integrator.param` 中（默认值见括号）：

| 参数 | 说明 |
| --- | --- |
| `gi` (`true`), `gi_rays` (`1`) | 一次弹射 GI 开关与每半分辨率采样点射线数（0–4） |
| `gi_strength` (`0.45`), `gi_clamp` (`1.0`) | GI 贡献缩放与单次辐射截断 |
| `gi_filter_radius` (`2`) | GI/AO 空间双边滤波半径（0=关，1=3×3，2=5×5） |
| `ao` (`true`), `ao_rays` (`2`) | 短程 AO 开关与每半分辨率采样点遮挡射线数（0–4） |
| `ao_distance` (`0.35`), `ao_strength` (`1.0`), `ao_shift` (`0.10`) | AO 最大距离、强度与色带阈值偏移 |
| `shadows` (`true`) | 全分辨率主方向光阴影 |
| `lighting_scale` (`0.5`) | GI/AO 追踪分辨率比例（0.25–1.0） |
| `outline` (`true`), `outline_width` (`1.0`), `outline_strength` (`0.82`) | 描边开关、1080p 基准宽度与强度 |
| `outline_normal_threshold` (`0.30`), `outline_depth_threshold` (`0.01`) | crease / silhouette 阈值 |
| `ink_color` | 默认墨线线性色 |
| `shadow_threshold` (`0.06`), `lit_threshold` (`0.50`), `band_softness` (`0.035`) | 三阶色带边界与最小过渡宽度 |
| `shadow_tint`, `half_tint`, `ambient_tint` | 阴影、中间调与环境色调 |
| `spec_strength` (`0.55`), `spec_power` (`32`), `spec_threshold` (`0.45`) | 材质感知高光参数 |
| `rim_strength` (`0.30`), `rim_max_width` (`4.0`), `rim_threshold` (`0.02`), `rim_fade` (`0.10`) | 方向性屏幕空间 rim 参数 |
| `sky_gradient_mix`, `sky_top`, `sky_horizon`, `sky_ground`, `sun_glow` | 风格化天空与环境光表现 |
| `vignette` (`0.16`), `grain` (`0.012`) | 暗角与乘性颗粒 |
| `taa` (`true`) | Fast TAA 开关（需 `max_history > 1`；关闭时退回静止视图累积） |
| `max_history` (`16`) | 时间累积最大长度（1 = 关闭；同时控制 Fast TAA 历史长度） |
| `fog_density` (`0`), `emission_strength` (`1`), `emission_exposure` (`1`) | 距离雾与自发光 |

## 每实例自动分类

`npr` 在编译时根据实例名和源材质名中的关键词，将对象归入 `body`、`face`、`eye`、`hair`、`skin` 域，并设置对应的描边、阴影接收、AO、rim 与高光权重。未匹配的名称回退为 body 默认值。导入材质的源名称会附加到 Vision 实例名后，以便识别 MMD/GLB/OBJ 材质。

## 测试

```powershell
corona_vision_npr_tests.exe --self-test
```

测试覆盖插件加载、主图统计、分辨率切换、描边/阴影/GI/AO/rim/高光开关、GI 空间滤波与时域重投影、半分辨率与全分辨率对照、静止视图收敛，以及无光和仅环境光等边界场景。

## 已知限制

- 直射光仅取第一个方向光作为 key light；其余方向光/面光源不参与 NPR 的色带与环境估计。
- Fast TAA 使用 4 相位 2×2 jitter 与 5-tap 十字邻域裁剪，历史仅保存颜色与深度；极端运动下仍可能出现轻微拖影。
- TAA 在描边 ink 之前 resolve，描边本身依赖逐帧 2×2 覆盖率 AA，不进入历史帧。
- 描边为屏幕空间 crease/silhouette 覆盖率方案，不含倒壳与贴图内线。
- GI 二次命中使用实例材质的平均 `color`，不处理折射与 alpha 透明。
- 域分类为基于名称的启发式规则，尚无每实例显式覆盖接口。
- 软件求交回退下的近似会带来阴影边缘与描边锯齿差异。
